"""Native MuJoCo replay and independent scoring, without training dependencies."""

from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np

from . import grip_history
from .arm_return import ArmReturn
from .arm_sensors import ArmFilter
from .camera import LAST
from .control import (
    apply_encoder_update,
    apply_lift,
    pickup_actions,
    prepare_pickup,
    update_commands,
    update_pickup,
)
from .court import NQ, NV, NetTrace
from .encoders import CHANNELS, OBSERVE
from .hands import HandTrace, follow_metrics, wrist_turn
from .motion import (
    AVERAGE,
    CUP_END,
    DECISION,
    LATE_SAMPLES,
    SENSE,
    STEPS,
    WINDOW,
    Spot,
    correction_timing,
    joint_sensors,
    measure_late,
    place,
    reference,
    rotation,
    sensor_noise,
)
from .observer import ENDS, history
from .recovery import FOLLOW, HOLD_STEPS, Balance
from .recovery import LENGTH as RECOVERY_LENGTH
from .recovery import START as RECOVERY_START
from .scene import (
    ARM_CAPSULES,
    BALL_RADIUS,
    BODY_CLEARANCE,
    DT,
    GRAVITY,
    MULTI_FINGER,
    RIM_HEIGHT,
    RIM_RADIUS,
    RIM_SEGMENTS,
    SOLES,
    SPEED,
    TUBE_RADIUS,
    shot_form,
)
from .sensing import measured_ticks
from .steering import AIM_TICK, FINAL_TICK, LOAD_TICK, SteeringState


def swept_clearance(path, *, ball_radius=BALL_RADIUS):
    """Lower bound for sphere clearance from the actual polygonal ring.

    First compute the nearest capsule segment at each integration instant.
    Distance to the ring is 1-Lipschitz, so the triangle inequality gives a
    conservative clearance between adjacent samples along the swept chord.
    """
    gap = _ring_gap(path, ball_radius)
    chord = np.diff(path, axis=0)
    travel = np.linalg.norm(chord, axis=1)
    lower = (gap[1:] + gap[:-1] - travel) * 0.5
    # Refine just the chords capable of containing the global minimum.
    near = np.flatnonzero(lower <= gap.min() + 1e-12)
    segments = 32
    points = (
        path[near, None, :]
        + np.linspace(0, 1, segments + 1)[None, :, None] * chord[near, None, :]
    )
    values = _ring_gap(points.reshape(-1, 3), ball_radius).reshape(
        len(near), segments + 1
    )
    bounds = (values[:, 1:] + values[:, :-1] - travel[near, None] / segments) * 0.5
    return float(bounds.min())


def _ring_gap(path, ball_radius=BALL_RADIUS):
    radius = np.linalg.norm(path[:, :2], axis=1)
    half = np.pi / RIM_SEGMENTS
    angle = np.arctan2(path[:, 1], path[:, 0]) % (2 * half) - half
    radial = radius * np.cos(angle) - RIM_RADIUS * np.cos(half)
    tangent = np.maximum(0, radius * np.abs(np.sin(angle)) - RIM_RADIUS * np.sin(half))
    return (
        np.sqrt(radial**2 + tangent**2 + (path[:, 2] - RIM_HEIGHT) ** 2)
        - TUBE_RADIUS
        - ball_radius
    )


def score(path, *, hit_rim, hit_board, ball_radius=BALL_RADIUS):
    """Interpolate a downward crossing and require the entire ball to pass."""
    height = path[:, 2] - RIM_HEIGHT
    crossings = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0))
    radial = None
    through = False
    extent = ball_radius + TUBE_RADIUS
    for i in crossings:
        alpha = height[i] / (height[i] - height[i + 1])
        point = path[i, :2] + alpha * (path[i + 1, :2] - path[i, :2])
        distance = float(np.linalg.norm(point))
        if radial is None:
            radial = distance
        # A dip into the hoop followed by a bounce back out is a miss.
        below = np.flatnonzero(height[i + 1 :] <= -extent)
        if (
            distance < RIM_RADIUS - TUBE_RADIUS
            and height[: i + 1].max() >= extent
            and below.size
            and height[i + 1 : i + 2 + below[0]].max() <= 0
        ):
            through = True
            radial = distance
            break
    clearance = swept_clearance(path, ball_radius=ball_radius)
    return {
        "made": through,
        "swish": through and not hit_rim and not hit_board and clearance > 0,
        "rim_contact": bool(hit_rim),
        "board_contact": bool(hit_board),
        "radial_cm": None if radial is None else 100 * radial,
        "clearance_lower_mm": 1000 * clearance,
    }


def _release(state, spot, *, dt=DT, components=False):
    """Unobstructed aim error remains diagnostic even for a lucky bounce."""
    position, velocity = state[36:39], state[-6:-3]
    vz = velocity[2] - 0.5 * dt * GRAVITY
    disc = vz * vz + 2 * GRAVITY * (position[2] - RIM_HEIGHT)
    error = angle = None
    crossing = None
    if disc >= 0 and vz > 0:
        # At the descending root the vertical speed is sqrt(disc).
        # Report the incoming angle above the horizontal, before any rim
        # impact. Physical scoring still uses the measured ball path.
        downward = np.sqrt(disc)
        angle = float(np.rad2deg(np.arctan2(downward, np.linalg.norm(velocity[:2]))))
        time = (vz + downward) / GRAVITY
        crossing = position[:2] + time * velocity[:2]
        error = float(100 * np.linalg.norm(crossing))
    angular = np.empty(3)
    mj.mju_rotVecQuat(angular, state[-3:], state[39:43])
    direction = rotation(np.deg2rad(spot.angle))
    result = {
        "release_height_m": float(position[2]),
        "release_speed_m_s": float(np.linalg.norm(velocity)),
        "backspin_rad_s": float(-angular[:2] @ direction[:, 1]),
        "free_radial_cm": error,
        "free_entry_deg": angle,
    }
    if components:
        local = None if crossing is None else 1000 * crossing @ rotation(spot.yaw)
        result.update(
            free_forward_mm=None if local is None else float(local[0]),
            free_lateral_mm=None if local is None else float(local[1]),
        )
    return result


def _actuator_metrics(model, rates, efforts):
    """Record peak rate and the longest continuous clamp on one actuator."""
    relative = np.abs(rates) / SPEED
    step, joint = np.unravel_index(relative.argmax(), relative.shape)
    ratio = np.abs(efforts) / model.actuator_forcerange[:, 1]
    clamped = ratio >= 1.0 - 1e-9
    # One padded row per motor, so a burst cannot straddle two motors.
    edges = np.diff(np.pad(clamped.T.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    ids, starts = np.nonzero(edges == 1)
    _, ends = np.nonzero(edges == -1)
    duration = 0.0
    name = None
    if len(ids):
        longest = int((ends - starts).argmax())
        duration = float((ends[longest] - starts[longest]) * DT * 1000)
        name = model.actuator(int(ids[longest])).name
    return {
        "speed_fraction": float(relative[step, joint]),
        "peak_speed_joint": model.actuator(int(joint)).name,
        "peak_speed_s": float(step * DT),
        "torque_fraction": float(ratio.max()),
        "longest_saturation_ms": duration,
        "longest_saturation_joint": name,
        "saturated_joints": int(clamped.any(axis=0).sum()),
    }


def actuator_demand(model, states, controls):
    """Return the signed PD torque requested before clamping, in N·m."""
    q = states[:-1, 7:36]
    v = states[:-1, NQ + 6 : NQ + 35]
    kp = model.actuator_gainprm[:, 0]
    kv = -model.actuator_biasprm[:, 2]
    return (controls - q) * kp - v * kv


def _demand_metrics(model, states, controls, efforts):
    """Measure what each servo requested, including the part lost to clipping."""
    demand = actuator_demand(model, states, controls)
    lower, upper = model.actuator_forcerange.T
    if not np.allclose(np.clip(demand, lower, upper), efforts, rtol=0, atol=1e-9):
        raise ArithmeticError("PD demand does not reproduce measured actuator forces")
    ratio = np.abs(demand) / upper
    tick, joint = np.unravel_index(ratio.argmax(), ratio.shape)
    return {
        "peak_demand_fraction": float(ratio[tick, joint]),
        "peak_demand_joint": model.actuator(int(joint)).name,
        "peak_demand_s": float(tick * DT),
    }


@dataclass
class Replay:
    metrics: dict
    states: np.ndarray
    commands: np.ndarray
    observation: np.ndarray
    late_observation: np.ndarray | None
    estimated_bias: np.ndarray
    net: np.ndarray | None = None
    # Measurements at the beginning of each integrated interval. The final
    # state has no subsequent force sample. Loads stop at the scoring horizon.
    hand_loads_n: np.ndarray | None = None
    arm_gaps_m: np.ndarray | None = None
    foot_loads_n: np.ndarray | None = None
    hand_region_loads_n: np.ndarray | None = None
    hand_patch_loads_n: np.ndarray | None = None


def observation(spot, ball):
    """Both target and measured ball are in the initial stance frame."""
    local = rotation(spot.yaw).T @ (ball[:2] - spot.origin)
    return np.r_[spot.target, local[0], ball[2]]


class _CameraReplay:
    """Independent batch calculation of the packets available by each deadline."""

    def __init__(
        self,
        camera,
        seed,
        hold,
        ball_means,
        joints,
        offset,
        drift,
        sigma,
        encoder_sigma,
    ):
        self.camera = camera
        self.selection = None
        rng = np.random.default_rng([seed, 1])
        errors = rng.normal(size=(LAST, 2)) * sigma
        errors[: ENDS[-2]] = hold[: ENDS[-2], :2]
        # Pair the 500 Hz trial with the dense estimator. Independent residuals
        # around each sampled mean restore the individual frame variances.
        samples = camera.samples
        for tick, mean in zip((ENDS[-1], *samples), ball_means, strict=True):
            window = errors[tick - AVERAGE : tick]
            window += mean - window.mean(0)
        self.errors = (
            errors + offset + np.arange(1, LAST + 1)[:, None] / samples[-1] * drift
        )
        if isinstance(camera, ArmFilter):
            # Keep both arm traces separate, including independent jitter
            # and fixed per-encoder bias. Never synthesize a ball packet.
            joint_rng = np.random.default_rng([seed, 2])
            self.joints = joint_rng.normal(size=(samples[-1], camera.channels))
            self.bias = joint_rng.normal(size=(1, camera.channels)) * 0.25
            self.joints += self.bias
            self.joints *= encoder_sigma
            return
        self.joints = np.zeros((LAST, hold.shape[1] - 2))
        self.joints[: ENDS[-1]] = hold[:, 2:]
        for tick, mean in zip(samples, joints, strict=True):
            self.joints[tick - AVERAGE : tick] = mean

    def packets(self, states, spot, ticks):
        if len(ticks) and ticks[-1] + self.camera.profile.latency >= len(states):
            raise ValueError("Camera packet is still in flight")
        return (
            history(states[ticks], spot)[:, :2] + self.errors[ticks - 1]
            if len(ticks)
            else np.empty((0, 2))
        )

    def estimate(self, states, spot, early=None):
        projection = self.camera.first if early is None else self.camera.late
        measured = self.packets(states, spot, projection.ticks)
        encoders = self.camera.joints(states[1:, 7:36]) + self.joints[: len(states) - 1]
        if self.selection is not None:
            return self.selection.read(self.camera, measured, encoders, early)
        return projection(measured, encoders, early)


def _steering_noise(seed, sigma, sparse, held, late, samples, end=FINAL_TICK):
    """Share one encoder history with the existing first and lift decisions.

    The dense benchmark draws symmetric sensors instead of left/right angles.
    Restore individual noise around those measurements while preserving each
    original sample or window mean. Sparse feedback already has separate arms.
    """
    rng = np.random.default_rng([seed, AIM_TICK])
    noise = rng.normal(size=(AIM_TICK, 29))
    bias = rng.normal(size=29) * 0.25
    noise = np.vstack((noise, rng.normal(size=(end - AIM_TICK, 29))))
    if sparse is not None:
        bias[14:] = sparse.bias[0]
    noise = (noise + bias) * sigma
    if sparse is not None:
        noise[:LOAD_TICK, 14:] = sparse.joints
        return noise

    def match(window, diff):
        window[:, 15:22] += diff[..., :7]
        window[:, 22:29] += diff[..., :7] * [1, -1, -1, 1, -1, 1, -1]
        for ids in ([0, 3, 4], [6, 9, 10]):
            window[:, ids] += diff[..., 7:10]
        window[:, 14] += diff[..., 10]

    if held is not None:
        window = noise[: len(held)]
        match(window, held[:, 2:] - joint_sensors(window))
    for end, mean in zip(samples, late, strict=True):
        window = noise[end - AVERAGE : end]
        match(window, mean - joint_sensors(window).mean(0))
    return noise


def replay(
    m,
    spot: Spot,
    controller=None,
    *,
    offset=(0.0, 0.0, 0.0),
    sensor_error=(0.0, 0.0),
    sensor_drift=(0.0, 0.0),
    delay=0,
    correction=None,
    bias_estimator=None,
    camera_sigma=0.0,
    encoder_sigma=0.0,
    noise_seed=0,
    camera_filter=None,
    encoders=None,
    recovery=None,
    steering=None,
    applied_controls=None,
    record_net=False,
):
    """The controller can only modify joint targets. The ball starts at rest.

    An independent audit can instead supply the exact controls after the
    motor queue. In that case neither the policy nor the queue runs again.
    """
    if type(delay) is not int or not 0 <= delay < DECISION:
        raise ValueError("Invalid control delay")
    encoder_metrics = {}
    if encoders is not None:
        if (
            controller is None
            or any(
                item is not None for item in (correction, bias_estimator, camera_filter)
            )
            or camera_sigma
            or np.any(sensor_error)
            or np.any(sensor_drift)
        ):
            raise ValueError(
                "Encoder-only replay requires a nominal policy and no ball feedback"
            )
        if isinstance(encoders, ArmFilter):
            if not encoders.encoder_only or shot_form(m) != "overhead":
                raise ValueError("Expected overhead feedback without camera packets")
            camera_filter, correction, encoders = encoders, encoders.correction, None
        else:
            rng = np.random.default_rng(noise_seed)
            angle_error = rng.normal(size=(LAST, CHANNELS))
            angle_error += rng.normal(size=(1, CHANNELS)) * 0.25
            angle_error *= encoder_sigma
    if camera_filter is not None and (bias_estimator is not None or correction is None):
        raise ValueError(
            "Sampled camera requires the late policy and replaces bias estimation"
        )
    camera_noise, joints_noise, hold_noise = sensor_noise(
        np.random.default_rng(noise_seed),
        (),
        camera=camera_sigma,
        encoder=encoder_sigma,
        hold=bias_estimator is not None or camera_filter is not None,
    )
    sparse = None
    if camera_filter is not None:
        sparse = _CameraReplay(
            camera_filter,
            noise_seed,
            hold_noise,
            camera_noise,
            joints_noise,
            sensor_error,
            sensor_drift,
            camera_sigma,
            encoder_sigma,
        )
    # The adaptive filter can be selected later, once the held samples
    # arrive. Keep its zero-mean noise separate from the window averages.
    # _CameraReplay adds bias and drift to each individual packet itself.
    camera = camera_noise + sensor_error
    # Linear drift from reset to the last measurement. The exact mean of a
    # linearly varying error occurs at each window's midpoint.
    form = shot_form(m)
    adaptive = form == "adaptive"
    pickups = pickup_actions(controller) if adaptive else {}
    if adaptive and (
        any(
            x is not None
            for x in (
                encoders,
                correction,
                bias_estimator,
                camera_filter,
                None if isinstance(recovery, ArmReturn) else recovery,
                steering,
            )
        )
        or camera_sigma
        or np.any(sensor_error)
        or np.any(sensor_drift)
    ):
        raise ValueError("The adaptive shot uses joint measurements only")
    samples, correction_step = correction_timing(form)
    approach_end = CUP_END if form in MULTI_FINGER else DECISION + WINDOW
    centers = np.array([SENSE.stop - 1, *samples]) - (AVERAGE - 1) / 2
    camera += centers[:, None] / samples[-1] * sensor_drift
    estimated_bias = np.zeros(2)
    if (
        not np.isfinite(camera).all()
        or not np.isfinite(joints_noise).all()
        or not np.isfinite(offset).all()
    ):
        raise ValueError("Shot perturbations must be finite")
    max_correction = 0.0
    q, commands = reference(m)
    if applied_controls is not None:
        if delay or any(
            item is not None
            for item in (
                controller,
                encoders,
                camera_filter,
                correction,
                bias_estimator,
                recovery,
                steering,
            )
        ):
            raise ValueError(
                "Applied controls cannot be combined with a policy or delay"
            )
        applied = np.asarray(applied_controls, dtype=np.float64)
        if (
            applied.shape not in (commands.shape, (STEPS + HOLD_STEPS, m.nu))
            or not np.isfinite(applied).all()
        ):
            raise ValueError(
                "Expected finite controls for the shot and optional settling period"
            )
        commands = applied.copy()
    queued = prepare_pickup(m, commands, pickups)
    horizon = len(commands)
    steer = None
    target = spot.target
    if steering is not None:
        if controller is None or correction is None or shot_form(m) != "overhead":
            raise ValueError("Steering requires an overhead lift controller")
        steer = SteeringState(steering)
        target = steer.target(target)
        steering_noise = _steering_noise(
            noise_seed,
            encoder_sigma,
            sparse,
            hold_noise,
            joints_noise,
            samples,
            len(steer.angles),
        )
    balance = None
    if isinstance(recovery, ArmReturn):
        recovery.apply(m, commands, target)
    elif recovery is not None:
        recovery.check(m)
        balance = Balance(recovery)
        # Keep noise in the launch window unchanged when recovery is enabled.
        rng = np.random.default_rng([noise_seed, RECOVERY_START])
        noise = rng.normal(size=(RECOVERY_LENGTH, m.nu))
        noise += 0.25 * rng.normal(size=m.nu)
        noise *= encoder_sigma
    q[36:39] += offset
    d = mj.MjData(m)
    d.qpos[:] = place(q, spot)
    net = NetTrace(m, horizon, record_net) if m.nflex else None
    states = np.empty((horizon + 1, NQ + NV))
    states[0] = np.concatenate((d.qpos[:NQ], d.qvel[:NV]))
    efforts = np.empty((horizon, m.nu))
    torso = m.body("torso_link").id
    foot_ids = [m.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    feet = np.empty((horizon, 2, 2))
    upright = np.empty(horizon)
    load = np.zeros((horizon, 3))
    # Geometry identifiers determine how we audit the contacts produced by
    # the native solver, independent of the training adjoint.
    ball = m.geom("ball").id
    floor = m.geom("floor").id
    board = m.geom("board").id
    hands = HandTrace(m, STEPS)
    rim = {m.geom(f"rim_{k}").id for k in range(RIM_SEGMENTS)}
    soles = {m.geom(s).id: int(s.startswith("right")) for s in SOLES}
    hit_rim = hit_board = body_contact = self_contact = False
    return_impact = None
    proximity = [m.geom(name).id for name in BODY_CLEARANCE]
    body_gap = 1.0
    torso_geom = m.geom("torso_collision").id
    arm_geoms = (
        [m.geom(name).id for name in ARM_CAPSULES]
        if form in ("overhead", *MULTI_FINGER)
        else []
    )
    arm_gap, closest, gap_tick = 1.0, None, None
    gaps = np.full(horizon, 1.0) if arm_geoms else None
    for k in range(horizon):
        if steer is not None and 1 <= k <= len(steer.angles):
            steer.angles[k - 1] = states[k, 7:36] + steering_noise[k - 1]
        if k in pickups:
            window, action = pickups[k]
            early = grip_history.measure(
                states[: k + 1, 7:36],
                first_step=0,
                sigma=encoder_sigma,
                seed=noise_seed,
                windows=window.windows,
            )
            update_pickup(
                m, commands, action, early, window=window, queued=queued.get(window)
            )
        if adaptive and k == grip_history.READOUT:
            angles = grip_history.measure(
                states[: k + 1, 7:36],
                first_step=0,
                sigma=encoder_sigma,
                seed=noise_seed,
            )
            obs = np.concatenate((target, angles))
            late = None
            if controller is not None:
                update_commands(m, commands, controller(obs))
        if not adaptive and k == SENSE.stop - 1:
            if steer is not None:
                if steering.joint_filter is None or (
                    sparse is None and bias_estimator is None
                ):
                    steer.observe_hold()
                elif sparse is not None:
                    ticks = measured_ticks(sparse.camera)
                    steer.observe_hold(
                        sparse.camera, sparse.packets(states[: k + 1], spot, ticks)
                    )
                else:
                    ticks = measured_ticks(steering.dense)
                    held = (
                        history(states[ticks], spot)[:, :2] + hold_noise[ticks - 1, :2]
                    )
                    held += sensor_error
                    held += ticks[:, None] / samples[-1] * sensor_drift
                    steer.observe_hold(steering.dense, held)
                if steer.noisy and bias_estimator is not None:
                    sparse = _CameraReplay(
                        steering.dense,
                        noise_seed,
                        hold_noise,
                        camera_noise,
                        joints_noise,
                        sensor_error,
                        sensor_drift,
                        camera_sigma,
                        encoder_sigma,
                    )
                    sparse.joints[:] = steering_noise[:LOAD_TICK, 14:]
                    bias_estimator = None
                if sparse is not None and steer.selection is not None:
                    sparse.selection = steer.selection
                    correction = steer.selection.selected(sparse.camera).correction
            if bias_estimator is not None:
                held = history(states[1 : k + 1], spot)
                held += hold_noise
                held[:, :2] += sensor_error
                held[:, :2] += np.arange(1, k + 1)[:, None] / samples[-1] * sensor_drift
                estimated_bias = bias_estimator(held)
                camera -= estimated_bias
            if encoders is not None:
                angles = joint_sensors(states[1 : k + 1, 7:36]) + angle_error[:k]
                obs, preliminary = encoders.initial(target, angles)
            elif sparse is not None:
                reading = sparse.estimate(states[: k + 1], spot)
                if steer is not None:
                    reading = steer.adjust_hold(reading)
                obs = np.r_[target, reading]
            else:
                obs = observation(spot, states[SENSE, 36:39].mean(axis=0))
                obs[:2] = target
                obs[2:] += camera[0]
            if controller is not None:
                update_commands(m, commands, controller(obs))
        if encoders is not None and k == OBSERVE:
            angles = joint_sensors(states[1 : k + 1, 7:36]) + angle_error[:k]
            delta, estimates = encoders.early(
                target, angles, preliminary, commands[DECISION:k]
            )
            scale = apply_encoder_update(m, commands, delta)
            encoder_metrics = {
                "grip_scale": scale,
                "early_adjustment_mm": 1000 * preliminary,
                "estimated_placement_mm": float(estimates[0][0] * 1000),
                "estimated_delay_ticks": float(estimates[1][0]),
                "max_grip_correction_rad": float(np.max(np.abs(delta))) * scale,
            }
        if k == LATE_SAMPLES[-1] and encoders is not None:
            angles = joint_sensors(states[1 : k + 1, 7:36]) + angle_error
            delta = encoders.late(target, angles, estimates)
            scale = apply_encoder_update(m, commands, delta, late=True)
            encoder_metrics["release_scale"] = scale
            max_correction = float(np.max(np.abs(delta))) * scale
            late = None
        elif not adaptive and k == samples[-1] and encoders is None:
            if sparse is None:
                measured = measure_late(states[: k + 1], spot=spot, ends=samples)
                measured[:, :2] += camera[1:]
                measured[:, 2:] += joints_noise
                inputs = measured.ravel()
            else:
                inputs = sparse.estimate(states[: k + 1], spot, obs)
            late = np.concatenate((obs, inputs))
            if correction is not None:
                delta = correction(late)
                scale = apply_lift(m, commands, delta, correction_step, steer)
                max_correction = float(np.max(np.abs(delta))) * scale
        if steer is not None and k == LOAD_TICK:
            steer.redistribute(m, commands, late)
        if steer is not None and k <= steer.last_update:
            steer.update(m, commands, k)
        if steer is not None and k == steer.last_update:
            encoder_metrics.update(steer.metrics())
        if balance is not None and k == FOLLOW:
            support = steer.support if steer is not None else None
            balance.apply_follow(m, commands, support=support)
        if balance is not None and k >= RECOVERY_START:
            measured = d.qpos[7:36] + noise[k - RECOVERY_START]
            commands[k] = balance.step(k, measured)
        d.ctrl[:] = commands[max(0, k - delay)]
        mj.mj_step(m, d)
        states[k + 1, :NQ] = d.qpos[:NQ]
        states[k + 1, NQ:] = d.qvel[:NV]
        if net is not None:
            net.step(d, k)
        efforts[k] = d.actuator_force
        feet[k] = d.xpos[foot_ids, :2]
        upright[k] = d.xmat[torso, 8]
        # Check the actual MuJoCo capsules independently of the training
        # derivative. Transforms belong to the input pose of this step.
        for geom in arm_geoms:
            distance = mj.mj_geomDistance(m, d, torso_geom, geom, 1.0, None)
            if distance < gaps[k]:
                gaps[k] = distance
            if distance < arm_gap:
                arm_gap, closest, gap_tick = distance, geom, k
        if k <= approach_end + delay:
            for geom in proximity:
                body_gap = min(
                    body_gap, mj.mj_geomDistance(m, d, geom, ball, 0.1, None)
                )
        force = d.efc_force
        for contact, ((a, b), idx) in enumerate(
            zip(d.contact.geom, d.contact.efc_address, strict=True)
        ):
            if idx < 0:
                continue
            if a == ball or b == ball:
                other = b if a == ball else a
                # MuJoCo uses -1 for the flex side, not a valid geom ID.
                if other == -1 and net is not None:
                    net.touch(k, force[idx], d.contact.dist[contact])
                    continue
                # The extended stand checks balance and safety, but cannot
                # change a shot's score via a later floor bounce.
                if k >= STEPS:
                    if other not in rim and other not in (floor, board):
                        body_contact = True
                        if return_impact is None:
                            return_impact = {
                                "time_s": k * DT,
                                "body": m.body(int(m.geom_bodyid[other])).name,
                            }
                elif other in hands.pads:
                    load[k, 2] += force[idx]
                    hands.record(d, k, other, force[idx])
                elif other in rim:
                    hit_rim = True
                elif other == board:
                    hit_board = True
                elif other != floor:
                    body_contact = True
                    if other in hands.guards:
                        hands.guard_load[k, hands.guards[other]] += force[idx]
            elif a == floor or b == floor:
                foot = soles.get(b if a == floor else a)
                if foot is not None:
                    load[k, foot] += force[idx]
                else:
                    body_contact = True
            else:
                self_contact = True
    if not np.isfinite(states).all() or np.any(d.warning.number):
        raise ArithmeticError("MuJoCo reported an invalid shot state")
    touches = np.flatnonzero(load[:, 2] > 1e-6)
    if not len(touches) or touches[-1] + 2 > STEPS:
        raise ValueError("Expected a physical release after loaded hand contact")
    release = int(touches[-1] + 1)
    path = states[release : STEPS + 1, 36:39]
    joints = states[:, 7:36]
    margin = min(
        (joints - m.jnt_range[1:30, 0]).min(), (m.jnt_range[1:30, 1] - joints).min()
    )
    slip = 1000 * np.linalg.norm(feet - feet[:1], axis=-1).max()
    tilt = np.degrees(np.arccos(np.clip(upright.min(), -1, 1)))
    if delay:
        commands = np.pad(commands, ((delay, 0), (0, 0)), mode="edge")[:STEPS]
    motors = _actuator_metrics(m, states[:, NQ + 6 : NQ + 35], efforts)
    motors.update(_demand_metrics(m, states, commands, efforts))
    checks = {
        "self_contact": not self_contact,
        "unexpected_body_contact": not body_contact,
        "joint_limit": margin > 0,
        "speed_limit": motors["speed_fraction"] <= 1,
        "torque_limit": motors["torque_fraction"] <= 1 + 1e-9,
        "tilt": tilt < 15,
        "foot_slip": slip < 20,
        "lost_foot_load": load[:, :2].min() > 0,
    }
    violations = [reason for reason, ok in checks.items() if not ok]
    metrics = {
        **asdict(spot),
        **score(
            path, hit_rim=hit_rim, hit_board=hit_board, ball_radius=m.geom_size[ball, 0]
        ),
        **_release(states[release], spot),
        "release_s": release * DT,
        "apex_m": float(path[:, 2].max()),
        "foot_slip_mm": float(slip),
        "foot_min_n": float(load[:, :2].min()),
        "hand_peak_n": float(load[:, 2].max()),
        "hands": hands.metrics(states),
        "first_loaded_s": float(touches[0] * DT),
        "unloaded_steps": int(release - touches[0] - len(touches)),
        "min_body_separation_mm": 1000 * body_gap,
        "tilt_deg": float(tilt),
        "self_contact": self_contact,
        "unexpected_body_contact": body_contact,
        "joint_margin_rad": float(margin),
        **motors,
        **encoder_metrics,
        "motion_valid": not violations,
        "motion_violations": violations,
        "max_correction_rad": max_correction,
        **settling(states[: STEPS + 1]),
    }
    if closest is not None:
        metrics.update(
            min_arm_torso_gap_mm=arm_gap * 1000,
            closest_arm_geom=m.geom(closest).name,
            closest_arm_s=gap_tick * DT,
        )
        if release + round(0.55 / DT) <= horizon:
            metrics["follow_ms"] = follow_metrics(m, states, release * DT)
            metrics["right_hand_turn"] = wrist_turn(m, states, release * DT)
    if balance is not None:
        metrics["ankle_feedback_rad"] = balance.peak
    if horizon > STEPS:
        metrics["post_shot_ball_impact"] = return_impact
    if net is not None:
        metrics["net"] = net.finish(d, states)
    return Replay(
        metrics,
        states,
        commands,
        obs,
        late,
        estimated_bias,
        net.positions if net is not None else None,
        hands.load,
        gaps,
        load[:, :2],
        hands.by_region,
        hands.by_patch,
    )


def settling(states):
    """Motion during the final 100 ms, including any residual sway."""
    end = states[-51:]
    return {
        "tail_base_speed_m_s": float(np.linalg.norm(end[:, 43:46], axis=1).max()),
        "tail_base_rate_rad_s": float(np.linalg.norm(end[:, 46:49], axis=1).max()),
        "tail_arm_rate_rad_s": float(np.abs(end[:, 64:78]).max()),
    }
