"""A single open-loop prior shared by every target, and court coordinates."""

import json
from dataclasses import dataclass
from importlib.resources import files

import numpy as np

from . import grip_history, pickup, relaxed_lift
from .court import NQ, NV, has_net
from .scene import DT, MULTI_FINGER, shot_form

# Time runs from reset. The shot starts with a short loaded hold. The same
# regulated final posture is maintained through the descending rim crossing.
SETTLE = 60
SENSE = slice(71, 91)  # 142–180 ms inclusive, indexed from the initial state
DECISION = SETTLE + 38
WINDOW = 108
STEPS = 950
# The deeper hold needs a longer lift. The same reset and 500 Hz clock
# apply, with a separate command window for this shot.
CUP_START = 164
CUP_END = 304


def command_window(form):
    """First replaceable motor target and number of targets, in physics ticks."""
    if form == "adaptive":
        return grip_history.START, CUP_END - grip_history.START
    if form == "cupped":
        return CUP_START, CUP_END - CUP_START
    return DECISION, WINDOW


@dataclass(frozen=True)
class Spot:
    name: str
    distance: float
    angle: float
    aim_error: float = 0.0

    def __post_init__(self):
        if (
            not np.isfinite([self.distance, self.angle, self.aim_error]).all()
            or self.distance <= 0
        ):
            raise ValueError("A shot requires a positive range and finite angles")

    @property
    def yaw(self):
        return np.deg2rad(self.angle - self.aim_error)

    @property
    def target(self):
        a = np.deg2rad(self.aim_error)
        return self.distance * np.array([np.cos(a), np.sin(a)])

    @property
    def origin(self):
        a = np.deg2rad(self.angle)
        return -self.distance * np.array([np.cos(a), np.sin(a)])


# Distances and names follow the visible shot labels. Except for R-Elbow,
# the bearings approximate the court layout in the illustrative video.
SPOTS = (
    Spot("L-Baseline", 2.25, 62),
    Spot("L-ShortWing", 2.05, 46),
    Spot("L-MidWing", 2.35, 32),
    Spot("L-Elbow", 2.15, 16),
    Spot("Free-Throw", 2.00, 0),
    Spot("R-Elbow", 2.20, -16),
    Spot("R-MidWing", 2.40, -32),
    Spot("R-Baseline", 2.25, -62),
    Spot("L-DeepCorner", 2.75, 62),
    Spot("L-DeepWing", 2.95, 44),
    Spot("L-Slot", 3.10, 22),
    Spot("Top-Key-L", 3.20, 6),
    Spot("Top-Key-R", 3.15, -6),
    Spot("R-Slot", 3.05, -22),
    Spot("R-DeepWing", 2.90, -44),
    Spot("R-DeepCorner", 2.75, -62),
)


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def place(qpos, spot):
    """Place the ready pose on court. Initial velocities are always zero."""
    q = qpos.copy()
    R = rotation(spot.yaw)
    c, s = np.cos(spot.yaw / 2), np.sin(spot.yaw / 2)
    for i in (0, 36):
        q[i : i + 2] = spot.origin + R @ q[i : i + 2]
        w, x, y, z = q[i + 3 : i + 7]
        q[i + 3 : i + 7] = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
    return q


def _motion_file(model):
    form = shot_form(model)
    name = "throw.json" if form == "two-hand" else f"{form}.json"
    return files(__package__).joinpath(name)


def reference(m):
    """Load the fixed inverse-dynamics PD targets, in radians at 500 Hz."""
    source = _motion_file(m)
    raw = json.loads(source.read_text(encoding="utf-8"))
    frames = 326 if shot_form(m) in MULTI_FINGER else 223
    qpos = np.array(raw["qpos"], dtype=np.float64)
    motion = np.array(raw["targets"], dtype=np.float64)
    # The first accelerating setpoint may differ from static gravity support.
    hold = np.array(raw["hold"], dtype=np.float64) if "hold" in raw else None
    if (
        m.nu != 29
        or ((m.nq, m.nv) != (NQ, NV) and not has_net(m))
        or m.opt.timestep != DT
        or raw["dt"] != DT
        or raw["joints"] != [m.actuator(i).name for i in range(m.nu)]
        or qpos.shape != (NQ,)
        or motion.shape != (frames, m.nu)
        or (hold is not None and (hold.shape != (m.nu,) or not np.isfinite(hold).all()))
        or not np.all(np.isfinite(qpos))
        or not np.all(np.isfinite(motion))
    ):
        raise ValueError("Incompatible G1 model or throw reference")
    controls = np.pad(
        motion, ((SETTLE, STEPS - SETTLE - len(motion)), (0, 0)), mode="edge"
    )
    if hold is not None:
        controls[:SETTLE] = hold
    pickup.apply(m, qpos, controls[:SETTLE])
    relaxed_lift.apply(m, qpos, controls)
    if m.nq > NQ:
        qpos = np.concatenate((qpos, m.qpos0[NQ:]))
    return qpos, controls


def contract(model):
    """Compatibility fields shared by training checkpoints and inference bundles."""
    from hashlib import sha256

    from .hand_geometry import hand_contract
    from .scene import G1_SHA256

    form = shot_form(model)
    start, length = command_window(form)
    opening = pickup.program(model)
    return {
        "schema_version": 1,
        "task": "g1-basketball",
        "g1_sha256": G1_SHA256,
        **({"free_start": opening} if opening is not None else {}),
        **relaxed_lift.contract(model),
        **hand_contract(model),
        # Preserve the original two-hand manifest byte for byte.
        **({"form": form} if form != "two-hand" else {}),
        "motion_sha256": sha256(_motion_file(model).read_bytes()).hexdigest(),
        "control_period_s": DT,
        **(
            grip_history.contract(model)
            if form == "adaptive"
            else {
                "observation_m": [
                    "hoop_forward",
                    "hoop_left",
                    "mean_ball_forward",
                    "mean_ball_height",
                ],
                "observation_steps": [SENSE.start, SENSE.stop - 1],
            }
        ),
        "decision_step": start,
        "window_steps": length,
        "joint_targets_rad": [model.actuator(i).name for i in range(model.nu)],
    }


# A second opportunity to correct range just before release. Sensor ticks
# count states, with the initial state at tick zero and each step 2 ms.
LATE_SAMPLES = (128, 173)
CORRECTION_STEP = 181
# The right hand unloads earlier. Observe the rise while friction is already
# visible in the wrists and leave the same 16 ms inference lead.
LIFT_SAMPLES = (110, 130)
LIFT_STEP = 138
TAIL = DECISION + WINDOW - CORRECTION_STEP
AVERAGE = SENSE.stop - SENSE.start
LATE_FIELDS = (
    "ball_forward_m",
    "ball_height_m",
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
    "hip_pitch",
    "knee",
    "ankle_pitch",
    "waist_pitch",
)
LATE_INPUTS = 4 + len(LATE_SAMPLES) * len(LATE_FIELDS)


def correction_timing(form):
    return (
        (LIFT_SAMPLES, LIFT_STEP)
        if form == "overhead"
        else (LATE_SAMPLES, CORRECTION_STEP)
    )


def correction_contract(form="two-hand"):
    ends, step = correction_timing(form)
    return {
        "window_ends": list(ends),
        "average_steps": AVERAGE,
        "fields_per_window": list(LATE_FIELDS),
        "prepend_first_observation": True,
        "apply_step": step,
        "delta_steps": DECISION + WINDOW - step,
    }


def sample_vector(data, width, name):
    data = np.asarray(data, dtype=np.float64)
    if data.shape != (width,) or not np.isfinite(data).all():
        raise ValueError(f"Expected {width} finite values for {name}")
    return data


def joint_sensors(joints):
    """Mirror right-side encoders into the left frame and average the pair."""
    arms = (joints[..., 15:22] + joints[..., 22:29] * [1, -1, -1, 1, -1, 1, -1]) * 0.5
    legs = (joints[..., [0, 3, 4]] + joints[..., [6, 9, 10]]) * 0.5
    return np.concatenate((arms, legs, joints[..., 14:15]), axis=-1)


def measure_late(states, *, first_step=0, spot=None, ends=LATE_SAMPLES):
    """Window means of ball coordinates and symmetric joint positions.

    Accept either one trajectory or a batch, optionally starting part way
    into the shot. No velocity, contact force or future sample is required.
    """
    samples = []
    for tick in ends:
        end = tick - first_step + 1
        if end < AVERAGE or end > states.shape[-2]:
            raise ValueError("Missing pre-release observations")
        mean = states[..., end - AVERAGE : end, :].mean(axis=-2)
        ball = mean[..., [36, 38]].copy()
        if spot is not None:
            ball[..., 0] = (mean[..., 36:38] - spot.origin) @ rotation(spot.yaw)[:, 0]
        samples.append(np.concatenate((ball, joint_sensors(mean[..., 7:36])), axis=-1))
    return np.stack(samples, axis=-2)


def sensor_noise(rng, shape, *, camera=0.0, encoder=0.0, hold=False):
    """Simulate the mean of independent per-tick noise, plus joint bias."""
    count = len(LATE_SAMPLES)
    camera_error = rng.normal(size=(*shape, 1 + count, 2)) * camera / np.sqrt(AVERAGE)
    joint_error = rng.normal(size=(*shape, count, 11)) * encoder / np.sqrt(AVERAGE)
    bias = rng.normal(size=(*shape, 1, 11)) * (encoder * 0.25)
    joint_error += bias
    history_error = None
    if hold:
        history_error = rng.normal(size=(*shape, SENSE.stop - 1, len(LATE_FIELDS)))
        history_error[..., :2] *= camera
        history_error[..., 2:] *= encoder
        history_error[..., 2:] += bias
        # Share the exact early observation with the first policy.
        history_error[..., -AVERAGE:, :2] = camera_error[..., :1, :]
    return camera_error, joint_error, history_error
