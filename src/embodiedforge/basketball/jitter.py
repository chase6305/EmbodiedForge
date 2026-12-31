"""Causal aim correction for high encoder jitter and a delayed throw.

Small regressors predict flight error relative to the *measured* basket.
The fitted arm directions convert that estimate to a short pulse.
The runtime has no access to the simulated delay, ball velocity or motor loads.
"""

import io
from dataclasses import dataclass

import numpy as np

from . import range_guard
from .arm_sensors import bins
from .grip import CENTER, HOLD, PHASES, identify_phase
from .spin import parent_id
from .trim import APPLY, ROLL, WAIST

FIRST = 173
STOP = 193
WIDTH = 998
RANK = 20
PRODUCTS = np.triu_indices(RANK)
NEAR_RANK = 32
NEAR_PRODUCTS = np.triu_indices(NEAR_RANK)
TRANSITION = (2.92, 3.07)
GRIP_SHRINK = 0.04
FORWARD_SHRINK = 0.80
GRIP_LIMIT = 0.0019
GRIP_RMS = (0.75, 0.90)
GRIP_PHASE = (7, 10)
GAIN = (0.96, 0.98)
MAX_CHANGE = 0.046
MAX_STEP = 0.010
MIN_PHASE = APPLY - FIRST - 2  # First nonzero command is 174.
NOISE = (0.50, 1.15)
DISTANCE = (1.98, 3.22)
MAX_YAW = 5.55
# Standard range features plus 12 recent, 11 phase-aligned and 15 early
# bins of the 15 measured upper-body angles. The intercept is separate.
REACH_WIDTH = range_guard.SIZE + 17 + 12 + len(range_guard.INTERACTIONS[0]) + 38 * 15
REACH_GAIN_M = 0.215
# Use the trained full pulse as an upper bound. Extrapolating its amplitude
# can exhaust wrist yaw speed even when the estimated miss is very large.
REACH_CAP = 1.0
REACH_RAMP = 0.04


def contract(near=False, adaptive=False):
    result = dict(
        kind="g1-overhead-jitter-v1",
        observed_through=FIRST,
        resume_at=APPLY,
        stop_before=STOP,
        min_phase=MIN_PHASE,
        joint_rms_mrad=list(NOISE),
        distance_m=list(DISTANCE),
        max_yaw_deg=MAX_YAW,
        max_change_rad=MAX_CHANGE,
        max_step_rad=MAX_STEP,
        gain=list(GAIN),
        fallback_roll=True,
        opposite_reach=dict(
            observed_through=166,
            apply_from=range_guard.START,
            lift_gain=0.91,
            bearing_gain=-0.68,
        ),
    )
    if near:
        result.update(
            kind="g1-overhead-jitter-v2",
            near_rank=NEAR_RANK,
            near_blend_m=list(TRANSITION),
            grip=dict(
                observed_through=HOLD,
                shrink=GRIP_SHRINK,
                forward_shrink=FORWARD_SHRINK,
                limit_m=GRIP_LIMIT,
                joint_rms_mrad=list(GRIP_RMS),
                phase=list(GRIP_PHASE),
            ),
        )
    if adaptive:
        if not near:
            raise ValueError("Adaptive reach requires near-range compensation")
        result.update(
            kind="g1-overhead-jitter-v3",
            reach_forecast=dict(
                width=REACH_WIDTH,
                observed_through=166,
                min_phase=MIN_PHASE,
                gain_m=REACH_GAIN_M,
                max_scale=REACH_CAP,
                ramp=REACH_RAMP,
            ),
        )
    return result


def near_weight(target):
    start, stop = TRANSITION
    return max(0.0, min(1.0, (stop - np.hypot(*target)) / (stop - start)))


def in_domain(state):
    if not state.noisy or state.selection is None:
        return False
    if not NOISE[0] <= state.selection.joint_mrad <= NOISE[1]:
        return False
    x, y = state.measured
    return (
        DISTANCE[0] <= np.hypot(x, y) <= DISTANCE[1]
        and abs(np.degrees(np.arctan2(y, x))) <= MAX_YAW
    )


def reach_readings(early, angles, phase):
    """Forecast the unassisted flight from data available before tick 167."""
    arm = angles[:166, WAIST:]
    return np.concatenate(
        (
            early,
            arm[106:].reshape(12, 5, 15).mean(1).ravel(),
            arm[101 + phase : 156 + phase].reshape(11, 5, 15).mean(1).ravel(),
            arm[:105].reshape(15, 7, 15).mean(1).ravel(),
        )
    )


def reach_scale(estimate, strength):
    need = max(0.0, min(REACH_CAP, -float(estimate.sum()) / REACH_GAIN_M))
    return need * min(1.0, strength / REACH_RAMP)


def opposite_reach(state, commands):
    """Recover a short throw when lateral demand persists against negative yaw.

    The three requests must all approach their limits. Require a forward
    request *and* a consistent flight forecast before using the existing
    learned lift with part of the opposite bearing motion. The caller
    reapplies the load guard to the updated command queue.
    """
    if state.measured[1] >= -0.128 or not in_domain(state):
        return None
    x = range_guard.readings(state, commands)
    demand = x[list(range_guard.REQUESTS)] / range_guard.LIMITS

    def ramp(value, low, high):
        return max(0.0, min(1.0, (value - low) / (high - low)))

    forward, lateral = state.measured
    strength = (
        ramp(forward, 2.90, 3.065)
        * ramp(-lateral, 0.128, 0.195)
        * ramp(demand[1::2].min(), 0.93, 0.995)
        * ramp(demand[-2], 0.49, 0.59)
    )
    if not strength:
        return None
    guard = state.policy.reach
    early = range_guard.features(x[None])[0]
    short, side, low = -(guard.forecast[0] + early @ guard.forecast[1:])
    strength *= (
        ramp(low + side, 0.010, 0.035)
        * ramp(side, 0.0, 0.006)
        * ramp(short, -0.004, 0.035)
    )
    if not strength:
        return None
    fitted = state.policy.jitter
    if fitted is not None and fitted.adaptive:
        phase = phase_index(state)
        if phase >= MIN_PHASE:
            # The range guard is the detector. The fitted estimator sees
            # the queue *without* this pulse and only adjusts its magnitude.
            features = reach_readings(early, state.angles, phase)
            w = fitted.reach_weights
            estimate = w[0] + features @ w[1:]
            strength = reach_scale(estimate, strength)
            state.reach_prediction = (estimate, strength)
            if not strength:
                return None
    return strength * (0.91 * guard.pulse - 0.68 * state.off_axis.commands[2:])


def phase_index(state):
    filt = state.policy.joint_filter
    arm = bins(filt.joints(state.angles[:HOLD]))
    return identify_phase(arm, filt.first.noisy.phases)


def adjust_grip(state, reading):
    """Regularize the encoder estimate when there is no reliable ball track.

    With late motion and a noisy grip estimate, overestimating forward
    placement can exhaust elbow torque during the subsequent lift. Use
    only the initial arm samples and the same displacement as the actor.
    """
    if state.off_axis is None or not in_domain(state):
        return reading
    mix = near_weight(state.measured)
    if not mix:
        return reading
    phase = phase_index(state)
    if phase < MIN_PHASE:
        return reading

    def ramp(value, bounds):
        low, high = bounds
        return max(0.0, min(1.0, (value - low) / (high - low)))

    risk = ramp(state.selection.joint_mrad, GRIP_RMS) * ramp(phase, GRIP_PHASE)
    grip = reading[0] - CENTER[0] + 0.64 * (reading[1] - CENTER[1])
    shift = min(GRIP_LIMIT, FORWARD_SHRINK * risk * max(grip, 0.0))
    shift += GRIP_SHRINK * (grip - shift)
    return reading - np.array([mix * np.clip(shift, -GRIP_LIMIT, GRIP_LIMIT), 0.0])


def readings(state, commands, phase):
    """Use the available plan and joint samples 1..173, numbered from one."""
    hold = state.selection
    recent = state.angles[107:FIRST, WAIST:]
    aligned = recent[phase : phase + 56].reshape(14, 4, 15).mean(1)
    return np.concatenate(
        (
            state.tracked,
            [0.1 * phase],
            recent[-7:].mean(0),
            commands[167:171, 22:].ravel(),
            state.request,
            state.measured,
            [
                state.scale,
                state.lift_scale,
                state.bearing_scale,
                state.peak,
                state.lift_effort_peak,
                state.plan_peak,
            ],
            commands[148:190:3, 22:].ravel(),
            commands[168:188, ROLL],
            state.adjustments[0],
            [
                state.independent_roll,
                state.range_peak,
                hold.joint_mrad,
                hold.count,
                hold.rejected,
                hold.residual_mm or 0.0,
                phase,
                state.off_axis is not None,
            ],
            commands[165:196, 22:].ravel(),
            aligned.ravel(),
        )
    )


def basis(target):
    x = (target[..., 0] - 2.6) / 0.6
    return np.stack((np.ones_like(x), x, x**2 - 1 / 3, target[..., 1] / 0.25), axis=-1)


@dataclass
class Pulse:
    estimate: np.ndarray
    delta: np.ndarray
    previous: np.ndarray
    phase: int
    scale: float = 1.0
    near_weight: float = 0.0

    def start(self, model, commands):
        from .residual import add_residual

        self.scale = add_residual(
            model, commands[FIRST:APPLY], self.delta[: APPLY - FIRST]
        )

    def finish(self, model, commands):
        from .residual import add_residual

        tail = self.delta[APPLY - FIRST :] * self.scale
        self.scale *= add_residual(model, commands[APPLY:STOP], tail)


@dataclass(frozen=True)
class Jitter:
    projection: np.ndarray
    products: np.ndarray
    directions: np.ndarray
    near_projection: np.ndarray | None = None
    near_products: np.ndarray | None = None
    near_directions: np.ndarray | None = None
    reach_weights: np.ndarray | None = None

    @property
    def adaptive(self):
        return self.reach_weights is not None

    @property
    def near(self):
        return self.near_projection is not None

    def __post_init__(self):
        if self.adaptive and not self.near:
            raise ValueError("Adaptive reach requires near-range compensation")
        if any(
            (v is not None) != self.near
            for v in (self.near_products, self.near_directions)
        ):
            raise ValueError("Incomplete near-range compensation")
        shapes = [
            (self.projection, (2, WIDTH + 1, RANK + 2)),
            (self.products, (2, len(PRODUCTS[0]), 2)),
            (self.directions, (2, 8, STOP - FIRST, 29)),
        ]
        if self.near:
            shapes.extend(
                (
                    (self.near_projection, (WIDTH + 1, NEAR_RANK + 2)),
                    (self.near_products, (len(NEAR_PRODUCTS[0]), 2)),
                    (self.near_directions, (8, STOP - FIRST, 29)),
                )
            )
        if self.adaptive:
            shapes.append((self.reach_weights, (REACH_WIDTH + 1, 2)))
        for array, shape in shapes:
            if (
                not isinstance(array, np.ndarray)
                or array.dtype != np.float64
                or array.shape != shape
                or not np.isfinite(array).all()
            ):
                raise ValueError("Invalid jitter compensation data")
        du = (
            self.directions
            if not self.near
            else np.concatenate((self.directions, self.near_directions[None]))
        )
        if (
            du[:, :, (0, -1)].any()
            or du[..., :WAIST].any()
            or du[..., ROLL].any()
            or np.abs(du).max() > 2
        ):
            raise ValueError("Invalid jitter compensation support")

    def predict(self, x, side, *, near=False):
        a = self.near_projection if near else self.projection[side]
        y = x @ a[1:] + a[0]
        z = y[..., 2:].clip(-4, 4)
        i, j = NEAR_PRODUCTS if near else PRODUCTS
        terms = self.near_products if near else self.products[side]
        return y[..., :2] + (z[..., i] * z[..., j]) @ terms

    def correction(self, target, estimate, side, *, near=False):
        # Shortening an already flat arc can cost rim clearance. Limit the
        # rearward request separately before the distance-dependent mapping.
        q = -estimate.clip(-0.18, 0.18)
        if q[0] < 0:
            q[0] = max(-0.021, 0.62 * q[0])
        a = np.outer(GAIN[side] * q, basis(target)).ravel()
        motion = self.near_directions if near else self.directions[side]
        du = (a @ motion.reshape(8, -1)).reshape(-1, 29)
        peak = np.abs(du).max() / MAX_CHANGE
        slew = np.abs(np.diff(du, axis=0)).max() / MAX_STEP
        return du / max(1.0, peak, slew)

    def choose(self, state, commands):
        if not in_domain(state):
            return None
        phase = phase_index(state)
        if not MIN_PHASE <= phase < PHASES:
            return None
        side = int(state.off_axis is not None)
        x = readings(state, commands, phase)
        mix = near_weight(state.measured) if self.near and side else 0.0
        estimate = self.predict(x, side, near=mix == 1)
        change = self.correction(state.measured, estimate, side, near=mix == 1)
        if 0 < mix < 1:
            # Interpolate complete bounded pulses. Both the amplitude and
            # slew limits survive a convex combination with a fixed weight.
            y = self.predict(x, side, near=True)
            du = self.correction(state.measured, y, side, near=True)
            estimate += mix * (y - estimate)
            change += mix * (du - change)
        return Pulse(
            estimate, change, commands[FIRST:APPLY].copy(), phase, near_weight=mix
        )

    def payload(self, manifest):
        stream = io.BytesIO()
        extra = {}
        if self.near:
            extra.update(
                near_projection=self.near_projection,
                near_products=self.near_products,
                near_directions=self.near_directions,
            )
        if self.adaptive:
            extra["reach_weights"] = self.reach_weights
        np.savez_compressed(
            stream,
            parent=parent_id(manifest),
            projection=self.projection,
            products=self.products,
            directions=self.directions,
            **extra,
        )
        return stream.getvalue()

    @classmethod
    def load(cls, payload, manifest):
        names = ("projection", "products", "directions")
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if "near_projection" in data.files:
                names += ("near_projection", "near_products", "near_directions")
            if "reach_weights" in data.files:
                names += ("reach_weights",)
            if (
                set(data.files) != {"parent", *names}
                or len(data.files) != 1 + len(names)
                or data["parent"].shape != ()
                or data["parent"].item() != parent_id(manifest)
            ):
                raise ValueError(
                    "Jitter compensation requires its original hold and steering"
                )
            result = cls(**{name: data[name] for name in names})
        for name in names:
            getattr(result, name).flags.writeable = False
        return result
