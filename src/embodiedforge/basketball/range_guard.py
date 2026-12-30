"""Additional reach on long, oblique throws with noisy encoder-only feedback.

The right hand shoots. On one side the steering correction uses the remaining
travel of wrist roll. On the other side repeated lateral requests can leave
the arc too low. The second intervention is learned on these rare throws.
"""

import io
from dataclasses import dataclass

import numpy as np

from .arm_sensors import KNEES
from .grip import CENTER, limit_grip
from .plan_guard import END, RIGHT
from .trim import APPLY, ROLL, WAIST

START = 168
TARGET = 391
SCALES = TARGET + 2
PLAN = SCALES + 6
WRIST = PLAN + 14 * 7
SIZE = WRIST + 20
REQUESTS = (313, 314, 387, 388, 389, 390)
LIMITS = np.array([0.36, 0.12, 0.254, 0.10, 0.163, 0.074])
HEIGHT = 3.42
INTERACTIONS = np.triu_indices(17)
BIAS = 0.00038
NOISE = 0.50


def contract():
    return dict(
        encoder_only=True,
        joint_rms_mrad=NOISE,
        hold_offset_m=-BIAS,
        independent_roll_from=APPLY,
        arm_window=[START, END],
        height_m=HEIGHT,
        observed_through=166,
        compute_at=167,
        pulse_gain=1.23,
        bearing_gain=0.70,
        extra_lateral_gain=1.5,
    )


def eligible(selection):
    return (
        selection is not None
        and selection.off_axis
        and selection.joint_mrad >= NOISE
        and (not selection.count or selection.rejected)
    )


def hold(target, reading):
    """Taper the grip prior with measured range and negative yaw error."""
    yaw = -np.rad2deg(np.arctan2(target[1], target[0]))
    weight = np.clip((yaw - 2.7) / 1.3, 0, 1)
    weight *= np.clip((np.hypot(*target) - 2.8) / 0.18, 0, 1)
    if not weight:
        return reading
    return limit_grip(reading - np.array([BIAS * weight, 0.0]))


def roll_limit(model, plan, change):
    """Separate wrist roll at the final decision, retaining other limits."""
    lower, upper = model.jnt_range[1 + ROLL]
    if not np.isfinite(change[:, ROLL]).all():
        raise ValueError("Invalid wrist roll correction")
    proposed = plan[:, ROLL] + change[:, ROLL]
    outside = (proposed < lower) | (proposed > upper)
    if not outside.any():
        return change
    result = change.copy()
    result[outside, ROLL] = (
        np.clip(proposed[outside], lower, upper) - plan[outside, ROLL]
    )
    return result


def readings(state, commands):
    """Use history through 166 and the queued plan immediately after 167."""
    return np.concatenate(
        (
            state.tracked,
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
            commands[148:190:3, RIGHT:].ravel(),
            commands[168:188, ROLL],
        )
    )


def selected(x):
    """Keep both the roll-limited side and the recurrent lateral demands."""
    y = x[:, TARGET + 1]
    return ((y < 0) & (x[:, SCALES + 2] < 0.99999)) | (
        (y > 0) & (x[:, 314] > 0.056) & (x[:, 388] > 0.025) & (x[:, 390] > 0)
    )


def confidence(x):
    """Ramp in only on sustained positive lateral error at long range."""
    forward = x[:, TARGET]
    return (
        np.clip((forward - 2.925) / 0.10, 0, 1)
        * np.clip(
            (x[:, TARGET + 1] / np.maximum(forward, 1.0e-6) - 0.061) / 0.013, 0, 1
        )
        * np.clip(
            np.minimum.reduce(
                (
                    (x[:, 314] - 0.056) / 0.055,
                    (x[:, 388] - 0.025) / 0.055,
                    x[:, 390] / 0.06,
                )
            ),
            0,
            1,
        )
    )


def features(x):
    requests = x[:, REQUESTS] / LIMITS
    demand = np.maximum(0, abs(requests) - 0.82) * np.sign(requests)
    side = np.sign(x[:, TARGET + 1])
    knee = np.mean(x[:, [127, 130]], axis=1)
    lag = (np.argmin(abs(knee[:, None] - KNEES), axis=1) - 5) / 5
    grip = (x[:, 2] - CENTER[0] + 0.64 * (x[:, 3] - CENTER[1])) * 1000
    roll = x[:, WRIST:].min(1) + 1.9722
    factors = np.column_stack(
        (
            side,
            (abs(x[:, TARGET + 1]) - 0.23) * 15,
            (x[:, TARGET] - 3.05) * 6,
            lag,
            grip,
            roll,
            x[:, SCALES],
            x[:, SCALES + 2 : PLAN],
            requests,
        )
    )
    i, j = INTERACTIONS
    return np.column_stack(
        (factors, demand, demand * side[:, None], factors[:, i] * factors[:, j], x)
    )


@dataclass(frozen=True)
class RangeGuard:
    forecast: np.ndarray
    pulse: np.ndarray

    def __post_init__(self):
        if (
            self.forecast.shape != (features(np.zeros((1, SIZE))).shape[1] + 1, 3)
            or self.pulse.shape != (END - START, 29)
            or any(
                x.dtype != np.float64 or not np.isfinite(x).all()
                for x in (self.forecast, self.pulse)
            )
            or self.pulse[:, :WAIST].any()
            or self.pulse[:, ROLL].any()
            or self.pulse[-1].any()
        ):
            raise ValueError("Invalid long-range calibration")

    def correction(self, state, commands):
        if state.measured[1] <= 0 or state.request[1] <= 0:
            return None
        x = readings(state, commands)[None]
        strength = confidence(x)[0]
        if not strength:
            return None
        error = -(
            self.forecast[0] + np.einsum("i,ij->j", features(x)[0], self.forecast[1:])
        )
        _, side, height = np.clip(error, [-0.165, -0.09, 0], [0.135, 0.09, 0.15])
        strength *= np.clip((height + side - 0.020) / 0.115, 0, 1)
        if not strength:
            return None
        return strength * (1.23 * self.pulse + 0.70 * state.off_axis.commands[2:])

    @staticmethod
    def lateral_gain(request):
        """Allow more lateral reach only for two large simultaneous requests."""
        lateral = np.clip((request[1] - 0.021) / 0.022, 0, 1)
        forward = np.clip((request[0] + 0.005) / 0.060, 0, 1)
        return 1 + 1.5 * lateral * forward

    def payload(self, parent):
        buf = io.BytesIO()
        np.savez_compressed(
            buf, parent=parent, forecast=self.forecast, pulse=self.pulse
        )
        return buf.getvalue()

    @classmethod
    def load(cls, payload, parent):
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if (
                set(data.files) != {"forecast", "pulse", "parent"}
                or data["parent"].item() != parent
            ):
                raise ValueError(
                    "Long-range feedback requires its original trim policy"
                )
            result = cls(data["forecast"], data["pulse"])
        result.forecast.flags.writeable = result.pulse.flags.writeable = False
        return result
