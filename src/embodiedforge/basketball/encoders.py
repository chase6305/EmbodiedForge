"""Joint-only feedback for the G1 shot, with no learner dependency at runtime."""

from dataclasses import dataclass, fields
from itertools import combinations_with_replacement

import numpy as np

from .motion import (
    CORRECTION_STEP,
    DECISION,
    LATE_FIELDS,
    LATE_SAMPLES,
    SENSE,
    TAIL,
    WINDOW,
    joint_sensors,
)

# At each deadline eight ticks remain before the first affected motor command.
OBSERVE = 130
APPLY = 138
LAST = LATE_SAMPLES[-1]
BIN = 5
CHANNELS = len(LATE_FIELDS) - 2
DELAY_TICKS = tuple(range(11))
MAX_GRIP_M = 0.0032
MAX_RANGE_M = 0.15
GRIP_UNIT_M = 0.003
KNOT = 1.08
EARLY_WIDTH = 14 + OBSERVE // BIN * CHANNELS
HOLD = SENSE.stop - 1
HOLD_WIDTH = HOLD // BIN * CHANNELS
COMMAND_TICKS = (3, 10, 17, 24, 31)
RESPONSE_WIDTH = EARLY_WIDTH + 3 + len(COMMAND_TICKS) * CHANNELS
OUTER_M = 0.0053
JITTER_RAD = 0.00018
ENDS = (20, 40, 60, 80, 100, 115, 127, 135, 143, 151, 159, 167, LAST)
POWERS = np.array(list(combinations_with_replacement(range(5), 4)))
LATE_WIDTH = len(POWERS) + len(ENDS) * CHANNELS * 10


def encoder_contract(wide=False):
    result = {
        "version": 1,
        "fields": list(LATE_FIELDS[2:]),
        "first_tick": 1,
        "observe_ticks": [OBSERVE, LAST],
        "apply_ticks": [APPLY, CORRECTION_STEP],
        "delay_ticks": list(DELAY_TICKS),
        "max_grip_m": MAX_GRIP_M,
        "max_range_m": MAX_RANGE_M,
    }
    if wide:
        result.update(
            hold_tick=HOLD, hold_apply=DECISION, outer_m=OUTER_M, jitter_rad=JITTER_RAD
        )
    return result


def hold_features(samples):
    if samples.shape[1:] != (HOLD, CHANNELS):
        raise ValueError("Incomplete hold measurements")
    return (
        samples.reshape(len(samples), -1, BIN, CHANNELS)
        .mean(2)
        .reshape(len(samples), -1)
        * 1000
    )


def nominal_input(target, center, preliminary, projection):
    """Project initial placement to the actor's effective hold displacement."""
    shift = preliminary * (projection[0] + projection[1] * preliminary)
    virtual = center + np.column_stack((shift, np.zeros_like(shift)))
    return np.column_stack((target, virtual))


def response_features(target, samples, preliminary, commands):
    # The measured joints now depend on the first 32 commands. Include a
    # sample of those known commands to distinguish effort from contact.
    x = preliminary / 0.005
    known = joint_sensors(commands[:, COMMAND_TICKS]).reshape(len(samples), -1)
    return np.column_stack((x, x * x, x**3, known, grip_features(target, samples)))


def grip_features(target, samples):
    """At 260 ms use the target and nonoverlapping 10 ms bins in mrad."""
    if samples.shape != (len(target), OBSERVE, CHANNELS):
        raise ValueError("Expected 130 encoder samples per target")
    x, y = (target[:, 0] - 2.6) / 0.6, target[:, 1] / 0.08
    pose = [x**i * y**j for i in range(5) for j in range(5 - i) if i + j]
    angles = samples.reshape(len(target), -1, BIN, CHANNELS).mean(2) * 1000
    return np.column_stack([*pose, angles.reshape(len(target), -1)])


def estimate(maps, features, limit=MAX_GRIP_M):
    """Infer delay in ticks and placement in metres without ground-truth delay."""
    values = features @ maps[:, :-1].T + maps[:, -1]
    delay = values[:, 0]
    distances = abs(delay[:, None] - DELAY_TICKS)
    # Fall back to the pooled estimator between calibrated delay bins.
    column = np.where(distances.min(1) < 0.4, distances.argmin(1) + 2, 1)
    grip = values[np.arange(len(delay)), column] * 0.001
    return grip.clip(-limit, limit), delay


def range_features(target, samples, grip, delay):
    """At 346 ms estimate the remaining downrange miss from past joints."""
    if samples.shape != (len(target), LAST, CHANNELS):
        raise ValueError("Incomplete encoder history")
    x, y = (target[:, 0] - 2.6) / 0.6, target[:, 1] / 0.08
    e, d = grip / GRIP_UNIT_M, delay / 10
    one = np.ones_like(x)
    values = np.column_stack((one, x, y, e, d))
    polynomial = values[:, POWERS].prod(2)
    windows = [samples[:, j - (20 if j <= 100 else 8) : j].mean(1) for j in ENDS]
    factors = np.column_stack(
        (one, x, e, y, d, e * x, e * d, x * d, d * d, 2 * x**2 - 1)
    )
    angles = np.column_stack(windows)
    cross = (factors[:, :, None] * angles[:, None, :]).reshape(len(target), -1)
    return np.column_stack((polynomial, cross))


def grip_changes(pulses, target, grip):
    x, y = (target[:, 0] - 2.6) / 0.6, target[:, 1] / 0.08
    t = 2 * x**2 - 1
    e = grip / (GRIP_UNIT_M * KNOT)
    terms = np.column_stack(
        (e, e * x, e * t, e * y, e * x * y, e * e, e * e * x, e**3, e**2 * t, e**2 * y)
    )
    return np.einsum("bi,ijk->bjk", terms, pulses)


@dataclass(frozen=True)
class EncoderFeedback:
    """Bounded updates to a nominal target-conditioned ONNX trajectory."""

    center: np.ndarray
    maps: np.ndarray
    pulses: np.ndarray
    weights: np.ndarray
    basis: np.ndarray
    hold_maps: np.ndarray | None = None
    response_maps: np.ndarray | None = None
    outer_weights: np.ndarray | None = None
    projection: np.ndarray | None = None

    def __post_init__(self):
        shapes = {
            "center": (2,),
            "maps": (2 + len(DELAY_TICKS), EARLY_WIDTH + 1),
            "pulses": (10, DECISION + WINDOW - APPLY, 15),
            "weights": (LATE_WIDTH + 1,),
            "basis": (TAIL, 29),
        }
        if any(
            item is not None
            for item in (
                self.hold_maps,
                self.response_maps,
                self.outer_weights,
                self.projection,
            )
        ):
            shapes.update(
                hold_maps=(2 + len(DELAY_TICKS), HOLD_WIDTH + 1),
                response_maps=(2 + len(DELAY_TICKS), RESPONSE_WIDTH + 1),
                outer_weights=(LATE_WIDTH + 1,),
                projection=(2,),
            )
        for name, shape in shapes.items():
            data = np.asarray(getattr(self, name))
            if (
                data.shape != shape
                or data.dtype.kind not in "fiu"
                or not np.isfinite(data).all()
            ):
                raise ValueError(f"Invalid encoder feedback {name}")
            object.__setattr__(self, name, data.astype(np.float64, copy=False))

    def arrays(self):
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) is not None
        }

    @property
    def contract(self):
        return encoder_contract(self.hold_maps is not None)

    def record(self):
        return {
            "contract": self.contract,
            **{key: data.tolist() for key, data in self.arrays().items()},
        }

    @classmethod
    def load(cls, record):
        if not isinstance(record, dict):
            raise ValueError("Incompatible encoder feedback")
        wide = record.get("hold_maps") is not None
        if record.get("contract") != encoder_contract(wide):
            raise ValueError("Incompatible encoder feedback")
        result = cls(**{f.name: record.get(f.name) for f in fields(cls)})
        if set(record) != {"contract", *result.arrays()}:
            raise ValueError("Unexpected encoder feedback fields")
        return result

    def initial(self, target, history):
        """Use an early adjustment only for clear, low-noise placement errors."""
        if self.hold_maps is not None:
            angle_diff = np.diff(history[25:60], n=2, axis=0)
            jitter = np.sqrt(np.mean(angle_diff**2) / 6)
            guess, _ = estimate(self.hold_maps, hold_features(history[None]), OUTER_M)
            if jitter <= JITTER_RAD and abs(guess[0]) > MAX_GRIP_M:
                obs = nominal_input(target[None], self.center, guess, self.projection)
                return obs[0], float(guess[0])
        return np.r_[target, self.center], 0.0

    def early(self, target, history, preliminary=0.0, commands=None):
        if preliminary:
            if self.response_maps is None or commands is None:
                raise ValueError(
                    "Early placement adjustment requires response model and commands"
                )
            features = response_features(
                target[None], history[None], np.array([preliminary]), commands[None]
            )
            grip, delay = estimate(self.response_maps, features)
        else:
            grip, delay = estimate(
                self.maps, grip_features(target[None], history[None])
            )
        delta = np.zeros((DECISION + WINDOW - APPLY, 29))
        delta[:, 14:] = grip_changes(self.pulses, target[None], grip)[0]
        return delta, (grip + preliminary, delay, preliminary)

    def late(self, target, history, estimates):
        grip, delay, preliminary = estimates
        features = range_features(target[None], history[None], grip, delay)
        weights = self.outer_weights if preliminary else self.weights
        shift = features[0] @ weights[:-1] + weights[-1]
        return self.basis * np.clip(shift, -MAX_RANGE_M, MAX_RANGE_M)
