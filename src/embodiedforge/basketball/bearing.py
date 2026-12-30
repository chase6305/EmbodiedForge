"""Off-axis aim for a stationary G1 using the measured hoop vector.

The frozen lift policy handles a central cone. An APG residual from tick
166 supplies the remaining lateral displacement. Its expected effect on
the encoders is predicted separately so the final feedback at tick 178
can still correct errors. No ball trajectory or motor setting is an input.
"""

import io
from dataclasses import dataclass

import numpy as np

from .arm_sensors import KNEES
from .motion import DECISION, WINDOW

START = 166
LAST = 178
LENGTH = DECISION + WINDOW - START
BASE_DEG = 1.5
MAX_DEG = 5.0
FEATURES = 9


def contract():
    return {
        "base_deg": BASE_DEG,
        "limit_deg": MAX_DEG,
        "trigger_tracking": True,
        "first_tick": START,
        "steps": LENGTH,
        "response_through": LAST,
        "knee_window": [96, 115],
        "features": FEATURES,
    }


def split_target(target):
    """Preserve the measured range. Bound the calibrated lateral request."""
    angle = float(np.rad2deg(np.arctan2(target[1], target[0])))
    if abs(angle) <= BASE_DEG + 1e-12:
        return target, None, False
    distance = np.hypot(*target)
    base = np.deg2rad(np.copysign(BASE_DEG, angle))
    proxy = distance * np.array([np.cos(base), np.sin(base)])
    bounded = np.deg2rad(np.clip(angle, -MAX_DEG, MAX_DEG))
    y = distance * np.sin(bounded) - proxy[1]
    x = (distance - 2.6) / 0.6
    side = np.sign(y)
    v = y / 0.16
    factors = y * np.array(
        [1.0, x, x * x - 0.33, side, side * x, v, abs(v), abs(v) * x, v * x]
    )
    return proxy, factors, abs(angle) > MAX_DEG + 1e-12


@dataclass(frozen=True)
class Adjustment:
    commands: np.ndarray
    response: np.ndarray
    limited: bool

    def compensate(self, recent, history, scale):
        """Remove the expected encoder motion only in the final predictor.

        The measured bilateral knee angle identifies how much of the new
        command has reached the motors. The input history stays intact.
        """
        knee = (history[127] + history[130]) * 0.5
        lag = int(np.argmin(np.abs(knee - KNEES)))
        count = LAST - START - lag
        corrected = recent.copy()
        corrected[-count:] -= self.response[:count] * scale
        return corrected


@dataclass(frozen=True)
class Bearing:
    directions: np.ndarray
    response: np.ndarray

    def __post_init__(self):
        if (
            self.directions.shape != (FEATURES, LENGTH, 29)
            or self.response.shape != (FEATURES, LAST - START, 29)
            or any(
                a.dtype != np.float64 or not np.isfinite(a).all()
                for a in (self.directions, self.response)
            )
            or self.directions[:, (0, -1), :].any()
            or self.directions[:, :, :12].any()
        ):
            raise ValueError("Invalid bearing calibration")

    def plan(self, target):
        proxy, factors, limited = split_target(target)
        if factors is None:
            return target, None
        commands = np.einsum("i,ijk->jk", factors, self.directions)
        response = np.einsum("i,ijk->jk", factors, self.response)
        return proxy, Adjustment(commands, response, limited)

    def payload(self, parent):
        stream = io.BytesIO()
        np.savez_compressed(
            stream, directions=self.directions, response=self.response, parent=parent
        )
        return stream.getvalue()

    @classmethod
    def load(cls, payload, parent):
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if (
                set(data.files) != {"directions", "response", "parent"}
                or data["parent"].item() != parent
            ):
                raise ValueError(
                    "Bearing calibration needs its original steering bundle"
                )
            return cls(data["directions"], data["response"])
