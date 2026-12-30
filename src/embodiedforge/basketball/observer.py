"""Estimate a constant ball-position bias during the loaded hold.

The ball rolls slightly in the compliant grip. Changes in position and the
arm motion help predict the true final reading even when the origin of a
sensor is offset. Never use the actual offset as a controller input.
"""

from dataclasses import dataclass

import numpy as np

from .motion import AVERAGE, LATE_FIELDS, SENSE, SETTLE, joint_sensors, rotation

# State index 0 precedes the first step. Each window has AVERAGE ticks.
ENDS = (20, 40, SETTLE, SENSE.stop - 1)
WIDTH = len(LATE_FIELDS)
SIZE = len(ENDS) * WIDTH


def history(states, spot=None):
    """Reduce states at ticks 1 through 90 to the same channels as online."""
    ball = states[..., [36, 38]].copy()
    if spot is not None:
        ball[..., 0] = (states[..., 36:38] - spot.origin) @ rotation(spot.yaw)[:, 0]
    return np.concatenate((ball, joint_sensors(states[..., 7:36])), axis=-1)


def window_means(samples):
    """Flatten four windows, preserving any leading batch dimensions."""
    if samples.shape[-2:] != (ENDS[-1], WIDTH):
        raise ValueError("Incomplete grip sensor history")
    return np.concatenate(
        [samples[..., end - AVERAGE : end, :].mean(-2) for end in ENDS], axis=-1
    )


@dataclass(frozen=True)
class BiasEstimator:
    center: np.ndarray
    weights: np.ndarray
    align_lift: bool = False

    def __call__(self, samples):
        if samples.shape != (ENDS[-1], WIDTH) or not np.isfinite(samples).all():
            raise ValueError("Expected a finite grip sensor history")
        offset = (window_means(samples) - self.center) @ self.weights
        if self.align_lift:
            # Also compensate for start delay. Sub-millimetre changes in
            # this signal carry timing information even with a clean camera.
            return np.clip(offset, -0.008, 0.008)
        # For independent errors with variance s^2 a second difference has
        # variance 6 s^2. Downweight the estimate when jitter dominates.
        diff = np.diff(samples[:SETTLE, :2], n=2, axis=0)
        jitter = np.sqrt(np.mean(diff**2) / 6)
        threshold = max(0.00025, 1.5 * jitter)
        gain = np.clip((abs(offset) - threshold) / threshold, 0.0, 1.0)
        return gain * offset

    def record(self):
        return {
            "window_ends": list(ENDS),
            "average_steps": AVERAGE,
            "fields": list(LATE_FIELDS),
            "center": self.center.tolist(),
            "weights": self.weights.tolist(),
            **({"align_lift": True} if self.align_lift else {}),
        }

    @classmethod
    def load(cls, record):
        if (
            not isinstance(record, dict)
            or record.get("window_ends") != list(ENDS)
            or record.get("average_steps") != AVERAGE
            or record.get("fields") != list(LATE_FIELDS)
            or type(record.get("align_lift", False)) is not bool
        ):
            raise ValueError("Incompatible bias-estimator inputs")
        center = np.asarray(record.get("center"))
        weights = np.asarray(record.get("weights"))
        if (
            center.shape != (SIZE,)
            or weights.shape != (SIZE, 2)
            or any(
                v.dtype.kind not in "fiu" or not np.isfinite(v).all()
                for v in (center, weights)
            )
        ):
            raise ValueError("Invalid bias-estimator coefficients")
        return cls(center, weights, record.get("align_lift", False))


def fit_bias_estimator(features):
    """Predict the last clean measurement from positions relative to it.

    Subtracting the final ball reading in every window makes the regression
    invariant to a constant bias. Subtract its prediction from the observed
    reading to recover the bias. The covariance term penalizes amplification
    of independent sample noise and a fixed encoder offset.
    """
    center = features.mean(0)
    rows = (features - center) * 1000
    last = np.eye(SIZE)[:, SIZE - WIDTH : SIZE - WIDTH + 2]
    repeat = np.tile(np.eye(WIDTH), (len(ENDS), 1))
    project = np.eye(SIZE) - last @ repeat[:, :2].T
    x = rows @ project
    camera_mm, encoder_mrad = 0.2, 0.1
    variance = [camera_mm**2] * 2 + [encoder_mrad**2] * (WIDTH - 2)
    covariance = np.diag(np.tile(variance, len(ENDS))) / AVERAGE
    bias = repeat[:, 2:] * (0.25 * encoder_mrad)
    covariance += bias @ bias.T
    penalty = project.T @ covariance @ project + 1e-10 * np.eye(SIZE)
    coef = np.linalg.solve(x.T @ x + len(rows) * penalty, x.T @ (rows @ last))
    return BiasEstimator(center, last - project @ coef)


@dataclass(frozen=True)
class PhaseObserver:
    """Select hold alignment from average waist pitch through the first decision."""

    fast: BiasEstimator
    delayed: BiasEstimator
    threshold: float

    def __call__(self, samples):
        if samples.shape != (ENDS[-1], WIDTH):
            raise ValueError("Expected a finite grip sensor history")
        waist = samples[-AVERAGE:, LATE_FIELDS.index("waist_pitch")].mean()
        return (self.delayed if waist < self.threshold else self.fast)(samples)

    def record(self):
        return {
            "fast": self.fast.record(),
            "delayed": self.delayed.record(),
            "waist_threshold_rad": self.threshold,
        }

    @classmethod
    def load(cls, record):
        if not isinstance(record, dict):
            raise ValueError("Invalid phase estimator")
        threshold = record.get("waist_threshold_rad")
        if type(threshold) not in (int, float) or not np.isfinite(threshold):
            raise ValueError("Invalid waist phase threshold")
        return cls(
            BiasEstimator.load(record.get("fast")),
            BiasEstimator.load(record.get("delayed")),
            threshold,
        )
