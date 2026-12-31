"""Estimate ball placement during a noisy hold on the overhead G1.

The controller has a bank of measured arm trajectories from calibration.
It identifies the most likely motion phase from those angles alone. The
estimate does not require access to the motor queue. The camera, if any,
contributes only the ball packets already delivered at the first decision.
"""

import io
from dataclasses import dataclass

import numpy as np

from .arm_sensors import BIN, CHANNELS, bins
from .observer import ENDS

HOLD = ENDS[-1]
PHASES = 11
RANK = 24
BALL = 2 * HOLD
ANGLES = HOLD // BIN * CHANNELS
SIZE = BALL + ANGLES + 2
# The actor uses the same projection of forward placement and height.
# This centre comes from the balanced hold calibration, in metres.
CENTER = (0.21256, 1.31325)


def limit_grip(estimate):
    """Preserve the central 6 mm and smoothly compress unlikely noisy tails."""
    forward, height = estimate
    displacement = forward - CENTER[0] + 0.64 * (height - CENTER[1])
    excess = max(abs(displacement) - 0.003, 0.0)
    adjustment = excess - 0.00115 * np.tanh(excess / 0.00115)
    return np.array([forward - np.sign(displacement) * adjustment, height])


@dataclass(frozen=True)
class GripCalibration:
    mean: np.ndarray
    factor: np.ndarray

    def __post_init__(self):
        for value, shape in (
            (self.mean, (PHASES, SIZE)),
            (self.factor, (PHASES, SIZE, RANK)),
        ):
            if (
                value.shape != shape
                or value.dtype != np.float64
                or not np.isfinite(value).all()
            ):
                raise ValueError("Invalid overhead grip calibration")

    @classmethod
    def load(cls, payload):
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if set(data.files) != {"mean", "factor"}:
                raise ValueError("Invalid grip calibration fields")
            return cls(data["mean"], data["factor"])

    def project(self, profile):
        """Solve the small normal equations once per fixed camera schedule."""
        ticks = np.empty(0, dtype=int) if profile is None else profile.captures(HOLD)
        encoder = max(0.72, profile.encoder_sigma_mrad if profile else 0) * 0.001
        camera = max(1.80, profile.camera_sigma_mm if profile else 0) * 0.001
        bias = max(0.30, profile.bias_mm if profile else 0) * 0.001 / np.sqrt(3)
        xy = (2 * (ticks[:, None] - 1) + np.arange(2)).ravel()
        indices = np.r_[xy, BALL : BALL + ANGLES]
        observed = self.factor[:, indices]
        weighted = np.concatenate(
            (
                _precision(observed[:, : len(xy)], 2, camera, bias),
                _precision(
                    observed[:, len(xy) :],
                    CHANNELS,
                    encoder / np.sqrt(BIN),
                    encoder / 4,
                ),
            ),
            axis=1,
        )
        gram = np.eye(RANK) + observed.transpose(0, 2, 1) @ weighted
        weight = weighted @ np.linalg.solve(
            gram, self.factor[:, -2:].transpose(0, 2, 1)
        )
        offset = self.mean[:, -2:] - np.einsum(
            "pi,pij->pj", self.mean[:, indices], weight
        )
        # A forward overestimate loses more range than the converse gains.
        # Taper the small range compensation as more direct measurements arrive.
        offset[:, 0] -= 0.00015 / (1 + len(ticks) / 8)
        phases = self.mean[:, BALL:-2].reshape(PHASES, -1, CHANNELS)
        return _GripReadout(ticks, phases, weight, offset)


def identify_phase(angles, phases):
    """Nearest loaded motion, with a discount for per-shot encoder offsets."""
    residual = angles - phases
    residual -= 0.84 * residual.mean(axis=1, keepdims=True)
    return int((residual**2).sum((1, 2)).argmin())


def _precision(factors, channels, jitter, bias):
    """Apply inverse noise covariance for independent jitter plus a shared bias."""
    if not factors.shape[1]:
        return factors
    blocks = factors.reshape(PHASES, -1, channels, RANK)
    common = blocks.shape[1] * bias**2
    centered = blocks - (common / (jitter**2 + common)) * blocks.mean(1, keepdims=True)
    return centered.reshape(factors.shape) / jitter**2


@dataclass(frozen=True)
class _GripReadout:
    ticks: np.ndarray
    phases: np.ndarray
    weight: np.ndarray
    offset: np.ndarray

    def __call__(self, packets, encoders, early=None):
        angles = bins(encoders[:HOLD])
        phase = identify_phase(angles, self.phases)
        x = np.concatenate((packets[: len(self.ticks)].ravel(), angles.ravel()))
        return limit_grip(x @ self.weight[phase] + self.offset[phase])
