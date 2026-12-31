"""Causal estimation from both arms, with optional sparse ball packets.

The guide hand and the shooting hand see different forces. Preserve their
individual encoder signals until after estimating ball motion. Every
projection is fixed before streaming starts. No velocities are required.
"""

from dataclasses import dataclass, replace

import numpy as np

from .camera import CameraProfile
from .motion import AVERAGE, LIFT_SAMPLES, correction_contract
from .observer import ENDS, WIDTH

BIN = 5
FIRST = 14  # waist pitch and the fourteen individual arm angles
CHANNELS = 29 - FIRST
JITTER_THRESHOLD = 0.32  # mrad, on joint samples during the loaded hold
# Bilateral means at ticks 96..115 for the eleven simulated motor queues.
# Used by the tracking graph and the off-axis response model.
KNEES = (
    1.058342,
    1.061849,
    1.065270,
    1.068529,
    1.071700,
    1.074719,
    1.077563,
    1.080319,
    1.082953,
    1.085436,
    1.087837,
)
LAST = LIFT_SAMPLES[-1]
BALL_WIDTH = LAST * 2
EARLY = BALL_WIDTH + LAST // BIN * CHANNELS
TARGET = EARLY + 4  # known first-pass input is available after tick 90
LATE = TARGET + 2
SIZE = LATE + WIDTH * len(LIFT_SAMPLES)
RANK = 64


def bins(values):
    """Average each group of five consecutive samples (10 ms)."""
    ticks = values.shape[-2]
    return values.reshape(*values.shape[:-2], ticks // BIN, BIN, CHANNELS).mean(-2)


@dataclass(frozen=True)
class ArmCalibration:
    mean: np.ndarray
    factor: np.ndarray

    def __post_init__(self):
        for a, shape in ((self.mean, (SIZE,)), (self.factor, (SIZE, RANK))):
            if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
                raise ValueError("Invalid overhead arm calibration")

    @staticmethod
    def contract():
        return {
            "kind": "g1-overhead-encoders",
            "hold_end": ENDS[-1],
            "bin_ticks": BIN,
            "first_joint": FIRST,
            "channels": CHANNELS,
            "correction": correction_contract("overhead"),
        }

    def arrays(self):
        return {"mean": self.mean, "factor": self.factor}

    def record(self):
        return {
            "contract": self.contract(),
            **{k: v.tolist() for k, v in self.arrays().items()},
        }

    @classmethod
    def load(cls, values):
        if not isinstance(values, dict) or values.get("contract") != cls.contract():
            raise ValueError("Incompatible overhead encoder contract")
        return cls(np.asarray(values.get("mean")), np.asarray(values.get("factor")))


@dataclass(frozen=True)
class _Readout:
    ticks: np.ndarray
    end: int
    weight: np.ndarray
    bias: np.ndarray

    def __call__(self, packets, encoders, early=None):
        values = [
            packets[: len(self.ticks)].ravel(),
            bins(encoders[: self.end]).ravel(),
        ]
        if self.end == LAST:
            values.append(early)
        return self.bias + np.concatenate(values) @ self.weight


def _projection(calibration, profile, late, use_ball):
    end = LAST if late else ENDS[-1]
    ticks = profile.captures(end) if use_ball else np.empty(0, dtype=int)
    packet = (2 * (ticks[:, None] - 1) + np.arange(2)).ravel()
    joints = np.arange(BALL_WIDTH, BALL_WIDTH + end // BIN * CHANNELS)
    inputs = np.concatenate((packet, joints))
    if late:
        inputs = np.r_[inputs, np.arange(EARLY, TARGET)]
    outputs = slice(LATE, SIZE) if late else slice(TARGET, LATE)

    # Per-shot encoder offsets are shared by all bins. Independent jitter
    # shrinks with averaging. The first-pass input is known without noise.
    noise = np.eye(len(inputs)) * 1e-14
    count = len(packet)
    if count:
        cov = np.eye(len(ticks)) * profile.camera_sigma_mm**2 + profile.bias_mm**2
        noise[:count, :count] += np.kron(cov, np.eye(2)) * 1e-6
    block = slice(count, count + len(joints))
    cov = np.eye(end // BIN) / BIN + 0.25**2
    noise[block, block] += (
        np.kron(cov, np.eye(CHANNELS)) * (0.001 * profile.encoder_sigma_mrad) ** 2
    )
    observed = calibration.factor[inputs]
    cross = observed @ calibration.factor[outputs].T
    weights = np.linalg.solve(observed @ observed.T + noise, cross)
    bias = calibration.mean[outputs] - calibration.mean[inputs] @ weights
    return _Readout(ticks, end, weights, bias)


@dataclass(frozen=True)
class _PhaseReadout:
    fast: _Readout
    delayed: _Readout
    threshold: float

    @property
    def ticks(self):
        return self.fast.ticks

    def __call__(self, packets, encoders, early=None):
        end = ENDS[-1]
        waist = encoders[end - AVERAGE : end, 0].mean()
        readout = self.delayed if waist < self.threshold else self.fast
        return readout(packets, encoders, early)


def joint_variance(angles):
    """Estimate per-frame jitter from the quiet part of the loaded hold.

    Differencing twice removes fixed bias and approximately linear motion.
    For independent jitter the second difference has six times its variance.
    Only use measurements that have arrived by the very first decision.
    """
    held = angles[23 : ENDS[-1], -CHANNELS:]
    if held.shape != (ENDS[-1] - 23, CHANNELS) or not np.isfinite(held).all():
        raise ValueError("Expected the measured waist and arm hold")
    diff = np.diff(held, n=2, axis=0)
    return float(np.mean(diff**2) / 6)


def coarse_feedback(angles):
    return joint_variance(angles) > (JITTER_THRESHOLD * 0.001) ** 2


@dataclass(frozen=True)
class _AdaptiveReadout:
    regular: _PhaseReadout
    noisy: _PhaseReadout

    @property
    def ticks(self):
        return self.regular.ticks

    def __call__(self, packets, encoders, early=None):
        readout = self.noisy if coarse_feedback(encoders) else self.regular
        return readout(packets, encoders, early)


class ArmFilter:
    """With no camera profile both readouts consume only joint angles."""

    samples = LIFT_SAMPLES
    channels = CHANNELS

    def __init__(
        self,
        calibration,
        correction,
        profile=None,
        *,
        delayed=None,
        threshold=None,
        adaptive=False,
        grip=None,
    ):
        if correction is None:
            raise ValueError("Arm feedback needs the overhead correction")
        self.calibration = calibration
        self.delayed = delayed
        self.threshold = threshold
        self.grip = grip
        if grip is not None and not adaptive:
            raise ValueError("Phase-conditioned grip requires adaptive arm feedback")
        self.correction = correction
        self.encoder_only = profile is None
        self.profile = profile if profile is not None else CameraProfile(latency=0)
        if delayed is not None:
            if type(threshold) not in (float, int) or not np.isfinite(threshold):
                raise ValueError("Invalid arm phase threshold")

        def readout(active, late):
            fast = _projection(calibration, active, late, not self.encoder_only)
            if delayed is None:
                return fast
            slow = _projection(delayed, active, late, not self.encoder_only)
            return _PhaseReadout(fast, slow, threshold)

        def prepare(late):
            normal = readout(self.profile, late)
            if not adaptive:
                return normal
            if not late and self.grip is not None:
                return _AdaptiveReadout(normal, self.grip.project(profile))
            noisy = replace(
                self.profile,
                encoder_sigma_mrad=max(0.35, self.profile.encoder_sigma_mrad),
                camera_sigma_mm=max(0.875, self.profile.camera_sigma_mm),
            )
            return _AdaptiveReadout(normal, readout(noisy, late))

        self.first, self.late = prepare(False), prepare(True)
        self.arrivals = {
            int(t + self.profile.latency): i for i, t in enumerate(self.late.ticks)
        }

    @staticmethod
    def joints(q):
        return q[..., FIRST:]
