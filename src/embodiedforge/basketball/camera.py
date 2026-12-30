"""Causal ball and encoder fusion at the two pre-release decision times.

A Gaussian linear estimator is fitted to physical calibration trajectories.
Each projection uses only packets delivered by its deadline. Coefficients
are computed once for a fixed sampling schedule. Runtime inputs are measured
coordinates in metres and joint angles, never images or simulator velocities.
"""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .motion import (
    AVERAGE,
    LATE_FIELDS,
    LATE_SAMPLES,
    LIFT_SAMPLES,
    joint_sensors,
    sample_vector,
)
from .observer import ENDS
from .scene import DT

WINDOW_ENDS = (*ENDS, *LATE_SAMPLES)
LAST = WINDOW_ENDS[-1]
JOINTS = len(LATE_FIELDS) - 2
BALL_DIM = LAST * 2
CONTROL_START = BALL_DIM + len(WINDOW_ENDS) * JOINTS
SIZE = CONTROL_START + 4  # first policy input, known only to the late filter
RANK = 64


@dataclass(frozen=True)
class CameraProfile:
    """Fixed sampling schedule in 2 ms ticks. Noise parameters are per sample."""

    period: int | Fraction = 5
    latency: int = 4
    phase: int = 0
    camera_sigma_mm: float = 0.2
    encoder_sigma_mrad: float = 0.1
    bias_mm: float = 0.2

    def __post_init__(self):
        if (
            type(self.period) not in (int, Fraction)
            or any(type(x) is not int for x in (self.latency, self.phase))
            or not 1 <= self.period <= ENDS[-1]
            or not 0 <= self.phase < self.period
            or not 0 <= self.latency <= ENDS[-1] - self.period
        ):
            raise ValueError("Invalid camera period, latency or phase in ticks")
        for value in (self.camera_sigma_mm, self.encoder_sigma_mrad, self.bias_mm):
            if not np.isfinite(value) or value < 0:
                raise ValueError(
                    "Camera and encoder uncertainties must be finite and nonnegative"
                )

    @classmethod
    def from_hz(cls, hz, **options):
        """Keep the exact nominal rate even when one frame spans fractional ticks."""
        if type(hz) is not int or hz <= 0:
            raise ValueError("Camera frequency must be a positive integer in Hz")
        return cls(period=Fraction(round(1 / DT), hz), **options)

    def captures(self, deadline):
        # Sample on the first physics tick at or after each nominal frame.
        # Round absolute deadlines, so e.g. 30 Hz never drifts to 500 / 17 Hz.
        num, den = self.period.numerator, self.period.denominator
        last = (deadline - self.latency - self.phase) * den // num
        frames = np.arange(0 if self.phase else 1, last + 1)
        return self.phase + (frames * num + den - 1) // den


def calibration_features(first, middle, grip, late, early):
    """Build one row per shot from clean ball tracks and symmetric encoders."""
    ball = np.concatenate((first[..., [36, 38]], middle[..., [36, 38]]), axis=1)
    initial = grip.reshape(len(grip), len(ENDS), -1)
    joints = np.concatenate((initial[..., 2:], late[..., 2:]), axis=1)
    return np.column_stack(
        (
            ball[:, :LAST].reshape(len(ball), BALL_DIM),
            joints.reshape(len(ball), -1),
            early,
        )
    )


@dataclass(frozen=True)
class Calibration:
    """Mean and a compact factor of the empirical sensor covariance."""

    mean: np.ndarray
    factor: np.ndarray

    def __post_init__(self):
        for array, shape in ((self.mean, (SIZE,)), (self.factor, (SIZE, RANK))):
            if (
                array.shape != shape
                or array.dtype.kind != "f"
                or not np.isfinite(array).all()
            ):
                raise ValueError("Invalid camera calibration arrays")

    @classmethod
    def fit(cls, tracks):
        values, vectors = np.linalg.eigh(np.cov(tracks, rowvar=False))
        factor = vectors[:, -RANK:] * np.sqrt(values[-RANK:].clip(min=0))
        return cls(tracks.mean(0), factor)


@dataclass(frozen=True)
class Projection:
    ticks: np.ndarray
    bias: np.ndarray
    weight: np.ndarray
    samples: tuple = LATE_SAMPLES

    def __call__(self, packets, encoders, early=None):
        """Use exactly the available ball packets and past joint windows."""
        ends = (*ENDS, *self.samples) if early is not None else ENDS
        means = np.stack([encoders[t - AVERAGE : t].mean(0) for t in ends])
        values = [packets[: len(self.ticks)].ravel(), means.ravel()]
        if early is not None:
            values.append(early)
        return self.bias + np.concatenate(values) @ self.weight


def _projection(calibration, profile, *, late, samples=LATE_SAMPLES):
    ends = (*ENDS, *samples) if late else ENDS
    ticks = profile.captures(ends[-1])
    ball = (2 * (ticks[:, None] - 1) + np.arange(2)).ravel()
    joints = np.arange(BALL_DIM, BALL_DIM + len(ends) * JOINTS)
    indices = np.concatenate((ball, joints))
    if late:
        indices = np.r_[indices, np.arange(CONTROL_START, SIZE)]
    # Per-axis fixed offsets are shared across samples. The encoder channels
    # average AVERAGE ticks and retain the simulated per-episode bias.
    noise = np.eye(len(indices)) * 1e-14
    count = len(ball)
    cov = np.eye(len(ticks)) * profile.camera_sigma_mm**2 + profile.bias_mm**2
    noise[:count, :count] += np.kron(cov, np.eye(2)) * 1e-6
    block = slice(count, count + len(joints))
    qcov = (np.eye(len(ends)) / AVERAGE + 0.25**2) * profile.encoder_sigma_mrad**2
    noise[block, block] += np.kron(qcov, np.eye(JOINTS)) * 1e-6

    def targets(data):
        result = []
        # The lift observer aligns the first ball reading in time. Its
        # offset is subtracted from both later readings too. Reconstruct
        # that same observation convention when packets are sparse.
        if samples == LIFT_SAMPLES:
            first = data[CONTROL_START + 2 :].reshape(2, -1)
            if not late:
                return first
            end = ENDS[-1]
            window = data[2 * (end - AVERAGE) : 2 * end]
            shift = first - window.reshape(AVERAGE, 2, -1).mean(0)
        else:
            shift = 0
        for t in samples if late else (ENDS[-1],):
            segment = data[2 * (t - AVERAGE) : 2 * t]
            result.append(segment.reshape(AVERAGE, 2, -1).mean(0) + shift)
            if late:
                start = BALL_DIM + ends.index(t) * JOINTS
                result.append(data[start : start + JOINTS].reshape(JOINTS, -1))
        return np.concatenate(result)

    observed = calibration.factor[indices]
    xy = observed @ targets(calibration.factor).T
    weight = np.linalg.solve(observed @ observed.T + noise, xy)
    bias = targets(calibration.mean).ravel() - calibration.mean[indices] @ weight
    return Projection(ticks, bias, weight, samples)


class CameraFilter:
    """Two precomputed projections, shareable across independent shots."""

    channels = JOINTS
    joints = staticmethod(joint_sensors)

    def __init__(self, calibration, profile, *, samples=LATE_SAMPLES):
        self.profile = profile
        self.samples = samples
        self.first = _projection(calibration, profile, late=False, samples=samples)
        self.late = _projection(calibration, profile, late=True, samples=samples)
        self.arrivals = {
            int(t + profile.latency): i for i, t in enumerate(self.late.ticks)
        }


def dropped_arrivals(camera, seed, *, probability=0.0, cut=None):
    """Scheduled delivery ticks to withhold in a simulation stress test.

    Draw independently from sensor error. A lost frame still consumes its
    measurement noise so later frames match the intact camera experiment.
    """
    if not 0 <= probability <= 1 or (
        cut is not None and (type(cut) is not int or cut < 0)
    ):
        raise ValueError("Invalid loss probability or camera cut tick")
    if camera is None:
        if probability or cut is not None:
            raise ValueError("Camera loss requires a camera filter")
        return set()
    if not probability and cut is None:
        return set()
    ticks = np.array(sorted(camera.arrivals), dtype=int)
    missing = np.random.default_rng(seed).random(len(ticks)) < probability
    if cut is not None:
        missing |= ticks >= cut
    return set(ticks[missing].tolist())


class CameraStream:
    """A per-shot buffer of delivered ball readings and measured joint angles."""

    def __init__(self, camera, *, fallback=None):
        self.camera = camera
        self.fallback = fallback
        self.selection = None
        self.missing = 0
        self.first_missing = None
        self.packets = np.empty((len(camera.late.ticks), 2))
        self.encoders = np.empty((camera.samples[-1], camera.channels))

    def accept(self, tick, ball, joints):
        if 1 <= tick <= len(self.encoders):
            self.encoders[tick - 1] = self.camera.joints(
                sample_vector(joints, 29, "joints")
            )
        if tick in self.camera.arrivals:
            if ball is None and self.fallback is not None:
                if self.first_missing is None:
                    self.first_missing = tick
                self.missing += 1
                return
            index = self.camera.arrivals[tick]
            self.packets[index] = sample_vector(ball, 2, "delivered ball packet")

    @property
    def selected(self):
        if self.missing:
            return self.fallback
        if self.selection is not None:
            return self.selection.selected(self.camera)
        return self.camera

    def first(self):
        if self.selection is not None:
            return self.selection.read(self.selected, self.packets, self.encoders)
        if self.missing:
            return self.fallback.first(self.packets[:0], self.encoders)
        return self.camera.first(self.packets, self.encoders)

    def late(self, early):
        # A loss after the first decision must keep the observation that
        # actually drove the lift. Never substitute a different early shot.
        if self.selection is not None:
            return self.selection.read(
                self.selected, self.packets, self.encoders, early
            )
        if self.missing:
            return self.fallback.late(self.packets[:0], self.encoders, early)
        return self.camera.late(self.packets, self.encoders, early)
