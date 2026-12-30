"""Independent extreme pickup and follow-through trials for the G1.

These draws concentrate coverage near the edges of the calibrated reset
box. Keep all 28 noise slots together when resampling a profile.
"""

import g1_distal_stress as stress
import numpy as np
from g1_ball_trials import SHOTS
from g1_rise_cases import Trial

KINDS = ("diagonal", "raised", "recessed", "loaded")
RANGES = {
    "train": range(512),
    "development": range(512, 640),
    "validation": range(640, 896),
}


def _diagonal(rng, i, dyn, shift, x, lag):
    # Start near the high corner opposite the guide hand. Vary the
    # radius and both pad directions independently of motor polarity.
    x[:] = rng.uniform([2.49, -2.0, 1.62], [3.0, -1.41, 2.0], x.shape)
    x[:16] = rng.uniform([2.86, -2.0, 1.91], [3.0, -1.91, 2.0], (16, 3))
    shift[0] = -rng.uniform(1.32, 1.52) if i % 3 else rng.uniform(-1.27, 0.25)
    shift[1:] = rng.uniform(0.034, 0.041, 4) * [1, -1 if i % 4 else 1, 1, -1]
    if i % 5:
        dyn[[2, 3, 6]] = rng.uniform([0.97, 1.026, 0.018], [0.974, 1.03, 0.02])
    lag[:12] = rng.choice([0, 0, 0, 4, 4, 7, 10], 12)


def _raised(rng, i, dyn, shift, x, lag):
    x[:] = rng.uniform([-3.0, 1.62, 1.61], [3.0, 2.0, 2.0], x.shape)
    x[:9, 0] = rng.uniform(-3.0, -2.61, 9)
    x[9:14, 0] = rng.uniform(-0.4, 0.6, 5)
    x[:14, 1:] = rng.uniform([1.86, 1.85], [2.0, 2.0], (14, 2))
    dyn[:4] = rng.uniform([0.627, 0.75, 0.97, 1.026], [0.63, 0.766, 0.974, 1.03])
    dyn[5] = rng.uniform(0.975, 0.978)
    shift[0] = rng.uniform(1.26, 1.52)
    shift[1:] = rng.uniform(0.032, 0.041, 4) * [-1, -1, 1, -1]
    lag[:12] = 10


def _recessed(rng, i, dyn, shift, x, lag):
    x[:] = rng.uniform([-3.0, -2.0, -2.0], [-1.84, 0.35, -0.9], x.shape)
    x[:12] = rng.uniform([-3.0, -1.76, -1.96], [-2.65, -0.46, -1.11], (12, 3))
    dyn[:4] = rng.uniform([0.626, 0.75, 1.025, 0.97], [0.63, 0.767, 1.03, 0.975])
    dyn[5:] = rng.uniform([1.021, 0.018], [1.025, 0.02])
    shift[0] = -rng.uniform(0.87, 1.52)
    shift[1:] = rng.uniform(0.033, 0.041, 4) * [-1, -1, -1, 1]
    lag[:12] = 10


def _loaded(rng, i, dyn, shift, x, lag):
    x[:] = rng.uniform([-3.0, -2.0, -2.0], [-2.51, -1.37, -1.56], x.shape)
    x[:16] = rng.uniform([-3.0, -2.0, -2.0], [-2.85, -1.84, -1.88], (16, 3))
    dyn[:4] = rng.uniform([0.626, 0.75, 0.97, 1.026], [0.63, 0.765, 0.975, 1.03])
    dyn[4:] = rng.uniform([1.007, 0.975, 0.017], [1.01, 0.979, 0.02])
    shift[0] = -rng.uniform(1.11, 1.52)
    shift[1:] = rng.uniform(0.033, 0.041, 4) * [1, 1, rng.choice([-1.0, 1.0]), -1]
    lag[:14] = 10


def draw(kind, index, *, split="train"):
    if (
        kind not in KINDS
        or split not in RANGES
        or type(index) is not int
        or index not in RANGES[split]
    ):
        raise ValueError("Invalid extreme pickup profile")
    family = KINDS.index(kind)
    rows, sigma, seed = stress.reset(12058624 + 4096 * family + index)
    rng = np.random.default_rng([2026122905, family, index])
    dyn = rows["dynamic"][0].copy()
    shift = rows["shift"][0].copy()
    lag = rng.choice([0, 4, 7, 8, 9, 10, 10], size=SHOTS)
    x = np.empty((SHOTS, 3))
    functions = (_diagonal, _raised, _recessed, _loaded)
    functions[family](rng, index, dyn, shift, x, lag)
    target = rows["target"].copy()
    if kind == "loaded":
        distance = rng.uniform(2.42, 2.91, 16)
        angle = rng.uniform(1.04, 1.36, 16) * np.deg2rad(rng.choice([-1.0, 1.0], 16))
        target[:16] = distance[:, None] * np.column_stack(
            (np.cos(angle), np.sin(angle))
        )
    return Trial(x * 0.001, lag, target, sigma, seed, dyn, shift)
