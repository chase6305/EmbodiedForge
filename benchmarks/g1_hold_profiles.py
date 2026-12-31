"""Reproducible G1 pickup and throw profiles for continuous finger support.

A profile contains all 28 noise slots. Draw it in full even when replaying a
single shot. Distances and offsets can exceed the nominal arena calibration
on the stress draws. The reset, queue length and material properties are
never passed to the actor.
"""

import fit_g1_distal_policy as distal
import g1_distal_stress as stress
import g1_distal_trials as regular
import numpy as np
from g1_ball_trials import SHOTS
from g1_rise_cases import Trial

# Each tuple gives a reset seed, an offset into the underlying drive sampler
# and the exclusive ends of the training, development and validation splits.
EXTRA = {
    "high": (2026122901, 8912896, (1280, 1536, 2048)),
    "corners": (2026122902, 8994816, (512, 768, 1280)),
    "upper": (2026122903, 9101312, (384, 576, 960)),
    "lower": (2026122904, 9281536, (384, 576, 1024)),
}
SPLITS = ("train", "development", "validation")
SHARDS = {
    "regular": (
        regular.PER_SHARD,
        (distal.TRAIN, distal.DEVELOPMENT, distal.VALIDATION),
    ),
    "stress": (
        stress.PROFILES,
        (stress.TRAINING, stress.DEVELOPMENT, stress.VALIDATION),
    ),
}


def groups(kind, split):
    """Return exactly the legal profile ranges, preserving original shard IDs."""
    if split not in SPLITS:
        raise ValueError("Unknown hold split")
    j = SPLITS.index(split)
    if kind in SHARDS:
        size, shards = SHARDS[kind]
        return tuple(range(i * size, (i + 1) * size) for i in shards[j])
    if kind not in EXTRA:
        raise ValueError("Unknown hold profile")
    bounds = EXTRA[kind][2]
    return (range(bounds[j - 1] if j else 0, bounds[j]),)


def _upper(rng, index, dyn, shift, delay):
    # Large ball, weak position gain, high damping and long motor queue.
    if index % 4 != 3:
        dyn[:4] = rng.uniform([0.6275, 0.75, 0.97, 1.026], [0.63, 0.762, 0.974, 1.03])
        shift[0] = rng.uniform(1.29, 1.52)
        shift[1:] = rng.uniform(0.033, 0.041, size=4) * rng.choice([-1.0, 1.0], 4)
        if index % 4 != 1:
            shift[1:] = np.abs(shift[1:]) * np.array([-1.0, -1.0, 1.0, -1.0])
            dyn[5] = rng.uniform(0.975, 0.978)
    else:
        shift[0] = rng.choice([0.0, 1.48, 1.51])
    x = rng.uniform([2.71, 1.68, 1.78], [3.0, 2.0, 2.0], (SHOTS, 3))
    x[:12] = rng.uniform([2.88, 1.91, 1.92], [3.0, 2.0, 2.0], (12, 3))
    x[12:17, 0] = rng.uniform(-0.4, 1.9, size=5)
    x[-10:, 0] *= -1.0
    delay[:] = rng.choice([7, 8, 9, 9, 10, 10, 10], size=SHOTS)
    delay[:8] = 10
    return x


def _lower(rng, index, dyn, shift, delay):
    # Negative reset offsets and high motor loads during the throw.
    x = rng.uniform([-3.0, -2.0, -2.0], [-2.81, -1.82, -1.84], (SHOTS, 3))
    x[::4] = rng.uniform([-2.97, -1.95, -1.97], [-2.1, -0.9, -1.06], (7, 3))
    if index % 5 != 4:
        dyn[:2] = rng.uniform([0.626, 0.75], [0.63, 0.767])
        if index % 5 != 3:
            dyn[2:4] = rng.uniform([1.026, 0.97], [1.03, 0.975])
        else:
            dyn[2:4] = rng.uniform([0.97, 1.026], [0.975, 1.03])
        dyn[5:] = rng.uniform([1.02, 0.018], [1.025, 0.02])
    if index % 4:
        shift[0] = (
            -rng.uniform(1.22, 1.522) if index % 4 != 1 else rng.uniform(0.001, 0.33)
        )
        shift[1:] = rng.uniform(0.034, 0.041, 4) * rng.choice([-1.0, 1.0], 4)
        if index % 3 == 2:
            shift[-2] = -abs(shift[-2])
    else:
        shift[:] = 0.0
    delay[:] = rng.choice([4, 7, 8, 9, 10, 10, 10], size=SHOTS)
    delay[:11] = 10
    delay[-4:] = 4
    distance = np.r_[
        rng.uniform(3.155, 3.223, 14),
        rng.uniform(2.47, 2.87, 8),
        rng.uniform(2.508, 2.73, 6),
    ]
    angle = rng.choice([-1.0, 1.0], SHOTS) * np.deg2rad(rng.uniform(1.17, 1.36, SHOTS))
    angle[::6] *= rng.random(len(angle[::6]))
    target = distance[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    return x, target


def _corners(rng, index, shift, delay):
    if index % 5 == 0:
        shift[0] = 0.0
    if index % 4 == 0:
        shift[0] = rng.uniform(1.38, 1.52)
    if index % 6 == 2:
        shift[0] = -rng.uniform(1.38, 1.52)
    if index % 4 == 0 or index % 7 == 1:
        shift[1:] = rng.choice([-1.0, 1.0], size=4) * rng.uniform(0.034, 0.041, 4)
    if index % 11 == 0:
        shift[:] = 0.0
    if index % 7 == 2:
        shift[1:] = [0.04, -0.04, 0.04, -0.04]
    corners = np.array(
        [
            [-1, 1, 1],
            [1, -1, 1],
            [-1, 1, -1],
            [1, 1, 1],
            [-1, -1, 1],
            [-1, -1, -1],
            [1, -1, -1],
        ]
    )
    x = np.repeat(corners, 4, axis=0) * np.array([3.0, 2.0, 2.0])
    x *= rng.uniform(0.949, 1.0, x.shape)
    x[::4] *= rng.uniform(0.71, 1.0, x[::4].shape)
    delay[2::4] = 10
    delay[3::4] = 0
    return x


def _high(rng, index, shift):
    x = rng.uniform([-1.64, -1.87, 1.19], [1.61, 1.47, 2.0], (SHOTS, 3))
    if index % 2 == 0:
        x[:10] = rng.uniform([-0.18, -0.82, 1.3], [1.26, 0.80, 2.0], (10, 3))
    shift[0] = rng.uniform(1.19, 1.52) if index % 5 else rng.uniform(0.01, 0.88)
    if index % 3 < 2:
        shift[1:3] = -rng.uniform(0.032, 0.041, 2)
    if index % 3 == 1:
        shift[3:] = [rng.uniform(0.033, 0.041), -rng.uniform(0.034, 0.041)]
    delay = rng.choice([0, 4, 5, 6, 7, 8, 9, 9, 10, 10, 10, 10], len(x))
    return x, delay


def draw(kind, index, *, split="train"):
    """Draw all quantities for the simulator in SI units, except shift[0] in mm."""
    if type(index) is not int or not any(index in part for part in groups(kind, split)):
        raise ValueError("Profile outside the requested hold split")
    if kind in SHARDS:
        if kind == "regular":
            rows, sigma, seed = regular.reset(regular.FIRST + index)
        else:
            rows, sigma, seed = stress.reset(index)
        return Trial(
            rows["offset"],
            rows["lag"].astype(int),
            rows["target"],
            sigma,
            seed,
            rows["dynamic"][0],
            rows["shift"][0],
        )
    key, origin, _ = EXTRA[kind]
    # Separate the new corner checks from the original training offsets.
    if kind != "high" and split != "train":
        origin += 10240
    source = regular if index % 4 == 3 else stress
    rows, sigma, seed = source.reset(origin + index)
    rng = np.random.default_rng([key, index])
    dyn = rows["dynamic"][0].copy()
    shift = rows["shift"][0].copy()
    target = rows["target"]
    if kind == "high":
        x, delay = _high(rng, index, shift)
    else:
        # Preserve the queue draw before simulating the two high-delay families.
        delay = rng.choice([0, 0, 0, 4, 5, 6, 7, 8, 9, 10, 10, 10], size=SHOTS)
        if kind == "upper":
            x = _upper(rng, index, dyn, shift, delay)
        elif kind == "lower":
            x, target = _lower(rng, index, dyn, shift, delay)
        else:
            x = _corners(rng, index, shift, delay)
    return Trial(x * 0.001, delay, target, sigma, seed, dyn, shift)
