"""Independent follow-up draws for contact load and release verification.

The first two cohorts use the original regular and stress samplers on
disjoint seeds. The other three vary transverse or vertical placement,
latency and rubber response together. All random choices are made before
running the actor. Hold all 28 encoder slots together in the same split.
"""

import g1_distal_stress as stress
import g1_distal_trials as regular
import numpy as np
from g1_ball_trials import SHOTS
from g1_pad_trials import CENTER, DRIVE, OFFSET, sample
from g1_rise_cases import Trial

KINDS = ("repeat", "pressure", "elevated", "crossed", "delayed")
LIMITS = {
    "repeat": (2048, 2560, 4608),
    "pressure": (1024, 1280, 2304),
    "elevated": (1024, 1280, 1792),
    "crossed": (1024, 1280, 1792),
    "delayed": (1024, 1280, 1792),
}
SPLITS = ("train", "development", "validation")
ORIGIN = 13959168
PER_FAMILY = 16384


def indices(kind, split):
    if kind not in KINDS or split not in SPLITS:
        raise ValueError("Unknown contact cohort or split")
    i = SPLITS.index(split)
    return range((0, *LIMITS[kind])[i], LIMITS[kind][i])


def _elevated(rng, index, x, delay, dyn, shift):
    # High interior release with both signs of the transverse shift.
    x[:] = rng.uniform([-1.0, -1.0, 0.6], [1.0, 1.0, 1.0], x.shape)
    x[:10] = rng.uniform([-0.58, -0.87, 0.88], [0.57, 0.8, 1.0], (10, 3))
    x[10:15] = rng.uniform([-0.98, 0.56, 0.79], [-0.74, 1.0, 1.0], (5, 3))
    delay[:] = rng.choice([0, 4, 7, 8, 9, 10, 10], size=len(x))
    delay[:8] = np.tile([0, 4, 7, 10], 2)
    shift[0] = rng.uniform(1.22, 1.54)
    if index % 3:
        shift[1:3] = -rng.uniform(0.031, 0.044, 2)
    if index % 3 == 1:
        shift[3:] = rng.uniform(0.032, 0.044, 2) * [1, -1]


def _crossed(rng, index, x, delay, dyn, shift):
    # Cover the whole sign cube, including lower corners at every lag.
    corners = (
        2.0 * np.unpackbits(np.arange(8, dtype=np.uint8)[:, None], axis=1)[:, -3:] - 1.0
    )
    x[:24] = np.repeat(corners, 3, axis=0) * rng.uniform(0.955, 1.0, (24, 3))
    x[::6] *= rng.uniform(0.5, 1.0, (len(x[::6]), 3))
    delay[:24] = np.tile(([0, 7, 10] if index % 2 else [10, 4, 0]), 8)
    shift[0] = rng.choice([-1.0, 1.0]) * rng.uniform(1.37, 1.54)
    shift[1:] = rng.uniform(0.033, 0.044, 4) * rng.choice([-1.0, 1.0], 4)
    # Keep the actuator bits independent of each corner.
    signs = 2.0 * np.unpackbits(np.uint8((index * 61 + 43) % 128))[1:] - 1.0
    dyn[:] = CENTER + DRIVE * signs * rng.uniform(0.953, 1.0, 7)


def _delayed(rng, index, x, delay, dyn, shift):
    # More lower-side draws while the ball settles during the command queue.
    x[:] = rng.uniform([-1.0, -1.0, -1.0], [1.0, 1.0, -0.41], x.shape)
    x[:9] = rng.uniform([-1.0, 0.907, -1.0], [-0.86, 1.0, -0.764], (9, 3))
    x[9:16] = rng.uniform([0.86, -1.0, -1.0], [1.0, -0.85, -0.861], (7, 3))
    x[16:20] = rng.uniform([-1.0, -0.93, -1.0], [-0.79, 0.62, -0.58], (4, 3))
    delay[:] = rng.choice([4, 6, 7, 8, 9, 10, 10, 10], size=len(x))
    delay[:6] = 10
    shift[0] = -rng.uniform(1.23, 1.54) if index % 4 else rng.uniform(0.95, 1.54)
    if index % 3:
        dyn[:4] = CENTER[:4] + DRIVE[:4] * [1, -1, (-1) ** index, -1] * rng.uniform(
            0.935, 1.0, 4
        )


def draw(kind, index, *, split="train"):
    if type(index) is not int or index not in indices(kind, split):
        raise ValueError("Follow-up profile outside selected split")
    family = KINDS.index(kind)
    seed_index = ORIGIN + PER_FAMILY * family + index
    if kind == "repeat":
        rows, noise, seed = regular.reset(seed_index)
    elif kind == "pressure":
        rows, noise, seed = stress.reset(seed_index)
    else:
        rows, noise, seed = sample(seed_index, boundary=True)
        rng = np.random.default_rng([2026122909, family, index])
        dyn = rows["dynamic"][0].copy()
        shift = rows["shift"][0].copy()
        pos = np.clip(rows["offset"] / OFFSET, -1.0, 1.0)
        delay = rows["lag"].astype(int)
        tweak = {"elevated": _elevated, "crossed": _crossed, "delayed": _delayed}[kind]
        tweak(rng, index, pos, delay, dyn, shift)
        rows["dynamic"] = dyn
        rows["shift"] = shift
        rows["offset"] = pos * OFFSET
        rows["lag"] = delay
    if len(rows) != SHOTS:
        raise ValueError("Incomplete encoder profile")
    return Trial(
        rows["offset"],
        rows["lag"].astype(int),
        rows["target"],
        noise,
        seed,
        rows["dynamic"][0],
        rows["shift"][0],
    )
