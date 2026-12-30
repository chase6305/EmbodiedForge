"""Extra G1 resets for load transfer with small and large basketballs.

Use the same offset, ball and drive limits as the follow-up draws. In a
profile include the same range on multiple delays. None of these variations
or the family name is passed to the controller. The default benchmark and
its previous profile IDs stay unchanged.
"""

import numpy as np
from g1_ball_trials import SHOTS
from g1_pad_trials import CENTER, DRIVE, OFFSET, sample
from g1_rise_cases import Trial

KINDS = ("undersize", "oversize")
RANGES = {
    "train": range(1024),
    "development": range(1024, 1280),
    "validation": range(1280, 1792),
}
ORIGIN = 15400960
PER_FAMILY = 8192


def draw(kind, index, *, split):
    if (
        kind not in KINDS
        or split not in RANGES
        or type(index) is not int
        or index not in RANGES[split]
    ):
        raise ValueError("Pickup stress profile outside selected split")
    family = KINDS.index(kind)
    seed_index = ORIGIN + family * PER_FAMILY + index
    rows, noise, seed = sample(seed_index, boundary=True)
    rng = np.random.default_rng([2026122918, family, index])
    signs = 2.0 * np.unpackbits(np.uint8((index * 13 + 17) % 128))[1:] - 1.0
    drive = CENTER + DRIVE * signs * rng.uniform(0.94, 1.0, 7)
    radius = (1.0 if family else -1.0) * rng.uniform(1.30, 1.54)
    pads = rng.uniform(0.031, 0.044, 4) * rng.choice([-1, 1], 4)
    if index % 4 == 0:
        pads[1] = -abs(pads[1])
        pads[2] = abs(pads[2])
    delay = rng.choice([0, 4, 7, 8, 9, 10], SHOTS)
    xyz = rng.uniform(-1.0, 1.0, (SHOTS, 3))
    # Within each of the near, middle and far sets, compare long queues
    # at neighbouring corners and at one interior position.
    for start in (0, 8, 16):
        section = slice(start, start + 8)
        if family:
            xyz[section] = rng.uniform([-0.75, -1.0, 0.78], [0.63, 1.0, 1.0], (8, 3))
            xyz[start : start + 2, 0] = rng.uniform(-1.0, -0.78, 2)
            xyz[start + 2 : start + 4, 0] = rng.uniform(0.78, 1.0, 2)
            delay[section] = [0, 10, 0, 10, 7, 4, 9, 10]
        else:
            xyz[section] = rng.uniform([-1.0, 0.28, -1.0], [-0.77, 1.0, -0.69], (8, 3))
            xyz[start : start + 2, 1] = rng.uniform(0.81, 1.0, 2)
            xyz[start + 5 : start + 7, 1] = rng.uniform(-1.0, -0.64, 2)
            xyz[start + 7, 0] = rng.uniform(-0.53, 0.63)
            delay[section] = [10, 10, 9, 8, 10, 7, 10, 0]
    if len(rows) != SHOTS:
        raise ValueError("Incomplete pickup stress batch")
    return Trial(
        xyz * OFFSET, delay, rows["target"], noise, seed, drive, np.r_[radius, pads]
    )
