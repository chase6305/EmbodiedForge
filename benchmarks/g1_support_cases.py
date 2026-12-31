"""Identical G1 pickup resets for local training and full ONNX shots.

These profiles form a development set. Their fixed R-Elbow target is
invisible to both pickup decisions, and is used only at release.
"""

import itertools
from dataclasses import asdict

import numpy as np

CORNERS = list(
    itertools.product(
        (0.58, 0.63),
        (0.75, 1.1),
        (0.97, 1.03),
        (0.97, 1.03),
        (0.99, 1.01),
        (0.975, 1.025),
        (0.0, 0.02),
    )
)
RADII = (0.0, -1.5, 1.5)
OFFSETS = np.array(
    list(itertools.product((-0.003, 0.003), (-0.002, 0.002), (-0.002, 0.002)))
)
LAG = np.repeat([0, 10], len(OFFSETS))
OFFSET = np.tile(OFFSETS, (2, 1))
SEED = 72928
NOISE = 0.0002
COUNT = len(CORNERS) * len(RADII) * len(LAG)
# Separate development sweep. The same encoder draw is reused across sizes.
STRESS_LAG = np.repeat([0, 4, 7, 10], len(OFFSETS))
STRESS_OFFSET = np.tile(OFFSETS, (4, 1))
STRESS_SEED = 5751897
STRESS_NOISE = 0.00023
STRESS_COUNT = len(CORNERS) * len(RADII) * len(STRESS_LAG)


def versions(stages):
    """Name each fitted pulse, then compare both complete pickup schedules."""
    if not isinstance(stages, int) or stages < 1:
        raise ValueError("Expected at least one support checkpoint")
    names = tuple(f"stage{i + 1}" for i in range(stages))
    return ("reference", *names, "previous", "updated")


def perturb(i, radius, *, stress=False):
    if stress:
        pads = np.random.default_rng([i, 4591211]).choice([-1, 1], 4) * 0.04
        return np.r_[radius, pads]
    pads = (
        np.random.default_rng([9, i, 83]).choice([-1, 1], 4) * 0.04
        if radius
        else np.zeros(4)
    )
    return np.r_[radius, pads]


def settings(index, *, stress=False):
    """Reconstruct the exact reset and noise stream for a selected throw."""
    lag, offset, seed, count = (
        (STRESS_LAG, STRESS_OFFSET, STRESS_SEED, STRESS_COUNT)
        if stress
        else (LAG, OFFSET, SEED, COUNT)
    )
    if not isinstance(index, (int, np.integer)) or not 0 <= index < count:
        raise ValueError("Expected a support grid index")
    group, slot = divmod(int(index), len(lag))
    profile, j = divmod(group, len(RADII))
    return dict(
        profile=profile,
        slot=slot,
        shift=perturb(profile, RADII[j], stress=stress).tolist(),
        delay=int(lag[slot]),
        offset=offset[slot].tolist(),
        seed=seed + profile,
    )


def trial(index, *, stress=False):
    if stress:
        return make_trial(
            settings(index, stress=True), len(STRESS_LAG), noise=STRESS_NOISE
        )
    return make_trial(settings(index), len(LAG))


def make_trial(item, noise_batch, *, noise=NOISE):
    """Recreate a single launch from a measured batch slot, including its noise."""
    from g1_contact_trials import spec

    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.relaxed_lift import RubberDynamics
    from embodiedforge.basketball.scene import BALL_RADIUS

    p = spec(CORNERS[item["profile"]])
    radius, *pads = item["shift"]
    return dict(
        spot=asdict(next(x for x in SPOTS if x.name == "R-Elbow")),
        mass=p["mass"],
        friction=p["friction"],
        dynamics=asdict(p["dynamics"]),
        radius=BALL_RADIUS + radius * 0.001,
        rubber=asdict(RubberDynamics(*(1 + value for value in pads))),
        offset=item["offset"],
        delay=item["delay"],
        encoder_sigma=noise,
        noise_seed=item["seed"],
        noise_slot=item["slot"],
        noise_batch=noise_batch,
    )
