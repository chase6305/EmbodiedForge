"""Development cases for finding guide-hand recontacts after pressure fitting.

Use the fixed sign combinations of four pad properties from the pickup
stress test. Cross them with both radius extremes, the eight offsets, two
queues and three target vectors. The two known recontacts go first even in
a short debug pass. A separate random test measures generalization. The
opposite bearing reuses the offset, encoder trace and pad draw of each trial.
"""

import itertools
from dataclasses import asdict

import numpy as np

from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import ArmDynamics

PROFILES = tuple(
    itertools.product(
        (0.58, 0.63), (0.75, 1.1), (-1, 1), (-1, 1), (-1, 1), (-1, 1), (0, 1)
    )
)
TARGETS = ((3.1992, 0.075), (2.0, 0.047), (2.6, 0.061))
OFFSETS = tuple(itertools.product((-0.003, 0.003), (-0.002, 0.002), (-0.002, 0.002)))
COUNT = len(PROFILES) * 2 * len(TARGETS) * 2 * len(OFFSETS)
RECONTACTS = (7640, 7644)
# Keep the five smallest estimated margins of the initial pressure trial
# available for direct reproduction with physical rim and net collisions.
TIGHT = (8979, 9011, 19697, 19705, 19877)


def edge_case(
    i,
    seed,
    scale,
    torque_scale,
    radius_mm,
    radius_jitter_mm,
    rubber_jitter,
    *,
    random_pads=False,
    opposite_bearing=False,
):
    """At each range replay the same sensor draw for a given reset and delay."""
    delays = (0, 4, 7, 10) if random_pads else (0, 10)
    profile, side, reach, slot = np.unravel_index(
        i, (len(PROFILES), 2, len(TARGETS), len(delays) * len(OFFSETS))
    )
    profile, side, slot = map(int, (profile, side, slot))
    mass, mu, p, v, m, a, d = PROFILES[profile]
    dx, dy = TARGETS[reach]
    dy *= (-1) ** (slot // 2 + int(opposite_bearing))
    # Zero robot yaw. Preserve the exact local target vector used during
    # stress testing, including 0.08 mm outside 3.2 m on the longest shot.
    direction = float(np.rad2deg(np.arctan2(dy, dx)))
    spot = Spot(f"pad-{i:05d}", float(np.hypot(dx, dy)), direction, direction)
    dynamics = ArmDynamics(
        kp_scale=1 + p * scale * 0.03,
        kv_scale=1 + v * scale * 0.03,
        torque_scale=torque_scale,
        mass_scale=1 + m * scale * 0.01,
        armature_scale=1 + a * scale * 0.025,
        damping=d * scale * 0.02,
    )
    if random_pads:
        rng = np.random.default_rng([seed, 2 * side, profile])
        pads = (1 + rubber_jitter * rng.choice([-1, 1], 4)).tolist()
    else:
        pads = [1 + rubber_jitter * (-1) ** (profile // 2**k) for k in range(4)]
    return dict(
        spot=asdict(spot),
        offset=list(OFFSETS[slot % 8]),
        mass=mass,
        friction=mu,
        delay=delays[slot // len(OFFSETS)],
        dynamics=asdict(dynamics),
        radius=radius_mm * 0.001 + (2 * side - 1) * radius_jitter_mm * 0.001,
        rubber=asdict(RubberDynamics(*pads)),
        encoder_sigma=0.0002 * scale,
        noise_seed=seed + profile + 26 * side,
        noise_slot=slot,
        **(dict(noise_batch=32) if random_pads else {}),
    )


def stress_cases(
    seed,
    count,
    scale,
    torque_scale,
    radius_mm,
    radius_jitter_mm,
    rubber_jitter,
    *,
    random_pads=False,
    indices=None,
    opposite_bearing=False,
):
    size, focus = (2 * COUNT, TIGHT) if random_pads else (COUNT, RECONTACTS)
    # Independent draws for the two sides of the randomized test allow
    # varying just the pads at nominal size. The fixed schedule tests
    # both size extremes with a single rubber setting per profile.
    if not 0 < count <= size:
        raise ValueError(f"Select between 1 and {size} pad trials")
    if (
        rubber_jitter <= 0
        or radius_jitter_mm < 0
        or (not random_pads and not radius_jitter_mm)
    ):
        raise ValueError(
            "Select positive rubber jitter and, for pad-edge, positive radius jitter"
        )
    if indices is not None:
        if (
            len(indices) != count
            or len(set(indices)) != count
            or any(type(i) is not int or not 0 <= i < size for i in indices)
        ):
            raise ValueError("Expected distinct valid pad trial indices")
        order = indices
    else:
        rest = np.delete(np.arange(size), focus)
        order = itertools.chain(
            focus, np.random.default_rng([seed, 1546]).permutation(rest)
        )
    for i in itertools.islice(order, count):
        yield edge_case(
            int(i),
            seed,
            scale,
            torque_scale,
            radius_mm,
            radius_jitter_mm,
            rubber_jitter,
            random_pads=random_pads,
            opposite_bearing=opposite_bearing,
        )
