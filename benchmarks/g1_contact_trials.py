"""Training domains for the G1 release.

The actuator, ball and delay parameters go only to the simulator. Each stage
is followed by a separate inverse fit using the resulting physical motion.
"""

import numpy as np

from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import BALL_RADIUS, ArmDynamics, build_scene

# mass, ball friction, proportional gain, derivative gain, link inertia,
# armature, passive damping. These profiles are only visible to the simulator.
NOMINAL = (0.605, 0.90, 1.0, 1.0, 1.0, 1.0, 0.0)
SHARE = (
    NOMINAL,
    (0.602, 0.956, 0.972, 1.027, 0.991, 0.978, 0.010),
    (0.630, 0.752, 0.970, 0.975, 1.009, 1.024, 0.019),
    (0.623, 0.770, 1.030, 0.971, 1.009, 0.980, 0.012),
    (0.582, 1.070, 0.972, 1.029, 0.990, 1.019, 0.015),
    (0.627, 0.810, 0.970, 1.028, 1.009, 1.021, 0.015),
    (0.583, 0.990, 1.030, 0.973, 0.991, 0.981, 0.013),
    (0.618, 1.010, 1.029, 1.030, 0.993, 0.988, 0.020),
)
TRANSITION = (
    NOMINAL,
    (0.630, 1.10, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.625, 0.82, 0.972, 1.014, 1.002, 0.985, 0.016),
    (0.626, 0.97, 1.030, 0.970, 1.008, 1.018, 0.014),
    (0.580, 0.75, 1.030, 0.970, 1.010, 0.975, 0.020),
    (0.630, 0.75, 0.970, 0.970, 1.010, 0.975, 0.020),
    (0.592, 1.08, 1.030, 0.973, 1.005, 0.977, 0.010),
    (0.609, 0.78, 0.971, 1.024, 0.992, 1.017, 0.018),
    (0.630, 0.75, 0.970, 0.970, 1.010, 1.025, 0.020),
    (0.630, 0.75, 0.970, 1.030, 0.990, 1.025, 0.020),
    (0.630, 0.75, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.630, 1.10, 0.970, 0.970, 1.010, 1.025, 0.020),
)


REACH = (
    NOMINAL,
    (0.630, 1.10, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.630, 0.75, 0.970, 1.030, 1.010, 1.025, 0.020),
    (0.626, 0.97, 1.030, 0.970, 1.008, 1.018, 0.014),
    (0.580, 0.75, 1.030, 0.970, 1.010, 0.975, 0.020),
    (0.630, 0.75, 0.970, 0.970, 1.010, 0.975, 0.020),
    (0.580, 1.10, 0.970, 1.030, 0.990, 0.975, 0.020),
    (0.630, 1.10, 0.970, 1.030, 1.010, 1.025, 0.020),
    (0.630, 0.823, 0.975, 1.005, 1.001, 1.025, 0.020),
    (0.58, 0.75, 1.030, 1.030, 0.990, 0.975, 0.020),
    (0.630, 0.75, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.630, 1.10, 0.970, 0.970, 1.010, 1.025, 0.020),
)


SUPPORT = (
    NOMINAL,
    (0.580, 0.75, 1.030, 0.970, 1.010, 0.975, 0.020),
    (0.580, 0.75, 1.030, 0.970, 1.010, 1.025, 0.0),
    (0.630, 0.75, 1.030, 0.970, 1.010, 1.025, 0.020),
    (0.630, 0.75, 1.030, 0.970, 1.010, 0.975, 0.0),
    (0.630, 0.75, 1.030, 0.970, 0.990, 1.025, 0.0),
    (0.630, 0.75, 1.030, 0.970, 1.010, 1.025, 0.0),
    (0.630, 0.75, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.630, 0.75, 0.970, 1.030, 1.010, 1.025, 0.0),
    (0.630, 0.75, 0.970, 0.970, 1.010, 1.025, 0.0),
    (0.630, 0.75, 0.970, 0.970, 1.010, 0.975, 0.020),
    (0.630, 0.75, 1.030, 1.030, 0.990, 0.975, 0.020),
    (0.630, 1.10, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.630, 1.10, 0.970, 0.970, 1.010, 1.025, 0.0),
    (0.580, 1.10, 1.030, 0.970, 0.990, 1.025, 0.020),
    (0.580, 0.75, 0.970, 1.030, 0.990, 0.975, 0.0),
)


BALANCE = (
    NOMINAL,
    (0.580, 1.10, 0.970, 0.970, 1.010, 1.025, 0.0),
    (0.580, 1.10, 0.970, 1.030, 1.010, 1.025, 0.0),
    (0.580, 1.10, 1.030, 0.970, 1.010, 1.025, 0.020),
    (0.630, 1.10, 1.030, 1.030, 0.990, 0.975, 0.0),
    (0.630, 1.10, 0.970, 0.970, 0.990, 1.025, 0.02),
    (0.580, 0.75, 1.030, 0.970, 1.010, 0.975, 0.0),
    (0.630, 0.75, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.630, 0.75, 0.970, 1.030, 0.990, 0.975, 0.0),
    (0.630, 0.75, 0.970, 0.970, 1.010, 1.025, 0.0),
    (0.630, 0.75, 1.030, 0.970, 1.010, 0.975, 0.020),
    (0.630, 0.75, 1.030, 0.970, 1.010, 0.975, 0.0),
    (0.630, 1.10, 0.970, 1.030, 1.010, 1.025, 0.020),
    (0.630, 0.75, 0.970, 1.030, 1.010, 1.025, 0.0),
    (0.630, 0.75, 0.970, 0.970, 0.990, 0.975, 0.020),
    (0.580, 0.75, 0.970, 0.970, 0.990, 1.025, 0.0),
)


ENTRY = (
    NOMINAL,
    (0.630, 1.10, 0.970, 1.030, 1.010, 1.025, 0.020),
    (0.580, 1.10, 0.970, 1.030, 1.010, 1.025, 0.0),
    (0.580, 1.10, 1.030, 0.970, 1.010, 1.025, 0.020),
    (0.630, 1.10, 1.030, 1.030, 0.990, 0.975, 0.0),
    (0.630, 1.10, 0.970, 0.970, 1.010, 1.025, 0.02),
    (0.580, 0.75, 1.030, 0.970, 1.010, 0.975, 0.0),
    (0.630, 0.75, 0.970, 1.030, 1.010, 0.975, 0.020),
    (0.630, 0.75, 0.970, 1.030, 1.010, 1.025, 0.0),
    (0.630, 0.75, 0.970, 0.970, 1.010, 1.025, 0.0),
    (0.630, 0.75, 1.030, 0.970, 1.010, 0.975, 0.0),
    (0.580, 0.75, 0.970, 0.970, 0.990, 1.025, 0.0),
)


SPACING = (
    NOMINAL,
    (0.63, 0.75, 0.97, 1.03, 1.01, 1.025, 0.02),
    (0.63, 0.75, 0.97, 1.03, 1.01, 0.975, 0.02),
    (0.58, 0.75, 1.03, 0.97, 1.01, 0.975, 0.0),
    (0.58, 1.10, 1.03, 0.97, 1.01, 1.025, 0.0),
    (0.58, 1.10, 1.03, 0.97, 1.01, 0.975, 0.02),
    (0.58, 0.75, 1.03, 0.97, 0.99, 1.025, 0.0),
    (0.58, 0.75, 0.97, 0.97, 1.01, 0.975, 0.02),
    (0.63, 1.10, 0.97, 1.03, 1.01, 1.025, 0.0),
    (0.63, 0.75, 0.97, 0.97, 1.01, 1.025, 0.02),
    (0.63, 1.10, 1.03, 1.03, 0.99, 0.975, 0.02),
    (0.58, 0.75, 0.97, 1.03, 1.01, 1.025, 0.02),
)


EASE = (
    NOMINAL,
    (0.58, 0.75, 1.03, 0.97, 1.01, 0.975, 0.02),
    (0.58, 0.75, 1.03, 0.97, 1.01, 0.975, 0.0),
    (0.58, 0.75, 1.03, 0.97, 1.01, 1.025, 0.0),
    (0.63, 0.75, 1.03, 0.97, 1.01, 0.975, 0.02),
    (0.63, 1.10, 1.03, 1.03, 1.01, 0.975, 0.0),
    (0.63, 1.10, 1.03, 1.03, 0.99, 0.975, 0.0),
    (0.63, 0.75, 0.97, 1.03, 1.01, 0.975, 0.02),
    (0.63, 0.75, 0.97, 0.97, 1.01, 0.975, 0.02),
    (0.63, 1.1, 0.97, 1.03, 1.01, 1.025, 0.02),
    (0.63, 0.75, 0.97, 1.03, 1.01, 1.025, 0.02),
    (0.63, 1.1, 0.97, 1.03, 1.01, 1.025, 0.0),
    (0.58, 1.1, 0.97, 1.03, 1.01, 1.025, 0.0),
    (0.58, 1.1, 0.97, 1.03, 0.99, 1.025, 0.0),
    (0.58, 0.75, 1.03, 0.97, 0.99, 1.025, 0.0),
    (0.63, 0.75, 1.03, 1.03, 0.99, 0.975, 0.0),
)


TAPER = (
    *EASE,
    (0.58, 0.75, 0.97, 0.97, 0.99, 1.025, 0.0),
    (0.58, 0.75, 0.97, 0.97, 0.99, 1.025, 0.02),
    (0.63, 0.75, 1.03, 1.03, 0.99, 0.975, 0.02),
    (0.63, 0.75, 1.03, 1.03, 0.99, 1.025, 0.02),
    (0.63, 0.75, 0.97, 1.03, 0.99, 0.975, 0.02),
    (0.63, 0.75, 0.97, 1.03, 0.99, 1.025, 0.02),
    (0.63, 1.1, 0.97, 1.03, 0.99, 1.025, 0.02),
    (0.63, 1.1, 1.03, 0.97, 1.01, 1.025, 0.02),
)


PROFILES = {
    "taper": TAPER,
    "ease": EASE,
    "spacing": SPACING,
    "entry": ENTRY,
    "balance": BALANCE,
    "support": SUPPORT,
    "share": SHARE,
    "transition": TRANSITION,
    "reach": REACH,
}
SEEDS = {
    "taper": 8264109,
    "ease": 54302531,
    "spacing": 392610,
    "entry": 3740078,
    "balance": 968793,
    "support": 636781,
    "share": 53722,
    "transition": 530971,
    "reach": 28583,
}


def spec(profile):
    mass, mu, kp, kv, inertia, armature, damping = profile
    return dict(
        mass=mass,
        friction=mu,
        dynamics=ArmDynamics(
            kp_scale=kp,
            kv_scale=kv,
            mass_scale=inertia,
            armature_scale=armature,
            damping=damping,
        ),
    )


def trial_model(source, profile, shift):
    radius, *pad = shift
    model = build_scene(
        source, form="adaptive", radius=BALL_RADIUS + radius * 1e-3, **profile
    )
    RubberDynamics(*(1 + np.asarray(pad))).apply(model)
    return model


def _support(index, rng):
    """Challenge fast arms under load and slow arms at the end of the push."""
    targets = np.array(
        [
            [2.0, 0],
            [2.6, 0],
            [3.2, 0],
            [3.20, -0.076],
            [3.20, -0.076],
            [3.2, 0.077],
            [3.2, -0.076],
            [3.2, 0.075],
            [2.0, -0.05],
            [2.0, 0.05],
            [2.62, -0.062],
            [2.08, 0.047],
            [2.6, 0.062],
            [3.17, -0.072],
        ]
    )
    offsets = (
        np.array(
            [[0, 0, 0]] * 3
            + [
                [-3, 2, -2],
                [-3, -2, -2],
                [3, -2, 2],
                [3, -2, -2],
                [3, 2, 2],
                [-3, 2, -2],
                [3, 2, 2],
                [3, -2, 2],
                [3, -2, 2],
                [3, 2, 2],
                [-3, 2, 2],
            ]
        )
        * 0.001
    )
    delays = np.array([0, 0, 0, 9, 10, 10, 10, 4, 10, 4, 4, 0, 0, 5])
    if index in (2, 3, 4, 6):
        offsets[8] = [0.003, 0.002, 0.002]
        delays[8] = 10
        delays[7] = 10
        delays[11] = 7
    if index in (1, 5, 8, 10, 11):
        offsets[11] = [0.003, 0.002, 0.002]
        delays[11] = 0
    if index:
        offsets[1] = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
        delays[1] = rng.integers(0, 11)
    return targets, offsets, delays, rng


def _balance(index, rng, *, entry=False):
    """Exercise both two-finger propulsion and the start of follow-through."""
    targets = np.array(
        [
            [2.0, 0],
            [2.6, 0],
            [3.2, 0],
            [3.2, -0.076],
            [3.2, -0.076],
            [3.2, 0.077],
            [3.15, -0.076],
            [3.2, 0.075],
            [2.0, -0.05],
            [2.0, 0.049],
            [2.62, -0.062],
            [2.0, 0.047],
            [2.0, 0.047],
            [3.18, -0.074],
        ]
    )
    offsets = (
        np.array(
            [[0, 0, 0]] * 3
            + [
                [3, -2, 2],
                [-3, -2, 2],
                [3, -2, -2],
                [-3, 2, -2],
                [3, 2, -2],
                [-3, -2, -2],
                [3, -2, -2],
                [3, -2, 2],
                [3, 2, 2],
                [-3, 2, -2],
                [3, 2, 2],
            ]
        )
        * 0.001
    )
    delays = np.array([0, 0, 0, 10, 10, 10, 9, 10, 10, 10, 4, 4, 4, 3])
    if entry:
        # Cover the shallow mid-range arc as well as the far throw.
        targets[[3, 9, 12]] = [[2.6, -0.062], [2.45, 0.056], [2.69, 0.063]]
        delays[[3, 12]] = [8, 0]
    if index in (7, 8, 9, 13) or (entry and index in (1, 2, 5)):
        offsets[11] = [-0.003, -0.002, -0.002]
        delays[11] = 10
        offsets[13] = [0.003, -0.002, -0.002]
        delays[13] = 10
    if index in (2, 3, 4, 5):
        offsets[6] = [0.003, 0.002, 0.002]
        delays[6] = 10
    if entry and index in (1, 2, 5, 7, 8):
        targets[[3, 10]] = [[2.6, 0.062], [2.5, 0.056]]
        offsets[[3, 10]] = [[0.003, 0.002, 0.002], [-0.003, -0.002, -0.002]]
        delays[[3, 10]] = 10
    if index:
        offsets[1] = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
        delays[1] = rng.integers(0, 11)
    return targets, offsets, delays, rng


def _spacing(index, rng):
    """Recover aim range on slower and faster drives at high launch angles."""
    targets = np.array(
        [
            [2.0, 0],
            [2.6, 0],
            [3.2, 0],
            [3.2, -0.076],
            [3.2, -0.076],
            [3.2, 0.077],
            [3.2, 0.074],
            [3.2, 0.075],
            [2.0, -0.05],
            [2.45, 0.056],
            [2.62, -0.062],
            [2.0, 0.047],
            [2.69, 0.063],
            [3.2, -0.075],
            [3.17, 0.074],
            [3.2, -0.075],
            [2.0, -0.047],
        ]
    )
    offsets = (
        np.array(
            [[0, 0, 0]] * 3
            + [
                [3, -2, 2],
                [-3, -2, 2],
                [3, -2, -2],
                [-3, 2, -2],
                [-3, -2, -2],
                [-3, -2, -2],
                [3, -2, -2],
                [3, -2, 2],
                [3, 2, 2],
                [-3, 2, -2],
                [3, 2, 2],
                [3, 2, 2],
                [-3, -2, -2],
                [3, 2, -2],
            ]
        )
        * 0.001
    )
    delays = np.array([0, 0, 0, 10, 10, 10, 10, 10, 10, 10, 4, 4, 0, 0, 0, 0, 4])
    if index:
        offsets[1] = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
        delays[1] = rng.integers(0, 11)
    return targets, offsets, delays, rng


def _ease(index, rng):
    """Protect foot support and ease pressure through finger withdrawal."""
    targets = np.array(
        [
            [2.0, 0],
            [2.6, 0],
            [3.2, 0],
            [3.2, -0.076],
            [3.2, -0.076],
            [3.2, 0.077],
            [3.2, 0.074],
            [3.2, 0.075],
            [2.0, -0.05],
            [2.55, 0.056],
            [2.62, 0.062],
            [2.0, 0.047],
            [2.69, 0.063],
            [3.2, -0.075],
            [3.2, 0.075],
            [3.2, -0.075],
            [3.2, 0.075],
            [2.04, 0.046],
            [3.2, -0.075],
            [3.2, 0.073],
            [3.2, -0.077],
            [3.23, 0.066],
            [3.21, 0.075],
            [2.1, -0.046],
        ]
    )
    offsets = (
        np.array(
            [[0, 0, 0]] * 3
            + [
                [-3, -2, -2],
                [3, -2, 2],
                [-3, -2, -2],
                [-3, 2, -2],
                [3, -2, 2],
                [-3, -2, -2],
                [3, 2, 2],
                [-3, -2, -2],
                [3, -2, 2],
                [3, -2, -2],
                [3, 2, 2],
                [-3, 2, -2],
                [-3, -2, -2],
                [-3, 2, 2],
                [3, -2, -2],
                [-3, 2, -2],
                [3, 2, 2],
                [3, -2, 2],
                [3, -2, -2],
                [-3, 2, 2],
                [-3, -2, 2],
            ]
        )
        * 0.001
    )
    delays = np.array(
        [0, 0, 0, 10, 10, 4, 7, 7, 10, 4, 10, 0, 7, 0, 0, 7, 7, 4, 0, 10, 0, 10, 10, 7]
    )
    if index in (7, 8, 9, 10, 11):
        offsets[4] = [0.003, -0.002, -0.002]
        delays[5] = 10
        delays[6] = 10
    if index in (5, 6, 15):
        offsets[3] = [-0.003, 0.002, 0.002]
    if index:
        offsets[1] = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
        delays[1] = rng.integers(0, 11)
    return targets, offsets, delays, rng


def _taper(index, rng):
    """Rehearse guide-hand unloading after one simulated aim adjustment."""
    targets = np.array(
        [
            [2.0, 0],
            [2.6, 0],
            [3.2, 0],
            [2.02, 0.048],
            [2.0, -0.048],
            [2.0, 0.048],
            [2.02, -0.048],
            [2.58, 0.063],
            [2.61, -0.063],
            [2.61, 0.062],
            [2.60, -0.061],
            [2.64, 0.062],
            [2.53, -0.060],
            [3.18, -0.076],
            [3.2, 0.075],
            [3.2, 0.075],
            [3.2, 0.075],
            [3.2, -0.076],
            [3.2, 0.077],
            [3.2, -0.075],
            [3.2, 0.075],
            [3.2, -0.075],
            [3.2, 0.076],
            [3.22, -0.074],
        ]
    )
    offsets = (
        np.array(
            [[0, 0, 0]] * 3
            + [
                [3, -2, 2],
                [-3, 2, 2],
                [-3, 2, -2],
                [3, -2, -2],
                [-3, -2, -2],
                [3, -2, -2],
                [3, -2, -2],
                [-3, -2, -2],
                [3, -2, 2],
                [-3, -2, 2],
                [3, -2, 2],
                [3, -2, 2],
                [-3, -2, -2],
                [-3, -2, -2],
                [-3, -2, -2],
                [-3, 2, 2],
                [3, -2, -2],
                [3, 2, 2],
                [3, -2, 2],
                [-3, 2, 2],
                [-3, 2, -2],
            ]
        )
        * 0.001
    )
    delays = np.array(
        [
            0,
            0,
            0,
            0,
            7,
            10,
            10,
            10,
            10,
            10,
            10,
            0,
            4,
            0,
            0,
            10,
            6,
            10,
            7,
            10,
            0,
            4,
            10,
            10,
        ]
    )
    if index:
        offsets[1] = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
        delays[1] = rng.integers(0, 11)
    if index % 3 == 1:
        targets[11, 1] *= -1
        delays[[6, 19]] = 7
    if index % 3 == 2:
        targets[18, 1] *= -1
        delays[[3, 11, 13]] = 4
    return targets, offsets, delays, rng


def trials(stage, index):
    """Build near and far launches, including simultaneous offset and delay."""
    rng = np.random.default_rng([SEEDS[stage], index])
    if stage == "spacing":
        return _spacing(index, rng)
    if stage == "ease":
        return _ease(index, rng)
    if stage == "taper":
        return _taper(index, rng)
    if stage == "support":
        return _support(index, rng)
    if stage in ("balance", "entry"):
        return _balance(index, rng, entry=stage == "entry")
    n = 8 if stage == "share" else 12
    targets = rng.uniform([1.99, -0.031], [3.21, 0.031], size=(n, 2))
    targets[:3] = [[2.0, 0], [2.6, 0], [3.2, 0]]
    offsets = rng.uniform(-1, 1, (n, 3)) * [0.003, 0.002, 0.002]
    delays = rng.integers(0, 11, n)
    if index < 5:
        offsets[:3] = 0
        delays[:3] = 0
    targets[3:6] = [[3.14, 0.012], [2.04, -0.015], [2.85, -0.019]]
    targets[6:8, 0] = [2.0, 3.19]
    delays[3:6] = [10, 9, 5]
    offsets[6] = [0.0025, -0.0016, 0.0018 if index % 2 else -0.0018]
    offsets[7] = -offsets[6]
    if stage == "share":
        return targets, offsets, delays, rng

    offsets[3:6] = [[0.003, 0.002, 0.002], [-0.003, 0.002, 0.002], [-0.002, 0, -0.002]]
    offsets[8:] = [
        [-0.003, -0.002, -0.002],
        [0.003, -0.002, -0.002],
        [0.003, 0.002, 0.002],
        [-0.003, 0.002, -0.002],
    ]
    delays[5:] = [5, 0, 10, 10, 10, 3, 9]
    if index in (5, 8, 9, 10):
        targets[4] = [2.28, -0.023]
        offsets[4] = [-0.003, 0.002, -0.002]
        delays[4] = 10
    if stage == "transition":
        targets[5:] = [
            [2.57, -0.048],
            [3.2, 0.062],
            [3.18, -0.063],
            [2.0, -0.057],
            [2.06, 0.053],
            [3.2, -0.063],
            [3.2, 0.062],
        ]
        if index in (1, 2, 3, 4, 7):
            targets[6:8] = [[3.2, 0.063], [3.18, -0.061]]
            offsets[6:8] = [[-0.001, 0.001, 0.002], [-0.002, 0.002, 0.002]]
    elif stage == "reach":
        targets[3:] = [
            [3.17, -0.061],
            [2.0, 0.063],
            [2.86, -0.043],
            [3.12, -0.047],
            [3.19, -0.058],
            [2.28, -0.052],
            [2.61, 0.044],
            [3.2, -0.062],
            [3.2, 0.062],
        ]
        offsets[5:9] = [
            [-0.003, 0.002, -0.002],
            [-0.003, 0.002, -0.002],
            [0.003, 0.002, 0.002],
            [0.003, -0.002, 0.002],
        ]
        delays[5:9] = [7, 4, 5, 10]
    return targets, offsets, delays, rng


def training_targets(stage, targets, aim):
    """Free up room at both ends of the clipped inverse map.

    The launch is conditioned on the current aim. Ask the motion to absorb
    part of that correction before re-fitting the inverse. Optimizer errors
    are measured against these auxiliary targets, never scored as shots.
    """
    if stage == "share":
        return targets
    if stage == "transition":
        blend = np.where(targets[:, 0] > 2.9, 0.43, 0.36)
        lateral = 0.25
    elif stage == "reach":
        blend = np.clip((targets[:, 0] - 2.39) * 1.38, 0.27, 1.02)
        lateral = 0.19
    elif stage == "balance":
        blend, lateral = np.full(len(targets), 0.075), 0.16
    elif stage == "spacing":
        blend, lateral = np.clip((targets[:, 0] - 2.39) * 1.38, 0.31, 1.04), 0.175
    elif stage == "ease":
        blend, lateral = np.clip((targets[:, 0] - 2.35) * 0.37, 0.17, 0.29), 0.38
    elif stage == "taper":
        blend, lateral = np.full(len(targets), 0.26), 0.39
    elif stage == "entry":
        blend, lateral = np.full(len(targets), 0.25), 0.34
    elif stage == "support":
        blend, lateral = np.full(len(targets), 0.12), 0.52
    else:
        raise ValueError("Unknown launch calibration stage")
    return targets + (aim - targets) * np.column_stack(
        (blend, np.full(len(targets), lateral))
    )


def merge_slots(previous, selected):
    """Keep earlier difficult resets as the calibration moves to new ones.

    Preserve the order of both profiles and slots for reproducible reductions.
    A repeated reset has the weight of a single observation.
    """
    merged = {i: list(slots) for i, slots in previous.items()}
    for i, slots in selected.items():
        merged[i] = list(dict.fromkeys([*merged.get(i, ()), *slots]))
    return merged
