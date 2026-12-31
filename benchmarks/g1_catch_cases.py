"""Reproducible physical resets and training-only noise selection for the catch."""

import mujoco as mj
import numpy as np
from g1_lift_readout import support_signals
from g1_support_cases import CORNERS, OFFSETS, STRESS_NOISE, perturb
from g1_support_sensors import (
    TIPS,
    effort_ratio,
    housing_gap_mm,
    instrumented,
    patch_forces,
)
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import THRESHOLD_N, longest_ms

WINDOW = grip.PREPARED_SUPPORT
# Radius offset in mm, profiles, pairs of motor lag and reset corner.
BASE = (
    (0.0, (128, 99, 74, 5, 9, 19, 97, 114), ((4, 3), (10, 2), (0, 7), (10, 5))),
    (
        -1.5,
        (75, 44, 114, 91, 2, 113, 13, 99, 14, 78, 73, 28, 106, 120),
        ((10, 2), (0, 7), (0, 4), (0, 5)),
    ),
    (
        1.5,
        (99, 82, 96, 104, 51, 114, 30, 74, 7, 106, 62, 78, 77, 91),
        ((4, 3), (10, 4), (0, 6), (10, 7)),
    ),
)
# High and zero lag at *all* eight corners for every perturbed ball.
# The remaining offsets revisit weaker grips at intermediate motor lags.
ROBUST = (
    (
        -1.5,
        (13, 109, 73, 41, 74, 70, 72, 7, 51, 49, 86, 99, 114, 106),
        ((4, 3), (7, 3), (4, 5), (7, 5), (4, 6), (7, 6)),
    ),
    (
        1.5,
        (96, 99, 113, 82, 104, 51, 74, 50, 114, 6, 0, 13, 48, 119),
        ((4, 3), (7, 3), (4, 1), (7, 1), (4, 2), (7, 0)),
    ),
    (0.0, (128, 99, 74, 73), ((4, 3), (7, 3), (4, 6), (7, 0))),
)
# The two later passes hold on to low-force shots and revisit small-ball
# cases in which the right wrist plate gets close at a delay of 0 or 20 ms.
LOAD = (
    (
        -1.5,
        (114, 111, 67, 99, 26, 70, 74, 75, 124, 48, 51, 73, 78, 53),
        ((4, 3), (7, 3), (4, 5), (7, 5), (4, 2), (7, 6)),
    ),
    (
        1.5,
        (99, 114, 0, 51, 113, 82, 90, 74, 66, 22, 119, 62, 76, 98),
        ((4, 3), (7, 3), (4, 1), (7, 1), (4, 2), (7, 0)),
    ),
    (0.0, (128, 99, 112, 73, 116, 121, 40, 22), ((4, 3), (7, 3), (4, 6), (7, 0))),
)
CLEARANCE = (
    (
        -1.5,
        (75, 7, 73, 70, 65, 100, 72, 71, 74, 51, 13, 99, 111, 114),
        ((4, 3), (7, 3), (4, 5), (7, 5), (4, 6), (7, 6)),
    ),
    (
        1.5,
        (116, 99, 114, 103, 51, 82, 73, 112, 106, 57, 113, 70, 42, 100),
        ((4, 3), (7, 3), (4, 1), (7, 1), (4, 7), (7, 7)),
    ),
    (0.0, (128, 99, 111, 7, 74, 70, 67, 106), ((4, 3), (7, 3), (4, 6), (7, 0))),
)
# Revisit weak fingers after protecting the wrist. The repeated entries
# use the opposite rubber perturbation, as determined by the slot parity.
FIRM = (
    (
        -1.5,
        (
            75,
            7,
            73,
            70,
            65,
            72,
            71,
            74,
            51,
            13,
            99,
            111,
            114,
            62,
            50,
            30,
            78,
            22,
            14,
            38,
            53,
            78,
        ),
        ((4, 3), (7, 3), (4, 5), (7, 5), (4, 7), (7, 6)),
    ),
    (
        1.5,
        (116, 99, 114, 103, 51, 82, 73, 112, 106, 57, 113, 70, 42, 100, 99, 78),
        ((4, 3), (7, 3), (4, 1), (7, 1), (4, 7), (7, 7)),
    ),
    (
        0.0,
        (128, 99, 111, 7, 74, 70, 67, 106, 114, 78, 51, 14),
        ((4, 3), (7, 3), (4, 6), (7, 0)),
    ),
)
# Include the high-delay, enlarged-ball readings that put the upper
# arm near the torso. Adjacent entries alternate between two pad draws.
ARM = (
    (
        -1.5,
        (
            74,
            73,
            44,
            78,
            86,
            13,
            91,
            75,
            106,
            15,
            77,
            8,
            2,
            45,
            104,
            76,
            46,
            82,
            105,
            106,
            70,
            110,
            71,
            73,
            72,
            7,
        ),
        ((4, 3), (7, 3), (4, 5), (7, 5), (4, 7), (7, 6)),
    ),
    (
        1.5,
        (
            44,
            53,
            40,
            14,
            46,
            45,
            105,
            8,
            106,
            41,
            99,
            43,
            74,
            47,
            77,
            106,
            123,
            119,
            114,
            113,
        ),
        ((4, 3), (7, 3), (4, 1), (7, 1), (4, 7), (7, 7)),
    ),
    (
        0.0,
        (128, 53, 106, 49, 104, 116, 99, 14, 73, 78, 114, 41, 57, 82),
        ((4, 3), (7, 3), (4, 6), (7, 0)),
    ),
)
# Retain both sides of the earlier clearance problem when lowering slip.
# Profile 123 has both pad settings, with the same delayed joint stream.
TRACTION = (
    (
        -1.5,
        (
            74,
            73,
            44,
            78,
            86,
            13,
            91,
            75,
            106,
            38,
            77,
            72,
            2,
            54,
            104,
            16,
            46,
            27,
            105,
            18,
            70,
            31,
            71,
            50,
            52,
            61,
        ),
        ((4, 3), (7, 3), (4, 5), (7, 5), (4, 7), (7, 6)),
    ),
    (
        1.5,
        (
            44,
            53,
            40,
            82,
            46,
            112,
            105,
            81,
            106,
            115,
            91,
            116,
            74,
            14,
            77,
            21,
            123,
            49,
            114,
            83,
            113,
            84,
            16,
            59,
            86,
            121,
            85,
            123,
            72,
            63,
        ),
        ((4, 3), (7, 3), (4, 1), (7, 1), (4, 7), (7, 7)),
    ),
    (
        0.0,
        (128, 53, 106, 49, 104, 116, 99, 14, 73, 78, 114, 41),
        ((4, 3), (7, 3), (4, 6), (7, 0)),
    ),
)
# Use ordinary sensor draws and the two delay endpoints to shape the first
# pressure rise. The preceding arm-constrained fit already includes adverse
# readings. Keep intermediate delays and larger noise for evaluation.
DAMPED = (
    (-1.5, (74, 121, 7, 73, 75, 99, 2, 43, 13), ()),
    (1.5, (29, 96, 44, 31, 113, 53, 82, 48, 62), ()),
    (0.0, (128, 53, 106, 117, 49), ()),
)
# After the damped pass, first preserve the onset on the same reset, then
# rebalance the remainder against a separate set of noisy measurements.
RISE = (
    (-1.5, (78, 26, 16, 86, 91, 106, 61, 83), ((4, 0), (7, 0), (4, 3), (7, 7))),
    (1.5, (99, 50, 51, 96, 104, 7, 106, 62), ((4, 3), (7, 3), (4, 6), (7, 1))),
    (0.0, (128, 22, 53, 104, 73), ()),
)
HOLD = (
    (-1.5, (7, 38, 2, 36, 33, 97, 6, 102, 99, 39), ((4, 3), (7, 3), (4, 6), (7, 5))),
    (1.5, (91, 26, 92, 57, 25, 56, 57, 99, 113, 82), ((4, 3), (7, 3), (4, 6), (7, 7))),
    (0.0, (128, 99, 50, 26, 7), ((4, 3), (7, 3))),
)
INTERVAL = (
    (-1.5, (26, 38, 2, 90, 74, 73, 7, 99, 66, 6), ((4, 1), (7, 6), (4, 7), (7, 5))),
    (1.5, (96, 104, 29, 57, 38, 50, 91, 82, 113, 99), ((4, 1), (7, 3), (4, 6), (4, 7))),
    (0.0, (128, 26, 49, 54, 99), ((4, 3), (7, 3))),
)
# Include ordinary pad draws at the small-ball, forward reset boundary.
# The stress sampler alone gives too little weight to these cases.
FORWARD = (74, 77, 84, 86, 91, 94, 105, 106, 110, 120, 122, 72)
GROUPS = (
    BASE,
    ROBUST,
    LOAD,
    CLEARANCE,
    FIRM,
    ARM,
    TRACTION,
    DAMPED,
    RISE,
    HOLD,
    INTERVAL,
)
SLOTS = tuple((lag, k) for lag in (0, 10) for k in range(len(OFFSETS)))
INITIAL = 32
EXTRA = 18
# Number of candidate measurements, random stream and encoder noise in radians.
NOISE = {
    1: (1024, 416478, STRESS_NOISE),
    2: (222, 1462317, 0.000211),
    3: (554, 12499651, 0.000228),
    4: (512, 5722817, 0.000223),
    5: (640, 8483953, 0.000219),
    6: (512, 39253851, 0.000224),
    9: (434, 9231041, 0.000223),
    10: (318, 17892593, 0.000226),
}


def domains(stage):
    if stage not in range(len(GROUPS)):
        raise ValueError("Invalid catch stage")
    offsets = np.rint(OFFSETS * 1000).astype(int)
    for radius, ids, slots in GROUPS[stage]:
        for k, i in enumerate(ids):
            if stage:
                full = SLOTS[::2] if i == len(CORNERS) else SLOTS
                group = (
                    full
                    if i == len(CORNERS) and GROUPS[stage] in (HOLD, INTERVAL)
                    else full + slots
                )
            else:
                group = slots + ((7, (i + 1) % 8), (0, (i + 3) % 8))
            resets = [(lag, *offsets[s]) for lag, s in group]
            if i == len(CORNERS):
                resets[0] = (0, 0, 0, 0)
            stress = bool(k % 2) != (GROUPS[stage] == RISE)
            yield (i, radius, resets), perturb(i, radius, stress=stress)[1:]
    if GROUPS[stage] == INTERVAL:
        for i in FORWARD:
            resets = [(lag, *offsets[s]) for lag in (0, 10, 4, 7) for s in (4, 6, 7)]
            yield (i, -1.5, resets), perturb(i, -1.5)[1:]


def extra(count):
    return [j for j in (0, 13) if j < count]


def shot_count(stage, groups):
    return sum(
        len(resets)
        + (len(extra(len(resets))) if stage in NOISE and i != len(CORNERS) else 0)
        for (i, _, resets), _ in groups
    )


def readings(joints, count, seed, sigma):
    """Sample the distribution of observed means without materializing every tick.

    Each of the two encoder means combines a common per-joint bias with
    independent white noise averaged over 16 samples. Add both terms before
    rounding. No reading is allowed to see a later joint position.
    """
    rng = np.random.default_rng(seed)
    prefix = joints[grip.FIRST - 1 : WINDOW.readout, grip.JOINTS]
    mean = prefix.reshape(WINDOW.windows, grip.SAMPLES, grip.CHANNELS).mean(1)
    z = rng.normal(size=(count, WINDOW.windows + 1, grip.CHANNELS))
    sensed = mean + (z[:, :1] * 0.25 + z[:, 1:] / np.sqrt(grip.SAMPLES)) * sigma
    return (
        np.rint(sensed.reshape(count, WINDOW.width) / grip.RESOLUTION_RAD)
        * grip.RESOLUTION_RAD
    )


def measure(model, data, start, base, features, table):
    """Run native dynamics to rank only the readings actually simulated."""
    count = len(features)
    steps = 163 - WINDOW.start
    commands = np.broadcast_to(base[:steps], (count, steps, base.shape[-1])).copy()
    commands[:, :, 12:] += (features @ table).reshape(count, steps, -1)
    x0 = np.tile(np.r_[0.0, start], (count, 1))
    path, sensors = rollout.rollout(model, data, x0, commands)
    x = np.concatenate((x0[:, None], path[:, :-1]), axis=1)
    guard = housing_gap_mm(model, x, sensors)[:, 12:].min((1, 2))
    effort = effort_ratio(model, x, commands).max((1, 2))
    force = patch_forces(sensors)[..., TIPS].reshape(count, steps, 6)
    peak = force.max((1, 2))
    # Retain six consecutive short windows per tip to locate a loss
    # of contact even when the global minimum changes fingers.
    shared = force[:, 71 - WINDOW.start : 155 - WINDOW.start]
    blocks = shared.reshape(count, 6, 14, 6).min(2)
    floor = blocks.min((1, 2))
    hold = longest_ms(force.min(2) > THRESHOLD_N)
    weak = np.square(np.maximum(0.63 - shared.min(2), 0.0)).mean(1)
    result = np.column_stack(
        (guard, effort, peak, floor, hold, weak, blocks.reshape(count, -1))
    )
    if not np.isfinite(result).all():
        raise ArithmeticError("Invalid native pickup during noise selection")
    return result


def shortlist(features, values, k=EXTRA):
    """Use a local linear fit to nominate readings, never to score the policy.

    Fit clearance, effort, force peak and individual fingertip minima
    simultaneously. Consider both the worst overall and each digit.
    """
    count = len(values)
    targets = values[:, [0, 1, 2, *range(6, values.shape[-1])]]
    x = features[:count]
    reg = np.eye(x.shape[-1]) * 0.0002
    reg[0, 0] = 0.0
    weights = np.linalg.solve(x.T @ x + reg, x.T @ targets)
    pred = features[count:] @ weights
    floors = pred[:, 3:].min(1)
    by_tip = pred[:, 3:].reshape(len(pred), 6, 6).min(1)
    risks = np.column_stack((pred[:, 0], floors, -pred[:, 1], -pred[:, 2], by_tip))
    rank = risks.argsort(axis=0)
    ordered = dict.fromkeys(
        [*rank[: k // 3, :2].ravel(), *rank[:2, 2:].ravel(), *rank[1:k, :2].ravel()]
    )
    return np.asarray(list(ordered)[:k]) + count


def score(measured, priority=None):
    """Give priority to scarce clearance and sustained unloading."""
    guard, effort, peak, floor, hold, weak = measured[:, :6].T
    clearance = (
        np.maximum(0.0, 1.62 - guard) ** 2 + 4 * np.maximum(0.0, 0.83 - guard) ** 2
    )
    load = (
        np.maximum(0.0, 0.6 - floor) ** 2 * 5
        + weak * 36
        + np.maximum(0.0, 165 - hold) / 110
    )
    high = (
        np.maximum(0.0, effort - 0.88) ** 2 * 90
        + np.maximum(0.0, peak - 19) ** 2 * 0.006
    )
    if priority == "load":
        return load + 0.30 * clearance + 0.07 * high
    if priority == "housing":
        return clearance + 0.05 * load + 0.02 * high
    if priority == "effort":
        return high + 0.02 * load + 0.04 * clearance
    if priority is not None:
        raise ValueError("Unknown contact priority")
    return load + clearance + high


def select(source, index, radius, rubber, poses, readout, stage):
    """Freeze one challenging reading per reset throughout the entire solve."""
    if stage not in NOISE:
        raise ValueError("Expected a catch stage with sensor noise selection")
    draws, seed, sigma = NOISE[stage]
    model = instrumented(source, index, radius, rubber)
    data = mj.MjData(model)
    wave = readout["candidate"][:, : 163 - WINDOW.start]
    table = wave.reshape(len(wave), -1)
    for j, (start, joints, base) in enumerate(poses):
        angles = readings(joints, draws, [seed, index, j], sigma)
        features = support_signals(angles, readout)
        first = features[:INITIAL]
        values = measure(model, data, start, base, first, table)
        selected = features[shortlist(features, values)]
        more = measure(model, data, start, base, selected, table)
        priority = None
        if GROUPS[stage] == FIRM:
            priority = "effort" if radius < 0 and j == 5 else "load"
        if GROUPS[stage] in (ARM, HOLD, INTERVAL):
            priority = "load"
            if index == 119 and j % 4 == 1:
                priority = "effort"
            elif index in (72, 75, 123) and j in (2, 10):
                priority = "housing"
        if GROUPS[stage] == TRACTION:
            priority = "load"
            if radius < 0 and index in (54, 16, 27, 18, 31, 50, 52, 61) and j % 3:
                priority = "effort"
            elif index in (72, 73, 75, 123, 115) and j in (2, 10):
                priority = "housing"
        risk = score(np.concatenate((values, more)), priority)
        yield np.concatenate((first, selected))[risk.argmax()]
