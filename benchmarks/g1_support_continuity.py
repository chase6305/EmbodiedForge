"""Additional APG passes for simultaneous support during the G1 pickup.

A total duration target can reward two short contacts as much as one
uninterrupted contact. Use a shared interval for all six fingertips and
keep a margin on both force and signed distance in that interval. At an
inactive constraint the force derivative is zero, but the distance can
still guide a finger back to the ball.
"""

import numpy as np

from embodiedforge.basketball import grip_history

UPDATES = (8, 7, 9)
# Ticks on the command clock, scale on the gap/force terms, minimum load
# (N) and tolerance on changes to early contact (mm). The third pass
# revisits transfers where a single weak frame can split a long hold.
SCHEDULE = (
    (82, 154, 0.92, 1.10, None),
    (79, 158, 0.83, 1.27, 0.032),
    (80, 154, 0.84, 1.41, 0.031),
)


# With a 72 ms observation the pulse starts 16 steps earlier. The last
# column sets the tolerance for the core load-transfer interval.
QUICK_UPDATES = (20, 14, 10)
QUICK_SCHEDULE = (
    (66, 151, 1.12, 1.07, 1.82),
    (62, 154, 0.86, 1.34, 1.25),
    (62, 155, 0.85, 1.36, 0.95),
)


def quick_domains(level, initial, pads):
    """Revisit early transfer at both signs of the ball-size change."""
    if not 0 <= level < len(QUICK_SCHEDULE):
        raise ValueError("Unknown early support stage")
    if level == 0:
        for j, ((i, size, resets), rubber) in enumerate(initial[:28]):
            extra = (0, 3, -2, -2) if j % 2 else (10, -3, 2, 2)
            yield (i, size, [*resets, extra]), rubber
        return
    yield from initial[: 12 if level == 1 else 8]
    small = (
        99,
        40,
        44,
        2,
        14,
        48,
        56,
        33,
        66,
        68,
        114,
        7,
        77,
        123,
        37,
        118,
        107,
        113,
        117,
        122,
    )
    for i in small:
        resets = [
            (0, -3, -2, 2),
            (10, -3, -2, 2),
            (10, 3, 2, -2),
            (10, 3, -2, -2),
            (0, 3, -2, 2),
            (0, 3, -2, -2),
        ]
        yield (i, -1.5, resets), pads(i)
    # For a large ball the furthest rear placement can unload the
    # right index when the motors execute ten steps late.
    if level == 1:
        large = (114, 7, 85, 99, 33, 2, 0, 44, 14, 74, 77, 92, 11, 91, 118, 120, 88, 94)
    else:
        large = (
            96,
            104,
            113,
            13,
            82,
            83,
            76,
            14,
            114,
            112,
            48,
            80,
            18,
            6,
            99,
            33,
            74,
            77,
            91,
            118,
            86,
            108,
        )
    for i in large:
        common = [
            (10, 3, 2, 2),
            (10, 3, -2, -2),
            (0, 3, 2, 2),
            (10, -3, 2, 2),
            (0, -3, -2, -2),
        ]
        resets = [*common, (10, 3, -2, 2)] if level == 1 else [(10, -3, -2, 2), *common]
        yield (i, 1.5, resets), pads(i)
    for i in (7, 40, 68, 95, 99, 110):
        resets = [
            (0, 3, 2, -2),
            (10, 3, 2, -2),
            (10, 3, 2, 2),
            (10, 3, -2, 2),
            (0, -3, 2, -2),
        ]
        yield (i, 0.0, resets), np.zeros(4)


def _transfers(pads):
    """Pair the difficult left and right placements on each physical profile."""
    rng = np.random.default_rng(65098325)
    for j, i in enumerate(
        (44, 122, 99, 33, 34, 114, 106, 40, 19, 102, 29, 71, 122, 14, 103, 106)
    ):
        size = -1.5 if j < 12 else rng.uniform(-1.5, -0.9)
        resets = [(0, -3, -2, 2), (10, -3, -2, 2), (0, 3, 2, -2), (10, 3, -2, -2)]
        yield (i, size, resets), pads(i)
    for j, i in enumerate(
        (68, 2, 0, 4, 112, 8, 99, 114, 120, 74, 75, 77, 91, 83, 102, 106)
    ):
        size = 1.5 if j < 13 else rng.uniform(0.9, 1.5)
        resets = [(10, -3, 2, 2), (0, -3, 2, 2), (10, 3, -2, 2), (10, -3, -2, -2)]
        yield (i, size, resets), pads(i)
    for j, i in enumerate(
        (28, 8, 14, 22, 0, 7, 62, 117, 124, 26, 7, 31, 44, 99, 55, 78)
    ):
        size = (
            0,
            0,
            0,
            0,
            1.5,
            1.5,
            -1.5,
            -1.5,
            -1.5,
            -1.5,
            -1.5,
            -1.5,
            1.5,
            1.5,
            -1.5,
            -1.5,
        )[j]
        resets = [(10, 3, -2, -2), (0, 3, -2, 2), (10, 3, 2, 2), (0, -3, -2, 2)]
        yield (i, size, resets), pads(i) if size else np.zeros(4)


def domains(level, initial, pads):
    """Cover radius and pad extremes without changing the evaluation grid."""
    if not 0 <= level < len(SCHEDULE):
        raise ValueError("Unknown support refinement")
    yield from initial[: (40, 32, 24)[level]]
    if level == 2:
        yield from _transfers(pads)
        return
    rng = np.random.default_rng(9936048)
    for j, i in enumerate(
        (33, 44, 99, 104, 106, 114, 120, 122, 19, 14, 58, 81, 78, 29, 86, 73)
    ):
        size = 1.5 if j < 8 else rng.uniform(1.0, 1.5)
        lag = int(rng.choice([0, 4, 7]))
        resets = [(10, 3, 2, 2), (10, 3, -2, 2), (lag, 3, 2 if j % 2 else -2, 2)]
        yield (i, size, resets), pads(i)
    for j, i in enumerate(
        (64, 35, 55, 51, 45, 103, 102, 105, 12, 37, 78, 66, 72, 118, 85, 4)
    ):
        size = -1.5 if j < 8 else rng.uniform(-1.51, -0.97)
        resets = [
            (0, 3, 2, -2),
            (10, 3, -2, -2),
            (10, 3, 2, -2) if j % 2 else (0, 3, -2, -2),
        ]
        yield (i, size, resets), pads(i)
    if level == 1:
        for j, i in enumerate(
            (77, 83, 91, 75, 94, 92, 74, 57, 28, 8, 14, 44, 99, 106, 102, 122)
        ):
            size = (
                1.5,
                0,
                1.5,
                0,
                1.5,
                0,
                1.5,
                1.5,
                0,
                -1.5,
                -1.5,
                0,
                0.1,
                1.5,
                -0.3,
                0.7,
            )[j]
            resets = [
                (10, -3, -2, -2),
                (0, -3, -2, -2),
                (10, 3, -2, -2),
                (10, 3, 2 if j % 2 else -2, 2),
            ]
            yield (i, size, resets), pads(i) if size else np.zeros(4)


def objective(loss, contacts, previous, tangent, level, window=grip_history.SUPPORT):
    """Use the same pre-step state for contact distances and normal forces."""
    quick = window == grip_history.QUICK_SUPPORT
    if quick:
        start, end, scale, floor, core_scale = QUICK_SCHEDULE[level]
        tolerance = None
    else:
        start, end, scale, floor, tolerance = SCHEDULE[level]
        core_scale = 0.86
    origin = window.start
    # Channels follow hand_geometry.TIPS in the order middle, index, ring.
    gap = contacts.tips_m[:, :, :3] * 1000
    load = contacts.region_n[:, :, :3]
    dg = tangent.tips_m[:, :, :3] * 1000
    df = tangent.region_n[:, :, :3]

    def balance(window, bound, width):
        diff = gap[window, :, 1] - gap[window, :, 2]
        jac = dg[window, :, 1] - dg[window, :, 2]
        loss.above(
            "side_balance", abs(diff) - bound, width, np.sign(diff)[..., None] * jac
        )

    hold = slice(start - origin, end - origin)
    loss.above("contact", gap[hold] + [0.365, 0.18, 0.18], 0.021 * scale, dg[hold])
    loss.above("floor_force", floor - load[hold], 0.28 * scale, -df[hold])
    balance(hold, 0.08, 0.047 * scale)
    peak, width = (19.8, 0.23) if level == 0 and not quick else (19.45, 0.20)
    loss.above("peak", contacts.hand_n - peak, width, tangent.hand_n)
    loss.above("housing", 0.00135 - contacts.housing_m, 0.000029, -tangent.housing_m)
    loss.above(
        "high", contacts.region_n[:, :, :5] - 16.8, 0.43, tangent.region_n[:, :, :5]
    )
    if tolerance is not None:
        # Preserve support already present at the onset of the pulse without
        # copying an overly compressed pad from the original trajectory.
        early = slice(0, 32)
        prior = np.maximum(previous.tips_m[early, :, :3] * 1000, -0.203)
        weight = np.minimum(previous.region_n[early, :, :3], 0.74)
        loss.above("early", gap[early] - prior - 0.026, tolerance, dg[early])
        loss.above("retain", weight - load[early], 0.39, -df[early])
    if quick or level == 2:
        core = slice(86 - origin, 147 - origin)
        loss.above(
            "core_gap", gap[core] + [0.275, 0.115, 0.115], 0.007 * core_scale, dg[core]
        )
        loss.above("core_load", 0.82 - load[core], 0.095 * core_scale, -df[core])
        if not quick:
            balance(core, 0.039, 0.019)
