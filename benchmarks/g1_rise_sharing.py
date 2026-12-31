"""Limit time on one finger during both changes of grip.

All forces and gaps come from the same native contact trace. These are
training residuals only. The evaluator still thresholds actual pad forces.
The time windows count motor ticks from reset, before the actuator delay.
"""

import numpy as np
from g1_rise_design import START, STEPS
from g1_rise_sliding import INDEX, MIDDLE, RIGHT

from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT

RING = REGIONS.index("ring")
PALM = REGIONS.index("palm")


def other_load_gate(force, jac=None):
    """Smooth proxy for the other regions together carrying very little.

    Ignore only the strongest *digit*, even if the palm carries more.
    The existing minimum hand-load loss handles completely unloaded hands.
    This proxy supplies a slope near the 0.1 N measurement threshold.
    """
    first = np.argmax(force[..., :PALM], axis=-1)
    include = np.arange(force.shape[-1]) != first[..., None]
    others = (force * include).sum(-1)
    level = 0.255
    gate = level**2 / (level**2 + others**2)
    if jac is None:
        return gate
    derivative = np.einsum("...ki,...k->...i", jac, include)
    slope = -2 * others * gate**2 / level**2
    return gate, derivative * slope[..., None]


def duration(loss, old, contact, tangent, factor):
    """Do not trade a short handoff for a longer one at a different time."""
    area = slice((LIFT.stop - START) * factor, STEPS * factor)
    # A single digit can also stop carrying the ball if its whole hand
    # lets go. Give the solver a usable slope before the 1.5 N hard
    # acceptance test, including when the leading digit is changing.
    hand = contact.region_n[area].sum(axis=2)
    dh = tangent.region_n[area].sum(axis=2)
    for limit, width in (
        (3.0, 0.0015),
        (2.5, 0.00036),
        (2.1, 0.000091),
        (1.85, 0.00003),
        (1.7, 0.000011),
        (1.6, 0.000004),
    ):
        loss.add(limit - hand, width, -dh, positive=True)
    gate, dg = other_load_gate(contact.region_n[area], tangent.region_n[area])
    baseline = other_load_gate(old.force[area])
    ms = DT * 1000 / factor
    value = gate.sum(0) * ms
    before = baseline.sum(0) * ms
    derivative = dg.sum(0) * ms
    # Compensate for the division by substeps after all terms are added.
    scale = 0.65 * np.sqrt(factor)
    for ratio, floor, width in (
        (0.70, 4.0, 0.018),
        (0.965, 3.5, 0.0072),
        (1.13, 5.5, 0.0039),
    ):
        loss.add(
            value - np.maximum(ratio * before, floor),
            width / scale,
            derivative,
            positive=True,
        )
    # Protect the shared portion between the two single-digit intervals.
    shared = slice((194 - LIFT.stop) * factor, (211 - LIFT.stop) * factor)
    loss.add(
        (gate[shared] - baseline[shared]).sum(0) * ms - 1.0,
        0.0058 / scale,
        dg[shared].sum(0) * ms,
        positive=True,
    )


def approach(loss, contact, tangent, factor):
    """Use gap derivatives even if the next pad has zero normal force."""
    for digit, start, stop, weight, target in (
        (MIDDLE, 195, 212, 0.65, 1.12),
        (MIDDLE, 186, 195, 0.47 * 0.65, 1.12),
        (RING, 187, 193, 0.42, 1.08),
        (INDEX, 190, 196, 0.42 * 0.63, 0.8),
        (INDEX, 207, 217, 0.45, 0.88),
    ):
        key = (slice((start - START) * factor, (stop - START) * factor), RIGHT, digit)
        gap, dg = contact.tips_m[key], tangent.tips_m[key]
        force, df = contact.region_n[key], tangent.region_n[key]
        horizon = 0.00088 * factor / DT
        for value, jac, width in (
            (gap, dg, 1.11e-6),
            (
                gap[1:] + horizon * np.diff(gap),
                dg[1:] + horizon * np.diff(dg, axis=0),
                1.85e-6,
            ),
        ):
            loss.add(value + 0.000157, width / weight, jac, positive=True)
        for level, width in ((target, 0.0035), (0.38, 0.00128)):
            loss.add(level - force, width / weight, -df, positive=True)
    key = (slice((193 - START) * factor, (213 - START) * factor), RIGHT, INDEX)
    for level, width in ((12.5, 0.025), (15.1, 0.0072)):
        loss.add(
            contact.region_n[key] - level,
            width / 0.65,
            tangent.region_n[key],
            positive=True,
        )


def nearer_gap(gap, jac):
    """Smooth minimum of the neighbouring index and ring clearances."""
    span = 0.00028
    best = gap.min(-1)
    exp = np.exp((best[..., None] - gap) / span)
    total = exp.sum(-1)
    weights = exp / total[..., None]
    return best - span * np.log(total), np.einsum("...k,...ki->...i", weights, jac)


def transfer(loss, contact, tangent, factor):
    """Keep a neighbour near the middle pad as the ring pad unloads."""
    start = 182
    area = (slice((start - START) * factor, STEPS * factor), RIGHT, slice(3))
    gap, dg = contact.tips_m[area], tangent.tips_m[area]
    force, df = contact.region_n[area], tangent.region_n[area]
    for level, width in ((13.3, 0.024), (16.2, 0.0064), (18.0, 0.003)):
        loss.add(force - level, width / 1.18, df, positive=True)

    # Whichever neighbour is nearer may take the load. The index must
    # then be available before the start of the shared interval.
    first = (slice(None, (197 - start) * factor), [INDEX, RING])
    near, derivative = nearer_gap(gap[first], dg[first])
    for level, width in ((-0.00016, 1.32e-6), (0.00058, 0.48e-6)):
        loss.add(near - level, width / 0.81, derivative, positive=True)
    key = (slice((192 - start) * factor, (196 - start) * factor), INDEX)
    loss.add(gap[key] + 0.00016, 1.55e-6 / 0.81, dg[key], positive=True)

    # Avoid losing index contact too early in the last 18 ms. Penalize
    # separation rate in metres per motor tick on all three clocks.
    end = (slice((211 - start) * factor, None), INDEX)
    g, slope = gap[end], dg[end]
    weight = np.linspace(0.5, 1.0, len(g))
    loss.add(
        (g + 0.000165) * weight,
        1.31e-6 / 0.66,
        slope * weight[:, None],
        positive=True,
    )
    loss.add(0.96 - force[end], 0.0019 / 0.66, -df[end], positive=True)
    loss.add(
        np.diff(g) * factor - 0.00014,
        5.7e-7 / 0.66,
        np.diff(slope, axis=0) * factor,
        positive=True,
    )


def reserve(loss, old, contact, tangent, factor):
    """Keep both hands engaged while the late wrist command starts.

    This transition precedes the large middle-finger load. A short dip in
    the total hand force can vanish in a duration objective even if it
    leaves almost no support. Measure the actual sum of finger and palm
    loads on the motor clock. A light grip need not copy a large impact.
    """
    part = slice((LIFT.stop - START) * factor, STEPS * factor)
    hand = contact.region_n[part].sum(axis=2)
    jac = tangent.region_n[part].sum(axis=2)
    previous = old.force[part].sum(axis=2)
    first = slice(0, (184 - LIFT.stop) * factor)
    loss.add(
        np.minimum(0.92 * previous[first], 4.2) - hand[first],
        0.00165,
        -jac[first],
        positive=True,
    )
    for level, width in ((3.45, 0.0018), (2.85, 0.00032), (2.4, 0.000095)):
        loss.add(level - hand, width, -jac, positive=True)


def index_approach(loss, contact, tangent, factor):
    """Keep the right index close to the ball through the transfer.

    A pseudo-Huber residual bounds the influence of large positive gaps.
    Taper the eight continuation commands, which are re-fitted after pickup.
    A rate term discourages opening a new gap just before pressure feedback.
    """
    key = (slice((211 - START) * factor, None), RIGHT, INDEX)
    gap, dg = contact.tips_m[key], tangent.tips_m[key]
    force, df = contact.region_n[key], tangent.region_n[key]
    ticks = 211 + np.arange(len(gap)) / factor
    weight = 1 - 0.83 * np.clip((ticks - 219) / 7, 0, 1)
    value = (gap + 0.00017) * weight
    root = np.hypot(1, value / 0.00039)
    scale = np.sqrt(2 / (1 + root))
    derivative = scale * (0.5 + 0.5 / root)
    loss.add(value * scale, 1.42e-6, dg * (weight * derivative)[:, None], positive=True)
    loss.add((1.25 - force) * weight, 0.00197, -df * weight[:, None], positive=True)
    for rate, width in ((0.000072, 5.5e-7), (0.000169, 2.44e-7)):
        loss.add(
            np.diff(gap) * factor - rate,
            width,
            np.diff(dg, axis=0) * factor,
            positive=True,
        )


def second_clearance(gaps, jac):
    """Smooth median of the three support gaps, even with zero pad loads.

    Subtract a smooth minimum and maximum from their sum. Equal gaps
    have equal partial derivatives, including when the leading pad swaps.
    The ratio form avoids exponentiating an unshifted distance.
    """
    if gaps.shape[-1] != 3 or jac.shape[:-1] != gaps.shape:
        raise ValueError("Expected gaps and derivatives of three fingertips")
    width = 0.000085
    value = gaps.sum(-1)
    slope = np.ones_like(gaps)
    for sign in (-1, 1):
        z = sign * gaps
        top = z.max(-1)
        raw = np.exp((z - top[..., None]) / width)
        total = raw.sum(-1)
        value -= sign * (top + width * np.log(total))
        slope -= raw / total[..., None]
    return value, np.einsum("...i,...ij->...j", slope, jac)


def balance(loss, old, contact, tangent, factor):
    """Keep a second pad within reach in both halves of the handoff.

    Closing a separated pad has no normal-force derivative. Penalize
    geometric separation as well as elapsed time at low secondary load.
    A bounded gap cost alone would miss the most distant pads.
    """
    area = slice((LIFT.stop - START) * factor, STEPS * factor)
    distance, dx = second_clearance(
        contact.tips_m[area, :, :3], tangent.tips_m[area, :, :3]
    )
    for limit, width in ((-0.000118, 1.28e-6), (0.00045, 0.66e-6)):
        loss.add(distance - limit, width, dx, positive=True)
    # A smooth estimate of time without a second tip. The distance
    # gate supplies a slope on both sides of contact initiation. Actual
    # solo times are still counted from the unsmoothed region forces.
    soft, ds = other_load_gate(contact.region_n[area], tangent.region_n[area])
    width = 0.00018
    gap = distance + 0.00006
    root = np.hypot(gap, width)
    inactive = 0.5 + 0.5 * gap / root
    di = (0.5 * width**2 / root**3)[..., None] * dx
    solo = 0.58 * soft + 0.42 * inactive
    jac = 0.58 * ds + 0.42 * di
    before = other_load_gate(old.force[area])
    ms = DT * 1000 / factor
    split = (190 - LIFT.stop) * factor
    for window, target, floor, scale in (
        (slice(None), 0.45, 10.0, 0.0064),
        (slice(None, split), 0.68, 6.5, 0.0059),
        (slice(split, None), 0.68, 6.5, 0.0059),
    ):
        goal = np.maximum(target * before[window].sum(0) * ms, floor)
        loss.add(
            solo[window].sum(0) * ms - goal,
            scale / np.sqrt(factor),
            jac[window].sum(0) * ms,
            positive=True,
        )
