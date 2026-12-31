"""Load transfer in the final part of the rise and the first release pulses.

Tracking a short continuation of the same-world teacher constrains the
handoff state without fitting an obsolete complete release. The forecast
terms only score the trajectory. No auxiliary force enters the dynamics.
"""

import numpy as np
from g1_rise_design import START, STEPS

from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT, SIDES

CONTINUATION = 8


def second(values, jac):
    """Middle order statistic of the three supporting digits per hand."""
    if values.shape[-1] != 3 or jac.shape[:-1] != values.shape:
        raise ValueError("Expected three contact values and matching tangents")
    index = np.argsort(values, axis=-1)[..., 1:2]
    return (
        np.take_along_axis(values, index, axis=-1).squeeze(-1),
        np.take_along_axis(jac, index[..., None], axis=-2).squeeze(-2),
    )


def transfer(loss, contact, tangent, factor):
    """Encourage a second loaded tip as the ball rolls between digits.

    Approach terms need a gradient even before a separated finger develops
    load. Reduce the influence of distant fingers and estimate the gap
    1.6 ms ahead from two consecutive native poses. The two middle ranks
    can select different digits, since an unloading pad can still overlap.
    """
    begin = LIFT.stop - START
    region = (slice(begin * factor, (STEPS - 3) * factor), slice(None), slice(3))
    f, df = contact.region_n[region], tangent.region_n[region]
    g, dg = contact.tips_m[region], tangent.tips_m[region]
    weak, dw = second(f, df)
    gap, derivative = second(g, dg)
    for level, width in ((1.05, 0.0069), (0.43, 0.0036)):
        loss.add(level - weak, width * 1.18, -dw, positive=True)

    def approach(x, dx, span, width):
        scaled = (x + 0.00021) / span
        loss.add(
            span * np.arctan(scaled),
            width * 1.18,
            dx / (1 + scaled**2)[..., None],
            positive=True,
        )

    approach(gap, derivative, 0.00032, 1.28e-6)
    lead = 0.0016 * factor / DT
    predicted, dp = second(
        g[1:] + lead * np.diff(g, axis=0),
        dg[1:] + lead * np.diff(dg, axis=0),
    )
    approach(predicted, dp, 0.00026, 1.54e-6)
    loss.add(f - 15.8, 0.026 * 1.18, df, positive=True)
    loss.add(f - 18.8, 0.006 * 1.18, df, positive=True)

    # Motor ticks relative to reset, before the actuator queue. Keep the
    # left middle finger loaded during the change from index to ring.
    for side, digit, start, stop, weight in (
        ("left", "middle", 191, 213, 1.4),
        ("left", "ring", 197, 210, 0.55),
        ("right", "middle", 176, 188, 0.73),
        ("right", "index", 199, 209, 0.66),
    ):
        window = slice((start - LIFT.stop) * factor, (stop - LIFT.stop) * factor)
        key = (window, SIDES.index(side), REGIONS.index(digit))
        scale = 0.7 * weight
        loss.add(g[key] + 0.000164, 0.81e-6 / scale, dg[key], positive=True)
        loss.add(0.88 - f[key], 0.0026 / scale, -df[key], positive=True)
        loss.add(0.41 - f[key], 0.00132 / scale, -df[key], positive=True)
    return float(1000 * gap.max())


def boundary(loss, old, state, dx, contact, tangent, factor, *, rolling=False):
    """Limit pose, velocity, spin and pad force changes through the handoff."""
    t = STEPS * factor
    if len(state) != t + CONTINUATION * factor + 1:
        raise ValueError("Expected the complete wrist transition and release prefix")
    delta = state[t:] - old.states[t:]
    scale = 0.88 * np.sqrt(factor / len(delta))
    tracking = margin = 1.0
    if rolling:
        from g1_rise_sliding import ARM_MARGIN, ARM_TRACKING

        tracking, margin = ARM_TRACKING, ARM_MARGIN
    for axis, width, limit, excess in (
        (slice(36, 39), 3.2e-6, 0.00083, 1.9e-7),
        (slice(78, 81), 5.6e-5, 0.018, 7.8e-6),
        (slice(81, 84), 0.00195, 0.23, 0.00012),
        (slice(7, 36), 0.000038 * tracking, 0.008 * margin, 8.6e-6 * tracking),
        (slice(49, 78), 0.00115 * tracking, 0.3 * margin, 0.00021 * tracking),
    ):
        v, d = delta[:, axis], dx[t:, axis]
        loss.add(v, width / scale, d)
        loss.cap(v, limit, excess / scale, d)
    loss.add(
        contact.region_n[t:] - old.force[t:],
        0.01 / 0.88,
        tangent.region_n[t:],
    )

    # Each candidate must also pass the exact terminal displacement check
    # in the line search. Give the solver a slope before hitting the bound.
    offset = delta[0, 36:39]
    length = np.sqrt(offset @ offset + 1e-16)
    slope = (offset @ dx[t, 36:39]) / length
    for target, width in (
        (0.00048, 1.2e-6),
        (0.00091, 4.6e-7),
        (0.00128, 1.25e-7),
        (0.00152, 4.4e-8),
    ):
        loss.add(
            np.array([length - target]),
            width / np.sqrt(factor),
            slope[None],
            positive=True,
        )
    return dict(
        delta_speed_mm_s=float(1000 * np.linalg.norm(delta[0, 78:81])),
        delta_spin_rad_s=float(np.linalg.norm(delta[0, 81:84])),
    )


def displacement_margin(loss, old, state, dx, factor):
    """Penalize ball drift before it reaches the per-shot 1.85 mm cutoff."""
    t = STEPS * factor
    offset = state[t, 36:39] - old.states[t, 36:39]
    length = np.sqrt(offset @ offset + 1e-16)
    slope = (offset @ dx[t, 36:39]) / length
    for level, width in (
        (0.00075, 2.8e-7),
        (0.0012, 5.4e-8),
        (0.00142, 1.9e-8),
        (0.00158, 7e-9),
    ):
        loss.add(
            np.array([length - level]),
            width / np.sqrt(factor),
            slope[None],
            positive=True,
        )
