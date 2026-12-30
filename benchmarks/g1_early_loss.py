"""Keep the wrist shell clear while carrying the ball on six fingertips.

The solver starts at the first queued support pose (tick 36). Its first
eight commands are independent of the measured joint history. Each motor
target remains constant over the selected number of integration steps.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from g1_contact_loss import NormalEquations
from g1_rise_loss import SLIP

from embodiedforge.basketball.scene import DT, SPEED


def support_span(force, factor, *, continuous=False):
    """Pick one 150 ms reference interval before taking any derivatives."""
    floor = np.min(force, axis=(1, 2))
    spans = np.lib.stride_tricks.sliding_window_view(floor, 75 * factor)
    deficit = np.maximum(0.85 - spans, 0)
    score = (
        deficit.mean(1)
        + 0.5 * deficit.max(1)
        + 0.00018 * (np.arange(len(spans)) / factor - 17) ** 2
    )
    if continuous:
        # A high average can hide complete unloading for one step. Keep
        # the weakest sample above 0.25 N whenever possible. Otherwise
        # start from the strongest uninterrupted span in this very trial.
        minimum = spans.min(1)
        target = min(0.25, minimum.max())
        score = np.where(minimum >= target - 1e-9, score, np.inf)
    first = int(score.argmin())
    return slice(first, first + 75 * factor)


def retained_span(force, factor, span):
    """Freeze all 150 ms windows that initially clear 0.15 N on every tip.

    These windows overlap because the complete support horizon is shorter
    than 300 ms. A single slice covers their union with the selected span.
    If none qualifies, keep just the original span.
    """
    count = 75 * factor
    if not 0 <= span.start < span.stop <= len(force) < 2 * count or (
        span.stop - span.start != count
    ):
        raise ValueError("Expected overlapping 150 ms support windows")
    floor = force.min(axis=(1, 2))
    spans = np.lib.stride_tricks.sliding_window_view(floor, count)
    starts = np.flatnonzero(spans.min(axis=1) >= 0.15)
    if not len(starts):
        return span
    return slice(
        min(span.start, int(starts[0])), max(span.stop, int(starts[-1]) + count)
    )


def best_floor(force, factor):
    """Best lower bound on six loaded tips over the first support horizon."""
    floor = force.min((1, 2))
    return float(
        np.lib.stride_tricks.sliding_window_view(floor, 75 * factor).min(1).max()
    )


def reference(ctrl, state, contact, factor, *, continuous=False):
    """Freeze the warm-start pressure and its timing for the whole fit."""
    f = contact.region_n[:, :, :3]
    span = support_span(f, factor, continuous=continuous)
    v = contact.slip_m_s[span, :, SLIP]
    speed = np.sqrt((v * v).sum(-1) + 0.002**2)
    return SimpleNamespace(
        ctrl=ctrl,
        state=state,
        force=f,
        span=span,
        path_limit_mm=float(speed.sum(0).max() * (1000 * DT / factor)),
        speed_limit=float((speed * f[span]).sum() / (f[span].sum() + 1e-8)),
    )


def tip_balance(loss, force, df, span, speed, ds, factor):
    """Protect the weakest tip without concentrating load on another.

    The force ceiling covers the whole pickup. Only the fixed, continuously
    supported window contributes to the floor and load-weighted slip speed.
    Keep the weight of each speed residual constant across integration clocks.
    """
    for level, width in ((17.8, 0.061), (21.5, 0.012), (23.4, 0.0035), (24.4, 0.00135)):
        loss.add(force - level, width, df, positive=True)
    f, d = force[span], df[span]
    for level, width in ((0.245, 0.000118), (0.195, 0.000045)):
        loss.add(level - f, width, -d, positive=True)
    total = f.sum() + 1e-8
    mean = (speed * f).sum() / total
    slope = (ds * f[..., None] + (speed - mean)[..., None] * d).sum((0, 1, 2)) / total
    for target, width in ((0.034, 0.000073), (0.055, 0.000042)):
        loss.add(
            np.array([mean - target]),
            width / np.sqrt(factor),
            slope[None],
            positive=True,
        )


def resist_slide(loss, force, df, span, speed, ds, factor):
    """Limit individual pad travel and transient slip on the frozen 150 ms.

    Integrate speed even if a fingertip unloads. A zero-force sample must
    not reduce the cost by taking a sliding fingertip off the ball. True
    loaded paths are measured independently with the contact threshold.
    """
    duration_ms = DT * 1000 / factor
    travel = speed.sum(0) * duration_ms
    derivative = ds.sum(0) * duration_ms
    for level, width in ((6.6, 0.022), (8.0, 0.0072), (9.5, 0.0028), (10.8, 0.00125)):
        loss.add(travel - level, width / np.sqrt(factor), derivative, positive=True)
    for level, width in ((0.082, 0.00057), (0.115, 0.00019), (0.147, 0.000084)):
        loss.add(speed - level, width, ds, positive=True)
    for level, width in ((0.23, 0.000112), (0.176, 0.000032)):
        loss.add(level - force[span], width, -df[span], positive=True)
    loss.add(force - 22.65, 0.0046, df, positive=True)


def preserve_paths(loss, old, f, df, speed, ds, factor):
    """Do not pay for better load sharing with greater travel in the same shot.

    Integrate every pad, even if briefly unloaded, in both the reference
    and the candidate. A separate weighted mean keeps the loaded portion
    from getting faster while the unloaded portion slows down.
    """
    ms = 1000 * DT / factor
    travel = speed.sum(0) * ms
    slope = ds.sum(0) * ms
    for margin, width in (
        (-0.20, 0.0028),
        (0.03, 0.00072),
        (0.24, 0.00022),
        (0.47, 0.000069),
    ):
        loss.add(
            travel - old.path_limit_mm - margin,
            width / np.sqrt(factor),
            slope,
            positive=True,
        )
    total = f.sum() + 1e-8
    mean = (speed * f).sum() / total
    jac = (ds * f[..., None] + (speed - mean)[..., None] * df).sum((0, 1, 2)) / total
    for margin, width in ((0.0003, 0.000009), (0.0015, 0.0000033)):
        loss.add(
            np.array([mean - old.speed_limit - margin]),
            width / np.sqrt(factor),
            jac[None],
            positive=True,
        )


def spread_load(loss, force, df, span, displacement, jac, factor):
    """Share fingertip load without losing contact or shifting the ball.

    A positive residual f_i - p * sum(f) penalizes any tip above share p.
    Express it in newtons, so unloaded fingers never give a 0/0 derivative.
    Keep an absolute force floor, and limit both peak and total force.
    """
    f, d = force[span], df[span]
    total, dtotal = f.sum(-1, keepdims=True), d.sum(-2, keepdims=True)
    for share, width in (
        (0.815, 0.048),
        (0.867, 0.013),
        (0.900, 0.0044),
        (0.931, 0.00158),
    ):
        loss.add(f - share * total, width, d - share * dtotal, positive=True)
    for floor, width in ((0.72, 0.0046), (0.45, 0.00104), (0.32, 0.00037)):
        loss.add(floor - f, width, -d, positive=True)
    loss.add(force - 22.35, 0.0023, df, positive=True)
    loss.add(total - 23.0, 0.019, dtotal, positive=True)

    # Penalize endpoint drift before the line search hits its 1.7 mm limit.
    # Score once per shot, irrespective of the number of solver substeps.
    distance = np.sqrt(displacement @ displacement + 1e-22)
    slope = displacement @ jac / distance
    for limit, width in ((0.00105, 2.1e-6), (0.00135, 4.7e-7), (0.00155, 1.25e-7)):
        loss.add(
            np.array([distance - limit]),
            width / np.sqrt(factor),
            slope[None],
            positive=True,
        )


@dataclass(frozen=True)
class ClockStage:
    """Soft constraints for the same six tips on all integration clocks.

    Floor pairs specify (normal force in N, residual width in N). The
    leading interval is counted in motor ticks, independent of substeps.
    """

    ticks: int
    lead_weight: float
    floors: tuple[tuple[float, float], ...]
    speed_m_s: float
    speed_width: float
    penalty_rate: float


CLOCK_STAGES = {
    "onset": ClockStage(
        2, 1.0, ((0.164, 0.000024), (0.132, 0.000009)), 0.15870, 2.3e-7, 1.4e9
    ),
    "hold": ClockStage(
        3,
        1.45,
        ((0.265, 0.000063), (0.193, 0.000019), (0.161, 0.000009)),
        0.15345,
        3.6e-7,
        3.6e9,
    ),
    "sustain": ClockStage(
        4,
        1.45,
        ((0.345, 0.000081), (0.257, 0.000030), (0.222, 0.000015)),
        0.14925,
        5.9e-7,
        5.2e9,
    ),
}


def lead_load(loss, force, df, factor, stage):
    """Use measured fingertip forces even at a closed, unloaded contact."""
    lead = slice(0, stage.ticks * factor)
    if stage.lead_weight > 1:
        for floor, width in stage.floors:
            loss.add(floor - force, width, -df, positive=True)
    for floor, width in stage.floors:
        loss.add(
            floor - force[lead], width / stage.lead_weight, -df[lead], positive=True
        )


def protect_clock(loss, c, dc, span, initial, factor, *, stage=None):
    """Load the actual tip patches on one preselected motor interval.

    A closed approach can still carry zero normal force on this soft
    model. Use the per-tip separation rate as well as separation to
    avoid opening just before the start. Do not count the phalanx.
    """
    from embodiedforge.basketball.finger_loads import THRESHOLD_N

    force = c.tip_normal_n[span]
    df = dc.tip_normal_n[span]
    gap = c.tips_m[span, :, :3]
    dg = dc.tips_m[span, :, :3]
    if force.shape != (75 * factor, 2, 3) or gap.shape != force.shape:
        raise ValueError("Incomplete aligned pickup trace")
    for floor, scale in ((0.44, 0.00058), (0.225, 0.000093), (0.165, 0.000036)):
        loss.add(floor - force, scale, -df, positive=True)
    for floor, scale in ((0.00011, 6.7e-7), (0.000055, 1.5e-7)):
        loss.add(gap + floor, scale, dg, positive=True)
    # A forward separation forecast also supplies a derivative when a
    # releasing fingertip is still intersecting the sphere.
    horizon = 0.0011 * factor / DT
    loss.add(
        gap[:-1] + horizon * np.diff(gap, axis=0) + 0.000045,
        2.3e-7,
        dg[:-1] + horizon * np.diff(dg, axis=0),
        positive=True,
    )
    if stage is not None:
        lead_load(loss, force, df, factor, stage)
    weak = force.min((1, 2))
    return dict(
        min_clock_n=float(weak.min()),
        min_clock_margin_n=float(weak.min() - min(0.128, 0.985 * initial)),
        max_clock_missing_ms=float((weak <= THRESHOLD_N).sum() * (1000 * DT / factor)),
        clock_interrupted=int(weak.min() <= THRESHOLD_N),
    )


def preserves_grip(initial, candidate):
    """Don't trade a good fixed span for a different window after a slip update."""
    return (
        candidate["min_support_n"] >= min(initial["min_support_n"], 0.145) - 1e-9
        and (
            "min_retained_n" not in initial
            or candidate["min_retained_n"]
            >= min(initial["min_retained_n"], 0.13) - 1e-9
        )
        and candidate["min_guard_mm"] >= min(initial["min_guard_mm"], 0.15) - 1e-9
        and candidate["peak_span_travel_mm"] <= initial["peak_span_travel_mm"] + 1e-9
        and candidate["peak_span_speed_mm_s"] <= initial["peak_span_speed_mm_s"] + 1e-9
    )


def score(
    model,
    old,
    trace,
    c,
    dx,
    dc,
    du,
    factor,
    *,
    reserve=False,
    balance=False,
    limit_slip=False,
    spread_tip_load=False,
    clock_stage=None,
):
    """Differentiate loads, clearances and the state at the second decision."""
    loss = NormalEquations(du.shape[-1])
    f, df = c.region_n[:, :, :3], dc.region_n[:, :, :3]
    gap, dg = c.tips_m[:, :, :3], dc.tips_m[:, :, :3]
    z = old.span
    retained = {}
    if hasattr(old, "clock_span"):
        retained["clock_metrics"] = protect_clock(
            loss, c, dc, old.clock_span, old.clock_floor, factor, stage=clock_stage
        )
    if hasattr(old, "retained"):
        window = old.retained
        retained["min_retained_n"] = float(f[window].min())
        # The main span already has a strong floor. Cover only its flanks
        # here so the same integration step never gains weight twice.
        for edge in (slice(window.start, z.start), slice(z.stop, window.stop)):
            for floor, width in ((0.24, 0.000133), (0.175, 0.000023)):
                loss.add(floor - f[edge], width, -df[edge], positive=True)
            loss.add(gap[edge] + 0.000074, 1.8e-6, dg[edge], positive=True)
    # Complement direct normal force with a geometric gradient when a
    # contact is absent. Keep force and geometry in N and metres.
    for level, scale in (
        (0.85, 0.016),
        (0.60, 0.004),
        (0.44, 0.00098),
        (0.31, 0.00023),
        (0.205, 0.00008),
    ):
        loss.add(level - f[z], scale, -df[z], positive=True)
    loss.add(
        np.minimum(0.98 * old.force[z], 0.925) - f[z], 0.006, -df[z], positive=True
    )
    loss.add(np.minimum(0.975 * old.force, 0.65) - f, 0.025, -df, positive=True)
    loss.add(gap[z] + 0.000108, 7.2e-6, dg[z], positive=True)
    loss.add(gap[z] + 0.000058, 1.5e-6, dg[z], positive=True)
    loss.add(-0.00091 - gap, 1.9e-5, -dg, positive=True)
    for level, scale in ((18, 0.165), (22.9, 0.054), (25, 0.014)):
        loss.add(f - level, scale, df, positive=True)
    loss.add(4.0 - c.hand_n, 0.095, -dc.hand_n, positive=True)
    loss.add(c.hand_n - 22, 0.13, dc.hand_n, positive=True)
    for level, scale in (
        (0.00106, 5.5e-6),
        (0.00068, 1.7e-6),
        (0.00043, 6.8e-7),
        (0.00024, 2.7e-7),
        (0.000125, 1.9e-7),
    ):
        loss.add(level - c.housing_m, scale, -dc.housing_m, positive=True)
    loss.add(35 - c.foot_n[:], 1.25, -dc.foot_n, positive=True)
    velocity = c.slip_m_s[z, :, SLIP]
    dv = dc.slip_m_s[z, :, SLIP]
    speed = np.sqrt((velocity**2).sum(-1) + 0.002**2)
    ds = np.einsum("...i,...ij->...j", velocity / speed[..., None], dv)
    if balance or limit_slip:
        tip_balance(loss, f, df, z, speed, ds, factor)
    if limit_slip:
        resist_slide(loss, f, df, z, speed, ds, factor)
    loss.add(speed, 0.0048, ds)
    loss.add(speed - 0.061, 0.0022, ds, positive=True)
    ms = DT * 1000 / factor
    travel = speed.sum(axis=0) * ms
    loss.add(travel - 4.5, 0.05, ds.sum(axis=0) * ms, positive=True)

    x = trace.states
    control = trace.steps[:, 84:113]
    limit = model.actuator_forcerange[:, 1]
    kp = model.actuator_gainprm[:, 0] / limit
    kv = model.actuator_biasprm[:, 2] / limit
    effort = (control - x[:-1, 7:36]) * kp + x[:-1, 49:78] * kv
    de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kv[:, None]
    for level, scale in (
        (0.91, 0.0022),
        (0.947, 0.00053),
        (0.972, 0.000103),
        (0.985, 0.000022),
        (0.993, 0.000008),
    ):
        loss.cap(effort, level, scale, de)
    if reserve:
        # A change in one wrist can move the worst request to the other,
        # tens of ticks earlier. Put a margin on every unsaturated request
        # before the largest deficits dominate the least-squares step.
        for level, scale in (
            (0.878, 0.00091),
            (0.907, 0.00024),
            (0.934, 0.000059),
            (0.952, 0.000017),
            (0.970, 0.0000062),
        ):
            loss.cap(effort, level, scale, de)
    loss.cap(x[:, 49:78] / SPEED, 0.81, 0.004, dx[:, 49:78] / SPEED[:, None])

    # Keep the second pickup decision well-conditioned and avoid sharp
    # changes just before the late release. Refit on the new observations.
    delta = x - old.state
    if spread_tip_load:
        spread_load(loss, f, df, z, delta[-1, 36:39], dx[-1, 36:39], factor)
        preserve_paths(loss, old, f[z], df[z], speed, ds, factor)
        if clock_stage is not None:
            loss.add(
                speed - clock_stage.speed_m_s,
                clock_stage.speed_width,
                ds,
                positive=True,
            )
    for j, path, endpoint in (
        (slice(36, 39), 0.00125, 0.000022),
        (slice(78, 81), 0.050, 0.00069),
        (slice(81, 84), 0.49, 0.014),
        (slice(7, 36), 0.0067, 0.00063),
        (slice(49, 78), 0.44, 0.017),
    ):
        loss.add(delta[:, j], path, dx[:, j])
        loss.add(delta[-1, j], endpoint / np.sqrt(factor), dx[-1, j])
    for k, scale in enumerate((0.00165, 0.00032, 0.00011)):
        loss.add(
            np.diff(control[::factor] - old.ctrl, n=k, axis=0),
            scale / np.sqrt(factor),
            np.diff(du[::factor], n=k, axis=0),
        )
    loss.loss /= factor
    loss.gram /= factor
    loss.gradient /= factor
    return loss, dict(
        min_guard_mm=float(1000 * c.housing_m.min()),
        min_support_n=float(f[z].min()),
        min_span_margin_n=best_floor(f, factor)
        - min(0.13, 0.9 * best_floor(old.force, factor)),
        min_hand_n=float(c.hand_n.min()),
        peak_digit_n=float(f.max()),
        peak_demand=float(np.abs(effort).max()),
        max_drift_mm=float(np.linalg.norm(delta[-1, 36:39]) * 1000),
        peak_span_travel_mm=float(travel.max()),
        peak_span_speed_mm_s=float(1000 * speed.max()),
        **retained,
    )
