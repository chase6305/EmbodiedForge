"""Refine an existing G1 arm handoff against intermittent fingertip contact.

The response is shared across targets. Constraints on the release apply
to the sum of the trained wave and the new spline evaluated at each motor
tick. The initial calibrated controller is kept as the flight reference.
"""

from dataclasses import dataclass

import g1_arm_handoff as arm
import g1_arm_handoff_loss as objective
import numpy as np
from g1_contact_loss import NormalEquations
from scipy.linalg import cho_factor, cho_solve

from embodiedforge.basketball.adaptive import HANDOFF_STEPS
from embodiedforge.basketball.finger_loads import PUSH
from embodiedforge.basketball.scene import DT

# Frozen training slots. Screened profiles 512..679 and 1280..1447
# for early/late finger unloading, high force, low support, torque and
# changes in flight. The original six anchor groups include the three
# independent finite-difference probes.
CASES = (
    *arm.CASES[:6],
    ("regular", 675, (11, 9)),
    ("regular", 517, (0, 8)),
    ("regular", 667, (0,)),
    ("regular", 649, (3,)),
    ("regular", 589, (4,)),
    ("regular", 631, (0,)),
    ("regular", 513, (6,)),
    ("regular", 654, (0, 22)),
    ("regular", 526, (22,)),
    ("regular", 630, (6,)),
    ("regular", 582, (14,)),
    ("regular", 602, (1,)),
    ("regular", 542, (12, 7, 11)),
    ("regular", 670, (23,)),
    ("regular", 657, (6,)),
    ("regular", 533, (12, 15)),
    ("regular", 642, (4,)),
    ("regular", 546, (15,)),
    ("regular", 618, (9,)),
    ("regular", 669, (24,)),
    ("regular", 592, (20,)),
    ("regular", 514, (7, 22)),
    ("regular", 578, (16,)),
    ("regular", 590, (1,)),
    ("regular", 562, (13,)),
    ("regular", 606, (12,)),
    ("regular", 674, (12,)),
    ("regular", 637, (1,)),
    ("regular", 646, (16,)),
    ("regular", 586, (15,)),
    ("regular", 671, (8,)),
    ("regular", 613, (12,)),
    ("regular", 565, (16,)),
    ("regular", 541, (5,)),
    ("regular", 591, (22,)),
    ("regular", 679, (2,)),
    ("stress", 1403, (9, 3, 24)),
    ("stress", 1311, (12,)),
    ("stress", 1359, (6, 14)),
    ("stress", 1387, (16,)),
    ("stress", 1319, (1,)),
    ("stress", 1391, (2, 14)),
    ("stress", 1379, (12,)),
    ("stress", 1431, (1,)),
    ("stress", 1339, (17,)),
    ("stress", 1425, (11, 22)),
    ("stress", 1318, (12,)),
    ("stress", 1434, (6,)),
    ("stress", 1352, (19,)),
    ("stress", 1356, (17,)),
    ("stress", 1301, (23,)),
    ("stress", 1435, (27,)),
    ("stress", 1415, (4,)),
    ("stress", 1422, (17,)),
    ("stress", 1439, (17,)),
    ("stress", 1437, (24,)),
    ("stress", 1360, (20,)),
    ("stress", 1389, (27,)),
    ("stress", 1342, (27,)),
    ("stress", 1444, (26,)),
    ("stress", 1347, (19,)),
    ("stress", 1287, (13, 3)),
    ("stress", 1313, (23,)),
    ("stress", 1297, (4,)),
    ("stress", 1336, (26,)),
    ("stress", 1445, (2,)),
    ("stress", 1355, (8,)),
    ("stress", 1327, (6,)),
    ("stress", 1291, (10,)),
    ("stress", 1295, (6,)),
    ("stress", 1345, (18,)),
    ("stress", 1421, (6,)),
)
ALPHAS = (1.0, 0.67, 0.42, 0.25, 0.15, 0.07, 0.035, 0.015, 0.006)
# Leave headroom for export at the extremes of the inherited handoff.
BOUND = 0.10482
RELEASE = (slice(arm.STEPS, arm.STEPS + HANDOFF_STEPS), arm.ARM)


@dataclass(frozen=True)
class Stage:
    pressure: bool
    change_rad: float
    damping: float
    aim_m: float = 0.000029
    readout_rad: float = 0.0000065

    reserve = False


STAGES = (
    ("balance", Stage(False, 0.044, 8.5e-5), 14),
    ("fingers", Stage(True, 0.057, 4.7e-5), 13),
)


def design():
    """Keep spline columns with support between motor ticks 176 and 254."""
    basis = arm.design()
    tick = arm.START + np.arange(len(basis))
    use = basis[(tick >= 176) & (tick < 255)].any(axis=(0, 1))
    return np.ascontiguousarray(basis[:, :, use])


def metrics(x, old):
    report = objective.metrics(x, old)
    tips = x.motion.contact.tip_normal_n[x.ticks(201, 229), 1, :2]
    report.update(
        min_index_n=float(tips[:, 0].min()),
        min_middle_n=float(tips[:, 1].min()),
        mean_missing=float((tips.min(1) <= 0.1).sum()),
        mean_fraction=float(tips.min() > 0.1),
    )
    return report


def _contact(loss, x, pressure):
    """Use both distances and forces through contact-set changes."""
    c, dc = x.motion.contact, x.motion.tangent
    window = x.ticks(201, 229)
    f = c.tip_normal_n[window, 1, :2]
    df = dc.tip_normal_n[window, 1, :2]
    pair = [objective.INDEX, objective.MIDDLE]
    g = c.tips_m[window, 1][:, pair]
    dg = dc.tips_m[window, 1][:, pair]
    if pressure:
        lower = ((0.82, 0.00052), (0.54, 0.000127), (0.33, 0.000039))
        depth = ((0.00015, 0.23e-6), (0.000095, 0.068e-6))
        support = ((3.1, 0.004), (2.26, 0.00096), (2.0, 0.000125))
        lead, margin, width = 0.0032, 0.00015, 0.32e-6
    else:
        lower = ((0.70, 0.00086),)
        depth = ((0.000131, 0.170e-6), (0.000067, 0.086e-6))
        support = ((3.2, 0.003), (2.45, 0.00086), (2.18, 0.000192))
        lead, margin, width = 0.00125, 0.00018, 1.6e-6
    for target, w in ((3.1, 0.054), (1.95, 0.007), (1.35, 0.0024), *lower):
        loss.add(target - f, w, -df, positive=True)
    for target, w in ((0.00038, 3.95e-6), (0.00022, 0.52e-6), *depth):
        loss.add(g + target, w, dg, positive=True)
    span = x.ticks(arm.BEGIN, 228)
    hands = c.region_n[span].sum(-1)
    dhand = dc.region_n[span].sum(-2)
    for level, scale in support:
        loss.add(level - hands, scale, -dhand, positive=True)
    # Penalize an opening gap before the force reaches zero.
    horizon = lead / DT
    loss.add(
        g[:-1] + horizon * np.diff(g, axis=0) + margin,
        width,
        dg[:-1] + horizon * np.diff(dg, axis=0),
        positive=True,
    )
    for target, w in ((21.0, 0.074), (26.0, 0.014), (29.0, 0.005)):
        loss.add(f - target, w, df, positive=True)
    loss.add(np.diff(f, axis=0), 0.18, np.diff(df, axis=0))
    loss.add(np.diff(g, axis=0), 0.000014, np.diff(dg, axis=0))


def residuals(x, old, stage):
    if x.factor != 1:
        raise ValueError("Balance the handoff on its native motor clock")
    loss = NormalEquations(x.motion.dcommand.shape[-1])
    objective._support(loss, x, old)
    objective._flight(loss, x, old, stage.aim_m)
    objective._smooth(loss, x, old)
    objective._readout(loss, x, old, stage.readout_rad)
    _contact(loss, x, stage.pressure)
    c, dc = x.motion.contact, x.motion.tangent
    phase = x.ticks(175, 243)
    for h, sc in [(0.00165, 0.0000045), (0.00137, 1.1e-6)]:
        loss.add(h - x.arm, sc, -x.darm, positive=True)
    loss.add(0.0013 - c.housing_m, 3.1e-5, -dc.housing_m, positive=True)
    v, dv = c.slip_m_s[phase], dc.slip_m_s[phase]
    base = old.motion.contact.slip_m_s[phase]
    speed = np.sqrt((v * v).sum(-1) + 0.002**2)
    ref = np.sqrt((base * base).sum(-1) + 0.002**2)
    ds = np.einsum("...i,...ij->...j", v / speed[..., None], dv)
    loss.add(speed - ref - 0.007, 0.0022, ds, positive=True)
    loss.add(2 * (speed - ref).sum(0) - 0.50, 0.15, 2 * ds.sum(0), positive=True)

    offset = x.xy - old.xy
    length = np.sqrt(offset @ offset + 1.0e-14)
    dlength = offset @ x.dxy / length
    limits = (
        ((0.003, 0.000036), (0.006, 0.000008), (0.011, 0.00000187))
        if stage.pressure
        else ((0.003, 0.000046), (0.007, 0.000015), (0.013, 0.000004))
    )
    for level, w in limits:
        loss.add(np.array([length - level]), w, dlength[None], positive=True)
    push = x.ticks(*PUSH)
    load = c.tip_normal_n[push, 1, :2]
    dload = dc.tip_normal_n[push, 1, :2]
    loss.add(1.0 - load, 0.00094, -dload, positive=True)
    loss.add(
        np.minimum(old.motion.contact.tip_normal_n[push, 1, :2] * 0.8, 3.0) - load,
        0.017,
        -dload,
        positive=True,
    )
    loss.add(c.region_n - 33.0, 0.0095, dc.region_n, positive=True)
    loss.add(c.region_n - 35.12, 0.00038, dc.region_n, positive=True)
    loss.cap(x.demand, 0.932, 0.000031, x.ddemand)
    loss.cap(x.demand, 0.962, 0.000003, x.ddemand)
    loss.add(x.motion.commands - old.motion.commands, 0.0048, x.motion.dcommand)
    loss.add(
        x.motion.states[:, 36:39] - old.motion.states[:, 36:39],
        0.001,
        x.motion.dstate[:, 36:39],
    )
    loss.add(
        x.motion.states[-1, 78:81] - old.motion.states[-1, 78:81],
        0.007,
        x.motion.dstate[-1, 78:81],
    )
    return loss


def direction(hessian, gradient, matrix, current, limit=BOUND):
    """Minimize the local quadratic with a two-sided limit at every tick.

    Start at the feasible zero step. The Schur complement only includes
    active signed rows, sharing one factorization of the damped Gram matrix.
    Each step stops at the first new constraint. Release an active row
    when its Lagrange multiplier becomes negative.
    """
    if not 0 < limit or not np.all(np.abs(current) <= limit + 1e-10):
        raise ValueError("Handoff starts outside the release bounds")
    chol = cho_factor(hessian)
    free = cho_solve(chol, -gradient)
    step = np.zeros_like(free)
    active = {}
    columns = {}
    for _ in range(5 * len(step)):
        candidate = free.copy()
        if active:
            ids = list(active)
            sign = np.array(list(active.values()))
            rows = matrix[ids] * sign[:, None]
            bounds = limit - sign * current[ids]
            response = np.stack([columns[i] for i in ids], axis=1) * sign
            weights = np.linalg.solve(rows @ response, rows @ free - bounds)
            candidate -= response @ weights
        end = current + matrix @ candidate
        exceeded = abs(end) > limit + 1e-10
        if exceeded.any():
            now = current + matrix @ step
            fractions = np.full_like(end, np.inf)
            np.divide(
                np.sign(end) * limit - now, end - now, out=fractions, where=exceeded
            )
            hit = int(np.argmin(fractions))
            if hit in active:
                raise ArithmeticError("Singular handoff constraints")
            step += np.clip(fractions[hit], 0, 1) * (candidate - step)
            active[hit] = np.sign(end[hit])
            if hit not in columns:
                columns[hit] = cho_solve(chol, matrix[hit])
        elif active and weights.min() < -1e-7:
            del active[ids[weights.argmin()]]
            step = candidate
        else:
            return candidate
    raise ArithmeticError("Handoff active set did not converge")


def proposals(loss, params, basis, prior, stage, damping):
    matrix = basis[RELEASE].reshape(-1, len(params))
    current = prior.ravel() + matrix @ params
    for _ in range(4):
        diagonal = damping * (np.diag(loss.gram) + 2.4e9) + 2.0e7
        step = direction(loss.gram + np.diag(diagonal), loss.gradient, matrix, current)
        for scale in ALPHAS:
            candidate = params + scale * step
            wave = basis @ candidate
            if (
                np.max(abs(wave)) <= stage.change_rad
                and np.max(abs(prior + wave[RELEASE])) <= BOUND + 1e-10
            ):
                yield candidate, scale, damping
        damping *= 7


def keeps_limits(stats, previous):
    """Preserve the support and torque envelope while reducing outliers."""
    return (
        stats["min_push_n"] > 0.2
        and stats["min_arm_mm"] >= 1.03
        and stats["min_hand_n"] >= min(1.70, previous["min_hand_n"] - 0.085)
        and stats["max_digit_n"] <= max(35.95, previous["max_digit_n"] + 0.05)
        and stats["max_demand"] <= max(0.988, previous["max_demand"] + 0.001)
        and stats["max_shift_mm"] <= max(26, previous["max_shift_mm"] + 0.15)
        and stats["min_clearance_mm"] >= min(0.45, previous["min_clearance_mm"] - 0.15)
        and stats["max_speed"] < 0.976
        and stats["min_guard_mm"] >= 0.3
        and stats["min_sole_n"] > 5
    )


def next_damping(row):
    step = row["damping"] * (0.51 if row["scale"] >= 0.25 else 2.5)
    return float(np.clip(step, 2.4e-6, 0.09))
