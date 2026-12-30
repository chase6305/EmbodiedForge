"""Constrain the transition from right finger support to free flight.

Propagate cubic arm corrections through the native contact Jacobian at
each substep. Both passes penalize changes to the measured ball trajectory.
The second pass emphasizes short pressure losses and contact after unloading.
"""

import g1_substep_release as rs
import numpy as np
from fit_g1_substep_release import audit
from g1_contact_loss import contact_results
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand
from scipy.interpolate import BSpline

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.finger_loads import REGIONS


def basis():
    ans = []
    for j in [15, 16, 17, 18, 20, 21, 22, 23, 24, 25, 27, 28]:
        if j < 22:
            b = [4, 8, 11, 14, 16, *range(17, 25), 25, 27, 29, 32, 36, 41, 47, 53]
            if j not in (20, 21):
                b = [5, 10, 14, 17, 19, 21, 23, 25, 28, 32, 37, 43, 50]
        else:
            b = [2, 4, 6, 9, 11, 13, 15, 17, 20, 23, 26, 29, 32, 36, 40, 44, 49, 54]
            if j in (27, 28):
                b = [
                    1,
                    2,
                    3,
                    5,
                    7,
                    9,
                    10,
                    11,
                    12,
                    13,
                    14,
                    15,
                    16,
                    17,
                    19,
                    22,
                    25,
                    28,
                    31,
                    34,
                    38,
                    42,
                    46,
                    50,
                    54,
                ]
        knots = [0] * 4 + b + [58] * 4
        w = BSpline(knots, np.eye(len(knots) - 4), 3)(np.arange(58))[:, 0:-1]
        z = np.zeros((rs.WINDOW, 29, w.shape[1]))
        z[:58, j] = w
        ans.append(z)
    return np.concatenate(ans, axis=-1)


class Join(rs.HandoffRelease):
    equations = Local
    refine = False

    def score(self, loss, model, row, trace, dx, du, c, dc, f):
        s = trace.states
        xy, dxy, apex, da = rs.free_flight(s[-1], dx[-1], rs.DT / f)
        demands, de = drive_demand(model, s, dx, trace.steps[:, 84:113], du)
        for level, width in (
            (0.966, 0.00037),
            (0.979, 0.000037),
            (0.989, 0.0000064),
            (0.996, 0.000001),
        ):
            loss.limit(demands, level, width, de, 0.054)
        loss.add(xy - row["crossing"], 0.0000021 if self.refine else 0.0000024, dxy)
        if self.refine:
            loss.limit(xy - row["crossing"], 0.00058, 1.05e-6, dxy, 0.0013)
        loss.add(np.array([apex - row["apex_m"]]), 0.000026, da[None])
        loss.add(s[-1, 78:80] - row["horizontal_velocity"], 0.00064, dx[-1, 78:80])
        dist, dd = self.clearance(s, dx)
        loss.hinge(0.0014 - dist, 0.000003, -dd, 0.00052)
        loss.hinge(12 - c.foot_n, 0.06, -dc.foot_n, 12.0)
        loss.hinge(c.sole_m + 0.000013, 0.00000048, dc.sole_m, 0.000055)
        sl = slice(0, 40 * f)
        p = c.region_n[sl, 1, :2]
        dp = dc.region_n[sl, 1, :2]
        g = c.tips_m[sl, 1, :2]
        dg = dc.tips_m[sl, 1, :2]
        levels = (
            ((0.16, 0.000082), (0.137, 0.000032))
            if self.refine
            else ((0.159, 0.00023), (0.135, 0.00014))
        )
        for v, width in ((0.48, 0.004), (0.29, 0.00126), (0.21, 0.00048), *levels):
            loss.hinge(v - p, width, -dp, 0.9)
        loss.hinge(p - 32.0, 0.048, dp, 5.0)
        loss.hinge(g + 0.000091, 0.00000051, dg, 0.00023)
        loss.hinge(g + 0.000053, 0.000000087, dg, 0.00012)
        a = c.hand_n[:, 0]
        b = dc.hand_n[:, 0]
        idx = REGIONS.index("little")
        start = round(18.25 * f)
        stop = 25 * f
        t = np.arange(start, stop)
        # Penalize an increase after the guide hand unloads.
        k = a[t]
        excess = k - a[t - 1]
        de = b[t] - b[t - 1]
        loss.hinge(excess - 0.025, 0.0022, de, 0.92)
        loss.hinge(excess - 0.14, 0.0014, de, 0.64)
        late = round((20.5 if f == 2 else 21.5) * f)
        gap = c.tips_m[late:stop, 0, idx]
        dgap = dc.tips_m[late:stop, 0, idx]
        loss.hinge(0.00002 - gap, 2.6e-6, -dgap, 0.00053)
        loss.hinge(a[late:stop] - 0.05, 0.0041, b[late:stop], 0.74)
        loss.hinge(0.13 - a[: 18 * f], 0.0025, -b[: 18 * f], 0.9)
        loss.hinge(7.5 - p[16 * f : 32 * f], 0.24, -dp[16 * f : 32 * f], 8.0)
        active = a > 1.0e-6
        again = active & (np.cumsum(active & np.r_[True, ~active[:-1]]) > 1)
        if self.refine:
            after = np.maximum.accumulate(np.maximum.accumulate(active) & ~active)
            loss.hinge(a[after] - 0.0001, 0.000103, b[after], 0.8)
            loss.hinge(a[after] - 0.075, 0.000067, b[after], 0.7)
            loss.hinge(a[after] - 0.22, 0.000046, b[after], 0.7)
        return (
            np.linalg.norm(xy - row["crossing"]) * 1000.0,
            abs(demands).max(),
            c.foot_n.min(),
            p.min(),
            p.max(),
            g.max() * 1000,
            dist.min() * 1000,
            again.any(),
            a[again].max(initial=0.0),
            a[late:stop].max(),
            a[: 18 * f].min(),
        )


def objective(pool, worlds, wave, B, initial, linear):
    if not linear:
        B = B[..., :0]
    cost = Local(B.shape[-1])

    def one(world):
        return world.evaluate(wave, B, linearize=linear)

    values = []
    for loss, stats in contact_results(pool, one, worlds):
        cost.add_world(loss)
        values.extend(stats)
    a = np.array(values)
    n = len(a)
    cost.limit(initial + wave[:58, 15:], 0.104965, 1.7e-7, B[:58, 15:], 0.04)
    refine = worlds[0].refine
    widths = [0.00049, 0.000213, 0.000119] if refine else [0.00063, 0.000275, 0.000169]
    for i, r in enumerate(widths):
        cost.add(np.diff(wave, n=i, axis=0), r / np.sqrt(n), np.diff(B, n=i, axis=0))
    if refine:
        cost.limit(wave, 0.014, 0.000042 / np.sqrt(n), B, 0.015)
        cost.add(wave[0], 0.00033 / np.sqrt(n), B[0])
    return cost, dict(
        loss=cost.loss / n,
        shots=n,
        agg=int((a[:, 3] <= 0.1).sum() + a[:, 7].sum()),
        weak=int((a[:, 3] <= 0.1).sum()),
        again=int(a[:, 7].sum()),
        sat=int((a[:, 1] >= 1).sum()),
        min_pair=a[:, 3].min(),
        max_bump=a[:, 8].max(),
        peak=a[:, 1].max(),
        max_mm=a[:, 0].max(),
        avg_mm=a[:, 0].mean(),
        sole=a[:, 2].min(),
        arm=a[:, 6].min(),
        early=a[:, 10].min(),
        wave=abs(wave).max(),
    )


def improves(s, prev, iteration, refine):
    if (
        s["agg"] > prev["agg"] + int(iteration < 2)
        or s["sat"] > prev["sat"]
        or s["sole"] <= 0.0
        or s["arm"] <= 0.72
    ):
        return False
    if not refine:
        return s["max_mm"] < 2.5
    return (
        s["max_mm"] < max(2.0, prev["max_mm"] * 1.25)
        and s["weak"] <= prev["weak"]
        and s["max_bump"] < max(0.32, prev["max_bump"] + 0.1)
    )


def train(xml, engine, rows, factors, pool, initial, *, warm=None):
    refine = warm is not None
    programs = ContactPrograms()
    worlds = []
    for row, f in zip(rows, factors, strict=True):
        world = Join(xml, engine, row[None], np.ones(1), int(f), programs)
        world.refine = refine
        worlds.append(world)
    if set(factors) != {2, 4} or len(initial) != 58:
        raise ValueError("Expected both solver clocks and a full arm handoff")
    B = basis()
    z = np.zeros(B.shape[-1])
    start = B @ z if warm is None else warm
    w = start.copy()
    hist = []
    pulses = [w]
    for j in range(5 if refine else 6):
        a, prev = objective(pool, worlds, w, B, initial, True)
        if not j:
            hist.append(prev)
        dz, _ = a.solve(prev["shots"] * max(1.6e7, 1.5e9 * 0.60**j))
        del a
        for frac in [1.0, 0.6, 0.33, 0.17, 0.09, 0.045, 0.023, 0.012, 0.006]:
            x = z + frac * dz
            y = start + B @ x
            if (
                abs(y).max() > (0.021 if refine else 0.013)
                or abs(initial + y[:58, 15:]).max() > 0.105
            ):
                continue
            try:
                _, s = objective(pool, worlds, y, B, initial, False)
            except rs.UnsupportedContact:
                continue
            if s["loss"] < prev["loss"] and improves(s, prev, j, refine):
                z = x
                w = y
                hist.append(dict(fraction=frac, **s))
                pulses.append(w)
                print("step", j + 1, s, flush=True)
                break
        else:
            break
    waves = np.stack(pulses)
    return hist, waves, audit(worlds, waves, design=B)
