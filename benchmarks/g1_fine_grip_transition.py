"""Improve pressure at the start of the shot and unload the guide hand.

Two short differentiable windows share one contact solver. The initial
state and reference trajectory include corrections from earlier stages.
Local end constraints keep the outgoing ball and opposite hand close to
their unmodified trajectories.
"""

import g1_fine_lift as lift
import g1_substep_release as rs
import numpy as np
from g1_contact_loss import contact_results
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand
from scipy.interpolate import BSpline

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.finger_loads import REGIONS

GUIDE = slice(10, 34)
PUSH = slice(0, 20)


def controls(guide):
    if not guide:
        grid = [0] * 4 + [1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 15, 17, 18] + [PUSH.stop] * 4
        w = BSpline(grid, np.eye(len(grid) - 4), 3)(np.arange(PUSH.stop))[:, :-1]
        ans = []
        for j in (22, 23, 24, 25, 27, 28):
            z = np.zeros((PUSH.stop, 29, w.shape[1]))
            z[:, j] = w
            ans.append(z)
        return np.concatenate(ans, axis=2)
    ans = []
    for j in [15, 16, 17, 18, 19, 20, 21]:
        grid = (
            [10] * 4
            + [12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 29, 31]
            + [34] * 4
        )
        w = BSpline(grid, np.eye(len(grid) - 4), 3)(np.arange(GUIDE.start, GUIDE.stop))[
            :, 1:-1
        ]
        z = np.zeros((GUIDE.stop - GUIDE.start, 29, w.shape[1]))
        z[:, j] = w
        ans.append(z)
    return np.concatenate(ans, axis=2)


class LocalWindow:
    def __init__(self, xml, row, f, cmd, programs, *, guide):
        self.guide = guide
        window = GUIDE if guide else PUSH
        self.factor = f
        self.sim = rs.LaunchAdjoint(rs.native_model(xml, row[None], f))
        self.pad = rs.ContactTangent(self.sim, compact=True, programs=programs)
        self.ctrl = cmd[window]
        self.initial = row["state"][1:]
        if window.start:
            self.initial = self.sim.forward(
                self.initial, cmd[: window.start].repeat(f, axis=0)
            ).states[-1]
        self.base = self.sim.forward(self.initial, self.ctrl.repeat(f, axis=0))
        self.nom = self.pad.measure(self.base)

    def run(self, wave, B):
        f = self.factor
        n = B.shape[-1]
        u = (self.ctrl + wave).repeat(f, axis=0)
        du = B.repeat(f, axis=0)
        trace = self.sim.forward(self.initial, u)
        states = trace.states
        c = self.pad.measure(trace)
        if n:
            dx, dc = self.pad.push(trace, du)
        else:
            dx = np.empty((*states.shape, 0))
            dc = type(c)(*(np.empty((*a.shape, 0)) for a in vars(c).values()))
        loss = Local(n)
        p, dp = drive_demand(self.sim.model, states, dx, u, du)

        if self.guide:
            stats = self.guide_cost(loss, states, dx, c, dc, p, dp)
        else:
            stats = self.push_cost(loss, states, dx, c, dc, p, dp)
        return loss, stats, trace.contacts

    def guide_cost(self, loss, states, dx, c, dc, p, dp):
        f = self.factor
        for level, width in ((0.972, 0.00018), (0.986, 0.000011), (0.995, 0.0000032)):
            loss.limit(p, level, width, dp, 0.11)
        normal = c.hand_n[:, 0]
        dn = dc.hand_n[:, 0]
        little = REGIONS.index("little")
        gap = c.tips_m[:, 0, little]
        dg = dc.tips_m[:, 0, little]
        t = GUIDE.start + np.arange(len(normal)) / f
        # Apply a descending normal force as the little finger leaves.
        live = normal > 1.0e-6
        after = np.maximum.accumulate(np.maximum.accumulate(live) & (~live))
        again = live & after
        seg = np.flatnonzero((t >= 18.0) & (t <= 24.0))
        # A smooth lower envelope excludes a gap just before a later load.
        # Include the inactive samples so pressure can disappear continuously.
        for offset in range(1, 2 * f + 1):
            next_force = normal[seg + offset]
            target = 0.155 * np.log1p(next_force / 0.205)
            jac = (0.155 / (0.205 + next_force))[:, None] * dn[seg + offset]
            width = 0.000118 if offset <= f else 0.00022
            loss.hinge(target - normal[seg], width, jac - dn[seg], 0.4)
            loss.hinge(
                0.4 * next_force - normal[seg] - 0.014,
                0.00036,
                0.4 * dn[seg + offset] - dn[seg],
                0.3,
            )
        slope = normal[seg] - normal[seg - 1]
        loss.hinge(slope - 0.092, 0.006, dn[seg] - dn[seg - 1], 0.53)
        e = t < 18.0
        loss.hinge(0.18 - normal[e], 0.0006, -dn[e], 0.23)
        stable = t < 17.0
        loss.add(normal[stable] - self.nom.hand_n[stable, 0], 0.25, dn[stable])
        # Keep release outward through two motor intervals beyond the separation.
        zone = (t > 20.0 if f == 2 else t > 20.75) & (t < 24.0)
        vel = np.diff(gap) * f
        vv = np.diff(dg, axis=0) * f
        loss.hinge(0.000205 - vel[zone[1:]], 0.0000017, -vv[zone[1:]], 0.00021)
        loss.hinge(0.000365 - gap[t >= 23.0], 0.0000027, -dg[t >= 23.0], 0.00043)
        loss.add(c.region_n[:, 1] - self.nom.region_n[:, 1], 0.13, dc.region_n[:, 1])
        rr = t < 30.0
        loss.hinge(0.25 - c.region_n[rr, 1, :2], 0.00037, -dc.region_n[rr, 1, :2], 0.63)
        d = states - self.base.states
        for col, wt in [
            (slice(0, 7), 0.000025),
            (slice(7, 22), 0.00005),
            (slice(22, 29), 0.00013),
            (slice(29, 36), 0.000019),
            (slice(36, 39), 0.00001),
            (slice(43, 49), 0.0018),
            (slice(49, 64), 0.009),
            (slice(64, 71), 0.009),
            (slice(71, 78), 0.00095),
            (slice(78, 81), 0.00016),
            (slice(81, 84), 0.013),
        ]:
            loss.add(d[-1, col], wt * 0.105, dx[-1, col])
        stats = dict(
            contacts=int(again.any()),
            max_bump=normal[again].max(initial=0.0),
            peak=abs(p).max(),
            early=normal[e].min(),
            pair=c.region_n[rr, 1, :2].min(),
            out=vel[zone[1:]].min() * 1e3,
            ball=abs(d[-1, 78:81]).max() * 1e3,
            right=abs(d[-1, 29:36]).max() * 1e3,
        )

        return stats

    def push_cost(self, loss, states, dx, c, dc, p, dp):
        f = self.factor
        for level, width in (
            (0.964, 0.00022),
            (0.98, 0.000021),
            (0.987, 0.0000021),
            (0.995, 0.00000078),
        ):
            loss.limit(p, level, width, dp, 0.08)
        a = c.region_n[:, 1, :2]
        da = dc.region_n[:, 1, :2]
        g = c.tips_m[:, 1, :2]
        dg = dc.tips_m[:, 1, :2]
        for v, width in (
            (0.56, 0.0064),
            (0.33, 0.00107),
            (0.21, 0.00025),
            (0.16, 0.000073),
        ):
            loss.hinge(v - a, width, -da, 0.85)
        loss.hinge(g + 0.000056, 0.00000018, dg, 0.00015)
        loss.hinge(g + 0.000036, 0.000000039, dg, 0.00011)
        loss.add(c.hand_n[:, 0] - self.nom.hand_n[:, 0], 0.018, dc.hand_n[:, 0])
        loss.add(a - self.nom.region_n[:, 1, :2], 0.12, da)
        d = states - self.base.states
        for col, wt in [
            (slice(0, 7), 0.000014),
            (slice(7, 22), 0.000031),
            (slice(22, 29), 0.000021),
            (slice(29, 36), 0.000073),
            (slice(36, 39), 0.000005),
            (slice(43, 49), 0.0015),
            (slice(49, 64), 0.007),
            (slice(64, 71), 0.001),
            (slice(71, 78), 0.005),
            (slice(78, 81), 0.00009),
            (slice(81, 84), 0.008),
        ]:
            loss.add(d[-1, col], wt * 0.15, dx[-1, col])
        stats = dict(
            weak=int(a.min() <= 0.1),
            sat=int(abs(p).max() >= 1.0),
            peak=abs(p).max(),
            pair=a.min(),
            middle=a[8 * f :].min(),
            ball=abs(d[-1, 78:81]).max() * 1e3,
            left=abs(d[-1, 22:29]).max() * 1e3,
        )

        return stats


class Unload(LocalWindow):
    def guide_cost(self, loss, states, dx, c, dc, p, dp):
        stats = super().guide_cost(loss, states, dx, c, dc, p, dp)
        f = self.factor
        t = GUIDE.start + np.arange(len(p)) / f
        a = c.hand_n[:, 0]
        b = dc.hand_n[:, 0]
        seg = np.where((t >= 19.0) & (t < 23.0))[0]
        for step in range(1, f + 1):
            near = a[seg + step]
            dn = b[seg + step]
            lower = 0.54 * np.log1p(near / 0.54)
            jac = (0.54 / (0.54 + near))[:, None] * dn
            loss.hinge(lower - a[seg], 0.000037, jac - b[seg], 0.29)
        j = REGIONS.index("little")
        speed = f * np.diff(c.tips_m[:, 0, j])
        ds = f * np.diff(dc.tips_m[:, 0, j], axis=0)
        flight = (t[1:] >= 20.0) & (t[1:] < 22.5)
        loss.hinge(0.000454 - speed[flight], 0.00000033, -ds[flight], 0.00048)
        return stats


class Fingertips(LocalWindow):
    def push_cost(self, loss, states, dx, c, dc, p, dp):
        stats = super().push_cost(loss, states, dx, c, dc, p, dp)
        band = slice(0, 5 * self.factor)
        a = c.region_n[band, 1, :2]
        b = dc.region_n[band, 1, :2]
        for level, width in ((0.242, 0.000049), (0.198, 0.000019), (0.153, 0.000005)):
            loss.hinge(level - a, width, -b, 0.24)
        return stats


class Preload(Fingertips):
    """Keep contact pressure through the first four motor commands."""

    def push_cost(self, loss, states, dx, c, dc, p, dp):
        stats = super().push_cost(loss, states, dx, c, dc, p, dp)
        zone = slice(0, 4 * self.factor)
        a = c.region_n[zone, 1, :2]
        b = dc.region_n[zone, 1, :2]
        loss.hinge(0.210 - a, 0.000006, -b, 0.10)
        loss.hinge(0.194 - a, 0.000003, -b, 0.08)
        return stats


class Depart(LocalWindow):
    """Keep the final substeps unloading continuously, including very light returns."""

    def guide_cost(self, loss, states, dx, c, dc, p, dp):
        stats = super().guide_cost(loss, states, dx, c, dc, p, dp)
        f = self.factor
        t = GUIDE.start + np.arange(len(p)) / f
        a = c.hand_n[:, 0]
        b = dc.hand_n[:, 0]
        seg = np.where((t >= 19.0) & (t < 23.0))[0]
        for step in range(1, f + 1):
            next_a = a[seg + step]
            next_b = b[seg + step]
            lower = 0.105 * np.log1p(next_a / 0.14)
            jac = (0.105 / (0.14 + next_a))[:, None] * next_b
            loss.hinge(lower - a[seg], 0.0000024, jac - b[seg], 0.11)
            loss.hinge(
                0.53 * next_a - a[seg] - 0.002, 0.000009, 0.53 * next_b - b[seg], 0.12
            )
        j = REGIONS.index("little")
        gap = c.tips_m[:, 0, j]
        dg = dc.tips_m[:, 0, j]
        zone = (t[1:] >= 20.75) & (t[1:] <= 22.5)
        speed = f * np.diff(gap)
        ds = f * np.diff(dg, axis=0)
        loss.hinge(0.000407 - speed[zone], 0.00000096, -ds[zone], 0.00023)
        return stats


class Separate(Depart):
    def guide_cost(self, loss, states, dx, c, dc, p, dp):
        stats = super().guide_cost(loss, states, dx, c, dc, p, dp)
        a = c.hand_n[:, 0]
        b = dc.hand_n[:, 0]
        active = a > 1.0e-6
        again = active & np.maximum.accumulate(np.maximum.accumulate(active) & ~active)
        # Push any remaining positive pressure across the unilateral boundary.
        if again.any():
            loss.add(a[again] + 0.0038, 0.00000052, b[again])
        return stats


def summarize(values):
    result = {}
    for key in values[0]:
        reduce = max
        if key in ("weak", "sat", "contacts"):
            reduce = sum
        elif key in ("early", "pair", "out", "middle"):
            reduce = min
        result[key] = float(reduce(s[key] for s in values))
    return result


def accept(s, prev, j, guide):
    if guide:
        return (
            s["contacts"] <= prev["contacts"] + int(j < 2)
            and s["peak"] < 1.0
            and s["max_bump"] < max(0.26, prev["max_bump"] + 0.16)
            and s["early"] > 0.1
        )
    return (
        s["weak"] <= prev["weak"]
        and s["peak"] < max(1.0, prev["peak"])
        and s["sat"] <= prev["sat"]
        and s["ball"] < 8.0
    )


def optimize(pool, worlds, initial, steps, *, guide, start=None, epoch=0, design=None):
    B = controls(guide) if design is None else design
    arm = slice(15, 22) if guide else slice(22, 29)
    widths = [0.00085, 0.00041, 0.00019] if guide else [0.00095, 0.00051, 0.00026]
    count = len(worlds)

    def score(w, linear):
        dirs = B if linear else B[..., :0]

        def one(sh):
            return sh.run(w, dirs)

        vals = []
        cost = Local(dirs.shape[-1])
        for loss, stats, _ in contact_results(pool, one, worlds):
            cost.add_world(loss)
            vals.append(stats)
        for degree, width in enumerate(widths):
            cost.add(
                np.diff(w, n=degree, axis=0),
                width / np.sqrt(count),
                np.diff(dirs, n=degree, axis=0),
            )
        cost.limit(w, 0.019, 0.000032 / np.sqrt(count), dirs, 0.022)
        cost.limit(initial + w[:, arm], 0.10495, 0.00000034, dirs[:, arm], 0.026)
        report = summarize(vals)
        report.update(loss=cost.loss / count, change=abs(w).max())
        return cost, report

    z = np.zeros(B.shape[-1])
    if start is None:
        start = B @ z
    if start.shape != B.shape[:2] or not np.isfinite(start).all() or epoch < 0:
        raise ValueError("Invalid transition starting point")
    snap = [start]
    hist = []
    for j in range(steps):
        a, prev = score(snap[-1], True)
        if not j:
            hist.append(prev)
        dz, _ = a.solve(count * max(1.8e8, 8.0e9 * 0.65 ** (epoch + j)))
        for f in [1.0, 0.68, 0.42, 0.23, 0.12, 0.06, 0.03, 0.015, 0.007]:
            x = z + f * dz
            w = start + B @ x
            if abs(w).max() > 0.024 or abs(initial + w[:, arm]).max() > 0.105:
                continue
            try:
                b, v = score(w, False)
            except rs.UnsupportedContact:
                continue
            if b.loss < a.loss and accept(v, prev, epoch + j, guide):
                z = x
                snap.append(w)
                hist.append(dict(fraction=f, **v))
                print("step", j + 1, v, flush=True)
                break
        else:
            break
    waves = np.stack(snap)
    return hist, waves, lift.audit(worlds, waves)


def train(xml, teacher, rows, factors, pool, initial, warm, *, guide):
    if (
        set(factors) != {2, 4}
        or initial.shape != (58, 14)
        or warm.shape != (rs.WINDOW, 29)
    ):
        raise ValueError("Invalid transition batch")
    programs = ContactPrograms()
    worlds = []
    for r, f in zip(rows, factors, strict=True):
        ctrl = rs.commands(teacher, r[None])[0] + warm
        worlds.append(LocalWindow(xml, r, int(f), ctrl, programs, guide=guide))
    window = GUIDE if guide else PUSH
    arm = slice(0, 7) if guide else slice(7, 14)
    prev = initial[window, arm] + warm[window, 15:][:, arm]
    return optimize(pool, worlds, prev, 9 if guide else 8, guide=guide)


def pressure_stage(
    xml,
    engine,
    pool,
    initial,
    rows,
    factors,
    *,
    kind,
    steps,
    regression=None,
    heavy=None,
    light=None,
    left=None,
    start=None,
    epoch=0,
):
    """Optimize one arm while applying any earlier correction to the other."""
    if set(factors) != {2, 4} or initial.shape != (58, 14):
        raise ValueError("Expected both clocks and a full arm handoff")
    guide = kind in (Unload, Depart, Separate)
    if not guide and kind not in (LocalWindow, Fingertips, Preload):
        raise ValueError("Invalid pressure stage")
    if guide:
        import g1_fine_grip_transfer as transfer

        if light is None:
            light = np.zeros_like(heavy)
        if left is None:
            left = np.zeros((GUIDE.stop - GUIDE.start, 29))
        prev = initial[GUIDE, :7] + left[:, 15:22]
    else:
        prev = initial[PUSH, 7:]
    programs = ContactPrograms()
    worlds = []
    for row, f in zip(rows, factors, strict=True):
        ctrl = rs.commands(engine, row[None])[0]
        if guide:
            ctrl[PUSH] += transfer.apply(regression, row, light, heavy)
            ctrl[GUIDE] += left
        worlds.append(kind(xml, row, int(f), ctrl, programs, guide=guide))
    return optimize(pool, worlds, prev, steps, guide=guide, start=start, epoch=epoch)
