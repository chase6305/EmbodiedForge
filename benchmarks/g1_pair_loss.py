"""Differentiate the loaded G1 lift before the launch command arrives.

The right index and middle pads carry the ball through the rise. Penalize
their gap before the force disappears. In the same solve, anchor the
launch state, encoder windows, six-tip support, effort, guard and slip.
"""

from functools import cache

import numpy as np
from g1_arm_handoff import segment
from g1_contact_loss import contact_results
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand
from scipy.interpolate import BSpline

from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.arm_clearance import ArmClearance
from embodiedforge.basketball.contact_tangent import ContactTangent, FrictionSeries
from embodiedforge.basketball.grip_history import EARLY_START, START
from embodiedforge.basketball.scene import SPEED


@cache
def design():
    ticks = np.arange(EARLY_START, START)
    blocks = []
    for motor in range(15, 29):
        start, stop, stride = (
            152,
            206,
            (158, 162, 165, 168, 171, 174, 177, 180, 183, 186, 190, 195, 200),
        )
        knots = [start] * 4 + list(stride) + [stop] * 4
        valid = (ticks >= start) & (ticks < stop)
        t = ticks[valid]
        spl = BSpline(knots, np.eye(len(knots) - 4), 3)(t)[:, 1:-1]
        ramp = np.clip(np.minimum((t - start) / 7, (stop - t) / 7), 0.0, 1.0)
        q = np.zeros((len(ticks), 29, spl.shape[1]))
        q[valid, motor] = spl * (ramp**2 * (3 - 2 * ramp))[:, None]
        blocks.append(q)
    return np.concatenate(blocks, axis=2)


class Shot:
    def __init__(self, samples, index, programs):
        m = samples.model(index)
        init, cmds = samples.controls(index, m)
        self.x = init[1:]
        self.gain = samples.gains[index]
        truth = samples.launch[index]["state"][1:]
        floor = samples.six[index]
        self.cmds = cmds
        self.cut = len(cmds) - 80
        self.sim = LaunchAdjoint(m)
        self.pad = ContactTangent(
            self.sim, compact=True, programs=programs, sliding=True, friction=True
        )
        self.arm = ArmClearance(m)
        self.u = cmds[-80:].copy()
        old = self.sim.forward(self.x, self.cmds)
        np.testing.assert_allclose(old.states[-1], truth, rtol=1.0e-9, atol=3.0e-9)
        self.reference = old.states[self.cut :]
        self.pre = self.pad.measure(
            segment(old, self.cut - 110, self.cut)
        ).tip_normal_n.min((1, 2))
        self.base = self.pad.measure(segment(old, self.cut))
        tiles = np.lib.stride_tricks.sliding_window_view(
            np.r_[self.pre, self.base.tip_normal_n[:25].min((1, 2))], 75
        ).min(1)
        np.testing.assert_allclose(tiles.max(), floor, rtol=1.0e-7, atol=1.0e-7)
        self.span = int(np.clip(tiles.argmax() + 75 - 110, 0, 25))

    def run(self, wave, du):
        u = self.u + self.gain * wave
        du = self.gain * du
        full = self.cmds.copy()
        full[self.cut :] = u
        trace = segment(self.sim.forward(self.x, full), self.cut)
        n = du.shape[-1]
        cost = Local(n)
        c = self.pad.measure(trace)
        s = trace.states
        if n:
            dx, dc = self.pad.push(trace, du)
        else:
            dx = np.empty((*s.shape, 0))
            dc = FrictionSeries(*(np.empty((*v.shape, 0)) for v in vars(c).values()))
        e, de = drive_demand(self.sim.model, s, dx, u, du)
        cost.limit(e, 0.983, 0.00046, de, 0.106)
        cost.limit(e, 0.990, 0.00012, de, 0.059)
        clearance, dclearance = self.arm(s, dx)
        cost.hinge(0.00112 - clearance, 0.000024, -dclearance, 0.0017)
        cost.hinge(0.00094 - c.housing_m, 0.000023, -dc.housing_m, 0.0016)
        # Tip distances in the contact kernel are in patch order. The
        # normal force port uses index first, then middle.
        g = c.tips_m[:, 1][:, [1, 0]]
        dg = dc.tips_m[:, 1][:, [1, 0]]
        f = c.tip_normal_n[:, 1, :2]
        df = dc.tip_normal_n[:, 1, :2]
        # A shallow but active contact is more linear in depth than in force.
        for bias, scale in [(0.000076, 0.00000125), (0.000063, 0.00000049)]:
            cost.hinge(g[13:62] + bias, scale, dg[13:62], 0.000081)
        for goal, scale in [(0.255, 0.0067), (0.202, 0.0017), (0.185, 0.00074)]:
            cost.hinge(goal - f[15:61], scale, -df[15:61], 0.46)
        cost.hinge(0.155 - f, 0.0018, -df, 0.33)
        cost.hinge(1.08 - c.hand_n, 0.025, -dc.hand_n, 0.74)
        if self.span:
            y, dy = c.tip_normal_n[: self.span], dc.tip_normal_n[: self.span]
            cost.hinge(
                np.minimum(self.base.tip_normal_n[: self.span], 0.156) - y,
                0.0011,
                -dy,
                0.15,
            )
        cost.hinge(c.region_n - 31.4, 0.144, dc.region_n, 3.1)
        cost.hinge(c.region_n - 33.4, 0.038, dc.region_n, 4.4)
        vel = c.slip_m_s[:, 1, :2]
        dvel = dc.slip_m_s[:, 1, :2]
        speed = np.sqrt((vel**2).sum(-1) + 1.0e-9)
        d_speed = np.einsum("thi,thij->thj", vel / speed[..., None], dvel)
        path = speed.sum(0) * 2.0
        dpath = d_speed.sum(0) * 2.0
        oldpath = np.linalg.norm(self.base.slip_m_s[:, 1, :2], axis=-1).sum(0) * 2.0
        oldw = np.sqrt(np.clip(self.base.tip_normal_n[:, 1, :2] / 6.0, 0.34, 2.3))
        cost.add(speed * oldw, 0.41, d_speed * oldw[..., None])
        cost.hinge(speed - 0.28, 0.003, d_speed, 0.035)
        cost.hinge(path - oldpath - 0.056, 0.030, dpath, 0.43)
        cost.add(c.tip_normal_n - self.base.tip_normal_n, 1.6, dc.tip_normal_n)
        cost.add(
            c.tip_normal_n[66:] - self.base.tip_normal_n[66:],
            0.18,
            dc.tip_normal_n[66:],
        )
        # Tight tolerances on the terminal ball velocities protect the
        # calibrated release policy from a small change in pickup force.
        diff = s - self.reference
        for key, a, b in [
            (slice(0, 7), 0.0012, 0.000075),
            (slice(7, 22), 0.004, 0.00016),
            (slice(22, 36), 0.004, 0.00021),
            (slice(36, 39), 0.0013, 0.000062),
            (slice(43, 49), 0.32, 0.013),
            (slice(49, 78), 1.0, 0.018),
            (slice(78, 81), 0.11, 0.00095),
            (slice(81, 84), 3.0, 0.045),
        ]:
            cost.add(diff[:, key], a, dx[:, key])
            cost.add(diff[73:80:3, key], b * 2.6, dx[73:80:3, key])
            cost.add(diff[-1, key], b, dx[-1, key])
        # The last four 16-tick encoder windows run in sensor time.
        for j in range(4):
            loc = 9 + 16 * j - (self.cut - 140)
            ix = slice(max(loc, 0), loc + 16)
            cost.add(diff[ix, 21:36].sum(0) / 16, 0.00035, dx[ix, 21:36].sum(0) / 16)
        early = (
            np.lib.stride_tricks.sliding_window_view(
                np.r_[self.pre, c.tip_normal_n[:25].min((1, 2))], 75
            )
            .min(1)
            .max()
        )
        stats = dict(
            min_pair=f.min(),
            max_demand=abs(e).max(),
            min_six=early,
            min_hand=c.hand_n.min(),
            max_speed=abs(s[:, 49:78] / SPEED).max(),
            max_digit=c.region_n.max(),
            min_guard=c.housing_m.min() * 1000.0,
            min_arm=clearance.min() * 1000.0,
            min_foot=c.foot_n.min(),
            max_dpos=abs(diff[-1, 36:39]).max() * 1000.0,
            max_dvel=abs(diff[-1, 78:81]).max() * 1000.0,
            max_dq=abs(diff[-1, 21:36]).max() * 1000.0,
            mean_path=path.max(),
            mean_delta=(path - oldpath).mean(),
            mean_weighted=(speed * f).sum() * 1000.0 / f.sum(),
            max_slip=speed.max() * 1000.0,
        )
        return cost, stats, trace.contacts


def evaluate(pool, shots, baseline, z, linear):
    delta = design() @ z
    basis = design() if linear else design()[:, :, :0]
    loss = Local(basis.shape[-1])
    stats = []

    def run(s):
        return s.run(delta, basis)

    for local, row, _ in contact_results(pool, run, shots):
        loss.add_world(local)
        stats.append(row)
    loss.limit(baseline + delta, 0.048, 0.000012, basis, 0.008)
    loss.add(delta, 0.003, basis)
    loss.add(np.diff(delta, axis=0), 0.0016, np.diff(basis, axis=0))
    loss.add(np.diff(delta, 2, axis=0), 0.00078, np.diff(basis, 2, axis=0))
    loss.limit(delta, 0.004, 0.00017, basis, 0.0025)
    loss.limit(delta, 0.007, 0.000046, basis, 0.0025)
    out = {
        k: float(getattr(np, k.split("_")[0])([v[k] for v in stats])) for k in stats[0]
    }
    out.update(
        total=float(abs(baseline + delta).max()),
        sat=sum(int(s["max_demand"] >= 1) for s in stats),
        weak=sum(int(s["min_pair"] <= 0.1) for s in stats),
        max_wave=float(abs(delta).max()),
        margin=float(0.05 - abs(delta).max()),
    )
    return loss, out
