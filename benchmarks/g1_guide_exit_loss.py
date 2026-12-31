"""Analytic guide-arm derivatives until the first return of the ball.

Evaluate each proposed update with the complete physical trajectory.
When a second impact changes the active contacts, differentiate the gap
up to that incoming pose. Do not optimise the rebound itself.
"""

import numpy as np
from g1_contact_loss import NormalEquations, contact_results
from g1_rise_loss import drive_demand
from g1_substep_release import free_flight
from scipy.interpolate import BSpline

from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.arm_clearance import ArmClearance
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.grip_history import START
from embodiedforge.basketball.palm_feedback import STOP, WITHDRAW
from embodiedforge.basketball.scene import DT, SPEED


def design():
    ticks = np.arange(START, STOP)
    a = WITHDRAW - 1
    b = STOP - 1
    knots = (
        [a] * 4
        + [244, 247, 250, 253, 256, 259, 262, 265, 268, 271, 275, 279, 282]
        + [b] * 4
    )
    raw = BSpline(knots, np.eye(len(knots) - 4), 3)(np.clip(ticks, a, b))[:, 1:-1]
    ramp = np.clip(np.minimum((ticks - a) / 4.0, (b - ticks) / 6.0), 0.0, 1.0)
    raw *= (ramp * ramp * (3.0 - 2.0 * ramp))[:, None]
    out = np.zeros((len(ticks), 29, 7 * raw.shape[1]))
    out[:, 15:22] = np.einsum("tk,ij->tikj", raw, np.eye(7)).reshape(len(ticks), 7, -1)
    return out


class Shot:
    def __init__(self, samples, index, programs):
        self.key = samples.keys[index]
        self.row = samples.origin[index]
        m = self.m = samples.model(index)
        self.start = self.row["state"][1:].copy()
        self.sim = LaunchAdjoint(m)
        self.pad = ContactTangent(
            self.sim, compact=True, friction=True, sliding=True, programs=programs
        )
        self.arm = ArmClearance(m)
        self.targets = samples.commands[index, : STOP - START]
        tr = self.trace(0.0)
        self.old = tr.states
        self.orig = self.pad.measure(tr)
        self.orig_contact = self.orig.tip_normal_n[:40, 1, :2]
        np.testing.assert_allclose(
            self.orig_contact.min(), samples.pair[index], rtol=1e-6, atol=5.0e-6
        )
        goal = free_flight(self.old[-1], np.empty((84, 0)), DT)[0]
        np.testing.assert_allclose(goal, self.row["crossing"], rtol=1.0e-8, atol=6.0e-7)

    def trace(self, delta):
        return self.sim.forward(self.start, self.targets + delta)

    def run(self, delta, basis):
        n = basis.shape[-1]
        tr = self.trace(delta)
        s = tr.states
        c = self.pad.measure(tr)
        u = self.targets + delta
        du = basis
        cost = NormalEquations(n)
        if n:
            dx, dc = self.pad.push(tr, du)
        else:
            dx = np.empty((*s.shape, 0))
            dc = type(c)(*(np.empty((*v.shape, 0)) for v in vars(c).values()))
        gap = c.tips_m[:, 0]
        dg = dc.tips_m[:, 0]
        travel = gap[31:57].min(1)
        touch = travel <= 0.0
        # Include the incoming state of the first impact. Do not let its
        # impulse steer the rest of this step's derivative.
        end = 32 + int(np.argmax(touch)) if touch.any() else 57
        eff, de = drive_demand(self.m, s, dx, u, du)
        body = slice(0, end)
        for goal, scale in (
            (0.91, 0.00063),
            (0.96, 0.000053),
            (0.973, 0.000007),
            (0.982, 0.0000021),
            (0.991, 0.00000042),
        ):
            cost.cap(eff[body, 15:22], goal, scale, de[body, 15:22])
        cost.cap(
            s[body, 64:71] / SPEED[15:22],
            0.965,
            0.000016,
            dx[body, 64:71] / SPEED[15:22, None],
        )
        cost.cap(
            s[body, 64:71] / SPEED[15:22],
            0.979,
            0.0000021,
            dx[body, 64:71] / SPEED[15:22, None],
        )
        clearance, dclear = self.arm(s, dx)
        for goal, scale in (
            (0.0019, 0.000022),
            (0.00135, 0.000002),
            (0.00094, 0.00000038),
            (0.00066, 0.000000012),
        ):
            cost.add(goal - clearance, scale, -dclear, positive=True)
        for start, goal, scale in (
            (28, 0.00043, 0.0000064),
            (31, 0.0016, 0.0000034),
            (32, 0.0026, 0.00000098),
            (34, 0.0047, 0.0000016),
            (37, 0.0023, 0.00000025),
            (37, 0.00174, 0.000000052),
        ):
            cost.add(goal - gap[start:end], scale, -dg[start:end], positive=True)
        # Keep all five distal contacts available, including the little finger.
        cost.add(0.00016 - gap[26:31], 0.0000049, -dg[26:31], positive=True)
        mask = c.tip_normal_n[:40, 1, :2]
        cost.add(0.224 - mask, 0.000030, -dc.tip_normal_n[:40, 1, :2], positive=True)
        cost.add(0.152 - mask, 0.000004, -dc.tip_normal_n[:40, 1, :2], positive=True)
        diff = s - self.old
        for key, scale in (
            (slice(0, 7), 0.0023),
            (slice(7, 22), 0.003),
            (slice(22, 29), 0.013),
            (slice(29, 36), 0.00086),
            (slice(36, 39), 0.00069),
            (slice(43, 49), 0.08),
            (slice(49, 78), 0.45),
            (slice(78, 81), 0.08),
        ):
            cost.add(diff[body, key], scale, dx[body, key])
        xy, dxy, _, _ = free_flight(s[-1], dx[-1], DT)
        if self.orig.hand_n[31:56, 0].max() < 0.001 and not touch.any():
            cost.add(xy - self.row["crossing"], 0.000020, dxy)
        left = c.hand_n[:, 0]
        stats = dict(
            min_gap=travel.min() * 1.0e3,
            min_early=gap[26:31].min() * 1.0e3,
            min_late=gap[37:57].min() * 1.0e3,
            max_guide=left[31:57].max(),
            max_demand=abs(eff).max(),
            max_left=abs(eff[:, 15:22]).max(),
            max_speed=abs(s[:, 49:78] / SPEED).max(),
            min_pair=mask.min(),
            min_foot=c.foot_n.min(),
            min_arm=clearance.min() * 1e3,
            max_digit=c.region_n.max(),
            min_guard=c.housing_m.min() * 1e3,
            mean_err=np.linalg.norm(xy - self.row["target"]) * 1e3,
            max_err=np.linalg.norm(xy - self.row["target"]) * 1e3,
            max_shift=abs(diff[40, 21:36]).max() * 1e3,
        )
        return cost, stats, tr.contacts


def evaluate(pool, shots, spline, bounds, z, linear):
    delta = spline @ z
    basis = spline if linear else spline[:, :, :0]
    loss = NormalEquations(basis.shape[-1])
    stats = []

    def run(s):
        return s.run(delta, basis)

    for sample, row, _ in contact_results(pool, run, shots):
        loss.loss += sample.loss
        loss.gram += sample.gram
        loss.gradient += sample.gradient
        stats.append(row)
    low, high = bounds
    for goal, scale in ((0.016, 0.000003), (0.011, 0.00000042), (0.008, 0.000000078)):
        loss.add(goal - low - delta, scale, -basis, positive=True)
        loss.add(goal - high + delta, scale, basis, positive=True)
    loss.cap(delta, 0.018, 0.0000018, basis)
    loss.cap(delta, 0.029, 0.00000025, basis)
    for i, scale in enumerate((0.000016, 0.000008, 0.000004)):
        loss.add(np.diff(delta, n=i, axis=0), scale, np.diff(basis, n=i, axis=0))
    out = {
        k: float(getattr(np, k.split("_")[0])([v[k] for v in stats])) for k in stats[0]
    }
    out.update(
        hits=sum(int(s["max_guide"] > 1.0e-6) for s in stats),
        sat=sum(int(s["max_demand"] >= 1) for s in stats),
        weak=sum(int(s["min_pair"] <= 0.1) for s in stats),
        max_wave=float(abs(delta).max()),
        margin=float(min((low + delta).min(), (high - delta).min())),
    )
    return loss, out
