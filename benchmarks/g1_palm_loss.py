"""APG loss for a closer pickup with reduced tangential sliding.

The stored lift cue is held fixed. The feedback index is discrete and
the encoder windows are quantized. Compare derivatives only on a branch
with identical contact and encoder signatures.
"""

import g1_palm_geometry as geometry
import g1_shell_loss as shell
import numpy as np
from g1_contact_loss import NormalEquations, contact_results
from g1_early_loss import best_floor
from g1_palm_inputs import SAMPLE, SLIDING, SPAN, Pickup
from g1_rise_loss import drive_demand

from embodiedforge.basketball.scene import SPEED


class Shot(Pickup):
    def run(self, wave, basis, stage):
        tr, q, u = self.rollout(wave)
        c = self.pad.measure(tr)
        n = basis.shape[-1]
        du = self.gain * basis
        if n:
            dx, dc = self.pad.push(tr, du)
        else:
            dx = np.empty((*tr.states.shape, 0))
            dc = type(c)(*(np.empty((*v.shape, 0)) for v in vars(c).values()))
        loss = NormalEquations(n)
        x = tr.states
        e, de = drive_demand(self.sim.model, x, dx, u, du)
        for goal, width in (
            (0.919, 0.00064),
            (0.960, 0.000067),
            (0.978, 0.000009),
            (0.989, 0.000002),
        ):
            loss.cap(e[:SPAN], goal, width, de[:SPAN])
        loss.cap(x[:, 49:78] / SPEED, 0.94, 0.000026, dx[:, 49:78] / SPEED[:, None])
        tip, dtip = self.support(loss, c, dc)
        clear, dclear = self.arm(x, dx)
        loss.add(0.001 - clear, 0.0000011, -dclear, positive=True)
        loss.add(0.00056 - clear, 0.00000010, -dclear, positive=True)
        if stage:
            loss.add(
                0.169 - c.tip_normal_n[SPAN:, 1, :2],
                0.0000035,
                -dc.tip_normal_n[SPAN:, 1, :2],
                positive=True,
            )
            loss.add(0.148 - tip, 0.0000049, -dtip, positive=True)
        diff = x - self.x0
        for start in range(8, 120, 16):
            ind = slice(start, start + 16)
            loss.add(np.mean(diff[ind, 21:36], 0), 0.000172, np.mean(dx[ind, 21:36], 0))
        for key, scale in (
            (slice(0, 7), 0.00019),
            (slice(7, 22), 0.00097),
            (slice(22, 36), 0.0011),
            (slice(36, 39), 0.00063),
            (slice(49, 78), 0.084),
            (slice(78, 81), 0.041),
            (slice(81, 84), 0.57),
        ):
            loss.add(diff[:, key], scale, dx[:, key])
            loss.add(diff[SPAN - 5 :: 2, key], scale * 0.082, dx[SPAN - 5 :: 2, key])
            loss.add(diff[-1, key], scale * 0.025, dx[-1, key])
        loss.add(0.188 - tip, 0.000029, -dtip, positive=True)
        loss.add(0.148 - tip, 0.0000067, -dtip, positive=True)
        ticks = SAMPLE
        gap, dgap = geometry.observe(
            self.teacher.palms, self.sim.model, x[ticks], dx[ticks]
        )
        # Aim to approach with the existing right and left visible palm,
        # without increasing penetration at the load-bearing fingers.
        for threshold, weight in ((0.00376, 0.00000135), (0.00488, 0.0000019)):
            loss.add(gap - threshold, weight, dgap, positive=True)
        loss.add(gap - self.nominal, 0.000008, dgap, positive=True)
        loss.add((gap[1:] - gap[:-1]), 0.0000023, np.diff(dgap, axis=0))
        loss.add(
            c.tip_normal_n[26:100] - self.orig.tip_normal_n[26:100],
            0.007,
            dc.tip_normal_n[26:100],
        )
        for threshold, weight in [(18.0, 0.0035), (22.0, 0.00091)]:
            loss.add(
                c.tip_normal_n[26:100] - threshold,
                weight,
                dc.tip_normal_n[26:100],
                positive=True,
            )
        loss.add(0.00121 - c.housing_m, 0.00000043, -dc.housing_m, positive=True)
        loss.add(0.00084 - c.housing_m, 0.000000059, -dc.housing_m, positive=True)
        vel = c.slip_m_s[SLIDING, :, :3]
        dvel = dc.slip_m_s[SLIDING, :, :3]
        loss.add(vel, 0.00022, dvel)
        old = np.linalg.norm(self.orig.slip_m_s[SLIDING, :, :3], axis=-1)
        v = np.linalg.norm(vel, axis=-1)
        stats = dict(
            mean_gap=gap.mean() * 1e3,
            max_gap=gap.max() * 1e3,
            mean_delta=(gap - self.nominal).mean() * 1e3,
            min_gap=gap.min() * 1e3,
            mean_palm=gap[..., 0].mean() * 1.0e3,
            mean_thumb=gap[..., 1].mean() * 1.0e3,
            mean_slide=v.mean() * 1e3,
            mean_dslide=(v - old).mean() * 1e3,
            max_slide=v.max() * 1e3,
        )
        mm = shell.add(
            loss,
            self.teacher.housings,
            self.sim.model,
            x,
            dx,
            1,
            bands=(
                (0.00053, 1.7e-6),
                (0.00036, 5.0e-7),
                (0.00026, 1.2e-7),
                (0.00017, 9.2e-8),
            ),
        )
        if stage:
            loss.add(0.00122 - c.housing_m, 0.000000099, -dc.housing_m, positive=True)
        pair = c.tip_normal_n[SPAN:, 1, :2]
        stat = dict(
            **stats,
            min_pair=pair.min(),
            min_force=best_floor(c.tip_normal_n, 1),
            min_guard=c.housing_m.min() * 1000.0,
            min_mesh=mm,
            min_fixed=tip.min(),
            max_demand=abs(e[:SPAN]).max(),
            max_speed=abs(x[:, 49:78] / SPEED).max(),
            max_digit=c.region_n.max(),
            max_q=abs(q - self.origq).max() * 1e3,
            max_ball=np.linalg.norm(diff[-1, 36:39]) * 1e3,
        )
        return (
            loss,
            stat,
            np.r_[tr.contacts.astype(object), np.rint(q * 1e6).astype(int)],
        )

    @staticmethod
    def span(c):
        """Lock a 150 ms span for both hands on this trajectory."""
        windows = np.lib.stride_tricks.sliding_window_view(
            c.tip_normal_n.min((1, 2)), 75
        )
        start = (windows.min(1) + 0.16 * np.minimum(windows, 0.43).mean(1)).argmax()
        return slice(start, start + 75)

    def support(self, loss, c, dc):
        span = self.span(c)
        tip = c.tip_normal_n[span]
        dtip = dc.tip_normal_n[span]
        for goal, width in (
            (0.61, 0.013),
            (0.4, 0.0022),
            (0.26, 0.00039),
            (0.21, 0.000093),
            (0.17, 0.000024),
            (0.143, 0.0000073),
        ):
            loss.add(goal - tip, width, -dtip, positive=True)
        for goal, width in (
            (0.000078, 0.0000015),
            (0.000052, 0.00000042),
            (0.000022, 0.00000011),
        ):
            loss.add(
                c.tips_m[span, :, :3] + goal,
                width,
                dc.tips_m[span, :, :3],
                positive=True,
            )
        loss.add(c.tip_normal_n - self.orig.tip_normal_n, 0.22, dc.tip_normal_n)
        loss.add(c.tip_normal_n - 23, 0.046, dc.tip_normal_n, positive=True)
        loss.add(c.region_n - 32.0, 0.014, dc.region_n, positive=True)
        loss.add(c.region_n - 34.5, 0.00195, dc.region_n, positive=True)
        for goal, width in (
            (0.00083, 0.0000041),
            (0.00047, 0.00000083),
            (0.00031, 0.00000013),
            (0.00027, 0.000000052),
        ):
            loss.add(goal - c.housing_m, width, -dc.housing_m, positive=True)
        pair = c.tip_normal_n[SPAN:, 1, :2]
        dp = dc.tip_normal_n[SPAN:, 1, :2]
        for goal, width in (
            (0.57, 0.0074),
            (0.34, 0.0009),
            (0.26, 0.00019),
            (0.192, 0.000044),
            (0.15, 0.000009),
        ):
            loss.add(goal - pair, width, -dp, positive=True)
        return tip, dtip


def evaluate(pool, shots, design, z, linear, stage):
    wave = design @ z
    basis = design if linear else design[:, :, :0]
    loss = NormalEquations(basis.shape[-1])
    stats = []

    def run(s):
        return s.run(wave, basis, stage)

    for part, row, _ in contact_results(pool, run, shots):
        loss.loss += part.loss
        loss.gram += part.gram
        loss.gradient += part.gradient
        stats.append(row)
    reg = wave
    for goal, width in ((0.026, 0.000015), (0.029, 0.000003), (0.031, 0.00000036)):
        loss.cap(reg, goal, width, basis)
    for i, scale in enumerate((0.00016, 0.000084, 0.000026)):
        loss.add(np.diff(reg, n=i, axis=0), scale, np.diff(basis, n=i, axis=0))
    out = {
        k: float(getattr(np, k.split("_")[0])([v[k] for v in stats])) for k in stats[0]
    }
    out.update(
        missing=sum(int(s["min_pair"] <= 0.1) for s in stats),
        sat=sum(int(s["max_demand"] >= 1) for s in stats),
        weak=sum(int(s["min_force"] <= 0.1) for s in stats),
        hit=sum(int(s["min_mesh"] <= 0) for s in stats),
        max_wave=float(abs(wave).max()),
        mean_q=float(np.mean([s["max_q"] for s in stats])),
    )
    return loss, out
