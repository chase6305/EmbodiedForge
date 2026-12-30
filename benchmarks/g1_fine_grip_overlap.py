"""Bridge the last six right-arm lift commands and the first thirteen release commands.

The observation closes at tick 212. The additional pulse is applied only
from 213 through 218, with zero change at the last lift command. Fit its
effect across the transition using the actual subsequent launch commands.
"""

import g1_fine_grip_transition as tp
import numpy as np
import torch

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.wrist_clearance import OVERLAP_STEPS, PUSH_START


class Overlap(tp.LocalWindow):
    def run(self, wave, B):
        return super().run(wave * self.gain, B * self.gain)

    def push_cost(self, loss, states, dx, c, dc, p, dp):
        value = super().push_cost(loss, states, dx, c, dc, p, dp)
        band = slice(3 * self.factor, 10 * self.factor)
        a = c.region_n[band, 1, :2]
        b = dc.region_n[band, 1, :2]
        loss.hinge(0.215 - a, 0.000017, -b, 0.11)
        loss.hinge(0.185 - a, 0.000006, -b, 0.085)
        loss.hinge(0.160 - a, 0.000003, -b, 0.05)
        return value


def basis():
    # Control commands 213-218, after the last encoder observation.
    x = np.zeros((20, 29, 30))
    for j, m in enumerate((22, 23, 25, 27, 28)):
        x[:6, m, j * 6 : (j + 1) * 6] = np.eye(6)
    return x


def optimize(xml, batch, pool, steps):
    worlds = []
    cp = ContactPrograms()
    for r, f, u, z, g in zip(
        batch["launch"],
        batch["factor"],
        batch["ctrl"],
        batch["state"],
        batch["gain"],
        strict=True,
    ):
        if (
            f not in (2, 4)
            or not 0 < g <= 1
            or u.shape != (20, 29)
            or not np.isfinite(u).all()
        ):
            raise ValueError("Invalid handoff training sample")
        row = r.copy()
        row["state"] = z
        world = Overlap(xml, row, int(f), u, cp, guide=False)
        world.gain = g
        np.testing.assert_allclose(
            world.base.states[7 * int(f)], r["state"][1:], rtol=0, atol=1.0e-8
        )
        worlds.append(world)
    return tp.optimize(
        pool, worlds, np.zeros((20, 7)), steps, guide=False, design=basis()
    )


@torch.no_grad()
def install(actor, wave):
    if (
        wave.shape != (20, 29)
        or wave.dtype != np.float64
        or not np.isfinite(wave).all()
        or wave[:, :PUSH_START].any()
        or wave[OVERLAP_STEPS:].any()
        or wave[:, [24, 26]].any()
    ):
        raise ValueError("Unexpected lift handoff waveform")
    gate = actor.palm_feedback.avoidance
    gate.enable_overlap()
    gate.overlap.copy_(torch.from_numpy(wave[:OVERLAP_STEPS, PUSH_START:]))
    gate.validate()


@torch.no_grad()
def verify(actor, teacher, batch):
    from g1_substep_release import commands

    from embodiedforge.basketball.grip_history import READOUT, START, WRIST

    shots = batch["launch"]
    np.testing.assert_array_equal(
        batch["ctrl"][:, START - READOUT - 1 :], commands(teacher, shots)[:, :13]
    )
    words = torch.tensor(shots["angles"][:, : WRIST.width].copy()).float()
    center = (actor.center[:, : WRIST.width] * 1.0e6).round()
    raw = ((words * 1.0e6).round().double() - center) * 1.0e-6
    gain = actor.palm_feedback.load.wrist_gain(raw)
    np.testing.assert_allclose(
        batch["gain"], gain.numpy().ravel(), rtol=0.0, atol=2.0e-11
    )
