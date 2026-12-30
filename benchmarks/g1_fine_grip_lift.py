"""G1 late-lift APG passes with a fixed 500 Hz command stream.

The first pass reduces pitch demand near the top of the lift. The second
protects right index and middle support during the same motion. Each world
starts at its own queued command and retains its native physics clock.
"""

import g1_fine_lift as lift
import numpy as np
import torch
from fit_g1_fine_contact import ContactPrograms, validate_wave
from scipy.interpolate import CubicSpline


def basis(reinforce):
    if reinforce:
        first, stop = 168, 218
        motors = (15, 16, 17, 18, 20, 21, 22, 23, 25, 27, 28)
        detailed = (20, 21, 27, 28)
        coarse = [
            168,
            171,
            174,
            177,
            181,
            184,
            186,
            188,
            190,
            192,
            194,
            196,
            199,
            202,
            206,
            209,
            212,
            218,
        ]
        fine = [
            168,
            170,
            172,
            174,
            177,
            180,
            183,
            *range(185, 204),
            205,
            207,
            210,
            212,
            214,
            218,
        ]
    else:
        first, stop = 177, 215
        motors = (15, 16, 17, 18, 20, 21, 22, 25, 28)
        detailed = (20, 21, 28)
        coarse = [
            177,
            181,
            184,
            186,
            188,
            190,
            192,
            194,
            196,
            199,
            202,
            206,
            209,
            212,
            215,
        ]
        fine = [177, 180, 183, *range(185, 204), 205, 207, 210, 212, 214, 215]
    result = []
    for j in motors:
        knots = fine if j in detailed else coarse
        x = np.eye(len(knots))[:, 1:-1]
        y = CubicSpline(knots, x, axis=0, bc_type="clamped")(np.arange(first, stop))
        a = np.zeros((80, 29, y.shape[1]))
        a[first - 140 : stop - 140, j] = y
        result.append(a)
    return np.concatenate(result, axis=-1)


class Support(lift.World):
    terminal_scale = 0.059
    window_scale = 3.6e-7
    reinforce = False

    def penalties(self, cost, a, b, c, dc, wave, basis):
        active = slice(28 * self.factor if self.reinforce else 0, None)
        a, b = a[active], b[active]
        for level, scale in (
            (0.96, 0.0005),
            (0.976, 0.00008),
            (0.984, 0.000009),
            (0.992, 0.0000017),
        ):
            cost.limit(a, level, scale, b, 0.12)
        gap, dgap = c.tips_m[:, 1, :2], dc.tips_m[:, 1, :2]
        normal, dnormal = c.region_n[active, 1, :2], dc.region_n[active, 1, :2]
        if self.reinforce:
            cost.hinge(gap + 0.000046, 7e-7, dgap, 0.00008)
            cost.hinge(0.166 - normal, 0.00033, -dnormal, 0.6)
            cost.hinge(0.119 - normal, 0.000052, -dnormal, 0.45)
            cost.limit(wave, 0.012, 0.000018, basis, 0.008)
            cost.add(wave, 0.00059, basis)
            cost.add(np.diff(wave, axis=0), 0.00019, np.diff(basis, axis=0))
        else:
            cost.hinge(gap + 0.000037, 2e-6, dgap, 0.00008)
            cost.hinge(0.17 - normal, 0.005, -dnormal, 0.6)
        return abs(a).max(), normal.min()

    def preserve_wrist(self, cost, diff, dx):
        end = np.array([20, 21, 28]) + 49
        cost.add(diff[-1, end], 0.00014, dx[-1, end])


class Reinforced(Support):
    terminal_scale = 0.034
    window_scale = 2.9e-7
    reinforce = True


def train(xml, samples, actor, pool, *, reinforce):
    programs = ContactPrograms()
    world = Reinforced if reinforce else Support
    batch = [
        world(xml, r, ctrl, state, int(f), programs)
        for r, ctrl, state, f in zip(
            samples["launch"],
            samples["ctrl"],
            samples["state"],
            samples["factor"],
            strict=True,
        )
    ]
    initial = actor.palm_feedback.lift.detach().numpy()
    return lift.optimize(
        pool, batch, initial, 7 if reinforce else 5, basis=basis(reinforce)
    )


def reserve_basis():
    """Refine the right arm near commands 178–189 without changing the pickup."""
    origin, stop = 168, 218
    fields = []
    for j in (15, 16, 17, 18, 20, 21, 22, 23, 25, 27, 28):
        knots = [
            168,
            172,
            175,
            178,
            181,
            183,
            185,
            187,
            190,
            194,
            198,
            201,
            206,
            211,
            215,
            218,
        ]
        if j in (20, 21, 23, 25, 27, 28):
            knots = [
                168,
                171,
                174,
                176,
                *range(178, 190),
                190,
                192,
                195,
                198,
                201,
                205,
                208,
                211,
                214,
                218,
            ]
        x = np.eye(len(knots))[:, 1:-1]
        a = np.zeros((80, 29, x.shape[1]))
        a[origin - 140 : stop - 140, j] = CubicSpline(
            knots, x, axis=0, bc_type="clamped"
        )(np.arange(origin, stop))
        fields.append(a)
    return np.concatenate(fields, axis=-1)


class Reserve(Reinforced):
    def penalties(self, cost, a, b, c, dc, wave, basis):
        v = super().penalties(cost, a, b, c, dc, wave, basis)
        band = slice(36 * self.factor, 51 * self.factor)
        p = c.region_n[band, 1, :2]
        dp = dc.region_n[band, 1, :2]
        cost.hinge(0.146 - p, 0.000009, -dp, 0.22)
        cost.hinge(0.119 - p, 0.000003, -dp, 0.1)
        return v


def polish(xml, samples, actor, pool):
    """Optimize the final wrist reserve on the measured post-alignment lift."""
    programs = ContactPrograms()
    batch = [
        Reserve(xml, r, ctrl, state, int(f), programs)
        for r, ctrl, state, f in zip(
            samples["launch"],
            samples["ctrl"],
            samples["state"],
            samples["factor"],
            strict=True,
        )
    ]
    return lift.optimize(
        pool, batch, actor.palm_feedback.lift.detach().numpy(), 4, basis=reserve_basis()
    )


@torch.no_grad()
def install(actor, wave):
    validate_wave("lift", wave)
    actor.palm_feedback.lift.add_(torch.from_numpy(wave[:, 15:]))
    actor.palm_feedback.validate()
