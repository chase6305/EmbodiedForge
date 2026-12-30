"""Fit the guide arm, shooting wrist and torso after a frozen G1 launch.

Each loss is evaluated on native forward dynamics. The reverse pass spans
the same joint servos, passive ball flight and loaded feet as the shot. A
short horizon first resolves the rapid release. Longer horizons include
both arms returning to the trained standing pose. No hoop, board or floor
impact of the ball is differentiated. Those contacts are tested in replay.
"""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .adjoint import LaunchAdjoint, UnsupportedContact
from .contacts import ArmPoses, ContactMeasurements
from .deploy import Deployment
from .launch import launch
from .motion import Spot
from .recovery import FOLLOW, START, Recovery, leg_pitch, recovery_contract
from .recovery_training import RANGES, _check
from .replay import replay
from .scene import DT, SPEED, TIP_CENTERS

# Soft postural targets, not joint commands or measured poses. Each row
# gives a tick, elbow, wrist and pad centre in cm in the starting stance,
# followed by a desired palm normal. The fingers form one rigid link.
_GUIDE = (
    (179, 23, 16, 112, 24, 7, 129, 19, 3, 145, 0.30, -0.94, 0.15),
    (198, 25, 10, 117, 18, 8, 135, 12, 9, 151, -0.11, -0.98, 0.14),
    (216, 25, 10, 119, 20, 11, 136, 15, 12, 153, -0.10, -0.98, 0.10),
    (239, 25, 13, 112, 24, 15, 130, 22, 15, 147, 0, -0.99, 0.08),
    (260, 23, 18, 103, 26, 19, 121, 27, 18, 138, 0.04, -0.99, 0.11),
    (290, 20, 19, 94, 25, 20, 110, 29, 18, 126, 0.07, -0.98, 0.14),
    (323, 18, 20, 91, 25, 21, 105, 31, 19, 120, 0.06, -0.97, 0.17),
    (375, 15, 19, 87, 25, 20, 99, 35, 18, 112, 0.04, -0.97, 0.12),
    (435, 12, 18, 87, 26, 20, 96, 40, 17, 105, 0.04, -0.98, 0.09),
    (505, 11, 17, 89, 29, 19, 87, 45, 16, 84, 0.03, -0.99, -0.08),
    (570, 8, 17, 89, 22, 19, 77, 34, 17, 65, 0, -0.99, -0.12),
    (640, 5, 17, 89, 14, 19, 73, 23, 17, 59, 0, -1, 0),
    (870, 5, 17, 89, 14, 19, 73, 23, 17, 59, 0, -1, 0),
)
_SHOOT = (
    (180, 23, -17, 114, 23, -22, 130, 24, -18, 147, 0.96, 0.25, 0.14),
    (200, 21, -16, 123, 24, -19, 141, 31, -20, 156, 0.98, 0.02, -0.16),
    (220, 18, -15, 127, 23, -18, 144, 36, -20, 155, 0.78, 0.03, -0.6),
    (240, 18, -16, 128, 27, -17, 143, 43, -18, 148, 0.36, 0.1, -0.92),
    (270, 19, -15, 127, 32, -15, 140, 49, -16, 138, -0.02, 0.12, -0.99),
    (310, 20, -14, 125, 35, -14, 136, 51, -14, 131, -0.2, 0.1, -0.97),
    (355, 20, -14, 125, 36, -14, 135, 52, -14, 130, -0.22, 0.1, -0.97),
    (410, 20, -14, 125, 36, -14, 134, 53, -14, 131, -0.15, 0.12, -0.98),
    (475, 23, -15, 119, 37, -15, 130, 54, -13, 130, 0.01, 0.22, -0.97),
    (530, 24, -16, 107, 40, -17, 115, 56, -13, 119, 0.21, 0.48, -0.82),
    (590, 18, -17, 96, 36, -19, 95, 53, -15, 94, 0.1, 0.82, -0.57),
    (660, 7, -18, 89, 20, -20, 77, 32, -17, 65, 0.02, 0.99, -0.14),
    (745, 5, -17, 89, 14, -19, 73, 23, -17, 59, 0, 1, 0),
    (870, 5, -17, 89, 14, -19, 73, 23, -17, 59, 0, 1, 0),
)
_HIGH_WRIST = (
    *_SHOOT[:3],
    (240, 16, -15, 128, 25, -17, 144, 41, -18, 149, 0.31, 0.04, -0.94),
    (270, 16, -15, 128, 28, -16, 142, 45, -16, 140, -0.04, 0.05, -0.99),
    (303, 16, -15, 128, 29, -15, 141, 46, -15, 136, -0.24, 0.04, -0.97),
    (354, 16, -15, 128, 29, -15, 141, 46, -15, 136, -0.24, 0.04, -0.97),
    (407, 16, -15, 128, 30, -15, 141, 47, -15, 136, -0.24, 0.04, -0.97),
    (475, 21, -15, 122, 35, -16, 133, 52, -14, 132, -0.07, 0.16, -0.98),
    (530, 24, -16, 109, 39, -17, 117, 56, -14, 121, 0.19, 0.44, -0.82),
    *_SHOOT[10:],
)
# Stagger the return. The guide hand drops first while the throwing arm
# extends without folding the elbow backwards. Units as for _GUIDE.
_CLOSE_GUIDE = (
    *_GUIDE[:3],
    (245, 25, 13, 111, 24, 16, 129, 23, 15, 146, -0.06, -0.99, 0.05),
    (270, 23, 15, 102, 24, 18, 120, 28, 16, 137, -0.12, -0.99, 0.01),
    (300, 18, 16, 93, 23, 18, 108, 30, 15, 123, -0.18, -0.98, -0.04),
    (328, 12, 16, 90, 22, 18, 103, 33, 13, 114, -0.21, -0.97, -0.12),
    (361, 7, 16, 89, 21, 18, 99, 34, 12, 106, -0.27, -0.94, -0.20),
    (400, 4, 16, 89, 21, 18, 92, 36, 12, 91, -0.32, -0.91, -0.25),
    (447, 4, 17, 89, 20, 18, 84, 34, 12, 77, -0.30, -0.92, -0.25),
    (510, 4, 17, 89, 16, 18, 76, 27, 15, 64, -0.20, -0.96, -0.19),
    (571, 5, 17, 89, 14, 19, 73, 23, 17, 59, -0.06, -0.99, -0.10),
    *_GUIDE[-2:],
)
_EXTENDED = (
    *_SHOOT[:3],
    (240, 18, -15, 128, 27, -15, 144, 43, -15, 147, 0.20, 0.04, -0.96),
    (270, 20, -15, 126, 32, -15, 140, 48, -14, 136, -0.21, 0.04, -0.97),
    (305, 20, -15, 126, 32, -15, 140, 48, -14, 134, -0.32, 0.02, -0.94),
    (354, 20, -15, 126, 32, -15, 140, 48, -14, 134, -0.32, 0.02, -0.94),
    (408, 20, -15, 126, 32, -15, 140, 48, -14, 134, -0.32, 0.02, -0.94),
    (469, 23, -15, 118, 36.7, -15, 130, 53, -14, 123, -0.34, 0.17, -0.91),
    (524, 23, -16, 108, 38, -17, 116, 54, -14, 107, -0.36, 0.50, -0.79),
    (580, 19, -17, 100, 34, -18, 101, 49, -14, 91, -0.27, 0.84, -0.44),
    (638, 12, -17, 93, 26.5, -20, 87, 40.5, -16, 76, -0.14, 0.97, -0.20),
    (721, 5, -17, 89, 14, -19, 73, 23, -17, 59, 0, 1, 0),
    _SHOOT[-1],
)
_SCALE = (
    [0.006, 0.005, 0.005, 0.006, 0.004, 0.004] * 2
    + [0.012, 0.011, 0.016]
    + [0.17, 0.08, 0.08, 0.16, 0.08, 0.075, 0.075]
    + [0.125, 0.07, 0.07, 0.11, 0.06, 0.06, 0.058]
)


def _tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


def _curve(ticks, knots):
    """Cubic Hermite interpolation with centred slopes and stationary ends."""
    table = np.asarray(knots)
    t, y = table[:, 0], table[:, 1:].copy()
    y[:, :9] *= 0.01
    slope = np.zeros_like(y)
    slope[1:-1] = (y[2:] - y[:-2]) / (t[2:] - t[:-2])[:, None]
    i = np.searchsorted(t, ticks, side="right").clip(1, len(t) - 1) - 1
    span = (t[i + 1] - t[i])[:, None]
    x = ((ticks - t[i])[:, None] / span).clip(0, 1)
    linear = y[i] + (y[i + 1] - y[i]) * x * x * (3 - 2 * x)
    return linear + span * x * (1 - x) * ((1 - x) * slope[i] - x * slope[i + 1])


def _ramp(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


def _basis(ticks, rise=10):
    """Fine knots at release, progressively coarser during the return."""
    phase = np.interp(
        ticks, [FOLLOW, 220, 255, 315, 415, 565, 790], [0, 5, 8, 11, 15, 20, 27]
    )
    x = abs(phase[:, None] - np.arange(28))
    cubic = np.where(x <= 1, 4 - 6 * x * x + 3 * x**3, np.clip(2 - x, 0, 1) ** 3) / 6
    envelope = _ramp((ticks - FOLLOW) / rise) * (1 - _ramp((ticks - 690) / 95))
    return _tensor(cubic * envelope[:, None])


def _stability(diff, fade):
    """Stay near the balanced throw and recover its final base velocity."""
    position = diff[:, :, :3] / _tensor([0.030, 0.018, 0.015])
    rotation = diff[:, :, 4:7] / _tensor([0.009, 0.018, 0.017])
    velocity = diff[:, :, 43:49] / _tensor([0.16, 0.12, 0.10, 0.30, 0.34, 0.34])
    soles = (
        2 * diff[:, :, 5:6]
        + diff[:, :, [7, 13]]
        + diff[:, :, [10, 16]]
        + diff[:, :, [11, 17]]
    )
    path = position.square().sum(2) + rotation.square().sum(2)
    path += 0.4 * velocity.square().sum(2) + (soles / 0.006).square().mean(2)
    terminal = (diff[:, -1, :3] / 0.008).square().sum(1)
    terminal += (diff[:, -1, 4:7] / 0.005).square().sum(1)
    terminal += (diff[:, -1, 43:49] / 0.028).square().sum(1)
    return (
        (path * (0.6 + 3 * fade)).mean()
        + 0.5 * path[:, -1].mean()
        + terminal.mean() * fade[-1]
    )


def _smoothness(u, vel, pose, weight):
    """Discrete differences on the 500 Hz grid. Curvature costs apply to
    emitted PD targets and to the resulting wrist and fingertip paths.
    """
    qv = vel[:, :, 15:]
    a = qv.diff(dim=1)
    du = u.diff(dim=1)
    ddu = du.diff(dim=1)
    result = 0.2 * ((du / 0.012).square().mean(2) * weight[:-2]).mean()
    result += 0.1 * ((ddu / 0.0015).square().mean(2) * weight[:-3]).mean()
    result += 0.05 * ((a / 0.38).square().mean(2) * weight[:-1]).mean()
    result += 0.035 * ((qv / 5).square().mean(2) * weight).mean()
    result += 0.098 * ((a.diff(dim=1) / 0.072).square().mean(2) * weight[2:]).mean()
    for start, scale, gain in ((6, 1.8e-5, 0.28), (3, 1.4e-5, 0.126)):
        jerk = pose[..., start : start + 3].diff(n=3, dim=1)
        result += (
            gain * ((jerk / scale).square().sum(-1).mean(-1) * weight[2:-1]).mean()
        )

    def excess(value, limit, width):
        return (torch.relu(value.abs() - limit) / width).square().sum() / len(u)

    # The left hand is unloaded. It need not match the fast shooting arm.
    result += 0.32 * excess(qv[:, :, :7], _tensor([12, 9, 11, 10, 5.5, 5, 5.5]), 3)
    result += 0.03 * excess(a[:, :, :7], 0.6, 0.2)
    result += 0.08 * excess(ddu, 0.005, 0.002) + 0.02 * excess(du, 0.038, 0.004)
    guide = pose[:, :, 0, 6:9].diff(dim=1)
    result += 0.04 * excess(torch.linalg.vector_norm(guide, dim=-1), 0.0057, 0.0008)
    return result


def _upright(states):
    """World vertical component of torso +Z for G1's yaw, roll, pitch waist."""
    w, x, y, z = states[..., 3:7].unbind(-1)
    yaw, roll, pitch = states[..., 19:22].unbind(-1)
    a = pitch.sin()
    b = -roll.sin() * pitch.cos()
    c = roll.cos() * pitch.cos()
    return (
        2 * (x * z - w * y) * (yaw.cos() * a - yaw.sin() * b)
        + 2 * (y * z + w * x) * (yaw.sin() * a + yaw.cos() * b)
        + (1 - 2 * (x * x + y * y)) * c
    )


def _lean(states):
    """World Y component of torso +Z. The training target is along world X."""
    w, x, y, z = states[..., 3:7].unbind(-1)
    yaw, roll, pitch = states[..., 19:22].unbind(-1)
    a = pitch.sin()
    b = -roll.sin() * pitch.cos()
    c = roll.cos() * pitch.cos()
    return (
        2 * (x * y + w * z) * (yaw.cos() * a - yaw.sin() * b)
        + (1 - 2 * (x * x + z * z)) * (yaw.sin() * a + yaw.cos() * b)
        + 2 * (y * z - w * x) * c
    )


def _brake(states, nominal, delta, effort, kp, limit):
    """Leave capacity for off-axis corrections as the right arm decelerates."""
    cost = (
        16 * torch.relu(effort[:, :26, 15:].abs() - 0.66).square().sum() / len(states)
    )
    # Avoid a step change while the tail of a release correction is in flight.
    arms = delta[:12, 15:] * kp[None, 15:] / limit[None, 15:]
    cost += 5 * arms[:8].square().sum() + 2 * arms.diff(dim=0).square().sum()
    cost += 12 * torch.relu(states[:, :, 32] - 1.975).square().sum() / len(states)
    cost += 12 * torch.relu(-states[:, :, 29] - 2.9).square().sum() / len(states)
    # Do not buy additional wrist height by tipping the entire torso.
    tilt = (np.cos(np.radians(3.5)) - _upright(states)) / 0.002
    cost += 0.55 * torch.relu(tilt).square().mean()
    cost += 0.5 * ((states[:, :, 19:22] - nominal[:, :, 19:22]) / 0.045).square().mean()
    cost += 0.05 * ((states[:, :, 61:64] - nominal[:, :, 61:64]) / 0.7).square().mean()
    return cost


class _Compact:
    """Stagger the arms and release wrist flexion gradually on the way down."""

    def __init__(self, t, model):
        # Stretch the shooting-arm hold by 96 ms. Smoothly rejoin the same
        # time grid before the common terminal stance, with no time reversal.
        right = t - 48 * _ramp((t - 300) / 150) * _ramp((785 - t) / 260)
        self.target = _curve(right, _EXTENDED)
        self.hold = _tensor(_ramp((right - 250) / 50) * _ramp((470 - right) / 55))
        self.drop = _tensor(_ramp((t - 270) / 65) * _ramp((630 - t) / 90))
        self.fall = _tensor(_ramp((right - 410) / 55) * _ramp((690 - right) / 65))
        self.extend = _tensor(_ramp((right - 222) / 56) * _ramp((780 - right) / 90))
        self.left_limit = model.joint("left_elbow_joint").range[0]
        self.elbow = _tensor(
            np.radians(
                np.interp(
                    right,
                    [0, 225, 280, 405, 460, 515, 565, 625, 715, 930],
                    [70, 82, 85, 85, 74, 55, 38, 38, 54, 60],
                )
            )
        )
        self.bend = _tensor(
            np.radians(
                np.interp(
                    right,
                    [0, 413, 475, 540, 585, 630, 800],
                    [68, 57, 47, 31, 20, 15, 17],
                )
            )
        )

    def __call__(self, pose, targets, q, u, bend, gap):
        # Keep the whole return on the differentiable side of self-contact.
        # The inverse gap discourages a line search from hugging a limit.
        cost = 0.075 * torch.relu(0.021 / gap.clamp_min(0.0008) - 1).square().sum()
        cost += 0.018 * (torch.relu(0.023 - gap) / 0.005).square().sum()
        reserve = (q[:, :, 18] - self.left_limit).clamp_min(0.003)
        cost += 0.07 * torch.relu(0.167 / reserve - 1).square().sum()
        cost += 25 * torch.relu(-0.88 - q[:, :, 18]).square().sum()
        cost += 16 * torch.relu(-0.90 - u[:, :, 18]).square().sum()

        # Keep the left wrist relaxed, and avoid overextending the right
        # elbow or folding it sharply as the arm descends.
        flex = 1 - torch.cos(q[:, :, 20]) * torch.cos(q[:, :, 21])
        cost += 1.8 * torch.relu(flex - 0.086).square().sum()
        elbow = q[:, :, 25]
        cost += 18 * torch.relu(elbow - np.radians(85)).square().sum()
        cost += 0.4 * torch.relu(0.43 - elbow[:, 62:]).square().sum()
        cost += 1.4 * torch.relu(bend[:, :, 1] - self.bend).square().sum()
        cost = cost / len(q)
        cost += 1.4 * (((elbow - self.elbow) / 0.15).square() * self.extend).mean()

        guide, shoot = pose.unbind(2)
        diff = guide - targets[:, :, 0]
        shape = (diff[:, :, 6:9] - diff[:, :, 3:6]) / 0.027
        facing = diff[:, :, 9:] / 0.25
        cost += (
            (0.52 * shape.square() + 0.34 * facing.square()).sum(2) * self.drop
        ).mean()
        height = shoot[:, :, 5]
        slope = shoot[:, :, 8] - height
        curl = 0.53 * ((slope + 0.078) / 0.016).square()
        curl += 0.8 * ((height - 1.4) / 0.013).square()
        cost += (curl * self.hold).mean()
        cost += 0.61 * ((torch.relu(slope + 0.049) / 0.015).square() * self.fall).mean()
        # Penalize a second reach towards the ball while withdrawing.
        left = guide[:, :, 6].diff(dim=1) / DT
        right = shoot[:, :, 6].diff(dim=1) / DT
        cost += 0.5 * ((torch.relu(left - 0.16) / 0.29).square() * self.drop[1:]).mean()
        cost += (
            0.49 * ((torch.relu(right - 0.07) / 0.24).square() * self.fall[1:]).mean()
        )
        return cost


class _QuickWrist(_Compact):
    """Bring the pad below the wrist earlier, with a soft angular rate cost."""

    def __init__(self, t, model):
        super().__init__(t, model)
        # Advance only the early right-hand targets. Leave the guide arm,
        # the extended hold and the later descent on their original clocks.
        early = t + 10 * _ramp((t - 191) / 32) * _ramp((303 - t) / 50)
        self.target += 0.65 * (_curve(early, _EXTENDED) - _curve(t, _EXTENDED))
        self.mask = _tensor(_ramp((t - 189) / 12) * _ramp((290 - t) / 20))
        self.length = np.linalg.norm(TIP_CENTERS[1])
        degrees = np.interp(
            t,
            [0, 185, 191, 202, 216, 226, 235, 247, 262, 284, 302],
            [78, 78, 73, 54, 28, 11, 0, -9, -14, -16, -16],
        )
        self.offset = _tensor(self.length * np.sin(np.radians(degrees)))

    def __call__(self, pose, targets, q, u, bend, gap):
        loss = super().__call__(pose, targets, q, u, bend, gap)
        # The rubber fingers are rigid. The vertical displacement of the
        # contact centre relative to the wrist specifies hand elevation.
        dz = pose[:, :, 1, 8] - pose[:, :, 1, 5]
        elevation = torch.asin((dz / self.length).clamp(-0.999999, 0.999999))
        rate = elevation.diff(dim=1) / DT
        fast = (torch.relu(-rate - np.deg2rad(810)) / np.deg2rad(80)).square()
        shape = 2.5 * ((dz - self.offset) / 0.014).square() * self.mask
        loss = loss + shape.sum() / (self.mask.sum() * len(q))
        return loss + 20 * (fast * self.mask[1:]).mean()


class _Flight:
    def __init__(
        self, sim, parent, *, high_wrist=False, compact_guide=False, quick_wrist=False
    ):
        self.sim = sim
        compact_guide = compact_guide or quick_wrist
        self.quick_wrist = quick_wrist
        self.high_wrist = high_wrist or compact_guide
        self.compact_guide = compact_guide
        self.guide = np.asarray(_GUIDE, dtype=float)
        if compact_guide:
            self.guide = np.asarray(_CLOSE_GUIDE, dtype=float)
        elif high_wrist:
            # Relax the guide hand a little later as the shooting wrist rolls.
            self.guide[3:8, 0] += [5, 10, 18, 16, 12]
            self.guide[3:8, 5] += 1.7
            self.guide[3:8, 8] += 2
        model = sim.model
        self.measure = ContactMeasurements(model)
        self.arms = ArmPoses(model)
        self.kp = _tensor(model.actuator_gainprm[:, 0])
        self.kd = _tensor(-model.actuator_biasprm[:, 2])
        self.limit = _tensor(model.actuator_forcerange[:, 1])
        self.scale = _tensor(_SCALE)
        states, plans = [], []
        for distance in RANGES:
            shot = replay(
                model,
                Spot("follow", distance, 0),
                parent,
                correction=parent.correction,
                bias_estimator=parent.bias_estimator,
                steering=parent.steering,
                recovery=parent.recovery,
            )
            if not shot.metrics["swish"] or shot.metrics["release_s"] >= FOLLOW * DT:
                raise ValueError("Expected a clean free ball before follow-through")
            states.append(shot.states[FOLLOW])
            u = shot.commands.copy()
            # Learn the reference before adding real-time ankle feedback.
            u[START:] = parent.recovery.targets
            plans.append(u)
        self.states = _tensor(np.stack(states))
        self.plans = _tensor(np.stack(plans))

    def window(self, stop, gain, *, all_ranges=False):
        rows = slice(None) if all_ranges else slice(1, 2)
        t = np.arange(FOLLOW, stop + 1)
        rise = 22 if self.high_wrist else 10
        self.basis = _basis(t[:-1], 12 if self.quick_wrist else rise)
        self.initial = self.states[rows]
        self.prior = self.plans[rows, FOLLOW:stop]
        self.nominal = launch(self.sim, self.initial, self.prior)
        # The minimum sole loads occur during arm deceleration, while the
        # knees finish extending. Differentiate through actual normal forces.
        loads = self.measure(self.nominal[:, :119])[..., 0]
        self.lower = (0.92 * loads).clamp_max(72.0)
        profile = _QuickWrist if self.quick_wrist else _Compact
        self.compact = profile(t, self.sim.model) if self.compact_guide else None
        shooting = (
            self.compact.target
            if self.compact
            else _curve(t, _HIGH_WRIST if self.high_wrist else _SHOOT)
        )
        targets = np.stack([_curve(t, self.guide), shooting], axis=1)
        targets = np.tile(targets, (len(self.initial), 1, 1, 1))
        targets[..., [0, 3, 6]] -= np.array(RANGES)[rows, None, None, None]
        self.targets = _tensor(targets)
        self.tracking = gain * _tensor(
            _ramp((t - FOLLOW) / 33) * (1 - _ramp((t - 560) / 200))
        )
        self.fade = _tensor(_ramp((t - 460) / 250))
        self.weight = _tensor(1 + 8 * _ramp((t - 190) / 80))

    def __call__(self, p):
        delta = self.basis @ (p * self.scale)
        u = self.prior + delta
        states = launch(self.sim, self.initial, u)
        pose = self.arms(states)
        elbow, wrist, pad, palm = (pose - self.targets).split(3, dim=-1)
        path = 0.36 * (elbow / 0.025).square() + (wrist / 0.022).square()
        path += 0.8 * (pad / 0.025).square() + 0.4 * (palm / 0.23).square()
        loss = (self.tracking * path.sum(-1).mean(-1)).mean()
        loss += _stability(states - self.nominal, self.fade)
        vel = states[:, :, 49:78]
        loss += _smoothness(u, vel, pose, self.weight)
        q = states[:, :, 7:36]
        effort = ((u - q[:, :-1]) * self.kp - vel[:, :-1] * self.kd) / self.limit
        speed = vel / _tensor(SPEED)
        loss += 60 * torch.relu(effort.abs() - 0.82).square().sum() / len(u)
        loss += 60 * torch.relu(speed.abs() - 0.8).square().sum() / len(u)
        angle = torch.cos(q[:, :, [20, 27]]) * torch.cos(q[:, :, [21, 28]])
        bend = torch.acos(angle.clamp(-0.999999, 0.999999))
        loss += 0.7 * torch.relu(bend - 0.95).square().sum() / len(u)
        force = self.measure(states[:, :119])[..., 0]
        loss += 0.1 * (torch.relu(self.lower - force) / 12).square().sum() / len(u)
        legs = delta[:, :15] / self.scale[:15]
        loss += 0.03 * legs.square().mean() + 15 * legs.diff(n=2, dim=0).square().mean()
        loss += 0.04 * (vel[:, :, :15] / 4).square().mean()
        loss += 0.04 * p.square().mean() + 0.018 * p.diff(dim=0).square().mean()
        if self.high_wrist:
            loss += _brake(states, self.nominal, delta, effort, self.kp, self.limit)
        if self.compact:
            loss += self.compact(
                pose, self.targets, q, u, bend, self.arms.clearance(states)
            )
        return loss, delta, states


def _optimize(flight, weights, updates, log):
    """Keep only the best valid trajectory at the current horizon."""
    p = weights.detach().clone().requires_grad_()
    opt = torch.optim.LBFGS(
        [p],
        lr=0.95,
        max_iter=updates,
        history_size=85,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
    )
    best, saved = float("inf"), None
    evaluations = rejected = 0

    def closure():
        nonlocal best, saved, evaluations, rejected
        opt.zero_grad()
        try:
            loss = flight(p)[0]
        except UnsupportedContact:
            # A line search may leave the supported branch. Never backpropagate
            # through an unmodelled collision or save that candidate.
            if saved is None:
                raise
            rejected += 1
            barrier = best + 1e4 + 100 * (p - saved).square().sum()
            barrier.backward()
            return barrier
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(p.grad).all():
            raise ArithmeticError("Nonfinite follow-through objective or gradient")
        value = loss.item()
        if value < best:
            best, saved = value, p.detach().clone()
        evaluations += 1
        print(
            json.dumps(
                {
                    "steps": len(flight.basis),
                    "batch": len(flight.initial),
                    "evaluation": evaluations,
                    "loss": value,
                    "best": best,
                    "rejected": rejected,
                },
                allow_nan=False,
            ),
            file=log,
            flush=True,
        )
        return loss

    first = opt.step(closure).detach().item()
    return saved, {
        "steps": len(flight.basis),
        "batch": len(flight.initial),
        "initial_loss": first,
        "loss": best,
        "evaluations": evaluations,
        "rejected": rejected,
    }


def fit_follow(
    bundle,
    output,
    source=None,
    *,
    physics="mujoco",
    threads=1,
    updates=240,
    high_wrist=False,
    compact_guide=False,
    quick_wrist=False,
):
    """Train a v2 recovery from a verified bundle with the original v1 return."""
    if type(updates) is not int or updates < 1:
        raise ValueError("Follow-through needs at least one update per stage")
    torch.set_num_threads(1)
    parent = Deployment(bundle)
    prior = parent.recovery
    if prior is None or prior.follow is not None:
        raise ValueError("Supply an overhead bundle with the original fitted return")
    sim = LaunchAdjoint.build(source, form="overhead", physics=physics, threads=threads)
    flight = _Flight(
        sim,
        parent,
        high_wrist=high_wrist,
        compact_guide=compact_guide,
        quick_wrist=quick_wrist,
    )
    p = torch.zeros((28, 29), dtype=torch.float64)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    checkpoint = parent.manifest["checkpoint_sha256"]
    info = {
        "kind": "basketball-recovery-apg",
        "algorithm": "apg",
        "optimizer": "LBFGS",
        "checkpoint_sha256": checkpoint,
        "parent_sha256": file_sha256(Path(bundle) / "manifest.json"),
        "contract": recovery_contract(follow=True),
        "ranges_m": list(RANGES),
        "physics": physics,
        "threads": threads,
        "high_wrist": flight.high_wrist,
        "compact_guide": flight.compact_guide,
        "quick_wrist": quick_wrist,
        "updates_per_stage": updates,
        "versions": {
            k: version(k) for k in ("mujoco", "torch", "numpy", "casadi", "onnxruntime")
        },
    }
    if physics == "mjbatch":
        info["versions"]["mjbatch"] = version(physics)
    stages = []
    identity = run_identity("basketball", "fit-follow", "g1-basketball")
    with managed_run(root, identity, metadata=info) as run:
        flight.window(845, 1.35, all_ranges=True)
        check = _check(flight, p)
        with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:
            for stop, gain in ((380, 0.9), (550, 1.2), (845, 1.35)):
                flight.window(stop, gain)
                p, stats = _optimize(flight, p, updates, log)
                stages.append(stats)
            flight.window(845, 1.35, all_ranges=True)
            p, stats = _optimize(flight, p, updates, log)
            stages.append(stats)
        with torch.no_grad():
            _, delta, states = flight(p)
        # The first block is additive because it overlaps the tail of the
        # target-conditioned release. Only the return itself is absolute.
        first = START - FOLLOW
        targets = prior.targets.copy()
        expected = prior.expected.copy()
        end = len(delta) - first
        targets[:end] += delta[first:].numpy()
        expected[:end] = leg_pitch(states[:, first:-1, 7:36].mean(0).numpy())
        policy = Recovery(targets, expected, delta[:first].numpy())
        policy.check(sim.model)
        archive = root / "recovery.npz"
        archive.write_bytes(policy.payload(checkpoint))
        summary = {
            "gradient": check,
            "stages": stages,
            "recovery_sha256": file_sha256(archive),
        }
        run.update(summary)
    return summary
