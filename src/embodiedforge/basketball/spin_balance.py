"""Recover bilateral support after a frozen backspin release.

The pulse changes velocities even when the motor targets have already
rejoined the original plan. Fit a second, leg-and-waist-only adjustment.
It starts at zero on the first follow-through tick. A longer fit spans
the transition to ankle feedback, returning to zero during arm recovery.
"""

import json

import numpy as np
import torch

from . import spin
from .contacts import ArmPoses, ContactMeasurements, SoleGaps
from .follow_training import _lean, _optimize, _ramp, _stability, _tensor, _upright
from .hold_training import _interior
from .launch import launch
from .motion import Spot
from .recovery import FOLLOW, START
from .replay import replay
from .scene import DT, SPEED
from .steering_fit import _check

# Include 184 ms of passive settling with the learned recovery targets.
# Scored replays use the actual feedback, delays and noisy leg encoders.
_STOP = START + 92
_SCALE = [0.012, 0.009, 0.006, 0.012, 0.005, 0.004] * 2 + [0.014, 0.011, 0.015]


def _basis(ticks, *, steady=False):
    if steady:
        # Use more knots at the hand-off from launch and at heel landing.
        centers = np.interp(
            ticks,
            [FOLLOW, 244, 300, 390, 465, 560, 625],
            [0, 6, 10.5, 15.5, 19, 23, 26],
        )
        x = np.abs(centers[:, None] - np.arange(27))
        w = np.where(x < 1, 4 - 6 * x * x + 3 * x**3, np.clip(2 - x, 0, 1) ** 3) / 6
        w *= (
            _ramp((ticks - FOLLOW) / 8)[:, None]
            * _ramp((spin.SUPPORT_STOP - 1 - ticks) / 92)[:, None]
        )
        return _tensor(w[:, w.sum(0) > 0.08])
    centers = np.arange(FOLLOW - 2, START + 4, 10)
    x = np.abs((ticks[:, None] - centers) / 10)
    w = np.where(x < 1, 4 - 6 * x * x + 3 * x**3, np.clip(2 - x, 0, 1) ** 3) / 6
    w *= _ramp((ticks - FOLLOW) / 8)[:, None] * _ramp((START - 1 - ticks) / 21)[:, None]
    return _tensor(w[:, w.sum(0) > 0.1])


def _shots(model, parent, coefficients, distances, stop):
    starts, plans, roots, reference = [], [], [], []
    changes = np.einsum("di,itj->dtj", spin.features(distances), coefficients)
    for d, delta in zip(distances, changes, strict=True):
        spot = Spot("balance", d, 0)
        base = replay(
            model,
            spot,
            parent,
            steering=parent.steering,
            correction=parent.correction,
            bias_estimator=parent.bias_estimator,
            recovery=parent.recovery,
        )
        u = base.commands.copy()
        u[spin.FIRST : spin.LAST] += delta
        actual = replay(model, spot, applied_controls=u)
        if actual.metrics["release_s"] >= FOLLOW * DT:
            raise ArithmeticError("Late release during support calibration")
        u[START:stop] = parent.recovery.targets[: stop - START]
        starts.append(actual.states[FOLLOW])
        plans.append(u[FOLLOW:stop])
        roots.append(base.states[0])
        reference.append(base.states[FOLLOW : stop + 1])
    return tuple(_tensor(np.stack(v)) for v in (starts, plans, roots, reference))


class _Support:
    steady = False
    stop = _STOP

    def __init__(self, sim, parent, coefficients):
        self.sim = sim
        m = sim.model
        distances = np.linspace(2.0, 3.2, 5)
        self.initial, self.plan, before, self.reference = _shots(
            m, parent, coefficients, distances, self.stop
        )
        self.arms = ArmPoses(m, finger_axis=True)
        self.measure = ContactMeasurements(m)
        self.soles = SoleGaps(m)
        self.origin = self.soles.ankle_xy(before[:, None])
        self.factor = _tensor(spin.features(distances))
        self.ideal = self.arms(self.reference)
        self.kp = _tensor(m.actuator_gainprm[:, 0])
        self.kv = -_tensor(m.actuator_biasprm[:, 2])
        self.limit = _tensor(m.actuator_forcerange[:, 1])
        self.lower, self.upper = _tensor(m.jnt_range[1:30].copy().T)
        self.speed = _tensor(SPEED)
        self.scale = _tensor(_SCALE)
        t = np.arange(FOLLOW, self.stop + 1)
        self.basis = _basis(t[:-1], steady=self.steady)
        self.fade = _tensor(_ramp((t - 209) / 90))
        self.late = _tensor(_ramp((t - 256) / 41))
        self.landing = _tensor(_ramp((t - 268) / 18))
        self.start = self.plan.new_zeros((3, self.basis.shape[1], len(self.scale)))

    def decode(self, p):
        return self.basis @ p * self.scale

    def _feet(self, s):
        # Work in mm for the sole gaps and horizontal excursions.
        feet = self.measure(s)[..., 0]
        gap = self.soles(s) * 1000
        heel, toe = gap[..., :2], gap[..., 2:]
        slip = (self.soles.ankle_xy(s) - self.origin).norm(dim=-1) * 1000
        rate = -heel.diff(dim=1) * (0.001 / DT)
        loss = 0.045 * (torch.relu(66 - feet) / 5).square().sum() / len(s)
        loss += 0.18 * (torch.relu(gap.amin(-1) + 0.47) / 0.13).square().sum() / len(s)
        loss += 0.5 * (torch.relu(toe.amax(-1) + 0.14) / 0.25).square().mean()
        contact = torch.relu(heel.amax(-1) + 0.095)
        loss += 2 * (contact.square().sum(2) * self.late).mean()
        loss += 105 * torch.relu(heel - 3.7).square().mean()
        loss += 70 * (torch.relu(rate - 0.06) / 0.04).square().mean()
        loss += 0.8 * slip.square().mean() + 4 * torch.relu(slip - 1.85).square().mean()
        return loss

    def _return(self, s):
        pose = self.arms(s) - self.ideal
        positions = (pose[..., :9] / 0.011).square().sum((2, 3))
        angles = (pose[..., 9:] / 0.055).square().sum((2, 3))
        loss = 0.18 * (positions * self.fade).mean()
        loss += 0.29 * (angles * self.fade).mean()
        gap = self.arms.clearance(s)
        loss += 0.024 * (torch.relu(0.026 - gap) / 0.003).square().sum() / len(s)
        delta = s - self.reference
        loss += 0.88 * _stability(delta, self.fade)
        loss += 0.1 * ((delta[:, :, 5] / 0.003).square() * self.fade).mean()
        return loss

    def _drives(self, s, u):
        q, vel = s[:, :, 7:36], s[:, :, 49:78]
        rate = vel.abs() / self.speed
        pd = (u - q[:, :-1]) * self.kp - vel[:, :-1] * self.kv
        demand = pd.abs() / self.limit
        margin = torch.minimum(self.upper - u, u - self.lower)
        loss = 0.26 * (torch.relu(demand - 0.828) / 0.04).square().sum()
        loss += 0.6 * (torch.relu(rate - 0.91) / 0.035).square().sum()
        loss += 0.24 * (torch.relu(0.064 - margin) / 0.027).square().sum()
        return loss / len(s)

    def __call__(self, p):
        legs = torch.einsum("di,itj->dtj", self.factor, self.decode(p))
        du = torch.nn.functional.pad(legs, (0, 14))
        u = self.plan + du
        s = launch(self.sim, self.initial, u)
        smooth = 0.14 * (du / 0.012).square().sum(2).mean()
        smooth += 0.22 * (du.diff(dim=1) / 0.0015).square().sum(2).mean()
        smooth += 0.35 * (du.diff(n=2, dim=1) / 0.00025).square().sum(2).mean()
        loss = self._feet(s) + self._return(s) + self._drives(s, u) + 0.91 * smooth
        return loss, du, s

    def report(self, states):
        slip = (self.soles.ankle_xy(states) - self.origin).norm(dim=-1)
        return dict(
            min_sole_load_n=self.measure(states)[..., 0].min().item(),
            max_heel_gap_mm=self.soles(states)[..., :2].max().item() * 1000,
            max_ankle_shift_mm=slip.max().item() * 1000,
        )


class _Return(_Support):
    """Stand upright through the release, landing and start of the return."""

    steady = True
    stop = spin.SUPPORT_STOP + 54
    heel_weight = 0.55

    def _return(self, s):
        loss = super()._return(s)
        tilt = torch.relu(np.cos(np.deg2rad(3.0)) - _upright(s))
        loss += 11 * (tilt / 0.0005).square().mean()
        return loss + 2 * (_lean(s) / 0.02).square().mean()

    def _feet(self, s):
        loss = super()._feet(s)
        heel = (self.soles(s) * 1000)[..., :2]
        inner = torch.relu(heel.amin(-1) + 0.28)
        outer = torch.relu(heel.amax(-1) + 0.18)
        contact = (inner / 0.1).square() + 0.28 * (outer / 0.1).square()
        return loss + self.heel_weight * (contact.sum(2) * self.landing).mean()

    def _drives(self, s, u):
        change = u - self.plan
        excess = torch.relu(change.abs() - 0.075)
        slew = torch.relu(change.diff(dim=1).abs() - 0.005)
        loss = super()._drives(s, u)
        loss += 0.24 * (excess / 0.02).square().sum() / len(s)
        return loss + 0.1 * (slew / 0.001).square().sum() / len(s)


def fit_support(sim, parent, coefficients, updates, log, *, steady=False):
    print(json.dumps(dict(stage="support", updates=updates)), file=log, flush=True)
    obj = (_Return if steady else _Support)(sim, parent, coefficients)
    end = spin.SUPPORT_STOP if steady else START
    initial = _check(obj, obj.start)
    start, stages = obj.start, {}
    if steady:
        # First let the feet land softly. Then shift the pressure rearward.
        # A small retreat avoids starting the second solve on a contact edge.
        warm, stages["upright"] = _optimize(obj, start, min(150, updates), log)
        start = warm * 0.993
        obj.heel_weight = 8.0
        updates = min(130, updates)
        print(json.dumps(dict(stage="landing", updates=updates)), file=log, flush=True)
    best, stats = _optimize(obj, start, updates, log)
    if steady:
        # After settling, either rear pad can sit very close to the floor.
        # Search a denser set of small displacements on this longer horizon.
        accepted, check = _interior(obj, best, fractions=np.linspace(0, 0.032, 129))
    else:
        accepted, check = _interior(obj, best)
    _, _, states = obj(accepted)
    support = obj.decode(accepted)[:, : end - FOLLOW].numpy()
    return support, dict(
        fit=stats,
        initial_gradient=initial,
        accepted=check,
        before=obj.report(obj(obj.start)[2]),
        after=obj.report(states),
        stop_before=end,
        horizon=obj.stop,
        **stages,
    )
