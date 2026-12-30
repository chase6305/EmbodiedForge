"""Optimize a smooth, shared release pulse through the contact adjoint.

The first pass establishes backspin across the distance band. The second
keeps one set of drive targets for both nominal and derated dynamics.
The objective has a few residuals per world and many control coefficients.
Use a damped Gauss-Newton step in residual space so the solve stays small.
"""

import json

import numpy as np
import torch

from .adjoint import UnsupportedContact
from .contacts import ArmPoses, ContactMeasurements, SoleGaps
from .follow_training import _lean, _optimize, _ramp, _tensor, _upright
from .launch import backspin, crossing, launch, release_state, separation
from .motion import Spot
from .replay import replay
from .scene import DT, SPEED
from .spin import FINAL, FIRST, GRID, LAST, features
from .steering_fit import _check


def _basis():
    """Cubic splines tapered to zero at both ends of the command window."""
    ticks = np.arange(FIRST, LAST)
    spacing = 4.5
    x = np.abs((ticks[:, None] - np.arange(FIRST - 1, 205, spacing)) / spacing)
    weights = np.where(x < 1, 4 - 6 * x * x + 3 * x**3, np.clip(2 - x, 0, 1) ** 3) / 6
    weights *= _ramp((ticks - FIRST) / 6)[:, None] * _ramp((202 - ticks) / 16)[:, None]
    return _tensor(weights[:, weights.sum(0) > 0.08])


def _scale(model):
    scale = (
        _tensor(model.actuator_forcerange[:, 1])
        / _tensor(model.actuator_gainprm[:, 0])
        * 0.145
    )
    scale[:14] *= 0.078
    scale[[20, 21, 26, 27, 28]] *= 0.85
    return scale


def _norm(*tensors):
    flat = [v.reshape(len(v), -1) for v in tensors]
    return torch.linalg.vector_norm(torch.cat(flat, dim=1), dim=-1)


def _shots(parent, model, distances):
    starts, plans = [], []
    for d in distances:
        r = replay(
            model,
            Spot("spin", d, 0),
            parent,
            recovery=parent.recovery,
            steering=parent.steering,
            correction=parent.correction,
            bias_estimator=parent.bias_estimator,
        )
        starts.append(r.states[FIRST])
        plans.append(r.commands[FIRST:LAST])
    return _tensor(np.stack(starts)), _tensor(np.stack(plans))


class _Throws:
    def __init__(self, parent, sim, distances, scale, *, derated=False):
        m = sim.model
        self.sim = sim
        self.derated = derated
        self.distances = distances
        self.target = _tensor(np.column_stack((distances, np.zeros_like(distances))))
        self.start, self.plan = _shots(parent, m, distances)
        self.s0 = launch(sim, self.start, self.plan)
        self.contact = ContactMeasurements(m)
        self.arms = None
        self.steady = False
        self.hand = self.contact(self.s0)[..., 1]
        self.apex = crossing(release_state(self.s0))[1]
        self.kp = _tensor(m.actuator_gainprm[:, 0])
        self.kv = -_tensor(m.actuator_biasprm[:, 2])
        self.limit = _tensor(m.actuator_forcerange[:, 1])
        self.lower, self.upper = _tensor(m.jnt_range[1:30].copy().T)
        self.speeds = _tensor(SPEED)
        self.demand = self.effort(self.plan, self.s0).clamp_min(0.893)
        speed = self.s0[:, :, 49:78].abs() / self.speeds
        self.velocity = speed.clamp_min(0.901)
        ticks = np.arange(FIRST, LAST)
        self.loaded = _tensor(np.column_stack((ticks < 158, ticks < 183)))
        self.basis = _basis()
        self.scale = scale
        x = (distances - 2.6) / 0.6
        self.factor = _tensor(
            np.column_stack((np.ones_like(x), x * 0.60, (x**2 - 0.5) * 0.48))
        )

    def effort(self, u, s):
        """Penalize requested torque even if the native driver clamps it."""
        pd = (u - s[:, :-1, 7:36]) * self.kp - s[:, :-1, 49:78] * self.kv
        return pd.abs() / self.limit

    def action(self, p):
        coeff = torch.einsum("bx,xkj->bkj", self.factor, p)
        return (self.basis @ coeff) * self.scale

    def start_polish(self):
        self.arms = ArmPoses(self.sim.model, finger_axis=True)
        self.baseline = self.arms(self.s0)[:, :, 1, 5]
        self.soles = SoleGaps(self.sim.model)
        self.anchor_xy = self.soles.ankle_xy(self.s0[:, :1])

    def _turn(self, s, final, weight):
        """Control the whole hand frame, including rotation around a finger."""
        right = self.arms(s)[:, :, 1]
        wrist, palm, axis = right[:, :, (3, 4, 5, 9, 10, 11, 12, 13, 14)].split(
            3, dim=2
        )
        frame = torch.stack((axis, palm, torch.linalg.cross(axis, palm)), dim=-1)
        step = frame[:, 1:] @ frame[:, :-1].transpose(-1, -2)
        skew = (step - step.transpose(-1, -2)) * (0.5 / DT)
        omega = skew[:, :, (2, 0, 1), (1, 2, 0)]
        # Use the rotation chord for an everywhere finite derivative.
        # Compare the exact angles in audit_g1_spin after training.
        span = round(0.020 / DT)
        chord = (frame[:, span:] - frame[:, :-span]).flatten(2).norm(dim=2)
        turn = chord / round(0.020 * np.sqrt(2), 12)
        abrupt = omega.diff(dim=1).norm(dim=-1) / DT
        limit = 18.6
        speed = _norm(
            torch.relu(omega.norm(dim=-1) - limit) * 0.16,
            torch.relu(turn - (limit - 1.8)) * 0.245,
        )
        accel = _norm(torch.relu(abrupt - 1450) * 0.0011, abrupt * 0.00006)
        lateral = _norm(
            torch.relu(omega[:, :, 2].abs() - 14) * 0.079,
            torch.relu(palm[:, :, 1] - 0.36) * 0.85,
        )
        vertical = _norm(
            torch.relu(wrist.diff(dim=1).norm(dim=-1) - 0.01192) * 114,
            torch.relu((self.baseline - wrist[:, :, 2]).abs() - 0.021) * 11,
        )
        # All training throws are along +X. Penalize the ball's other
        # angular velocity components separately from the backspin target.
        q, rate = final[:, 39:43], final[:, -3:]
        twice = 2 * torch.linalg.cross(q[:, 1:], rate)
        world = rate + q[:, :1] * twice + torch.linalg.cross(q[:, 1:], twice)
        return [
            *(x * 0.88 * weight**0.5 for x in (speed, accel, lateral, vertical)),
            world[:, 0] * 0.90 * weight,
            world[:, 2] * 0.90 * weight,
        ]

    def residuals(self, u, refine):
        s = launch(self.sim, self.start, u)
        final = release_state(s)
        xy, z = crossing(final)
        spin = backspin(final, self.target)
        e = self.effort(u, s)
        v = s[:, :, 49:78].abs() / self.speeds
        margin = torch.minimum(u - self.lower, self.upper - u)
        feet, hand, gap, palm = self.contact(s).unbind(-1)
        clearance = separation(self.sim, s)
        delta = s - self.s0
        change = u - self.plan
        # Keep the guide hand unloading near tick 158, then the shooting
        # hand near 183. The gap changes sign across each boundary.
        ticks = [k - FIRST for k in (157, 158, 182, 183)]
        edges = gap[:, ticks, [0, 0, 1, 1]] * 1000
        signed = edges * _tensor([-1, 1, -1, 1])
        if not refine:
            return torch.stack(
                (
                    xy[:, 0] * 124,
                    xy[:, 1] * 124,
                    (z - self.apex) * 50,
                    spin - 21.5,
                    _norm(
                        torch.relu((gap + 0.00024) * self.loaded) * 650,
                        torch.relu(0.26 - palm) * self.loaded * 11,
                        torch.relu(self.hand.clamp_max(6) * 0.7 - hand) * 0.19,
                        torch.relu(22 - feet) * 0.17,
                        torch.relu(0.011 - clearance) * 81,
                    ),
                    _norm(
                        torch.relu(_tensor([0.36, 0.29, 0.63, 0.48]) - signed) * 1.18,
                        (self.hand - hand) * 0.007,
                    ),
                    _norm(
                        torch.relu(e - self.demand) * 22,
                        torch.relu(v - self.velocity) * 20,
                        torch.relu(0.053 - margin) * 26,
                    ),
                    _norm(
                        torch.relu(u.diff(dim=1).abs() - 0.084) * 44,
                        torch.relu(change.diff(n=2, dim=1).abs() - 0.009) * 25,
                        change * 0.25,
                    ),
                    _norm(
                        delta[:, -1, 22:36] * 8,
                        delta[:, -1, 64:78] * 0.13,
                        delta[:, -1, 43:49] * 3,
                        delta[:, -1, :7] * 27,
                        delta[:, :, 19:22] * 0.78,
                    ),
                ),
                dim=1,
            )
        weight = 0.68 if self.derated else 1.0
        polish = self.arms is not None
        if polish:
            aim = (84 if self.derated else 173) * weight
            edge = _tensor([0.38, 0.32, 0.59, 0.58])
            depth, grip, edge_scale = 0.00031, 8500, 3.45
        else:
            aim = (88 if self.derated else 144) * weight
            edge = _tensor([0.38, 0.32, 0.65, 0.64])
            depth, grip, edge_scale = 0.00023, 920, 2
        goal = (
            (21.69 if polish else 21.75)
            - _tensor(np.maximum(0, self.distances - 2.4)) * 0.5
            - 0.54 * self.derated
        )
        out = [
            xy[:, 0] * aim,
            xy[:, 1] * aim,
            (z - self.apex) * (102 if polish else 48) * weight,
            (spin - goal) * weight * (3.7 if polish else 1.4),
        ]
        touch = _norm(
            torch.relu(edge - signed) * edge_scale,
            torch.relu((gap + depth) * self.loaded) * grip,
            torch.relu(0.245 - palm) * self.loaded * 10,
            torch.relu(self.hand.clamp_max(6) * 0.64 - hand) * 0.18,
            torch.relu(24 - feet) * 0.17,
            torch.relu(0.010 - clearance) * 126,
            (self.hand - hand) * 0.006,
        )
        smooth = _norm(
            torch.relu(u.diff(dim=1).abs() - 0.082) * 34,
            torch.relu(change.diff(n=2, dim=1).abs() - 0.007) * 27,
            change * 0.25,
        )
        rejoin = _norm(
            delta[:, -1, 22:36] * 9,
            delta[:, -1, 64:78] * 0.15,
            delta[:, -1, 43:49] * 3.75,
            delta[:, -1, :7] * 27,
            delta[:, :, 19:22] * 1.20,
        )
        # Preserve a right-hand contact margin throughout the rapid lift.
        # This is a soft pad compression target, in millimetres.
        pad = (
            (
                torch.relu(0.138 - signed) * 19,
                torch.relu(1000 * gap[:, 136 - FIRST : 156 - FIRST, 1] + 1.03) * 5.5,
            )
            if polish
            else ()
        )
        travel = _norm(
            torch.relu(v - 0.889) * 39 if polish else torch.relu(v - 0.90) * 25,
            torch.relu(0.052 - margin) * 42,
            *pad,
            torch.relu(hand - 65) * 0.094,
        )
        out.extend(x * weight**0.5 for x in (touch, smooth, rejoin, travel))
        # Separate the shoulder, elbow/roll and distal wrist constraints
        # so a large peak at one drive cannot obscure the other gradients.
        bound = (
            (0.818 + 0.049 * self.derated) if polish else (0.836 + 0.031 * self.derated)
        )
        excess = torch.relu(e - bound) * 17 + torch.relu(e - 0.928) * 26
        out.extend(
            _norm(group) * weight**0.36 for group in excess.split((22, 3, 2, 2), dim=2)
        )
        if polish:
            out.extend(self._turn(s, final, weight))
        if self.steady:
            # The recovery pulse cannot undo slip before release. Also limit
            # forward drift at handoff. A low ankle shift alone can still
            # leave the robot rolling forward onto its toes during the hold.
            shift = (self.soles.ankle_xy(s) - self.anchor_xy).norm(dim=-1) * 1000
            heels = self.soles(s)[..., :2] * 1000
            forward = (s[:, -1, 0] - self.s0[:, -1, 0]) + 0.018 * (
                s[:, -1, 43] - self.s0[:, -1, 43]
            )
            out.append(_norm(torch.relu(shift - 0.90) * 0.15) * weight**0.5)
            out.append(_norm(torch.relu(heels - 2.96) * 0.28) * weight**0.5)
            out.append(_norm(torch.relu(forward)[:, None] * 273) * weight**0.5)
            excess_tilt = torch.relu(np.cos(np.deg2rad(3.6)) - _upright(s))
            out.extend(
                (
                    _norm(excess_tilt * 810) * weight**0.5,
                    _norm(torch.relu(48 - feet) * 0.08) * weight**0.5,
                    _norm(_lean(s) * 4.6) * weight**0.5,
                )
            )
        return torch.stack(out, dim=1)

    def linearize(self, p, refine):
        u = (self.plan + self.action(p)).requires_grad_()
        residual = self.residuals(u, refine)
        # Worlds are independent before multiplying by the distance basis.
        # One reverse pass per metric therefore supplies every world's row.
        rows = []
        for value in residual.sum(0).unbind():
            grad = torch.autograd.grad(value, u, retain_graph=True)[0]
            rows.append(self.basis.T @ (grad * self.scale))
        jac = torch.stack(rows, 1)[:, :, None] * self.factor[:, None, :, None, None]
        return jac.reshape(residual.numel(), p.numel()), residual.detach().flatten()

    def report(self, p):
        u = self.plan + self.action(p)
        s = launch(self.sim, self.start, u)
        last = release_state(s)
        xy, height = crossing(last)
        speed = s[:, :, 49:78].abs() / self.speeds
        return dict(
            distances_m=self.distances.tolist(),
            predicted_radial_cm=(xy.norm(dim=1) * 100).tolist(),
            apex_m=height.tolist(),
            backspin_rad_s=backspin(last, self.target).tolist(),
            max_effort_fraction=self.effort(u, s).max().item(),
            max_speed_fraction=speed.max().item(),
            max_tilt_deg=torch.rad2deg(torch.acos(_upright(s).clamp(-1, 1)))
            .max()
            .item(),
            min_sole_load_n=self.contact(s)[..., 0].min().item(),
        )


class _Stage:
    def __init__(self, *groups, refine):
        self.groups = groups
        self.refine = refine
        self.count = sum(len(o.plan) for o in groups)

    def loss(self, p):
        values = [
            g.residuals(g.plan + g.action(p), self.refine).flatten()
            for g in self.groups
        ]
        return torch.cat(values).square().sum()

    def __call__(self, p):
        return (self.loss(p) / self.count,)

    def solve(self, p, steps, log):
        gradient = _check(self, p)
        initial = self.loss(p).item()
        robust = self.refine
        damp, cap = (0.08, 0.25) if robust else (0.03, 0.7)
        rates = (
            (1.0, 0.50, 0.22, 0.099, 0.041, 0.016, 0.005)
            if robust
            else (1.0, 0.55, 0.25, 0.115, 0.045, 0.018)
        )
        rejected = 0
        for i in range(steps):
            systems = [g.linearize(p, robust) for g in self.groups]
            jac, res = (torch.cat(items) for items in zip(*systems, strict=True))
            if not torch.isfinite(jac).all() or not torch.isfinite(res).all():
                raise ArithmeticError("Nonfinite spin residual or Jacobian")
            gram = jac @ jac.T
            eye = torch.eye(len(gram), dtype=p.dtype)
            base = res.square().sum().item()
            accepted = 0
            for _ in range(3 if robust else 4):
                step = -(jac.T @ torch.linalg.solve(gram + damp * eye, res))
                step *= cap / max(cap, step.abs().max().item())
                for rate in rates:
                    q = p + rate * step.reshape_as(p)
                    try:
                        value = self.loss(q).item()
                    except UnsupportedContact:
                        rejected += 1
                        continue
                    if value < base:
                        p, accepted = q, rate
                        break
                if accepted:
                    break
                damp *= 12 if robust else 7
            if accepted and robust:
                predicted = (
                    1.0 - (res + jac @ (step * accepted)).square().sum().item() / base
                )
                ratio = (1.0 - value / base) / max(1e-10, predicted)
                if accepted > 0.48 and ratio > 0.45:
                    damp *= 0.7
                elif accepted < 0.2 or ratio < 0.28:
                    damp *= 1.42
                damp = max(0.00005, damp)
            elif accepted:
                damp = max(0.00003, damp * (0.7 if accepted >= 0.55 else 1.17))
            row = dict(
                stage="robust" if robust else "nominal",
                update=i + 1,
                loss=value if accepted else base,
                rate=accepted,
                damping=damp,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if not accepted or damp > (1e6 if robust else 1e8):
                break
        return p, dict(
            initial=initial,
            final=self.loss(p).item(),
            iterations=i + 1,
            rejected_contacts=rejected,
            gradient=gradient,
        )


class _Preconditioned:
    """Fit an increment in coordinates scaled by the contact Jacobian.

    The residual count is much smaller than the spline parameter count.
    Factor J J^T and apply the damped inverse square root in its row span.
    Unobserved directions retain unit scale.
    """

    def __init__(self, stage, anchor):
        self.basis = stage.groups[0].basis
        self.initial = torch.cat([group.start for group in stage.groups])
        self.stage = stage
        self.anchor = anchor
        jac = torch.cat([g.linearize(anchor, True)[0] for g in stage.groups])
        values, axes = torch.linalg.eigh(jac @ jac.T)
        self.rows = (axes.T @ jac) / values.clamp_min(1e-10).sqrt()[:, None]
        damping = 0.048
        self.attenuation = 1 - torch.sqrt(damping / (values.clamp_min(0) + damping))

    def decode(self, change):
        z = change.flatten()
        correction = self.rows.T @ (self.attenuation * (self.rows @ z))
        return self.anchor + (z - correction).view_as(change)

    def __call__(self, change):
        return self.stage(self.decode(change))


def _reserve(stage, anchor, best):
    """Keep finite difference probes away from contact branch switches."""
    with torch.no_grad():
        for weight in (0.0, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032):
            p = best.lerp(anchor, weight)
            sole = pad = float("inf")
            try:
                for g in stage.groups:
                    states = launch(g.sim, g.start, g.plan + g.action(p))
                    sole = min(sole, g.soles(states).abs().min().item())
                    pad = min(pad, g.contact(states)[..., 2].abs().min().item())
            except UnsupportedContact:
                continue
            if sole >= 1e-7 and pad >= 4e-5:
                return p, dict(
                    blend_to_start=weight,
                    min_abs_sole_gap_um=sole * 1e6,
                    min_abs_pad_gap_mm=pad * 1000,
                )
    raise ArithmeticError("No smooth release with stable contact derivatives")


def _polish(stage, start, steps, log, *, steady=False):
    """Refit the hand turn, refreshing the local metric between L-BFGS runs."""
    for group in stage.groups:
        if steady:
            group.steady = True
        else:
            group.start_polish()
    p = start
    initial = stage(p)[0].item()
    runs = []
    name = "upright" if steady else "polish"
    for i in range(2 if steady else 3):
        print(json.dumps(dict(stage=name, round=i + 1)), file=log, flush=True)
        objective = _Preconditioned(stage, p)
        delta, stats = _optimize(objective, torch.zeros_like(p), steps, log)
        # A small step back toward the original release lets the next
        # linearization move off a contact switch at a line-search endpoint.
        p = torch.lerp(objective.decode(delta), start, 0.00065 if steady else 0.0006)
        runs.append(stats)
    p, margins = _reserve(stage, start, p)
    return p, dict(
        initial=initial,
        final=stage(p)[0].item(),
        solves=runs,
        **margins,
    )


def optimize(parent, nominal, reduced, updates, log, *, polish=0, steady=0):
    if type(updates) is not int or updates < 2:
        raise ValueError("Backspin training needs both optimization stages")
    scale = _scale(nominal.model)
    base = _Throws(parent, nominal, np.linspace(2.0, 3.2, 7), scale)
    weak = _Throws(parent, reduced, np.linspace(2.0, 3.2, 5), scale, derated=True)
    initial = base.plan.new_zeros((3, base.basis.shape[1], 29))
    warm = min(79, max(1, round(updates * 79 / 182)))
    prior, first = _Stage(base, refine=False).solve(initial, warm, log)
    best, second = _Stage(base, weak, refine=True).solve(prior, updates - warm, log)
    stage = _Stage(base, weak, refine=True)
    extra = {}
    if polish:
        extra["before_polish"] = base.report(best)
        best, extra["hand_turn"] = _polish(stage, best, polish, log)
        if steady:
            extra["before_upright"] = base.report(best)
            best, extra["upright"] = _polish(stage, best, steady, log, steady=True)
    report = dict(
        nominal_stage=first,
        robust_stage=second,
        gradient=_check(stage, best),
        before=base.report(initial),
        after=base.report(best),
        derated=weak.report(best),
        **extra,
    )
    # The action is quadratic in distance. The encoder response is not.
    # Measure its nonlinear shape more densely than the seven fit distances.
    coeff = ((base.basis @ best) * scale).numpy()
    start, plan = _shots(parent, nominal.model, GRID)
    count = FINAL - FIRST
    before = launch(nominal, start, plan[:, :count])
    du = np.einsum("di,itj->dtj", features(GRID), coeff)
    path = launch(nominal, start, plan[:, :count] + _tensor(du[:, :count]))
    response = (path - before)[:, 1:, 7:36].numpy()
    return coeff, response, report
