"""Damped Gauss–Newton updates for a right-handed overhead throw.

One shared policy controls all shots. Each column of the residual vector
requires one batched reverse sweep through the contact dynamics. The dual
least-squares system only has one row per residual per training shot.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .adjoint import UnsupportedContact
from .contacts import ContactMeasurements
from .launch import backspin, crossing, launch, release_state
from .motion import command_window, reference
from .scene import MULTI_FINGER, SPEED, shot_form


@dataclass(frozen=True)
class Stage:
    name: str
    parameter: str
    damping: float
    floor: float
    limit: float
    effort: float
    spin: float
    spin_weight: float
    min_cos: float
    trigger: float
    height_weight: float = 0.4
    support: bool = False
    max_step: float = 0.28
    deep_lift: float = 0.0


# First find the flight envelope. Then distribute motor effort over
# shorter pulses, leaving a reserve for grip and guide-hand adjustments.
_AIM = Stage("direction", "aim", 0.0006, 0.0006, 1, 0, 11.8, 0.004, 0, 0, 0.46)
_LOAD = Stage(
    "contact",
    "reserve.aim",
    0.008,
    0.002,
    0.84,
    0.21,
    13.2,
    0.003,
    0.31,
    0.45,
    max_step=0.15,
)
_SUPPORT = Stage(
    "support",
    "feedback",
    0.09,
    0.01,
    0.90,
    0.18,
    12.6,
    0.0022,
    0.23,
    1.4,
    support=True,
)
_BALANCE = Stage(
    "balance",
    "reserve.grip",
    0.06,
    0.001,
    0.895,
    0.24,
    12.0,
    0.0025,
    0.22,
    1.0,
    support=True,
    max_step=0.18,
)
_GRIP = Stage(
    "grip", "reserve.grip", 0.004, 0.001, 0.905, 0.185, 12.6, 0.0035, 0.22, 0.20, 0.43
)
_EXTEND = Stage(
    "grip-range",
    "reserve.grip",
    0.022,
    0.011,
    0.885,
    0.22,
    12.7,
    0.0034,
    0.26,
    0.34,
    0.414,
)


def _grips(count, span, fraction, lateral, extra=()):
    for i, distance in enumerate(np.linspace(2, 3.2, count)):
        for j, amount in enumerate((-1, -fraction, *extra, fraction, 1)):
            side = 0.0 if i in (1, count - 2) else (-1) ** (i + j) * lateral
            yield distance, side, amount * span


def _placements():
    # Opposing fore-aft, lateral and height offsets redistribute the load
    # across the fingers even when the apparent range is nearly unchanged.
    offsets_mm = (
        (3, -2, 1.7),
        (-3, 2, -1.7),
        (2.74, -1.8, -1.7),
        (-2.74, 1.8, 1.7),
        (2.2, -1, 1.5),
        (-2.2, 1, -1.5),
    )
    for i, x in enumerate(np.linspace(2, 3.2, 6)):
        sign = (-1) ** i
        for j, (dx, dy, dz) in enumerate(offsets_mm):
            y = (-0.064 if j in (2, 3) else 0.069) * sign if i not in (1, 4) else 0.0
            yield x, y, dx * 0.001, dy * 0.001, sign * dz * 0.001


def stabilization():
    yield _SUPPORT, list(_grips(6, 0.00435, 0.43, 0.065, extra=(0.70,))), 14
    yield _BALANCE, list(_placements()), 12


def stages(policy, schedule):
    targets = [(x, y, 0.0) for x in np.linspace(2, 3.2, 7) for y in (-0.08, 0, 0.08)]
    if schedule.aim:
        warm = min(5, schedule.aim) if policy.reserve is None else 0
        if warm:
            yield _AIM, targets, warm
        if schedule.aim > warm:
            yield _LOAD, targets, schedule.aim - warm
    if schedule.feedback:
        yield _GRIP, list(_grips(5, 0.00285, 0.45, 0.065)), schedule.feedback
    if schedule.robust:
        yield _EXTEND, list(_grips(6, 0.00425, 0.5, 0.069)), schedule.robust


class _Objective:
    def __init__(self, batch, stage):
        self.batch = batch
        self.stage = stage
        model = batch.simulator.model
        self.speed = torch.as_tensor(SPEED)
        self.bounds = torch.as_tensor(model.jnt_range[1:30])
        self.kp = torch.as_tensor(model.actuator_gainprm[:, 0])
        self.kv = -torch.as_tensor(model.actuator_biasprm[:, 2])
        self.limits = torch.as_tensor(model.actuator_forcerange[:, 1])
        _, base = reference(model)
        form = shot_form(model)
        self.cupped = form in MULTI_FINGER
        self.start, self.window = command_window(form)
        self.follow = 18 if stage.effort and not self.cupped else 0
        end = self.start + self.window
        self.tail = torch.as_tensor(base[end : end + self.follow])
        self.measure = (
            ContactMeasurements(model)
            if stage.effort and (not self.cupped or stage.support)
            else None
        )

    def _contact_error(self, states):
        # Penalize loss of support before the intended release. A small
        # positive gap still has a gradient when the actual load is zero.
        stage = self.stage
        # Include the entire rolling release in the multi-finger case.
        count = 271 - self.start if self.cupped else 98
        foot, force, gap, cosine = self.measure(states[:, :count]).unbind(dim=-1)
        angle = (stage.min_cos - cosine).clamp_min(0) * (gap.detach() < 0.0005)
        terms = [0.09 * angle.flatten(1)]
        load_weight, gap_weight, depth = (
            (0.017, 98.0, 0.00023) if stage.support else (0.012, 28.0, 0.0001)
        )
        ticks = (228, 261) if self.cupped else (153, 179)
        for side, tick in enumerate(ticks):
            end = tick - self.start
            terms.extend(
                (
                    load_weight * (stage.trigger - force[:, :end, side]).clamp_min(0),
                    gap_weight * (gap[:, :end, side] + depth).clamp_min(0),
                )
            )
        terms.append(0.001 * (force[:, :, 0] - 27).clamp_min(0))
        terms.append(0.002 * (22 - foot).clamp_min(0).flatten(1))
        return torch.linalg.vector_norm(torch.cat(terms, dim=1), dim=1)

    def __call__(self, policy):
        stage = self.stage
        batch = self.batch
        target = batch.inputs[:, :2]
        commands = policy(batch.inputs)
        tail = self.tail[None].expand(len(commands), -1, -1)
        controls = torch.cat((commands, tail), dim=1)
        states = launch(batch.simulator, batch.initial, controls)
        final = release_state(states[:, : self.window + 1])
        xy, height = crossing(final)
        spin = backspin(final, target)
        delta = xy - target
        apex = (3.438 if stage.effort else 3.437) + 0.13 * (target[:, 0] - 2.6)
        if self.cupped:
            apex = 3.46 + 0.123 * (target[:, 0] - 2.6)
            if stage.deep_lift:
                # Give long shots a steeper entry angle and more rim clearance.
                distance = ((target[:, 0] - 2.0) / 1.2).clamp_min(0)
                apex = apex + stage.deep_lift * distance.pow(1.5)
        q, v = states[:, :-1, 7:36], states[:, :-1, 49:78]
        demands = ((controls - q) * self.kp - self.kv * v).abs() / self.limits
        rates = v.abs() / self.speed
        norm = torch.linalg.vector_norm
        terms = [
            delta[:, 0],
            delta[:, 1] * (1 if stage.effort else 1.06),
            stage.height_weight * (height - apex),
            stage.spin_weight * (spin - stage.spin),
        ]
        if stage.effort:
            bounds = torch.minimum(
                controls - self.bounds[:, 0], self.bounds[:, 1] - controls
            )
            penalties = (
                stage.effort * (demands - stage.limit).clamp_min(0),
                0.35 * (rates - 0.908).clamp_min(0),
                2.0 * (0.04 - bounds).clamp_min(0),
            )
            terms.append(norm(torch.cat(penalties, dim=-1), dim=(1, 2)))
            if self.measure is not None:
                terms.append(self._contact_error(states))
        with torch.no_grad():
            miss = norm(delta, dim=1)
            stats = dict(
                predicted_mean_cm=100 * miss.mean().item(),
                predicted_worst_cm=100 * miss.max().item(),
                mean_apex_m=height.mean().item(),
                mean_backspin_rad_s=spin.mean().item(),
                peak_demand_fraction=demands.max().item(),
                peak_speed_fraction=rates.max().item(),
            )
        return torch.stack(terms, dim=1), commands, stats


def _jacobian(errors, commands, parameter):
    # The simulator has no cross-shot coupling. Keep the sample dimension
    # until after differentiating each row through the shared policy weights.
    rows = []
    samples = commands.unbind()
    for term in errors.unbind(dim=1):
        if not torch.any(term.detach()):
            # Inactive hinge penalties lie on the zero-gradient branch.
            rows.append(commands.new_zeros((len(commands), parameter.numel())))
            continue
        grad = torch.autograd.grad(term.sum(), commands, retain_graph=True)[0]
        rows.append(
            torch.stack(
                [
                    torch.autograd.grad(u, parameter, g, retain_graph=True)[0].flatten()
                    for u, g in zip(samples, grad, strict=True)
                ]
            )
        )
    return torch.stack(rows, dim=1).flatten(0, 1)


def _scaling(parameter, stage):
    if stage.parameter != "aim":
        return torch.ones_like(parameter).flatten()
    # Use smaller initial adjustments on the guide arm and small wrist motors.
    arm = parameter.new_tensor([1, 1, 1, 1.08, 1.25, 0.625, 0.625])
    return torch.cat((0.76 * arm, arm)).repeat(parameter.numel() // 14)


@torch.no_grad()
def _step(objective, policy, parameter, jac, residual, scale, damping):
    """Backtrack with new physical rollouts, reverting rejected contact changes."""
    stage = objective.stage
    gram = jac @ jac.T
    identity = torch.eye(len(gram), dtype=gram.dtype)
    old = parameter.clone()
    baseline = residual.square().sum()
    accepted = False
    trials = 0
    try:
        for _ in range(3):
            coeff = torch.linalg.solve(gram + damping * identity, residual.flatten())
            step = -(jac.T @ coeff) * scale
            peak = step.abs().max().item()
            cap = stage.max_step
            step = step.reshape_as(parameter) * (cap / max(cap, peak))
            rates = (
                (1.0, 0.56, 0.25, 0.10)
                if stage.effort
                else (0.96, 0.5, 0.23, 0.10, 0.04)
            )
            for rate in rates:
                parameter.copy_(old + rate * step)
                trials += 1
                try:
                    errors, _, stats = objective(policy)
                except UnsupportedContact:
                    continue
                loss = errors.square().sum()
                if loss < baseline:
                    if stage.effort:
                        damping = max(
                            damping * (0.7 if rate == 1 else 1.33), stage.floor
                        )
                    accepted = True
                    return damping, trials, rate * step.abs().max().item(), loss, stats
            damping *= 12
    finally:
        if not accepted:
            parameter.copy_(old)
    return damping, trials, 0.0, baseline, None


def fit(policy, batch, stage, updates):
    """Fit one block of the actor while keeping the remaining weights frozen."""
    if stage.parameter.startswith("reserve."):
        policy.refine_effort(batch.simulator.model)
    policy.requires_grad_(False)
    parameter = policy.get_parameter(stage.parameter)
    parameter.requires_grad_(True)
    scale = _scaling(parameter, stage)
    damping = stage.damping
    objective = _Objective(batch, stage)
    for i in range(updates):
        errors, commands, current = objective(policy)
        jac = _jacobian(errors, commands, parameter) * scale
        if not torch.isfinite(jac).all() or not torch.isfinite(errors).all():
            raise ArithmeticError("Non-finite overhead residual or derivative")
        residual = errors.detach()
        damping, trials, change, loss, stats = _step(
            objective, policy, parameter, jac, residual, scale, damping
        )
        converged = (
            change < 1e-8
            or (residual.square().sum() - loss).item() < len(residual) * 1e-11
        )
        yield {
            "stage": stage.name,
            "updates": i + int(change > 0),
            "batch": len(residual),
            "loss": loss.item() / len(residual),
            "converged": converged,
            "max_weight_change": change,
            "follow_steps": objective.follow,
            "trials": trials,
            "damping": damping,
            **(stats if stats is not None else current),
        }
        if converged:
            break
