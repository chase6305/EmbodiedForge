"""Learn a common fingertip preload for the early part of the overhead lift.

Before the second observation, friction and mass are uncertain. A single
smooth adjustment must keep both pads in contact across these variants.
The observation-dependent controls stay frozen during this stage.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .adjoint import LaunchAdjoint, UnsupportedContact
from .contacts import ContactMeasurements
from .launch import crossing, launch, release_state
from .motion import WINDOW
from .policy import prefix
from .scene import SPEED

FOLLOW = 18
VARIANTS = (
    # mass, friction, importance of targeting before sensor correction
    (0.605, 0.90, 1.25),
    (0.605, 0.75, 0.04),
    (0.630, 0.78, 0.06),
    (0.580, 0.84, 0.12),
    (0.605, 1.10, 0.06),
    (0.580, 0.75, 0.04),
    (0.630, 0.90, 0.16),
)


@dataclass
class _Group:
    simulator: LaunchAdjoint
    measure: ContactMeasurements
    initial: torch.Tensor
    commands: torch.Tensor
    targets: torch.Tensor
    weight: float


@torch.no_grad()
def prepare(policy, source, physics, threads):
    """Hold the reference and first-pass policy fixed across line searches."""
    groups = []
    for i, (mass, mu, weight) in enumerate(VARIANTS):
        sim = LaunchAdjoint.build(
            source,
            physics=physics,
            threads=threads,
            form="overhead",
            mass=mass,
            friction=mu,
        )
        policy.enable_support(sim.model)
        count = 8 if i else 16
        rng = np.random.default_rng(109 + i)
        targets = rng.uniform([2.0, -0.073], [3.2, 0.073], size=(count, 2))
        offsets = rng.uniform(-1, 1, (count, 3)) * [0.003, 0.002, 0.002]
        targets[:4, 0] = [2.0, 2.43, 2.78, 3.2]
        targets[:4, 1] = [0.06, -0.07, 0.0, -0.04]
        if i == 0:
            offsets[:5] = 0
            offsets[5:8] = 0.001 * np.array(
                [[3, -2, 1.65], [-3, 2, -1.5], [2.7, -1.6, -1.7]]
            )
        else:
            offsets[:3] = 0.001 * np.array(
                [[2.7, -1.5, 1.55], [-2.8, 1.8, -1.2], [0.1, 0, 0.1]]
            )
        start, ball = prefix(sim.model, offsets)
        target = torch.as_tensor(targets)
        obs = torch.cat((target, ball), dim=1)
        base = policy.reserve(policy.arm_targets(obs), obs, policy._grip(obs))
        tail = policy.reserve.follow[None, :FOLLOW].expand(count, -1, -1)
        commands = torch.cat((base, tail), dim=1)
        groups.append(
            _Group(sim, ContactMeasurements(sim.model), start, commands, target, weight)
        )
    return groups


def _contact_cost(measurements):
    foot, load, gap, _ = measurements.unbind(-1)
    cost = 5e-6 * (22 - foot).clamp_min(0).square().sum((1, 2))
    cost = cost + 2e-6 * (load[:, :, 0] - 29).clamp_min(0).square().sum(1)
    # Last ticks that require support are earlier than both intended
    # releases. A margin on signed gap gives a gradient across separation.
    for side, end in enumerate((55, 80)):
        force = (2.3 - load[:, :end, side]).clamp_min(0)
        distance = (gap[:, :end, side] + 0.00031).clamp_min(0)
        cost = cost + (
            0.011**2 * force.square().sum(1) + 115**2 * distance.square().sum(1)
        )
    return cost


def fit(policy, groups, updates):
    """Use the full contact adjoint and verify every accepted parameter block."""
    policy.requires_grad_(False)
    w = policy.support.requires_grad_(True)
    joint = torch.as_tensor(groups[0].simulator.model.jnt_range[1:30])
    speed = torch.as_tensor(SPEED)

    def objective():
        change = torch.nn.functional.pad(policy.support_change(), (0, 0, 0, FOLLOW))
        losses, stats = [], []
        for group in groups:
            u = group.commands + change[None]
            y = launch(group.simulator, group.initial, u)
            xy, h = crossing(release_state(y[:, : WINDOW + 1]))
            miss = (xy - group.targets).square().sum(1)
            demand = policy.reserve.demand(y, u).abs()
            rates = (y[:, :, 49:78] / speed).abs()
            gap = torch.minimum(u - joint[:, 0], joint[:, 1] - u)
            drive = (
                0.15 * (demand - 0.87).clamp_min(0).square().sum((1, 2))
                + 0.30 * (rates - 0.91).clamp_min(0).square().sum((1, 2))
                + 3.0 * (0.045 - gap).clamp_min(0).square().sum((1, 2))
            )
            observed = group.measure(y[:, :86])
            support = _contact_cost(observed)
            apex = 3.438 + 0.13 * (group.targets[:, 0] - 2.6)
            targeting = group.weight * (miss + 0.12 * (apex - h).square())
            losses.append((targeting + drive + support).mean())
            with torch.no_grad():
                stats.append(
                    torch.stack(
                        (miss.sqrt().mean(), demand.max(), rates.max(), support.mean())
                    )
                )
        smooth = w.square().mean() + 0.7 * w.diff(dim=0).square().mean()
        return torch.stack(losses).mean() + 0.058 * smooth, torch.stack(stats)

    optimizer = torch.optim.LBFGS(
        [w],
        lr=0.9,
        max_iter=8,
        history_size=36,
        line_search_fn="strong_wolfe",
        tolerance_grad=2e-10,
        tolerance_change=2e-12,
    )

    def closure():
        optimizer.zero_grad()
        loss, _ = objective()
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite support loss")
        loss.backward()
        return loss

    with torch.no_grad():
        best, stats = objective()
    for done in range(0, updates, 8):
        accepted = w.detach().clone()
        try:
            optimizer.step(closure)
            with torch.no_grad():
                value, trial = objective()
        except UnsupportedContact:
            value = best
        converged = (best - value).item() < 1e-10
        if value < best:
            best, stats = value, trial
        else:
            with torch.no_grad():
                w.copy_(accepted)
            converged = True
        yield {
            "stage": "fingertip-support",
            "updates": done + 8,
            "batch": sum(len(g.initial) for g in groups),
            "variants": len(groups),
            "follow_steps": FOLLOW,
            "converged": converged,
            "loss": best.item(),
            "predicted_nominal_mean_cm": 100 * stats[0, 0].item(),
            "peak_demand_fraction": stats[:, 1].max().item(),
            "peak_speed_fraction": stats[:, 2].max().item(),
            "contact_penalty": stats[:, 3].mean().item(),
        }
        if converged:
            break
