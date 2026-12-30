"""Fit a short, gravity-driven G1 grasp with the implicit contact adjoint.

Measure pressure from the instant each hand touches the free ball. A
separate housing clearance term prevents the wrist from substituting for
fingertips. Only the ready pose and arm targets during the initial hold
are adjustable. Use prepare_g1_free_start.py to transfer an existing shot
to the selected, quantized motion and retrain its encoder feedback.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from embodiedforge.basketball import pickup
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.contacts import ContactMeasurements
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.launch import launch_with_acceleration
from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES, build_scene
from embodiedforge.runtime.artifacts import write_json

STEPS = 57
SAMPLES = 10
SEED = 14956
HEIGHT_MM = 8.0
OPEN_MM = 6.45
UPDATES = 130
# Retain the part of the fitted change that keeps continuous support
# under independent placement, motor lag and drive perturbations.
GAIN = 0.375


def _initial_pose(model, q):
    """Separate each hand along its closest contact normal to first order."""
    data = mj.MjData(model)
    data.qpos[:] = q
    mj.mj_fwdPosition(model, data)
    center = data.geom_xpos[model.geom("ball").id]
    shifts, planes = [], []
    for i, side in enumerate(SIDES):
        contacts = []
        for part in PATCHES:
            gid = model.geom(contact_name(side, part)).id
            line = data.geom_xmat[gid].reshape(3, 3)[:, 2]
            offset = data.geom_xpos[gid] - center
            half = (
                model.geom_size[gid, 1]
                if model.geom_type[gid] == mj.mjtGeom.mjGEOM_CAPSULE
                else 0.0
            )
            nearest = offset - np.clip(line @ offset, -half, half) * line
            contacts.append(
                (np.linalg.norm(nearest) - model.geom_size[gid, 0], nearest, gid)
            )
        _, direction, gid = min(contacts, key=lambda p: p[0])
        normal = direction / np.linalg.norm(direction)
        jac = np.empty((3, model.nv))
        mj.mj_jac(
            model,
            data,
            jac,
            None,
            center + BALL_RADIUS * normal,
            model.geom_bodyid[gid],
        )
        a = normal @ jac[:, 21 + i * 7 : 28 + i * 7]
        # A weighted minimum-norm displacement starts with more freedom
        # at the wrist. Further updates stay in its first-order null space.
        weights = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
        axis = normal @ (jac[:, 21 + i * 7 : 28 + i * 7] * weights)
        shifts.append(weights * (axis / (axis @ axis) * OPEN_MM) * 0.001)
        planes.append(torch.from_numpy(np.eye(7) - np.outer(a, a) / (a @ a)))
    return torch.from_numpy(np.concatenate(shifts)), torch.block_diag(*planes)


def _penalty(x):
    return x.relu().square().sum() / len(x)


class Grasp:
    def __init__(self, source=None, *, physics="mujoco", threads=1):
        self.sim = LaunchAdjoint.build(
            source, form="adaptive", inscribed=True, physics=physics, threads=threads
        )
        m = self.sim.model
        if pickup.program(m) is not None:
            raise ValueError(
                "Start from the fitted hand court before applying the new grasp"
            )
        self.contacts = ContactMeasurements(m, fingers=True)
        q, u = reference(m)
        self.command = torch.from_numpy(u[:STEPS])
        rng = np.random.default_rng(SEED)
        offsets = rng.uniform(-1, 1, (SAMPLES, 3)) * [3, 2, 2]
        offsets[:5] = [[0, 0, 0], [3, 2, -2], [-3, -2, -2], [2, 2, 2], [-2, -2, 2]]
        delay = torch.tensor([0, 10, 0, 5, 2, *rng.integers(0, 11, SAMPLES - 5)])
        self.ticks = (torch.arange(STEPS)[None] - delay[:, None]).clamp_min(0)
        x = np.tile(np.r_[q, np.zeros(m.nv)], (SAMPLES, 1))
        x[:, 36:39] += offsets * 0.001
        x[:, 38] += HEIGHT_MM * 0.001
        self.x = torch.from_numpy(x)
        self.seed, self.project = _initial_pose(m, q)
        self.upper = torch.from_numpy(m.jnt_range[16:30, 1])
        self.lower = torch.from_numpy(m.jnt_range[16:30, 0])
        self.ratios = torch.from_numpy(
            np.tile([0.55, 0.55, 0.65, 0.8, 1.0, 1.0, 1.0], 2)
        )
        self.pulses = torch.from_numpy(pickup.basis(STEPS, pickup.INTERVALS))

    def motion(self, weights):
        pose = self.seed + (weights[0] * 0.010) @ self.project
        delta = self.pulses @ weights[1:] * 0.009 * self.ratios
        return pose, delta

    def loss(self, weights):
        pose, delta = self.motion(weights)
        first = self.x.clone()
        first[:, 22:36] += pose
        desired = self.command.clone()
        desired[:, 15:] += delta
        u = desired[self.ticks]
        states, acc = launch_with_acceleration(self.sim, first, u)
        contact = self.contacts(states, acc)
        foot = contact.foot_n
        force = contact.hand_n
        gap = contact.tips_m.amin(dim=-1) * 1000
        guard = contact.housing_m * 1000
        travel = (states[:, :, 36:39] - self.x[:, None, 36:39]) * 1000
        drop = travel[:, :, 2]
        velocity = gap.diff(dim=1) / (1000 * DT)
        approach = torch.sigmoid((2.7 - gap[:, :-1]) * 3) * torch.sigmoid(
            gap[:, :-1] * 6
        )
        # Cost of the impact, its approach speed and continued support.
        cost = 0.10 * _penalty((force - 11) / 3) + 0.021 * _penalty(
            (force.diff(dim=1).abs() - 6) / 3
        )
        cost += 0.15 * _penalty((force.amax(dim=1) - 10) / 3)
        cost += 0.115 * _penalty((-velocity - 0.24) * approach / 0.14)
        cost += 0.04 * _penalty((-gap - 0.75) / 0.27)
        cost += 0.068 * _penalty((gap[:, 18:] + 0.18) / 0.55) + 0.12 * _penalty(
            (2.0 - force[:, 18:]) / 0.9
        )
        cost += 0.14 * _penalty((4.5 - guard) / 0.95) + 0.3 * _penalty(
            (4.9 - guard.amin(dim=1)) / 0.92
        )
        cost += 0.025 * _penalty((2.5 - force[:, 21:]) / 0.7)
        # Keep the ball centred and nearly still as the lift begins.
        cost += 0.01 * _penalty((drop.abs() - 9.0 - HEIGHT_MM * 0.25) / 2)
        cost += 0.15 * _penalty((drop[:, -1] + HEIGHT_MM + 2.45).abs() / 1.7)
        cost += 0.025 * _penalty((travel[:, :, :2].abs() - 2.45) / 1.15)
        cost += 0.12 * _penalty(states[:, -1, -6:-3].abs() / 0.06)
        cost += 0.06 * _penalty(states[:, -1, -3:].abs() / 0.65)
        cost += 0.08 * _penalty((28 - foot) / 4)
        q = states[:, :, 22:36]
        cost += 0.2 * _penalty((q - self.upper + 0.018) / 0.004) + 0.2 * _penalty(
            (self.lower + 0.018 - q) / 0.004
        )
        cost += 0.05 * _penalty((states[:, :, 64:78].abs() - 1.5) / 0.5)
        cost += 0.04 * _penalty((u[:, :, 15:] - q[:, :-1]).abs() / 0.07 - 0.8)
        cost += 0.055 * weights.square().sum()
        cost += 0.025 * _penalty(delta.diff(dim=0).abs() / 0.001)
        cost += 0.08 * _penalty(pose.abs()[None] / 0.018 - 1)
        return cost, dict(
            mean_peak_n=force.amax(dim=(1, 2)).mean().item(),
            max_peak_n=force.max().item(),
            min_tip_gap_mm=gap.min().item(),
            max_drop_mm=-drop.min().item(),
            min_guard_gap_mm=guard.min().item(),
            min_hold_n=force[:, 18:].min().item(),
        )

    def quantize(self, weights):
        pose, _ = self.motion(weights * GAIN)
        pulses = weights[1:] * GAIN * 0.009 * self.ratios
        return {
            "height_um": int(HEIGHT_MM * 1000),
            "arm_delta_urad": torch.round(pose * 1e6).long().tolist(),
            "fade_ticks": [list(row) for row in pickup.INTERVALS],
            "pulse_urad": torch.round(pulses * 1e6).long().tolist(),
        }


def derivative_check(problem, point):
    """Check a mixed direction through both the initial state and controls."""
    weights = point.detach().requires_grad_(True)
    rng = np.random.default_rng(45817)
    vec = torch.from_numpy(rng.normal(size=weights.shape))
    vec /= vec.norm()
    cost, _ = problem.loss(weights)
    (grad,) = torch.autograd.grad(cost, weights)
    analytic = (grad * vec).sum().item()
    with torch.no_grad():
        step = 1e-5
        high = problem.loss(point + step * vec)[0]
        low = problem.loss(point - step * vec)[0]
        central = ((high - low) / (2 * step)).item()
    return dict(
        analytic=analytic,
        central=central,
        step=step,
        absolute_error=abs(analytic - central),
        passed=bool(np.isclose(analytic, central, rtol=2e-4, atol=1e-6)),
    )


def fit(output, *, g1=None, threads=1, physics="mujoco"):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    problem = Grasp(g1, physics=physics, threads=threads)
    weights = torch.nn.Parameter(
        torch.zeros((1 + len(pickup.INTERVALS), 14), dtype=torch.float64)
    )
    check = derivative_check(problem, weights)
    print(check, flush=True)
    if not check["passed"]:
        raise ArithmeticError("Initial-state/command derivative check failed")
    optimizer = torch.optim.Adam([weights], lr=0.021)
    records = []
    best = None
    for i in range(UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = problem.loss(weights)
        value = loss.item()
        if not np.isfinite(value):
            raise ArithmeticError("Non-finite pickup objective")
        if best is None or value < best[0]:
            best = value, i, weights.detach().clone()
        row = dict(update=i, loss=value, **metrics)
        records.append(row)
        if i in (0, 7, UPDATES) or i % 25 == 0:
            print(row, flush=True)
        if i == UPDATES:
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([weights], 6, error_if_nonfinite=True)
        optimizer.param_groups[0]["lr"] = (
            0.019 * (0.5 + 0.5 * np.cos(i * np.pi / UPDATES)) + 0.002
        )
        optimizer.step()
    fitted = problem.quantize(best[2])
    reference_model = build_scene(g1, form="adaptive", free_start=True)
    result = dict(
        kind="g1-free-start-apg",
        mujoco=mj.__version__,
        physics=physics,
        dt=DT,
        horizon=STEPS,
        batch=SAMPLES,
        seed=SEED,
        initial_opening_mm=OPEN_MM,
        height_offset_mm=HEIGHT_MM,
        gradient=check,
        selected_update=best[1],
        gain=GAIN,
        weights=best[2].tolist(),
        motion=fitted,
        matches_preset=fitted == pickup.program(reference_model),
        history=records,
    )
    write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    parser.add_argument("--threads", type=int, default=1)
    torch.set_num_threads(1)
    report = fit(**vars(parser.parse_args()))
    print({key: report[key] for key in ("selected_update", "matches_preset")})
