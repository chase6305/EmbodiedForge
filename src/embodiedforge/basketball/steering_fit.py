"""Fit small load and aim predictors, then learn their motion with contact APG.

Measurements are fixed before each adjustable control window. The coefficients
of the motion pulses are optimized by differentiating the actual 72 or 52
steps left in the throw, including arm dynamics and the compliant ball pads.
The court, original actor, observers and lift graphs remain frozen.
"""

import json
from dataclasses import dataclass

import numpy as np
import torch

from .adjoint import LaunchAdjoint
from .launch import backspin, crossing, launch, release_state
from .pulses import _pulses as _pulses
from .scene import SPEED
from .steering import END, GUARDED, LOAD_FACTORS, LOAD_STEP
from .steering_graph import Predictor, aim_factors, load_factors
from .steering_samples import (
    DERATED,
    NOMINAL,
    _measure,
    _simulate,
)

THRESHOLD = 0.851


def _rows(batches, field):
    return np.concatenate([getattr(batch, field) for batch in batches])


def _whiten(x, floor=1.2e-5):
    mean = x.mean(0)
    delta = x - mean
    cov = delta.T @ delta / len(x)
    scale = np.maximum(np.sqrt(np.diag(cov)), floor)
    _, vec = np.linalg.eigh(cov / np.outer(scale, scale))
    columns = vec[:, ::-1] / scale[:, None]
    # Regularize before rotating. Some commanded joints are exactly constant.
    gram = columns.T @ (cov + floor**2 * np.eye(len(scale))) @ columns
    return mean, np.linalg.solve(np.linalg.cholesky(gram), columns.T).T


def _compressed_projection(x, error, *, rank, floor, linear, quadratic, batch):
    """Fit two aiming residuals and fold the full whitening matrix into the output.

    Runtime needs only two affine outputs and the leading directions used
    by the quadratic terms. Accumulate normal equations in bounded batches.
    """
    mean, basis = _whiten(x, floor=floor)
    i, j = np.triu_indices(rank)
    width = 1 + x.shape[1]
    penalty = np.full(width + len(i), quadratic)
    penalty[:width] = linear
    gram = len(x) * np.diag(penalty)
    rhs = np.zeros((len(gram), 2))
    for k in range(0, len(x), batch):
        section = slice(k, k + batch)
        a = (x[section] - mean) @ basis
        z = a[:, :rank].clip(-4, 4)
        design = np.column_stack((np.ones(len(a)), a, z[:, i] * z[:, j]))
        gram += design.T @ design
        rhs += design.T @ error[section]
    w = np.linalg.solve(gram, rhs)
    gain = np.column_stack((basis @ w[1:width], basis[:, :rank]))
    offset = -mean @ gain
    offset[:2] += w[0]
    return np.vstack((offset, gain)), w[width:]


def _regress(batches, stage):
    """Use quadratic products only on the leading correlated components."""
    # Rank, sensor noise floor, quadratic and linear ridge, robust cutoff (m).
    rank, floor, quadratic, linear, cutoff = {
        "load": (32, 1.2e-5, 0.020, 0.0005, None),
        "aim": (58, 1.2e-5, 0.018, 0.0004, 0.05),
        "noisy_aim": (48, 3.5e-5, 0.035, 0.001, 0.12),
        "final": (61, 1e-5, 0.018, 0.00035, 0.04),
        "noisy_final": (61, 3e-5, 0.035, 0.001, 0.09),
    }[stage]
    aim = cutoff is not None
    x = _rows(batches, "x")
    y = _rows(batches, "error" if aim else "loads")
    mean, basis = _whiten(x, floor)
    z = ((x - mean) @ basis).clip(-6, 6)
    a, b = np.triu_indices(rank)
    phi = np.column_stack((np.ones(len(x)), z, z[:, a] * z[:, b]))
    penalty = np.full(phi.shape[1], quadratic)
    penalty[: x.shape[1] + 1] = linear
    prior = np.ones(len(x))
    if aim:
        sigma = _rows(batches, "sigma")
        prior[sigma == 0] = 2
        prior[sigma > 0.24] = 0.6
    weight = prior
    for _ in range(3 if aim else 1):
        # Accumulate the normal equations without another full feature matrix.
        gram = np.diag(penalty) * weight.sum()
        rhs = np.zeros((phi.shape[1], y.shape[1]))
        for start in range(0, len(x), 2048):
            group = slice(start, start + 2048)
            left = phi[group].T * weight[group]
            gram += left @ phi[group]
            rhs += left @ y[group]
        coef = np.linalg.solve(gram, rhs)
        if aim:
            residual = np.linalg.norm(y - phi @ coef, axis=1)
            weight = prior * np.minimum(1, cutoff / np.maximum(0.001, residual))
    return Predictor(mean, basis, coef, rank)


def _sensitivities(simulators, anchors, *, samples=48):
    """Differentiate range, lateral aim, apex and backspin at real releases."""
    rng = np.random.default_rng(162345)
    derivatives, poses = [], []
    for params, sim in simulators.items():
        batches = [batch for batch in anchors if batch.params == params]
        indices = np.flatnonzero(
            (_rows(batches, "peak") < 0.995)
            & (np.linalg.norm(_rows(batches, "error"), axis=1) < 0.12)
        )
        ids = rng.choice(indices, size=samples, replace=False)
        xy = torch.from_numpy(_rows(batches, "x")[ids, :2])
        controls = torch.from_numpy(_rows(batches, "commands")[ids]).requires_grad_()
        state = torch.from_numpy(_rows(batches, "state")[ids])
        last = release_state(launch(sim, state, controls))
        point, height = crossing(last)
        features = (point[:, 0], point[:, 1], height, backspin(last, xy))
        gradients = []
        for i, value in enumerate(features):
            derivative = torch.autograd.grad(value.sum(), controls, retain_graph=i < 3)
            gradients.append(derivative[0][:, :, 14:].numpy())
        derivatives.append(np.stack(gradients, axis=1))
        poses.append(xy.numpy())
    return np.vstack(derivatives), np.vstack(poses)


def _directions(jacobian, pose):
    """Initialize a smooth inverse response. Leave the wrists torque headroom."""
    pulses = _pulses(jacobian.shape[2], np.linspace(2.5, 18.5, 4), 6.75, fade_in=3)
    scale = np.array(
        [
            0.012,
            0.066,
            0.08,
            0.09,
            0.085,
            0.08,
            0.10,
            0.10,
            0.085,
            0.08,
            0.09,
            0.083,
            0.08,
            0.10,
            0.10,
        ]
    )
    scale[[6, 7, 13, 14]] *= 0.14
    slopes = np.einsum("nktj,tc,j->nkcj", jacobian, pulses, scale).reshape(
        len(pose), 4, -1
    )
    slopes[:, 2] *= 0.12
    slopes[:, 3] *= 0.015
    d = (pose[:, 0] - 2.6) / 0.6
    features = np.column_stack((np.ones(len(d)), d, d * d - 1 / 3, pose[:, 1] / 0.075))
    matrix = np.einsum("bij,bk->bikj", slopes, features).reshape(len(pose), 4, -1)
    design = matrix.reshape(4 * len(pose), -1)
    gram = design.T @ design + np.eye(design.shape[1]) * len(pose) * 0.00045
    coef = np.linalg.solve(gram, matrix.sum(0).T[:, :2])
    out = np.einsum("tc,kcm,m->ktm", pulses, coef.T.reshape(8, 4, -1), scale)
    return np.pad(out, ((0, 4), (0, 0), (14, 0)))


def _load_ids(batches, prediction, seed, count=96):
    """Include sustained wrist strain and examples from every loaded motor."""
    rng = np.random.default_rng(seed)
    loads = _rows(batches, "loads")
    peak = _rows(batches, "peak")
    valid = (
        (peak < 1.29)
        & (_rows(batches, "speed") < 0.96)
        & (np.abs(_rows(batches, "offset")) <= 0.00360)
        & (np.linalg.norm(_rows(batches, "error"), axis=1) < 0.35)
    )
    chosen = []
    for j, values in enumerate(prediction.T):
        pool = np.flatnonzero(valid & (values > 0.90))
        if pool.size:
            chosen.extend(
                (
                    pool[np.argmax(loads[pool, j])],
                    rng.choice(pool),
                    pool[np.argmax(values[pool])],
                )
            )
    indices = np.flatnonzero(valid)
    wrist = prediction[:, -5:]
    for score in (
        wrist.mean(1),
        loads[:, -5:].mean(1),
        wrist[:, :3].mean(1),
        wrist[:, 2:].mean(1),
        wrist[:, 1:4].mean(1),
        np.minimum(wrist[:, 0], wrist[:, -1]),
    ):
        chosen.extend(indices[np.argsort(score[indices])[-7:]])
    chosen = list(dict.fromkeys(chosen))[:count]
    active = np.flatnonzero(valid & (prediction.max(1) > THRESHOLD + 0.005))
    pool = np.setdiff1d(active, chosen)
    if len(chosen) < count:
        weight = 0.004 + np.maximum(peak[pool] - 0.91, 0)
        chosen.extend(
            rng.choice(
                pool, count - len(chosen), p=weight / weight.sum(), replace=False
            )
        )
    return np.asarray(chosen)


def _aim_ids(sim, batches, estimate, initial, rng, count=78):
    """Probe the linear inverse with real motor clamps before refining it."""
    import mujoco as mj

    model = sim.model
    pool = [mj.MjData(model) for _ in range(sim.threads)]
    demands = []
    start = 0
    for batch in batches:
        error = np.clip(estimate[start : start + len(batch.x)], -0.095, 0.095)
        d = (batch.x[:, 0] - 2.6) / 0.6
        basis = np.column_stack(
            (np.ones(len(d)), d, d * d - 1 / 3, batch.x[:, 1] / 0.075)
        )
        factors = (-error[:, :, None] * basis[:, None]).reshape(len(d), 8)
        delta = factors @ initial[:8].reshape(8, -1)
        commands = batch.commands + delta.reshape(batch.commands.shape)
        path = _simulate(model, pool, batch.state, commands)
        _, peak, _, _ = _measure(model, batch.state, commands, path, batch.x[:, :2])
        demands.append(peak)
        start += len(d)
    demand = np.concatenate(demands)
    ids = np.flatnonzero(
        (_rows(batches, "peak") <= 1.08)
        & (demand <= 1.24)
        & (_rows(batches, "speed") < 0.95)
    )
    ids = ids[np.argsort(demand[ids])]
    rest, high = ids[: -count // 2], ids[-count // 2 :]
    weight = np.linalg.norm(estimate[rest], axis=1) + 0.02
    return np.r_[
        high,
        rng.choice(rest, count - len(high), replace=False, p=weight / weight.sum()),
    ]


@dataclass
class _Group:
    simulator: LaunchAdjoint
    state: torch.Tensor
    controls: torch.Tensor
    factors: torch.Tensor
    aim: torch.Tensor
    target: torch.Tensor


def _groups(simulators, anchors, predictor, initial=None):
    groups = []
    rng = np.random.default_rng(87524)
    settings = (NOMINAL, DERATED) if initial is not None else (DERATED, NOMINAL)
    for i, params in enumerate(settings):
        sim = simulators[params]
        batches = [b for b in anchors if b.params == params]
        x = torch.from_numpy(_rows(batches, "x"))
        estimate = predictor(x)
        if initial is None:
            ids = _load_ids(batches, estimate.numpy(), 32511 + i)
            factors = load_factors(estimate[ids], THRESHOLD)
            excess = np.clip((_rows(batches, "peak")[ids] - 1) * 11, 0, 0.78)
            shift = -torch.from_numpy(_rows(batches, "error")[ids] * excess[:, None])
        else:
            ids = _aim_ids(sim, batches, estimate.numpy(), initial, rng)
            factors = aim_factors(x[ids], estimate[ids])
            shift = factors[:, [0, 4]]
        target = x[ids, :2]
        desired = target + torch.from_numpy(_rows(batches, "error")[ids]) + shift
        groups.append(
            _Group(
                sim,
                torch.from_numpy(_rows(batches, "state")[ids]),
                torch.from_numpy(_rows(batches, "commands")[ids]),
                factors,
                desired,
                target,
            )
        )
    return groups


def _loss(groups, directions, model, stage, *, range_pulse=False):
    # Demand is measured before clamping. Use a common derated budget for both
    # courts, even when the nominal motors would have supplied more torque.
    # Reserve more torque on high-noise samples. Each row gives a demand
    # target, weight, rate target, weight, joint margin, weight, apex, weight.
    tracking = stage.startswith("track")
    late = stage == GUARDED.stages[-1]
    profile = "release" if late else ("tracking" if tracking else stage)
    if range_pulse:
        profile = "long-range"
    (
        demand,
        effort_cost,
        rate_target,
        speed_cost,
        margin,
        joint_cost,
        height,
        height_cost,
    ) = {
        "load": (0.909, 0.14, 0.916, 0.25, 0.08, 0.8, 3.37, 0.3),
        "aim": (0.931, 0.38, 0.921, 0.30, 0.07, 2.0, 3.36, 0.15),
        "tracking": (0.887, 1.65, 0.888, 1.6, 0.075, 3.5, 3.36, 0.20),
        "release": (0.905, 0.90, 0.895, 0.45, 0.047, 1.4, 3.32, 0.005),
        "long-range": (0.871, 3.50, 0.895, 0.45, 0.047, 1.4, 3.46, 4.0),
    }.get(profile, (0.914, 0.70, 0.913, 0.80, 0.072, 3.0, 3.36, 0.20))
    limit = torch.from_numpy(model.actuator_forcerange[:, 1])
    bounds = torch.from_numpy(model.jnt_range[1:30])
    rate = torch.from_numpy(SPEED)
    costs, peaks = [], []
    for group in groups:
        m = group.simulator.model
        kp = torch.from_numpy(m.actuator_gainprm[:, 0])
        kv = -torch.from_numpy(m.actuator_biasprm[:, 2])
        delta = group.factors @ directions.flatten(1)
        commands = group.controls + delta.reshape_as(group.controls)
        path = launch(group.simulator, group.state, commands)
        last = release_state(path)
        point, apex = crossing(last)
        error = (point - group.aim).square().sum(1)
        if stage == "load":
            error = 0.96 * error + 0.04 * (point - group.target).square().sum(1)
        requested = kp * (commands - path[:, :-1, 7:36]) - kv * path[:, :-1, 49:78]
        ratio = requested.abs() / (limit * 0.95)
        excess = (ratio - demand).clamp_min(0)
        if stage in ("load", "aim"):
            excess = excess * 0.95
        over = excess.square().sum((1, 2))
        over += (1.6 if stage == "load" else 1) * excess.amax((1, 2)).square()
        speed = (path[:, :, 49:78] / rate).abs()
        gap = torch.minimum(commands - bounds[:, 0], bounds[:, 1] - commands)
        cost = error + effort_cost * over
        cost += speed_cost * (speed - rate_target).clamp_min(0).square().sum((1, 2))
        cost += joint_cost * (margin - gap).clamp_min(0).square().sum((1, 2))
        cost += height_cost * (height - apex).clamp_min(0).square()
        if tracking:
            # Keep the late wrist correction modest, preserve backspin and
            # allow a little more clearance for the shallowest long shots.
            spin = backspin(last, group.target)
            target = 3.42 + 0.14 * (group.target[:, 0] - 2.6)
            if late:
                # Only a few loaded samples remain. Discourage a jump at
                # the first corrected command and abrupt subsequent changes.
                pulse = delta.reshape_as(commands)
                step = (pulse.diff(dim=1).abs() - 0.030).clamp_min(0)
                start = (pulse[:, 0].abs() - 0.042).clamp_min(0)
                cost += 0.060 * step.square().sum((1, 2)) + 0.040 * start.square().sum(
                    1
                )
                cost += 0.000025 * (2 - spin).clamp_min(0).square()
                cost += 0.000014 * (spin - 17).clamp_min(0).square()
                cost += 0.004 * (target - apex).clamp_min(0).square()
                cost += 0.08 * (delta.abs() - 0.082).clamp_min(0).square().sum(1)
            else:
                cost += 0.0002 * (3 - spin).clamp_min(0).square()
                cost += 0.00015 * (spin - 17).clamp_min(0).square()
                cost += 0.12 * (target - apex).clamp_min(0).square()
                cost += 0.26 * (delta.abs() - 0.098).clamp_min(0).square().sum(1)
        elif stage not in ("load", "aim"):
            cost += 0.2 * (delta.abs() - 0.115).clamp_min(0).square().sum(1)
        costs.append(cost.mean())
        peaks.append(float(ratio.detach().max()))
    return torch.stack(costs).mean(), max(peaks)


def _check(objective, weights):
    """Compare an adjoint with actual perturbed throws before optimizing."""
    p = weights.detach().requires_grad_()
    grad = torch.autograd.grad(objective(p)[0], p)[0]
    direction = grad / grad.norm()
    actual = float((grad * direction).sum())
    step = 1e-6
    with torch.no_grad():
        high = objective(p + step * direction)[0].item()
        low = objective(p - step * direction)[0].item()
    numeric = (high - low) / (2 * step)
    relative = abs(numeric - actual) / max(1e-8, abs(numeric), abs(actual))
    if not np.isfinite(relative) or relative > 1e-3:
        raise ArithmeticError(f"Steering gradient differs by {relative:g}")
    return dict(analytic=actual, central=numeric, step=step, relative_error=relative)


def _fit(
    groups,
    nominal,
    log,
    updates,
    *,
    initial=None,
    stage=None,
    trim=False,
    range_pulse=False,
):
    aim = initial is not None
    stage = stage or ("aim" if aim else "load")
    late = stage == GUARDED.stages[-1]
    if late:
        length = initial.shape[1]
        pulses = _pulses(length, np.arange(0, length - 4, 3), 4.3, fade_out=5)
    elif aim:
        length = initial.shape[1]
        pulses = _pulses(
            length, np.arange(3, length - 3, 5), 7.3, fade_in=3, fade_out=5
        )
    else:
        pulses = _pulses(END - LOAD_STEP, np.arange(0, 67, 5), 7.5, fade_out=7)
        initial = np.zeros((LOAD_FACTORS, END - LOAD_STEP, 29))
    kernel, offset = torch.from_numpy(pulses), torch.from_numpy(initial)
    scale = (nominal.actuator_forcerange[:, 1] / nominal.actuator_gainprm[:, 0])[14:]
    scale[0] *= 0.12 if aim else 0.11
    if trim:
        # At the last off-axis update the wrist roll can already be at
        # its travel limit. Preserve it and avoid re-extending the guide.
        scale[:8] *= 0.27
        scale[12] = 0
        scale[14] *= 0.55
    scale = torch.from_numpy(scale)
    weights = torch.zeros(
        (len(offset), pulses.shape[1], 15), dtype=torch.float64, requires_grad=True
    )

    def directions(p):
        return offset + torch.nn.functional.pad((kernel @ p) * scale, (14, 0))

    def objective(p):
        loss, peak = _loss(
            groups, directions(p), nominal, stage, range_pulse=range_pulse
        )
        prior = p.square().mean() + (1 if aim else 0.5) * p.diff(dim=1).square().mean()
        return loss + (0.005 if late else 0.003 if aim else 0.0018) * prior, peak

    probe = _check(objective, weights)
    optimizer = torch.optim.LBFGS(
        [weights],
        lr=0.86 if aim else 0.85,
        max_iter=updates,
        line_search_fn="strong_wolfe",
        history_size=65 if aim else 55,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
    )
    best = float("inf")
    result = None
    evaluations = 0

    def closure():
        nonlocal best, result, evaluations
        optimizer.zero_grad()
        loss, peak = objective(weights)
        loss.backward()
        value = loss.item()
        if value < best:
            best = value
            result = directions(weights.detach()).numpy()
        evaluations += 1
        print(
            json.dumps(
                dict(
                    stage=stage,
                    evaluation=evaluations,
                    loss=value,
                    best=best,
                    peak_derated=peak,
                ),
                allow_nan=False,
            ),
            file=log,
            flush=True,
        )
        return loss

    first = float(optimizer.step(closure).detach())
    return result, dict(
        gradient=probe,
        initial_loss=first,
        final_loss=best,
        evaluations=evaluations,
        trajectories=sum(len(group.controls) for group in groups),
        horizon=offset.shape[1],
    )
