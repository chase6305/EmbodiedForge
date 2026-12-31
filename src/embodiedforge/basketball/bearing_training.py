"""Fit the stationary off-axis shot on a frozen v4 G1 controller.

Fit the early load correction on native throws. Precompute tracked launches
with this correction, then differentiate the remaining contact dynamics
to learn a change in the free crossing. Regress the resulting encoder
response for the last feedback decision. The subsequent closed-loop audit
uses fresh measurements and the physical hoop, including missed shots.
"""

import json
from dataclasses import replace

import numpy as np
import torch

from ..runtime.artifacts import write_json
from ..runtime.hashing import file_sha256
from .adjoint import UnsupportedContact
from .bearing import (
    BASE_DEG,
    FEATURES,
    LAST,
    LENGTH,
    MAX_DEG,
    START,
    Bearing,
    split_target,
)
from .deploy import _sha, _steering_files
from .effort_training import _EffortFit
from .launch import backspin, crossing, launch, release_state
from .motion import Spot
from .replay import replay
from .scene import SPEED
from .steering import END, Adjustment, contract
from .steering_fit import _check, _pulses
from .steering_graph import _convert
from .steering_samples import (
    DERATED,
    NOMINAL,
    _apply,
    _demand,
    _filters,
    _observe,
    _simulate,
)

TAIL = 12


def _early(parent, nominal, threads, seed, log):
    """Predict the loads of commands 134..149 before the first one is due."""
    fit = _EffortFit(0)
    rng = np.random.default_rng(seed)
    filters = _filters(parent, coarse=True, grip=parent.encoders.grip)
    for i in range(144):
        params = DERATED if i % 5 else NOMINAL
        m, pool, _, _, x, state, commands, _ = _observe(
            parent,
            filters,
            params,
            int(rng.integers(11)),
            rng.uniform(0.95, 1.25),
            128,
            rng,
            threads,
            ticks=LAST,
            coarse=True,
            edges=i % 4 != 0,
            jitter_levels=(
                0.08,
                0.1,
                0.2,
                0.4,
                0.55,
                0.65,
                0.8,
                0.8,
                0.8,
                0.8,
                0.9,
                1.0,
                1.1,
            ),
        )
        delta, load = zip(*(parent.steering.load(row) for row in x), strict=True)
        _apply(m, commands, np.stack(delta))
        history = np.column_stack((x, np.stack(load)))
        policy = parent.steering.tracking[0]
        delta, shift = zip(*(policy(row) for row in history), strict=True)
        scale = _apply(m, commands, np.stack(delta))
        applied = np.stack(shift) * scale[:, None]
        early = commands[:, :16]
        path = _simulate(m, pool, state, early)
        before = np.concatenate((state[:, None], path[:, :-1]), axis=1)
        effort = _demand(m, before, early)[:, :, 15:] * (params[4] / DERATED[4])
        fit.add(history, applied, effort)
        if i % 16 == 15:
            print(
                json.dumps({"stage": "effort130", "samples": fit.count}),
                file=log,
                flush=True,
            )
    module = fit.finish(nominal)
    graph, checks = _convert(module, np.concatenate(fit.probes), stage="effort130")
    return graph, checks, fit.record()


def _shots(parent, steering, sim, params, seed, count):
    """Hold the selected feedback commands fixed for the APG window.

    The final predictor receives the nominal measurements here. Its
    response compensation is fitted separately after the APG iterations.
    """
    rng = np.random.default_rng(seed)
    states, plans, targets, offsets, features = [], [], [], [], []
    for i in range(count):
        if i < 10:
            distance, angle = 2 + (i // 2) * 0.3, MAX_DEG - 0.1
            jitter, delay = 0.0, 0 if params == NOMINAL else 10
            grip = (0.0, 0.0, 0.0)
        else:
            distance = rng.uniform(2, 3.2)
            angle = rng.uniform(BASE_DEG + 0.2, MAX_DEG)
            jitter = rng.choice([0.0001, 0.00015, 0.0008, 0.0008])
            delay = int(rng.choice([0, 5, 10]))
            grip = rng.uniform(-1, 1, 3) * [0.0035, 0.002, 0.002]
        angle *= 1 if i % 2 else -1
        # The shooter faces world +X. Only the requested aim is off axis.
        spot = Spot("bearing", distance, angle, angle)
        proxy, factors, _ = split_target(spot.target)
        shot = replay(
            sim.model,
            spot,
            parent,
            offset=grip,
            delay=delay,
            noise_seed=seed + i,
            encoder_sigma=jitter,
            camera_sigma=2 * jitter,
            correction=parent.correction,
            bias_estimator=parent.bias_estimator,
            steering=steering,
            recovery=parent.recovery,
        )
        # Scorer commands have already traversed the simulated motor queue.
        first, stop = START + delay, END + delay + TAIL
        states.append(shot.states[first : stop + 1])
        plans.append(shot.commands[first:stop])
        targets.append(spot.target)
        offsets.append(spot.target - proxy)
        features.append(factors)
    return tuple(
        torch.from_numpy(np.stack(rows))
        for rows in (states, plans, targets, offsets, features)
    )


class _Window:
    def __init__(self, sim, inputs):
        self.sim = sim
        self.nominal, self.plan, self.target, shift, self.factors = inputs
        self.initial = self.nominal[:, 0]
        model = sim.model
        self.kp = torch.from_numpy(model.actuator_gainprm[:, 0])
        self.kv = -torch.from_numpy(model.actuator_biasprm[:, 2])
        self.limit = torch.from_numpy(model.actuator_forcerange[:, 1])
        self.bounds = torch.from_numpy(model.jnt_range[1:30])
        self.demand = self._effort(self.plan, self.nominal).abs()
        last = release_state(self.nominal)
        crossing_xy, self.height = crossing(last)
        self.goal = crossing_xy + shift
        self.spin = backspin(last, self.target)

    def _effort(self, commands, path):
        q, v = path[:, :-1, 7:36], path[:, :-1, 49:78]
        return (self.kp * (commands - q) - self.kv * v) / self.limit

    def change(self, directions):
        flat = self.factors @ directions.flatten(1)
        return flat.reshape(len(self.plan), LENGTH, 29)

    def loss(self, directions):
        delta = torch.nn.functional.pad(self.change(directions), (0, 0, 0, TAIL))
        commands = self.plan + delta
        path = launch(self.sim, self.initial, commands)
        last = release_state(path)
        xy, height = crossing(last)
        effort = self._effort(commands, path)
        speed = path[:, :-1, 49:78] / torch.from_numpy(SPEED)
        margin = torch.minimum(
            commands - self.bounds[:, 0], self.bounds[:, 1] - commands
        )

        def excess(x, limit, width):
            return (torch.relu(x.abs() - limit) / width).square().sum() / len(commands)

        # Learn only the missing displacement, preserving any incidental
        # measurement error on this sample instead of fitting that noise.
        cost = ((xy - self.goal) / 0.010).square().sum(1).mean()
        cost += 0.1 * ((height - self.height) / 0.06).square().mean()
        cost += (
            0.08 * ((backspin(last, self.target) - self.spin) / 1.55).square().mean()
        )
        cost += 1.1 * excess(effort, self.demand.clamp_min(0.848), 0.036)
        cost += 0.36 * excess(
            effort[:, :, 26:], self.demand[:, :, 26:].clamp_min(0.805), 0.051
        )
        cost += 0.22 * excess(speed, 0.895, 0.032)
        cost += (
            0.38 * (torch.relu(0.045 - margin) / 0.014).square().sum() / len(commands)
        )
        cost += 0.18 * excess(delta.diff(dim=1), 0.041, 0.012)
        cost += 0.08 * excess(delta, 0.156, 0.034)
        cost += 0.14 * (delta / 0.028).square().mean()
        cost += 0.045 * (delta.diff(dim=1) / 0.008).square().mean()
        cost += 0.08 * (delta.diff(dim=1, n=2) / 0.003).square().mean()
        # Restore the nominal hand-off to the trained follow-through.
        diff = last - self.nominal[:, -1]
        cost += 0.20 * (diff[:, 22:36] / 0.033).square().mean()
        cost += 0.15 * (diff[:, 64:78] / 1.05).square().mean()
        return cost


def _optimize(groups, nominal, updates, log):
    grid = np.arange(3, LENGTH - 1, 4.0)
    kernel = torch.from_numpy(_pulses(LENGTH, grid, 7.5, fade_in=4, fade_out=7))
    # Scale relative to the static actuator deflection. Keep leg targets
    # untouched and leave extra headroom in the waist and guide arm.
    scale = nominal.actuator_forcerange[:, 1] / nominal.actuator_gainprm[:, 0]
    scale[12:15] *= 0.10
    scale[15:22] *= 0.19
    scale[25] *= 0.7
    scale[27:] *= 0.41
    gain = torch.from_numpy(scale[12:])
    weights = torch.zeros(
        (FEATURES, len(grid), 17), dtype=torch.float64, requires_grad=True
    )

    def objective(p):
        directions = torch.nn.functional.pad((kernel @ p) * gain, (12, 0))
        loss = sum(g.loss(directions) for g in groups) / len(groups)
        return loss + 0.022 * p.square().mean(), directions

    gradient = _check(objective, weights)
    opt = torch.optim.LBFGS(
        [weights],
        max_iter=updates,
        lr=0.87,
        history_size=65,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-10,
    )
    best, saved = float("inf"), None
    evaluations = rejected = 0

    def closure():
        nonlocal best, saved, evaluations, rejected
        opt.zero_grad()
        try:
            value, _ = objective(weights)
        except UnsupportedContact:
            if saved is None:
                raise
            rejected += 1
            barrier = best + 1e4 + 100 * (weights - saved).square().sum()
            barrier.backward()
            return barrier
        value.backward()
        if not torch.isfinite(value) or not torch.isfinite(weights.grad).all():
            raise ArithmeticError("Nonfinite off-axis loss or gradient")
        if value.item() < best:
            best, saved = value.item(), weights.detach().clone()
        evaluations += 1
        record = dict(
            stage="bearing",
            evaluation=evaluations,
            loss=value.item(),
            best=best,
            rejected=rejected,
        )
        print(json.dumps(record, allow_nan=False), file=log, flush=True)
        return value

    first = opt.step(closure).item()
    with torch.no_grad():
        _, directions = objective(saved)
    return directions, dict(
        gradient=gradient,
        initial_loss=first,
        loss=best,
        evaluations=evaluations,
        rejected=rejected,
        samples=sum(len(g.plan) for g in groups),
    )


def _response(groups, directions):
    """Regress the expected change in measured joint angles before tick 178."""
    count = LAST - START
    inputs, labels = [], []
    for g in groups:
        commands = g.plan[:, :count] + g.change(directions)[:, :count]
        path = launch(g.sim, g.initial, commands)
        response = path[:, 1:, 7:36] - g.nominal[:, 1 : count + 1, 7:36]
        inputs.append(g.factors.numpy())
        labels.append(response.flatten(1).numpy())
    x, y = np.vstack(inputs), np.vstack(labels)
    coefficients = np.linalg.solve(x.T @ x + 2e-5 * np.eye(FEATURES), x.T @ y)
    residual = (x @ coefficients - y) * 1000
    return coefficients.reshape(FEATURES, count, 29), {
        "samples": len(x),
        "rms_mrad": float(np.sqrt(np.mean(residual**2))),
        "max_mrad": float(np.abs(residual).max()),
    }


def fit_bearing(parent, parent_path, root, log, simulators, threads, seed, updates):
    nominal = simulators[NOMINAL].model
    graph, parity, effort = _early(parent, nominal, threads, seed, log)
    # Exercise the same on-axis base and high-jitter graph selection as
    # deployment while leaving the new motion at zero for the initial pass.
    empty = Bearing(
        np.zeros((FEATURES, LENGTH, 29)), np.zeros((FEATURES, LAST - START, 29))
    )
    steering = replace(
        parent.steering, wide=empty, lift_effort=Adjustment(graph, "effort130")
    )

    def collect(offset, count):
        return [
            _Window(
                sim, _shots(parent, steering, sim, params, seed + offset + i, count)
            )
            for i, (params, sim) in enumerate(simulators.items())
        ]

    directions, result = _optimize(collect(2000, 64), nominal, updates, log)
    response, stats = _response(collect(4000, 48), directions)
    policy = Bearing(directions.numpy(), response)
    payload = policy.payload(parent.steering_sha256)
    spec = dict(parent.manifest["steering"])
    files = _steering_files(parent_path, spec, parent.manifest)
    for name, data in files.items():
        (root / name).write_bytes(data)
    (root / "bearing.npz").write_bytes(payload)
    (root / "effort130.onnx").write_bytes(graph)
    spec.update(
        contract=contract(
            final=True, tracking=True, guarded=True, adaptive_inputs=True, wide_aim=True
        ),
        effort130_sha256=_sha(graph),
        effort130_parity=parity,
        bearing_sha256=_sha(payload),
    )
    _steering_files(root, spec, parent.manifest)
    write_json(root / "steering.json", spec)
    return dict(
        bearing=result,
        response=stats,
        effort=[effort],
        recovery_sha256=parent.recovery_sha256,
        steering_sha256=file_sha256(root / "steering.json"),
    )
