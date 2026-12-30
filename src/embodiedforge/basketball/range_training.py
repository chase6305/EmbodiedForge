"""Fit a long-range response to low arcs under noisy, off-axis tracking.

The two training passes share a stream of synthetic throws. Fit an arc
forecast from the history available at 167. Retain at most 108 low arcs per
motor setting and fit the common arm response through native contacts.
"""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..runtime.artifacts import write_json
from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import range_guard as reach
from .adjoint import LaunchAdjoint
from .bearing import MAX_DEG
from .deploy import Deployment, _sha, _steering_files
from .launch import crossing
from .plan_training import BATCH, _Fit, _windows
from .steering import END, GUARDED, contract
from .steering_fit import _fit, _Group
from .steering_samples import DERATED, NOMINAL, _filters, _simulate, drives
from .trim import APPLY
from .trim_training import _report


def _targets(rng):
    distance = rng.uniform(2.90, 3.225, BATCH)
    angle = np.deg2rad(rng.uniform(3.45, 5.52, BATCH) * rng.choice([-1, 1], BATCH))
    return distance[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))


def _collect(parent, filters, params, rng, threads):
    steps = _windows(parent, filters, params, rng, threads, targets_fn=_targets)
    next(steps)
    early = next(steps)
    x = np.stack(
        [
            reach.readings(policy, commands)
            for policy, commands in zip(early.policies, early.commands, strict=True)
        ]
    )
    mask = reach.selected(x)
    if not mask.any():
        return None
    # Start from the state just before applying command 168. Later feedback
    # is used to label the nominal arc and never enters the forecast inputs.
    initial = early.path[mask, reach.START - early.start - 1]
    for i in np.flatnonzero(mask):
        early.policies[i].independent_roll = True
    step = next(steps)
    for i in np.flatnonzero(mask):
        policy, plan = step.policies[i], step.commands[i]
        policy.update(step.model, plan, APPLY)
        parent.recovery.apply_follow(step.model, plan, support=policy.support)
    u = step.commands[mask, reach.START : END]
    final = _simulate(
        step.model, step.pool, step.state[mask], u[:, APPLY - reach.START :]
    )
    xy, height = crossing(torch.from_numpy(final[:, -1]))
    x = x[mask]
    target = x[:, reach.TARGET : reach.TARGET + 2]
    limit = np.deg2rad(MAX_DEG)
    angle = np.arctan2(target[:, 1], target[:, 0]).clip(-limit, limit)
    goal = np.linalg.norm(target, axis=1, keepdims=True) * np.column_stack(
        (np.cos(angle), np.sin(angle))
    )
    return x, initial, u, goal, xy.numpy() - goal, height.numpy()


def _retain(previous, data):
    x, initial, commands, goal, error, height = data
    valid = (
        (x[:, reach.TARGET + 1] > 0)
        & (np.linalg.norm(error, axis=1) < 0.36)
        & (reach.confidence(x) > 0.05)
        & (height < 3.53)
    )
    values = (
        height,
        initial,
        commands,
        goal + error + [0.20, 0.11],
        goal,
    )
    selected = [a[valid] for a in values]
    if previous is not None:
        selected = [
            np.concatenate(pair) for pair in zip(previous, selected, strict=True)
        ]
    ids = np.argsort(selected[0], kind="stable")[:108]
    return tuple(a[ids] for a in selected)


def _train(parent, source, *, seeds, batches, threads, physics, updates, out):
    filters = _filters(parent, coarse=True, grip=parent.encoders.grip)
    fit, retained = _Fit(), {}
    total = 0
    for j, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for i in range(batches // len(seeds) + int(j < batches % len(seeds))):
            params = NOMINAL if i % 5 == 4 else DERATED
            total += BATCH
            data = _collect(parent, filters, params, rng, threads)
            if data is None:
                continue
            x, _, _, _, error, height = data
            labels = np.column_stack(
                (
                    error.clip(-0.23, 0.23),
                    (height - reach.HEIGHT).clip(-0.27, 0.35),
                )
            )
            if not np.isfinite(labels).all():
                raise ArithmeticError("Invalid long-range calibration labels")
            fit.add(reach.features(x), labels)
            retained[params] = _retain(retained.get(params), data)
            if i % 20 == 0:
                _report(out, "range", samples=total, selected=fit.count)
    if not fit.count or any(
        p not in retained or not len(retained[p][0]) for p in (NOMINAL, DERATED)
    ):
        raise ValueError("Insufficient low arcs to fit the pulse. Increase --batches")
    weights = fit.solve(penalty=0.004, floor=0.0001)
    groups = []
    for params in (NOMINAL, DERATED):
        simulator = LaunchAdjoint.build(
            source,
            form="overhead",
            physics=physics,
            threads=threads,
            mass=params[0],
            friction=params[1],
            dynamics=drives(params),
        )
        heights, initial, commands, aim, target = retained[params]
        factors = np.full((len(heights), 1), 0.23)
        values = (initial, commands, factors, aim, target)
        groups.append(_Group(simulator, *(torch.from_numpy(x) for x in values)))
    directions, stats = _fit(
        groups,
        groups[0].simulator.model,
        out,
        updates,
        initial=np.zeros((1, END - reach.START, 29)),
        stage=GUARDED.stages[-1],
        trim=True,
        range_pulse=True,
    )
    policy = reach.RangeGuard(weights, directions[0] * 0.23)
    return policy, dict(samples=total, selected=fit.count, arm=stats)


def _publish(parent, bundle, root, policy):
    spec = dict(parent.manifest["steering"])
    for name, data in _steering_files(bundle, spec, parent.manifest).items():
        (root / name).write_bytes(data)
    data = policy.payload(parent.steering_sha256)
    (root / "range_guard.npz").write_bytes(data)
    spec.update(
        contract=contract(
            final=True,
            tracking=True,
            guarded=True,
            adaptive_inputs=True,
            wide_aim=True,
            guarded_plan=True,
            trimmed=True,
            range_feedback=True,
        ),
        range_guard_sha256=_sha(data),
    )
    _steering_files(root, spec, parent.manifest)
    write_json(root / "steering.json", spec)
    return file_sha256(root / "steering.json")


def fit_range(
    bundle,
    output,
    source=None,
    *,
    physics="mujoco",
    threads=1,
    seed=(12461930, 45169714, 53921766),
    updates=48,
    batches=720,
):
    seeds = [seed] if type(seed) is int else list(seed)
    if (
        any(type(n) is not int or n < 1 for n in (threads, updates, batches))
        or not seeds
        or any(type(s) is not int or s < 0 for s in seeds)
        or len(set(seeds)) != len(seeds)
        or batches < max(20, 5 * len(seeds))
    ):
        raise ValueError(
            "Use positive threads, updates, distinct nonnegative seeds and at least 20 batches with five per seed"
        )
    torch.set_num_threads(1)
    parent = Deployment(bundle)
    if (
        parent.steering is None
        or parent.steering.trim is None
        or parent.steering.reach is not None
    ):
        raise ValueError("Fit long-range feedback on a v7 trim bundle")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    packages = ["mujoco", "torch", "numpy", "casadi", "onnxruntime"]
    if physics == "mjbatch":
        packages.append("mjbatch")
    metadata = dict(
        algorithm="apg",
        physics=physics,
        threads=threads,
        seeds=seeds,
        updates=updates,
        batches=batches,
        simulation_only=True,
        parent_sha256=file_sha256(Path(bundle) / "manifest.json"),
        steering_parent_sha256=parent.steering_sha256,
        recovery_sha256=parent.recovery_sha256,
        versions={k: version(k) for k in packages},
    )
    identity = run_identity("basketball", "fit-range", "g1-basketball")
    with (
        managed_run(root, identity, metadata=metadata) as run,
        (root / "metrics.jsonl").open("x", encoding="utf-8") as out,
    ):
        policy, summary = _train(
            parent,
            source,
            seeds=seeds,
            batches=batches,
            threads=threads,
            physics=physics,
            updates=updates,
            out=out,
        )
        summary["steering_sha256"] = _publish(parent, Path(bundle), root, policy)
        run.update(summary)
    return summary
