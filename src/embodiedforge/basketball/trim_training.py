"""Learn the short off-axis release and the subsequent six leg targets.

Training proceeds in command order. A two-step effort fit closes the gap
at 166. Native throws under that guard label the remaining aim error. An
adjoint learns the arm response, then perturbed plans calibrate the effort
forecast for this new motion. Finally, select the least loaded feet on the
resulting trajectories and differentiate the post-release contact dynamics.
"""

import json
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from ..runtime.artifacts import write_json
from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import trim
from .adjoint import LaunchAdjoint
from .bearing import MAX_DEG
from .contacts import SoleGaps
from .deploy import Deployment, _sha, _steering_files
from .effort_training import _initial_response
from .follow_training import _optimize
from .footing_training import _Footing, _shots
from .launch import crossing
from .motion import reference
from .plan_training import BATCH, _Fit, _windows
from .recovery import FOLLOW, PITCH, START
from .scene import DT, GRAVITY
from .steering import END, GUARDED, contract
from .steering_fit import _check, _fit, _Group
from .steering_samples import (
    DERATED,
    NOMINAL,
    _apply,
    _demand,
    _filters,
    _settings,
    _simulate,
    drives,
)


def _report(out, phase, **kwargs):
    print(
        json.dumps(dict(phase=phase, **kwargs), allow_nan=False), file=out, flush=True
    )


def _bridge(parent, filters, count, rng, threads, out):
    fit = _Fit()
    errors = []
    for i in range(count + 5):
        params = NOMINAL if i % 5 == 4 else DERATED
        windows = _windows(parent, filters, params, rng, threads)
        next(windows)
        step = next(windows)
        # The decision at 167 only affects command 168 and later. Commands
        # 166 and 167 here are the same ones queued at the end of tick 166.
        x = trim.handoff_inputs(step.observed, step.commands)
        u = step.commands[:, step.start : step.first]
        path = _simulate(step.model, step.pool, step.state, u)
        states = np.concatenate((step.state[:, None], path[:, :-1]), 1)
        y = _demand(step.model, states, u)[:, :, trim.RIGHT :] * (
            params[4] / DERATED[4]
        )
        if i < count:
            fit.add(x, y.reshape(BATCH, -1))
            if i % 10 == 0:
                _report(out, "handoff", samples=fit.count)
        else:
            if i == count:
                weights = fit.solve()
            errors.append(weights[0] + x @ weights[1:] - y.reshape(BATCH, -1))
    error = np.vstack(errors)
    return weights, dict(
        samples=fit.count,
        checks=len(error),
        rms=float(np.sqrt(np.mean(error**2))),
        maximum=float(abs(error).max()),
    )


def _collect(parent, filters, bridge, directory, count, rng, threads, out):
    fit = _Fit()
    settings = list(_settings(rng, False))
    for i in range(count):
        if i % 5 < 3:
            params = DERATED
        elif i % 5 == 3:
            params = NOMINAL
        else:
            params = settings[(i // 5) % len(settings)][0]
        windows = _windows(parent, filters, params, rng, threads, bridge=bridge)
        next(windows)
        next(windows)
        step = next(windows)
        if step.start != trim.APPLY:
            raise ValueError("Unexpected final tracking window")
        x = np.stack(
            [
                trim.readings(policy, plan)
                for policy, plan in zip(step.policies, step.commands, strict=True)
            ]
        )
        # Clip the *measured* angle at the same limit as split_target.
        target = x[:, trim.TARGET : trim.TARGET + 2]
        limit = np.deg2rad(MAX_DEG)
        angle = np.arctan2(target[:, 1], target[:, 0]).clip(-limit, limit)
        goal = np.linalg.norm(target, axis=1, keepdims=True) * np.column_stack(
            (np.cos(angle), np.sin(angle))
        )
        for plan in step.commands:
            parent.recovery.apply_follow(step.model, plan)
        u = step.commands[:, trim.APPLY : END]
        path = _simulate(step.model, step.pool, step.state, u)
        xy, _ = crossing(torch.from_numpy(path[:, -1]))
        error = xy.numpy() - goal
        if not np.isfinite(error).all():
            raise ArithmeticError("Nonfinite training crossing")
        fit.add(trim.features(x), np.clip(error, -0.22, 0.22))
        np.savez(
            directory / f"{i}.npz", x=x, state=step.state, u=u, goal=goal, error=error
        )
        _report(out, "crossing", samples=fit.count)
    return fit.solve(penalty=0.001, floor=0.0001)


def _request(x, weights):
    return np.clip(
        -(trim.features(x) @ weights[1:] + weights[0]), -trim.LIMIT, trim.LIMIT
    )


def _read(directory, count, group):
    """Keep at most one full block of calibration inputs resident per pass."""
    for i in range(count):
        if i % 5 not in group:
            continue
        with np.load(directory / f"{i}.npz", allow_pickle=False) as arrays:
            yield i, arrays


def _groups(sims, directory, count, forecast, rng):
    groups, anchors = [], []
    for params, ids in ((NOMINAL, (3,)), (DERATED, (0, 1, 2))):
        # Weighted sampling without replacement favours large requests.
        # The separate, uniformly drawn anchors initialize the inverse.
        keys, blocks = [], []
        for i, data in _read(directory, count, ids):
            q = _request(data["x"], forecast)
            keys.append(
                np.column_stack(
                    (np.linalg.norm(data["error"], axis=1), np.linalg.norm(q, axis=1))
                )
            )
            blocks.append(i)
        distance, sizes = np.vstack(keys).T
        valid = np.flatnonzero(distance < 0.22)
        prob = (sizes[valid] + 0.002) ** 0.8
        samples = rng.choice(valid, 180, replace=False, p=prob / prob.sum())
        jacobian = rng.choice(np.flatnonzero(distance < 0.12), 220, replace=False)
        indices = np.r_[samples, jacobian]
        selected = {}
        for index, i in enumerate(blocks):
            rows = np.flatnonzero(indices // BATCH == index)
            if not len(rows):
                continue
            with np.load(directory / f"{i}.npz", allow_pickle=False) as data:
                for key in data.files:
                    values = data[key][indices[rows] % BATCH]
                    if key not in selected:
                        selected[key] = np.empty((len(indices), *values.shape[1:]))
                    selected[key][rows] = values
        x, goal, error = (selected[k] for k in ("x", "goal", "error"))
        state, commands = selected["state"], selected["u"]
        q = _request(x, forecast)
        values = (state, commands, trim.factors(x, q), goal + error + q, goal)
        n = len(samples)
        groups.append(_Group(sims[params], *(torch.from_numpy(v[:n]) for v in values)))
        anchors.append(
            SimpleNamespace(
                params=params,
                state=state[n:],
                commands=commands[n:],
                x=goal[n:],
                peak=np.zeros(len(jacobian)),
                error=error[n:],
            )
        )
    return groups, anchors


def _arm(sims, directory, count, forecast, rng, updates, out):
    groups, anchors = _groups(sims, directory, count, forecast, rng)
    initial = _initial_response(sims, anchors, groups[0].factors.shape[1])
    initial[:, :, trim.ROLL] = 0
    initial[:, :, : trim.RIGHT] *= 0.25
    initial[:, -1] = 0
    return _fit(
        groups,
        sims[NOMINAL].model,
        out,
        updates,
        initial=initial,
        stage=GUARDED.stages[-1],
        trim=True,
    )


def _loads(model, pool, directory, count, forecast, directions, rng, out):
    fit = _Fit()
    errors = []
    for i, data in _read(directory, count, (0, 1, 2)):
        x, state = data["x"], data["state"]
        q = _request(x, forecast)
        # Also cover other directions and individual joint changes, so
        # the forecast can account for a scaled or atypical adjustment.
        q[::3] = rng.uniform(-1, 1, q[::3].shape) * [0.1, 0.05]
        change = np.einsum("bi,ijk->bjk", trim.factors(x, q), directions)
        change = change[:, : trim.HORIZON]
        change[:, :, trim.WAIST :] += rng.normal(0, 0.0018, (BATCH, trim.HORIZON, 15))
        features = trim.load_inputs(x, change)
        commands = data["u"][:, : trim.HORIZON] + change
        path = _simulate(model, pool, state, commands)
        before = np.concatenate((state[:, None], path[:, :-1]), 1)
        y = _demand(model, before, commands)[:, :, trim.WAIST :].reshape(BATCH, -1)
        if i < count - max(5, count // 12):
            fit.add(features, y)
        else:
            if not errors:
                weights = fit.solve()
            errors.append(weights[0] + features @ weights[1:] - y)
    error = np.vstack(errors)
    scale = (
        model.actuator_forcerange[trim.WAIST :, 1]
        / model.actuator_gainprm[trim.WAIST :, 0]
    )
    summary = dict(
        samples=fit.count,
        checks=len(error),
        rms=float(np.sqrt(np.mean(error**2))),
        maximum=float(abs(error).max()),
    )
    _report(out, "arm demand", **summary)
    return weights, scale, summary


def _stress(parent, model, pool, policy, directory, count, out):
    """Mine difficult support states from training throws without test seeds."""
    soles = SoleGaps(model)
    _, ref = reference(model)
    parent.recovery.apply_follow(model, ref)
    maxima = np.empty((0, 2))
    initial = np.empty((0, model.nq + model.nv))
    plans = np.empty((0, START - FOLLOW, model.nu))
    collected = 0
    for i, data in _read(directory, count, (0, 1, 2)):
        if i % 5 and i > 100:
            continue
        valid = np.linalg.norm(data["error"], axis=1) < 0.30
        state, x, u = (data[k][valid] for k in ("state", "x", "u"))
        changes = np.stack([policy.aim(row[None])[0] for row in x])
        _apply(model, u, changes)
        for row, delta, plan in zip(x, changes, u, strict=True):
            correction = policy.protect(row[None], delta)
            if correction is not None:
                _apply(model, plan[None], correction[None])
        commands = np.concatenate(
            (u, np.broadcast_to(ref[None, END:START], (len(x), START - END, 29))), 1
        )
        path = _simulate(model, pool, state, commands)
        post = path[:, FOLLOW - trim.APPLY - 1 :]
        if not np.allclose(
            post[:, 0, 78:81] - post[:, 1, 78:81],
            [0, 0, DT * GRAVITY],
            rtol=0,
            atol=1e-7,
        ):
            raise ValueError("Off-axis support training overlaps the release")
        # A running selection bounds memory even on large training sets.
        # The right foot usually carries less weight on long shots.
        gap = soles(torch.from_numpy(post[:, 8:80])).numpy().min(3).max(1)
        maxima = np.vstack((maxima, gap))
        rows = np.unique(
            np.r_[np.argsort(maxima[:, 0])[-8:], np.argsort(maxima[:, 1])[-30:]]
        )
        maxima = maxima[rows]
        initial = np.vstack((initial, post[:, 0]))[rows]
        plans = np.vstack((plans, commands[:, FOLLOW - trim.APPLY :]))[rows]
        collected += len(post)
        if i % 50 == 0:
            _report(out, "foot selection", samples=collected)
    _report(out, "foot selection", samples=collected, retained=len(initial))
    return torch.from_numpy(initial), torch.from_numpy(plans)


def _support(sim, parent, stress, seed, updates, out):
    # Keep the original, less demanding trajectories in the fitting batch.
    reference_shots = _shots(sim, parent, seed)
    shots = tuple(
        torch.cat((v[:12], w)) for v, w in zip(reference_shots, stress, strict=True)
    )
    flight = _Footing(sim, parent, seed, shots=shots, margin_mm=0.22)
    p = torch.zeros((flight.basis.shape[1], len(PITCH)), dtype=torch.float64)
    gradient = _check(flight, p)
    weights, stats = _optimize(flight, p, updates, out)
    with torch.no_grad():
        _, change, path = flight(weights)
        stats.update(
            gradient=gradient,
            before=flight.metrics(flight.prior),
            after=flight.metrics(path),
            max_change_rad=change.abs().max().item(),
        )
    replace(parent.recovery, follow=parent.recovery.follow + change.numpy()).check(
        sim.model
    )
    return change.numpy(), stats


def _publish(parent, bundle, output, policy):
    spec = dict(parent.manifest["steering"])
    for name, data in _steering_files(Path(bundle), spec, parent.manifest).items():
        (output / name).write_bytes(data)
    payload = policy.payload(parent.steering_sha256)
    (output / "trim.npz").write_bytes(payload)
    spec.update(
        contract=contract(
            final=True,
            tracking=True,
            guarded=True,
            adaptive_inputs=True,
            wide_aim=True,
            guarded_plan=True,
            trimmed=True,
        ),
        trim_sha256=_sha(payload),
    )
    _steering_files(output, spec, parent.manifest)
    write_json(output / "steering.json", spec)
    return file_sha256(output / "steering.json")


def fit_trim(
    bundle,
    output,
    source=None,
    *,
    physics="mujoco",
    threads=1,
    seed=53637928,
    updates=72,
    batches=336,
):
    if (
        any(type(n) is not int or n < 1 for n in (threads, updates, batches))
        or type(seed) is not int
        or seed < 0
        or batches < 16
    ):
        raise ValueError(
            "Use at least 16 batches, positive threads and updates and a nonnegative seed"
        )
    torch.set_num_threads(1)
    parent = Deployment(bundle)
    if (
        parent.steering is None
        or parent.steering.guard is None
        or parent.steering.trim is not None
        or parent.recovery is None
        or parent.recovery.follow is None
    ):
        raise ValueError(
            "Fit off-axis trim on a plan-guarded v6 bundle with follow-through"
        )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "fit-trim", "g1-basketball")
    packages = ["mujoco", "torch", "numpy", "casadi", "onnxruntime"]
    if physics == "mjbatch":
        packages.append("mjbatch")
    info = dict(
        algorithm="apg",
        physics=physics,
        threads=threads,
        seed=seed,
        updates=updates,
        batches=batches,
        simulation_only=True,
        parent_sha256=file_sha256(Path(bundle) / "manifest.json"),
        steering_parent_sha256=parent.steering_sha256,
        recovery_sha256=parent.recovery_sha256,
        versions={k: version(k) for k in packages},
    )
    with (
        managed_run(root, identity, metadata=info) as run,
        TemporaryDirectory(dir=root) as tmp,
        (root / "metrics.jsonl").open("x", encoding="utf-8") as out,
    ):
        directory = Path(tmp)
        filters = _filters(parent, coarse=True, grip=parent.encoders.grip)
        bridge, initial = _bridge(
            parent,
            filters,
            max(12, batches // 4),
            np.random.default_rng(seed + 1),
            threads,
            out,
        )
        forecast = _collect(
            parent,
            filters,
            bridge,
            directory,
            batches,
            np.random.default_rng(seed),
            threads,
            out,
        )
        sims = {
            params: LaunchAdjoint.build(
                source,
                form="overhead",
                physics=physics,
                threads=threads,
                mass=params[0],
                friction=params[1],
                dynamics=drives(params),
            )
            for params in (NOMINAL, DERATED)
        }
        directions, arm = _arm(
            sims,
            directory,
            batches,
            forecast,
            np.random.default_rng(seed + 2),
            updates,
            out,
        )
        model = sims[DERATED].model
        pool = [mj.MjData(model) for _ in range(min(BATCH, threads))]
        loads, scale, pressure = _loads(
            model,
            pool,
            directory,
            batches,
            forecast,
            directions,
            np.random.default_rng(seed + 3),
            out,
        )
        policy = trim.Trim(
            bridge, forecast, directions, loads, scale, np.zeros((START - FOLLOW, 29))
        )
        stress = _stress(parent, model, pool, policy, directory, batches, out)
        support, legs = _support(sims[DERATED], parent, stress, seed + 4, updates, out)
        digest = _publish(parent, bundle, root, replace(policy, support=support))
        summary = dict(
            handoff=initial,
            samples=batches * BATCH,
            arm=arm,
            pressure=pressure,
            support=legs,
            steering_sha256=digest,
        )
        run.update(summary)
    return summary
