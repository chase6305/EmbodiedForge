"""Sequential APG fitting for a noisy overhead release on the G1.

Training starts with a frozen actor, lift and load response. After each
correction, resimulate the actual command queue before fitting the next
forecast. A predictor observes the received encoders. Only the simulator
and the training loss have access to velocities, motor demand or true lag.
"""

import mujoco as mj
import numpy as np
import torch

from ..runtime.hashing import file_sha256
from .grip_training import fit_grip
from .recovery import FOLLOW
from .scene import SPEED
from .steering import (
    END,
    GUARDED,
    LOAD_TICK,
    TRACK_STAGES,
    TRACKING,
    track_inputs,
)
from .steering_fit import _directions, _fit, _Group, _rows, _sensitivities
from .steering_graph import publish_tracking
from .steering_samples import (
    NOMINAL,
    Rollouts,
    _apply,
    _filters,
    _measure,
    _observe,
    _release_challenges,
    _settings,
    _simulate,
    drives,
)
from .tracking_fit import fit_forecast
from .tracking_graph import TrackingCorrection, factors, request


def _conditions(rng):
    # Mix fixed differentiable courts with randomized native rollouts.
    # The passive damping variation is used only for supervised pairs.
    yield from _release_challenges(rng, True)
    for parameters, delay, width, _ in _settings(rng, False):
        yield parameters, delay, width
    yield from _release_challenges(rng, True)
    yield from _release_challenges(rng, False)


def _initial(parent, filters, settings, rng, threads, *, edges, schedule=TRACKING):
    params, delay, width = settings
    # Sample the high-jitter case more frequently at the final calibration.
    levels = None
    if schedule == GUARDED:
        levels = (0.35, 0.4, 0.5, 0.7, 0.8, 0.8, 0.8, 0.8, 0.8, 0.9, 1.0)
    model, pool, sigma, off, x, state, u, recent = _observe(
        parent,
        filters,
        params,
        delay,
        width,
        128,
        rng,
        threads,
        ticks=schedule.ticks[-1],
        coarse=True,
        edges=edges,
        jitter_levels=levels,
    )
    delta, load = zip(*(parent.steering.load(row) for row in x), strict=True)
    _apply(model, u, np.stack(delta))
    path = _simulate(model, pool, state, u)
    error, peak, speed, _ = _measure(model, state, u, path, x[:, :2])
    return Rollouts(
        params,
        delay,
        sigma,
        off[:, 0],
        np.column_stack((x, np.stack(load))),
        state,
        u,
        error,
        peak,
        speed,
        recent=recent,
    )


def _court(parent, batch, threads):
    params = batch.params
    model = parent.model(mass=params[0], friction=params[1])
    drives(params).apply(model)
    pool = [mj.MjData(model) for _ in range(min(threads, len(batch.x)))]
    return model, pool


def _advance(parent, batch, policy, stage, threads):
    model, pool = _court(parent, batch, threads)
    delta, shift = policy(torch.from_numpy(batch.x))
    commands = batch.commands.copy()
    scale = _apply(model, commands, delta.numpy())
    return _advance_applied(
        model, pool, batch, commands, shift.numpy() * scale[:, None], stage, TRACKING
    )


def _advance_applied(model, pool, batch, commands, request_m, stage, schedule):
    path = _simulate(model, pool, batch.state, commands)
    error, _, _, demand = _measure(model, batch.state, commands, path, batch.x[:, :2])
    # Shift the physical state by the number of issued commands, and fill
    # only the segment of the encoder trace determined by those commands.
    start = schedule.steps[stage]
    steps = schedule.steps[stage + 1] - start
    first = start + batch.delay - LOAD_TICK
    recent = batch.recent.copy()
    length = max(0, min(steps, recent.shape[1] - first))
    recent[:, first : first + length] += path[:, :length, 7:36]
    seen = schedule.ticks[stage + 1] - LOAD_TICK
    history = track_inputs(
        batch.x, recent[:, :seen], request_m, stage + 1, schedule=schedule
    )
    return Rollouts(
        batch.params,
        batch.delay,
        batch.sigma,
        batch.offset,
        history,
        path[:, steps - 1].copy(),
        commands[:, steps:].copy(),
        error,
        np.abs(demand[:, steps:]).max((1, 2)),
        np.abs(path[:, steps - 1 :, 49:78] / SPEED).max((1, 2)),
        recent=recent,
    )


def _predict(model, x):
    return torch.cat([model(chunk) for chunk in x.split(1024)])


def _risk(sim, state, controls, target, pulses, directions, desired, indices):
    """Check actual clamps and response errors on candidate anchor shots."""
    model = sim.model
    pool = [mj.MjData(model) for _ in range(sim.threads)]
    scores = []
    for start in range(0, len(indices), 128):
        ids = indices[start : start + 128]
        delta = pulses[ids] @ directions.reshape(len(directions), -1)
        u = controls[ids] + delta.reshape(controls[ids].shape)
        path = _simulate(model, pool, state[ids], u)
        error, peak, speed, _ = _measure(model, state[ids], u, path, target[ids])
        miss = np.linalg.norm(error + target[ids] - desired[ids], axis=1)
        scores.append(np.maximum(peak, speed + 0.05) + 0.16 * np.minimum(miss, 0.4))
    return np.concatenate(scores)


def _select(
    sim,
    batches,
    forecast,
    directions,
    stage,
    recovery,
    rng,
    refine,
    *,
    schedule=TRACKING,
):
    late = schedule == GUARDED and stage == 3
    x = torch.from_numpy(_rows(batches, "x"))
    shift = request(_predict(forecast, x), stage)
    pulses = factors(x, shift, stage).numpy()
    target = x[:, :2].numpy()
    error = _rows(batches, "error")
    desired = target + error + shift.numpy()
    state = _rows(batches, "state")
    u = _rows(batches, "commands")
    if recovery is not None and recovery.follow is not None:
        # Include the guide-arm brake in the torque objective. The actual
        # follow-through remains a separate controller after release.
        u[:, FOLLOW - schedule.steps[stage] :] += recovery.follow[: END - FOLLOW]
    pool = np.flatnonzero(
        (_rows(batches, "peak") < 1.22)
        & (_rows(batches, "speed") < 0.976)
        & (np.abs(_rows(batches, "offset")) < 0.00362)
        & (np.linalg.norm(error, axis=1) < (0.83, 0.56, 0.38, 0.29)[stage])
    )
    count = (14800 if refine else 6900) if late else (12000 if refine else 2800)
    ids = rng.choice(pool, min(len(pool), count), replace=False)
    risk = _risk(sim, state, u, target, pulses, directions, desired, ids)
    keep = risk < (1.46 if refine else 1.24)
    ordered = ids[keep][np.argsort(risk[keep])]
    hard = (73 if refine else 51) if late else (78 if refine else 36)
    if batches[0].params == NOMINAL:
        hard //= 2
    rest = ordered[:-hard]
    weight = (np.linalg.norm(shift.numpy()[rest], axis=1) + 0.012) ** 0.40
    subset = np.r_[
        ordered[-hard:],
        rng.choice(rest, 118 if late else 54, replace=False, p=weight / weight.sum()),
    ]
    return _Group(
        sim,
        *(
            torch.from_numpy(value[subset])
            for value in (state, u, pulses, desired, target)
        ),
    )


def fit_stage(simulators, batches, stage, recovery, seed, log, updates):
    predictor = fit_forecast(batches, stage, seed + 17 * stage)
    x = torch.from_numpy(batches[0].x[:1])
    size = factors(x, request(predictor(x), stage), stage).shape[1]
    basis = _directions(*_sensitivities(simulators, batches))
    basis = np.pad(basis, ((0, size - len(basis)), (0, 0), (0, 0)))
    records = []
    for refinement in (False, True):
        rng = np.random.default_rng([seed, stage, int(refinement), 64938])
        groups = [
            _select(
                sim,
                [b for b in batches if b.params == params],
                predictor,
                basis,
                stage,
                recovery,
                rng,
                refinement,
            )
            for params, sim in simulators.items()
        ]
        basis, info = _fit(
            groups,
            simulators[NOMINAL].model,
            log,
            updates,
            initial=basis,
            stage=TRACK_STAGES[stage],
        )
        records.append(info)
    return TrackingCorrection(predictor, basis).eval(), records


def fit_tracking(parent, parent_path, root, log, simulators, threads, seed, updates):
    grip, holds = fit_grip(parent, threads, seed + 5110)
    filters = _filters(parent, coarse=True, grip=grip)
    rng = np.random.default_rng(seed)
    batches = [
        _initial(parent, filters, setting, rng, threads, edges=(i + i // 12) % 2 == 1)
        for i, setting in enumerate(_conditions(rng))
    ]
    networks, probes, stages = [], [], {}
    for i, name in enumerate(TRACK_STAGES):
        probes.append(np.stack([b.x[0] for b in batches]))
        module, stages[name] = fit_stage(
            simulators, batches, i, parent.recovery, seed, log, updates
        )
        networks.append(module)
        if i + 1 < len(TRACK_STAGES):
            for j, batch in enumerate(batches):
                batches[j] = _advance(parent, batch, module, i, threads)
    count = sum(len(b.x) for b in batches)
    del batches
    publish_tracking(root, parent_path, parent.manifest, grip, networks, probes)
    return dict(
        samples=count,
        hold_samples=holds,
        tracking=stages,
        recovery_sha256=parent.recovery_sha256,
        steering_sha256=file_sha256(root / "steering.json"),
    )
