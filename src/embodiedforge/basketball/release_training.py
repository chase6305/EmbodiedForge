"""Fit the last two feedback updates of a previously trained throw.

The noisy aim correction changes what the encoders see at tick 166. Roll
the revised controls through the same motor queue before training the final
update. Only the *training* selectors see motor effort and crossing error.
"""

import mujoco as mj
import numpy as np
import torch

from ..runtime.hashing import file_sha256
from .steering_fit import (
    _directions,
    _fit,
    _Group,
    _regress,
    _rows,
    _sensitivities,
)
from .steering_graph import (
    AdaptivePredictor,
    Correction,
    aim_factors,
    noisy_factors,
    publish_final,
)
from .steering_samples import (
    NOMINAL,
    _measure,
    _simulate,
    apply_aim,
    challenge_samples,
    release_samples,
)


def _risk(sim, state, controls, xy, factors, basis, ids):
    """Mine hard examples under the current policy, using real motor clamps."""
    model = sim.model
    pool = [mj.MjData(model) for _ in range(sim.threads)]
    demand = []
    for start in range(0, len(ids), 128):
        subset = ids[start : start + 128]
        base = controls[subset]
        delta = factors[subset] @ basis.reshape(len(basis), -1)
        actions = base + delta.reshape(base.shape)
        path = _simulate(model, pool, state[subset], actions)
        _, peak, speed, _ = _measure(model, state[subset], actions, path, xy[subset])
        demand.append(np.maximum(peak, speed + 0.04))
    return np.concatenate(demand)


def _select(sim, batches, estimator, noisy, prior, stage, rng):
    x = torch.from_numpy(_rows(batches, "x"))
    prediction = estimator(x)
    factors = (
        noisy_factors(x, prediction)
        if stage == "noisy_final"
        else aim_factors(x, prediction, final=True)
    ).numpy()
    target = x[:, :2].numpy()
    error = _rows(batches, "error")
    state = _rows(batches, "state")
    controls = _rows(batches, "commands")
    peak = _rows(batches, "peak")
    # First obtain a smooth inverse response across the court, then revisit
    # the largest demands caused by that response, including the derated arm.
    if stage == "noisy_aim":
        limits = (1.08, 0.962, 0.50)
        hard, random, power = 48, 60, 0.42
    elif stage in ("delayed_aim", "noisy_final"):
        limits = (1.04, 0.95, 0.38)
        hard, random = (50, 56) if batches[0].params == NOMINAL else (80, 82)
        power = 0.42
    elif stage == "final":
        limits = (1.02, 0.955, 0.32)
        hard, random, power = (12, 51, 0.60) if noisy else (12, 23, 0.0)
    else:
        limits = (1.0, 0.948, 0.38)
        hard, random, power = (38, 52, 0.32) if noisy else (10, 20, 0.0)
    ids = np.flatnonzero(
        (peak < limits[0])
        & (_rows(batches, "speed") < limits[1])
        & (np.linalg.norm(error, axis=1) < limits[2])
    )
    score = (
        peak[ids]
        if stage == "final"
        else _risk(sim, state, controls, target, factors, prior, ids)
    )
    ordered = ids[np.argsort(score)]
    pool = ordered[:-hard]
    weights = (np.linalg.norm(prediction.numpy()[pool], axis=1) + 0.008) ** power
    subset = np.r_[
        ordered[-hard:],
        rng.choice(pool, random, replace=False, p=weights / weights.sum()),
    ]
    desired = target[subset] + error[subset] + factors[subset][:, [0, 4]]
    return state[subset], controls[subset], factors[subset], desired, target[subset]


def _fit_stage(simulators, populations, basis, stage, log, updates, seed):
    rng = np.random.default_rng(seed)
    groups = []
    for params, sim in simulators.items():
        parts = []
        for data, estimator, noisy in populations:
            batches = [b for b in data if b.params == params]
            parts.append(_select(sim, batches, estimator, noisy, basis, stage, rng))
        tensors = [
            torch.from_numpy(np.concatenate(v)) for v in zip(*parts, strict=True)
        ]
        groups.append(_Group(sim, *tensors))
    return _fit(
        groups, simulators[NOMINAL].model, log, updates, initial=basis, stage=stage
    )


def fit_release(parent, parent_path, root, log, simulators, threads, seed, updates):
    noisy = list(release_samples(parent, threads, seed, coarse=True))
    estimate = _regress(noisy, "noisy_aim")
    initial = _directions(*_sensitivities(simulators, noisy))
    basis, early = _fit_stage(
        simulators,
        [(noisy, estimate, True)],
        initial,
        "noisy_aim",
        log,
        updates,
        194751,
    )
    # Include late motor queues when finding overloaded arms. Keep the
    # independently sampled noisy calibration data for the nominal arm.
    delayed = list(challenge_samples(parent, threads, seed, coarse=True))
    basis, queued = _fit_stage(
        simulators,
        [(delayed, estimate, True)],
        basis,
        "delayed_aim",
        log,
        updates,
        92204,
    )
    aim = Correction(estimate, basis, noisy_aim=True)
    aim_probes = _rows(noisy, "x")[::128].copy()
    for population in (noisy, delayed):
        for index, batch in enumerate(population):
            population[index] = apply_aim(parent, batch, aim, threads)
    regular = [
        apply_aim(parent, batch, None, threads)
        for batch in release_samples(parent, threads, seed, coarse=False)
    ]
    initial = _directions(*_sensitivities(simulators, regular))
    # Vary the passive dynamics in native simulator labels. Use the two
    # differentiable courts only for APG, never an approximate derivative
    # for a damping term that the adjoint does not implement.
    regular.extend(
        apply_aim(parent, batch, None, threads)
        for batch in challenge_samples(parent, threads, seed, coarse=False)
    )
    coarse = _regress(noisy + delayed, "noisy_final")
    populations = [
        (regular, _regress(regular, "final"), False),
        (noisy, coarse, True),
    ]
    basis, first = _fit_stage(
        simulators, populations, initial, "final", log, updates, 153701
    )
    basis, second = _fit_stage(
        simulators, populations, basis, "refined_final", log, updates, 154102
    )
    # Learn the nonlinear response only under high jitter. The ordinary
    # branch retains its own pulse sequence and does not change in this pass.
    wide = np.pad(basis, ((0, 7), (0, 0), (0, 0)))
    hard_passes = []
    for pass_seed in (62716, 62717):
        wide, info = _fit_stage(
            simulators,
            [(delayed, coarse, True)],
            wide,
            "noisy_final",
            log,
            updates,
            pass_seed,
        )
        hard_passes.append(info)
    final = Correction(
        AdaptivePredictor(populations[0][1], coarse), basis, noisy_directions=wide
    )
    probes = []
    for batches, _, flagged in populations:
        x = _rows(batches, "x")[::128]
        probes.append(np.column_stack((x, np.full(len(x), float(flagged)))))
    publish_final(root, parent_path, aim, final, aim_probes, np.vstack(probes))
    return dict(
        samples=sum(len(b.x) for b in regular + noisy + delayed),
        noisy_aim=early,
        delayed_aim=queued,
        first_final=first,
        final=second,
        noisy_final=hard_passes,
        steering_sha256=file_sha256(root / "steering.json"),
    )
