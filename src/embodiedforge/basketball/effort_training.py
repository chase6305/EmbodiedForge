"""Calibrate effort prediction and the last, phase-dependent APG update."""

import json

import numpy as np
import torch

from ..runtime.hashing import file_sha256
from .effort_guard import (
    ARM_START,
    EffortGuard,
    GuardedCorrection,
    effort_inputs,
    effort_steps,
)
from .recovery import FOLLOW
from .steering import END, GUARDED
from .steering_fit import _fit, _pulses, _sensitivities
from .steering_graph import publish_guarded
from .steering_samples import DERATED, NOMINAL, _apply, _demand, _filters, _simulate
from .tracking_fit import fit_forecast
from .tracking_graph import TrackingCorrection, factors, request
from .tracking_training import (
    _advance,
    _advance_applied,
    _conditions,
    _court,
    _initial,
    _select,
)


class _EffortFit:
    """Accumulate centered ridge equations, keeping only one batch of labels."""

    def __init__(self, stage):
        self.stage = stage
        self.count = 0
        self.probes = []
        self.over = 0

    def add(self, history, shift, demand):
        x = torch.from_numpy(history)
        columns = effort_inputs(x, torch.from_numpy(shift), self.stage).numpy()
        labels = demand.reshape(len(x), -1)
        if not self.count:
            # Subtract a fixed reference before accumulating second moments.
            # Many angle columns have a large mean and very little variation.
            self.reference = columns[0].copy()
            self.reference[0] = 0
            self.gram = np.zeros((columns.shape[1], columns.shape[1]))
            self.rhs = np.zeros((columns.shape[1], labels.shape[1]))
            self.plan = columns.shape[1] - history.shape[1]
        columns -= self.reference
        self.gram += columns.T @ columns
        self.rhs += columns.T @ labels
        self.count += len(x)
        peaks = np.abs(labels).max(1)
        self.over += int(np.count_nonzero(peaks >= 1))
        # Exercise both a typical row and the motor guard at ONNX export.
        rows = [0, peaks.argmax()]
        probe = history[rows]
        if self.stage in (0, 2):
            probe = np.column_stack((probe, shift[rows]))
        self.probes.append(probe)

    def finish(self, nominal):
        gram = self.gram / self.count
        rhs = self.rhs / self.count
        mean = gram[0].copy()
        mean[0] = 0
        gram -= np.outer(mean, mean)
        gram[0, 1:] = gram[1:, 0] = 0
        rhs -= np.outer(mean, rhs[0])
        scale = np.sqrt(np.diag(gram).clip(0)) + 2e-4
        scale[0] = 1
        penalty = np.full(len(gram), 1e-6)
        penalty[: self.plan] = 1e-7
        standardized = gram / np.outer(scale, scale) + np.diag(penalty)
        weights = np.linalg.solve(standardized, rhs / scale[:, None]) / scale[:, None]
        weights[0] -= (self.reference + mean) @ weights
        ratio = nominal.actuator_forcerange[:, 1] / nominal.actuator_gainprm[:, 0]
        return EffortGuard(self.stage, weights, ratio).eval()

    def record(self):
        start = GUARDED.steps[self.stage]
        return dict(
            samples=self.count,
            start=start,
            stop_before=start + effort_steps(self.stage),
            uncorrected_above_derated_limit=self.over,
        )


def _labels(model, pool, batch, commands, stage):
    """Keep latent drive parameters out of the regression inputs."""
    u = commands[:, : effort_steps(stage)]
    path = _simulate(model, pool, batch.state, u)
    before = np.concatenate((batch.state[:, None], path[:, :-1]), axis=1)
    torque = _demand(model, before, u)[:, :, ARM_START:]
    # Convert from this training court's limit to the common derated limit.
    return torque * (batch.params[4] / DERATED[4])


def _frozen(graph):
    """Use the verified ONNX parent unchanged when generating training rows."""

    def policy(history):
        output = zip(*(graph(row) for row in history.numpy()), strict=True)
        return tuple(torch.from_numpy(np.stack(block)) for block in output)

    return policy


def _prefixes(parent, threads, seed, nominal, log):
    filters = _filters(parent, coarse=True, grip=parent.encoders.grip)
    policies = tuple(_frozen(g) for g in parent.steering.tracking[:3])
    rng = np.random.default_rng(seed)
    batches = []
    fit = _EffortFit(2)
    for i, setting in enumerate(_conditions(rng)):
        batch = _initial(
            parent,
            filters,
            setting,
            rng,
            threads,
            edges=(i + i // 12) % 2 == 1,
            schedule=GUARDED,
        )
        for j in range(2):
            batch = _advance(parent, batch, policies[j], j, threads)
        model, pool = _court(parent, batch, threads)
        delta, shift = policies[2](torch.from_numpy(batch.x))
        scale = _apply(model, batch.commands, delta.numpy())
        batch.adjustment = shift.numpy() * scale[:, None]
        fit.add(
            batch.x, batch.adjustment, _labels(model, pool, batch, batch.commands, 2)
        )
        batches.append(batch)
        if (i + 1) % 50 == 0:
            print(
                json.dumps(dict(stage="effort166", samples=fit.count)),
                file=log,
                flush=True,
            )

    guard = fit.finish(nominal)
    for i, batch in enumerate(batches):
        model, pool = _court(parent, batch, threads)
        correction = guard.correction(
            torch.from_numpy(batch.x), torch.from_numpy(batch.adjustment)
        )
        _apply(model, batch.commands, correction.numpy())
        nxt = _advance_applied(
            model, pool, batch, batch.commands, batch.adjustment, 2, GUARDED
        )
        nxt.recent = None
        batches[i] = nxt
    return batches, guard, fit


def _initial_response(simulators, batches, width):
    """Solve a regularized inverse of the contact adjoint at both drive settings."""
    gradient, pose = _sensitivities(simulators, batches, samples=192)
    kernel = _pulses(gradient.shape[2], np.arange(0.75, 8, 2.9), 5.15)
    nominal = simulators[NOMINAL].model
    scale = nominal.actuator_forcerange[14:, 1] / nominal.actuator_gainprm[14:, 0]
    # Waist pitch, guide arm, shooting arm. Favor right elbow and shoulder
    # over wrist yaw, where the earlier pulse uses much of the torque budget.
    scale *= np.array(
        [
            0.16,
            0.58,
            0.32,
            0.45,
            0.49,
            0.25,
            0.06,
            0.45,
            0.42,
            0.65,
            0.34,
            0.48,
            0.255,
            0.208,
            0.04,
        ]
    )
    slopes = np.einsum("nktj,tc,j->nkcj", gradient, kernel, scale).reshape(
        len(pose), 4, -1
    )
    slopes[:, 2] *= 0.05
    slopes[:, 3] *= 0.002
    d = (pose[:, 0] - 2.6) / 0.6
    placement = np.column_stack((np.ones_like(d), d, d * d - 1 / 3, pose[:, 1] / 0.075))
    matrix = np.einsum("nkl,nm->nkml", slopes, placement).reshape(len(pose), 4, -1)
    design = matrix.reshape(4 * len(pose), -1)
    gram = design.T @ design + np.eye(design.shape[1]) * len(pose) * 2.5e-5
    coeff = np.linalg.solve(gram, matrix.sum(0).T[:, :2])
    pulses = np.einsum(
        "tc,kcm,m->ktm", kernel, coeff.T.reshape(8, kernel.shape[1], -1), scale
    )
    return np.pad(pulses, ((0, width - len(pulses)), (0, 0), (14, 0)))


def _fit_final(parent, batches, simulators, seed, updates, log):
    predictor = fit_forecast(batches, 3, seed, interaction_rank=400)
    probe = torch.from_numpy(batches[0].x[:1])
    width = factors(probe, request(predictor(probe), 3), 3).shape[1]
    basis = _initial_response(simulators, batches, width)
    records = []
    for refine in (False, True):
        rng = np.random.default_rng([seed, 3, int(refine), 64938])
        groups = [
            _select(
                sim,
                [b for b in batches if b.params == params],
                predictor,
                basis,
                3,
                parent.recovery,
                rng,
                refine,
                schedule=GUARDED,
            )
            for params, sim in simulators.items()
        ]
        basis, record = _fit(
            groups,
            simulators[NOMINAL].model,
            log,
            updates,
            initial=basis,
            stage=GUARDED.stages[-1],
        )
        records.append(record)
    return TrackingCorrection(predictor, basis).eval(), records


def _final_guard(parent, batches, policy, nominal, threads):
    fit = _EffortFit(3)
    for batch in batches:
        model, pool = _court(parent, batch, threads)
        x = torch.from_numpy(batch.x)
        delta, shift = policy(x)
        u = batch.commands.copy()
        _apply(model, u, delta.numpy())
        window = u[:, FOLLOW - GUARDED.steps[-1] :]
        np.clip(
            window + parent.recovery.follow[: END - FOLLOW],
            *model.jnt_range[1:30].T,
            out=window,
        )
        fit.add(batch.x, shift.numpy(), _labels(model, pool, batch, u, 3))
    return fit.finish(nominal), fit


def fit_guarded(parent, parent_path, root, log, simulators, threads, seed, updates):
    nominal = simulators[NOMINAL].model
    batches, early, first = _prefixes(parent, threads, seed, nominal, log)
    policy, records = _fit_final(parent, batches, simulators, seed, updates, log)
    guard, last = _final_guard(parent, batches, policy, nominal, threads)
    del batches
    publish_guarded(
        root,
        parent_path,
        parent.manifest,
        early,
        GuardedCorrection(policy, guard),
        (np.concatenate(first.probes), np.concatenate(last.probes)),
    )
    return dict(
        samples=first.count,
        tracking={GUARDED.stages[-1]: records},
        effort=[first.record(), last.record()],
        recovery_sha256=parent.recovery_sha256,
        steering_sha256=file_sha256(root / "steering.json"),
    )
