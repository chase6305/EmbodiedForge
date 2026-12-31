"""Calibrate the off-axis effort forecast with bounded-memory native rollouts."""

import json
from dataclasses import dataclass
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..runtime.artifacts import write_json
from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .bearing import BASE_DEG, MAX_DEG, split_target
from .deploy import Deployment, _sha, _steering_files
from .plan_guard import END, FIRST, RIGHT, SCHEDULE, PlanGuard, features
from .recovery import FOLLOW, START
from .steering import LOAD_TICK, SteeringState, contract
from .steering_samples import DERATED, NOMINAL, _demand, _filters, _observe, _simulate

BATCH = 128


class _Fit:
    """Accumulate ridge regression statistics without storing sensor traces."""

    def __init__(self):
        self.count = 0

    def add(self, inputs, labels):
        rows = np.column_stack((inputs, labels))
        if not self.count:
            self.reference = rows[0].copy()
            self.width = inputs.shape[1]
            self.total = np.zeros_like(self.reference)
            self.gram = np.zeros((rows.shape[1], rows.shape[1]))
        rows -= self.reference
        self.total += rows.sum(0)
        self.gram += rows.T @ rows
        self.count += len(rows)

    def solve(self, *, penalty=1e-5, floor=0.002):
        mean = self.total / self.count
        moments = self.gram / self.count - np.outer(mean, mean)
        mean += self.reference
        n = self.width
        scale = np.sqrt(np.diag(moments[:n, :n]).clip(0)) + floor
        ridge = np.diag(penalty * scale**2)
        weights = np.linalg.solve(moments[:n, :n] + ridge, moments[:n, n:])
        intercept = mean[n:] - mean[:n] @ weights
        return np.vstack((intercept, weights))


def _targets(rng):
    distance = rng.uniform(1.98, 3.22, BATCH)
    distance[::2] = rng.uniform(2.92, 3.22, len(distance[::2]))
    angle = rng.uniform(BASE_DEG + 0.01, MAX_DEG + 0.5, BATCH)
    angle[::3] = rng.uniform(MAX_DEG - 0.3, MAX_DEG + 0.5, len(angle[::3]))
    angle = np.deg2rad(angle * rng.choice([-1, 1], BATCH))
    return distance[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))


@dataclass
class _Window:
    """Live plan at one decision. Read before the generator advances again."""

    tick: int
    start: int
    first: int
    stop: int
    model: object
    pool: list
    observed: np.ndarray
    policies: list[SteeringState]
    commands: np.ndarray
    state: np.ndarray

    @cached_property
    def path(self):
        return _simulate(
            self.model, self.pool, self.state, self.commands[:, self.start : self.stop]
        )


def _windows(
    parent, filters, params, rng, threads, *, bridge=None, targets_fn=_targets
):
    """Replay the sensor queue once and expose each decision before dispatch."""
    policy_set = parent.steering
    delay = int(rng.integers(11))
    targets = targets_fn(rng)
    projected = np.stack([split_target(t)[0] for t in targets])
    model, pool, _, _, observed, state, u, recent = _observe(
        parent,
        filters,
        params,
        delay,
        rng.uniform(0.92, 1.25),
        BATCH,
        rng,
        threads,
        ticks=SCHEDULE[-1][0],
        coarse=True,
        edges=True,
        targets=projected,
        jitter_levels=(0.1, 0.12, 0.25, 0.4, 0.6, 0.8, 0.8, 0.8, 0.8, 0.9, 1.0),
    )
    commands = np.zeros((BATCH, START, model.nu))
    commands[:, FIRST:END] = u
    policies = []
    for i, target in enumerate(targets):
        policy = SteeringState(policy_set)
        policy.target(target)
        # Off-axis feedback always selects the tracked branch. The held
        # observations and the lift have already been applied by _observe.
        policy.noisy = True
        policy.previous = observed[i]
        for tick in (131, 132, 133):
            policy.update(model, commands[i], tick)
        policies.append(policy)

    def advance(start, path):
        nonlocal state
        # Fill the encoder tape at measurement time, after the motor queue.
        first = start + delay - LOAD_TICK
        count = min(path.shape[1], recent.shape[1] - first)
        if count > 0:
            recent[:, first : first + count] += path[:, :count, 7:36]
        state = path[:, -1]

    start = SCHEDULE[0][1]
    advance(FIRST, _simulate(model, pool, state, commands[:, FIRST:start]))
    for (tick, first, stop), observation in zip(
        SCHEDULE, policy_set.schedule.ticks[1:], strict=True
    ):
        for i, policy in enumerate(policies):
            policy.angles[LOAD_TICK:observation] = recent[i, : observation - LOAD_TICK]
            for k in range(observation, tick + 1):
                policy.update(model, commands[i], k)
                if k == SCHEDULE[0][2] and bridge is not None:
                    # The new handoff forecast is available before the rest
                    # of the trim controller has been fitted.
                    policy.protect_handoff(model, commands[i], bridge)
        step = _Window(
            tick, start, first, stop, model, pool, observed, policies, commands, state
        )
        yield step
        if tick == SCHEDULE[-1][0]:
            return
        advance(start, step.path)
        start = stop


def _batch(parent, filters, params, rng, threads):
    for step in _windows(parent, filters, params, rng, threads):
        inputs = features(
            step.observed, step.commands[:, FIRST:END], step.first, step.stop
        )
        if step.stop > FOLLOW:
            # Same additive follow-through and range check as deployment.
            for plan in step.commands:
                parent.recovery.apply_follow(step.model, plan)
        window = step.commands[:, step.start : step.stop]
        before = np.concatenate((step.state[:, None], step.path[:, :-1]), axis=1)
        demand = _demand(step.model, before, window)[
            :, step.first - step.start :, RIGHT:
        ]
        demand *= params[4] / DERATED[4]
        yield inputs, demand.reshape(BATCH, -1)


def calibrate_plan(bundle, output, *, seed=731450, batches=128, threads=1):
    if (
        type(seed) is not int
        or seed < 0
        or any(type(x) is not int or x < 1 for x in (batches, threads))
    ):
        raise ValueError("Use positive batch and thread counts and a nonnegative seed")
    parent = Deployment(bundle)
    if (
        parent.steering is None
        or parent.steering.wide is None
        or parent.steering.guard is not None
        or parent.recovery is None
        or parent.recovery.follow is None
    ):
        raise ValueError(
            "Calibrate the plan of a v5 off-axis bundle with follow-through"
        )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "calibrate-plan", "g1-basketball")
    info = dict(
        simulation_only=True,
        seed=seed,
        batches=batches,
        threads=threads,
        steering_parent_sha256=parent.steering_sha256,
        recovery_sha256=parent.recovery_sha256,
        versions={k: version(k) for k in ("mujoco", "numpy", "onnxruntime")},
    )
    with managed_run(root, identity, metadata=info) as run:
        fits = [_Fit() for _ in SCHEDULE]
        rng = np.random.default_rng(seed)
        filters = _filters(parent, coarse=True, grip=parent.encoders.grip)
        with (root / "metrics.jsonl").open("x") as log:
            for i in range(batches):
                params = DERATED if i % 5 else NOMINAL
                rows = _batch(parent, filters, params, rng, threads)
                for fit, (x, y) in zip(fits, rows, strict=True):
                    fit.add(x, y)
                print(json.dumps({"samples": fits[0].count}), file=log, flush=True)
        model = parent.model()
        scale = model.actuator_forcerange[RIGHT:, 1] / model.actuator_gainprm[RIGHT:, 0]
        guard = PlanGuard(tuple(fit.solve() for fit in fits), scale)
        errors = [[] for _ in SCHEDULE]
        for i in range(6):
            params = NOMINAL if i == 0 else DERATED
            rows = _batch(parent, filters, params, rng, threads)
            for data, matrix, (x, y) in zip(errors, guard.weights, rows, strict=True):
                data.append(y - (matrix[0] + x @ matrix[1:]))
        checks = []
        for (tick, _, _), data in zip(SCHEDULE, errors, strict=True):
            e = np.concatenate(data)
            checks.append(
                dict(
                    tick=tick,
                    samples=len(e),
                    rms_demand_fraction=float(np.sqrt(np.mean(e**2))),
                    max_demand_error=float(np.abs(e).max()),
                )
            )
        payload = guard.payload(parent.steering_sha256)
        spec = dict(parent.manifest["steering"])
        for name, data in _steering_files(Path(bundle), spec, parent.manifest).items():
            (root / name).write_bytes(data)
        (root / "plan_guard.npz").write_bytes(payload)
        spec.update(
            contract=contract(
                final=True,
                tracking=True,
                guarded=True,
                adaptive_inputs=True,
                wide_aim=True,
                guarded_plan=True,
            ),
            plan_guard_sha256=_sha(payload),
        )
        _steering_files(root, spec, parent.manifest)
        write_json(root / "steering.json", spec)
        summary = dict(
            samples=fits[0].count,
            validation=checks,
            steering_sha256=file_sha256(root / "steering.json"),
        )
        run.update(summary)
    return summary
