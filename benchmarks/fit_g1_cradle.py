"""Fit the target-independent G1 pickup on the progressive rubber court.

A profile selects mass, friction, arm response and optionally ball radius.
Each reset specifies a motor queue length followed by dx, dy and dz in mm.
Changing the worker count preserves the objective and reduction order.
The output is a candidate motion file. This script never modifies a package
asset or an existing checkpoint.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path

import numpy as np
from g1_contact_trials import NOMINAL, spec
from g1_cradle_loss import TICKS, UPPER, Pickup, Terms, pulse_map
from g1_support_cases import CORNERS as CORNERS

from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.scene import BALL_RADIUS, SMOOTH_COURT_SHA256, build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# First balance the three fingertips, then improve clearance and pressure
# at impact. The final fit includes small changes in radius at reset.
DOMAINS = (
    (
        (128, 0, (0, 0, 0, 0)),
        (71, 0, (10, 3, -2, -2)),
        (99, 0, (10, -3, 2, -2)),
        (77, 0, (10, -3, -2, -2)),
        (80, 0, (0, -3, 2, 2)),
        (67, 0, (0, -3, -2, 2)),
        (51, 0, (0, 3, 2, 2)),
        (8, 0, (3, 3, -2, 2)),
    ),
    (
        (128, 0, (0, 0, 0, 0)),
        (73, 0, (10, -3, 2, -2)),
        (107, 0, (10, 3, -2, -2)),
        (102, 0, (0, 3, 2, 2)),
        (19, 0, (10, 3, -2, 2)),
        (67, 0, (0, -3, -2, 2)),
        (50, 0, (0, 3, -2, 2)),
        (77, 0, (10, -3, -2, -2)),
    ),
    (
        (128, 0, (0, 0, 0, 0), (4, 1, -1, 0)),
        (107, -1.32, (10, 3, -2, -2), (10, -3, 2, -2)),
        (73, -1.28, (10, -3, 2, -2), (10, 3, 2, -2)),
        (71, 0, (0, 3, 2, 2), (10, 3, -2, -2)),
        (47, 0, (0, 3, 2, 2), (10, -3, -2, 2)),
        (126, 0, (0, 3, 2, 2), (10, -3, -2, 2)),
        (99, 0, (10, -3, 2, -2), (0, 3, -2, -2)),
        (68, 0, (0, 3, -2, 2), (10, -3, -2, -2)),
        (18, 0, (4, -3, -2, 2), (0, 3, -2, 2)),
        (2, 1.16, (0, 3, 2, 2), (7, -3, 2, 2)),
        (47, -1.28, (0, 3, 2, 2), (0, 3, 2, -2)),
        (71, -1.35, (0, 3, 2, -2), (0, 3, 2, 2)),
    ),
)
UPDATES = (58, 38, 66)
DAMPING = (2.2, 1.33, 1.76)
PENALTY = [400000.0] * 3 + [
    180000.0,
    180000.0,
    120000.0,
    90000.0,
    34000.0,
    23000.0,
    23000.0,
] * 2


def _initialize(source, stage, indices, seed):
    global _PROBLEMS
    _PROBLEMS = []
    for i in indices:
        index, delta, *resets = DOMAINS[stage][i]
        profile = NOMINAL if index == 128 else CORNERS[index]
        model = build_scene(
            source, form="adaptive", radius=BALL_RADIUS + 0.001 * delta, **spec(profile)
        )
        _PROBLEMS.append(Pickup(stage, model, resets, index == 128, delta != 0, seed))


def _evaluate(weights, linearize):
    return [p.evaluate(weights, linearize) for p in _PROBLEMS]


@contextmanager
def ensemble(source, stage, workers, seed):
    """Keep the compiled MuJoCo sensitivities local to each worker."""
    count = len(DOMAINS[stage])
    with ExitStack() as stack:
        pools = [
            stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=mp.get_context("spawn"),
                    initializer=_initialize,
                    initargs=(source, stage, block, seed),
                )
            )
            for block in np.array_split(np.arange(count), min(workers, count))
        ]

        def evaluate(weights, linearize=False):
            tasks = [pool.submit(_evaluate, weights, linearize) for pool in pools]
            total = Terms(weights.size if linearize else 0)
            for job in tasks:
                for cost in job.result():
                    total.combine(cost)
            if not np.isfinite(total.loss):
                raise ArithmeticError("Nonfinite pickup objective")
            return total

        yield evaluate


def minimize(evaluate, stage, iterations):
    """Damped Gauss-Newton. Test every proposed step on the native trajectory."""
    width = pulse_map(stage).shape[-1]
    penalty = np.tile(PENALTY, width // UPPER)
    weights = np.zeros(width)
    damping = DAMPING[stage]
    best = np.inf
    failures = 0
    history = []
    for i in range(iterations):
        system = evaluate(weights, True)
        score = system.loss
        if score < best:
            best, solution = score, weights.copy()
        history.append(dict(step=i, loss=score, damping=damping))
        if i % 10 == 0:
            print(stage, i, round(score, 3), flush=True)
        if damping > 20.0:
            damping = 1.0
        for retry in range(5):
            reg = np.diag(damping * len(DOMAINS[stage]) * penalty)
            change = np.linalg.solve(system.gram + reg, -system.gradient)
            change *= min(1.0, 0.08 / max(np.max(abs(change)), 1e-16))
            expected = -2 * system.gradient @ change - change @ system.gram @ change
            if expected < 1e-8 * max(score, 1.0):
                break
            try:
                candidate = evaluate(weights + change).loss
            except UnsupportedContact:
                damping *= 8.0
                continue
            if candidate < score or (
                retry >= 2 and candidate < best * 1.009 and failures < 2
            ):
                weights += change
                ratio = max(0.4, (score - candidate) / expected)
                damping = max(0.0015, damping * max(0.27, 1.0 - (2 * ratio - 1) ** 3))
                failures = failures + 1 if candidate >= score else 0
                break
            damping *= 4.5
        else:
            if failures >= 4:
                break
            failures += 1
            damping = 0.15 * (0.5**failures)
            weights = solution + np.random.default_rng(i).normal(
                0.0, 0.00014, weights.shape
            )
            continue
        if expected < 1e-8 * max(score, 1.0):
            break
    final = evaluate(weights)
    if final.loss > best:
        weights = solution
        final = evaluate(weights)
    print(stage, "final", round(final.loss, 3), flush=True)
    return weights, dict(history=history, loss=final.loss, terms=final.groups)


def fit(source, output, workers, updates=UPDATES):
    if workers < 1 or len(updates) != 3 or min(updates) < 1:
        raise ValueError("Use a positive worker count and three positive update counts")
    if file_sha256(source) != SMOOTH_COURT_SHA256:
        raise ValueError("Supply the progressive rubber court before the pickup change")
    output.mkdir(parents=True, exist_ok=False)
    model = build_scene(source, form="adaptive")
    from embodiedforge.basketball.motion import reference

    base = reference(model)[1][:TICKS, 12:]
    seed = np.zeros_like(base)
    stages = []
    for i, steps in enumerate(updates):
        with ensemble(source, i, workers, seed) as evaluate:
            weights, info = minimize(evaluate, i, steps)
        seed = (base + seed) - base + pulse_map(i)[:, 12:] @ weights
        np.savez(output / f"stage-{i}.npz", weights=weights, delta_rad=seed)
        stages.append(info)
    # Defer the final pulse correction until the catch has begun. Blending
    # commands on [30, 70] ms limits impact for off-centre starts. Never
    # modify the state, use a grip constraint or bypass the physics step.
    start = np.load(output / "stage-1.npz")["delta_rad"]
    ramp = np.clip((np.arange(TICKS) - 15) / 20, 0.0, 1.0)
    seed = start + (ramp * ramp * (3 - 2 * ramp))[:, None] * (seed - start)
    motion = dict(
        base_sha256=file_sha256(
            files("embodiedforge.basketball").joinpath("relaxed_lift.json")
        ),
        upper_delta_urad=np.rint(seed * 1e6).astype(np.int64).tolist(),
    )
    path = output / "cradle_lift.json"
    path.write_text(json.dumps(motion, separators=(",", ":")) + "\n", encoding="utf-8")
    write_json(
        output / "run.json",
        dict(
            motion_sha256=file_sha256(path),
            court_sha256=file_sha256(source),
            updates=updates,
            versions={k: version(k) for k in ("mujoco", "casadi", "numpy", "scipy")},
            profiles=DOMAINS,
            stages=stages,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, nargs=3, default=UPDATES)
    fit(**vars(parser.parse_args()))
