"""Fit the adaptive G1 arm return using native contact sensitivities.

Start with one common leg and waist motion. Then learn an affine correction
from commanded forward distance on additional training resets. The motor
commands up to the end of the throw and both arm paths remain fixed.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from evaluate_g1_hold import identity
from g1_arm_return_loss import TICKS, Shot, basis, initial, policy
from g1_arm_return_samples import hold, pickup, read_samples, summary
from g1_contact_loss import NormalEquations
from scipy.linalg import cho_factor, cho_solve

from embodiedforge.basketball.arm_return import LENGTH, range_gain
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import reference
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def worlds(actor, source, cases, base):
    """Compile the contact functions once, with private data for each case."""
    programs = ContactPrograms()
    rows = {}
    result = []
    for kind, index, slot in cases:
        key = kind, index
        if key not in rows:
            rows[key] = pickup(actor, source, kind, index)
        m, states, commands, trial = rows[key]
        np.testing.assert_array_equal(commands, base)
        gain = range_gain(trial.targets[slot, 0])
        result.append((Shot(m, states[slot], programs), np.array([1.0, gain])))
    return result


def evaluate(pool, cases, template, weights, *, diff=True):
    b = basis()

    def simulate(case):
        world, c = case
        w = weights if weights.ndim == 1 else c @ weights
        ctrl = template + b @ w
        loss, tape = world.evaluate(ctrl, b if diff else None)
        stats = None
        if diff:
            poses, stats = hold(world.m, np.r_[0.0, world.x][None], ctrl[None, :LENGTH])
            np.testing.assert_allclose(
                poses[0, : len(TICKS)], tape.states, atol=5.0e-9, rtol=1e-9
            )
        return loss, c, stats

    size = weights.size
    rows = []
    if weights.ndim == 1:
        total, _, stats = simulate(cases[0])
        rows.append(stats)
    else:
        total = NormalEquations(size if diff else 0)
        count = len(cases)
        for term, c, stats in pool.map(simulate, cases):
            total.loss += term.loss / count
            if diff:
                total.gradient += np.kron(c, term.gradient) / count
                total.gram += np.kron(np.outer(c, c), term.gram) / count
                rows.append(stats)
    total.add(weights, 0.27, np.eye(size) if diff else None)
    return total, summary(
        {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    ) if diff else None


def probe(weights, linear, objective, seed):
    direction = np.random.default_rng(seed).normal(size=weights.shape)
    direction /= np.linalg.norm(direction)
    h = 1e-5
    analytic = float(linear.gradient @ direction.ravel())
    # NormalEquations returns ||r||² while the stored derivative is J.T @ r.
    native = (
        objective(weights + h * direction) - objective(weights - h * direction)
    ) / (4 * h)
    relative = abs(native - analytic) / max(abs(native), abs(analytic), 1e-8)
    if not np.isfinite(relative) or relative >= 1e-4:
        raise ArithmeticError("Arm return directional derivative failed")
    return dict(
        analytic=analytic, native=native, relative=relative, epsilon=h, seed=seed
    )


def solve(pool, cases, template, weights, steps):
    seed = weights.ndim == 1
    damping = 0.15 if seed else 0.08

    def objective(x):
        return evaluate(pool, cases, template, x, diff=False)[0].loss

    trace = []
    history = []
    alpha = None
    for step in range(steps + 1):
        linear, metrics = evaluate(pool, cases, template, weights)
        if step == 0:
            check = probe(weights, linear, objective, 456738 if seed else 1148)
        trace.append(weights)
        history.append(
            dict(step=step, alpha=alpha, squared_loss=linear.loss, hold=metrics)
        )
        print(
            "seed" if seed else "distance",
            step,
            linear.loss,
            metrics["passed"],
            metrics["peak_rest_speed_m_s"],
            flush=True,
        )
        if step == steps:
            break
        update = cho_solve(
            cho_factor(linear.gram + damping * np.eye(weights.size)), -linear.gradient
        ).reshape(weights.shape)
        for alpha in 2.0 ** (-np.arange(9)):
            proposal = weights + alpha * update
            if objective(proposal) < linear.loss:
                weights = proposal
                break
        else:
            raise ArithmeticError(f"No decreasing return step at {step + 1}")
    return np.stack(trace), dict(derivative=check, damping=damping, history=history)


def train(bundle, samples, output, *, workers=1):
    if type(workers) is not int or workers < 1:
        raise ValueError("Use a positive worker count")
    torch.set_num_threads(1)
    bundle = Path(bundle)
    samples = Path(samples)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    keys = read_samples(samples)
    files = identity(bundle)
    actor = Deployment(bundle)
    if actor.form != "adaptive" or actor.recovery is not None:
        raise ValueError("Start from an adaptive deployment without an arm return")
    model = actor.model()
    base = reference(model)[1]
    template = initial(base)
    cases = worlds(actor, bundle / "court.xml", [keys["seed"], *keys["distance"]], base)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        seed, a = solve(pool, cases[:1], template, np.zeros(basis().shape[-1]), 7)
        zero = np.stack((seed[-1], np.zeros_like(seed[-1])))
        distance, b = solve(pool, cases[1:], template, zero, 5)
    recovery = policy(base, distance[-1])
    recovery.check(model)
    cp = actor.manifest["checkpoint_sha256"]
    payload = recovery.payload(cp)
    if files != identity(bundle) or keys != read_samples(samples):
        raise ValueError("Training inputs changed")
    output.mkdir(parents=True)
    (output / "recovery.npz").write_bytes(payload)
    np.savez_compressed(output / "weights.npz", seed=seed, distance=distance)
    write_json(output / "samples.json", keys)
    report = dict(
        kind="basketball-recovery-apg",
        status="complete",
        contract=recovery.contract,
        checkpoint_sha256=cp,
        files=files,
        split="train",
        fitted_steps=len(TICKS) - 1,
        weights_sha256=file_sha256(output / "weights.npz"),
        recovery_sha256=file_sha256(output / "recovery.npz"),
        samples_sha256=file_sha256(output / "samples.json"),
        seed=a,
        distance=b,
    )
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "samples", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    print(train(**vars(parser.parse_args()))["recovery_sha256"])
