"""Train a G1 lift correction on a fixed set of native encoder histories.

Follow the contact tangent through every motor tick in the lift. A damped
least-squares step keeps near-active limits in the local model. Accept a
step only if a fresh simulation reduces the full loss. Save every accepted
weight so a film can be replayed without interpolating joint positions.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from g1_contact_check import native_derivative
from g1_pair_loss import Shot, design, evaluate
from g1_pair_samples import read
from g1_substep_release import MAX_GRADIENT_ERROR

from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def check(shot, spline):
    d = np.random.default_rng(51713).normal(size=spline.shape[-1])
    pulse = spline @ (d / np.linalg.norm(d))
    baseline = 0.0 * pulse
    linear, _, contacts = shot.run(baseline, pulse[:, :, None])

    def probe(h):
        loss, _, signature = shot.run(h * pulse, spline[:, :, :0])
        return loss.loss, signature

    info = native_derivative(probe, contacts)
    native = info["native"]
    analytic = float(linear.derivative()[0])
    relative = abs(analytic - native) / max(1.0, abs(analytic), abs(native))
    if not np.isfinite(relative) or relative >= MAX_GRADIENT_ERROR:
        raise ArithmeticError("Lift gradient check failed")
    return dict(**info, analytic=analytic, relative=relative)


def search(pool, shots, baseline, spline, z, step, linear, damping):
    for _ in range(9):
        dz, predicted = linear.solve(damping)
        start = min(1.0, 0.00265 / max(np.abs(spline @ dz).max(), 1.0e-13))
        for alpha in start * np.array([1.0, 0.62, 0.31]):
            weights = z + alpha * dz
            try:
                loss, metrics = evaluate(pool, shots, baseline, weights, False)
            except UnsupportedContact:
                continue
            if loss.loss < linear.loss:
                ratio = (linear.loss - loss.loss) / max(predicted, 1.0e-19)
                factor = 0.31 if ratio > 0.66 else 3.0 if ratio < 0.094 else 0.84
                return (
                    weights,
                    loss,
                    metrics,
                    float(alpha),
                    max(2.0e3, damping * factor),
                )
        damping *= 6.0
    raise ArithmeticError(f"No decreasing lift step at update {step + 1}")


def train(teacher, samples, output, *, workers=1, steps=13):
    if any(type(n) is not int or n <= 0 for n in (steps, workers)):
        raise ValueError("Use positive steps and workers")
    torch.set_num_threads(1)
    rows = read(teacher, samples)
    spline = design()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shared = ContactPrograms()
    shots = [Shot(rows, i, shared) for i in range(len(rows.keys))]
    derivative = check(shots[0], spline)
    damping = 3.0e7
    weights = np.zeros(spline.shape[-1])
    trace = []
    history = []

    def record(step, loss, metrics, alpha):
        trace.append(weights.copy())
        history.append(dict(step=step, loss=loss.loss, alpha=alpha, **metrics))
        print(
            "Update",
            step,
            f"weak shots {metrics['weak']}, minimum pair load {metrics['min_pair']:.6f} N, effort {metrics['max_demand']:.5f}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step in range(steps):
            linear, stats = evaluate(pool, shots, rows.baseline, weights, True)
            if step == 0:
                record(step, linear, stats, 0.0)
            weights, loss, stats, alpha, damping = search(
                pool, shots, rows.baseline, spline, weights, step, linear, damping
            )
            record(step + 1, loss, stats, alpha)
    path = output / "weights.npz"
    np.savez(path, weights=np.stack(trace), wave=spline @ weights)
    run = dict(
        kind="g1-finger-pair-fit",
        teacher=rows.teacher,
        samples=rows.sha,
        entries=len(rows.keys),
        sha256=file_sha256(path),
        history=history,
        derivative=derivative,
    )
    write_json(output / "run.json", run)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=13)
    train(**vars(parser.parse_args()))
