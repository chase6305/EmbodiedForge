"""Train a guide-arm withdrawal and save every accepted update.

Use measured training launch states only. The new pulse is zero until motor
tick 242 and never modifies any right-arm commands. Recalibrate the aim
before deploying an updated launch policy.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from g1_contact_check import native_derivative
from g1_guide_exit_loss import Shot, design, evaluate
from g1_guide_samples import read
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
    analytic = float(linear.gradient[0] * 2.0)
    relative = abs(analytic - native) / max(1.0, abs(analytic), abs(native))
    if not np.isfinite(relative) or relative >= MAX_GRADIENT_ERROR:
        raise ArithmeticError("Guide gradient check failed")
    return dict(**info, analytic=analytic, relative=relative)


def search(pool, shots, spline, bounds, z, step, linear):
    for ridge in (max(1.6e8, 9.0e9 * (0.62**step)), 1.9e10, 1.0e11):
        reg = np.maximum(linear.gram.diagonal() * 0.000071, ridge * len(shots))
        dz = np.linalg.solve(linear.gram + np.diag(reg), -linear.gradient)
        start = min(1.0, 0.0067 / max(np.abs(spline @ dz).max(), 1.0e-13))
        for alpha in start * np.array(
            [1.0, 0.7, 0.4, 0.2, 0.10, 0.04, 0.017, 0.006, 0.002]
        ):
            weights = z + alpha * dz
            try:
                loss, metrics = evaluate(pool, shots, spline, bounds, weights, False)
            except UnsupportedContact:
                continue
            if loss.loss < linear.loss:
                return weights, loss, metrics, float(alpha)
    raise ArithmeticError(f"No decreasing guide step at update {step + 1}")


def train(teacher, samples, output, *, workers=1, steps=14):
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
    bounds = rows.bounds()
    weights = np.zeros(spline.shape[-1])
    trace = []
    history = []

    def record(step, loss, metrics, alpha):
        trace.append(weights.copy())
        history.append(dict(step=step, loss=loss.loss, alpha=alpha, **metrics))
        print(
            "Update",
            step,
            f"late contacts {metrics['hits']}, peak {metrics['max_guide']:.4f} N, minimum gap {metrics['min_gap']:.5f} mm",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step in range(steps):
            linear, stats = evaluate(pool, shots, spline, bounds, weights, True)
            if step == 0:
                record(step, linear, stats, 0.0)
            weights, loss, stats, alpha = search(
                pool, shots, spline, bounds, weights, step, linear
            )
            record(step + 1, loss, stats, alpha)
    path = output / "weights.npz"
    np.savez(path, weights=np.stack(trace), wave=spline @ weights)
    run = dict(
        kind="g1-guide-withdrawal-fit",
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
    parser.add_argument("--steps", type=int, default=14)
    train(**vars(parser.parse_args()))
