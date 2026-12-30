"""Fit a bilateral wrist correction against the visible palm and thumb.

This produces a replayable history of accepted updates on training resets.
It does not export a launch controller. Recalibrate after changing the pickup
before testing complete throws.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from g1_contact_check import native_derivative
from g1_palm_inputs import PROFILES, Teacher, design
from g1_palm_loss import Shot, evaluate
from g1_substep_release import MAX_GRADIENT_ERROR

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def check(shot, basis):
    random = np.random.default_rng(23456)
    d = random.normal(size=basis.shape[-1])
    direct = basis @ (d / np.linalg.norm(d))
    wave = direct * 0
    loss, _, signature = shot.run(wave, direct[:, :, None], False)

    def probe(h):
        cost, _, active = shot.run(wave + h * direct, basis[:, :, :0], False)
        return cost.loss, active

    result = native_derivative(probe, signature, encoder_width=grip.EARLY_WIDTH)
    analytic = float(2 * loss.gradient[0])
    value = result["native"]
    relative = abs(analytic - value) / max(1.0, abs(analytic), abs(value))
    if not np.isfinite(relative) or relative >= MAX_GRADIENT_ERROR:
        raise ArithmeticError(f"Unverified pickup direction {relative}")
    return dict(**result, analytic=analytic, relative=relative)


def search(pool, shots, basis, weights, step, linear):
    """Damped Gauss-Newton step with native replay at each trial point."""
    for ridge in (max(7.4e6, 3e8 * (0.58**step)), 4.5e10, 4.0e11):
        reg = np.maximum(linear.gram.diagonal() * 0.00011, ridge * len(shots))
        delta = np.linalg.solve(linear.gram + np.diag(reg), -linear.gradient)
        peak = np.abs(basis @ delta).max()
        start = min(1.0, 0.0063 / max(peak, 1e-13))
        for fraction in (1.0, 0.72, 0.4, 0.23, 0.1, 0.05, 0.023, 0.012, 0.004, 0.001):
            alpha = start * fraction
            proposal = weights + alpha * delta
            try:
                loss, metrics = evaluate(pool, shots, basis, proposal, False, step >= 8)
            except UnsupportedContact:
                continue
            if loss.loss < linear.loss:
                return proposal, loss, metrics, alpha
    raise ArithmeticError(f"No decreasing pickup step at update {step + 1}")


def train(initial, output, *, workers=1, steps=17, continuation=None, g1=None):
    if any(type(n) is not int or n <= 0 for n in (steps, workers)):
        raise ValueError("Use positive steps and workers")
    torch.set_num_threads(1)
    initial = Path(initial)
    output = Path(output)
    lift = None if continuation is None else np.load(continuation, allow_pickle=False)
    teacher = Teacher.open(initial, lift, g1=g1)
    output.mkdir(parents=True, exist_ok=False)
    basis = design()
    shots = [Shot(teacher, i) for i in PROFILES]
    derivative = check(shots[0], basis)
    print("Relative directional error", derivative["relative"], flush=True)
    weights = np.zeros(basis.shape[-1])
    trace = []
    history = []

    def record(step, stage, loss, metrics, alpha):
        trace.append(weights.copy())
        history.append(
            dict(
                step=step,
                stage=int(stage),
                loss=loss.loss,
                alpha=float(alpha),
                **metrics,
            )
        )
        print(
            "Update",
            step,
            f"palm {metrics['mean_palm']:.4f} mm, thumb {metrics['mean_thumb']:.4f} mm, slip {metrics['mean_slide']:.3f} mm/s, peak motor fraction {metrics['max_demand']:.4f}",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step in range(steps):
            stage = step >= 8
            linear, stats = evaluate(pool, shots, basis, weights, True, stage)
            if step == 0:
                record(0, stage, linear, stats, 0.0)
            weights, loss, stats, alpha = search(
                pool, shots, basis, weights, step, linear
            )
            record(step + 1, stage, loss, stats, alpha)
    path = output / "weights.npz"
    np.savez_compressed(path, parameters=np.stack(trace), lift=teacher.lift)
    report = dict(
        kind="g1-palm-pickup",
        policy_sha256=file_sha256(teacher.bundle / "policy.onnx"),
        checkpoint_sha256=file_sha256(initial / "train/checkpoint.json"),
        court_sha256=file_sha256(teacher.bundle / "court.xml"),
        weights_sha256=file_sha256(path),
        profiles=list(PROFILES),
        gains=[s.gain for s in shots],
        derivative=derivative,
        history=history,
        release_evaluated=False,
    )
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--steps", type=int, default=17)
    parser.add_argument(
        "--continuation",
        type=Path,
        help="Optional fixed arm delta for motor ticks 140 to 164 in a 25 by 14 NPY matrix",
    )
    parser.add_argument("--g1", type=Path)
    train(**vars(parser.parse_args()))
