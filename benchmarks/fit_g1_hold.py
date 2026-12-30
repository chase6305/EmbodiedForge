"""Reproduce the first APG stage of the continuous G1 fingertip hold.

Training keeps the starting release fixed and runs until motor tick 242.
The output includes a checkpoint and the exact sequence of accepted lift
weights for render_g1_hold_history. Deployment needs a separate closed
loop evaluation with the new measured encoder histories.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_arm_balance as balance
import g1_arm_handoff as arm
import g1_hold_history as replay
import g1_hold_loss as objective
import numpy as np
import torch
from fit_g1_distal_policy import save
from g1_contact_check import native_derivative
from g1_lift_storage import verify_samples
from g1_substep_release import MAX_GRADIENT_ERROR

from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def check(batch, basis, random):
    """Compare one native directional derivative with fixed contact identities."""
    direction = random.normal(size=basis.shape[-1])
    direction /= np.linalg.norm(direction)
    wave = basis @ direction
    row = batch.rows[0]
    linear, _, contact = batch.simulate(row, wave * 0, wave[..., None])

    def probe(h):
        loss, _, signature = batch.simulate(row, wave * h, basis[:, :, :0])
        return loss.loss, signature

    result = native_derivative(probe, contact)
    analytic = float(2 * linear.gradient[0])
    native = result["native"]
    error = abs(analytic - native) / max(abs(analytic), abs(native), 1)
    if not np.isfinite(error) or error > MAX_GRADIENT_ERROR:
        raise ArithmeticError(f"Native hold derivative differs by {error:.6g}")
    return dict(**result, analytic=analytic, relative_error=error)


def acceptable(row):
    """Hard checks on the actual motor-queue simulation after a proposal."""
    return (
        row["min_arm"] >= 0.89
        and row["min_guard"] >= 0.2
        and row["max_speed"] < 0.98
        and row["max_demand"] < 0.99
        and row["min_late"] >= 0.113
        and row["min_hand"] >= 1.5
        and row["min_sole"] >= 9
    )


def propose(pool, batches, basis, parameters, cost, damping):
    # Outside [140, 220) the lift pulse is identically zero. The release
    # already fitted by the teacher is unchanged.
    matrix = basis[:, arm.ARM].reshape(-1, len(parameters))
    current = matrix @ parameters
    for _ in range(5):
        hessian = cost.gram + np.diag(damping * (cost.gram.diagonal() + 8e7) + 2e5)
        change = balance.direction(hessian, cost.gradient, matrix, current)
        for alpha in (1.0, 0.63, 0.35, 0.18, 0.08, 0.035, 0.012, 0.004):
            trial = parameters + alpha * change
            try:
                result, after = objective.evaluate(
                    pool, batches, basis, trial, linearize=False
                )
            except UnsupportedContact:
                continue
            if acceptable(after) and result.loss <= cost.loss * (1 - 1e-7):
                multiplier = 0.45 if alpha >= 0.35 else 2.5
                damping = np.clip(damping * multiplier, 5e-7, 0.2)
                return trial, damping, dict(scale=alpha, loss=result.loss, **after)
        damping *= 6
    raise ArithmeticError("No feasible APG descent direction for the hold")


def optimize(pool, batches, basis, steps):
    parameters = np.zeros(basis.shape[-1])
    weights = [parameters]
    initial, start = objective.evaluate(
        pool, batches, basis, parameters, linearize=False
    )
    training = [dict(step=0, loss=initial.loss, **start)]
    damping = 0.0002
    for step in range(1, steps + 1):
        cost, _ = objective.evaluate(pool, batches, basis, parameters, linearize=True)
        previous = training[-1]["loss"]
        if not np.isclose(cost.loss, previous, rtol=1e-7, atol=1e-9):
            raise ArithmeticError("Native hold cost changed on replay")
        parameters, damping, stats = propose(
            pool, batches, basis, parameters, cost, damping
        )
        weights.append(parameters)
        training.append(dict(step=step, **stats))
        print(
            f"APG {step}/{steps}  gap {stats['max_gap']:.4f} mm  "
            f"pair {2 * stats['mean_roll']:.3f} ms  demand {stats['max_demand']:.4f}",
            flush=True,
        )
    return np.stack(weights), training


def train(initial, output, *, workers=1, steps=25):
    if min(steps, workers) <= 0:
        raise ValueError("Use positive APG steps and worker count")
    initial, output = Path(initial), Path(output)
    bundle = initial / "deploy"
    checkpoint = initial / "train" / "checkpoint.json"
    teacher = Deployment(bundle)
    model = teacher.model()
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    verify_samples(checkpoint, manifest["checkpoint_sha256"])
    actor = read_policy(model, initial / "train").eval().requires_grad_(False)
    if (
        getattr(actor, "handoff_wave", None) is None
        or actor.support_feedback is None
        or not actor.calibrated_rubber
        or actor.support_feedback.waves.shape[1] < arm.STEPS
    ):
        raise ValueError("Expected the calibrated two-arm rubber-hand teacher")
    output.mkdir(parents=True, exist_ok=False)
    basis = objective.design()
    programs = ContactPrograms()
    batches = [
        objective.Batch(bundle / "court.xml", teacher, programs, group)
        for group in objective.CASES
    ]
    random = np.random.default_rng(20261229)
    checks = [
        dict(group=objective.CASES[i], **check(batches[i], basis, random))
        for i in (0, 2, 3)
    ]
    print("Relative gradient errors", [s["relative_error"] for s in checks], flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        weights, training = optimize(pool, batches, basis, steps)

    archive = output / "history"
    archive.mkdir()
    path = archive / "weights.npz"
    np.savez_compressed(path, parameters=weights)
    report = dict(
        cases=objective.CASES,
        weights_sha256=file_sha256(path),
        teacher_sha256=file_sha256(bundle / "policy.onnx"),
        training=training,
    )
    write_json(archive / "history.json", report)
    # Re-measure all accepted steps through MuJoCo's independent read-only
    # contact sensors. This checks the motor lag and the time of each force.
    _, replayed = replay.history(initial, archive)
    wave = basis @ weights[-1]
    actor.support_feedback.waves[0, -arm.STEPS :, 3:] += torch.from_numpy(
        wave[: arm.STEPS, arm.ARM]
    )
    train_dir = output / "train"
    train_dir.mkdir()
    save(
        train_dir,
        actor,
        model,
        dict(
            kind="g1-continuous-hold-apg",
            stage=1,
            steps=steps,
            teacher_sha256=report["teacher_sha256"],
            initial_checkpoint_sha256=manifest["checkpoint_sha256"],
            weights_sha256=report["weights_sha256"],
            checks=checks,
            replay=replayed,
            fixed_launch=True,
            release_evaluated=False,
        ),
    )
    return replayed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = train(args.initial, args.output, steps=args.steps, workers=args.workers)
    print(result[-1])
