"""Recalibrate the clean G1 throw on a separate grid of practice targets.

A single undisturbed pickup defines the origin in encoder space. Vary the
requested distance and lateral displacement independently. Each fit takes
two error feedback steps through the actual native release. Neither the
standard arena spots nor any validation logs enter this fit.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_hold_replay as replay
import mujoco as mj
import numpy as np
import torch
from fit_g1_near_reach import free_gap
from g1_ball_trials import unpack
from g1_contact_trials import trial_model
from g1_rise_cases import centered
from g1_substep_trials import annotate
from mujoco import rollout
from scipy.stats import qmc

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def positions(power, seed):
    """Sample a rectangular practice grid, with an unused final quarter."""
    if type(power) is not int or not 10 <= power <= 15:
        raise ValueError("Expected between 1024 and 32768 clean throws")
    x, y = qmc.Sobol(2, seed=seed).random_base2(power).T
    return np.column_stack((1.975 + 1.25 * x, (2 * y - 1) * 0.087))


def measure(pool, model, actor, history, target):
    """Replay the held motor targets, leaving fresh state on each release."""

    def batch(index):
        goals = target[index : index + 32]
        states = np.tile(history["state"], (len(goals), 1))
        observation = np.column_stack(
            (goals, np.tile(history["angles"], (len(goals), 1)))
        )
        with torch.no_grad():
            commands = actor(torch.from_numpy(observation)).float().double().numpy()
        path, _ = rollout.rollout(model, mj.MjData(model), states, commands)
        result = np.tile(history, len(goals))
        result["target"] = goals
        annotate(model, states, commands, path, 1, result)
        return result

    rows = np.concatenate(list(pool.map(batch, range(0, len(target), 32))))
    errors = 1000 * (target - rows["crossing"])
    if not np.isfinite(errors).all():
        raise ArithmeticError("Nonfinite clean crossing")
    return rows, errors


def summary(x):
    norm = np.linalg.norm(x, axis=1)
    return dict(
        shots=len(x),
        mean_mm=float(norm.mean()),
        p95_mm=float(np.quantile(norm, 0.95)),
        max_mm=float(norm.max()),
    )


@torch.no_grad()
def fit(base, output, *, workers, power=12, seed=25012, ridge=0.003):
    if type(workers) is not int or workers < 1 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Specify a positive ridge and worker count")
    deployment = Deployment(base / "deploy")
    court = deployment.model()
    teacher = read_policy(court, base / "train").eval().requires_grad_(False)
    hold = teacher.hold_feedback
    # A palm head uses the original centred controller as its teacher.
    # Fit only the new output correction in the measured palm frame.
    if teacher.palm_feedback is not None:
        hold = teacher.palm_feedback
    if hold is None or hold.centered is not None:
        raise ValueError("Use a hold policy without a clean correction")
    source = base / "deploy" / "court.xml"
    run = replay.simulate(source, deployment, centered(0))
    history = run.launch[0]
    if not np.all(run.launch["angles"] == history["angles"]) or not np.all(
        run.launch["state"] == history["state"]
    ):
        raise ArithmeticError("A clean pickup changed with the requested target")
    # Replay the checkpoint at the same measured input to catch a mismatched
    # deployment. Compare in actuator space before using its launch state.
    for row in run.launch:
        obs = np.r_[row["target"], row["angles"]]
        np.testing.assert_allclose(
            teacher(torch.from_numpy(obs[None]))[0].numpy(),
            deployment(obs),
            atol=2e-6,
            rtol=0,
        )
    hold.enable_centered()
    adjust = hold.centered
    adjust.origin.copy_(
        torch.from_numpy(history["angles"].copy())[None] - teacher.center
    )
    target = positions(power, seed)
    design = adjust.features(torch.from_numpy(target)).numpy()
    cut = 3 * len(target) // 4
    matrix = design[:cut]
    gram = matrix.T @ matrix + ridge * np.eye(matrix.shape[1])
    model = trial_model(source, unpack(history["dynamic"]), history["shift"])
    stats = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step in range(3):
            rows, error = measure(pool, model, teacher, history, target)
            score = dict(
                update=step,
                training=summary(error[:cut]),
                pilot=summary(error[cut:]),
                max_demand=float(rows["demand"].max()),
                max_speed=float(rows["speed"].max()),
                min_swept_mm=float(min(map(free_gap, rows))),
            )
            stats.append(score)
            print(score, flush=True)
            if step < 2:
                delta = error[:cut] * np.array([1.04, 1.005])
                weights = np.linalg.solve(gram, matrix.T @ delta)
                adjust.weights.add_(torch.from_numpy(weights))
    if not (
        stats[-1]["max_demand"] < 1
        and stats[-1]["max_speed"] < 1
        and stats[-1]["min_swept_mm"] > 0
    ):
        raise ArithmeticError("Clean correction violates a drive or free-arc limit")
    report = dict(
        seed=seed,
        power=power,
        ridge=ridge,
        base_policy=file_sha256(base / "deploy" / "policy.onnx"),
        base_checkpoint=file_sha256(base / "train" / "checkpoint.json"),
        history=stats,
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "train").mkdir()
    write_json(output / "train" / "checkpoint.json", checkpoint(teacher, court))
    write_json(output / "calibration.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--power", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit(args.base, args.output, workers=args.workers, power=args.power)
