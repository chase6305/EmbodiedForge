"""Replay each accepted pressure update before refitting the inverse aim.

This panel uses reproducible diagnostic trials on the physical court. The
restored teacher and all arm snapshots see the same targets, encoder noise
and motor delays. With --deployment, also measure the matching ONNX and
integrate both fingertip paths on each stage's native contact velocity.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import g1_pad_motion as motion
import numpy as np
import torch
from evaluate_g1_ball_transfer import rollout
from evaluate_g1_drive_transfer import cases
from fit_g1_ball_inverse import install_pressure
from g1_finger_loads import PUSH, finger_loads
from record_g1_response import metrics

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.control import ShotController
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import DT, ArmDynamics
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

DURATION = round((PUSH[1] - PUSH[0]) * DT * 1000)


class Snapshot:
    """Expose a frozen PyTorch snapshot through the streaming controller."""

    def __init__(self, deployed, policy):
        self.form = deployed.form
        self.model = deployed.model
        self.policy = policy

    def controller(self, target):
        return ShotController(self.model(), target, self.policy.act)


class MatchedPickup(Snapshot):
    """Keep ONNX pickup commands identical across the traction comparison.

    Small differences in the float32 pickup graph alter later contacts.
    Reuse the teacher's pickup graphs for every PyTorch release snapshot.
    The final deployment is always measured end to end separately.
    """

    def __init__(self, deployed, policy):
        super().__init__(deployed, policy)
        self.support_feedback = deployed.support_feedback
        self.support_window = deployed.support_window
        self.lift_feedback = deployed.lift_feedback
        self.support_action = deployed.support_action
        self.early_action = deployed.early_action

    def __call__(self, observation):
        return self.policy.act(observation)

    def controller(self, target):
        return ShotController(self.model(), target, self)


def restore(teacher, pulses):
    world = Deployment(teacher / "deploy")
    actor = read_policy(world.model(), teacher / "train").eval().requires_grad_(False)
    run = json.loads((pulses / "run.json").read_bytes())
    if (
        run["kind"] != "g1-pad-pressure"
        or run["teacher_sha256"] != actor.source_sha256
        or run["court_sha256"] != world.manifest["court_sha256"]
        or run["teacher_sha256"] != world.manifest["checkpoint_sha256"]
        or actor.ball_response is None
        or actor.ball_response.arm.count_nonzero()
        or not run["stages"]
    ):
        raise ValueError("Pressure snapshots need the original fixed-arm teacher")
    install_pressure(actor.ball_response, pulses, run["pressure_sha256"])
    if "traction_from" in run:
        from fit_g1_pad_pressure import restore_anchor

        restore_anchor(pulses, run, actor)
    snapshot = MatchedPickup if "traction_from" in run else Snapshot
    actors = [snapshot(world, deepcopy(actor))]
    steps = [run["stages"][0]["history"][0]["initial_loss"]]
    for i, entry in enumerate(run["stages"]):
        data = pulses / f"arm-{i}.npy"
        step = entry["history"][0]
        if (
            file_sha256(data) != entry["sha256"]
            or step["updates"] != i + 1
            or not 0 <= step["loss"] < steps[-1]
        ):
            raise ValueError("Pressure updates must be accepted steps in order")
        w = np.load(data, allow_pickle=False)
        arm = actor.ball_response.arm
        if w.shape != tuple(arm.shape) or not np.isfinite(w).all():
            raise ValueError("Invalid pressure pulse weights")
        arm.copy_(torch.from_numpy(w))
        actors.append(snapshot(world, deepcopy(actor)))
        steps.append(step["loss"])
    return actors, steps, run


def check_final(actors, root):
    """Check that the deployed inverse kept the exact fitted arm and sensors."""
    deployed = json.loads((root / "deploy/manifest.json").read_bytes())
    final = read_policy(actors[0].model(), root / "train")
    reference = actors[-1].policy.ball_response
    if (
        final.source_sha256 != deployed["checkpoint_sha256"]
        or final.ball_response is None
        or final.ball_response.pressure is None
        or (final.ball_response.forecast is None) != (reference.forecast is None)
        or (
            reference.forecast is not None
            and not all(
                torch.equal(a, b)
                for a, b in zip(
                    reference.forecast.parameters(),
                    final.ball_response.forecast.parameters(),
                    strict=True,
                )
            )
        )
        or not all(
            torch.equal(
                getattr(final.ball_response, key),
                getattr(reference, key),
            )
            for key in ("pressure", "arm", "radius", "auxiliary")
        )
    ):
        raise ValueError("The final inverse must retain the fitted arm")


def shoot(model, trial):
    options = dict(trial)
    spot = Spot(**options.pop("spot"))
    options["dynamics"] = ArmDynamics(**options["dynamics"])
    options["rubber"] = RubberDynamics(**options["rubber"])
    return rollout(model, spot, court="arena", **options)[0]


def measure(shot, trial):
    scores = metrics(shot, trial)
    load = finger_loads(shot.hand_region_loads_n, scores["release_s"], trial["delay"])
    return {
        k: scores[k] for k in ("swish", "valid", "free_radial_cm", "contact_breaks")
    } | load


def summarize(rows):
    return dict(
        full=sum(r["push_pair_ms"] == DURATION for r in rows),
        worst_ms=min(r["push_pair_ms"] for r in rows),
        min_n=min(r["min_weaker_finger_n"] for r in rows),
        peak_n=max(r["right_peak_digit_n"] for r in rows),
        valid_swishes=sum(r["valid"] and r["swish"] for r in rows),
    )


def select(rows):
    """Choose the teacher's shortest shared push, breaking ties by peak load."""
    return min(
        range(len(rows)),
        key=lambda i: (rows[i]["push_pair_ms"], -rows[i]["right_peak_digit_n"]),
    )


def deployed_trials(root, trials, actor, teacher):
    """Bind every ONNX row to the existing independent pressure comparison."""
    path = root / "tight/pairs.jsonl"
    summary = json.loads((root / "tight/summary.json").read_bytes())
    before = json.loads((teacher / "deploy/manifest.json").read_bytes())
    if (
        summary["pairs_sha256"] != file_sha256(path)
        or summary["trials"] != len(trials)
        or summary["current"]["policy_sha256"] != actor.manifest["policy_sha256"]
        or summary["previous"]["policy_sha256"] != before["policy_sha256"]
        or summary["court"] != "arena"
        or actor.manifest["court_sha256"] != before["court_sha256"]
        or actor.manifest["contract"] != before["contract"]
    ):
        raise ValueError("Expected the final pressure pair on the same physical court")
    with path.open() as stream:
        table = [json.loads(row) for row in stream]
    if trials != [r["trial"] for r in table]:
        raise ValueError("The deployment must face exactly the same pressure trials")
    return table, summary["pairs_sha256"]


def record(
    teacher, pulses, output, count=128, seed=2346915, workers=1, deployment=None
):
    if min(count, workers) < 1:
        raise ValueError("Use positive trial and worker counts")
    torch.set_num_threads(1)
    actors, losses, run = restore(teacher, pulses)
    trials = list(
        cases(
            seed, count, response="pad-random", radius_jitter_mm=1.5, rubber_jitter=0.04
        )
    )
    if deployment is not None:
        if "traction_from" not in run or deployment.name != "deploy":
            raise ValueError(
                "Pad path replay needs the matched pressure refinement and deploy folder"
            )
        final = Deployment(deployment)
        check_final(actors, deployment.parent)
        pairs, pairs_sha256 = deployed_trials(deployment.parent, trials, final, teacher)
    output.mkdir(parents=True, exist_ok=False)

    def sequence(trial):
        result, readings = [], []
        if deployment is not None:
            world = motion.rigid_model(final, trial)
        stop = grip.START + trial["delay"] + 1
        prefix = None
        for actor in actors:
            shot = shoot(actor, trial)
            if prefix is None:
                prefix = shot.states[:stop].copy()
            np.testing.assert_array_equal(shot.states[:stop], prefix)
            result.append(measure(shot, trial))
            if deployment is not None:
                readings.append(motion.measure(world, shot, trial["delay"])[0])
        if deployment is not None:
            shot = shoot(final, trial)
            np.testing.assert_array_equal(shot.states[:stop], prefix)
            readings.append(motion.measure(world, shot, trial["delay"])[0])
        return result, readings

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = []
        for i in range(0, count, 16):
            results.extend(pool.map(sequence, trials[i : i + 16]))
            print(f"pressure replay {len(results)}/{count}", flush=True)
    history = []
    scores, measured = zip(*results, strict=True)
    extra = {}
    if deployment is not None:
        table = list(zip(*measured, strict=True))
        for row, pair in zip(table[-1], pairs, strict=True):
            if row["handoff"] != pair["handoff"]["current"]:
                raise ValueError("ONNX handoff differs from independent trial replay")
        extra["motion"] = dict(
            pickup="teacher-onnx",
            policy_sha256=final.manifest["policy_sha256"],
            pairs_sha256=pairs_sha256,
            table=table,
            groups=[motion.aggregate(row) for row in table],
            selection=motion.select(table),
        )
    for k, rows in enumerate(zip(*scores, strict=True)):
        summary = summarize(rows)
        history.append(dict(step=k, loss=losses[k], shots=rows, summary=summary))
        print(k, summary, flush=True)
    write_json(
        output / "run.json",
        dict(
            kind="g1-pressure-snapshots",
            trials=trials,
            seed=seed,
            history=history,
            selected=select(history[0]["shots"]),
            selection="shortest original shared propulsion, then largest original peak",
            pressure_run_sha256=file_sha256(pulses / "run.json"),
            pulses_sha256=run["stages"][-1]["sha256"],
            pressure_sha256=run["pressure_sha256"],
            teacher_sha256=run["teacher_sha256"],
            court_sha256=run["court_sha256"],
            training_shots=run["stages"][0]["history"][0]["batch"],
            **extra,
            **(
                {"traction_from": run["traction_from"]}
                if "traction_from" in run
                else {}
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--seed", type=int, default=2346915)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--deployment", type=Path)
    record(**vars(p.parse_args()))
