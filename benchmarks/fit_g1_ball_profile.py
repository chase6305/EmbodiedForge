"""Refit a cupped actor for a known ball, then test its ONNX with that same ball.

Each profile is a separate offline calibration. The four actor inputs and
the reference hold are unchanged. The simulator never estimates friction
or ball mass from the test episodes.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.cupped import stages
from embodiedforge.basketball.deploy import Deployment, export
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.motion import SPOTS, Spot
from embodiedforge.basketball.overhead import fit
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import build_scene
from embodiedforge.basketball.training import Schedule, _prepare
from embodiedforge.runtime.artifacts import write_json


def evaluate(deployed, parameters, seed, count, output):
    rng = np.random.default_rng(seed)
    locations = [
        Spot(f"holdout-{i:04d}", *pose)
        for i, pose in enumerate(
            rng.uniform([2.0, -62.0, -1.35], [3.2, 62.0, 1.35], size=(count, 3))
        )
    ]
    offsets = rng.uniform(-1, 1, size=(count, 3)) * [0.003, 0.002, 0.002]
    model = deployed.model(**parameters)
    report = {}
    with (output / "shots.jsonl").open("x", encoding="utf-8") as stream:
        for name, shots in (("fixed", SPOTS), ("placement", locations)):
            results = []
            for i, spot in enumerate(shots):
                offset = offsets[i] if name == "placement" else np.zeros(3)
                row = replay(model, spot, deployed, offset=offset).metrics
                row.update(scenario=name, offset_m=offset.tolist())
                print(json.dumps(row, allow_nan=False), file=stream)
                results.append(row)
            report[name] = summarize(results)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("initial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--mass", type=float, required=True, help="kg")
    p.add_argument("--friction", type=float, required=True)
    p.add_argument("--seed", type=int, default=71261)
    p.add_argument("--trials", type=int, default=48)
    p.add_argument("--aim", type=int, default=10)
    p.add_argument("--feedback", type=int, default=5)
    p.add_argument("--support", type=int, default=3)
    args = p.parse_args()
    if args.trials < 1:
        p.error("At least one held-out placement is required")
    torch.set_num_threads(1)
    params = dict(mass=args.mass, friction=args.friction)
    # Deployment reconstructs its normalization from the nominal court.
    # Vary only rollout physics, including the measured lead-in.
    nominal = build_scene(args.g1, form="cupped")
    actor = read_policy(nominal, args.initial)
    sim = LaunchAdjoint.build(args.g1, form="cupped", **params)
    schedule = Schedule(args.aim, args.feedback, args.support)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    record = dict(
        simulation_only=True,
        initial_sha256=actor.source_sha256,
        **params,
        seed=args.seed,
        trials=args.trials,
        form="cupped",
        court="original",
        updates=[args.aim, args.feedback, args.support],
    )
    write_json(root / "ball.json", record)
    with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:
        for stage, rows, updates in stages(schedule):
            for row in fit(actor, _prepare(sim, rows), stage, updates):
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(
                    row["stage"], row["updates"], row["predicted_mean_cm"], flush=True
                )
                write_json(root / "checkpoint.json", checkpoint(actor, nominal))
    export(root / "checkpoint.json", root / "deploy", args.g1)
    deployed = Deployment(root / "deploy")
    stats = evaluate(deployed, params, args.seed, args.trials, root)
    record.update(policy_sha256=deployed.manifest["policy_sha256"], results=stats)
    write_json(root / "summary.json", record)
    print({name: r["valid_swishes"] for name, r in stats.items()})


if __name__ == "__main__":
    main()
