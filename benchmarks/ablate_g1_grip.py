"""Isolate the effect of encoder history with the same adaptive ONNX actor.

Freeze only the encoder features to one nominal lift. Replay the exact
conditions of the paired evaluation, keeping targets and physics variable.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import stream

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


class FixedHistory(Deployment):
    def __init__(self, directory):
        super().__init__(directory)
        if self.form != "adaptive":
            raise ValueError("An adaptive encoder deployment is required")
        baseline = replay(self.model(), Spot("nominal", 2.6, 0.0))
        self.fixed = grip_history.measure(baseline.states[:, 7:36], first_step=0)
        self.calls = 0

    def __call__(self, observation):
        self.calls += 1
        return super().__call__(np.concatenate([observation[:2], self.fixed]))


def evaluate(bundle, transfer, output):
    actor = FixedHistory(bundle)
    source = transfer / "shots.jsonl"
    paired = json.loads((transfer / "summary.json").read_bytes())
    digest = actor.manifest["policy_sha256"]
    if (
        paired["adaptive"]["policy_sha256"] != digest
        or file_sha256(source) != paired["shots_sha256"]
    ):
        raise ValueError("A matched set of paired shots and policy is required")
    if paired["mujoco"] != mj.__version__ or paired["court"] != "original":
        raise ValueError("Replay on the same court and simulator version")
    output.mkdir(parents=True, exist_ok=False)
    results = []
    path = output / "shots.jsonl"
    with source.open() as inputs, path.open("x", encoding="utf-8") as out:
        for line in inputs:
            original = json.loads(line)
            if original["form"] != actor.form:
                continue
            spot = Spot(
                original["name"],
                original["distance"],
                original["angle"],
                original["aim_error"],
            )
            result = stream(
                actor,
                spot,
                mass=original["mass_kg"],
                friction=original["friction"],
                delay=original["delay_ticks"],
                offset=np.asarray(original["offset_m"]),
            )
            print(json.dumps(result, allow_nan=False), file=out)
            results.append(result)
    if actor.calls != len(results) or len(results) != paired["trials"]:
        raise ValueError("Expected one policy call per paired sample")
    report = {
        "mujoco": mj.__version__,
        "policy_sha256": digest,
        "transfer_sha256": paired["shots_sha256"],
        "shots_sha256": file_sha256(path),
        "fixed_history_rad": actor.fixed.tolist(),
        "fixed": {
            **summarize(results),
            "shots_with_contact_breaks": sum(
                any(r["hands"][s]["contact_breaks"] for s in SIDES) for r in results
            ),
            "max_state_error": max(r["stream_max_state_error"] for r in results),
        },
        "measured": paired["adaptive"],
    }
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "transfer", "output"):
        parser.add_argument(key, type=Path)
    report = evaluate(**vars(parser.parse_args()))
    print({k: report[k]["valid_swishes"] for k in ("fixed", "measured")})
