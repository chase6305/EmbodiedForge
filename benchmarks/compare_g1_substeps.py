"""Compare complete 500 Hz ONNX shots at three physical integration rates.

Pair profiles by the actual disturbances. Require the entire original-clock
state and command sequences to match. Report lost swishes, body contacts
and motor saturation alongside any improvement in free-flight aim.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_substeps import FACTORS, sample, summarize

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SERIES = ("nominal", "random", "boundary")


def read(directory, actor, label):
    report = json.loads((directory / "run.json").read_bytes())
    data = directory / "shots.jsonl"
    fields = dict(
        kind="g1-integration-substeps",
        policy_sha256=actor.manifest["policy_sha256"],
        court_sha256=actor.manifest["court_sha256"],
        court="original",
        mujoco=mj.__version__,
        sample=label,
        control_dt_s=DT,
        shots_sha256=file_sha256(data),
    )
    if report.get("recovery_sha256") != actor.manifest.get("recovery", {}).get(
        "sha256"
    ):
        raise ValueError("Mismatched post-release controller")
    if label not in SERIES or any(report.get(k) != v for k, v in fields.items()):
        raise ValueError("Mismatched integration run or shot file")
    with data.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    seed = report["seed"]
    if not rows or (seed is None) != (label == "nominal"):
        raise ValueError("Missing shot set or unexpected seed")
    count = 0 if seed is None else len(rows)
    expected = sample(count, seed, label == "boundary")
    for i, (row, trial) in enumerate(zip(rows, expected, strict=True)):
        if (
            row["index"] != i
            or trial != row["trial"]
            or set(row["factors"]) != {str(k) for k in FACTORS}
        ):
            raise ValueError(f"Incorrect integration case {i}")
    factors = {
        str(k): dict(dt_s=DT / k, **summarize([row["factors"][str(k)] for row in rows]))
        for k in FACTORS
    }
    if factors != report["factors"]:
        raise ValueError("The shot metrics disagree with the integration report")
    return rows, report


def paired(left, right):
    """Report both directions of any status change, even for equal totals."""
    if not left or len(left) != len(right):
        raise ValueError("Use two equal nonempty sets of integration shots")
    for i, (before, after) in enumerate(zip(left, right, strict=True)):
        if before["trial"] != after["trial"] or before["index"] != after["index"]:
            raise ValueError(f"Unpaired initial conditions at {i}")
        for key in ("states_sha256", "commands_sha256"):
            a, b = before["factors"]["1"][key], after["factors"]["1"][key]
            if len(a) != 64 or a != b:
                raise ValueError(
                    f"Original integration trajectory changed at {i} for {key}"
                )
        if before["factors"]["1"] != after["factors"]["1"]:
            raise ValueError(f"Original integration metrics changed at {i}")

    return outcome_changes(left, right, FACTORS)


def outcome_changes(left, right, factors):
    """Compare requested solver clocks for two policies on matched trials."""
    if not left or len(left) != len(right):
        raise ValueError("Use two equal nonempty sets of integration shots")
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        if a["trial"] != b["trial"] or a["index"] != b["index"]:
            raise ValueError(f"Unpaired initial conditions at {i}")
    results = {}
    for factor in factors:
        key = str(factor)
        changes = []
        lost, gained, saturated, recovered = [], [], [], []
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            x, y = a["factors"][key], b["factors"][key]
            if x["swish"] != y["swish"]:
                (lost if x["swish"] else gained).append(i)
            if (x["saturated_ms"] > 0) != (y["saturated_ms"] > 0):
                (recovered if x["saturated_ms"] > 0 else saturated).append(i)
            if x["free_radial_cm"] is not None and y["free_radial_cm"] is not None:
                changes.append((10 * (y["free_radial_cm"] - x["free_radial_cm"]), i))
        results[key] = dict(
            lost_swishes=lost,
            gained_swishes=gained,
            new_saturations=saturated,
            cleared_saturations=recovered,
            matched_crossings=len(changes),
            mean_change_mm=float(np.mean([v for v, _ in changes])) if changes else None,
            biggest_reduction=min(changes, default=None),
            biggest_increase=max(changes, default=None),
        )
    return results


def compare(initial, refined, output, series):
    if (
        not series
        or len(series) != len(set(series))
        or not set(series).issubset(SERIES)
    ):
        raise ValueError("Select distinct integration audits")
    first, last = (Deployment(root / "deploy") for root in (initial, refined))
    meta = json.loads((refined / "train/run.json").read_bytes())
    if (
        meta.get("kind") != "g1-substep-correction"
        or meta["checkpoint_sha256"] != last.manifest["checkpoint_sha256"]
        or first.manifest["court_sha256"] != last.manifest["court_sha256"]
        or any(
            meta["teacher"][k] != first.manifest[k]
            for k in ("policy_sha256", "checkpoint_sha256", "court_sha256")
        )
    ):
        raise ValueError("Use a correction and its recorded teacher on the same court")
    sets = {}
    for name in series:
        left, a = read(initial / "integration" / name, first, name)
        right, b = read(refined / "integration" / name, last, name)
        sets[name] = dict(
            teacher=a,
            policy=b,
            changes=paired(left, right),
            matching_base_trajectories=len(left),
        )
    result = dict(
        kind="g1-substep-study",
        training_sha256=file_sha256(refined / "train/run.json"),
        sets=sets,
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("initial", "refined", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("series", choices=SERIES, nargs="+")
    for name, group in compare(**vars(parser.parse_args()))["sets"].items():
        print(name, group["matching_base_trajectories"], "unchanged 2 ms trajectories")
        for report in group["policy"]["factors"].values():
            print(
                report["dt_s"],
                "s",
                report["swishes"],
                "/",
                report["shots"],
                "swishes",
                report["saturated_shots"],
                "with saturation",
            )
