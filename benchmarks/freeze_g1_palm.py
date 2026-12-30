"""Freeze a native palm-pickup controller before the held-out court runs.

Keep profile membership, the force and torque summaries, and the original
deployment hashes together. No validation input is accepted at this stage.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import evaluate_g1_hold as evaluation
import g1_hold_followup as followup
import g1_palm_stress as stress
import g1_wrist_trials as wrist
import numpy as np
from g1_ball_trials import SHOTS
from g1_lift_storage import verify_samples

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def read(path):
    return json.loads(path.read_bytes())


def check_report(report, split, files, *, ball_extremes=False):
    if split not in ("train", "development"):
        raise ValueError("Cannot select a policy on validation data")
    kinds = followup.KINDS
    if split == "development":
        kinds += (*evaluation.GROUPS, *wrist.FOCUSED)
    if ball_extremes:
        kinds += stress.KINDS
    if (
        report["kind"] != "g1-continuous-hold-evaluation"
        or report["split"] != split
        or report["groups"] != evaluation.select(split, kinds)
        or report["limit"] is not None
        or report["dt"] != DT
        or report["substeps"] != 1
        or report["threshold_n"] != THRESHOLD_N
        or report["policy"] != files["policy.onnx"]
        or report["files"] != files
        or set(report["sha256"]) != set(kinds)
        or set(report["details"]) != set(kinds)
        or not report["keep_launch"]
        or "guide_recontact" not in report["total"]["failures"]
    ):
        raise ValueError(f"Wrong policy, profiles or clock in {split}")


def measured(folder, split, files, *, ball_extremes=False):
    report = read(folder / "run.json")
    check_report(report, split, files, ball_extremes=ball_extremes)
    config = read(folder / "selection.json")
    if config != {
        k: v for k, v in report.items() if k not in {"sha256", "details", "total"}
    }:
        raise ValueError("Evaluation no longer matches its selected profiles")
    groups = []
    for kind, ids in report["groups"].items():
        path = folder / (kind + ".npy")
        verify_samples(path, report["sha256"][kind])
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        scores = data["score"].copy()
        del data
        if (
            scores.shape != (len(ids), SHOTS)
            or evaluation.summary(scores) != report["details"][kind]
        ):
            raise ValueError(f"Changed measurements for {kind}")
        groups.append(scores.ravel())
    if evaluation.summary(np.concatenate(groups)) != report["total"]:
        raise ValueError("Changed aggregate measurements")
    return report


def freeze(root, train, development, *, ball_extremes=False):
    entry = root / "entry"
    output = root / "frozen.json"
    if output.exists() or (entry / "validation").exists():
        raise FileExistsError("Choose a new release before validation")
    deploy = entry / "deploy"
    files = evaluation.identity(deploy)
    policy = files["policy.onnx"]
    manifest = read(deploy / "manifest.json")
    checkpoint = file_sha256(entry / "train/checkpoint.json")
    arena = read(entry / "arena/run.json")
    if (
        manifest["checkpoint_sha256"] != checkpoint
        or manifest["policy_sha256"] != policy
        or arena["policy_sha256"] != policy
        or arena["court"] != "arena"
        or manifest["court_sha256"] != files["court.xml"]
        or not manifest["simulation_only"]
    ):
        raise ValueError("Deployment identity or nominal arena changed")
    for item in arena["recordings"].values():
        verify_samples(entry / "arena" / item["file"], item["sha256"])
    training = measured(train, "train", files, ball_extremes=ball_extremes)
    dev = measured(development, "development", files, ball_extremes=ball_extremes)
    if (
        training["mesh_sha256"] != dev["mesh_sha256"]
        or evaluation.identity(deploy) != files
    ):
        raise ValueError("Different meshes or policy during calibration")
    for folder, report in (("training", training), ("development", dev)):
        target = entry / folder
        target.mkdir(exist_ok=True)
        write_json(target / "run.json", report)
        write_json(
            target / "selection.json",
            read((train if folder == "training" else development) / "selection.json"),
        )
    paths = [entry / "calibration.json"]
    if ball_extremes:
        fields = entry / "load.npz"
        source = read(paths[0])
        if (
            source["kind"] != "g1-finger-contact-calibration"
            or source["checkpoint_sha256"] != checkpoint
            or source["load_sha256"] != file_sha256(fields)
            or source["policy_sha256"] != policy
        ):
            raise ValueError("Different load feedback or deployment in calibration")
        paths.append(fields)
    for name in ("train", "deploy", "arena", "training", "development"):
        paths.extend(sorted(p for p in (entry / name).iterdir() if p.is_file()))
    hashes = {str(p.relative_to(entry)): file_sha256(p) for p in paths}
    if hashes["train/checkpoint.json"] != checkpoint or any(
        hashes["deploy/" + k] != v for k, v in files.items()
    ):
        raise ValueError("Input changed during freeze")
    write_json(
        output,
        dict(
            kind="g1-finger-contact-release"
            if ball_extremes
            else "g1-palm-pickup-release",
            date=datetime.now(timezone.utc).isoformat(),
            policy_sha256=policy,
            checkpoint_sha256=checkpoint,
            source_dt=DT,
            bundle=hashes,
            training=training["total"],
            development=dev["total"],
        ),
    )
    print(file_sha256(output), policy, checkpoint, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("development", type=Path)
    parser.add_argument(
        "--ball-extremes",
        action="store_true",
        help="Require calibrated load feedback and both radius extremes on both splits",
    )
    freeze(**vars(parser.parse_args()))
