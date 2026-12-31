"""Verify the wrist feedback experiment and assemble a local replay bundle."""

import argparse
import tempfile
from pathlib import Path

import torch
from package_g1_distal import geometry_source
from package_g1_entry import package, studies, traces
from review_g1_shot import check, read
from review_g1_wrist_feedback import GROUPS, page, session

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, RUBBER_CAPSULES_SHA256


def check_timing(report, parity, frozen):
    """Reject a three-decision CSV or a partial auxiliary graph comparison."""
    windows = grip.PREPARED_SUPPORT, grip.WRIST, grip.LIFT
    decisions = [w.readout for w in windows] + [grip.READOUT]
    commands = [w.feedback_start for w in windows] + [grip.START]
    if (
        report["decision_ticks"] != decisions
        or report["command_ticks"] != commands
        or report["policy_sha256"] != frozen["policy_sha256"]
        or parity["kind"] != "g1-pickup-graph-parity"
        or parity["manifest_sha256"] != frozen["manifest_sha256"]
        or parity["policy_sha256"] != frozen["policy_sha256"]
        or parity["includes_physics"] is not False
        or parity["dt"] != DT
        or parity["shots"] != 2 * parity["pairs"]
        or parity["shots"] <= 0
        or parity["ticks_per_shot"] != STEPS
        or parity["identical_command_steps"] != parity["shots"] * STEPS
    ):
        raise ValueError("Incomplete or incompatible wrist timing report")
    for method in ("original", "pruned"):
        events = parity["per_decision"][method]
        if set(events) != set(map(str, decisions)) or any(
            event["count"] != parity["shots"] for event in events.values()
        ):
            raise ValueError("Missing wrist decisions in ONNX comparison")


def files(previous, root, report, viewer):
    """Reconstruct the film, verify the frozen model and compare every CSV row."""
    torch.set_num_threads(1)
    entry = root / "entry"
    initial = previous / "entry"
    payload = session(initial, root)
    frozen = read(root / "frozen.json")
    check(root / "frozen.json", payload["frozen_sha256"])
    actor = frozen["entry"]
    recording = load_recording(entry / "arena")
    check_timing(read(report), read(entry / "pickup-graphs.json"), actor)
    check(entry / "arena/shots.jsonl", recording.run["shots_sha256"])
    if (
        recording.run["court"] != "arena"
        or read(entry / "arena/summary.json") != recording.run["summaries"]
        or actor["court_sha256"] != RUBBER_CAPSULES_SHA256
        or actor["policy_sha256"] != payload["policy_sha256"]
        or any(recording.run[k] != actor[k] for k in ("court_sha256", "policy_sha256"))
    ):
        raise ValueError("Arena, playback and frozen policy disagree")
    source, lineage = geometry_source(previous)
    certificate = source / "geometry/run.json"
    geometry = read(certificate)
    if (
        geometry["kind"] != "g1-rubber-geometry"
        or geometry["court_sha256"] != actor["court_sha256"]
        or geometry != read(source / "base/train/run.json")["geometry"]
    ):
        raise ValueError("Wrong hand geometry for the wrist policy")
    paths = [
        "train/checkpoint.json",
        "train/run.json",
        "deploy/manifest.json",
        "deploy/court.xml",
        "deploy/policy.onnx",
        "deploy/support_delta.onnx",
        "deploy/wrist_delta.onnx",
        "deploy/lift_delta.onnx",
        "arena/run.json",
        "arena/summary.json",
        "arena/shots.jsonl",
        "arena/reference.npz",
        "arena/replays.npz",
        "points/points.csv",
        "points/summary.json",
        "training/replay.mp4",
        "training/poster.jpg",
        "training/run.json",
        "pickup-graphs.json",
    ]
    reports = {
        "reports/geometry.json": certificate,
        "reports/frozen.json": root / "frozen.json",
        "reports/previous.json": initial / "deploy/manifest.json",
        "reports/estimate/predictor.npz": root / "estimate/predictor.npz",
        "reports/staged/wave.npy": root / "staged/wave.npy",
    }
    for stage in ("estimate", "staged", "pickup/train"):
        path = root / stage / "run.json"
        check(path, frozen["calibration"][stage])
        reports[f"reports/{stage}/run.json"] = path
    for group in GROUPS:
        for file in ("run.json", "scores.npy"):
            reports[f"reports/{group}/{file}"] = root / group / file
    viewer.write_text(page(payload, standalone=True), encoding="utf-8")
    return {
        "index.html": viewer,
        **{name: entry / name for name in paths},
        **lineage,
        **reports,
        **studies(entry, actor),
        **traces(report, recording, contact_root=entry),
    }


def pack(previous, root, report, runtime, wheel, output):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        items = files(previous, root, report, Path(directory) / "index.html")
        package(items, runtime, wheel, output, readme="g1-wrist-offline.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path, help="Experiment with the parent entry")
    parser.add_argument("root", type=Path, help="Completed wrist experiment")
    parser.add_argument(
        "report", type=Path, help="g1_cupped --spot all --hand-csv JSON"
    )
    parser.add_argument("runtime", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    pack(**vars(parser.parse_args()))
