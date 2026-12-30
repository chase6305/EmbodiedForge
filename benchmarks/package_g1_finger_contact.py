"""Package the encoder-driven G1 throw, arm return and two training histories.

The final deployment is at the archive root. Keep the original throw under
throw/ so the two comparison films, manifest files and validation scores
remain independently verifiable after extraction.
"""

import argparse
import tempfile
from pathlib import Path

import torch
from package_g1_entry import package, traces
from review_g1_hold import page, read, session, verify

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import RUBBER_CAPSULES_SHA256


def frozen_files(folder, hashes, prefix=""):
    result = {}
    for name, sha in hashes.items():
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.as_posix() != name
            or "\\" in name
            or "\n" in name
            or "\r" in name
        ):
            raise ValueError("Invalid frozen bundle path")
        verify(folder / path, sha)
        result[prefix + name] = folder / path
    return result


def files(root, geometry, viewer):
    entry = root / "arm_return"
    base = root / "entry"
    fixed = read(root / "frozen.json")
    frozen = read(entry / "frozen.json")
    result = frozen_files(base, fixed["bundle"], "throw/entry/")
    result.update(frozen_files(entry, frozen["inputs"]))
    payload = session(root)
    actor = Deployment(entry / "deploy")
    record = load_recording(entry / "arena")
    manifest = actor.manifest
    surface = read(geometry)
    trace = entry / "sensors/shots.json"
    report = read(trace)
    windows = (grip.PREPARED_SUPPORT, grip.WRIST, grip.LIFT)
    if (
        set(("paired", "substeps", "settling")) - payload.keys()
        or manifest["court_sha256"] != RUBBER_CAPSULES_SHA256
        or surface["kind"] != "g1-rubber-geometry"
        or surface["court_sha256"] != manifest["court_sha256"]
        or not manifest["simulation_only"]
        or not manifest["checkpoint_sha256"]
        == fixed["checkpoint_sha256"]
        == frozen["checkpoint_sha256"]
        or record.run["court"] != "arena"
        or record.run["policy_sha256"] != payload["digest"]
        or not record.run["recovery_sha256"]
        == actor.recovery_sha256
        == report["recovery_sha256"]
        or report["hold_ticks"] != HOLD_STEPS
        or report["decision_ticks"] != [*(w.readout for w in windows), grip.READOUT]
        or report["command_ticks"] != [*(w.feedback_start for w in windows), grip.START]
    ):
        raise ValueError("Missing evaluations or incompatible throw, return or clock")
    traces(trace, record, contact_root=entry)
    viewer.write_text(page(payload, standalone=True), encoding="utf-8")
    result.update(
        {
            "index.html": viewer,
            "g1_paced.py": Path(__file__).resolve().parents[1]
            / "examples"
            / "g1_paced.py",
            "frozen.json": entry / "frozen.json",
            "throw/frozen.json": root / "frozen.json",
            "reports/geometry.json": geometry,
        }
    )
    movie = ("replay.mp4", "trace.npz", "report.json")
    evaluation = ("run.json", "selection.json")
    for folder, names in {
        "arena": (
            "run.json",
            "shots.jsonl",
            "summary.json",
            "reference.npz",
            "replays.npz",
        ),
        "comparison": movie,
        "shots": ("forces.npz", "replay.mp4", "report.json"),
        "all-spots": ("forces.npz", "replay.mp4", "report.json"),
        "sensors": ("hands.csv", "shots.json"),
        "inspect": ("gaps.json", "index.html", "run.json"),
        "points": ("points.csv", "summary.json"),
        "surface": ("tips.npz", "run.json"),
        "grasp": ("distances.npz", "run.json"),
        "history": ("weights.npz", "recovery.npz", "samples.json", "run.json"),
        "validation-arena": evaluation,
        "settling": (*evaluation, "metrics.npz"),
        "paired": ("run.json", "baseline.json"),
        "substeps": ("run.json", "shots.jsonl"),
    }.items():
        for name in names:
            result[f"{folder}/{name}"] = entry / folder / name
    for folder, names in {
        "pair/learning": movie,
        "pair/samples": ("lift.npz", "samples.json"),
        "pair/history": ("weights.npz", "run.json"),
        "comparison": movie,
        "entry/validation": evaluation,
    }.items():
        for name in names:
            result[f"throw/{folder}/{name}"] = root / folder / name
    return result


def pack(root, geometry, runtime, wheel, output):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        sources = files(root, geometry, Path(folder) / "index.html")
        package(sources, runtime, wheel, output, readme="g1-finger-offline.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "geometry", "runtime", "wheel", "output"):
        parser.add_argument(name, type=Path)
    pack(**vars(parser.parse_args()))
