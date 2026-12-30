"""Check the G1 finger support films and build a CPU-only replay archive."""

import argparse
import tempfile
from pathlib import Path

import g1_hold_history as history
import numpy as np
import torch
from package_g1_entry import package, traces
from review_g1_hold import page, read, session, verify

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, RUBBER_CAPSULES_SHA256


def check_training(initial, root, payload):
    """Checkpoint trials are measured on their original pickup teacher."""
    clip, rows = history.history(initial, root / "history")
    movie = payload["films"]["learning"]
    if (
        tuple(movie["key"]) != clip.key
        or movie["delay"] != clip.delay
        or movie["radius"] != clip.radius
        or movie["initial_widest_tick"]
        != history.BEGIN + int(clip.index_mm()[0].argmax())
        or len(rows) != len(movie["history"])
    ):
        raise ValueError("Wrong training example in the APG replay")
    for expected, saved in zip(rows, movie["history"], strict=True):
        if set(expected) != set(saved):
            raise ValueError("Incomplete APG measurements")
        for key, value in expected.items():
            if value is None:
                if saved[key] is not None:
                    raise ValueError("Unexpected update scale")
            else:
                np.testing.assert_allclose(value, saved[key], atol=1.0e-8, rtol=0.0)
    for sample in movie["samples"]:
        i = sample["index"]
        t = sample["tick"] - history.BEGIN
        np.testing.assert_allclose(
            [sample["index_n"], sample["middle_n"], sample["collider_mm"]],
            [*clip.pair()[i, t], clip.index_mm()[i, t]],
            atol=1.0e-7,
            rtol=0.0,
        )
    verify(root / "corner/trace.npz", payload["films"]["corner"]["trace_sha256"])


def files(initial, root, geometry, viewer):
    entry = root / "entry"
    payload = session(root)
    manifest = Deployment(entry / "deploy").manifest
    frozen = read(root / "frozen.json")
    record = load_recording(entry / "arena")
    trace = entry / "sensors/shots.json"
    report = read(trace)
    windows = (grip.PREPARED_SUPPORT, grip.WRIST, grip.LIFT)
    certificate = read(geometry)
    if (
        manifest["checkpoint_sha256"] != frozen["checkpoint_sha256"]
        or manifest["court_sha256"] != RUBBER_CAPSULES_SHA256
        or certificate["court_sha256"] != manifest["court_sha256"]
        or certificate["kind"] != "g1-rubber-geometry"
        or record.run["court"] != "arena"
        or record.run["policy_sha256"] != payload["digest"]
        or frozen["source_dt"] != DT
        or report["decision_ticks"] != [*(w.readout for w in windows), grip.READOUT]
        or report["command_ticks"] != [*(w.feedback_start for w in windows), grip.START]
        or payload["films"]["corner"]["comparison"][1]["sha256"]
        != read(entry / "calibration.json")["base_policy"]
    ):
        raise ValueError("Incompatible geometry, policy or decision clock")
    check_training(initial, root, payload)
    traces(trace, record, contact_root=entry)
    viewer.write_text(page(payload, standalone=True), encoding="utf-8")
    result = {
        "index.html": viewer,
        "frozen.json": root / "frozen.json",
        "reports/geometry.json": geometry,
    }
    for name in frozen["bundle"]:
        if ".." in Path(name).parts or Path(name).is_absolute():
            raise ValueError("Invalid bundle path")
        result[name] = entry / name
    for folder, names in {
        "shots": ("forces.npz", "replay.mp4", "report.json"),
        "all-spots": ("forces.npz", "replay.mp4", "report.json"),
        "sensors": ("hands.csv", "shots.json"),
        "inspect": ("gaps.json", "index.html", "run.json"),
        "points": ("points.csv", "summary.json"),
        "surface": ("tips.npz", "run.json"),
        "grasp": ("distances.npz", "run.json"),
        "validation": ("run.json", "selection.json", "wrist-nearest.json"),
        "validation-arena": ("run.json", "selection.json"),
    }.items():
        for name in names:
            result[f"{folder}/{name}"] = entry / folder / name
    for folder, names in {
        "corner": ("trace.npz", "report.json", "replay.mp4"),
        "history": ("history.json", "weights.npz", "stages.json", "later.npz"),
        "learning": ("report.json", "replay.mp4"),
    }.items():
        for name in names:
            result[f"{folder}/{name}"] = root / folder / name
    teacher = Deployment(initial / "deploy")
    for path in (initial / "deploy").iterdir():
        if path.suffix == ".onnx" or path.name in ("manifest.json", "court.xml"):
            result["history/initial/deploy/" + path.name] = path
    if teacher.manifest["court_sha256"] != manifest["court_sha256"]:
        raise ValueError("Different pickup geometry for the APG teacher")
    return result


def pack(initial, root, geometry, runtime, wheel, output):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        sources = files(initial, root, geometry, Path(folder) / "index.html")
        package(sources, runtime, wheel, output, readme="g1-hold-offline.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path, help="Teacher of the APG history")
    parser.add_argument(
        "root", type=Path, help="Directory containing frozen.json and entry/"
    )
    parser.add_argument("geometry", type=Path, help="Rubber hand geometry certificate")
    parser.add_argument("runtime", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    pack(**vars(parser.parse_args()))
