"""Assemble a verified rubber-hand policy and its local APG movie viewer.

Build on the training host. The extracted simulation and the HTML player
require neither Torch nor network access. Package one controller at a time.
"""

import argparse
import re
import tempfile
from pathlib import Path

import torch
from package_g1_entry import package, studies, traces
from review_g1_distal import page, session
from review_g1_shot import check, read

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import RUBBER_CAPSULES_SHA256


def geometry_source(root, *, _seen=frozenset()):
    """A joint arm fit leaves the signed parent geometry unchanged."""
    import fit_g1_arm_handoff as handoff

    if root.resolve() in _seen:
        raise ValueError("Repeated arm handoff source")
    train = root / "base/train"
    info = read(train / "run.json")
    if info["kind"] != handoff.KIND:
        return root, {}
    sources = {
        read(root / "entry" / tag / "run.json")["previous"]
        for tag in ("transfer", "comparison")
        if (root / "entry" / tag / "run.json").is_file()
    }
    if len(sources) != 1:
        raise ValueError("Expected a single parent in an arm handoff film")
    name = sources.pop()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name == root.name:
        raise ValueError("Expected the source rubber experiment")
    source = root.parent / name
    handoff.verify(source / "entry", train)
    parent = source / "entry/deploy/manifest.json"
    first = read(parent)
    if (
        first["court_sha256"] != info["court_sha256"]
        or first["policy_sha256"] != info["parent_sha256"]
    ):
        raise ValueError("Different handoff source")
    evidence = {
        "reports/arm/source.json": parent,
        "reports/arm/run.json": train / "run.json",
        "reports/arm/updates.npy": train / "updates.npy",
    }
    if handoff.previous_release(info) is not None:
        source, earlier = geometry_source(source, _seen=_seen | {root.resolve()})
        if not earlier:
            raise ValueError("Missing the first handoff for the pressure refinement")
        for name, path in earlier.items():
            key = name.removeprefix("reports/arm/")
            evidence["reports/arm/prior/" + key] = path
    return source, evidence


def experiments(root, manifest):
    """Check the geometry and any evaluation reports included with the release."""
    source, evidence = geometry_source(root)
    certificate = source / "geometry/run.json"
    geometry = read(certificate)
    if (
        manifest["court_sha256"] != RUBBER_CAPSULES_SHA256
        or geometry["kind"] != "g1-rubber-geometry"
        or geometry["court_sha256"] != manifest["court_sha256"]
        or geometry != read(source / "base/train/run.json")["geometry"]
    ):
        raise ValueError("Expected the fitted full-hand certificate")
    results = {"reports/geometry.json": certificate, **evidence}
    for name, kind in (
        ("validation", "g1-distal-validation"),
        ("stress_validation", "g1-rubber-stress-validation"),
    ):
        path = root / name / "run.json"
        if not path.is_file():
            continue
        meta = read(path)
        if (
            meta["kind"] != kind
            or meta["population"] != "held-out"
            or any(
                meta["controller"][k] != manifest[k]
                for k in ("court_sha256", "checkpoint_sha256", "policy_sha256")
            )
        ):
            raise ValueError("Different policy or trial population")
        scores = path.with_name("scores.npy")
        check(scores, meta["window_scores_sha256"])
        results[f"reports/{name}.json"] = path
        results[f"reports/{name}.npy"] = scores
    return results


def files(root, report, viewer):
    """Check all video clocks, training checkpoints and physical loads."""
    torch.set_num_threads(1)
    folder = root / "entry"
    actor = Deployment(folder / "deploy")
    manifest = actor.manifest
    recording = load_recording(folder / "arena")
    trial = session(root)
    if (
        trial["policy"] != manifest["policy_sha256"]
        or trial["court"] != manifest["court_sha256"]
    ):
        raise ValueError("The viewer and the simulation must share the same release")
    power = read(folder / "balance/run.json")
    for key, name in (
        ("manifest_sha256", "deploy/manifest.json"),
        ("recording_sha256", "arena/run.json"),
        ("samples_sha256", "balance/samples.npz"),
    ):
        check(folder / name, power[key])
    paths = [
        "train/checkpoint.json",
        "train/run.json",
        "train/active.npy",
        "train/waves.npy",
        "deploy/manifest.json",
        "deploy/court.xml",
        "deploy/policy.onnx",
        "deploy/support_delta.onnx",
        "deploy/lift_delta.onnx",
        "arena/run.json",
        "arena/replays.npz",
        "arena/reference.npz",
        "arena/shots.jsonl",
        "arena/summary.json",
        "points/points.csv",
        "points/summary.json",
        "distal/distal.npz",
        "distal/run.json",
        "balance/run.json",
        "balance/samples.npz",
        "inside/tips.npz",
        "section/samples.json",
        "history/run.json",
        "history/commands.npy",
        "history/release.npy",
        "pickup-graphs.json",
    ]
    train = read(folder / "train/run.json")
    if "stress_training" in train:
        check(folder / "train/pilot.npy", train["pilot_sha256"])
        paths.append("train/pilot.npy")
    for key in trial["clips"]:
        paths.extend(f"{key}/{k}" for k in ("run.json", "replay.mp4", "poster.jpg"))
    matched = {}
    if "comparison" in trial["clips"]:
        # The viewer has replayed both deployments and checked these two reports.
        film = read(folder / "comparison/run.json")
        for key, digest in film["matched_sha256"].items():
            if key not in ("validation", "stress_validation"):
                raise ValueError("Unexpected comparison report")
            path = root / "matched" / f"{key}.json"
            check(path, digest)
            matched[f"reports/matched/{key}.json"] = path
    viewer.write_text(page([trial], standalone=True), encoding="utf-8")
    return {
        "index.html": viewer,
        **{name: folder / name for name in paths},
        **matched,
        **studies(folder, manifest),
        **experiments(root, manifest),
        **traces(report, recording, contact_root=folder),
    }


def pack(root, report, runtime, wheel, output):
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        items = files(root, report, Path(directory) / "index.html")
        package(items, runtime, wheel, output, readme="g1-rubber-offline.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Full rubber-hand run with entry and geometry"
    )
    parser.add_argument(
        "report", type=Path, help="g1_cupped --spot all --hand-csv JSON"
    )
    parser.add_argument("runtime", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    pack(**vars(parser.parse_args()))
