"""Package a validated shallow-entry shot and its offline simulation runtime.

The packing host needs the training tools for the paired movie checks. Only
the local wheels are needed to replay the finished simulation elsewhere.
The runtime directory holds pin-runtime.txt, wheelhouse/ and notices/.
"""

import argparse
import csv
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from review_g1_shot import check, film, read

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import REGIONS, TIPS, contact_name
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256

REPO = Path(__file__).resolve().parents[1]


def traces(report, recording, *, contact_root=None):
    """Require an undelayed full run in the order of the arena recording."""
    values = read(report)
    name = values["hand_csv"]
    if (
        values["policy_sha256"] != recording.run["policy_sha256"]
        or values["delay_ticks"] != 0
        or values["court"] != "arena"
        or values["tick_ms"] != 1000 * DT
        or [s["spot"] for s in values["shots"]] != [s.name for s in SPOTS]
        or not name.endswith(".csv")
        or Path(name).name != name
    ):
        raise ValueError("Expected the CSV and report for the same arena policy")
    source = report.with_name(name)
    with source.open(encoding="utf-8", newline="") as stream:
        records = csv.DictReader(stream)
        for i, spot in enumerate(SPOTS):
            hands = np.empty((STEPS, len(SIDES), len(REGIONS)))
            if contact_root is not None:
                from audit_g1_contact_mesh import measurements

                _, patches = measurements(contact_root, recording, i)
                actual = np.empty((STEPS, len(SIDES), len(TIPS)))
                expected = np.zeros_like(actual)
            for t in range(STEPS):
                row = next(records, None)
                if (
                    row is None
                    or row["spot"] != spot.name
                    or int(row["tick"]) != t
                    or int(row["command_tick"]) != t
                    or float(row["time_ms"]) != round(1000 * DT * t)
                ):
                    raise ValueError("Incomplete or misaligned hand force trace")
                for s, side in enumerate(SIDES):
                    hands[t, s] = [float(row[f"{side}_{k}_n"]) for k in REGIONS]
                    if contact_root is not None:
                        actual[t, s] = [float(row[f"{side}_{k}_tip_n"]) for k in TIPS]
                        loaded = patches.get(t, {})
                        expected[t, s] = [
                            loaded.get(contact_name(side, k), 0.0) for k in TIPS
                        ]
            if contact_root is not None:
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
            np.testing.assert_allclose(
                hands, recording.hand_region_loads_n[i], atol=1e-6, rtol=0
            )
        if next(records, None) is not None:
            raise ValueError("Unexpected extra hand force records")
    return {"reports/shots.json": report, f"reports/{name}": source}


def files(root, report):
    """Validate training and movie lineage before copying the standalone files."""
    entry = root / "near/entry"
    actor = Deployment(entry / "deploy")
    manifest = actor.manifest
    parent = read(root / "deploy/manifest.json")
    check(entry / "train/checkpoint.json", manifest["checkpoint_sha256"])
    recordings = load_recording(entry / "arena")
    if recordings.run["policy_sha256"] != manifest["policy_sha256"]:
        raise ValueError("Mismatched ONNX and arena policy")
    names = [
        "train/checkpoint.json",
        "train/run.json",
        "deploy/manifest.json",
        "deploy/court.xml",
        "deploy/policy.onnx",
        "deploy/lift_delta.onnx",
        "deploy/support_delta.onnx",
        "arena/replays.npz",
        "arena/reference.npz",
        "arena/run.json",
        "arena/shots.jsonl",
        "arena/summary.json",
        "contact/contact.csv",
        "contact/index.html",
        "contact/run.json",
    ]
    for folder in ("clean", "comparison", "challenge"):
        clip = film(root, f"near/entry/{folder}", parent, None)
        if folder == "clean" and not clip["hands"].get("contact"):
            raise ValueError("Missing hand contact review")
        names.extend(f"{folder}/{n}" for n in ("run.json", "replay.mp4", "poster.jpg"))
    result = {k: entry / k for k in names}
    return {**result, **studies(entry, manifest), **traces(report, recordings)}


def studies(entry, manifest):
    """Include only complete reports for the same ONNX controller."""
    result = {}
    for group in ("mixed", "boundary", "stress", "shallow", "edges"):
        path = entry / group / "summary.json"
        if not path.is_file():
            continue
        study = read(path)
        if study["current"]["policy_sha256"] != manifest["policy_sha256"]:
            raise ValueError(f"Different policy in {group} trials")
        check(path.with_name("pairs.jsonl"), study["pairs_sha256"])
        result[f"reports/{group}.json"] = path
        phases = entry / f"{group}-phases.json"
        if phases.exists():
            rays = read(phases)
            if (
                rays["policy_sha256"] != manifest["policy_sha256"]
                or rays["pairs_sha256"] != study["pairs_sha256"]
            ):
                raise ValueError(f"Different surface probes in {group} trials")
            result[f"reports/{phases.name}"] = phases
    return result


def pack(root, report, runtime, wheel, output):
    package(files(root, report), runtime, wheel, output, readme="g1-entry-offline.md")


def package(contents, runtime, wheel, output, *, readme):
    """Share the pinned wheels and simulation runtime across entry profiles."""
    if output.suffix != ".zip" or output.exists() or wheel.suffix != ".whl":
        raise ValueError("Specify a built project wheel and a new .zip destination")
    items = dict(contents)
    items["g1_cupped.py"] = REPO / "examples/g1_cupped.py"
    items["profile_g1.py"] = REPO / "benchmarks/profile_g1.py"
    items["README.md"] = REPO / "docs/experiments" / readme
    items[f"wheels/{wheel.name}"] = wheel
    runtime_archive(items, runtime, output)


def runtime_archive(contents, runtime, output):
    """Write a checked, offline G1 package with the local inference wheels."""
    if output.suffix != ".zip" or output.exists():
        raise ValueError("Specify a new .zip destination")
    items = dict(contents)
    items["pin-runtime.txt"] = runtime / "pin-runtime.txt"
    for name in (
        "NOTICE.txt",
        "menagerie-unitree_g1-LICENSE",
        "mjlab-LICENSE",
        "unitree_mujoco-LICENSE",
    ):
        items[f"notices/{name}"] = runtime / "notices" / name
    for path in (runtime / "wheelhouse").glob("*.whl"):
        if path.name.lower().startswith("embodiedforge-"):
            raise ValueError("Specify the EmbodiedForge wheel separately")
        items[f"wheels/{path.name}"] = path
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temp = Path(folder) / "bundle.zip"
        checksums = []
        with zipfile.ZipFile(temp, "x") as archive:
            for name, path in sorted(items.items()):
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Expected a regular file at {path}")
                mode = zipfile.ZIP_DEFLATED
                if path.suffix in (".whl", ".npz", ".mp4", ".jpg"):
                    mode = zipfile.ZIP_STORED
                checksums.append(f"{file_sha256(path)}  {name}\n")
                archive.write(path, f"{output.stem}/{name}", mode, compresslevel=3)
            archive.writestr(f"{output.stem}/SHA256SUMS", "".join(checksums))
        os.link(temp, output)
    print(file_sha256(output), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Base stance containing near/entry")
    parser.add_argument(
        "report", type=Path, help="g1_cupped --spot all --hand-csv output JSON"
    )
    parser.add_argument("runtime", type=Path)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("output", type=Path)
    pack(**vars(parser.parse_args()))
