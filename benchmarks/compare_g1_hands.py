"""Compare measured hand contact on two different G1 fingertip geometries.

The paired drive benchmark compares controllers on one court. Here we join
two of those existing experiments by their complete randomized input. Reuse
mesh measurements only when an independently replayed post-release check
proved that the subsequent leg adjustment left the hands unchanged.
"""

import argparse
import json
from pathlib import Path

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def _source(folder):
    report = json.loads((folder / "summary.json").read_bytes())
    path = folder / "pairs.jsonl"
    if report["court"] != "arena" or report["pairs_sha256"] != file_sha256(path):
        raise ValueError(f"Invalid arena log in {folder}")
    return report


def _join(previous, final):
    if (
        previous["trial"] != final["trial"]
        or previous["current"] != final["previous"]
        or previous["digits"]["current"] != final["digits"]["previous"]
        or final["digits"]["previous"] != final["digits"]["current"]
        or final["stance"]["release_margin_ms"] <= 0
    ):
        raise ValueError("Post-release check does not match the measured hands")
    return (
        final["trial"],
        final["current"],
        final["digits"]["current"],
        previous["hand_mesh"]["current"],
    )


def _chain(root, measured, replayed, label, report):
    mesh = _source(root / measured)
    leg = _source(root / replayed)
    deploy = root / replayed.parent / "deploy"
    court = file_sha256(deploy / "court.xml")
    current = leg["current"]
    if (
        mesh["current"]["policy_sha256"] != leg["previous"]["policy_sha256"]
        or file_sha256(deploy / "policy.onnx") != current["policy_sha256"]
        or current.get("court_sha256", court) != court
        or mesh["current"].get("court_sha256", court) != court
        or leg["stance"]["verified"] != leg["trials"]
    ):
        raise ValueError("Disconnected policy or post-release audit")
    for key in ("trials", "mujoco", "court", "seed", "response", "scale"):
        if report.setdefault(key, mesh[key]) != leg[key] or report[key] != mesh[key]:
            raise ValueError(f"Inconsistent experiment {key}")
    report[label] = dict(
        current, court_sha256=court, hand_mesh=mesh["current"]["hand_mesh"]
    )
    report["sources"][label] = {
        str(name): source["pairs_sha256"]
        for name, source in ((measured, mesh), (replayed, leg))
    }
    with (
        (root / measured / "pairs.jsonl").open(encoding="utf-8") as a,
        (root / replayed / "pairs.jsonl").open(encoding="utf-8") as b,
    ):
        for data, check in zip(a, b, strict=True):
            yield _join(json.loads(data), json.loads(check))


def _direct(root, folder, label, report):
    """Use fully measured trajectories, including cases with different resets."""
    source = _source(root / folder)
    current = source["current"]
    for key in (
        "trials",
        "mujoco",
        "court",
        "seed",
        "response",
        "scale",
        "torque_scale",
    ):
        value = source.get(key, 1.0) if key == "torque_scale" else source[key]
        if report.setdefault(key, value) != value:
            raise ValueError(f"Inconsistent experiment {key}")
    deploy = root / folder.parent / "deploy"
    for kind, file in (("policy", "policy.onnx"), ("court", "court.xml")):
        if file_sha256(deploy / file) != current[kind + "_sha256"]:
            raise ValueError(f"Unexpected {kind} in hand comparison")
    report[label] = current
    report["sources"][label] = {str(folder): source["pairs_sha256"]}
    with (root / folder / "pairs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            yield (
                row["trial"],
                row["current"],
                row["digits"]["current"],
                row["hand_mesh"]["current"],
            )


def compare(root, output, *, patches=False):
    report = dict(kind="g1-fingertip-comparison", sources={})
    if patches:
        before = _direct(root, Path("balance/padmatch"), "previous", report)
        after = _direct(root, Path("power/matched"), "current", report)
    else:
        before = _chain(
            root, Path("guide/blind"), Path("balance/post"), "previous", report
        )
        after = _chain(
            root, Path("surface/matched"), Path("steady/matched"), "current", report
        )
    rows = []
    for old, new in zip(before, after, strict=True):
        if old[0] != new[0]:
            raise ValueError("Different shot or perturbation parameters")
        rows.append(
            dict(
                trial=old[0],
                previous=old[1],
                current=new[1],
                digits=dict(previous=old[2], current=new[2]),
                hand_mesh=dict(previous=old[3], current=new[3]),
            )
        )
    if len(rows) != report["trials"] or not rows:
        raise ValueError("Incomplete comparison")
    for label in ("previous", "current"):
        for side, summary in report[label]["hand_mesh"].items():
            for key in ("loaded_steps", "positive_gap_steps"):
                if (
                    sum(row["hand_mesh"][label][side][key] for row in rows)
                    != summary[key]
                ):
                    raise ValueError("Inconsistent contact count")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "pairs.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    report["pairs_sha256"] = file_sha256(path)
    write_json(output / "summary.json", report)
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--patches",
        action="store_true",
        help="Compare directly measured held and free-start runs",
    )
    print(compare(**vars(parser.parse_args())))
