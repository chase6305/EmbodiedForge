"""Select a fixed worst approach from each of two shallow-flight ranges.

All statistics use the full arena logs, including rim deflections. Replay
the near case with the least clearance before the fit and the longer
case with the least clearance afterwards, even if either fails.
"""

import json
import math

from evaluate_g1_drive_transfer import LABELS, cases
from g1_pad_edges import COUNT, stress_cases

from embodiedforge.runtime.hashing import file_sha256


def summarize(rows):
    groups = []
    selected = []
    for side, rank in enumerate(LABELS):
        ids = [
            i
            for i, row in enumerate(rows)
            if (row["trial"]["spot"]["distance"] > 2.3) == side
        ]
        if not ids:
            raise ValueError("Need both distances in the shallow test")
        selected.append(min(ids, key=lambda i: rows[i][rank]["clearance_lower_mm"]))
        by_label = {}
        for name in LABELS:
            outcomes = [rows[i][name] for i in ids]
            by_label[name] = dict(
                made=sum(x["made"] for x in outcomes),
                valid_swishes=sum(x["motion_valid"] and x["swish"] for x in outcomes),
                touches=sum(x["rim_contact"] for x in outcomes),
                lower_mm=min(x["clearance_lower_mm"] for x in outcomes),
                min_pair_n=min(
                    rows[i]["digits"][name]["min_weaker_finger_n"] for i in ids
                ),
                recontacts=sum(
                    rows[i]["handoff"][name]["guide_recontacts"] > 0 for i in ids
                ),
            )
        groups.append(dict(count=len(ids), **by_label))
    return groups, selected


def near_example(rows):
    """Rank changed short shots on the original clearance, including regressions."""
    selected = None
    total = changed = worse = 0
    for row in rows:
        trial = row["trial"]
        if trial["spot"]["distance"] >= 2.3:
            continue
        total += 1
        old, new = (row[label] for label in LABELS)
        a, b = old["free_radial_cm"], new["free_radial_cm"]
        before, after = old["clearance_lower_mm"], new["clearance_lower_mm"]
        if not all(map(math.isfinite, (a, b, before, after))):
            raise ValueError("Nonfinite near shot")
        moved = abs(b - a) > 1e-6
        changed += int(moved)
        worse += int(moved and after < before)
        # Keep an unchanged control if this policy never leaves the dead band.
        rank = (not moved, before, trial["spot"]["name"])
        if selected is None or rank < selected[0]:
            selected = rank, row
    if selected is None:
        raise ValueError("Missing near shots in the edge test")
    return dict(count=total, changed=changed, lower_after=worse), selected[1]


def near_challenge(after, seed):
    """Use the complete deterministic pad set, in its recorded replay order."""
    folder = after / "edges"
    path = folder / "pairs.jsonl"
    summary = folder / "summary.json"
    report = json.loads(summary.read_bytes())
    if (
        report["court"] != "arena"
        or report["response"] != "pad-edge"
        or report["pairs_sha256"] != file_sha256(path)
        or report.get("compare_lifts", False)
        or report["seed"] != seed
        or report["trials"] != COUNT
        or report["scale"] != 1
        or report.get("torque_scale", 1) != 1
        or report["radius_mm"] != 120
        or report["radius_jitter_mm"] != 1.5
        or report["rubber_jitter"] != 0.04
    ):
        raise ValueError("Expected the complete near edge comparison")

    def verified():
        draws = stress_cases(seed, COUNT, 1, 1, 120, 1.5, 0.04)
        with path.open(encoding="utf-8") as stream:
            for line, trial in zip(stream, draws, strict=True):
                row = json.loads(line)
                if row["trial"] != trial:
                    raise ValueError("Near shots differ from the recorded seed")
                yield row

    audit, row = near_example(verified())
    audit.update(
        summary_sha256=file_sha256(summary),
        pairs_sha256=report["pairs_sha256"],
        metrics_version=report["metrics_version"],
    )
    return audit, row, [report[k] for k in LABELS]


def challenge_set(after, actors):
    folder = after / "shallow"
    path = folder / "pairs.jsonl"
    report = json.loads((folder / "summary.json").read_bytes())
    if (
        report["court"] != "arena"
        or report["response"] != "shallow"
        or report["pairs_sha256"] != file_sha256(path)
        or report.get("compare_lifts", False)
        or any(
            report[label][key] != actor.manifest[key]
            for label, (actor, _) in zip(LABELS, actors, strict=True)
            for key in ("policy_sha256", "court_sha256")
        )
    ):
        raise ValueError("Expected matching shallow arena pairs")
    draws = cases(
        report["seed"],
        report["trials"],
        report["scale"],
        response="shallow",
        radius_mm=report["radius_mm"],
        radius_jitter_mm=report["radius_jitter_mm"],
        rubber_jitter=report["rubber_jitter"],
        torque_scale=report.get("torque_scale", 1.0),
    )
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line, trial in zip(stream, draws, strict=True):
            row = json.loads(line)
            if row["trial"] != trial:
                raise ValueError("Shallow shots differ from the recorded seed")
            rows.append(row)
    groups, indices = summarize(rows)
    return dict(
        seed=report["seed"],
        metrics_version=report["metrics_version"],
        groups=groups,
        pairs_sha256=report["pairs_sha256"],
        summary_sha256=file_sha256(folder / "summary.json"),
    ), [(i, rows[i]) for i in indices]
