"""Verify paired net replays and report contact, balance and accuracy by hand."""

import argparse
import json
from pathlib import Path

import numpy as np

from embodiedforge.runtime.hashing import file_sha256


def load(folder, parent):
    meta = json.loads((folder / "run.json").read_text())
    path = folder / "shots.jsonl"
    if (
        file_sha256(path) != meta["shots"]
        or meta["parent"] != parent
        or not meta["net"]
    ):
        raise ValueError(f"Inconsistent court or deployment in {folder}")
    return meta, [json.loads(line) for line in path.read_text().splitlines()]


def summary(rows):
    shots = [r["shot"] for r in rows]
    fine = [r["shot"] for r in rows if r["substeps"] > 1]
    error = [10 * s["free_radial_cm"] for s in shots]
    return dict(
        shots=len(shots),
        made=sum(s["made"] for s in shots),
        swish=sum(s["swish"] for s in shots),
        net_exit=sum(s["net"]["cleared_below_net"] for s in shots),
        apex_m=np.mean([s["apex_m"] for s in shots]),
        backspin_rad_s=np.mean([s["backspin_rad_s"] for s in shots]),
        free_entry_deg=np.mean([s["free_entry_deg"] for s in shots]),
        free_error_mm=np.mean(error),
        p95_free_error_mm=np.percentile(error, 95),
        max_free_error_mm=max(error),
        fine_slip_mm=np.mean([s["slip"]["through_release_mm"] for s in fine]),
        peak_digit_n=max(s["peak_digit_n"] for s in shots),
        min_foot_load_n=min(s["min_foot_load_n"] for s in shots),
        foot_unloaded=sum(s["min_foot_load_n"] <= 0 for s in shots),
        peak_demand_fraction=max(s["peak_demand_fraction"] for s in shots),
        saturated=sum(s["saturated_ms"] > 0 for s in shots),
        joint_margin_rad=min(s["joint_margin_rad"] for s in shots),
        self_contact=sum(s["self_contact"] for s in shots),
        body_ball_contact=sum(s["body_ball_contact"] for s in shots),
        guide_recontacts=sum(s["guide_recontacts"] for s in shots),
    )


def paired(root, models, parent, count, seed, *, boundary_count=0, boundary_seed=None):
    result = {}
    reference = {}
    schedules = {"grid": (96, None), "holdout": (count, seed)}
    if boundary_count:
        schedules["boundary"] = (boundary_count, boundary_seed)
    for style in ("base", "direct", "high", "spin"):
        grid = None if style == "base" else file_sha256(models / f"{style}.npz")
        result[style] = {}
        if grid:
            with np.load(models / f"{style}.npz", allow_pickle=False) as z:
                if z["style"].item() != style or z["parent"].item() != parent:
                    raise ValueError("Model and replay metadata disagree")
        for split, (expected, expected_seed) in schedules.items():
            both = []
            for hand in ("right", "left"):
                name = f"{hand}-{split}"
                meta, rows = load(root / style / name, parent)
                if (
                    meta["grid"] != grid
                    or meta["hand"] != hand
                    or meta["seed"] != expected_seed
                    or meta.get("boundary", False) != (split == "boundary")
                    or len(rows) != expected
                ):
                    raise ValueError(f"Incorrect {style} {name} configuration")
                schedule = [(r["slot"], r["substeps"], r["trial"]) for r in rows]
                if reference.setdefault(split, schedule) != schedule:
                    raise ValueError(f"Unpaired {style} {name} trials")
                result[style][name] = summary(rows)
                both.extend(rows)
            result[style][split] = summary(both)
            if split == "grid":
                result[style]["fine"] = summary([r for r in both if r["substeps"] > 1])
    return result


def bank_summary(rows, extra=()):
    """Allow an extended replay only if every shared field agrees exactly."""
    late = {}
    for replay in extra:
        key = json.dumps(replay["trial"], sort_keys=True)
        late[key] = replay
    made = 0
    for row in rows:
        shot = row["shot"]
        key = json.dumps(row["trial"], sort_keys=True)
        if key in late:
            match = late.pop(key)
            check = dict(match["shot"])
            extended = check.pop("bank_made_2400ms")
            if dict(match, slot=row["slot"], shot=check) != row:
                raise ValueError("Extended bank replay changed the original result")
            made += extended
        elif "bank_made_2400ms" in shot:
            made += shot["bank_made_2400ms"]
        elif shot["bank_made"]:
            made += 1
        else:
            raise ValueError("Missing extended bank replay")
    if late:
        raise ValueError("Unknown bank replay")
    result = summary(rows)
    for key in list(result):
        if "free_" in key:
            del result[key]
    result.update(
        board_first_made=sum(r["shot"]["bank_made"] for r in rows),
        board_first_made_2400ms=made,
        net_exit_2400ms=sum(r["shot"]["net_exit_2400ms"] for r in rows),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--boundary-count", type=int, default=0)
    p.add_argument("--boundary-seed", type=int)
    a = p.parse_args()
    parent = json.loads((a.root / "base/right-grid/run.json").read_text())["parent"]
    report = paired(
        a.root,
        a.models,
        parent,
        a.count,
        a.seed,
        boundary_count=a.boundary_count,
        boundary_seed=a.boundary_seed,
    )
    report["bank"] = {}
    for split in ("grid", "holdout"):
        meta, rows = load(a.root / "bank" / split, parent)
        late = a.root / "bank" / "late"
        extra = load(late, parent)[1] if split == "holdout" and late.exists() else []
        report["bank"][split] = bank_summary(rows, extra)
    print(json.dumps(report, allow_nan=False, indent=2))
