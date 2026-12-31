"""Compare two G1 controllers on paired, completed stream audits.

A camera rate and a joint-only trial share a physical start. Count starts
separately from the number of closed-loop simulations. Verify the sensor
schedule, disturbances and world before reporting paired differences.
"""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from inspect_g1_stream import read_audit

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

_CONDITIONS = (
    "seed",
    "trials",
    "delay_ticks",
    "sweep_delay",
    "distance_band_m",
    "yaw_sign",
    "yaw_band_deg",
    "court",
    "world_sha256",
    "settle",
    "encoder_sigma_mrad",
    "encoder_bias_std_mrad",
    "camera_sigma_mm",
    "camera_rates_hz",
    "camera_latency_ticks",
    "camera_loss_probability",
    "camera_cut_tick",
    "return_test",
)
_INITIAL = (
    "distance",
    "angle",
    "aim_error",
    "offset_m",
    "range_error_m",
    "bearing_error_deg",
    "delay_ticks",
    "phase_ticks",
    "received",
)
_MEASURES = (
    "made",
    "clean",
    "valid",
    "stable",
    "saturated",
    "impact",
    "spin",
    "jitter",
    "near",
    "opposite",
    "rim",
    "board",
)


def _settings(meta):
    return dict(
        plant=meta.get("plant", "derated"),
        placement_scale=meta.get("placement_scale", 1.0),
        **{k: meta[k] for k in _CONDITIONS},
    )


def _shot(row):
    return dict(
        key=(row["name"], row["feedback"]),
        start=tuple(row[k] for k in _INITIAL) + (row.get("missing_camera_packets", 0),),
        made=row["made"],
        clean=row["swish"] and row["motion_valid"],
        valid=row["motion_valid"],
        stable=row["stable_return"],
        saturated=bool(row["saturated_joints"]),
        impact=row["post_shot_ball_impact"] is not None,
        spin=row.get("spin_active", False),
        jitter=row.get("jitter_active", False),
        near=row.get("jitter_near_weight", 0) > 0,
        opposite=row.get("opposite_reach", False),
        rim=row["rim_contact"],
        board=row["board_contact"],
        cm=row["free_radial_cm"],
        spin_rad_s=row["backspin_rad_s"],
        demand=row["peak_demand_fraction"],
        speed=row["speed_fraction"],
        slip_mm=row["foot_slip_mm"],
    )


def _stats(rows):
    values = {k: sum(int(bool(r[k])) for r in rows) for k in _MEASURES}
    errors = [r["cm"] for r in rows if r["cm"] is not None]
    return dict(
        trials=len(rows),
        **values,
        crossing_count=len(errors),
        p95_cm=float(np.percentile(errors, 95)) if errors else None,
        max_cm=max(errors, default=None),
        max_demand=max(r["demand"] for r in rows),
        max_speed=max(r["speed"] for r in rows),
        max_slip_mm=max(r["slip_mm"] for r in rows),
    )


def _compare(pairs):
    before, after = zip(*pairs, strict=True)
    changes = {}
    for key in ("made", "clean", "valid", "stable", "impact", "saturated"):
        changes[key] = dict(
            gained=sum(int(not x[key] and y[key]) for x, y in pairs),
            lost=sum(int(x[key] and not y[key]) for x, y in pairs),
        )
    active = [(x["spin_rad_s"], y["spin_rad_s"]) for x, y in pairs if y["spin"]]
    return dict(
        previous=_stats(before),
        current=_stats(after),
        changes=changes,
        spin_active_medians_rad_s=np.median(active, axis=0).tolist()
        if active
        else None,
    )


def _pair(a, b):
    by_key = {r["key"]: r for r in b}
    if len(by_key) != len(b) or len(a) != len(b):
        raise ValueError("Inconsistent trial counts")
    pairs = []
    for left in a:
        right = by_key.pop(left["key"], None)
        if right is None or left["start"] != right["start"]:
            raise ValueError(f"Unmatched start or sensor stream {left['key']}")
        pairs.append((left, right))
    return pairs


def compare(previous, bundle, runs):
    old = file_sha256(previous / "manifest.json")
    new = file_sha256(bundle / "manifest.json")
    groups, all_pairs, seeds = [], [], set()
    for left, right in runs:
        a, modes, before = read_audit(left, old, _shot)
        b, other, after = read_audit(right, new, _shot)
        config = _settings(a)
        if config != _settings(b) or modes != other:
            raise ValueError(f"Unmatched conditions for {left} and {right}")
        if a["seed"] in seeds:
            raise ValueError("Only aggregate runs with distinct draw seeds")
        seeds.add(a["seed"])
        pairs = _pair(before, after)
        all_pairs.extend(pairs)
        groups.append(
            dict(
                previous_run=left.name,
                current_run=right.name,
                settings=config,
                previous_shots_sha256=a["shots_sha256"],
                current_shots_sha256=b["shots_sha256"],
                results=_compare(pairs),
                by_feedback={
                    mode: _compare([p for p in pairs if p[0]["key"][1] == mode])
                    for mode in modes
                },
            )
        )
    if not groups:
        raise ValueError("Supply at least one matched pair of runs")
    return dict(
        previous_sha256=old,
        current_sha256=new,
        starts=sum(g["settings"]["trials"] for g in groups),
        trials_by_mode=dict(sorted(Counter(x["key"][1] for x, _ in all_pairs).items())),
        results=_compare(all_pairs),
        groups=groups,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument(
        "--pair",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("PREVIOUS", "CURRENT"),
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = compare(args.previous, args.bundle, args.pair)
    write_json(args.output, report)
    print(report["starts"], "starts", report["trials_by_mode"])
    print(report["results"])
