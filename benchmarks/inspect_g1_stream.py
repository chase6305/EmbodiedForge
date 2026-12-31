"""Build an offline, shot-level viewer from completed G1 stream audits."""

import argparse
import json
from pathlib import Path

from embodiedforge.runtime.hashing import file_sha256


def _ms(seconds):
    return None if seconds is None else round(1000 * seconds)


def _shot(row):
    hands = row["hands"]
    impact = row["post_shot_ball_impact"]
    net = row.get("net")
    follow = row.get("follow_ms", {})
    return {
        "id": row["name"],
        "mode": row["feedback"],
        "range": round(row["distance"], 4),
        "angle": round(row["angle"], 3),
        "yaw": round(row["aim_error"], 3),
        "bearingError": round(row["bearing_error_deg"], 3),
        "radius": row["free_radial_cm"],
        "active": row.get("bearing_active", False),
        "bearingScale": row.get("bearing_scale"),
        "bearingPeak": row.get("max_bearing_correction_rad"),
        "planPeak": row.get("max_plan_correction_rad"),
        "trim": row.get("trim_request_m"),
        "support": row.get("support_adjustment_rad"),
        "holdOffset": row.get("hold_offset_m"),
        "roll": row.get("independent_roll", False),
        "spin": row.get("spin_active", False),
        "gate": row.get("spin_gate"),
        "backspin": row.get("backspin_rad_s"),
        "jitter": row.get("jitter_active", False),
        "estimate": row.get("jitter_estimate_m"),
        "near": row.get("jitter_near_weight", 0.0),
        "reach": row.get("opposite_reach", False),
        "forecast": row.get("reach_estimate_m"),
        "request": row.get("reach_requested_scale"),
        "phaseEstimate": row.get("jitter_phase"),
        "rangePeak": row.get("max_range_correction_rad"),
        "speed": round(100 * row["speed_fraction"], 3),
        "fastJoint": row["peak_speed_joint"],
        "minFoot": row["foot_min_n"],
        "slip": row["foot_slip_mm"],
        "unloaded": row["unloaded_steps"],
        "arc": row["apex_m"],
        "valid": row["motion_valid"],
        "violations": row["motion_violations"],
        "delay": 2 * row["delay_ticks"],
        "limited": row.get("bearing_limited", False),
        "tracking": row.get("tracking_active"),
        "rejected": row.get("camera_rejected", False),
        "jointRms": row.get("hold_joint_rms_mrad"),
        "scatter": row.get("hold_camera_residual_mm"),
        "packets": row.get("hold_quality_packets"),
        "turn": row.get("right_hand_turn"),
        "phase": row["phase_ticks"],
        "received": row["received"],
        "lost": row.get("missing_camera_packets", 0),
        "fallback": row.get("encoder_fallback_tick"),
        "made": row["made"],
        "rim": row["rim_contact"],
        "board": row["board_contact"],
        "net": (
            [
                _ms(net["first_contact_s"]),
                _ms(net["last_contact_s"]),
                net["cleared_below_net"],
            ]
            if net
            else None
        ),
        "clean": row["swish"] and row["motion_valid"],
        "stable": row["stable_return"],
        "hit": [impact["time_s"], impact["body"]] if impact else None,
        "saturation": row["longest_saturation_ms"],
        "motor": row["longest_saturation_joint"],
        "demand": round(row["peak_demand_fraction"] * 100, 3),
        "joint": row["peak_demand_joint"],
        "peak": row["peak_demand_s"],
        "rest": round(1000 * row["rest_speed_m_s"], 3),
        "gap": (
            [round(row["min_arm_torso_gap_mm"], 2), _ms(row["closest_arm_s"])]
            if "min_arm_torso_gap_mm" in row
            else None
        ),
        "hands": [_ms(hands[side]["last_load_s"]) for side in ("left", "right")],
        "follow": {
            ms: [
                round(100 * pose["left"]["pad_height_m"], 1),
                round(100 * pose["right"]["wrist_height_m"], 1),
                round(pose["right"]["pad_elevation_deg"], 1),
            ]
            for ms, pose in follow.items()
        },
        "bend": round(
            max(hands[side]["max_wrist_bend_deg"] for side in ("left", "right")), 2
        ),
    }


def read_audit(path, manifest, select):
    """Validate every pair, retaining only the projection requested by the caller."""
    meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
    if (
        meta.get("status") != "complete"
        or not meta.get("settle")
        or meta.get("run_contract", {}).get("operation") != "audit-stream"
        or meta.get("manifest_sha256") != manifest
        or meta.get("shots_sha256") != file_sha256(path / "shots.jsonl")
        or meta.get("summary_sha256") != file_sha256(path / "summary.json")
    ):
        raise ValueError(f"Use an intact --settle audit for this bundle: {path}")
    rates = meta.get("camera_rates_hz", [60])
    if (
        not isinstance(rates, list)
        or not rates
        or any(type(hz) is not int or hz <= 0 for hz in rates)
        or len(set(rates)) != len(rates)
    ):
        raise ValueError("Invalid camera rates in stream audit")
    modes = [*(f"{hz}hz" for hz in rates), "joints"]
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if type(meta.get("trials")) is not int or meta["trials"] <= 0:
        raise ValueError("Invalid trial count in stream audit")
    if set(summary) != set(modes) or any(
        stats["shots"] != meta["trials"] for stats in summary.values()
    ):
        raise ValueError("Stream summary does not match sensor modes and trial count")
    rows, starts, seen = [], {}, set()
    counts = {mode: dict(made=0, valid_swishes=0, stable_returns=0) for mode in modes}
    with (path / "shots.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            mode, name = row["feedback"], row["name"]
            index = int(name.removeprefix("stream-"))
            if (
                mode not in counts
                or not 0 <= index < meta["trials"]
                or name != f"stream-{index:04d}"
                or (mode, name) in seen
            ):
                raise ValueError("Missing or duplicate paired shots")
            seen.add((mode, name))
            delay = index % 11 if meta.get("sweep_delay") else meta["delay_ticks"]
            if type(row["delay_ticks"]) is not int or delay != row["delay_ticks"]:
                raise ValueError("Motor delay disagrees with the trial schedule")
            start = tuple(
                row[key]
                for key in (
                    "distance",
                    "angle",
                    "aim_error",
                    "offset_m",
                    "range_error_m",
                    "bearing_error_deg",
                    "delay_ticks",
                )
            )
            if starts.setdefault(name, start) != start:
                raise ValueError(f"Different starts for paired shot {name}")
            counts[mode]["made"] += int(row["made"])
            counts[mode]["valid_swishes"] += int(row["swish"] and row["motion_valid"])
            counts[mode]["stable_returns"] += int(row["stable_return"])
            item = select(row)
            if item is not None:
                rows.append(item)
    if len(seen) != len(modes) * meta["trials"]:
        raise ValueError("Missing or duplicate paired shots")
    for mode, totals in counts.items():
        if any(summary[mode].get(k, v) != v for k, v in totals.items()):
            raise ValueError(f"Paired shot totals disagree with summary for {mode}")
    return meta, modes, rows


def collect(path, manifest):
    meta, modes, rows = read_audit(path, manifest, _shot)
    return {
        "seed": meta["seed"],
        "modes": modes,
        "court": meta.get("court", "original"),
        "plant": meta.get("plant", "derated"),
        "placement": meta.get("placement_scale", 1.0),
        "yaw": meta.get("yaw_band_deg", [0, 1.35]),
        "direction": meta.get("yaw_sign", "both"),
        "distance": meta.get("distance_band_m", [2.0, 3.2]),
        "latency": 2 * meta.get("camera_latency_ticks", 6),
        "loss": meta.get("camera_loss_probability", 0.0),
        "cut": meta.get("camera_cut_tick"),
        "delay": "0–20" if meta.get("sweep_delay") else 2 * meta["delay_ticks"],
        "encoder": meta["encoder_sigma_mrad"],
        "camera": meta["camera_sigma_mm"],
        "sha256": meta["shots_sha256"],
        "shots": rows,
    }


def render(bundle, runs, output):
    manifest = file_sha256(bundle / "manifest.json")
    records = [collect(path, manifest) for path in runs]
    if not records or len({r["sha256"] for r in records}) != len(records):
        raise ValueError("Select distinct, complete stream audits")
    source = Path(__file__).with_name("g1_stream.html").read_text(encoding="utf-8")
    body = json.dumps(records, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    with output.open("x", encoding="utf-8") as page:
        page.write(source.replace("__STREAM_RECORDS__", body))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--runs", required=True, type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.bundle, args.runs, args.output)


if __name__ == "__main__":
    main()
