"""Replay a saved selection of difficult shots on two controllers.

Cases are chosen from calibration launches or rollout prefixes. The counts measure
regressions on those starts and do not estimate population accuracy.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_g1_stream import CameraProfile, Deployment, plant_model, stream

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def replay(bundle, previous, cases):
    settings = json.loads(cases.read_text(encoding="utf-8"))
    policies = {"previous": Deployment(previous), "current": Deployment(bundle)}
    if settings["selection_parent"] != file_sha256(previous / "manifest.json"):
        raise ValueError("The selection must match the supplied parent")
    models = {}
    records = []
    seen = set()
    for case in settings["cases"]:
        plant = case["plant"]
        identity = (case["seed"], case["index"])
        if identity in seen:
            raise ValueError("Expected unique paired starts")
        seen.add(identity)
        rate = case["camera_hz"]
        pair = {"settings": case}
        for key, policy in policies.items():
            if (plant, key) not in models:
                models[plant, key] = plant_model(policy, "arena", plant)
            camera = None
            if rate:
                profile = CameraProfile.from_hz(
                    rate,
                    phase=case["phase_ticks"],
                    latency=case["latency_ticks"],
                    bias_mm=0.3,
                )
                camera = policy.camera_filter(profile)
            pair[key] = stream(
                models[plant, key],
                policy,
                camera,
                *identity,
                case["delay_ticks"],
                sensor_noise=(case["encoder_mrad"], case["camera_mm"]),
                settle=True,
                yaw_band=case.get("yaw_band_deg", settings["yaw_band_deg"]),
                distance_band=case.get("distance_band_m", settings["distance_band_m"]),
                yaw_sign=case.get("yaw_sign", "both"),
                camera_loss=case["loss"] if rate else 0.0,
                camera_cut=case["cut_tick"] if rate else None,
            )
        for key in (
            "distance",
            "angle",
            "aim_error",
            "range_error_m",
            "bearing_error_deg",
            "offset_m",
            "delay_ticks",
            "phase_ticks",
        ):
            if pair["previous"][key] != pair["current"][key]:
                raise ValueError(f"Different {key} for paired trial {identity}")
        records.append(pair)
        if len(records) % 20 == 0:
            print(len(records), "paired trials", flush=True)
    if not records:
        raise ValueError("Empty diagnostic set")
    report = dict(
        manifest_sha256=file_sha256(bundle / "manifest.json"),
        previous_sha256=settings["selection_parent"],
        cases_sha256=file_sha256(cases),
        selected=len(records),
        court="arena",
        calibration_cases=settings.get("calibration_cases", True),
        cases=records,
    )
    for name in policies:
        results = [pair[name] for pair in records]
        counts = {
            key: sum(bool(row[key]) for row in results)
            for key in (
                "made",
                "swish",
                "motion_valid",
                "stable_return",
                "post_shot_ball_impact",
                "saturated_joints",
            )
        }
        radii = [
            r["free_radial_cm"] for r in results if r["free_radial_cm"] is not None
        ]
        counts.update(
            crossed=len(radii),
            p95_radius_cm=float(np.percentile(radii, 95)) if radii else None,
            max_demand=max(r["peak_demand_fraction"] for r in results),
            max_speed=max(r["speed_fraction"] for r in results),
        )
        report[name] = counts
        print(name, counts)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "previous", "cases", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, replay(args.bundle, args.previous, args.cases))
