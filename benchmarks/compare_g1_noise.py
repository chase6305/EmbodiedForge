"""Compare fixed camera settings under delayed, noisy G1 feedback.

Every configuration reuses the same physical starts, target errors, joint
noise and sequence of individual camera errors. A given camera frame number
occurs at different times when rates differ. This does not model image
processing, exposure time, missing packets or sensor correlations.
"""

import argparse
import json
from importlib.metadata import version
from math import ceil
from pathlib import Path

import numpy as np
from audit_g1_stream import stream

from embodiedforge.basketball.camera import CameraProfile
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.scene import ArmDynamics
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256
from embodiedforge.runtime.records import managed_run, run_identity

# The baseline and calibrated 60 Hz runs differ only in configured noise.
# The actual sensor noise is fixed for every stream, including the baseline.
PROFILES = {
    "default_60": (60, 0.1, 0.2),
    "calibrated_60": (60, 0.8, 2.0),
    "calibrated_120": (120, 0.8, 2.0),
    "calibrated_240": (240, 0.8, 2.0),
    "calibrated_500": (500, 0.8, 2.0),
}


def compare(bundle, key, seed, trials, log):
    hz, joint, camera = PROFILES[key]
    model = bundle.model(mass=0.63, friction=0.78)
    ArmDynamics(kp_scale=1.015, kv_scale=0.985, torque_scale=0.95).apply(model)
    profiles = [
        bundle.camera_filter(
            CameraProfile.from_hz(
                hz,
                latency=6,
                phase=phase,
                bias_mm=0.3,
                encoder_sigma_mrad=joint,
                camera_sigma_mm=camera,
            )
        )
        for phase in range(ceil(CameraProfile.from_hz(hz).period))
    ]
    phases = np.random.default_rng(seed).integers(len(profiles), size=trials)
    rows = []
    for index, phase in enumerate(phases):
        shot = stream(
            model,
            bundle,
            profiles[phase],
            seed,
            index,
            10,
            settle=True,
            high_noise=True,
        )
        row = {"profile": key, **shot}
        del row["max_correction_rad"]
        print(json.dumps(row, allow_nan=False), file=log)
        rows.append(shot)
    log.flush()
    results = summarize(rows)
    del results["max_correction_rad"]
    return {
        "hz": hz,
        "filter_encoder_mrad": joint,
        "filter_camera_mm": camera,
        **results,
        "stable_returns": sum(v["stable_return"] for v in rows),
        "shots_with_late_ball_impact": sum(
            v["post_shot_ball_impact"] is not None for v in rows
        ),
        "max_state_delta": max(v["max_state_delta"] for v in rows),
        "received": sum(v["received"] for v in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=893271)
    parser.add_argument("--trials", type=int, default=192)
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1:
        parser.error("Expected a nonnegative seed and positive trials")
    bundle = Deployment(args.bundle)
    if bundle.recovery is None or not bundle.steering or bundle.steering.final is None:
        parser.error("Use an overhead bundle with recovery and the final adjustment")
    metadata = {
        "simulation_only": True,
        "seed": args.seed,
        "trials": args.trials,
        "delay_ticks": 10,
        "latency_ticks": 6,
        "encoder_sigma_mrad": 0.8,
        "camera_sigma_mm": 2.0,
        "manifest_sha256": file_sha256(args.bundle / "manifest.json"),
        "stream_sha256": file_sha256(Path(__file__).with_name("audit_g1_stream.py")),
        "script_sha256": file_sha256(Path(__file__)),
        "versions": {p: version(p) for p in ("numpy", "mujoco", "onnxruntime")},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "compare-noise", "g1-basketball")
    with managed_run(args.output, identity, metadata=metadata) as run:
        results = {}
        shots = args.output / "shots.jsonl"
        with shots.open("x", encoding="utf-8") as log:
            for name in PROFILES:
                results[name] = compare(bundle, name, args.seed, args.trials, log)
                print(name, json.dumps(results[name], allow_nan=False), flush=True)
        summary = args.output / "summary.json"
        write_json(summary, results)
        run.update(shots_sha256=file_sha256(shots), summary_sha256=file_sha256(summary))


if __name__ == "__main__":
    main()
