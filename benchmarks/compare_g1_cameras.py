"""Replay identical G1 shots at every whole-tick camera phase for each rate.

Only the basketball runtime is needed. Results cover prescribed arrival
schedules, without image processing, packet loss or arbitrary jitter.
"""

import argparse
import json
from importlib.metadata import version
from math import ceil
from pathlib import Path

import numpy as np

from embodiedforge.basketball.camera import CameraProfile
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.replay import replay
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256
from embodiedforge.runtime.records import managed_run, run_identity


def compare(deployed, trials, seed, hz, latency, combined, stream):
    rng = np.random.default_rng(seed)
    poses = rng.uniform([2, -62, -1.35], [3.2, 62, 1.35], size=(trials, 3))
    offsets = rng.uniform(-1, 1, (trials, 3)) * [0.003, 0.002, 0.002]
    bias_mm = 0.3 if combined else 0.2
    biases = rng.uniform(-1, 1, (trials, 2)) * bias_mm * 0.001
    mass, friction, delay = (0.63, 0.78, 2) if combined else (0.605, 0.9, 0)
    model = deployed.model(mass=mass, friction=friction)
    periods = ceil(CameraProfile.from_hz(hz, latency=latency).period)
    phases = []
    # The same starting pose and time-indexed noise recur at each phase.
    # Correlated replays must not be counted as independent target draws.
    all_valid = np.ones(trials, dtype=bool)
    all_unsaturated = np.ones(trials, dtype=bool)
    for phase in range(periods):
        profile = CameraProfile.from_hz(
            hz, latency=latency, phase=phase, bias_mm=bias_mm
        )
        fusion = deployed.camera_filter(profile)
        shots = []
        for i, pose in enumerate(poses):
            result = replay(
                model,
                Spot(f"phase-{i:04d}", *pose),
                deployed,
                offset=offsets[i],
                sensor_error=biases[i],
                delay=delay,
                correction=deployed.correction,
                camera_sigma=profile.camera_sigma_mm * 0.001,
                encoder_sigma=profile.encoder_sigma_mrad * 0.001,
                noise_seed=seed + i,
                camera_filter=fusion,
                recovery=deployed.recovery,
                steering=deployed.steering,
            )
            metrics = result.metrics
            all_valid[i] &= metrics["motion_valid"] and metrics["swish"]
            all_unsaturated[i] &= metrics["saturated_joints"] == 0
            shots.append(metrics)
            row = {
                "hz": hz,
                "phase": phase,
                "combined": combined,
                "offset_m": offsets[i].tolist(),
                "bias_m": biases[i].tolist(),
                **metrics,
            }
            print(json.dumps(row, allow_nan=False), file=stream)
        stream.flush()
        phases.append(
            {
                "phase": phase,
                "early_samples": len(fusion.first.ticks),
                "total_samples": len(fusion.late.ticks),
                **summarize(shots),
            }
        )
    return {
        "hz": hz,
        "combined": combined,
        "mass": mass,
        "friction": friction,
        "motor_delay_ticks": delay,
        "bias_mm": bias_mm,
        "camera_sigma_mm": profile.camera_sigma_mm,
        "encoder_sigma_mrad": profile.encoder_sigma_mrad,
        "phases": periods,
        "shots": periods * trials,
        "valid_swishes": sum(p["valid_swishes"] for p in phases),
        "weakest_phase_valid_swishes": min(p["valid_swishes"] for p in phases),
        "targets_valid_at_every_phase": int(all_valid.sum()),
        "targets_valid_without_saturation_at_every_phase": int(
            (all_valid & all_unsaturated).sum()
        ),
        "per_phase": phases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rates", type=int, nargs="+", default=[30, 50, 60, 100])
    parser.add_argument("--latency", type=int, default=6, help="delay in 2 ms ticks")
    parser.add_argument("--trials", type=int, default=16, help="targets per phase")
    parser.add_argument("--seed", type=int, default=265175)
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0 or len(set(args.rates)) != len(args.rates):
        parser.error("Use positive trials, a nonnegative seed and distinct rates")
    deployed = Deployment(args.bundle)
    for hz in args.rates:
        deployed.camera_filter(CameraProfile.from_hz(hz, latency=args.latency))
    metadata = {
        "manifest_sha256": file_sha256(args.bundle / "manifest.json"),
        "versions": {p: version(p) for p in ("mujoco", "numpy", "onnxruntime")},
        "seed": args.seed,
        "trials": args.trials,
        "rates": args.rates,
        "latency_ticks": args.latency,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "camera-phases", "g1-basketball")
    with managed_run(args.output, identity, metadata=metadata) as run:
        results = []
        path = args.output / "shots.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for combined in (False, True):
                for hz in args.rates:
                    result = compare(
                        deployed,
                        args.trials,
                        args.seed,
                        hz,
                        args.latency,
                        combined,
                        stream,
                    )
                    print(
                        json.dumps(
                            {k: v for k, v in result.items() if k != "per_phase"}
                        ),
                        flush=True,
                    )
                    results.append(result)
        report = args.output / "summary.json"
        write_json(report, results)
        run.update(shots_sha256=file_sha256(path), summary_sha256=file_sha256(report))


if __name__ == "__main__":
    main()
