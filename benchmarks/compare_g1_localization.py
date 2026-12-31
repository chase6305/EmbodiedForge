"""Measure how a wrong hoop estimate affects two fixed G1 controllers.

Within each group, vary only the target supplied to the policy. Initial
placement, world-frame rim, gravity, ball sensing frame and scoring remain
unchanged. The optional combined test stacks fixed drive, grip and latency
changes with random camera phase. No fitting takes place. Out-of-range
controller targets count as failures.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from math import ceil
from pathlib import Path

import numpy as np

from embodiedforge.basketball.camera import CameraProfile
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.motion import Spot, place, reference, rotation
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import ArmDynamics
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256
from embodiedforge.runtime.records import managed_run, run_identity

ERRORS = (
    (0, 0),
    (10, 0),
    (30, 0),
    (60, 0),
    (100, 0),
    (0, 0.25),
    (0, 0.75),
    (0, 1.5),
    (0, 2),
    (20, 0.5),
    (50, 1),
)


@dataclass(frozen=True)
class EstimatedHoop(Spot):
    distance_bias_mm: float = 0.0
    bearing_bias_deg: float = 0.0

    @property
    def target(self):
        scale = 1 + 0.001 * self.distance_bias_mm / self.distance
        return scale * (rotation(np.deg2rad(self.bearing_bias_deg)) @ super().target)


def experiment(bundle, trials, seed, stream, *, combined=False):
    rng = np.random.default_rng(seed)
    poses = rng.uniform([2, -62, -1.35], [3.2, 62, 1.35], size=(trials, 3))
    offsets = rng.uniform(-1, 1, (trials, 3)) * [0.003, 0.002, 0.002]
    biases = rng.uniform(-1, 1, (trials, 2))
    target_noise = rng.uniform(-1, 1, (trials, 2))
    if combined:
        model = bundle.model(mass=0.63, friction=0.78)
        ArmDynamics(kp_scale=1.015, kv_scale=0.985, torque_scale=0.95).apply(model)
    else:
        model = bundle.model()
    initial, _ = reference(model)
    bias_mm = 0.3 if combined else 0.2
    phase_count = ceil(CameraProfile.from_hz(60).period) if combined else 1
    cameras = [
        bundle.camera_filter(
            CameraProfile.from_hz(60, latency=6, phase=phase, bias_mm=bias_mm)
        )
        for phase in range(phase_count)
    ]
    phases = rng.integers(phase_count, size=trials)
    if bundle.encoders is None:
        raise ValueError("Supply an export with both feedback modes")
    cases = ((0, 0), (20, 0.5), (50, 1)) if combined else ERRORS
    for joint_only in (False, True):
        for mm, deg in cases:
            case = {
                "feedback": "joints" if joint_only else "60hz",
                "max_distance_bias_mm": mm,
                "max_bearing_bias_deg": deg,
            }
            rows = []
            for i, pose in enumerate(poses):
                name = f"target-{i:04d}"
                phase = int(phases[i])
                spot = EstimatedHoop(name, *pose, *(target_noise[i] * [mm, deg]))
                np.testing.assert_array_equal(
                    place(initial, spot), place(initial, Spot(name, *pose))
                )
                try:
                    shot = replay(
                        model,
                        spot,
                        bundle,
                        offset=offsets[i],
                        delay=2 if combined else 0,
                        noise_seed=seed + i,
                        sensor_error=(0.0, 0.0)
                        if joint_only
                        else biases[i] * (bias_mm * 0.001),
                        camera_sigma=0 if joint_only else 0.0002,
                        encoder_sigma=0.0001,
                        correction=None if joint_only else bundle.correction,
                        camera_filter=None if joint_only else cameras[phase],
                        encoders=bundle.encoders if joint_only else None,
                        recovery=bundle.recovery,
                        steering=bundle.steering,
                    )
                except ValueError as exc:
                    if str(exc) != "Controller target exceeds a joint range":
                        raise
                    record = {**asdict(spot), "rejected": str(exc)}
                else:
                    record = shot.metrics
                    rows.append(record)
                entry = {**case, **record, "offset_m": offsets[i].tolist()}
                if combined:
                    entry["phase"] = None if joint_only else phase
                print(json.dumps(entry, allow_nan=False), file=stream)
            stream.flush()
            metrics = summarize(rows) if rows else {"made": 0, "valid_swishes": 0}
            result = {
                **case,
                "attempts": trials,
                "rejected": trials - len(rows),
                **metrics,
            }
            print(json.dumps(result, allow_nan=False), flush=True)
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=34987)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument(
        "--combined",
        action="store_true",
        help="Test the three paired target cases under drive, ball and timing changes",
    )
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1:
        parser.error("Expected a nonnegative seed and positive trials")
    policy = Deployment(args.bundle)
    metadata = {
        "seed": args.seed,
        "trials": args.trials,
        "manifest_sha256": file_sha256(args.bundle / "manifest.json"),
        "versions": {
            name: version(name) for name in ("numpy", "mujoco", "onnxruntime")
        },
    }
    identity = run_identity("basketball", "localization", "g1-basketball")
    metadata["combined"] = args.combined
    args.output.mkdir(parents=True, exist_ok=False)
    with managed_run(args.output, identity, metadata=metadata) as run:
        log = args.output / "shots.jsonl"
        with log.open("x", encoding="utf-8") as stream:
            results = list(
                experiment(
                    policy, args.trials, args.seed, stream, combined=args.combined
                )
            )
        output = args.output / "summary.json"
        write_json(output, results)
        run.update(shots_sha256=file_sha256(log), summary_sha256=file_sha256(output))


if __name__ == "__main__":
    main()
