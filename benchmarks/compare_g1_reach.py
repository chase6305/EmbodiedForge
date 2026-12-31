"""Replay selected negative-yaw cases with and without the extra reach.

This diagnostic measures changes on specific starts.
The 11 cases were selected on a 167-tick prefix of the proposed controller,
before the outcomes of these paired shots were known.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from audit_g1_stream import CameraProfile, Deployment, plant_model, stream

from embodiedforge.basketball import jitter
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

CASES = {
    8: [967, 1683, 4594, 4953, 6469, 8973],
    9: [73, 9016, 12236],
    10: [14508],
    11: [15317],
}


def sample(group, index):
    seed = 727482233 + group * 9961
    rng = np.random.default_rng([seed, 789, index])
    delay = int(rng.integers(0 if group % 3 == 1 else 4, 11))
    rate = int(rng.choice([0, 0, 0, 0, 30, 60, 100])) if group % 3 == 2 else 0
    phase = int(rng.integers(0, 4)) if rate else 0
    latency = 20 if index % 2 else 6
    noise = (rng.uniform(0.67, 0.99) if index % 3 == 0 else 0.8, 2.0)
    return (
        rate,
        phase,
        latency,
        dict(
            seed=seed,
            index=index,
            delay=delay,
            settle=True,
            sensor_noise=noise,
            camera_loss=0.35 if rate else 0.0,
            camera_cut=99 if rate and index % 4 else None,
            distance_band=(3.1, 3.2) if index % 3 else (2.92, 3.2),
            yaw_band=(4.0, 5.0) if index % 4 else (2.7, 5.3),
            yaw_sign="negative",
        ),
    )


def replay(folder):
    policy = Deployment(folder)
    m = plant_model(policy, "arena", "derated")
    rows = []
    for group, indices in CASES.items():
        for i in indices:
            rate, phase, latency, options = sample(group, i)
            camera = (
                policy.camera_filter(
                    CameraProfile.from_hz(
                        rate, phase=phase, latency=latency, bias_mm=0.3
                    )
                )
                if rate
                else None
            )
            a, b = {}, {}
            with patch.object(jitter, "opposite_reach", new=lambda *_: None):
                without = stream(m, policy, camera, **options, trace=a)
            enabled = stream(m, policy, camera, **options, trace=b)
            for k in ["requested_rad", "measured_rad"]:
                np.testing.assert_array_equal(a[k][:168], b[k][:168])
            if without["opposite_reach"] or (
                not enabled["opposite_reach"] and "reach_estimate_m" not in enabled
            ):
                raise ValueError(f"Unexpected trigger at {group}/{i}")
            rows.append(
                dict(
                    group=group,
                    rate=rate,
                    phase=phase,
                    latency=latency,
                    settings=options,
                    disabled=without,
                    enabled=enabled,
                )
            )
            print(
                group,
                i,
                rate,
                [
                    (
                        int(x["made"]),
                        int(x["swish"]),
                        int(x["stable_return"]),
                        round(x["free_radial_cm"], 2),
                    )
                    for x in (without, enabled)
                ],
            )
    report = dict(
        manifest_sha256=file_sha256(folder / "manifest.json"),
        plant="derated",
        court="arena",
        prefix_draws_per_group=16384,
        selected_by="negative bearing and sustained lateral error at tick 167",
        selected=len(rows),
        cases=rows,
    )
    for name in ("disabled", "enabled"):
        report[name] = {
            key: sum(bool(x[name][key]) for x in rows)
            for key in (
                "made",
                "swish",
                "motion_valid",
                "stable_return",
                "post_shot_ball_impact",
            )
        }
        print(name, report[name])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    write_json(args.output, replay(args.bundle))
