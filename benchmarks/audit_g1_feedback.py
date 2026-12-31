"""Compare batch feedback with the 500 Hz deployment on identical measurements.

Replay the sensor tape of each simulated shot, including acquisition delay,
encoder bias, camera drift and jitter. Only measurements available at a given
tick are passed to the deployed controller. Compare the complete command queue
and feedback diagnostics, independently of the shot score.
"""

import argparse
from pathlib import Path

import numpy as np

from embodiedforge.basketball.camera import CameraProfile
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import (
    LIFT_SAMPLES,
    STEPS,
    Spot,
    rotation,
    sensor_noise,
)
from embodiedforge.basketball.recovery import START
from embodiedforge.basketball.replay import _CameraReplay, _steering_noise, replay
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def verify(
    actor,
    model,
    spot,
    *,
    mode,
    delay,
    seed,
    joint_mrad,
    camera_mm,
    offset,
    baseline=None,
):
    """Return parity diagnostics for one deterministic noisy trajectory."""
    rng = np.random.default_rng([seed, 3])
    joints_only = mode == "joints"
    dense = mode == "dense"
    camera = None
    bias = rng.uniform(-0.0003, 0.0003, 2)
    drift = rng.uniform(-0.0005, 0.0005, 2)
    if joints_only:
        bias[:] = drift[:] = 0
        camera_mm = 0.0
        feedback = {"encoders": actor.encoders}
    elif dense:
        feedback = {
            "bias_estimator": actor.bias_estimator,
            "correction": actor.correction,
        }
    else:
        rate = int(mode)
        period = CameraProfile.from_hz(rate).period
        camera = actor.camera_filter(
            CameraProfile.from_hz(
                rate,
                latency=int(rng.integers(11)),
                phase=int(rng.integers(int(np.ceil(period)))),
                bias_mm=0.3,
            )
        )
        feedback = {"camera_filter": camera, "correction": actor.correction}

    sigma, jitter = joint_mrad / 1000, camera_mm / 1000
    shot = replay(
        model,
        spot,
        actor,
        **feedback,
        steering=actor.steering,
        recovery=actor.recovery,
        delay=delay,
        noise_seed=seed,
        sensor_error=bias,
        sensor_drift=drift,
        encoder_sigma=sigma,
        camera_sigma=jitter,
        offset=offset,
    )
    policy = actor.controller(spot.target, camera=camera, encoder_only=joints_only)
    # Regenerate the input noise alone. Never supply averaged observations,
    # policy outputs or the batch scorer's branch decisions to policy.step.
    ball, late, held = sensor_noise(
        np.random.default_rng(seed), (), camera=jitter, encoder=sigma, hold=True
    )
    sensor = (
        actor.encoders if joints_only else actor.steering.dense if dense else camera
    )
    packets = _CameraReplay(sensor, seed, held, ball, late, bias, drift, jitter, sigma)
    readings = shot.states[:-1, 7:36].copy()
    history = _steering_noise(
        seed,
        sigma,
        None if dense else packets,
        held,
        late,
        LIFT_SAMPLES,
        actor.steering.schedule.ticks[-1],
    )
    readings[1 : 1 + len(history)] += history
    legs = np.random.default_rng([seed, START])
    noise = legs.normal(size=readings[START:].shape)
    readings[START:] += sigma * (noise + 0.25 * legs.normal(size=model.nu))

    arrivals = {}
    if not joints_only:
        forward = rotation(spot.yaw)[:, 0]
        for capture in sensor.late.ticks:
            state = shot.states[capture]
            x = (state[36:38] - spot.origin) @ forward
            arrivals[capture + sensor.profile.latency] = [
                x,
                state[38],
            ] + packets.errors[capture - 1]
    if baseline is not None:
        original = baseline.controller(
            spot.target,
            encoder_only=joints_only,
            camera=baseline.camera_filter(camera.profile)
            if camera is not None
            else None,
        )
        previous = np.stack(
            [original.step(k, arrivals.get(k), readings[k]) for k in range(STEPS)]
        )
    requests = np.stack(
        [policy.step(k, arrivals.pop(k, None), readings[k]) for k in range(STEPS)]
    )
    if arrivals or not policy.finished:
        raise AssertionError("Incomplete input tape")
    commands = requests[np.maximum(0, np.arange(STEPS) - delay)]
    np.testing.assert_allclose(commands, shot.commands, rtol=0, atol=1e-9)
    metrics = policy.feedback_metrics()
    if baseline is not None:
        # Include the tail hidden by the test's simulated motor delay.
        np.testing.assert_array_equal(requests, previous)
        if metrics != original.feedback_metrics():
            raise AssertionError("CPU schedules disagree on feedback activity")
    for key, value in metrics.items():
        expected = shot.metrics[key]
        if isinstance(value, (str, bool)) or value is None:
            if expected != value:
                raise AssertionError(f"Feedback mismatch in {key}")
        else:
            np.testing.assert_allclose(value, expected, rtol=0, atol=1e-8, err_msg=key)
    return {
        "mode": mode,
        "seed": seed,
        "distance_m": float(spot.distance),
        "angle_deg": float(spot.angle),
        "initial_offset_m": np.asarray(offset).tolist(),
        "yaw_deg": spot.aim_error,
        "joint_mrad": joint_mrad,
        "camera_mm": camera_mm,
        "delay": delay,
        "packets": 0 if joints_only else len(sensor.late.ticks),
        "latency": sensor.profile.latency,
        "phase": sensor.profile.phase,
        "tracking": metrics["tracking_active"],
        "rejected": metrics["camera_rejected"],
        "bearing": metrics.get("bearing_active", False),
        "independent_roll": metrics.get("independent_roll", False),
        "max_range_correction_rad": metrics.get("max_range_correction_rad"),
        "spin_gate": metrics.get("spin_gate"),
        "spin_active": metrics.get("spin_active", False),
        "jitter_active": metrics.get("jitter_active", False),
        "max_command_delta_rad": float(np.abs(commands - shot.commands).max()),
    }


def audit(bundle, seed, *, original=None):
    actor = Deployment(bundle)
    baseline = Deployment(original) if original is not None else None
    if baseline is not None and (
        "split_final" not in actor.manifest
        or {k: v for k, v in actor.manifest.items() if k != "split_final"}
        != baseline.manifest
    ):
        raise ValueError("Compare split and original exports of the same policy")
    if (
        actor.steering is None
        or actor.steering.joint_filter is None
        or actor.recovery is None
    ):
        raise ValueError("Requires the adaptive overhead controller with recovery")
    model = actor.model()
    rows = []
    rng = np.random.default_rng(seed)
    for delay in (0, 4, 10):
        for joint_mrad, camera_mm, yaw in (
            (0.1, 0.2, 0.7),
            (0.1, 2.0, -1.0),
            (0.25, 5.0, 1.1),
            (0.8, 2.0, -4.0),
            (0.1, 0.2, 4.5),
        ):
            spot = Spot("feedback", rng.uniform(2, 3.2), rng.uniform(-62, 62), yaw)
            offset = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
            noise_seed = int(rng.integers(2**31))
            for mode in ("dense", "30", "60", "100", "joints"):
                rows.append(
                    verify(
                        actor,
                        model,
                        spot,
                        mode=mode,
                        delay=delay,
                        seed=noise_seed,
                        joint_mrad=joint_mrad,
                        camera_mm=camera_mm,
                        offset=offset,
                        baseline=baseline,
                    )
                )
    if actor.steering.reach is not None:
        # Fixed regression case. The random grid above does not reliably
        # exercise the long-range intervention on the encoder-only path.
        for delay in (0, 4, 10):
            rows.append(
                verify(
                    actor,
                    model,
                    Spot("reach", 3.18, -30.0, 4.96),
                    mode="joints",
                    delay=delay,
                    seed=953425,
                    joint_mrad=0.8,
                    camera_mm=0.0,
                    offset=np.array([0.003, -0.002, 0.002]),
                    baseline=baseline,
                )
            )
    # Exercise both release decisions on the reference shot. The perturbed
    # placements above can decline every backspin request for some seeds.
    for enabled, rms, noise in (
        (actor.steering.backspin is not None, 0.0, 0.0),
        (actor.steering.jitter is not None, 0.8, 2.0),
    ):
        if enabled:
            for mode in ("dense", "30", "60", "100", "joints"):
                rows.append(
                    verify(
                        actor,
                        model,
                        Spot("release", 2.2, -16.0, 0.0),
                        mode=mode,
                        delay=10,
                        seed=953427,
                        joint_mrad=rms,
                        camera_mm=noise,
                        offset=np.zeros(3),
                        baseline=baseline,
                    )
                )
    if actor.steering.backspin is not None and not any(r["spin_active"] for r in rows):
        raise AssertionError("No backspin case in the schedule comparison")
    if actor.steering.jitter is not None and not any(r["jitter_active"] for r in rows):
        raise AssertionError("No jitter case in the schedule comparison")
    return {
        "manifest_sha256": file_sha256(bundle / "manifest.json"),
        **(
            {
                "original_sha256": file_sha256(original / "manifest.json"),
                "identical_requests": True,
                "identical_metrics": True,
            }
            if original is not None
            else {}
        ),
        "seed": seed,
        "shots": len(rows),
        "checked_ticks": STEPS * len(rows),
        "checked_commands": STEPS * model.nu * len(rows),
        "spin_active_shots": sum(r["spin_active"] for r in rows),
        "jitter_active_shots": sum(r["jitter_active"] for r in rows),
        "independent_roll_shots": sum(r["independent_roll"] for r in rows),
        "range_corrections": sum(
            (r["max_range_correction_rad"] or 0) > 0 for r in rows
        ),
        "max_command_delta_rad": max(r["max_command_delta_rad"] for r in rows),
        "results": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=953421)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--original",
        type=Path,
        help="check every request against the original one-graph schedule",
    )
    args = parser.parse_args()
    report = audit(args.bundle, args.seed, original=args.original)
    write_json(args.output, report)
    print({k: v for k, v in report.items() if k != "results"})
