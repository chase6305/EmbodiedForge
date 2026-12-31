"""Exercise a deployed G1 controller with noisy 29-channel sensor streams.

Two independent MuJoCo runs per shot. First close the loop with timestamped
measurements and an actuator queue. Then replay only the emitted commands in
the standard scorer and compare every state. This does not require training
dependencies, a camera driver or access to physical equipment.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
from math import ceil
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball import COURTS
from embodiedforge.basketball.camera import CameraProfile, dropped_arrivals
from embodiedforge.basketball.court import KNOTS, NQ, NV, knots, model_knots
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.motion import (
    STEPS,
    Spot,
    place,
    reference,
    rotation,
)
from embodiedforge.basketball.recovery import HOLD_STEPS, START, settling_metrics
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import BALL_MASS, ArmDynamics
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256
from embodiedforge.runtime.records import managed_run, run_identity

DELAY = 2
YAW_BAND = (0.0, 1.35)
RANGE = (2.0, 3.2)

# Keep the previous stress test as the default. Separating the ball and
# drive changes also exposes control updates that depend on grip quality.
_REDUCED = ArmDynamics(kp_scale=1.015, kv_scale=0.985, torque_scale=0.95)
PLANTS = {
    "derated": (0.63, 0.78, _REDUCED),
    "nominal": (BALL_MASS, 0.90, None),
    "ball": (0.63, 0.78, None),
    "drives": (BALL_MASS, 0.90, _REDUCED),
    "midpoint": (
        0.6175,
        0.84,
        ArmDynamics(kp_scale=1.0075, kv_scale=0.9925, torque_scale=0.975),
    ),
}


def plant_world(bundle, court, plant):
    mass, friction, _ = PLANTS[plant]
    xml = bundle.court_xml(mass=mass, friction=friction, court=court)
    return sha256(xml.encode()).hexdigest()


def plant_model(bundle, court, plant):
    mass, friction, drives = PLANTS[plant]
    model = bundle.model(mass=mass, friction=friction, court=court)
    if drives is not None:
        drives.apply(model)
    return model


def spin_summary(rows):
    result = {"gate_counts": dict(Counter(r["spin_gate"] for r in rows))}
    for key, active in (("active", True), ("fallback", False)):
        shots = [r for r in rows if r["spin_active"] == active]
        stats = {"shots": len(shots)}
        if shots:
            stats.update(
                made=sum(r["made"] for r in shots),
                valid_swishes=sum(r["swish"] and r["motion_valid"] for r in shots),
                saturated_shots=sum(r["saturated_joints"] > 0 for r in shots),
                peak_demand_fraction=max(r["peak_demand_fraction"] for r in shots),
                mean_backspin_rad_s=float(
                    np.mean([r["backspin_rad_s"] for r in shots])
                ),
            )
            if "stable_return" in shots[0]:
                stats.update(stable_returns=sum(r["stable_return"] for r in shots))
        result[key] = stats
    return result


def sample_spot(rng, index, yaw_band, distance_band=RANGE, yaw_sign="both"):
    """Vary one aspect of the spot while preserving all paired sensor draws."""
    low, high = yaw_band
    if not 0 <= low <= high <= 180:
        raise ValueError("Expected 0 <= minimum yaw <= maximum yaw <= 180 degrees")
    # At a fixed magnitude the same third draw still determines the sign.
    spread = high - low if high > low else 1.0
    near, far = distance_band
    if not 0 < near <= far < np.inf or yaw_sign not in ("both", "positive", "negative"):
        raise ValueError("Expected a finite positive distance band and a yaw sign")
    distance, angle, error = rng.uniform([near, -62, -spread], [far, 62, spread])
    yaw = np.copysign(low, error) + (error if high > low else 0.0)
    if yaw_sign != "both":
        yaw = np.copysign(yaw, 1 if yaw_sign == "positive" else -1)
    return Spot(f"stream-{index:04d}", distance, angle, yaw)


def sensor_sigmas(high_noise=False, sensor_noise=None):
    """Injected jitter in mrad and mm, never provided to the controller."""
    if sensor_noise is None:
        return (0.8, 2.0) if high_noise else (0.1, 0.2)
    values = np.asarray(sensor_noise, dtype=np.float64)
    if (
        high_noise
        or values.shape != (2,)
        or not np.isfinite(values).all()
        or np.any(values < 0)
    ):
        raise ValueError(
            "Supply either a preset or two finite, nonnegative noise scales"
        )
    return tuple(values.tolist())


def stream(
    model,
    bundle,
    camera,
    seed,
    index,
    delay=DELAY,
    *,
    settle=False,
    high_noise=False,
    sensor_noise=None,
    yaw_band=YAW_BAND,
    distance_band=RANGE,
    yaw_sign="both",
    camera_loss=0.0,
    camera_cut=None,
    trace=None,
    placement_scale=1.0,
):
    rng = np.random.default_rng([seed, index])
    spot = sample_spot(rng, index, yaw_band, distance_band, yaw_sign)
    if not 0 <= placement_scale < np.inf:
        raise ValueError("Expected a finite, nonnegative placement scale")
    offset = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002] * placement_scale
    distance_error, heading_error = rng.uniform(-1, 1, 2) * [0.02, 0.5]
    target = (rotation(np.deg2rad(heading_error)) @ spot.target) * (
        1 + distance_error / spot.distance
    )
    # Draw joint noise before choosing a sensor mode so the paired shots use
    # identical errors, including a small constant bias per encoder.
    joint_mrad, camera_mm = sensor_sigmas(high_noise, sensor_noise)
    sigma = joint_mrad / 1000
    camera_sigma = camera_mm / 1000
    joint_noise = rng.normal(0, sigma, (STEPS, model.nu)) + rng.normal(
        0, sigma / 4, model.nu
    )
    lost = dropped_arrivals(
        camera, [seed, index, 1], probability=camera_loss, cut=camera_cut
    )
    policy = bundle.controller(
        target,
        camera=camera,
        encoder_only=camera is None,
        allow_packet_loss=camera_loss > 0 or camera_cut is not None,
    )
    captures = set(camera.late.ticks) if camera is not None else set()
    bias = rng.uniform(-0.0003, 0.0003, 2)
    origin = spot.origin
    forward = rotation(spot.yaw)[:, 0]
    q, _ = reference(model)
    q[36:39] += offset
    d = mj.MjData(model)
    d.qpos[:] = place(q, spot)
    horizon = STEPS + HOLD_STEPS if settle else STEPS
    if settle:
        if not policy.recovery_enabled:
            raise ValueError("The extended return check requires recovery")
        # Independent draws preserve every simulated launch and camera packet.
        legs = np.random.default_rng([seed, index, START])
        leg_noise = legs.normal(0, 0.0008, (STEPS - START, model.nu))
        leg_noise += legs.normal(0, 0.0002, model.nu)
    requests = np.empty((horizon, model.nu))
    applied = np.empty_like(requests)
    states = np.empty((horizon, NQ + NV))
    net = np.empty((horizon, *KNOTS.shape)) if model.nflex else None
    if net is not None:
        rest = model_knots(model)
    pending = {}
    if trace is not None:
        delivered, arrivals = [], []
        readings = np.empty((STEPS, model.nu))
    for tick in range(horizon):
        if tick in captures:
            x = (d.qpos[36:38] - origin) @ forward
            sample = np.array([x, d.qpos[38]]) + bias + rng.normal(0, camera_sigma, 2)
            arrival = tick + camera.profile.latency
            if arrival not in lost:
                pending[arrival] = sample
        if tick < STEPS:
            if settle and tick >= START:
                # states[0] is the result of step zero. Deliver the sample
                # measured at tick-3, delayed by six milliseconds.
                measured = states[tick - 4, 7:36] + leg_noise[tick - START]
            else:
                measured = d.qpos[7:36] + joint_noise[tick]
            packet = pending.pop(tick, None)
            if trace is not None:
                readings[tick] = measured
                if packet is not None:
                    delivered.append(packet)
                    arrivals.append(tick)
            requests[tick] = policy.step(tick, packet, measured)
        else:
            requests[tick] = requests[STEPS - 1]
        applied[tick] = requests[max(0, tick - delay)]
        d.ctrl[:] = applied[tick]
        mj.mj_step(model, d)
        states[tick, :NQ] = d.qpos[:NQ]
        states[tick, NQ:] = d.qvel[:NV]
        if net is not None:
            net[tick] = knots(d.qpos, rest)
    if pending or not policy.finished or np.any(d.warning.number):
        raise RuntimeError("Incomplete or invalid sensor stream")
    feedback = policy.feedback_metrics()
    if feedback.get("missing_camera_packets", 0) != len(lost) or feedback.get(
        "encoder_fallback_tick"
    ) != min(lost, default=None):
        raise RuntimeError("Controller did not detect the withheld packets")

    # Replay does not see the noisy measurements, policy or estimated hoop.
    # Include late ankle corrections and any actual motor queue delay.
    scored = replay(
        model, spot, offset=offset, applied_controls=applied, record_net=net is not None
    )
    np.testing.assert_array_equal(scored.commands, applied)
    np.testing.assert_allclose(scored.states[1:], states, rtol=0, atol=1e-9)
    if net is not None:
        np.testing.assert_allclose(scored.net[1:], net, rtol=0, atol=2e-7)
    if trace is not None:
        trace.update(
            result=scored,
            spot=spot,
            requested_rad=requests,
            measured_rad=readings,
            target_m=target,
            delivery_ticks=np.asarray(arrivals, dtype=np.int64),
            packets_m=np.asarray(delivered, dtype=np.float64).reshape(-1, 2),
        )
    return {
        **scored.metrics,
        **feedback,
        **(settling_metrics(scored, bundle.recovery.targets[-1]) if settle else {}),
        "offset_m": offset.tolist(),
        "range_error_m": distance_error,
        "bearing_error_deg": heading_error,
        "delay_ticks": delay,
        "phase_ticks": None if camera is None else camera.profile.phase,
        "received": len(captures) - len(lost),
        "max_state_delta": float(np.max(np.abs(scored.states[1:] - states))),
        "max_net_delta_m": (
            float(np.max(np.abs(scored.net[1:] - net))) if net is not None else None
        ),
    }


def audit(
    bundle,
    seed,
    trials,
    log,
    delay=DELAY,
    *,
    settle=False,
    high_noise=False,
    sensor_noise=None,
    yaw_band=YAW_BAND,
    distance_band=RANGE,
    yaw_sign="both",
    sweep_delay=False,
    court="original",
    rates=(60,),
    latency=6,
    camera_loss=0.0,
    camera_cut=None,
    plant="derated",
    placement_scale=1.0,
):
    if not rates or len(set(rates)) != len(rates):
        raise ValueError("Supply one or more distinct camera rates")
    model = plant_model(bundle, court, plant)
    totals = {}
    for rate in (*rates, None):
        mode = f"{rate}hz" if rate else "joints"
        # Regenerate phases per rate so changing their order cannot change a trial.
        if rate is not None:
            count = ceil(CameraProfile.from_hz(rate, latency=latency).period)
            phases = np.random.default_rng(seed).integers(count, size=trials)
            cameras = {
                i: bundle.camera_filter(
                    CameraProfile.from_hz(rate, latency=latency, phase=i, bias_mm=0.3)
                )
                for i in sorted(set(phases.tolist()))
            }
        rows = []
        for i in range(trials):
            camera = cameras[phases[i]] if rate is not None else None
            row = stream(
                model,
                bundle,
                camera,
                seed,
                i,
                i % 11 if sweep_delay else delay,
                settle=settle,
                high_noise=high_noise,
                sensor_noise=sensor_noise,
                yaw_band=yaw_band,
                distance_band=distance_band,
                yaw_sign=yaw_sign,
                camera_loss=camera_loss if rate else 0.0,
                camera_cut=camera_cut if rate else None,
                placement_scale=placement_scale,
            )
            # The scorer receives a single combined trajectory. It cannot
            # distinguish early and late updates from the recorded commands.
            record = {"feedback": mode, **row}
            del record["max_correction_rad"]
            print(json.dumps(record, allow_nan=False), file=log)
            rows.append(row)
        log.flush()
        # Corrections are already included in the emitted window.
        stats = summarize(rows)
        del stats["max_correction_rad"]
        totals[mode] = {
            **stats,
            "verified_steps": (STEPS + HOLD_STEPS if settle else STEPS) * trials,
            "max_state_delta": max(row["max_state_delta"] for row in rows),
            "max_net_delta_m": (
                max(row["max_net_delta_m"] for row in rows) if model.nflex else None
            ),
            "received": sum(row["received"] for row in rows),
            "lost": sum(row.get("missing_camera_packets", 0) for row in rows),
            "shots_with_fallback": sum(
                row.get("encoder_fallback_tick") is not None for row in rows
            ),
        }
        if "tracking_active" in rows[0]:
            totals[mode].update(
                tracking_active=sum(row["tracking_active"] for row in rows),
                camera_rejected=sum(row["camera_rejected"] for row in rows),
            )
        if "spin_active" in rows[0]:
            totals[mode]["spin"] = spin_summary(rows)
        if "jitter_active" in rows[0]:
            active = [row for row in rows if row["jitter_active"]]
            if any(row.get("spin_active") for row in active):
                raise AssertionError("Overlapping release adjustments")
            totals[mode]["jitter"] = dict(
                active=len(active),
                made=sum(row["made"] for row in active),
                valid_swishes=sum(
                    row["swish"] and row["motion_valid"] for row in active
                ),
                limited=sum(row["jitter_scale"] < 1 for row in active),
                fallback_roll=sum(row["fallback_roll"] for row in rows),
                opposite_reach=sum(row["opposite_reach"] for row in rows),
            )
        if "bearing_active" in rows[0]:
            totals[mode].update(
                bearing_active=sum(row["bearing_active"] for row in rows),
                bearing_limited=sum(row["bearing_limited"] for row in rows),
                min_bearing_scale=min(row["bearing_scale"] for row in rows),
                max_bearing_correction_rad=max(
                    row["max_bearing_correction_rad"] for row in rows
                ),
                lift_effort_active=sum(
                    row["max_lift_effort_correction_rad"] > 0 for row in rows
                ),
            )
        if "max_plan_correction_rad" in rows[0]:
            peaks = [row["max_plan_correction_rad"] for row in rows]
            totals[mode].update(
                plan_guard_active=sum(x > 0 for x in peaks),
                max_plan_correction_rad=max(peaks),
            )
        if "trim_request_m" in rows[0]:
            trims = [
                row["trim_request_m"]
                for row in rows
                if row["trim_request_m"] is not None
            ]
            totals[mode].update(
                trim_active=len(trims),
                max_trim_request_m=max(
                    (float(np.linalg.norm(q)) for q in trims), default=0.0
                ),
                max_support_adjustment_rad=max(
                    row["support_adjustment_rad"] for row in rows
                ),
            )
        if settle:
            totals[mode].update(
                stable_returns=sum(row["stable_return"] for row in rows),
                shots_with_late_ball_impact=sum(
                    row["post_shot_ball_impact"] is not None for row in rows
                ),
                max_rest_speed_m_s=max(row["rest_speed_m_s"] for row in rows),
                max_rest_rate_rad_s=max(row["rest_rate_rad_s"] for row in rows),
                max_arm_error_rad=max(row["arm_error_rad"] for row in rows),
            )
        print(mode, json.dumps(totals[mode], allow_nan=False), flush=True)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=127409)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument(
        "--distance-band",
        type=float,
        nargs=2,
        default=RANGE,
        metavar=("NEAR", "FAR"),
        help="true distance interval in metres",
    )
    parser.add_argument(
        "--yaw-sign",
        choices=("both", "positive", "negative"),
        default="both",
        help="fix the direction without altering other random draws",
    )
    parser.add_argument(
        "--yaw-band",
        type=float,
        nargs=2,
        default=YAW_BAND,
        metavar=("MIN", "MAX"),
        help="absolute stance error in degrees with random sign, before hoop measurement noise",
    )
    parser.add_argument("--court", choices=COURTS, default="original")
    parser.add_argument(
        "--plant",
        choices=tuple(PLANTS),
        default="derated",
        help="physical test conditions. Default changes both the ball and the drives",
    )
    parser.add_argument(
        "--placement-scale",
        type=float,
        default=1.0,
        help="multiply the initial ball offset limits of 3, 2 and 2 mm",
    )
    parser.add_argument(
        "--rates",
        type=int,
        nargs="+",
        default=[60],
        metavar="HZ",
        help="paired camera rates in Hz, followed by one joint-only run",
    )
    parser.add_argument(
        "--latency", type=int, default=6, help="camera latency in 2 ms ticks"
    )
    parser.add_argument(
        "--camera-loss",
        type=float,
        default=0.0,
        help="probability of a lost packet (0 to 1)",
    )
    parser.add_argument(
        "--camera-cut", type=int, help="withhold all camera arrivals from this tick"
    )
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument(
        "--high-noise",
        action="store_true",
        help="use 0.8 mrad joint jitter, 0.2 mrad fixed bias std and 2 mm camera jitter",
    )
    noise.add_argument(
        "--sensor-noise",
        type=float,
        nargs=2,
        metavar=("JOINT_MRAD", "CAMERA_MM"),
        help="inject independent jitter, with a per-shot joint bias std of JOINT_MRAD / 4",
    )
    parser.add_argument(
        "--settle",
        action="store_true",
        help="add delayed noisy leg readings during recovery and hold the last request until 4.6 s",
    )
    delay = parser.add_mutually_exclusive_group()
    delay.add_argument(
        "--sweep-delay",
        action="store_true",
        help="cycle through 0 to 20 ms, paired by trial index",
    )
    delay.add_argument(
        "--delay",
        type=int,
        choices=range(11),
        default=DELAY,
        help="motor command delay in 2 ms ticks, hidden from the controller",
    )
    args = parser.parse_args()
    try:
        joint_mrad, camera_mm = sensor_sigmas(args.high_noise, args.sensor_noise)
    except ValueError as exc:
        parser.error(str(exc))
    if args.seed < 0 or args.trials <= 0:
        parser.error("Supply a nonnegative seed and a positive trial count")
    if not 0 <= args.placement_scale < np.inf:
        parser.error("Supply a finite, nonnegative placement scale")
    if not 0 <= args.yaw_band[0] <= args.yaw_band[1] <= 180:
        parser.error("Expected 0 <= minimum yaw <= maximum yaw <= 180 degrees")
    if not 0 < args.distance_band[0] <= args.distance_band[1] < np.inf:
        parser.error("Supply an ordered, positive distance band in metres")
    if not 0 <= args.camera_loss <= 1 or (
        args.camera_cut is not None and args.camera_cut < 0
    ):
        parser.error(
            "Expected a probability in [0, 1] and a nonnegative camera cut tick"
        )
    if len(set(args.rates)) != len(args.rates):
        parser.error("Supply distinct camera rates")
    for rate in args.rates:
        try:
            CameraProfile.from_hz(rate, latency=args.latency)
        except ValueError as exc:
            parser.error(str(exc))
    bundle = Deployment(args.bundle)
    if bundle.encoders is None:
        parser.error("Supply a bundle with both feedback paths")
    if args.settle and bundle.recovery is None:
        parser.error("Supply a bundle with --recovery for --settle")
    metadata = {
        "seed": args.seed,
        "trials": args.trials,
        "delay_ticks": None if args.sweep_delay else args.delay,
        "sweep_delay": args.sweep_delay,
        "distance_band_m": list(args.distance_band),
        "yaw_sign": args.yaw_sign,
        "yaw_band_deg": list(args.yaw_band),
        "court": args.court,
        "plant": args.plant,
        "placement_scale": args.placement_scale,
        "world_sha256": plant_world(bundle, args.court, args.plant),
        "settle": args.settle,
        "encoder_sigma_mrad": joint_mrad,
        "encoder_bias_std_mrad": joint_mrad / 4,
        "camera_sigma_mm": camera_mm,
        "camera_rates_hz": args.rates,
        "camera_latency_ticks": args.latency,
        "camera_loss_probability": args.camera_loss,
        "camera_cut_tick": args.camera_cut,
        "return_test": (
            {
                "latency_ticks": 3,
                "jitter_mrad": 0.8,
                "bias_std_mrad": 0.2,
                "hold_ticks": HOLD_STEPS,
            }
            if args.settle
            else None
        ),
        "recovery_sha256": bundle.recovery_sha256,
        "steering_sha256": bundle.steering_sha256,
        "simulation_only": True,
        "manifest_sha256": file_sha256(args.bundle / "manifest.json"),
        "script_sha256": file_sha256(Path(__file__)),
        "versions": {p: version(p) for p in ("mujoco", "onnxruntime", "numpy")},
    }
    args.output.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "audit-stream", "g1-basketball")
    with managed_run(args.output, identity, metadata=metadata) as run:
        log = args.output / "shots.jsonl"
        with log.open("x", encoding="utf-8") as out:
            results = audit(
                bundle,
                args.seed,
                args.trials,
                out,
                args.delay,
                settle=args.settle,
                high_noise=args.high_noise,
                sensor_noise=args.sensor_noise,
                yaw_band=args.yaw_band,
                distance_band=args.distance_band,
                yaw_sign=args.yaw_sign,
                sweep_delay=args.sweep_delay,
                court=args.court,
                rates=args.rates,
                latency=args.latency,
                camera_loss=args.camera_loss,
                camera_cut=args.camera_cut,
                plant=args.plant,
                placement_scale=args.placement_scale,
            )
        summary = args.output / "summary.json"
        write_json(summary, results)
        run.update(shots_sha256=file_sha256(log), summary_sha256=file_sha256(summary))


if __name__ == "__main__":
    main()
