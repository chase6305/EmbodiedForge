"""Reproducible controller-only evaluation, including paired perturbation tests."""

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..runtime.artifacts import write_json
from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import grip_history
from .arm_sensors import ArmFilter
from .camera import CameraProfile
from .deploy import Deployment
from .encoders import APPLY, HOLD, LAST, OBSERVE
from .motion import (
    CORRECTION_STEP,
    DECISION,
    LATE_SAMPLES,
    SENSE,
    SPOTS,
    Spot,
    command_window,
    joint_sensors,
)
from .replay import replay
from .scene import BALL_MASS, DT, ArmDynamics


@dataclass(frozen=True)
class Scenario:
    name: str
    mass: float = BALL_MASS
    friction: float = 0.9
    placement: bool = False
    bias_mm: float = 0.0
    delay: int = 0
    camera_sigma_mm: float = 0.0
    encoder_sigma_mrad: float = 0.0
    longitudinal_mm: float = 3.0
    aim_error_deg: float = 1.35
    drift_mm: float = 0.0
    camera_period_ticks: int = 0
    camera_rate_hz: int = 0
    camera_latency_ticks: int = 0
    dynamics: ArmDynamics | None = None


def _drive_trials():
    """Paired model changes at the same initial ball offsets as placement."""
    cases = (
        ("arm_kp_low", ArmDynamics(kp_scale=0.97)),
        ("arm_kp_high", ArmDynamics(kp_scale=1.03)),
        ("arm_kv_low", ArmDynamics(kv_scale=0.97)),
        ("arm_kv_high", ArmDynamics(kv_scale=1.03)),
        ("arm_damping", ArmDynamics(damping=0.02)),
        ("arm_limit", ArmDynamics(torque_scale=0.90)),
        ("arm_mass_low", ArmDynamics(mass_scale=0.99)),
        ("arm_mass_high", ArmDynamics(mass_scale=1.01)),
        ("arm_inertia_low", ArmDynamics(armature_scale=0.975)),
        ("arm_inertia_high", ArmDynamics(armature_scale=1.025)),
    )
    for name, dynamics in cases:
        yield Scenario(name, placement=True, dynamics=dynamics)
    yield Scenario(
        "arm_combined",
        placement=True,
        mass=0.63,
        friction=0.78,
        bias_mm=0.3,
        delay=2,
        camera_sigma_mm=0.2,
        encoder_sigma_mrad=0.1,
        dynamics=ArmDynamics(kp_scale=1.015, kv_scale=0.985, torque_scale=0.95),
    )


def summarize(rows):
    def count(name):
        return sum(int(r[name]) for r in rows)

    def numbers(name):
        return [r[name] for r in rows if r[name] is not None]

    radial = numbers("radial_cm")
    aim = numbers("free_radial_cm")
    entry = [r["free_entry_deg"] for r in rows if r.get("free_entry_deg") is not None]
    violations = Counter(v for row in rows for v in row["motion_violations"])
    leads = [row["hands"]["guide_lead_ms"] for row in rows]
    measured = [lead for lead in leads if lead is not None]
    hands = [row["hands"][side] for row in rows for side in ("left", "right")]
    net = [r["net"] for r in rows if "net" in r]
    return {
        "shots": len(rows),
        **(
            {
                "net_contacts": sum(n["first_contact_s"] is not None for n in net),
                "cleared_below_net": sum(n["cleared_below_net"] for n in net),
                "max_net_overlap_mm": max(n["max_overlap_mm"] for n in net),
                "max_net_extension_ratio": max(n["max_extension_ratio"] for n in net),
            }
            if net
            else {}
        ),
        "made": count("made"),
        "swishes": count("swish"),
        "rim_contacts": count("rim_contact"),
        "board_contacts": count("board_contact"),
        "motion_valid": count("motion_valid"),
        "motion_violations": dict(sorted(violations.items())),
        "valid_swishes": sum(int(r["motion_valid"] and r["swish"]) for r in rows),
        "crossings": len(radial),
        "mean_radial_cm": float(np.mean(radial)) if radial else None,
        "p95_radial_cm": float(np.quantile(radial, 0.95)) if radial else None,
        "max_radial_cm": max(radial, default=None),
        "free_crossings": len(aim),
        "mean_free_radial_cm": float(np.mean(aim)) if aim else None,
        **(
            {
                "min_free_entry_deg": min(entry),
                "mean_free_entry_deg": float(np.mean(entry)),
            }
            if entry
            else {}
        ),
        "mean_backspin_rad_s": float(np.mean(numbers("backspin_rad_s"))),
        "min_clearance_lower_mm": min(numbers("clearance_lower_mm")),
        "min_joint_margin_rad": min(numbers("joint_margin_rad")),
        "min_body_separation_mm": min(numbers("min_body_separation_mm")),
        **(
            {"min_arm_torso_gap_mm": min(numbers("min_arm_torso_gap_mm"))}
            if all("min_arm_torso_gap_mm" in row for row in rows)
            else {}
        ),
        "max_foot_slip_mm": max(numbers("foot_slip_mm")),
        "min_foot_load_n": min(numbers("foot_min_n")),
        "max_tilt_deg": max(numbers("tilt_deg")),
        "max_speed_fraction": max(numbers("speed_fraction")),
        "peak_speed_joint": max(rows, key=lambda r: r["speed_fraction"])[
            "peak_speed_joint"
        ],
        "max_torque_fraction": max(numbers("torque_fraction")),
        "max_demand_fraction": max(numbers("peak_demand_fraction")),
        "shots_with_saturation": sum(int(r["saturated_joints"] > 0) for r in rows),
        "valid_swishes_without_saturation": sum(
            int(r["motion_valid"] and r["swish"] and r["saturated_joints"] == 0)
            for r in rows
        ),
        "longest_saturation_ms": max(numbers("longest_saturation_ms")),
        "longest_saturation_joint": max(rows, key=lambda r: r["longest_saturation_ms"])[
            "longest_saturation_joint"
        ],
        "max_unloaded_steps": max(numbers("unloaded_steps")),
        "both_hands_loaded": len(measured),
        "min_guide_lead_ms": min(measured, default=None),
        "max_guide_lead_ms": max(measured, default=None),
        "backside_steps": sum(hand["backside_steps"] for hand in hands),
        "max_wrist_bend_deg": max(hand["max_wrist_bend_deg"] for hand in hands),
        "min_palm_cos": min(
            (
                hand["min_palm_cos"]
                for hand in hands
                if hand["min_palm_cos"] is not None
            ),
            default=None,
        ),
        "max_hand_contact_breaks": max(hand["contact_breaks"] for hand in hands),
        **(
            {
                "max_first_hand_load_ms": max(
                    (
                        1000 * h["first_load_s"]
                        for h in hands
                        if h["first_load_s"] is not None
                    ),
                    default=None,
                ),
                "shots_with_guard_load": sum(
                    any(
                        r["hands"][side]["guard_contact_steps"]
                        for side in ("left", "right")
                    )
                    for r in rows
                ),
                "max_guard_load_n": max(h["guard_peak_n"] for h in hands),
            }
            if all("guard_contact_steps" in h for h in hands)
            else {}
        ),
        "max_correction_rad": max(numbers("max_correction_rad")),
        **(
            {"min_lift_scale": min(numbers("lift_scale"))}
            if all("lift_scale" in row for row in rows)
            else {}
        ),
        **(
            {
                "tracking_shots": count("tracking_active"),
                "rejected_camera_shots": count("camera_rejected"),
            }
            if all("tracking_active" in row for row in rows)
            else {}
        ),
        **(
            {
                "high_jitter_shots": count("high_encoder_jitter"),
                "min_steering_scale": min(numbers("steering_scale")),
                "max_steering_correction_rad": max(
                    numbers("max_steering_correction_rad")
                ),
            }
            if all("steering_scale" in row for row in rows)
            else {}
        ),
        **{
            f"max_{key}": max(numbers(key))
            for key in (
                "tail_base_speed_m_s",
                "tail_base_rate_rad_s",
                "tail_arm_rate_rad_s",
                "ankle_feedback_rad",
            )
            if all(key in row for row in rows)
        },
    }


def _latency(controller, observation, *, lead=DECISION - SENSE.stop + 1):
    # This measures the policy call, separate from any simulator or robot I/O.
    for _ in range(10):
        controller(observation)
    times = []
    for _ in range(200):
        start = perf_counter_ns()
        controller(observation)
        times.append((perf_counter_ns() - start) / 1e6)
    return {
        "calls": len(times),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.quantile(times, 0.95)),
        "max_ms": max(times),
        "lead_ms": lead * DT * 1000,
    }


def _encoder_latency(feedback, target, states, commands):
    if isinstance(feedback, ArmFilter):
        samples = feedback.joints(states[1 : feedback.samples[-1] + 1, 7:36])
        empty = np.empty((0, 2))
        first = np.r_[target, feedback.first(empty, samples[:HOLD])]

        def apply_lift(history):
            return feedback.correction(
                np.r_[first, feedback.late(empty, history, first)]
            )

        return {
            "hold_inference": _latency(
                lambda q: feedback.first(empty, q), samples[:HOLD]
            ),
            "grip_inference": _latency(apply_lift, samples, lead=APPLY - OBSERVE),
        }
    history = joint_sensors(states[1 : LAST + 1, 7:36])
    _, preliminary = feedback.initial(target, history[:HOLD])

    def early(q):
        return feedback.early(target, q, preliminary, commands[DECISION:OBSERVE])

    _, estimates = early(history[:OBSERVE])
    return {
        "hold_inference": _latency(
            lambda q: feedback.initial(target, q), history[:HOLD]
        ),
        "grip_inference": _latency(early, history[:OBSERVE], lead=APPLY - OBSERVE),
        "range_inference": _latency(
            lambda q: feedback.late(target, q, estimates),
            history,
            lead=CORRECTION_STEP - LAST,
        ),
    }


def _encoder_limits():
    for name, noise in (
        ("encoder_medium", 0.25),
        ("encoder_high", 0.5),
        ("coarse_sensors", 0.8),
    ):
        yield Scenario(name, placement=True, encoder_sigma_mrad=noise)
    for delay in (3, 7, 10):
        yield Scenario(
            f"delay_{delay * 2}ms", placement=True, delay=delay, encoder_sigma_mrad=0.1
        )
    for extent in (4, 5, 6):
        yield Scenario(f"grip_{extent}mm", placement=True, longitudinal_mm=extent)
    yield Scenario(
        "grip_combined",
        mass=0.63,
        friction=0.78,
        placement=True,
        longitudinal_mm=5,
        delay=2,
        encoder_sigma_mrad=0.1,
    )
    yield Scenario("yaw_4deg", placement=True, aim_error_deg=4)


def evaluate(
    bundle,
    output,
    *,
    trials=64,
    seed=42,
    stress=False,
    limits=False,
    cameras=False,
    encoder_only=False,
    drives=False,
    record=False,
    court="original",
    first_pass_only=False,
    raw_sensors=False,
):
    if (
        type(trials) is not int
        or trials < 0
        or ((stress or limits or cameras or drives) and trials == 0)
    ):
        raise ValueError("Use a nonnegative trial count, positive for stress tests")
    deployed = Deployment(bundle)
    if cameras and (first_pass_only or raw_sensors or deployed.calibration is None):
        raise ValueError("Camera trials require a calibrated bundle and full feedback")
    correction = None if first_pass_only else deployed.correction
    estimator = None if first_pass_only or raw_sensors else deployed.bias_estimator
    encoders = None
    adaptive = deployed.form == "adaptive"
    if encoder_only and not adaptive:
        if cameras or first_pass_only or raw_sensors or deployed.encoders is None:
            raise ValueError(
                "Use a fitted encoder-only bundle without ball feedback options"
            )
        correction = estimator = None
        encoders = deployed.encoders
    rng = np.random.default_rng(seed)
    spots = tuple(
        Spot(f"holdout-{i:04d}", *pose)
        for i, pose in enumerate(
            rng.uniform([2.0, -62.0, -1.35], [3.2, 62.0, 1.35], size=(trials, 3))
        )
    )
    offsets = rng.uniform(-1.0, 1.0, size=(trials, 3)) * [0.003, 0.002, 0.002]
    biases = rng.uniform(-1.0, 1.0, size=(trials, 2))
    drift = rng.uniform(-1.0, 1.0, size=(trials, 2))
    scenarios = [Scenario("reference"), Scenario("policy")]
    if trials:
        scenarios.append(Scenario("holdout"))
    if stress:
        scenarios.extend(
            [
                Scenario("placement", placement=True),
                Scenario("light", mass=0.58, placement=True),
                Scenario("heavy", mass=0.63, placement=True),
                Scenario("low_friction", friction=0.75, placement=True),
                Scenario("high_friction", friction=1.1, placement=True),
                Scenario("sensor_bias", placement=True, bias_mm=0.2),
                Scenario("delay", placement=True, delay=1),
                Scenario(
                    "noise", placement=True, camera_sigma_mm=0.2, encoder_sigma_mrad=0.1
                ),
                Scenario(
                    "combined_noise",
                    mass=0.63,
                    friction=0.78,
                    placement=True,
                    bias_mm=0.3,
                    delay=2,
                    camera_sigma_mm=0.2,
                    encoder_sigma_mrad=0.1,
                ),
                Scenario(
                    "combined",
                    mass=0.63,
                    friction=0.78,
                    placement=True,
                    bias_mm=0.2,
                    delay=1,
                ),
            ]
        )
    if limits and (encoder_only or adaptive):
        scenarios.extend(_encoder_limits())
    elif limits:
        # Include the edge of the trained envelope and stress points beyond
        # it. Preserve failed shots and motion violations in the denominator.
        scenarios.extend(
            [
                Scenario("bias_1mm", placement=True, bias_mm=1),
                Scenario("bias_2mm", placement=True, bias_mm=2),
                Scenario("bias_5mm", placement=True, bias_mm=5),
                Scenario(
                    "drift",
                    placement=True,
                    bias_mm=2,
                    drift_mm=0.5,
                    camera_sigma_mm=0.2,
                    encoder_sigma_mrad=0.1,
                ),
                Scenario(
                    "coarse_sensors",
                    placement=True,
                    camera_sigma_mm=2,
                    encoder_sigma_mrad=0.8,
                ),
                Scenario("delay_20ms", placement=True, delay=10),
                Scenario("grip_5mm", placement=True, longitudinal_mm=5),
                Scenario(
                    "grip_combined",
                    mass=0.63,
                    friction=0.78,
                    placement=True,
                    longitudinal_mm=5,
                    bias_mm=0.3,
                    delay=2,
                    camera_sigma_mm=0.2,
                    encoder_sigma_mrad=0.1,
                ),
                Scenario("grip_6mm", placement=True, longitudinal_mm=6),
                Scenario("yaw_4deg", placement=True, aim_error_deg=4),
            ]
        )
    if cameras:
        camera = Scenario(
            "camera_100hz",
            placement=True,
            bias_mm=0.2,
            camera_sigma_mm=0.2,
            encoder_sigma_mrad=0.1,
            camera_period_ticks=5,
            camera_latency_ticks=4,
        )
        slow = replace(
            camera, name="camera_50hz", camera_period_ticks=10, camera_latency_ticks=6
        )
        scenarios.extend(
            [
                camera,
                slow,
                *(
                    replace(
                        slow,
                        name=f"camera_{hz}hz",
                        camera_period_ticks=0,
                        camera_rate_hz=hz,
                    )
                    for hz in (60, 30)
                ),
                replace(
                    slow,
                    name="camera_combined",
                    mass=0.63,
                    friction=0.78,
                    bias_mm=0.3,
                    delay=2,
                ),
                replace(
                    slow,
                    name="camera_20ms",
                    camera_latency_ticks=10,
                    camera_sigma_mm=0.5,
                    bias_mm=0.5,
                ),
                replace(
                    slow,
                    name="camera_sparse",
                    camera_period_ticks=17,
                    camera_latency_ticks=10,
                    camera_sigma_mm=1.0,
                    bias_mm=0.5,
                ),
                replace(
                    camera,
                    name="coarse_fused",
                    camera_period_ticks=1,
                    camera_latency_ticks=0,
                    camera_sigma_mm=2.0,
                    encoder_sigma_mrad=0.8,
                    bias_mm=0.0,
                ),
            ]
        )
    if drives:
        scenarios.extend(_drive_trials())
    if encoder_only or adaptive:
        scenarios = [
            replace(s, camera_sigma_mm=0, bias_mm=0)
            for s in scenarios
            if s.name != "sensor_bias"
        ]
    world = deployed.court_xml(court=court)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    info = {
        "kind": "basketball-onnx-evaluation",
        "court": court,
        "world_sha256": sha256(world.encode()).hexdigest(),
        "form": deployed.form,
        **(
            {"encoder_history": deployed.manifest["contract"]["encoder_history"]}
            if adaptive
            else {}
        ),
        "seed": seed,
        "trials": trials,
        **(
            {"lift_feedback": deployed.lift_feedback}
            if deployed.lift_feedback is not None
            else {}
        ),
        **(
            {"support_feedback": deployed.support_feedback}
            if deployed.support_feedback is not None
            else {}
        ),
        **(
            {"wrist_feedback": deployed.wrist_feedback}
            if getattr(deployed, "wrist_feedback", None) is not None
            else {}
        ),
        "wide_grip": deployed.manifest.get("wide_grip", False),
        "effort_refined": deployed.manifest.get("effort_refined", False),
        "camera_sha256": deployed.camera_sha256 if cameras else None,
        "encoder_correction_sha256": deployed.manifest["encoders"].get(
            "correction_sha256"
        )
        if encoders is not None
        else None,
        "policy_sha256": deployed.manifest["policy_sha256"],
        "recovery_sha256": deployed.recovery_sha256,
        "steering_sha256": None if first_pass_only else deployed.steering_sha256,
        "correction_sha256": deployed.manifest["correction"]["sha256"]
        if correction
        else None,
        "court_sha256": deployed.manifest["court_sha256"],
        "encoders_sha256": deployed.manifest["encoders"]["sha256"]
        if encoders is not None
        else None,
        "bias_estimator_sha256": deployed.manifest["correction"][
            "bias_estimator_sha256"
        ]
        if estimator
        else None,
        "versions": {p: version(p) for p in ("mujoco", "numpy", "onnxruntime")},
    }
    summaries = {}
    with managed_run(
        root, run_identity("basketball", "evaluate", "g1-basketball"), metadata=info
    ) as run:
        with (root / "shots.jsonl").open("x", encoding="utf-8") as stream:
            for scenario in scenarios:
                case = scenario.name
                fusion = None
                if scenario.camera_period_ticks or scenario.camera_rate_hz:
                    timing = (
                        CameraProfile.from_hz(scenario.camera_rate_hz)
                        if scenario.camera_rate_hz
                        else CameraProfile(
                            period=scenario.camera_period_ticks, latency=0
                        )
                    )
                    fusion = deployed.camera_filter(
                        replace(
                            timing,
                            latency=scenario.camera_latency_ticks,
                            camera_sigma_mm=scenario.camera_sigma_mm,
                            encoder_sigma_mrad=scenario.encoder_sigma_mrad,
                            bias_mm=scenario.bias_mm,
                        )
                    )
                model = deployed.model(
                    mass=scenario.mass, friction=scenario.friction, court=court
                )
                if scenario.dynamics is not None:
                    scenario.dynamics.apply(model)
                actor = None if case == "reference" else deployed
                locations = SPOTS if case in ("reference", "policy") else spots
                rows = []
                states = []
                actions = []
                nets = []
                region_loads = []
                save = record and case in ("reference", "policy")
                for i, spot in enumerate(locations):
                    off = offsets[i].copy() if scenario.placement else np.zeros(3)
                    off[0] *= scenario.longitudinal_mm / 3.0
                    if scenario.aim_error_deg != 1.35:
                        spot = replace(
                            spot,
                            aim_error=spot.aim_error * scenario.aim_error_deg / 1.35,
                        )
                    bias = (
                        biases[i] * scenario.bias_mm * 0.001
                        if scenario.bias_mm
                        else np.zeros(2)
                    )
                    drift_m = (
                        drift[i] * scenario.drift_mm * 0.001
                        if scenario.drift_mm
                        else np.zeros(2)
                    )
                    result = replay(
                        model,
                        spot,
                        actor,
                        offset=off,
                        sensor_error=bias,
                        sensor_drift=drift_m,
                        delay=scenario.delay,
                        correction=correction if actor else None,
                        bias_estimator=estimator if actor and fusion is None else None,
                        camera_sigma=scenario.camera_sigma_mm * 0.001,
                        encoder_sigma=scenario.encoder_sigma_mrad * 0.001,
                        noise_seed=seed + i,
                        camera_filter=fusion,
                        encoders=encoders if actor else None,
                        recovery=deployed.recovery if actor else None,
                        steering=deployed.steering
                        if actor and not first_pass_only
                        else None,
                        record_net=save,
                    )
                    row = {
                        **result.metrics,
                        "scenario": case,
                        "offset_m": off.tolist(),
                        "sensor_bias_m": bias.tolist(),
                        "sensor_drift_m": drift_m.tolist(),
                        "estimated_bias_m": result.estimated_bias.tolist(),
                        **(
                            {
                                "observation_m": result.observation[:2].tolist(),
                                "encoder_means_rad": result.observation[2:].tolist(),
                            }
                            if adaptive
                            else {"observation_m": result.observation.tolist()}
                        ),
                        "late_observation": result.late_observation.tolist()
                        if actor and correction
                        else None,
                    }
                    print(json.dumps(row, allow_nan=False), file=stream)
                    rows.append(row)
                    if case == "policy":
                        if i == 0:
                            start, _ = command_window(deployed.form)
                            run["inference"] = _latency(
                                deployed,
                                result.observation,
                                lead=start
                                - (
                                    grip_history.READOUT if adaptive else SENSE.stop - 1
                                ),
                            )
                            if deployed.support_feedback is not None:
                                window = deployed.support_window
                                run["support_inference"] = _latency(
                                    deployed.support_action,
                                    result.observation[2 : 2 + window.width],
                                    lead=window.feedback_start - window.readout,
                                )
                            if getattr(deployed, "wrist_feedback", None) is not None:
                                window = grip_history.WRIST
                                run["wrist_inference"] = _latency(
                                    deployed.wrist_action,
                                    result.observation[2 : 2 + window.width],
                                    lead=window.feedback_start - window.readout,
                                )
                            if deployed.lift_feedback is not None:
                                run["lift_inference"] = _latency(
                                    deployed.early_action,
                                    result.observation[
                                        2 : 2 + grip_history.EARLY_WIDTH
                                    ],
                                    lead=grip_history.EARLY_START
                                    - grip_history.EARLY_READOUT,
                                )
                            if encoders is not None:
                                run.update(
                                    _encoder_latency(
                                        encoders,
                                        spot.target,
                                        result.states,
                                        result.commands,
                                    )
                                )
                            if correction:
                                run["correction_inference"] = _latency(
                                    correction,
                                    result.late_observation,
                                    lead=CORRECTION_STEP - LATE_SAMPLES[-1],
                                )
                    if save:
                        states.append(result.states)
                        actions.append(result.commands)
                        if result.hand_region_loads_n is not None:
                            region_loads.append(result.hand_region_loads_n)
                        if result.net is not None:
                            nets.append(result.net)
                if states:
                    name = "replays.npz" if case == "policy" else "reference.npz"
                    np.savez_compressed(
                        root / name,
                        states=states,
                        commands=actions,
                        names=[spot.name for spot in locations],
                        dt=DT,
                        **({"net": nets} if nets else {}),
                        **(
                            {"hand_region_loads_n": region_loads}
                            if region_loads
                            else {}
                        ),
                    )
                    run.setdefault("recordings", {})[case] = {
                        "file": name,
                        "sha256": file_sha256(root / name),
                    }
                stream.flush()
                summary = summarize(rows)
                if (
                    encoders is not None
                    and actor
                    and not isinstance(encoders, ArmFilter)
                ):
                    summary["scaled_adjustments"] = sum(
                        min(r["grip_scale"], r["release_scale"]) < 1 for r in rows
                    )
                    summary["min_adjustment_scale"] = min(
                        min(r["grip_scale"], r["release_scale"]) for r in rows
                    )
                    summary["early_adjustments"] = sum(
                        r["early_adjustment_mm"] != 0 for r in rows
                    )
                    summary["placement_mae_mm"] = float(
                        np.mean(
                            [
                                abs(
                                    r["estimated_placement_mm"]
                                    - 1000 * r["offset_m"][0]
                                )
                                for r in rows
                            ]
                        )
                    )
                    summary["delay_mae_ticks"] = float(
                        np.mean(
                            [
                                abs(r["estimated_delay_ticks"] - scenario.delay)
                                for r in rows
                            ]
                        )
                    )
                summaries[case] = {**asdict(scenario), **summary}
                print(
                    json.dumps({"scenario": case, **summary}, allow_nan=False),
                    flush=True,
                )
                run["summaries"] = summaries
                write_json(root / "run.json", run)
                write_json(root / "summary.json", summaries)
        run["shots_sha256"] = file_sha256(root / "shots.jsonl")
    return summaries
