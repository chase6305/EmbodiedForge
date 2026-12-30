"""Wall-clock CPU cost of one controller plus one MuJoCo step at a time.

Run from the extracted package root with the offline environment active.
Setup, asset loading, camera calibration and one warmup shot are excluded.
The loop runs as fast as possible and does not communicate with real devices.
"""

import argparse
import json
import platform
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import mujoco as mj
import numpy as np

from embodiedforge.basketball import COURTS, grip_history, spin
from embodiedforge.basketball import jitter as jitter_policy
from embodiedforge.basketball.camera import CameraProfile
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.encoders import OBSERVE
from embodiedforge.basketball.motion import (
    SENSE,
    SPOTS,
    STEPS,
    correction_timing,
    place,
    reference,
)
from embodiedforge.basketball.recovery import FOLLOW
from embodiedforge.basketball.replay import observation
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.steering import (
    AIM_TICK,
    EFFORT_COMPUTE,
    FINAL_TICK,
    LIFT_COMPUTE,
    LOAD_COMPUTE,
)
from embodiedforge.basketball.trim import APPLY as TRIM_COMPUTE
from embodiedforge.runtime.hashing import file_sha256


def summary(t):
    return dict(
        count=int(t.size),
        median_ms=float(np.median(t)),
        p95_ms=float(np.quantile(t, 0.95)),
        p99_ms=float(np.quantile(t, 0.99)),
        max_ms=float(t.max()),
        above_2ms=int((t > 2).sum()),
    )


def phase_timings(sent, advanced, workload):
    """The only flex contacts in these courts are between the ball and net."""
    contacts, constraints, iterations = np.moveaxis(workload, -1, 0)
    phases = {}
    for name, mask in (("ball_on_net", contacts > 0), ("other", contacts == 0)):
        if not np.any(mask):
            continue
        phases[name] = {
            "max_flex_contacts": int(contacts[mask].max()),
            "max_constraints": int(constraints[mask].max()),
            "max_solver_iterations_per_island": int(iterations[mask].max()),
            "sense_and_control": summary(sent[mask]),
            "physics": summary((advanced - sent)[mask]),
            "control_and_physics": summary(advanced[mask]),
        }
    return phases


def latency_events(prepared, sent, advanced, workload=None):
    """Attribute long steps after timing, without adding work inside the loop."""

    def event(index):
        shot, tick = np.unravel_index(index, sent.shape)
        sense = float(prepared[shot, tick])
        command = float(sent[shot, tick])
        step = float(advanced[shot, tick])
        sample = {}
        if workload is not None:
            contacts, constraints, iterations = workload[shot, tick]
            sample = {
                "flex_contacts": int(contacts),
                "constraints": int(constraints),
                "solver_iterations_per_island_max": int(iterations),
            }
        return {
            **sample,
            "shot": int(shot),
            "spot": SPOTS[shot % len(SPOTS)].name,
            "tick": int(tick),
            "sensor_ms": sense,
            "controller_ms": command - sense,
            "physics_ms": step - command,
            "sense_and_control_ms": command,
            "total_ms": step,
        }

    budget = DT * 1000
    late = np.flatnonzero(advanced > budget)
    order = np.argsort(advanced.ravel()[late])[::-1]
    count = int((sent > budget).sum())
    return {
        "slowest_command": event(sent.argmax()),
        "slowest_step": event(advanced.argmax()),
        "deadline": {
            "ms": budget,
            "late_at_command": count,
            "late_only_after_physics": int(len(late) - count),
            "longest_late_steps": [event(i) for i in late[order[:8]]],
        },
    }


def measure(
    deployed,
    profile,
    repeats,
    *,
    high_noise=False,
    court="original",
    yaw_deg=0.0,
    motor_delay=0,
):
    if type(motor_delay) is not int or not 0 <= motor_delay <= 10:
        raise ValueError("Use 0 to 10 motor delay ticks")
    joint = profile == "joints"
    adaptive = deployed.form == "adaptive"
    if adaptive and not joint:
        raise ValueError("The adaptive policy reads joint angles only")
    camera = None
    if type(profile) is int:
        camera = deployed.camera_filter(CameraProfile.from_hz(profile, latency=6))
    model = deployed.model(court=court)
    start, _ = reference(model)
    events = (
        [grip_history.READOUT]
        if adaptive
        else [SENSE.stop - 1, correction_timing(deployed.form)[0][-1]]
    )
    if adaptive and deployed.lift_feedback is not None:
        events.insert(0, grip_history.EARLY_READOUT)
    if adaptive and deployed.wrist_feedback is not None:
        events.insert(0, grip_history.WRIST.readout)
    if adaptive and deployed.support_feedback is not None:
        events.insert(0, deployed.support_window.readout)
    if deployed.steering is not None:
        events.append(AIM_TICK)
        if deployed.steering.final is not None:
            events.append(FINAL_TICK)
        if deployed.steering.tracking is not None:
            events.append(LOAD_COMPUTE)
            if high_noise or yaw_deg:
                events.extend(
                    t for t in deployed.steering.schedule.compute if t not in events
                )
                if deployed.steering.effort is not None:
                    events.append(EFFORT_COMPUTE)
                if deployed.steering.lift_effort is not None:
                    events.append(LIFT_COMPUTE)
                if deployed.steering.trim is not None:
                    events.append(TRIM_COMPUTE)
            release = deployed.steering.backspin
            if release is not None:
                events.append(spin.FIRST)
                if release.refined:
                    events.append(spin.REFINE)
            if deployed.steering.jitter is not None:
                events.append(jitter_policy.FIRST)
            events = sorted(set(events))
    follow = deployed.recovery is not None and deployed.recovery.follow is not None
    if joint and deployed.form not in ("overhead", "adaptive"):
        events.insert(1, OBSERVE)
    timed = np.empty((len(SPOTS) * repeats, STEPS, 3), np.float64)
    workload = np.empty(timed.shape, np.int32) if model.nflex else None
    high_jitter_shots = off_axis = trimmed = extended = 0
    spin_active = jitter_active = 0
    for i, spot in enumerate((SPOTS[0], *tuple(SPOTS) * repeats), start=-1):
        if yaw_deg:
            spot = replace(spot, aim_error=yaw_deg if i % 2 else -yaw_deg)
        policy = deployed.controller(spot.target, camera=camera, encoder_only=joint)
        data = mj.MjData(model)
        data.qpos[:] = place(start, spot)
        requested = np.empty((STEPS, model.nu)) if motor_delay else None
        queue = {}
        captures = set(camera.late.ticks) if camera is not None else set()
        if high_noise:
            rng = np.random.default_rng(75818 + i)
            jitter = rng.normal(0, 0.0008, (STEPS, 29)) + rng.normal(0, 0.0002, 29)
            camera_noise = rng.normal(0, 0.002, (STEPS, 2))
        for tick in range(STEPS):
            before = perf_counter_ns()
            packet = None
            if tick in captures:
                queue[tick + camera.profile.latency] = observation(
                    spot, data.qpos[36:39]
                )[2:]
                if high_noise:
                    queue[tick + camera.profile.latency] += camera_noise[tick]
            if camera is not None:
                packet = queue.pop(tick, None)
            elif not joint:
                packet = observation(spot, data.qpos[36:39])[2:]
                if high_noise:
                    packet += camera_noise[tick]
            joints = data.qpos[7:36]
            if high_noise:
                joints = joints + jitter[tick]
            delivered = perf_counter_ns()
            command = policy.step(tick, packet, joints)
            if requested is not None:
                requested[tick] = command
                command = requested[max(0, tick - motor_delay)]
            data.ctrl[:] = command
            sent = perf_counter_ns()
            mj.mj_step(model, data)
            done = perf_counter_ns()
            if i >= 0:
                timed[i, tick] = (delivered - before, sent - before, done - before)
                # Sample solver telemetry after the timer. No extra forward pass.
                if workload is not None:
                    workload[i, tick] = (
                        np.count_nonzero(data.contact.flex >= 0),
                        data.nefc,
                        data.solver_niter[: data.nisland].max(initial=0),
                    )
        assert policy.finished and not queue and not np.any(data.warning.number)
        if i >= 0:
            metrics = policy.feedback_metrics()
            high_jitter_shots += int(metrics.get("high_encoder_jitter", False))
            off_axis += int(metrics.get("bearing_active", False))
            trimmed += int(metrics.get("trim_request_m") is not None)
            extended += int(metrics.get("max_range_correction_rad", 0) > 0)
            spin_active += int(metrics.get("spin_active", False))
            jitter_active += int(metrics.get("jitter_active", False))
    timed *= 1e-6
    prepared, sent, advanced = np.moveaxis(timed, -1, 0)
    controller, physics = sent - prepared, advanced - sent
    result = {
        "profile": profile,
        "shots": len(timed),
        "high_jitter_shots": high_jitter_shots,
        "off_axis_shots": off_axis,
        "trimmed_shots": trimmed,
        "extended_shots": extended,
        "spin_active_shots": spin_active,
        "jitter_active_shots": jitter_active,
        "sensor_preparation": summary(prepared),
        "controller_and_write": summary(controller),
        "physics": summary(physics),
        "sense_and_control": summary(sent),
        "decision_ticks": summary(sent[:, events]),
        "per_decision": {str(k): summary(sent[:, k]) for k in events},
        "control_and_physics": summary(advanced),
        **latency_events(prepared, sent, advanced, workload),
    }
    if workload is not None:
        result["phases"] = phase_timings(sent, advanced, workload)
    if follow:
        result["follow_through"] = {str(FOLLOW): summary(sent[:, FOLLOW])}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, default=Path("bundle"))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument(
        "--motor-delay",
        type=int,
        default=0,
        choices=range(11),
        help="ticks in the actuator queue (one tick is 2 ms)",
    )
    p.add_argument("--court", choices=COURTS, default="original")
    p.add_argument(
        "--yaw-deg",
        type=float,
        default=0.0,
        help="alternate positive and negative stance error in degrees",
    )
    p.add_argument(
        "--high-noise", action="store_true", help="exercise the noisy aim path"
    )
    args = p.parse_args()
    if args.repeats < 1:
        p.error("Use positive repeats")
    if not 0 <= args.yaw_deg <= 180:
        p.error("Use a yaw magnitude between 0 and 180 degrees")
    d = Deployment(args.bundle)
    state = {
        "script_sha256": file_sha256(Path(__file__)),
        "manifest_sha256": file_sha256(args.bundle / "manifest.json"),
        "split_final": "split_final" in d.manifest,
        "dt": DT,
        "high_noise": args.high_noise,
        "motor_delay_ticks": args.motor_delay,
        "court": args.court,
        "yaw_deg": args.yaw_deg,
        "system": platform.machine(),
        "python": platform.python_version(),
        "versions": {k: version(k) for k in ("numpy", "mujoco", "onnxruntime")},
        "measurements": [],
    }
    modes = ["joints"] if d.form == "adaptive" else ["dense", 30, 60, "joints"]
    for mode in modes:
        state["measurements"].append(
            measure(
                d,
                mode,
                args.repeats,
                high_noise=args.high_noise,
                court=args.court,
                yaw_deg=args.yaw_deg,
                motor_delay=args.motor_delay,
            )
        )
    print(json.dumps(state, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
