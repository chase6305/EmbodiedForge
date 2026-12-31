"""Measure ball rotation from orientation samples and check the two-arm finish.

Backspin is the angular velocity projected onto the horizontal axis pointing
to the right of the shot. Reconstruct that quantity from consecutive ball
quaternions, independently of the free-joint rates used by the scorer.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hold import kinematics, measure

from embodiedforge.basketball.motion import SPOTS, rotation
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, build_scene
from embodiedforge.basketball.spin import FIRST
from embodiedforge.runtime.artifacts import write_json


def rotation_trace(states, angle):
    """Return forward, backspin and vertical rates at the END of each step."""
    q = np.ascontiguousarray(states[:, 39:43], dtype=np.float64)
    if not np.allclose(np.linalg.norm(q, axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError("Invalid ball quaternion")
    out = np.zeros((len(q), 3))
    local = np.empty(3)
    for k in range(1, len(q)):
        mj.mju_subQuat(local, q[k], q[k - 1])
        mj.mju_rotVecQuat(out[k], local, q[k - 1])
    out[:, :2] = out[:, :2] @ rotation(np.deg2rad(angle))
    out[:, 1] *= -1
    return out / DT


def paired(previous, current):
    a, b = load_recording(previous), load_recording(current)
    verify_pair(a, b)
    return a, b


def verify_pair(a, b):
    # The first pulse sample is pinned at zero. Check the state reached
    # after this command as well as all earlier states and motor targets.
    common = FIRST + 1
    if (
        a.run.get("form") != "overhead"
        or not a.run.get("recovery_sha256")
        or not b.run.get("steering_sha256")
        or a.run.get("steering_sha256") == b.run["steering_sha256"]
        or any(
            a.run.get(k) != b.run.get(k)
            for k in (
                "form",
                "world_sha256",
                "court",
                "policy_sha256",
                "recovery_sha256",
                "correction_sha256",
                "court_sha256",
                "encoders_sha256",
                "bias_estimator_sha256",
            )
        )
        or a.commands[:, :common].tobytes() != b.commands[:, :common].tobytes()
        or a.states[:, : common + 1].tobytes() != b.states[:, : common + 1].tobytes()
    ):
        raise ValueError("Expected a matched pair with the same hold and preparation")
    for i, (before, after) in enumerate(zip(a.shots, b.shots, strict=True)):
        if (
            "spin_active" in before
            or type(after.get("spin_active")) is not bool
            or after["spin_active"] != (after.get("spin_gate") == "active")
            or any(before[k] != after[k] for k in ("angle", "distance", "aim_error"))
        ):
            raise ValueError("Expected the hold and its conditional backspin variant")
        if not after["spin_active"] and (
            a.commands[i].tobytes() != b.commands[i].tobytes()
            or a.states[i].tobytes() != b.states[i].tobytes()
            or a.net is not None
            and a.net[i].tobytes() != b.net[i].tobytes()
        ):
            raise ValueError("A declined pulse changed the throw")


def ball_metrics(states, shot):
    release = round(shot["release_s"] / DT)
    if release <= FIRST or release + round(0.5 / DT) >= len(states):
        raise ValueError("Incomplete release")
    omega = rotation_trace(states, shot["angle"])
    forward, spin, vertical = omega[release]
    disagreement = abs(float(spin) - shot["backspin_rad_s"])
    if not disagreement < 1e-6:
        raise ValueError("Release rate differs from the measured ball rotation")
    window = omega[release + 1 : release + round(0.5 / DT) + 1]
    return dict(
        release_tick=release,
        backspin_rad_s=float(spin),
        forward_rate_rad_s=float(forward),
        vertical_rate_rad_s=float(vertical),
        spin_axis_error_deg=float(
            np.rad2deg(np.arctan2(np.hypot(forward, vertical), spin))
        ),
        rate_disagreement_rad_s=disagreement,
        projected_revolutions_500ms=float(window[:, 1].sum() * DT / (2 * np.pi)),
        max_free_flight_drift_rad_s=float(np.max(np.abs(window - omega[release]))),
        apex_m=float(states[release:, 38].max()),
        radial_cm=shot["radial_cm"],
    )


def audit(previous, current, source=None):
    a, b = paired(previous, current)
    model = build_scene(source, form="overhead")
    out = dict(
        dt=DT,
        shared_commands=FIRST + 1,
        shared_states=FIRST + 2,
        camera=not bool(b.run.get("encoders_sha256")),
        guide_min_axis_deg=65,
        hook_max_axis_deg=-10,
        min_forearm_deg=45,
        hold_window_ms=700,
    )
    for name, rec in (("previous", a), ("current", b)):
        rows = {}
        for spot, shot, states in zip(SPOTS, rec.shots, rec.states, strict=True):
            ball = ball_metrics(states, shot)
            trace = kinematics(model, states)
            release = ball["release_tick"]
            rows[spot.name] = dict(
                **ball,
                spin_gate=shot.get("spin_gate"),
                foot_slip_mm=shot["foot_slip_mm"],
                foot_min_n=shot["foot_min_n"],
                **measure(trace, release),
            )
        out[name] = dict(sha256=rec.run["recordings"]["policy"]["sha256"], shots=rows)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--g1", type=Path, help="G1 XML or the exported court.xml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, audit(args.previous, args.current, args.g1))
