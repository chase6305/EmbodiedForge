"""Compare the guide hand, the shooting hand and heel landing at 500 Hz.

A descriptive two-arm hold requires both wrists above the head collision
sphere, an elevated right forearm and downward pointing fingers. Measure
actual link poses, including rotation about the finger axis. The fixed
rubber hand has no individual finger actuators.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, PADS, SIDES, SOLES, build_scene
from embodiedforge.basketball.wrist import HOLD_FIRST
from embodiedforge.runtime.artifacts import write_json


@dataclass(frozen=True)
class Trace:
    wrist: np.ndarray
    frame: np.ndarray
    finger: np.ndarray
    forearm: np.ndarray
    crown: np.ndarray
    heel: np.ndarray


def kinematics(model, states):
    """Extract the two link frames and the lowest rear pad on each foot."""
    data = mj.MjData(model)
    palms = [model.geom(name).bodyid[0] for name in PADS]
    elbows = [model.body(side + "_elbow_link").id for side in SIDES]
    ids = [model.geom(key).id for key in ("head_collision", *SOLES[:2], *SOLES[4:6])]
    links = model.geom_bodyid[ids]
    offsets = model.geom_pos[ids]
    radii = model.geom_size[ids, 0].copy()
    radii[1:] *= -1
    n = len(states)
    wrist = np.empty((n, 2, 3))
    forearm = np.empty_like(wrist)
    frame = np.empty((n, 2, 3, 3))
    heights = np.empty((n, 5))
    for i, s in enumerate(states):
        data.qpos[:] = s[: model.nq]
        mj.mj_kinematics(model, data)
        wrist[i] = data.xpos[palms]
        frame[i] = data.xmat[palms].reshape(2, 3, 3)
        forearm[i] = wrist[i] - data.xpos[elbows]
        heights[i] = (
            data.xpos[links, 2] + (data.xmat[links, 6:] * offsets).sum(1) + radii
        )
    angles = np.rad2deg(
        np.arctan2(forearm[:, :, 2], np.linalg.norm(forearm[:, :, :2], axis=2))
    )
    finger = np.rad2deg(np.arcsin(frame[:, :, 2, 0].clip(-1, 1)))
    return Trace(
        wrist,
        frame,
        finger,
        angles,
        heights[:, 0],
        heights[:, 1:].reshape(n, 2, 2).min(2),
    )


def paired(previous, current):
    """Check causal alignment, including the state after the last shared command."""
    a, b = load_recording(previous), load_recording(current)
    verify_hold(a, b)
    return a, b


def verify_hold(a, b):
    """Check that adding the two-hand follow-through preserved the launch."""
    common = HOLD_FIRST + 1
    if (
        a.run.get("form") != "overhead"
        or not a.run.get("recovery_sha256")
        or a.run["recovery_sha256"] == b.run.get("recovery_sha256")
        or any(
            a.run.get(k) != b.run.get(k)
            for k in (
                "form",
                "world_sha256",
                "court",
                "policy_sha256",
                "court_sha256",
                "encoders_sha256",
                "steering_sha256",
            )
        )
        or a.commands[:, :common].tobytes() != b.commands[:, :common].tobytes()
        or a.states[:, : common + 1].tobytes() != b.states[:, : common + 1].tobytes()
        or any(
            x["release_s"] != y["release_s"] or x["release_s"] >= common * DT
            for x, y in zip(a.shots, b.shots, strict=True)
        )
    ):
        raise ValueError("Expected matched throws with the same launch before the hold")


def longest(mask):
    """First longest interval in milliseconds. Adjacent samples span one tick."""
    edges = np.diff(np.pad(np.asarray(mask, dtype=np.int8), (1, 1)))
    first = np.flatnonzero(edges == 1)
    if not len(first):
        return dict(start_ms=None, end_ms=None, span_ms=0)
    last = np.flatnonzero(edges == -1) - 1
    i = np.argmax(last - first)
    tick_ms = round(DT * 1000)
    return dict(
        start_ms=int(first[i]) * tick_ms,
        end_ms=int(last[i]) * tick_ms,
        span_ms=int(last[i] - first[i]) * tick_ms,
    )


def _landing(height, release):
    # A small contact can precede the main heel lift. Measure the first
    # downward zero crossing after the maximum clearance in this window.
    end = release + round(0.45 / DT)
    peak = release + int(np.argmax(height[release : end + 1]))
    crossing = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0)) + 1
    after = crossing[(crossing > peak) & (crossing <= end)]
    if not len(after):
        return None
    k = int(after[0])
    return dict(
        tick=k,
        peak_clearance_mm=float(1000 * height[peak]),
        ms=round((k - release) * DT * 1000),
        descent_m_s=float((height[k - 1] - height[k]) / DT),
        crossings=len(after),
    )


def measure(values, release):
    if release < 0 or release + round(0.85 / DT) >= len(values.wrist):
        raise ValueError("Incomplete follow-through")
    samples = {}
    for ms in (120, 160, 200, 250, 300, 400, 500, 600):
        tick = release + round(ms * 0.001 / DT)
        samples[str(ms)] = dict(
            left_wrist_m=float(values.wrist[tick, 0, 2]),
            right_wrist_m=float(values.wrist[tick, 1, 2]),
            head_top_m=float(values.crown[tick]),
            left_axis_deg=float(values.finger[tick, 0]),
            right_axis_deg=float(values.finger[tick, 1]),
            right_forearm_deg=float(values.forearm[tick, 1]),
        )
    window = slice(release, release + round(0.70 / DT) + 1)
    raised = values.wrist[window, :, 2] > values.crown[window, None]
    guide = raised[:, 0] & (values.finger[window, 0] >= 65)
    hook = (
        raised[:, 1]
        & (values.forearm[window, 1] >= 45)
        & (values.finger[window, 1] <= -10)
    )
    turn = values.frame[release : release + round(0.85 / DT) + 1]
    span = round(0.020 / DT)
    cosine = ((turn[:-span] * turn[span:]).sum((-2, -1)) - 1) * 0.5
    angles = np.rad2deg(np.arccos(cosine.clip(-1, 1)))
    return dict(
        samples=samples,
        guide=longest(guide),
        hook=longest(hook),
        together=longest(guide & hook),
        heel=[_landing(y, release) for y in values.heel.T],
        peak_hand_turn_20ms_deg=angles.max(0).tolist(),
        peak_return_turn_20ms_deg=angles[round(0.25 / DT) :].max(0).tolist(),
    )


def audit(previous, current, source=None):
    a, b = paired(previous, current)
    model = build_scene(source, form="overhead")
    out = dict(
        dt=DT,
        shared_commands=HOLD_FIRST + 1,
        shared_states=HOLD_FIRST + 2,
        max_ball_center_difference_m=float(
            np.linalg.norm(b.states[:, :, 36:39] - a.states[:, :, 36:39], axis=2).max()
        ),
        guide_min_axis_deg=65,
        hook_max_axis_deg=-10,
        min_forearm_deg=45,
        hold_window_ms=700,
        camera=not bool(b.run.get("encoders_sha256")),
    )
    for name, rec in (("previous", a), ("current", b)):
        rows = {}
        for shot, states in zip(rec.shots, rec.states, strict=True):
            release = round(shot["release_s"] / DT)
            metric = measure(kinematics(model, states), release)
            rows[shot["name"]] = dict(
                release_tick=release,
                foot_slip_mm=shot["foot_slip_mm"],
                foot_min_n=shot["foot_min_n"],
                **metric,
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
