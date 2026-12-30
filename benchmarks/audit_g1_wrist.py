"""Measure the rigid finger axis, contact pad and forearm independently.

Use only the verified poses and the collision model shipped in a deployment.
The two signed elevations are world angles. The third angle is the unsigned
deflection of the hand relative to the forearm, independent of body pitch.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.court import NQ
from embodiedforge.basketball.hands import wrist_turn
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, PADS
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FIELDS = ("finger_axis_deg", "contact_center_deg", "bend_deg")


def _kinematics(model, states):
    """Recover the three angles and the complete hand rotation at each tick."""
    data = mj.MjData(model)
    pad = model.geom(PADS[1])
    hand = pad.bodyid[0]
    forearm = model.body("right_elbow_link").id
    direction = pad.pos / np.linalg.norm(pad.pos)
    values = np.empty((len(states), 3))
    rotations = np.empty((len(states), 3, 3))
    for i, state in enumerate(states):
        data.qpos[:] = state[:NQ]
        mj.mj_kinematics(model, data)
        frame = data.xmat[hand].reshape(3, 3)
        rotations[i] = frame
        finger = frame[:, 0]
        elbow = data.xmat[forearm].reshape(3, 3)
        values[i] = finger[2], frame[2] @ direction, elbow[:, 0] @ finger
    np.clip(values, -1, 1, out=values)
    values[:, :2] = np.arcsin(values[:, :2])
    values[:, 2] = np.arccos(values[:, 2])
    return np.rad2deg(values), rotations


def series(model, states):
    """Signed elevations of the finger axis and pad, and the unsigned bend."""
    return _kinematics(model, states)[0]


def spatial_turn(rotations):
    """Compare actual orientations over sliding 20 ms windows.

    The finger direction ignores twist about the finger. The rotation angle
    of the complete frame includes that twist. Neither uses an Euler angle.
    """
    window = round(0.250 / DT)
    span = round(0.020 / DT)
    if rotations.shape != (window + 1, 3, 3) or not np.isfinite(rotations).all():
        raise ValueError("Incomplete hand rotations")
    # The Frobenius inner product gives trace(R0.T @ R1). Column 0 alone
    # gives the cosine between the two unit vectors along the fingers.
    products = rotations[:-span] * rotations[span:]
    finger = products[:, :, 0].sum(axis=1)
    hand = (products.sum(axis=(1, 2)) - 1) / 2
    angles = np.rad2deg(np.arccos(np.clip([finger, hand], -1, 1)))
    return {
        f"{stat}_20ms_{name}_turn_deg": float(fn(values))
        for name, values in zip(("finger", "hand"), angles, strict=True)
        for stat, fn in (
            ("largest", np.max),
            ("rms", lambda x: np.sqrt(np.mean(x * x))),
        )
    }


def crossing(curve):
    below = np.flatnonzero(np.asarray(curve) < 0)
    return round(int(below[0]) * DT * 1000) if below.size else None


def timings(shots, key):
    observed = [s[key] for s in shots.values() if s[key] is not None]
    return {
        "observed": len(observed),
        "not_observed": len(shots) - len(observed),
        "min_ms": min(observed, default=None),
        "median_ms": float(np.median(observed)) if observed else None,
        "max_ms": max(observed, default=None),
    }


def follow_through(angles):
    """Measure an aligned 250 ms follow-through at 500 Hz.

    The elevation of a rotating finger is a projected angle. Report its
    drop over 20 ms (one 50 fps frame), not a joint or body angular speed.
    """
    window = round(0.250 / DT)
    span = round(0.020 / DT)
    mark = round(0.120 / DT)
    if angles.shape != (window + 1, 3) or not np.isfinite(angles).all():
        raise ValueError("Incomplete follow-through")
    axis, contact, bend = angles.T
    negative = np.flatnonzero(axis < 0)
    rebound = bool(negative.size and np.any(axis[negative[0] :] >= 0))
    return dict(
        finger_below_ms=crossing(axis),
        contact_below_ms=crossing(contact),
        returned_above=rebound,
        finger_120_deg=float(axis[mark]),
        contact_120_deg=float(contact[mark]),
        bend_120_deg=float(bend[mark]),
        finger_250_deg=float(axis[-1]),
        largest_20ms_drop_deg=float(np.maximum(0, axis[:-span] - axis[span:]).max()),
    )


def _summary(shots):
    def stats(key):
        samples = [r[key] for r in shots.values()]
        return dict(
            zip(
                ("min", "median", "p95", "max"),
                np.percentile(samples, (0, 50, 95, 100)).tolist(),
                strict=True,
            )
        )

    return {
        "shots": len(shots),
        "finger_axis": timings(shots, "finger_below_ms"),
        "contact_center": timings(shots, "contact_below_ms"),
        "returned_above": sum(r["returned_above"] for r in shots.values()),
        **{
            field: stats(field)
            for field in next(iter(shots.values()))
            if field.endswith("_deg")
        },
    }


def measure_stream(bundle, stream, rate):
    """Reintegrate paired sensor runs, checking every score before measuring."""
    from review_g1_trial import _model, _simulate, _trials

    from embodiedforge.basketball.deploy import Deployment

    manifest = file_sha256(bundle / "manifest.json")
    meta = json.loads((stream / "run.json").read_bytes())
    cases = _trials([(stream, i) for i in range(meta["trials"])], manifest, rate)
    if not cases:
        raise ValueError("No trials in stream audit")
    actor = Deployment(bundle)
    model = _model(actor, meta)
    body = actor.model()
    modes = {f"{rate}hz": rate, "joints": None}
    results = {name: {} for name in modes}
    for index, settings, pair in cases:
        for mode, camera in modes.items():
            row = pair[mode]
            _, scored, _, metrics = _simulate(
                actor, model, settings, index, row, camera, True
            )
            first = round(metrics["release_s"] / DT)
            last = first + round(0.250 / DT)
            angles, rotations = _kinematics(body, scored.states[first : last + 1])
            entry = follow_through(angles) | spatial_turn(rotations)
            if (
                entry["contact_below_ms"]
                != metrics["right_hand_turn"]["below_wrist_ms"]
            ):
                raise ValueError("Wrist timing differs from the stream score")
            results[mode][row["name"]] = dict(
                release_ms=round(1000 * first * DT), **entry
            )
        if (index + 1) % 16 == 0:
            print(f"Verified {index + 1}/{len(cases)} pairs", flush=True)
    return dict(
        source=meta["shots_sha256"],
        manifest_sha256=manifest,
        window_ms=250,
        dt=DT,
        summary={mode: _summary(rows) for mode, rows in results.items()},
        shots=results,
    )


def measure(bundle, evaluation):
    record = load_recording(evaluation)
    court = bundle / "court.xml"
    same_model = record.run["court_sha256"] == file_sha256(court)
    if record.run.get("form") != "overhead" or not same_model:
        raise ValueError("Expected an overhead recording on the same G1 model")
    model = mj.MjModel.from_xml_path(str(court))
    shots = {}
    samples = (0, 80, 100, 110, 120, 140, 160, 200, 250)
    ticks = [round(ms / (1000 * DT)) for ms in samples]
    for row, states in zip(record.shots, record.states, strict=True):
        k = round(row["release_s"] / DT)
        angles, rotations = _kinematics(model, states[k : k + ticks[-1] + 1])
        if len(angles) != ticks[-1] + 1:
            raise ValueError("Incomplete follow-through")
        center = crossing(angles[:, 1])
        # Earlier recordings predate the turn metric. Recompute it from
        # the verified states rather than discarding those comparisons.
        turn = row.get("right_hand_turn")
        if turn is None:
            turn = wrist_turn(model, states, row["release_s"])
        if center != turn["below_wrist_ms"]:
            raise ValueError("Reconstructed contact timing disagrees with the score")
        shots[row["name"]] = {
            "release_ms": round(k * DT * 1000),
            **follow_through(angles),
            **spatial_turn(rotations),
            "angles_after_ms": {
                str(ms): dict(zip(FIELDS, angles[tick].tolist(), strict=True))
                for ms, tick in zip(samples, ticks, strict=True)
            },
        }
    return {
        "source": record.run["recordings"]["policy"]["sha256"],
        "court_sha256": record.run["court_sha256"],
        "window_ms": samples[-1],
        "dt": DT,
        "summary": _summary(shots),
        "shots": shots,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evaluation", type=Path, help="fixed-position recording")
    source.add_argument("--stream", type=Path, help="completed --settle stream audit")
    parser.add_argument("--rate", type=int, default=60, help="paired camera rate in Hz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    results = (
        measure_stream(args.bundle, args.stream, args.rate)
        if args.stream
        else measure(args.bundle, args.evaluation)
    )
    write_json(args.output, results)
    print(results["summary"])
