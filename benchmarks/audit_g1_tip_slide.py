"""Audit relative fingertip motion in an exported G1 arena recording.

Use the native contact velocity, including both bodies' rotations. Verify
it independently at the solver point with the two rigid-body Jacobians.
Report speed while loaded alongside contact duration and total path length.
Rolling of the sphere is not by itself evidence of sliding.
"""

import argparse
from pathlib import Path

import numpy as np

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.tip_motion import WINDOWS, metrics, velocities
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def audit(root, output):
    record = load_recording(root / "arena")
    actor = Deployment(root / "deploy")
    if (
        actor.form != "adaptive"
        or record.hand_region_loads_n is None
        or not record.cradle
        or record.run["policy_sha256"] != actor.manifest["policy_sha256"]
        or record.run["court_sha256"] != actor.manifest["court_sha256"]
    ):
        raise ValueError("Expected the paired adaptive deployment and arena recording")
    model = actor.model()
    rows, signals = [], []
    for shot, x, u, loads in zip(
        record.shots,
        record.states,
        record.commands,
        record.hand_region_loads_n,
        strict=True,
    ):
        n, v, r, error = velocities(model, x, u, loads)
        phases = {k: metrics(n[w], v[w], r[w]) for k, w in WINDOWS.items()}
        rows.append(dict(name=shot["name"], max_velocity_error_m_s=error, **phases))
        signals.append((n, v, r))
    output.mkdir(parents=True, exist_ok=False)
    path = output / "samples.npz"
    normal, velocity, ratio = (np.stack(a) for a in zip(*signals, strict=True))
    np.savez_compressed(
        path, normal_n=normal, velocity_m_s=velocity, friction_ratio=ratio
    )
    write_json(
        output / "run.json",
        dict(
            kind="g1-contact-slide",
            manifest_sha256=file_sha256(root / "deploy/manifest.json"),
            recording_sha256=file_sha256(root / "arena/run.json"),
            samples_sha256=file_sha256(path),
            fingers=SUPPORT,
            sides=SIDES,
            dt=DT,
            threshold_n=THRESHOLD_N,
            ticks={k: [w.start, w.stop] for k, w in WINDOWS.items()},
            shots=rows,
        ),
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    for shot in audit(**vars(parser.parse_args())):
        print(shot["name"], shot["lift"]["combined"])
