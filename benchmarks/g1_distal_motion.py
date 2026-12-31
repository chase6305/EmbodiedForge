"""Resolve contact and normal separation at the visible G1 fingertips.

The normal speed is the instantaneous derivative of the collision distance,
including while no force is available. Positive values mean separation.
Compare against the first elliptic constraint row on every active contact.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import DISTAL

from embodiedforge.basketball.court import NQ, NV
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256


def motion(model, states, controls):
    """Replay one arena shot from reset, including the net and solver history."""
    if (
        model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        or model.opt.timestep != DT
        or states.shape != (len(controls) + 1, NQ + NV)
        or controls.shape[1:] != (model.nu,)
    ):
        raise ValueError("Expected a native G1 replay with elliptic contacts")
    data = mj.MjData(model)
    data.qpos[:NQ] = states[0, :NQ]
    data.qvel[:NV] = states[0, NQ:]
    ball = model.geom("ball").id
    tips = {
        model.geom(contact_name(side, name)).id: (i, j)
        for i, side in enumerate(SIDES)
        for j, name in enumerate(DISTAL)
    }
    body = [model.body(f"{s}_wrist_yaw_link").id for s in SIDES]
    shape = (len(controls), len(body), len(DISTAL))
    gap, speed = np.empty(shape), np.empty(shape)
    force = np.zeros(shape)
    sampled = np.zeros(shape, dtype=bool)
    jac = np.empty((3, model.nv))
    wrench = np.empty(6)
    for t, command in enumerate(controls):
        incoming = data.qvel.copy()
        data.ctrl[:] = command
        mj.mj_step(model, data)
        state = np.concatenate((data.qpos[:NQ], data.qvel[:NV]))
        if not np.allclose(state, states[t + 1], rtol=0, atol=1e-8):
            raise ValueError("The fingertip replay diverged from the recorded poses")
        # mj_step leaves kinematics and constraints at the incoming pose.
        # Project both rigid body velocities at the ball centre. Moving the
        # evaluation point along the normal leaves this component unchanged.
        centre = data.geom_xpos[ball]
        velocities = []
        for b in (model.geom_bodyid[ball], *body):
            mj.mj_jac(model, data, jac, None, centre, b)
            velocities.append(jac @ incoming)
        for geom, (side, digit) in tips.items():
            delta = centre - nearest_cap(model, data, geom, centre)
            r = np.linalg.norm(delta)
            gap[t, side, digit] = 1000 * (
                r - model.geom_size[ball, 0] - model.geom_size[geom, 0]
            )
            relative = velocities[0] - velocities[side + 1]
            speed[t, side, digit] = 1000 * (delta @ relative) / r
        for k, c in enumerate(data.contact):
            if ball not in c.geom:
                continue
            geom = c.geom[0] if c.geom[1] == ball else c.geom[1]
            if geom not in tips or c.efc_address < 0:
                continue
            key = (t, *tips[geom])
            if (
                abs(gap[key] - 1000 * c.dist) > 1e-5
                or abs(speed[key] - 1000 * data.efc_vel[c.efc_address]) > 1e-5
            ):
                raise ArithmeticError("Fingertip normal disagrees with the contact row")
            sampled[key] = True
            mj.mj_contactForce(model, data, k, wrench)
            force[key] += wrench[0]
    return gap, speed, force, sampled


def audit(root, recording, indices):
    """Bind visual distances to the same finger, shot, policy and native clock."""
    folder = root / "distal"
    path = folder / "distal.npz"
    info = json.loads((folder / "run.json").read_bytes())
    actor = Deployment(root / "deploy")
    if (
        info["kind"] != "g1-distal-surfaces"
        or info["dt_s"] != DT
        or info["hands"] != list(SIDES)
        or info["digits"] != list(DISTAL)
        or info["shots"] != [s.name for s in SPOTS]
        or info["middle_capsule"] != recording.middle_capsule
        or info["points_sha256"] != file_sha256(root / "points/points.csv")
        or info["data_sha256"] != file_sha256(path)
        or info["recording_sha256"] != recording.run["recordings"]["policy"]["sha256"]
        or recording.run["court"] != "arena"
        or any(
            info[k] != recording.run[k] or info[k] != actor.manifest[k]
            for k in ("policy_sha256", "court_sha256")
        )
    ):
        raise ValueError("Different distal surface audit or arena")
    model = actor.model(court="arena")
    steps = info["steps"]
    samples = [
        motion(model, recording.states[i, : steps + 1], recording.commands[i, :steps])
        for i in indices
    ]
    gap, speed, force, sampled = (np.stack(a) for a in zip(*samples, strict=True))
    key = "capsule_gap_mm" if recording.middle_capsule else "sphere_gap_mm"
    with np.load(path, allow_pickle=False) as arrays:
        np.testing.assert_allclose(gap, arrays[key][indices], rtol=0, atol=1e-5)
        np.testing.assert_allclose(force, arrays["force_n"][indices], rtol=0, atol=1e-5)
        result = {k: arrays[k][indices] for k in ("mesh_gap_mm", "force_n", "region_n")}
    result.update(collider_mm=gap, speed_mm_s=speed, sampled=sampled)
    if any(a.shape != gap.shape or not np.isfinite(a).all() for a in result.values()):
        raise ValueError("Missing or nonfinite fingertip measurements")
    return result


def readings(measured, hands):
    """Use the same digit order as the player and limit links to measured steps."""
    order = [DISTAL.index(p) for p in ("index", "middle", "ring", "little")]
    total = np.array(hands["loads"])
    steps = min(len(total), measured["region_n"].shape[1])
    fields = {k: row[0, :steps][:, :, order] for k, row in measured.items()}
    np.testing.assert_allclose(
        fields["region_n"], total[:steps, :, :4], atol=1e-6, rtol=0
    )
    return {
        k: v.round(6).tolist() if k != "sampled" else v.tolist()
        for k, v in fields.items()
        if k != "region_n"
    }


def summary(measured):
    idle = (measured["mesh_gap_mm"] < -0.01) & (measured["region_n"] <= 1e-6)
    touch = idle & measured["sampled"]
    rate = measured["speed_mm_s"]
    return dict(
        unloaded_overlap=int(idle.sum()),
        outside_contact=int((idle & ~touch).sum()),
        separating=int((touch & (rate > 0)).sum()),
        approaching=int((touch & (rate < 0)).sum()),
        stationary=int((touch & (rate == 0)).sum()),
        contact_rows=int(measured["sampled"].sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    data = audit(root, load_recording(root / "arena"), list(range(len(SPOTS))))
    print(json.dumps(summary(data), indent=2))
