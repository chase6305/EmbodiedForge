"""Resolve the load on the free basketball through catch, push and flight.

Transform contact wrenches into world axes and orient them on the ball.
Independently use the recorded changes of linear and angular momentum.
The hollow sphere has isotropic inertia and a free joint at its centre.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.court import NQ, NV
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import LIFT, PUSH
from embodiedforge.basketball.hand_geometry import (
    PATCHES,
    REGIONS,
    contact_name,
    region,
)
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

HORIZON = 380
# Correspond to 4e-8 N s and 6e-9 N m s per step, respectively.
FORCE_TOL_N = 2e-5
TORQUE_TOL_NM = 3e-6
EPS_N = 1e-6


def world_wrench(frame, force, arm, ball_second):
    """The solver's contact-frame wrench acts on the second body."""
    direction = 1 if ball_second else -1
    normal = direction * force[0] * frame[0]
    shear = direction * (force[1:3] @ frame[1:])
    moment = np.cross(arm, normal + shear) + direction * (force[3:] @ frame)
    return normal, shear, moment


def momentum(model, states, *, substeps=1, packed=False):
    """Infer external contact force and moment from the measured motion."""
    joint = model.joint("ball_free")
    body = model.body("basketball")
    p = int(joint.qposadr[0])
    # In a flexible court the net's positions and velocities are omitted
    # from the compact state. Its contacts still enter the momentum balance.
    if type(substeps) is not int or substeps not in (1, 2, 4):
        raise ValueError("Unexpected basketball physics clock")
    dt = DT / substeps
    width = NQ if packed else model.nq
    v = width + int(joint.dofadr[0])
    if (
        joint.type[0] != mj.mjtJoint.mjJNT_FREE
        or states.ndim != 2
        or len(states) < 2
        or states.shape[1] != width + (NV if packed else model.nv)
        or p + 7 > width
        or v + 6 > states.shape[1]
        or model.opt.timestep != dt
        or model.opt.integrator != mj.mjtIntegrator.mjINT_EULER
        or np.any(body.ipos)
        or not np.all(body.inertia == body.inertia[0])
        or not np.isfinite(states).all()
    ):
        raise ValueError(
            "Expected the free spherical G1 basketball on the selected clock"
        )
    velocity = states[:, v : v + 3]
    omega = np.empty_like(velocity)
    for out, row in zip(omega, states, strict=True):
        mj.mju_rotVecQuat(out, row[v + 3 : v + 6], row[p + 3 : p + 7])
    mass = body.mass[0]
    force = mass * (np.diff(velocity, axis=0) / dt - model.opt.gravity)
    torque = body.inertia[0] * np.diff(omega, axis=0) / dt
    # Semi-implicit Euler transports the centre with the end-of-step velocity.
    displacement = np.diff(states[:, p : p + 3], axis=0)
    np.testing.assert_allclose(displacement, dt * velocity[1:], atol=1e-10, rtol=0)
    return force, torque


def contacts(model, states, commands, loads):
    """Reconstruct signed world forces on each hand from incoming states."""
    steps = len(commands)
    if (
        states.shape != (steps + 1, model.nq + model.nv)
        or commands.shape != (steps, model.nu)
        or loads.shape != (steps, len(SIDES), len(REGIONS))
        or not np.isfinite(commands).all()
        or not np.isfinite(loads).all()
    ):
        raise ValueError("Expected complete and aligned hand and ball records")
    ball = model.geom("ball").id
    pads = {
        model.geom(contact_name(side, part)).id: (h, region(part))
        for h, side in enumerate(SIDES)
        for part in PATCHES
    }
    expected_force, expected_torque = momentum(model, states)
    data = mj.MjData(model)
    grouped = np.zeros_like(loads, dtype=float)
    out = np.zeros((3, steps, len(SIDES), 3))
    tmp = np.empty(6)
    for tick, command in enumerate(commands):
        data.qpos[:] = states[tick, : model.nq]
        data.qvel[:] = states[tick, model.nq :]
        data.ctrl[:] = command
        mj.mj_forward(model, data)
        if data.warning.number.any():
            raise ArithmeticError("Unstable reconstruction of basketball contacts")
        for j, c in enumerate(data.contact):
            a, b = c.geom
            if c.efc_address < 0 or ball not in (a, b):
                continue
            mj.mj_contactForce(model, data, j, tmp)
            if tmp[0] <= 0:
                continue
            other = b if a == ball else a
            if other not in pads:
                if tmp[0] > EPS_N:
                    raise ArithmeticError(
                        f"Ball loaded by {model.geom(other).name} at step {tick}"
                    )
                continue
            h, part = pads[other]
            grouped[tick, h, part] += tmp[0]
            out[:, tick, h] += world_wrench(
                c.frame.reshape(3, 3), tmp, c.pos - data.geom_xpos[ball], ball == b
            )
    np.testing.assert_allclose(grouped, loads, atol=3e-6, rtol=2e-6)
    return dict(
        normal_n=out[0],
        friction_n=out[1],
        moment_nm=out[2],
        inferred_n=expected_force,
        inferred_nm=expected_torque,
        load_n=grouped.sum(axis=-1),
    )


def summarize(data, release, mass, gravity):
    """Check every interval, including the free motion on both sides."""
    normal = data["normal_n"]
    friction = data["friction_n"]
    moment = data["moment_nm"]
    force = normal + friction
    mismatch = force.sum(1) - data["inferred_n"]
    rotation = moment.sum(1) - data["inferred_nm"]
    linear = float(np.linalg.norm(mismatch, axis=-1).max())
    angular = float(np.linalg.norm(rotation, axis=-1).max())
    if not (linear <= FORCE_TOL_N and angular <= TORQUE_TOL_NM):
        raise ArithmeticError(
            f"Ball momentum mismatch {linear:.6g} N and {angular:.6g} N m"
        )
    active = data["load_n"] > EPS_N
    touched = np.flatnonzero(active.any(1))
    if (
        not len(touched)
        or touched[0] == 0
        or release != touched[-1] + 1
        or not active.any(0).all()
        or len(active) - release < round(0.2 / DT)
    ):
        raise ValueError("Expected a free start and at least 200 ms of free flight")
    weight = -mass * gravity[2]

    def phase(window):
        nz = normal[window, :, 2].sum(0) * DT
        fz = friction[window, :, 2].sum(0) * DT
        by_hand = nz + fz
        downward = weight * len(force[window]) * DT
        return dict(
            normal_z_ns=nz.tolist(),
            friction_z_ns=fz.tolist(),
            hand_z_ns=by_hand.tolist(),
            weight_ns=float(downward),
            net_z_ns=float(by_hand.sum() - downward),
        )

    return dict(
        first_steps=active.argmax(0).tolist(),
        last_steps=(len(active) - 1 - active[::-1].argmax(0)).tolist(),
        release_step=release,
        free_start_ms=int(round(touched[0] * DT * 1000)),
        flight_ms=int(round((len(active) - release) * DT * 1000)),
        max_force_error_n=linear,
        max_moment_error_nm=angular,
        free_max_n=float(
            np.linalg.norm(data["inferred_n"][~active.any(1)], axis=-1).max()
        ),
        lift=phase(LIFT),
        push=phase(slice(*PUSH)),
        to_release=phase(slice(0, release)),
    )


def marks(shot):
    """Nominal force-film keyframes, measured on the simulation clock."""
    first = min(shot["first_steps"])
    last = shot["last_steps"][0]
    release = shot["release_step"]
    return {
        first // 2: "自由下落",
        first: "首次接触",
        max(shot["first_steps"]) + 9: "双手接球",
        106: "双手控球",
        last + 1: "左手撤离",
        max(245, last + 2): "右手推球",
        release + 4: "离手飞行",
    }


def audit(root, output):
    record = load_recording(root / "arena")
    actor = Deployment(root / "deploy")
    if (
        not record.cradle
        or actor.form != "adaptive"
        or record.hand_region_loads_n is None
        or record.run["policy_sha256"] != actor.manifest["policy_sha256"]
        or record.run["court_sha256"] != actor.manifest["court_sha256"]
    ):
        raise ValueError("Expected a matched G1 capture and arena recording")
    model = actor.model()
    mass = float(model.body("basketball").mass[0])
    rows = []
    traces = []
    for shot, x, u, loads in zip(
        record.shots,
        record.states,
        record.commands,
        record.hand_region_loads_n,
        strict=True,
    ):
        data = contacts(model, x[: HORIZON + 1], u[:HORIZON], loads[:HORIZON])
        release = round(shot["release_s"] / DT)
        stats = summarize(data, release, mass, model.opt.gravity)
        rows.append(dict(name=shot["name"], **stats))
        traces.append(data)
    output.mkdir(exist_ok=False, parents=True)
    file = output / "samples.npz"
    np.savez_compressed(
        file, **{k: np.stack([x[k] for x in traces]) for k in traces[0]}
    )
    info = dict(
        kind="g1-ball-momentum",
        dt=DT,
        steps=HORIZON,
        sides=SIDES,
        manifest_sha256=file_sha256(root / "deploy/manifest.json"),
        recording_sha256=file_sha256(root / "arena/run.json"),
        samples_sha256=file_sha256(file),
        mass_kg=mass,
        gravity_m_s2=model.opt.gravity.tolist(),
        shots=rows,
    )
    write_json(output / "run.json", info)
    print(
        "shots",
        len(rows),
        "max residual N",
        max(row["max_force_error_n"] for row in rows),
        "N m",
        max(row["max_moment_error_nm"] for row in rows),
    )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
