"""Optional post-release PD recovery for the recorded G1 overhead simulation.

The shot controller is unmodified. In this separate experiment only, read
pelvis pitch rate from the simulated base gyro after the follow-through.
"""

from dataclasses import replace

import mujoco as mj
import numpy as np

from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.replay import _actuator_metrics, _demand_metrics, score
from embodiedforge.basketball.scene import DT, RIM_SEGMENTS, SOLES, build_scene
from embodiedforge.runtime.artifacts import write_json

START = 290
END = 2300


def recovery_targets(commands):
    u = np.pad(commands, ((0, END - STEPS), (0, 0)), mode="edge")
    # A C2 blend, with the guide arm returning before the shooting arm.
    for start, end, idx, sign in [(START, 760, 15, 1), (401, 830, 22, -1)]:
        x = np.clip((np.arange(END) - start) / (end - start), 0, 1)[:, None]
        blend = x**3 * (10 + x * (-15 + 6 * x))
        arm = u[:, idx : idx + 7]
        arm += blend * ([0, sign * 0.21, 0, 0.70, 0, 0, 0] - arm)
    x = np.clip((np.arange(END) - 300) / 400, 0, 1)
    u[:, [4, 10]] += 0.025 * (x * x * (3 - 2 * x))[:, None]
    return u


def simulate(model, states, commands):
    data = mj.MjData(model)
    data.qpos[:] = states[0, : model.nq]
    data.qvel[:] = states[0, model.nq :]
    u = recovery_targets(commands)
    torso = model.body("torso_link").id
    feet = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    soles = {model.geom(x).id: int(x.startswith("right")) for x in SOLES}
    ball = model.geom("ball").id
    floor = model.geom("floor").id
    rim = {model.geom(f"rim_{k}").id for k in range(RIM_SEGMENTS)}
    board = model.geom("board").id
    hit_rim = hit_board = False
    forces = np.empty_like(u)
    q = np.empty((END + 1, model.nq + model.nv))
    q[0] = states[0]
    angles = np.empty(END)
    xy = np.empty((END, 2, 2))
    load = np.zeros((END, 2))
    for k, c in enumerate(u):
        if k > START:
            # Sagittal rate in the free base frame. Bound ankle correction to 30 mrad.
            c[[4, 10]] += np.clip(0.1 * data.qvel[4], -0.03, 0.03)
        data.ctrl[:] = c
        mj.mj_step(model, data)
        q[k + 1, : model.nq] = data.qpos
        q[k + 1, model.nq :] = data.qvel
        forces[k] = data.actuator_force
        angles[k] = data.xmat[torso, 8]
        xy[k] = data.xpos[feet, :2]
        for (a, b), j in zip(data.contact.geom, data.contact.efc_address, strict=True):
            if j < 0:
                continue
            if ball in (a, b):
                other = b if a == ball else a
                hit_rim |= other in rim
                hit_board |= bool(other == board)
                if k >= START and other not in rim and other not in (board, floor):
                    raise ArithmeticError("Unexpected post-release ball contact")
            elif floor in (a, b):
                foot = soles[b if a == floor else a]
                load[k, foot] += data.efc_force[j]
            else:
                raise ArithmeticError("Robot self-contact during replay")
    if not np.isfinite(q).all() or data.warning.number.any():
        raise ArithmeticError("Invalid recovery simulation")
    if not np.array_equal(states[: START + 1], q[: START + 1]):
        raise ArithmeticError("Original throw changed before recovery")
    error = np.max(np.abs(q[: STEPS + 1, 36:39] - states[:, 36:39]))
    metrics = score(q[: STEPS + 1, 36:39], hit_rim=hit_rim, hit_board=hit_board)
    motors = _actuator_metrics(model, q[:, model.nq + 6 : model.nq + 35], forces)
    motors.update(_demand_metrics(model, q, u, forces))
    tilt = np.degrees(np.arccos(np.clip(angles.min(), -1, 1)))
    slip = 1000 * np.linalg.norm(xy - xy[:1], axis=-1).max()
    lower, upper = model.jnt_range[1:30].T
    margin = min((q[:, 7:36] - lower).min(), (upper - q[:, 7:36]).min())
    speed = np.linalg.norm(q[-250:, model.nq : model.nq + 3], axis=1).max()
    if not (
        metrics["swish"]
        and error < 1e-8
        and margin > 0
        and tilt < 15
        and slip < 20
        and load.min() > 0
        and motors["speed_fraction"] <= 1
        and motors["saturated_joints"] == 0
        and speed < 0.01
    ):
        raise ArithmeticError(
            f"Recovery failed: {metrics}, {motors}, {error=}, {margin=}, {tilt=}, {slip=}, {speed=}"
        )
    return (
        q[: STEPS + 1],
        u[:STEPS],
        dict(
            **metrics,
            **motors,
            ball_delta_m=float(error),
            joint_margin_rad=float(margin),
            tilt_deg=float(tilt),
            slip_mm=float(slip),
            min_load_n=float(load.min()),
            tail_base_speed_m_s=float(speed),
        ),
    )


def recover(record, source, output):
    if record.run.get("form") != "overhead":
        raise ValueError("Recovery is calibrated for overhead throws only")
    model = build_scene(source, form="overhead")
    states = np.empty_like(record.states)
    commands = np.empty_like(record.commands)
    rows = []
    for i, spot in enumerate(SPOTS):
        states[i], commands[i], metrics = simulate(
            model, record.states[i], record.commands[i]
        )
        rows.append(dict(name=spot.name, **metrics))
    write_json(
        output / "recovery.json",
        dict(
            experimental=True,
            feedback="simulated base angular velocity",
            start_s=START * DT,
            verified_s=END * DT,
            shots=rows,
        ),
    )
    np.savez_compressed(
        output / "recovery.npz", states=states, commands=commands, dt=DT
    )
    return replace(record, states=states, commands=commands)
