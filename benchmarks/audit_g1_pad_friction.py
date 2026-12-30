"""Separate load, friction utilization and relative slip on a recorded shot.

Replay the exported controller's saved motor targets on the arena. Recover
each pad's two signed shear components and the velocity of the ball relative
to that pad at MuJoCo's common contact point. Use the actual mixed friction
coefficients for the elliptic cone. A high speed alone does not prove that
the friction bound is active.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_ball_balance import EPS_N, HORIZON

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.court import NQ, NV
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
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

NEAR_LIMIT = 0.99
DTYPE = np.dtype(
    [
        ("shot", "<i4"),
        ("tick", "<i4"),
        ("hand", "<i4"),
        ("patch", "<i4"),
        ("normal_n", "<f8"),
        ("shear_n", "<f8", 2),
        ("velocity_m_s", "<f8", 2),
        ("friction", "<f8", 2),
        ("point_m", "<f8", 3),
        ("ball_shear_n", "<f8", 3),
        ("ball_slip_m_s", "<f8", 3),
        ("gap_mm", "<f8"),
        ("utilization", "<f8"),
        ("speed_mm_s", "<f8"),
        ("signed_power_w", "<f8"),
    ]
)


def resolve(normal, shear, mu, relative):
    """Support anisotropic sliding friction, no torsional or rolling rows."""
    if (
        not np.isfinite(normal)
        or normal <= EPS_N
        or np.any(mu <= 0)
        or any(
            v.shape != (2,) or not np.isfinite(v).all() for v in (shear, mu, relative)
        )
    ):
        raise ValueError(
            "Expected finite positive sliding contact coefficients and load"
        )
    fraction = float(np.linalg.norm(shear / mu) / normal)
    if fraction > 1.000001:
        raise ArithmeticError(f"Shear outside friction cone {fraction:.8g}")
    return fraction, float(np.linalg.norm(relative) * 1000), float(shear @ relative)


def sample(model, shot, states, controls, recorded):
    """Match pad velocities to solver rows and normal loads to the capture."""
    if (
        model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        or model.opt.timestep != DT
        or states.shape != (len(controls) + 1, NQ + NV)
        or controls.shape[1:] != (model.nu,)
        or recorded.shape != (len(controls), len(SIDES), len(REGIONS))
    ):
        raise ValueError("Expected a 2 ms elliptic G1 arena trace")
    sphere = model.geom("ball").id
    pads = {
        model.geom(contact_name(side, p)).id: (h, k, region(p))
        for h, side in enumerate(SIDES)
        for k, p in enumerate(PATCHES)
    }
    data = mj.MjData(model)
    data.qpos[:NQ] = states[0, :NQ]
    data.qvel[:NV] = states[0, NQ:]
    grouped = np.zeros_like(recorded, dtype=float)
    rows = []
    error = 0.0
    wrench = np.empty(6)
    jac = np.empty((3, model.nv))
    for t, command in enumerate(controls):
        velocity = data.qvel.copy()
        data.ctrl[:] = command
        mj.mj_step(model, data)
        if data.warning.number.any() or not np.allclose(
            np.r_[data.qpos[:NQ], data.qvel[:NV]], states[t + 1], rtol=0, atol=1e-8
        ):
            raise ArithmeticError("Arena replay differs from the recorded full shot")
        for k, c in enumerate(data.contact):
            a, b = c.geom
            if sphere not in (a, b) or c.efc_address < 0:
                continue
            geom = b if sphere == a else a
            mj.mj_contactForce(model, data, k, wrench)
            if wrench[0] <= EPS_N:
                continue
            if geom not in pads or c.dim != 3:
                raise ValueError("Unrecognized contact with the free ball")
            hand, patch, group = pads[geom]
            grouped[t, hand, group] += wrench[0]
            # MuJoCo's frame points from geom1 to geom2, with velocities
            # evaluated at the common mid-surface point before integration.
            mj.mj_jac(model, data, jac, None, c.pos, model.geom_bodyid[b])
            rel = jac @ velocity
            mj.mj_jac(model, data, jac, None, c.pos, model.geom_bodyid[a])
            rel -= jac @ velocity
            basis = c.frame.reshape(3, 3)
            local = basis @ rel
            diff = np.max(
                np.abs(local - data.efc_vel[c.efc_address : c.efc_address + 3])
            )
            error = max(error, float(diff))
            if not np.isfinite(diff) or diff > 1e-8:
                raise ArithmeticError(
                    "Tangential velocity differs from the solver rows"
                )
            shear = wrench[1:3].copy()
            mu = c.friction[:2].copy()
            sign = 1 if b == sphere else -1
            rows.append(
                (
                    shot,
                    t,
                    hand,
                    patch,
                    wrench[0],
                    shear,
                    local[1:],
                    mu,
                    c.pos.copy(),
                    sign * shear @ basis[1:],
                    sign * local[1:] @ basis[1:],
                    1000 * c.dist,
                    *resolve(wrench[0], shear, mu, local[1:]),
                )
            )
    np.testing.assert_allclose(grouped, recorded, atol=3e-6, rtol=2e-6)
    if not rows:
        raise ValueError("Missing hand contacts")
    return np.array(rows, dtype=DTYPE), error


def metrics(values):
    active = values[values["normal_n"] > THRESHOLD_N]
    if not len(active):
        return None
    load = active["normal_n"]
    speed = active["speed_mm_s"]
    use = active["utilization"]
    near = use >= NEAR_LIMIT
    power = active["signed_power_w"]
    # Signed instantaneous power sampled at the incoming pose. Keep both
    # signs. This is not a discrete energy balance or a heat measurement.
    return dict(
        samples=len(active),
        near_limit=int(near.sum()),
        near_load_fraction=float(load[near].sum() / load.sum()),
        max_fraction=float(use.max()),
        p95_fraction=float(np.quantile(use, 0.95)),
        weighted_speed_mm_s=float(load @ speed / load.sum()),
        peak_speed_mm_s=float(speed.max()),
        near_travel_mm=float(speed[near].sum() * DT),
        total_travel_mm=float(speed.sum() * DT),
        opposing_mj=float(-power.clip(max=0).sum() * DT * 1000),
        assisting_mj=float(power.clip(min=0).sum() * DT * 1000),
    )


def findings(data):
    phases = {}
    for key, start, end in (
        ("pickup", 0, grip.LIFT.start),
        ("rise", grip.LIFT.start, grip.START),
        ("release", grip.START, HORIZON),
    ):
        m = data[(data["tick"] >= start) & (data["tick"] < end)]
        phases[key] = dict(
            start=start,
            stop=end,
            all_pads=metrics(m),
            hands={
                s: {
                    p: metrics(m[(m["hand"] == h) & (m["patch"] == j)])
                    for j, p in enumerate(PATCHES)
                    if np.any((m["hand"] == h) & (m["patch"] == j))
                }
                for h, s in enumerate(SIDES)
            },
        )
    return phases


def audit(root, output):
    actor = Deployment(root / "deploy")
    record = load_recording(root / "arena")
    if (
        record.run["court"] != "arena"
        or record.hand_region_loads_n is None
        or not record.cradle
        or any(
            record.run[key] != actor.manifest[key]
            for key in ("policy_sha256", "court_sha256")
        )
    ):
        raise ValueError("Expected a deployment matching the full arena recording")
    model = actor.model(court="arena")
    traces = []
    errors = []
    names = []
    for i, shot in enumerate(record.shots):
        if shot["release_s"] >= HORIZON * DT:
            raise ValueError("Shot extends beyond the audited contact period")
        data, error = sample(
            model,
            i,
            record.states[i, : HORIZON + 1],
            record.commands[i, :HORIZON],
            record.hand_region_loads_n[i, :HORIZON],
        )
        traces.append(data)
        errors.append(error)
        names.append(shot["name"])
    series = np.concatenate(traces)
    np.testing.assert_allclose(
        np.einsum("ij,ij->i", series["ball_shear_n"], series["ball_slip_m_s"]),
        series["signed_power_w"],
        rtol=1e-8,
        atol=1e-10,
    )
    output.mkdir(exist_ok=False, parents=True)
    path = output / "friction.npz"
    np.savez_compressed(path, contacts=series)
    report = dict(
        kind="g1-pad-friction",
        dt=DT,
        steps=HORIZON,
        mujoco=mj.__version__,
        hands=SIDES,
        patches=list(PATCHES),
        threshold_n=THRESHOLD_N,
        near_limit=NEAR_LIMIT,
        manifest_sha256=file_sha256(root / "deploy/manifest.json"),
        policy_sha256=actor.manifest["policy_sha256"],
        court_sha256=actor.manifest["court_sha256"],
        recording_sha256=record.run["recordings"]["policy"]["sha256"],
        data_sha256=file_sha256(path),
        shots=names,
        max_velocity_error_m_s=max(errors),
        contacts=len(series),
        summary=metrics(series),
        phases=findings(series),
    )
    write_json(output / "run.json", report)
    print(report["summary"], report["max_velocity_error_m_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    audit(**vars(parser.parse_args()))
