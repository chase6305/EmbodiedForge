"""Replay the 2 kHz hand trace and inspect zero-force contact constraints.

Read the native contact velocity, solver state and mj_contactForce immediately
after mj_step, before any forward pass. Require the same controller, every
incoming physics pose, and the original normal forces on all ten fingers.
"""

import argparse
from pathlib import Path

import audit_g1_fine_distance as survey
import audit_g1_substeps as court
import mujoco as mj
import numpy as np
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import contact_name
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SATISFIED = int(mj.mjtConstraintState.mjCNSTRSTATE_SATISFIED)
FORMAT = np.dtype(
    [("state", "i1"), ("normal_n", "<f8"), ("speed_m_s", "<f8"), ("mm", "<f8")]
)


def replay(actor, trial, expected, *, on_tip=None):
    spot, cfg = court.parameters(trial)
    m = actor.model(
        mass=cfg["mass"], friction=cfg["friction"], radius=cfg["radius"], court="arena"
    )
    if (
        cfg["delay"]
        or cfg["encoder_sigma"]
        or m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        or not m.nflex
    ):
        raise ValueError("Expected the undelayed standard net court")
    q, _ = court.reference(m)
    q[36:39] += cfg["offset"]
    m.opt.timestep = survey.CLOCK_MS / 1000
    d = mj.MjData(m)
    d.qpos[:] = court.place(q, spot)
    policy = actor.controller(spot.target)
    ball = m.geom("ball").id
    tips = {
        m.geom(contact_name(side, name)).id: (i, j)
        for i, side in enumerate(SIDES)
        for j, name in enumerate(survey.DIGITS)
    }
    out = np.zeros((len(expected), len(SIDES), len(survey.DIGITS)), dtype=FORMAT)
    out["state"] = -1
    temp = np.empty(6)
    for t, pose in enumerate(expected):
        if not np.array_equal(d.qpos[:43], pose):
            raise ArithmeticError(f"Changed pose in {spot.name} at tick {t}")
        if not t % 4:
            d.ctrl[:] = policy.step(t // 4, None, d.qpos[7:36].copy())
        mj.mj_step(m, d)
        for k, ((a, b), address) in enumerate(
            zip(d.contact.geom, d.contact.efc_address, strict=True)
        ):
            if a != ball and b != ball:
                continue
            key = tips.get(b if a == ball else a)
            if key is None:
                continue
            item = out[t][key]
            if address < 0 or item["state"] != -1:
                raise ValueError("Expected one active constraint per colliding tip")
            mj.mj_contactForce(m, d, k, temp)
            if temp[0] != d.efc_force[address]:
                raise ArithmeticError("Different normal contact force")
            if on_tip is not None:
                on_tip(
                    t,
                    key,
                    d.contact[k],
                    temp,
                    d.efc_vel[address + 1 : address + 3],
                    b == ball,
                )
            item["state"] = d.efc_state[address]
            item["normal_n"] = temp[0]
            item["speed_m_s"] = d.efc_vel[address]
            item["mm"] = d.contact.dist[k] * 1000
    if d.warning.number.any():
        raise ArithmeticError("Solver warning on hand replay")
    return out


def explain(gaps, trace, forces):
    if (
        trace.dtype != FORMAT
        or trace.shape != forces.shape
        or trace.shape != gaps.shape[:-1]
        or not np.isfinite(trace["speed_m_s"]).all()
        or not np.isfinite(trace["mm"]).all()
        or (trace["state"] < -1).any()
    ):
        raise ValueError("Different clocks or invalid contact diagnostics")
    contact = trace["state"] >= 0
    mesh, pad = gaps[..., 0], gaps[..., 1]
    np.testing.assert_array_equal(contact, pad < 0)
    np.testing.assert_array_equal(trace["normal_n"], forces)
    np.testing.assert_allclose(trace["mm"][contact], pad[contact], rtol=0, atol=1e-8)
    released = (forces <= court.EPS_N) & (mesh < 0)
    both = released & contact
    speed = trace["speed_m_s"]
    expanding = both & (speed > 0)
    last = np.where(
        forces > court.EPS_N, np.arange(forces.shape[1])[None, :, None, None], -1
    ).max(axis=1, keepdims=True)
    later = (np.arange(forces.shape[1])[None, :, None, None] > last) & (last >= 0)
    if not both.any():
        raise ValueError("Missing zero-force contact examples")
    return dict(
        contacts=int(contact.sum()),
        unloaded_mesh_only=int((released & ~contact).sum()),
        unloaded_mesh_contact=int(both.sum()),
        force_zero=int((both & (forces == 0)).sum()),
        satisfied=int((both & (trace["state"] == SATISFIED)).sum()),
        separating=int(expanding.sum()),
        approaching=int((both & (speed < 0)).sum()),
        unloaded_after=int((both & later).sum()),
        separating_after=int((expanding & later).sum()),
        speed_range_m_s=[float(speed[both].min()), float(speed[both].max())],
        deepest_speed_m_s=float(speed.ravel()[np.where(both, mesh, np.inf).argmin()]),
    )


def report(folder, distances, file, gaps, data, hand):
    result = explain(gaps, data, hand["distal"][..., survey.INDEX])
    return dict(
        kind="g1-tip-constraint-velocity",
        simulation_only=True,
        recording=file_sha256(folder / "run.json"),
        measured=file_sha256(distances / "run.json"),
        values=file_sha256(file),
        step_ms=survey.CLOCK_MS,
        digits=list(survey.DIGITS),
        sides=list(SIDES),
        summary=result,
    )


def checked(folder, distances, output, gaps):
    file = output / "contacts.npy"
    data = np.load(file, allow_pickle=False)
    _, hand = survey.inputs(folder)
    expected = report(folder, distances, file, gaps, data, hand)
    if expected != survey.read(output / "run.json"):
        raise ValueError("Changed constraint replay")
    return data, expected["summary"]


def run(model, folder, distances, output):
    doc, hand = survey.inputs(folder)
    gaps, _ = survey.checked(folder, distances)
    if doc["frozen"] != file_sha256(model / "frozen.json") or doc[
        "source"
    ] != bundle_identity(model / "deploy"):
        raise ValueError("Different replay model")
    actor = Deployment(model / "deploy")
    rows = doc["records"]["q0_s4"]["shots"]
    data = np.stack(
        [
            replay(actor, row["trial"], poses)
            for row, poses in zip(rows, hand["qpos"], strict=True)
        ]
    )
    output.mkdir(parents=True, exist_ok=False)
    file = output / "contacts.npy"
    np.save(file, data, allow_pickle=False)
    result = report(folder, distances, file, gaps, data, hand)
    write_json(output / "run.json", result)
    return result["summary"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "folder", "distances", "output"):
        parser.add_argument(arg, type=Path)
    print(run(**vars(parser.parse_args())))
