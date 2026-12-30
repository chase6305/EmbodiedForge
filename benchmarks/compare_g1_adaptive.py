"""Replay two deployed multi-finger policies with identical ball and target.

Save the actual 500 Hz states and per-region normal forces. Recompute the
housing load independently from MuJoCo's contact array. A wrist collision
is an invalid shot, even when the ball goes through the hoop.
"""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import (
    HOUSING,
    PATCHES,
    REGIONS,
    contact_name,
    region,
)
from embodiedforge.basketball.motion import STEPS, Spot
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FORMS = ("cupped", "adaptive")


def measure(model, shot, count):
    """Independent witness of the wrist housing's clearance and normal load."""
    data = mj.MjData(model)
    ball = model.geom("ball").id
    guard_ids = {
        model.geom(contact_name(side, name)).id: (i, j)
        for i, side in enumerate(SIDES)
        for j, name in enumerate(HOUSING)
    }
    pads = {
        model.geom(contact_name(side, name)).id: (i, region(name))
        for i, side in enumerate(SIDES)
        for name in PATCHES
    }
    by_digit = np.zeros((count, 2, len(REGIONS)))
    centers = np.zeros((*by_digit.shape, 3))
    gaps = np.ones((count, 2))
    guards = np.zeros((*gaps.shape, len(HOUSING)))
    locations = np.zeros((count, 2, 3))
    force = np.zeros(6)
    for k, u in enumerate(shot.commands[:count]):
        data.qpos[:] = shot.states[k, : model.nq]
        data.qvel[:] = shot.states[k, model.nq :]
        data.ctrl[:] = u
        mj.mj_forward(model, data)
        for geom, (side, _) in guard_ids.items():
            gaps[k, side] = min(
                gaps[k, side], mj.mj_geomDistance(model, data, ball, geom, 1.0, None)
            )
        for idx, contact in enumerate(data.contact):
            if contact.efc_address < 0 or ball not in contact.geom:
                continue
            a, b = contact.geom
            other = a if b == ball else b
            if other in pads:
                hand, digit = pads[other]
                mj.mj_contactForce(model, data, idx, force)
                if force[0] > 1e-6:
                    by_digit[k, hand, digit] += force[0]
                    centers[k, hand, digit] += force[0] * contact.pos
                continue
            if other in guard_ids:
                side, part = guard_ids[other]
                mj.mj_contactForce(model, data, idx, force)
                guards[k, side, part] += force[0]
                locations[k, side] += force[0] * contact.pos
    forces = guards.sum(2)
    locations /= np.maximum(1e-10, forces[..., None])
    for j, side in enumerate(SIDES):
        stats = shot.metrics["hands"][side]
        np.testing.assert_allclose(stats["guard_peak_n"], forces[:, j].max(), atol=1e-5)
        if stats["guard_contact_steps"] != int((forces[:, j] > 1e-6).sum()):
            raise ValueError("The recorded housing contact count is inconsistent")
    np.testing.assert_allclose(
        by_digit, shot.hand_region_loads_n[:count], rtol=1e-6, atol=1e-6
    )
    centers /= np.maximum(1e-10, by_digit[..., None])
    return gaps * 1000, guards, locations, centers


def _track(model, shot, spot, digest, guards, label):
    from review_g1_3d import encode, encode_track

    checked = replay(model, spot, applied_controls=shot.commands)
    delta = float(np.max(np.abs(checked.states - shot.states)))
    if not np.isfinite(delta) or delta > 1e-7:
        raise ValueError("Applied controls did not reproduce the recorded states")
    np.testing.assert_allclose(
        checked.hand_patch_loads_n, shot.hand_patch_loads_n, atol=1e-6, rtol=0
    )
    track = encode_track(
        label, digest, [spot], [checked], state_error=delta, net_error=0.0
    )
    track["housing"] = encode(guards.astype("<f4").tobytes())
    track["file"] = "policy.onnx"
    return track


def compare(
    previous,
    current,
    output,
    *,
    friction=0.75,
    mass=0.605,
    distance=2.6,
    notices=None,
    g1=None,
):
    spot = Spot("center", distance, 0.0)
    summary = dict(
        friction=friction,
        mass_kg=mass,
        distance_m=distance,
        dt_s=DT,
        mujoco=mj.__version__,
    )
    arrays = {}
    count = 300
    rows = []
    tracks = []
    for form, path in zip(FORMS, (previous, current), strict=True):
        actor = Deployment(path)
        if actor.form != form:
            raise ValueError(f"Expected the {form} deployment")
        model = actor.model(mass=mass, friction=friction)
        shot = replay(model, spot, actor)
        gaps, guards, points, centers = measure(model, shot, STEPS)
        if notices is not None:
            label = "旧版" if form == "cupped" else "新版"
            track = _track(
                model, shot, spot, actor.manifest["policy_sha256"], guards, label
            )
            track["shots"][0]["condition"] = (
                f"{distance:g} m · μ {friction:g} · {mass * 1000:g} g"
            )
            tracks.append(track)
        gaps, points, centers = gaps[:count], points[:count], centers[:count]
        forces = guards[:count].sum(2)
        loads = shot.hand_region_loads_n[:count]
        arrays.update(
            {
                form + "_states": shot.states,
                form + "_commands": shot.commands,
                form + "_forces": loads,
                form + "_guards": forces,
                form + "_gaps_mm": gaps,
                form + "_locations": points,
                form + "_centers": centers,
            }
        )
        summary[form] = {
            "policy_sha256": actor.manifest["policy_sha256"],
            "court_sha256": actor.manifest["court_sha256"],
            "metrics": shot.metrics,
        }
        for j, side in enumerate(SIDES):
            active = np.flatnonzero(loads[:, j].sum(1) > 1e-6)
            if not active.size:
                raise ValueError("The comparison requires two loaded hands")
            interruptions = np.flatnonzero(np.diff(active) > 1)
            summary[form][side] = {
                "breaks_ms": [
                    [
                        round((active[i] + 1) * DT * 1000),
                        round(active[i + 1] * DT * 1000),
                    ]
                    for i in interruptions
                ],
                "housing_ticks_ms": (np.flatnonzero(forces[:, j] > 1e-6) * DT * 1000)
                .round()
                .astype(int)
                .tolist(),
                "min_housing_gap_mm": float(gaps[:, j].min()),
                "two_or_more_ms": int(
                    2 * ((loads[:, j, :-1] >= 0.1).sum(1) >= 2).sum()
                ),
            }
            for k, digits in enumerate(loads[:, j]):
                rows.append(
                    {
                        "form": form,
                        "side": side,
                        "time_ms": round(1000 * DT * k),
                        "housing_gap_mm": gaps[k, j],
                        "housing_n": forces[k, j],
                        "support_n": digits.sum(),
                        **{
                            name + "_n": f
                            for name, f in zip(REGIONS, digits, strict=True)
                        },
                    }
                )
    np.testing.assert_allclose(
        arrays["cupped_states"][0], arrays["adaptive_states"][0], atol=1e-12, rtol=0
    )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "poses.npz", **arrays)
    with (output / "contact.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary["poses_sha256"] = file_sha256(output / "poses.npz")
    summary["contact_sha256"] = file_sha256(output / "contact.csv")
    write_json(output / "comparison.json", summary)
    if notices is not None:
        from review_g1_3d import publish

        old = arrays["cupped_guards"][:, 0]
        tick = int(old.argmax()) if old.max() > 1e-6 else 0
        publish(
            output / "inspect",
            notices,
            g1,
            tracks,
            "original",
            None,
            STEPS + 1,
            form="adaptive",
            initial_view=dict(
                take=0,
                compare=1,
                tick=tick,
                view="hands",
                yaw=190,
                pitch=3,
                zoom=1.65,
                shapes=1,
                tips=1,
            ),
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--friction", type=float, default=0.75)
    parser.add_argument("--mass", type=float, default=0.605)
    parser.add_argument("--distance", type=float, default=2.6)
    parser.add_argument(
        "--notices",
        type=Path,
        help="Also publish a paired 3D review with the supplied asset notices",
    )
    parser.add_argument(
        "--g1", type=Path, help="Original visual model for the 3D review"
    )
    result = compare(**vars(parser.parse_args()))
    for form in FORMS:
        print(form, result[form]["left"], result[form]["right"])
