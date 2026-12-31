"""Pass the rigid G1 visual meshes and exact recorded poses to a film renderer.

This is an optional local render input. Neither the mesh archive nor the
renderer is needed to train, export or run the controller.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_distal_surfaces import compare_caps, nearest_rubber
from audit_g1_hands import Surface
from render_g1_training import FOCUS
from review_g1_handoff import geometry

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import (
    PATCHES,
    contact_name,
    hand_fit,
    has_middle_capsule,
    nearest_cap,
)
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import BALL_MASS, DT, SIDES, g1_path
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def pose(data, ids):
    """Local vertex coordinates are already in MuJoCo's compiled geom frame."""
    a = np.zeros((len(ids), 4, 4))
    a[:, :3, :3] = data.geom_xmat[ids].reshape(-1, 3, 3)
    a[:, :3, 3] = data.geom_xpos[ids]
    a[:, 3, 3] = 1
    return a


def tip_surfaces(model, wrist_centers, tips, gap_mm, force, radius):
    """Query the triangles of each fingertip, independently of contact load."""
    visual = np.empty_like(gap_mm)
    for side_id, side in enumerate(SIDES):
        centers = wrist_centers[:, side_id]
        for tip_id, tip in enumerate(tips):
            part = Surface(model, side, distal=tip)
            visible, _ = nearest_rubber(model, part, centers, radius=radius)
            visual[:, side_id, tip_id] = visible
            _, collider, _ = compare_caps(
                centers,
                side,
                tip,
                radius=radius,
                distal_capsules=hand_fit(model),
            )
            np.testing.assert_allclose(
                gap_mm[:, side_id, tip_id], collider, atol=1e-6, rtol=0
            )
    if not np.isfinite(visual).all() or np.any((force > 1e-6) & (visual > 1e-5)):
        raise ValueError("Inconsistent visual fingertip distance")
    return visual


def capture(root, output, *, spot=FOCUS, g1=None):
    if not 0 <= spot < len(SPOTS):
        raise ValueError("Invalid spot")
    record = load_recording(root / "arena")
    actor = Deployment(root / "deploy")
    physics = actor.model(court="arena", mass=BALL_MASS, friction=0.9)
    if (
        not has_middle_capsule(physics)
        or not record.middle_capsule
        or hand_fit(physics) != record.distal_capsules
        or record.run["court"] != "arena"
        or any(
            record.run[k] != actor.manifest[k]
            for k in ("court_sha256", "policy_sha256")
        )
    ):
        raise ValueError(
            "Need the matching ONNX arena recording with the middle pad capsule"
        )
    shot = replay(physics, SPOTS[spot], applied_controls=record.commands[spot])
    np.testing.assert_allclose(shot.states, record.states[spot], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        shot.hand_region_loads_n, record.hand_region_loads_n[spot], atol=1e-6, rtol=0
    )
    radius = float(physics.geom("ball").size[0])
    release = round(shot.metrics["release_s"] / DT)
    count = release + 50
    if count > len(shot.commands):
        raise ValueError("Recording ends before the follow-through")
    contacts = geometry(shot, count, physics, g1)
    model = visual_model(
        g1,
        64,
        64,
        form="adaptive",
        middle_capsule=True,
        distal_capsules=record.distal_capsules,
        ball_radius=radius,
    )
    data = mj.MjData(model)
    # The native arena appends the moving net after the free ball. The
    # presentation scene has no net joints and uses only the G1 and ball.
    n = model.njnt
    if (
        model.nq != 43
        or physics.nq < model.nq
        or [model.joint(i).name for i in range(n)]
        != [physics.joint(i).name for i in range(n)]
        or not np.array_equal(model.jnt_qposadr, physics.jnt_qposadr[:n])
        or not np.array_equal(model.jnt_type, physics.jnt_type[:n])
    ):
        raise ValueError("Mismatched G1 state layout")
    ids = np.flatnonzero(
        (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
        & (model.geom_bodyid > 0)
        & (model.geom_group == 2)
    )
    if not len(ids):
        raise ValueError("Missing visual meshes")
    names, materials = [], []
    payload = {}
    for index, geom in enumerate(ids):
        mesh = model.geom_dataid[geom]
        name = model.body(model.geom_bodyid[geom]).name
        names.append(name)
        materials.append(model.material(model.geom_matid[geom]).name)
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh]]
        start = model.mesh_faceadr[mesh]
        faces = model.mesh_face[start : start + model.mesh_facenum[mesh]]
        if (
            faces.min() < 0
            or faces.max() >= len(vertices)
            or not np.isfinite(vertices).all()
        ):
            raise ValueError("Invalid mesh indices")
        payload[f"vertices_{index}"] = vertices
        payload[f"faces_{index}"] = faces
    ids = np.append(ids, model.geom("ball").id)
    tips = ("index", "middle", "ring", "little")
    patches = [
        [model.geom(contact_name(side, tip)).id for tip in tips] for side in SIDES
    ]
    transforms = np.empty((count, len(ids), 4, 4))
    pads = np.empty((count, 2, len(tips), 3))
    centers = np.empty((count, len(SIDES), 3))
    wrists = [model.body(f"{side}_wrist_yaw_link").id for side in SIDES]
    for tick, q in enumerate(record.states[spot, :count, : model.nq]):
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        transforms[tick] = pose(data, ids)
        center = data.geom("ball").xpos
        for j, row in enumerate(patches):
            body = wrists[j]
            centers[tick, j] = (center - data.xpos[body]) @ data.xmat[body].reshape(
                3, 3
            )
            for h, p in enumerate(row):
                pt = nearest_cap(model, data, p, center)
                direction = (center - pt) / np.linalg.norm(center - pt)
                pads[tick, j, h] = pt + direction * model.geom_size[p, 0]
    np.testing.assert_allclose(
        transforms[:, -1, :3, 3], shot.states[:count, 36:39], atol=1e-9, rtol=0
    )
    force = shot.hand_patch_loads_n[:count, ..., [list(PATCHES).index(t) for t in tips]]
    if not np.isfinite(transforms).all() or not np.isfinite(pads).all():
        raise ValueError("Nonfinite contact geometry")
    if np.any(force < 0) or not np.isfinite(force).all():
        raise ValueError("Invalid fingertip forces")
    # Distances for the filmed tips are measured at the same pre-step pose.
    gap = np.linalg.norm(pads - transforms[:, None, None, -1, :3, 3], axis=-1) - radius
    if np.any((force > 1e-6) & (gap > 1e-8)):
        raise ValueError("A loaded pad is off the ball")
    visual_mm = tip_surfaces(model, centers, tips, 1000 * gap, force, radius)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "scene.npz"
    # Preserve the original three pose anchors used to aim the macro camera.
    # The little finger is measured independently at every tick, including
    # the last few ticks of support on the guide side.
    np.savez(
        archive,
        transforms=transforms,
        pads=pads[:, :, :3],
        forces=force[:, :, :3],
        **payload,
    )
    surfaces = output / "surfaces.npz"
    np.savez(
        surfaces,
        little_pad_m=pads[:, :, 3],
        little_load_n=force[:, :, 3],
        mesh_gap_mm=visual_mm,
        collider_gap_mm=1000 * gap,
        hand_loads_n=shot.hand_region_loads_n[:count].sum(-1),
    )
    write_json(
        output / "run.json",
        dict(
            kind="g1-hand-camera",
            policy_sha256=record.run["policy_sha256"],
            court_sha256=record.run["court_sha256"],
            g1_sha256=file_sha256(g1_path(g1)),
            recording_sha256=file_sha256(root / "arena/replays.npz"),
            scene_sha256=file_sha256(archive),
            surfaces_sha256=file_sha256(surfaces),
            spot=spot,
            name=SPOTS[spot].name,
            dt=DT,
            release=release,
            count=count,
            radius=radius,
            materials=materials,
            bodies=names,
            sides=list(SIDES),
            tips=list(tips),
            loaded_rays=contacts["loaded_rays"],
            positive_rays=contacts["positive_rays"],
            positive_colliders=contacts["positive_colliders"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spot", type=int, default=FOCUS)
    parser.add_argument("--g1", type=Path)
    capture(**vars(parser.parse_args()))
