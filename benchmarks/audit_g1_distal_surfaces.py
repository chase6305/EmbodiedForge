"""Compare fingertip primitives to the nearest distal rubber triangle.

Replay the verified contact log on the *recorded poses*. For each long
finger, measure the ball clearance to its own clipped OEM mesh. Resolve
the tip primitive separately from the rest of its finger. For all four long
fingers also evaluate the original sphere on exactly the same poses, without
integrating a counterfactual trajectory or inferring a contact force from it.

The signed ball-to-mesh gap includes the simulated soft contact compression.
Primitive gap minus mesh gap measures coverage of the visible rubber. The
two quantities answer different questions.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_contact_mesh import measurements
from audit_g1_hands import DISTAL, DISTAL_XY_MM, Surface

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import (
    INSCRIBED_MM,
    REGIONS,
    TIPS,
    contact_name,
    distal_shape,
    middle_endpoints,
    validate_hand,
)
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def compare_caps(ball_m, side, part, *, radius=BALL_RADIUS, distal_capsules=False):
    """Signed gaps in mm at identical ball positions in wrist coordinates."""
    if side not in SIDES or part not in DISTAL:
        raise ValueError("Expected one of the four distal patches")
    if part == "middle":
        a, b = middle_endpoints(side)
    else:
        a = np.array(TIPS[part][:3]) * [1, -1 if side == "left" else 1, 1] / 1000
        b = a
    relative = np.asarray(ball_m) - a
    total = 1000 * radius + INSCRIBED_MM[part]
    sphere = 1000 * np.linalg.norm(relative, axis=-1) - total
    if distal_capsules:
        points, pad_radius = distal_shape(side, part, profile=distal_capsules)
        a, b = points[0], points[-1]
        relative = np.asarray(ball_m) - a
        total = 1000 * (radius + pad_radius)
    v = b - a
    alpha = np.zeros(relative.shape[:-1])
    if v @ v > 0:
        alpha = np.clip((relative @ v) / (v @ v), 0.0, 1.0)
    cap = 1000 * np.linalg.norm(relative - alpha[..., None] * v, axis=-1) - total
    return sphere, cap, alpha


def nearest_rubber(view, hand, ball, *, radius=BALL_RADIUS):
    """Exact triangle query in the mesh frame. Return wrist-frame locations."""
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, view.geom_quat[hand.geom])
    rotation = rotation.reshape(3, 3)
    pos = view.geom_pos[hand.geom]
    local = (ball.reshape(-1, 3) - pos) @ rotation
    distance, near = hand.distance(local, return_closest=True)
    gap_mm = 1000 * (distance.reshape(ball.shape[:-1]) - radius)
    nearest_m = near.reshape(ball.shape) @ rotation.T + pos
    np.testing.assert_allclose(
        np.linalg.norm(nearest_m - ball, axis=-1),
        gap_mm * 0.001 + radius,
        atol=1e-12,
        rtol=0,
    )
    return gap_mm, nearest_m


def distribution(sample):
    if not len(sample):
        return None
    a, b, c, d = np.percentile(sample, [0, 50, 95, 100])
    return dict(min=float(a), median=float(b), p95=float(c), max=float(d))


def summarize(force, region, visual, sphere, cap, alpha, *, capsule):
    """Count a touch only when MuJoCo reports force on the distal patch."""
    loaded = force > 1e-6
    current = cap if capsule else sphere
    error = current - visual
    if np.any(loaded & ((current > 1e-5) | (visual > 1e-5))):
        raise ValueError("A loaded fingertip is separated from the ball")
    idle = (region <= 1e-6) & (visual < -0.01)
    uncovered = idle & (current > 0)
    result = dict(
        loaded_samples=int(loaded.sum()),
        other_patch_only=int(((region > 1e-6) & ~loaded).sum()),
        mesh_gap_mm=distribution(visual[loaded]),
        collider_gap_mm=distribution(current[loaded]),
        coverage_error_mm=distribution(error[loaded]),
        sphere_error_mm=distribution((sphere - visual)[loaded]),
        capsule_error_mm=distribution((cap - visual)[loaded]),
        axis_counts=[
            int((loaded & mask).sum())
            for mask in (alpha == 0, (alpha > 0) & (alpha < 1), alpha == 1)
        ],
        idle_mesh_overlap_samples=int(idle.sum()),
        unloaded_positive_collider_gap_samples=int(uncovered.sum()),
        uncovered_depth_mm=distribution(-visual[uncovered]),
    )
    if loaded.any():
        # Select by the previous sphere on either deployment.
        i, t = np.unravel_index(
            np.argmax(np.where(loaded, sphere - visual, -np.inf)), force.shape
        )
        result["largest_sphere_error"] = dict(
            shot=SPOTS[i].name,
            index=int(i),
            tick=int(t),
            time_ms=round(t * DT * 1000),
            force_n=float(force[i, t]),
            mesh_gap_mm=float(visual[i, t]),
            sphere_gap_mm=float(sphere[i, t]),
            capsule_gap_mm=float(cap[i, t]),
            axis_fraction=float(alpha[i, t]),
        )
    return result


def audit(root, output, g1=None):
    record = load_recording(root / "arena")
    if (
        record.run["court"] != "arena"
        or not record.cradle
        or record.hand_region_loads_n is None
        or record.run["policy_sha256"] != file_sha256(root / "deploy/policy.onnx")
        or record.run["court_sha256"] != file_sha256(root / "deploy/court.xml")
    ):
        raise ValueError("Expected the deployed cradle or middle capsule arena")
    view = visual_model(
        g1,
        80,
        60,
        form="adaptive",
        inscribed=True,
        middle_capsule=record.middle_capsule,
        distal_capsules=record.distal_capsules,
    )
    for side in SIDES:
        validate_hand(view, side)
    data = mj.MjData(view)
    contacts = [measurements(root, record, i)[1] for i in range(len(SPOTS))]
    # The common time window includes approach, all loads and 10 ms after
    # the final loaded tick. Do not preselect by either collider's gap.
    steps = min(max(max(c) for c in contacts) + 6, record.commands.shape[1])
    shape = (len(SPOTS), steps, len(SIDES), len(DISTAL))
    force, region, visual, sphere, cap, alpha = (np.empty(shape) for _ in range(6))
    nearest = np.empty((*shape, 3))
    centers = np.empty((*shape[:-1], 3))
    for j, side in enumerate(SIDES):
        body = view.body(f"{side}_wrist_yaw_link").id
        for i, k in np.ndindex(*shape[:2]):
            data.qpos[:] = record.states[i, k, : view.nq]
            mj.mj_kinematics(view, data)
            centers[i, k, j] = (data.qpos[36:39] - data.xpos[body]) @ data.xmat[
                body
            ].reshape(3, 3)
    report = {}
    for j, side in enumerate(SIDES):
        report[side] = {}
        ball = centers[:, :, j]
        for f, part in enumerate(DISTAL):
            s = np.s_[:, :, j, f]
            patch = contact_name(side, part)
            force[s] = [
                [log.get(k, {}).get(patch, 0.0) for k in range(steps)]
                for log in contacts
            ]
            region[s] = record.hand_region_loads_n[:, :steps, j, REGIONS.index(part)]
            mesh = Surface(view, side, distal=part)
            visual[s], nearest[s] = nearest_rubber(view, mesh, ball)
            sphere[s], cap[s], alpha[s] = compare_caps(
                ball, side, part, distal_capsules=record.distal_capsules
            )
            report[side][part] = summarize(
                force[s],
                region[s],
                visual[s],
                sphere[s],
                cap[s],
                alpha[s],
                capsule=record.middle_capsule,
            )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "distal.npz"
    np.savez_compressed(
        path,
        ball_wrist_m=centers,
        closest_wrist_m=nearest,
        force_n=force,
        region_n=region,
        mesh_gap_mm=visual,
        sphere_gap_mm=sphere,
        capsule_gap_mm=cap,
        axis_fraction=alpha,
    )
    payload = dict(
        kind="g1-distal-surfaces",
        court_sha256=record.run["court_sha256"],
        policy_sha256=record.run["policy_sha256"],
        recording_sha256=record.run["recordings"]["policy"]["sha256"],
        points_sha256=file_sha256(root / "points/points.csv"),
        data_sha256=file_sha256(path),
        mujoco=mj.__version__,
        steps=steps,
        dt_s=DT,
        shots=[s.name for s in SPOTS],
        hands=SIDES,
        digits=DISTAL,
        wrist_xy_min_mm=DISTAL_XY_MM,
        middle_capsule=record.middle_capsule,
        **(
            {"distal_capsules": record.distal_capsules}
            if record.distal_capsules
            else {}
        ),
        summary=report,
    )
    write_json(output / "run.json", payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    result = audit(**vars(parser.parse_args()))
    for side in SIDES:
        print(side, result["summary"][side]["middle"])
