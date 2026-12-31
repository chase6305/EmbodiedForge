"""Measure ball gaps on the 512 unseen balance shots at 10 ms intervals."""

import argparse
import copy
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_digits import DIGITS
from audit_g1_grasp_clearance import Region
from fit_g1_wrist_feedback import (
    Experiment,
    WristPolicy,
    court,
    load_pulses,
    load_settings,
    read_checked,
    trials,
)

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import HandFit, contact_name, region
from embodiedforge.basketball.scene import SIDES

TIMES = np.arange(0, 631, 10)


def capsule_gap(m, d, geom, center, radius):
    """Signed surface gap in mm between one moving capsule and the ball."""
    if m.geom_type[geom] != mj.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError("Expected a distal capsule")
    r, half = m.geom_size[geom, :2]
    delta = center - d.geom_xpos[geom]
    axis = d.geom_xmat[geom].reshape(3, 3)[:, 2]
    span = np.clip(delta @ axis, -half, half)
    return 1000 * (np.linalg.norm(delta - span * axis) - r - radius)


def measure(hand, trace, cfg, f, surfaces):
    # Reuse the same qpos mapping, including both hinges. Contact loads at
    # substep i refer to the incoming pose (after substep i-1).
    hand = copy.copy(hand)
    captured = hand.angle
    m = hand.build(hand.actor.model(), cfg, "original", 1)
    d = mj.MjData(m)
    side = hand.side
    wrist = m.body(f"{side}_wrist_yaw_link").id
    bodies = [m.body(f"{side}_{name}_flex").id for name in DIGITS]
    tips = [m.geom(contact_name(side, name)).id for name in DIGITS]
    steps = TIMES * f // 2
    angles = np.vstack((np.zeros(2), captured))[steps]
    centers = np.empty((len(steps), 3, 3))
    gaps = np.empty_like(angles)
    for k, step in enumerate(steps):
        d.qpos[hand.qids] = trace.states[step, :43]
        d.qpos[hand.q] = angles[k]
        mj.mj_fwdPosition(m, d)
        center = d.qpos[hand.qids[36:39]]
        for j, b in enumerate([wrist, *bodies]):
            centers[k, j] = (center - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
        for j, g in enumerate(tips):
            gaps[k, j] = capsule_gap(m, d, g, center, cfg["radius"])
    fixed, flex = np.empty_like(gaps), np.empty_like(gaps)
    for j, name in enumerate(DIGITS):
        # The hinge body shares its wrist frame at rest. Rigidly carry
        # only the selected triangle patch with that hinge for comparison.
        mesh = surfaces[side, name]
        for dest, frame in [(fixed, 0), (flex, j + 1)]:
            dist, _ = mesh.nearest(centers[:, frame])
            dest[:, j] = (dist - cfg["radius"]) * 1000
    palm, _ = surfaces[side, "palm"].nearest(centers[:, 0])
    loads = trace.distal_n[steps, 1][:, [region(d) for d in DIGITS]]
    return dict(
        normal_n=loads,
        angle_rad=angles,
        capsule_mm=gaps,
        fixed_mesh_mm=fixed,
        flex_mesh_mm=flex,
        palm_mm=(palm - cfg["radius"]) * 1000,
    )


def audit(experiment, policy, g1, output):
    view = visual_model(
        g1, 80, 60, form="adaptive", middle_capsule=True, distal_capsules=HandFit.RUBBER
    )
    surfaces = {
        (s, name): Region(view, s, name) for s in SIDES for name in (*DIGITS, "palm")
    }
    records = []
    for i, c in enumerate(trials("unseen")):
        style, left, t, f = c
        distance = t["spot"]["distance"]
        action = policy.bind(style, distance, t["delay"], left, protect=True)
        offset = load_pulses(load_settings(style, distance) @ policy.load)
        r, tr, hand = experiment.run(c, action, net=True, finger_offset=offset)
        _, cfg = court.parameters(t)
        entry = measure(hand, tr, cfg, f, surfaces)
        entry["states_sha256"] = r["states_sha256"]
        records.append(entry)
        if i % 16 == 0:
            print(f"Measured {i + 1} shots", flush=True)
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            time_ms=TIMES,
            digits=DIGITS,
            **{key: np.stack([row[key] for row in records]) for key in records[0]},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "policy", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    experiment = Experiment(args.bundle, args.models, args.queue)
    policy = WristPolicy(read_checked(args.policy, experiment))
    audit(experiment, policy, args.g1, args.output)
