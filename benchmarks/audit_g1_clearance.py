"""Check the visible hands against the body, including the arm return.

The visual meshes do not participate in the simulation. For each recorded
pose, bound their separation first by enclosing spheres and then, for close
pairs, by projecting every vertex onto candidate separating axes. A
positive bound separates the triangles too. A nonpositive bound
is inconclusive. This is a discrete check, with no interpolation.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.recovery import START
from embodiedforge.basketball.scene import DT, MULTI_FINGER, SIDES
from embodiedforge.runtime.artifacts import write_json


def _parts(model):
    names, vertices = {}, {}
    for geom in np.flatnonzero(model.geom_type == mj.mjtGeom.mjGEOM_MESH):
        if model.geom_bodyid[geom] == 0:
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        names[geom] = model.mesh(mesh).name
        vertices[geom] = model.mesh_vert[
            start : start + model.mesh_vertnum[mesh]
        ].astype(float)
    pairs, hands = [], []
    for side in SIDES:
        (hand,) = (k for k, v in names.items() if v == side + "_rubber_hand")
        hands.append(hand)
        for geom, name in names.items():
            # The hand is mounted to its own wrist assembly. Check the
            # opposite wrist and hand, counting the hand pair only once.
            if geom not in hands and not name.startswith(side + "_wrist_"):
                pairs.append((hand, geom))
    return names, vertices, np.asarray(pairs).T


def _refine_bound(diff, p, q, bound):
    """Find a separating plane even when the centre line misses it.

    Frank–Wolfe steps on the convex difference set suggest new axes. Only
    full support projections on each axis count as lower bounds, so stopping
    early cannot falsely certify clearance.
    """
    direction = diff
    for _ in range(32):
        length = np.linalg.norm(direction)
        if length < 1e-12:
            break
        v = diff + p[(p @ direction).argmin()] - q[(q @ direction).argmax()]
        bound = max(bound, float(v @ direction) / length)
        if length - bound < 0.0001 or bound > 0.015:
            break
        delta = direction - v
        alpha = np.clip((direction @ delta) / max(1e-20, delta @ delta), 0, 1)
        direction = direction - alpha * delta
    return bound


def _separation(data, vertices, a, b, radii):
    diff = data.geom_xpos[a] - data.geom_xpos[b]
    distance = np.linalg.norm(diff, axis=1)
    lower = distance - radii
    for k in np.flatnonzero(lower < 0.025):
        if distance[k] == 0:
            continue
        unit = diff[k] / distance[k]
        i, j = a[k], b[k]
        left = data.geom_xmat[i].reshape(3, 3).T @ unit
        right = data.geom_xmat[j].reshape(3, 3).T @ unit
        gap = distance[k] + (vertices[i] @ left).min() - (vertices[j] @ right).max()
        lower[k] = max(lower[k], gap)
        if lower[k] < 0.005:
            p = vertices[i] @ data.geom_xmat[i].reshape(3, 3).T
            q = vertices[j] @ data.geom_xmat[j].reshape(3, 3).T
            lower[k] = _refine_bound(diff[k], p, q, lower[k])
    if not np.isfinite(lower).all():
        raise ArithmeticError("Invalid mesh separation")
    return lower


def measure(path, source=None):
    record = load_recording(path)
    form = record.run.get("form")
    if form not in ("overhead", *MULTI_FINGER):
        raise ValueError("Use a recorded overhead or multi-finger evaluation")
    model = visual_model(source, 80, 60, form=form, inscribed=record.inscribed)
    data = mj.MjData(model)
    names, vertices, (a, b) = _parts(model)
    radius = {k: np.linalg.norm(v, axis=1).max() for k, v in vertices.items()}
    radii = np.asarray([radius[i] + radius[j] for i, j in zip(a, b, strict=True)])
    wrists = [model.body(side + "_wrist_yaw_link").id for side in SIDES]
    shots = {}
    for spot, states in zip(SPOTS, record.states, strict=True):
        bounds = np.empty((len(states), len(a)))
        heights = np.empty((len(states), 2))
        for tick, pose in enumerate(states):
            data.qpos[:] = pose[: model.nq]
            mj.mj_fwdPosition(model, data)
            bounds[tick] = _separation(data, vertices, a, b, radii)
            heights[tick] = data.xpos[wrists, 2]
        t, pair = np.unravel_index(bounds.argmin(), bounds.shape)
        shots[spot.name] = {
            "bound_mm": float(1000 * bounds.min()),
            "return_bound_mm": float(1000 * bounds[START:].min()),
            "limiting_pair": [names[a[pair]], names[b[pair]]],
            "time_s": float(t * DT),
            "inconclusive_pairs_over_time": int((bounds <= 0).sum()),
            "wrist_height_m": {
                str(round(tick * DT * 1000)): dict(
                    zip(SIDES, heights[tick].tolist(), strict=True)
                )
                for tick in (START, 500, 750, len(states) - 1)
            },
        }
    return {
        "source": record.run["recordings"]["policy"]["sha256"],
        "pairs_per_pose": len(a),
        "poses": len(shots) * record.states.shape[1],
        "checked": len(a) * len(shots) * record.states.shape[1],
        "inconclusive": sum(r["inconclusive_pairs_over_time"] for r in shots.values()),
        "bound_mm": min(r["bound_mm"] for r in shots.values()),
        "return_bound_mm": min(r["return_bound_mm"] for r in shots.values()),
        "shots": shots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new JSON output file")
    report = measure(args.evaluation, args.g1)
    write_json(args.output, report)
    print({k: v for k, v in report.items() if k != "shots"})


if __name__ == "__main__":
    main()
