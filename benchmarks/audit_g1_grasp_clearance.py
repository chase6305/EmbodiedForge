"""Measure proximal hand clearance on G1 and bound what wrist motion can close.

All distances in this file are in mm except for the MuJoCo input and mesh
clipping planes, which are in metres. In the mirrored wrist frame the palm
faces positive Y. The geometry calculation is independent of any particular
trajectory or solver. It assumes a 120 mm radius ball, the intact rigid
hands, simultaneous geometric contact of three distal patches and no
housing overlap. It does not model deformation or estimate contact force.
"""

import argparse
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import DISTAL, Surface
from g1_wrist_mesh import from_poses
from review_g1_contact import _record

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import (
    HOUSING,
    RUBBER_MM,
    HandFit,
    hand_fit,
    validate_hand,
)
from embodiedforge.basketball.motion import CUP_END, SPOTS
from embodiedforge.basketball.scene import BALL_RADIUS, SIDES, build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

RADIUS = 1000 * BALL_RADIUS
MAX_DEPTH = 1.1
CLEARANCE = 2.6
TRIPOD = ("index", "middle", "ring")
# X <= 143 includes the palm and thumb and excludes the four long tips.
# The two smaller regions distinguish the thumb and the palm in the movie.
CUTS = {
    "proximal": dict(wrist_x_max=0.143),
    "palm": dict(wrist_x_max=0.105, wrist_z_max=0.036),
    "thumb": dict(wrist_z_min=0.040),
}
SIGNS = np.array(list(product((-1, 1), repeat=3)))
TOLERANCE = 1e-6


def mirror(side):
    return np.array([1, -1 if side == "left" else 1, 1])


class Region:
    """Locate the closest visible triangle without filling the clip boundary."""

    def __init__(self, model, side, name):
        self.side = side
        cut = dict(distal=name) if name in DISTAL else CUTS[name]
        self.surface = Surface(model, side, precise=True, **cut)
        geom = self.surface.geom
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, model.geom_quat[geom])
        self.rotation = rotation.reshape(3, 3)
        self.offset = model.geom_pos[geom].copy()
        if self.surface.body != model.body(f"{side}_wrist_yaw_link").id:
            raise ValueError("Hand surface must be rigidly attached to its wrist")

    def nearest(self, centers_m):
        """Return the closest triangle distance and witness in the wrist frame.

        Both arguments and outputs here are SI, with the actual handedness
        of the mesh. The bounding-box audit uses mirrored millimetres.
        """
        local = (centers_m - self.offset) @ self.rotation
        distance, point = self.surface.distance(local, return_closest=True)
        return distance, point @ self.rotation.T + self.offset

    def gap(self, centers):
        flat = centers.reshape(-1, 3)
        wrist = flat * (mirror(self.side) * 0.001)
        distance = self.surface.distance((wrist - self.offset) @ self.rotation)
        if not np.isfinite(distance).all():
            raise ArithmeticError("Invalid hand surface distance")
        return (1000 * distance - RADIUS).reshape(centers.shape[:-1])


class Capsules:
    """Three distal contact shapes followed by the four wrist guards."""

    def __init__(self):
        shapes = [RUBBER_MM[name] for name in TRIPOD] + list(HOUSING.values())
        self.base = np.array([s[:3] for s in shapes])
        self.end = np.array([s[-4:-1] if len(s) == 7 else s[:3] for s in shapes])
        self.direction = self.end - self.base
        self.squared = np.sum(self.direction**2, axis=1)
        self.radii = np.array([s[-1] for s in shapes]) + RADIUS

    def domain(self):
        """Every touching ball centre is inside all three expanded tip boxes."""
        lo = np.minimum(self.base, self.end) - self.radii[:, None]
        hi = np.maximum(self.base, self.end) + self.radii[:, None]
        lower = lo[: len(TRIPOD)].max(axis=0)
        upper = hi[: len(TRIPOD)].min(axis=0)
        lower[1] = max(lower[1], 0.0)
        return (upper + lower) * 0.5, (upper - lower) * 0.5

    def intervals(self, centers, half):
        """Bound signed distances over whole boxes without sampling their corners.

        Distance to a line segment is convex. Its tangent at the centre is
        a lower bound everywhere. Distance to that centre's closest point
        on the segment is an upper bound. Use the coordinate extrema of
        the box for both. At zero distance the lower bound is constant.
        """
        offset = centers[:, None] - self.base
        along = (offset * self.direction).sum(-1)
        param = np.divide(
            along, self.squared, where=self.squared > 0, out=np.zeros_like(along)
        )
        delta = offset - self.direction * param.clip(0, 1)[..., None]
        norm = np.linalg.norm(delta, axis=-1)
        drop = np.divide(
            (abs(delta) * half).sum(-1), norm, where=norm > 0, out=np.zeros_like(norm)
        )
        low = norm - drop - self.radii - TOLERANCE
        high = np.linalg.norm(abs(delta) + half, axis=-1) - self.radii + TOLERANCE
        return low, high

    def possible(self, centers, half):
        low, high = self.intervals(centers, half)
        n = len(TRIPOD)
        three = ((low[:, :n] <= 0) & (high[:, :n] >= -MAX_DEPTH)).all(1)
        return three & (high[:, n:] >= 0).all(1)


def bound(regions):
    """Reject infeasible boxes or certify all remaining points with a gap.

    Distance to any fixed triangle set is 1-Lipschitz. Subtract the box
    half-diagonal from the distance at its centre. A box with a smaller
    bound must be subdivided even if its centre is itself infeasible.
    """
    shapes = Capsules()
    initial, half = shapes.domain()
    points = initial[None]
    minimum = np.inf
    counts = []
    for depth in range(1, 15):
        half = half * 0.5
        children = (points[:, None] + SIGNS * half).reshape(-1, 3)
        points = children[shapes.possible(children, half)]
        counts.append(dict(depth=depth, children=len(children), possible=len(points)))
        if not len(points):
            break
        if depth < 5:
            continue
        radius = np.linalg.norm(half)
        lower = np.minimum.reduce([region.gap(points) for region in regions])
        lower -= radius + TOLERANCE
        certified = lower > CLEARANCE
        if certified.any():
            minimum = min(minimum, float(lower[certified].min()))
        points = points[~certified]
        counts[-1]["remaining"] = len(points)
        if not len(points):
            break
        if len(points) > 4096:
            raise ArithmeticError("Too many unresolved hand boxes")
    if len(points) or not np.isfinite(minimum):
        raise ArithmeticError("Inconclusive hand clearance bound")
    return dict(
        radius_mm=RADIUS,
        mirrored_y_min_mm=0,
        tips=TRIPOD,
        minimum_tip_gap_mm=-MAX_DEPTH,
        maximum_tip_gap_mm=0,
        minimum_housing_gap_mm=0,
        proximal_lower_bound_mm=minimum,
        requested_mm=CLEARANCE,
        tolerance_mm=TOLERANCE,
        subdivisions=counts,
    )


def observed(region, centers):
    gap = region.gap(centers)
    i, t = np.unravel_index(gap.argmin(), gap.shape)
    summary = dict(
        minimum_mm=float(gap[i, t]),
        spot=SPOTS[i].name,
        tick=int(t),
        triangles=len(region.surface.triangles),
    )
    return summary, gap


def audit(entry, output, *, g1=None):
    record, manifest = _record(entry)
    model = build_scene(entry / "deploy/court.xml", form="adaptive")
    visible = visual_model(
        g1,
        80,
        60,
        form="adaptive",
        middle_capsule=True,
        distal_capsules=HandFit.RUBBER,
    )
    for world in (model, visible):
        if (
            hand_fit(world) != HandFit.RUBBER
            or world.geom("ball").size[0] != BALL_RADIUS
        ):
            raise ValueError("Expected the standard ball and rigid rubber geometry")
        for side in SIDES:
            validate_hand(world, side)
    if len(record.states) != len(SPOTS) or record.states.shape[1] <= CUP_END:
        raise ValueError("Incomplete nominal arena replay")
    poses = record.states[:, : CUP_END + 1]
    measured = from_poses(model, poses)
    points = measured * (1000 * np.stack([mirror(s) for s in SIDES]))
    shapes = Capsules()
    low, high = shapes.intervals(points.reshape(-1, 3), np.zeros(3))
    signed = ((low + high) * 0.5).reshape(*points.shape[:-1], -1)
    tip = signed[..., : len(TRIPOD)]
    applicable = (
        ((tip <= 0) & (tip >= -MAX_DEPTH)).all(-1)
        & (signed[..., len(TRIPOD) :] >= 0).all(-1)
        & (points[..., 1] >= 0)
    )
    if not applicable.any(axis=(0, 1)).all():
        raise ValueError("No three-finger contact in one of the hands")
    regions = {name: [Region(visible, side, name) for side in SIDES] for name in CUTS}
    certificate = bound(regions["proximal"])
    arrays = dict(center_mm=points, capsule_mm=signed, applicable=applicable)
    summary = {side: {} for side in SIDES}
    for name, pair in regions.items():
        sides = []
        for j, surface in enumerate(pair):
            desc, gap = observed(surface, points[:, :, j])
            within = applicable[:, :, j]
            desc.update(
                applicable_samples=int(within.sum()),
                minimum_supported_mm=float(gap[within].min()),
                mean_supported_mm=float(gap[within].mean()),
            )
            if (
                name == "proximal"
                and desc["minimum_supported_mm"]
                < certificate["proximal_lower_bound_mm"]
            ):
                raise ArithmeticError("Observed proximal gap contradicts the bound")
            summary[SIDES[j]][name] = desc
            sides.append(gap)
        arrays[name + "_mm"] = np.stack(sides, axis=-1)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "distances.npz"
    np.savez_compressed(path, **arrays)
    result = dict(
        policy_sha256=manifest["policy_sha256"],
        recording_sha256=file_sha256(entry / "arena" / "replays.npz"),
        distances_sha256=file_sha256(path),
        sides=SIDES,
        capsule_order=(*TRIPOD, *HOUSING),
        mirror_y=[mirror(side)[1].item() for side in SIDES],
        cuts_m=CUTS,
        shots=len(SPOTS),
        last_tick=CUP_END,
        geometry=certificate,
        nominal=summary,
    )
    write_json(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    args = parser.parse_args()
    result = audit(args.entry, args.output, g1=args.g1)
    print(result["geometry"]["proximal_lower_bound_mm"], result["nominal"])
