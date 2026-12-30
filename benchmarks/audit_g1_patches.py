"""Check the visual hand at the contact normal of each loaded sphere or capsule.

For a sphere this ray starts at the sphere centre. For a capsule the start
is the nearest point of its centreline to the ball. The opposite ray starts
at the ball centre. Agreement of the two hits excludes an unrelated front
surface hiding a gap. The value is a signed *radial* distance at one patch,
not the minimum ball-to-hand distance and not a fingertip deformation.
"""

import mujoco as mj
import numpy as np

from embodiedforge.basketball.hand_geometry import PATCHES, contact_name, nearest_cap
from embodiedforge.basketball.scene import BALL_RADIUS, SIDES


def radial_gap(
    model, data, hand, patch, ball, *, ball_radius=BALL_RADIUS, allow_occluded=False
):
    """Return signed radial mm. Only an unloaded probe may skip a hidden face."""
    center = nearest_cap(model, data, patch, ball)
    direction = ball - center
    length = float(np.linalg.norm(direction))
    direction /= length
    outward = mj.mj_rayMesh(model, data, hand, center, direction)
    inward = mj.mj_rayMesh(model, data, hand, ball, -direction)
    if min(inward, outward) < 0 or abs(outward + inward - length) > 1e-7:
        if allow_occluded:
            return None
        raise ValueError(
            f"Ambiguous ray at {model.geom(patch).name}: {outward}, {inward}, {length}"
        )
    return (inward - ball_radius) * 1000


class PatchRays:
    def __init__(self, mesh, shot, index, *, ball_radius=BALL_RADIUS):
        self.ball_radius = ball_radius
        self.mesh = mesh
        self.index = index
        self.samples = {}
        self.by_tick = {}
        self.ids = {}
        loads = shot.hand_patch_loads_n
        np.testing.assert_allclose(
            loads.sum(2), shot.hand_region_loads_n.sum(2), rtol=1e-6, atol=1e-6
        )
        parts = tuple(PATCHES)
        for tick, i, p in zip(*np.nonzero(loads > 1e-6), strict=True):
            name = parts[p]
            key = SIDES[i], name
            if key not in self.ids:
                self.ids[key] = mesh.model.geom(contact_name(*key)).id
            self.by_tick.setdefault(int(tick), []).append(
                (i, key, float(loads[tick, i, p]))
            )

    def __call__(self, tick):
        mesh = self.mesh
        ball = mesh.data.geom_xpos[mesh.ball]
        for i, key, force in self.by_tick.pop(tick, []):
            mm = radial_gap(
                mesh.model,
                mesh.data,
                mesh.meshes[i].geom,
                self.ids[key],
                ball,
                ball_radius=self.ball_radius,
            )
            self.samples.setdefault(key, []).append((mm, int(tick), force))

    def report(self):
        if self.by_tick:
            raise ValueError("Unvisited contact patches")
        results = {}
        for (side, part), values in self.samples.items():
            mm, tick, force = max(values)
            results.setdefault(side, {})[part] = dict(
                samples=len(values),
                positive=sum(row[0] > 0 for row in values),
                minimum_mm=min(values)[0],
                maximum=dict(mm=mm, index=self.index, tick=tick, force_n=force),
            )
        return results


def merge_rays(records, expected):
    result = {side: {} for side in SIDES}
    for shot in records:
        for side, parts in shot.items():
            for part, row in parts.items():
                dst = result[side].setdefault(
                    part,
                    dict(
                        samples=0,
                        positive=0,
                        minimum_mm=row["minimum_mm"],
                        maximum=row["maximum"],
                    ),
                )
                dst["samples"] += row["samples"]
                dst["positive"] += row["positive"]
                dst["minimum_mm"] = min(dst["minimum_mm"], row["minimum_mm"])
                if dst["maximum"]["mm"] < row["maximum"]["mm"]:
                    dst["maximum"] = row["maximum"]
    for side, parts in result.items():
        if {p: s["samples"] for p, s in parts.items()} != expected[side]["patch_steps"]:
            raise ValueError(f"Loaded patch count mismatch for {side}")
    return result
