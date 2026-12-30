"""Bound and measure signed ball gaps to the G1's outer wrist triangles.

A protected wrist has no holding function. A separation on the four
simulated capsules does not prove separation from the visible casting.
All distances are calculated in each wrist yaw link's own frame.
"""

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from g1_support_sensors import GUARDS, MOTION_START, PARTS
from scipy.spatial import ConvexHull

from embodiedforge.basketball.hand_geometry import HOUSING, validate_hand
from embodiedforge.basketball.scene import SIDES


def from_poses(model, poses):
    """Reference transform directly from generalized coordinates."""
    data = mj.MjData(model)
    bodies = [model.body(f"{s}_wrist_yaw_link").id for s in SIDES]
    centers = np.empty((*poses.shape[:-1], len(SIDES), 3))
    for i in np.ndindex(poses.shape[:-1]):
        data.qpos[:] = poses[i][: model.nq]
        mj.mj_kinematics(model, data)
        centers[i] = np.einsum(
            "si,sij->sj",
            data.qpos[36:39] - data.xpos[bodies],
            data.xmat[bodies].reshape(len(SIDES), 3, 3),
        )
    return centers


def from_sensors(model, states, sensors):
    """Recover the local ball centre from the rigid guard frame readouts."""
    prefix = states.shape[:-1]
    frame = sensors[..., 3 * len(PARTS) : MOTION_START].reshape(
        *prefix, len(SIDES), len(HOUSING), 2, 3
    )
    origin, zaxis = frame[..., 0, 0, :], frame[..., 0, 1, :]
    projected = frame[..., 1:3, 0, :] - origin[..., None, :]
    basis = np.concatenate((projected * 1000, zaxis[..., None, :]), axis=-2)
    delta = states[..., None, 37:40] - origin
    components = np.einsum("...ij,...j->...i", basis, delta)
    pos = np.stack([model.geom(n).pos for n in GUARDS]).reshape(
        len(SIDES), len(HOUSING), 3
    )
    inverse = []
    for i in range(len(SIDES)):
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, model.geom(GUARDS[i * len(HOUSING)]).quat)
        local = np.vstack(((pos[i, 1:3] - pos[i, 0]) * 1000, rot.reshape(3, 3)[:, 2]))
        inverse.append(np.linalg.inv(local))
    return np.einsum("sij,...sj->...si", np.stack(inverse), components) + pos[:, 0]


def bounds(points, vertices, hull):
    """Upper from a real vertex and lower from a supporting plane (metres).

    For p, choose a vertex v, then n along p-v. Every triangle point y
    satisfies ||p-y|| >= n·p - max_u n·u over the hull's vertices u.
    Use the plane only for rejecting ticks that cannot be the minimum.
    """
    upper, index = vertices.query(points)
    relative = points - vertices.data[index]
    axis = relative / np.maximum(upper[..., None], 1e-14)
    lower = np.empty_like(upper)
    unit = axis.reshape(-1, 3)
    for j in range(0, len(unit), 1024):
        normal = unit[j : j + 1024]
        lower.ravel()[j : j + len(normal)] = (normal @ hull.T).max(1)
    return (points * axis).sum(-1) - lower - 1e-10, upper


class Wrist:
    def __init__(self, model, side):
        validate_hand(model, side)
        surface = Surface(model, side, housing=True)
        self.surface = surface
        self.rotation = np.empty(9)
        mj.mju_quat2Mat(self.rotation, model.geom_quat[surface.geom])
        self.rotation = self.rotation.reshape(3, 3)
        self.position = model.geom_pos[surface.geom].copy()
        vertices = surface.vertices.data
        self.hull = vertices[ConvexHull(vertices).vertices]
        self.side = side

    def nearest(self, ball, radius, *, full=False, margin=0.0):
        """Keep exact minima and everything inside margin (m). Other gaps may be NaN."""
        if (
            not np.isfinite(margin)
            or margin < 0
            or ball.ndim != 3
            or ball.shape[-1] != 3
            or not np.isfinite(ball).all()
            or not (np.isfinite(radius) and radius > 0 and ball.shape[1] > 0)
        ):
            raise ValueError("Expected finite ball centres on the native clock")
        points = (ball - self.position) @ self.rotation
        if full:
            mask = np.ones(points.shape[:-1], bool)
        else:
            lo, hi = bounds(points, self.surface.vertices, self.hull)
            mask = lo <= np.maximum(hi.min(axis=1, keepdims=True), radius + margin)
            if not mask.any(axis=1).all():
                raise ArithmeticError("Wrist distance bounds excluded a whole row")
        d, near = self.surface.distance(points[mask], return_closest=True)
        gap = np.full(mask.shape, np.nan)
        gap[mask] = (d - radius) * 1000
        position = np.full_like(ball, np.nan, dtype=float)
        position[mask] = near @ self.rotation.T + self.position
        np.testing.assert_allclose(
            np.linalg.norm(position[mask] - ball[mask], axis=-1), d, atol=1e-12, rtol=0
        )
        return gap, position


def statistics(meshes, centers, radius, gaps, force, times):
    """Keep the nearest visible triangle, simulated margin and timing distinct."""
    if (
        centers.shape[:-1] != gaps.shape
        or centers.shape[-2:] != (2, 3)
        or force.shape != gaps.shape
        or times.shape != centers.shape[:2]
    ):
        raise ValueError("Expected synchronized two-wrist traces")
    if not all(np.isfinite(x).all() for x in (gaps, force, times)):
        raise ValueError("Nonfinite wrist sensor value")
    if [w.side for w in meshes] != list(SIDES):
        raise ValueError("Different wrist order")
    results = []
    for i, w in enumerate(meshes):
        gap, nearest = w.nearest(centers[:, :, i], radius)
        row = np.arange(len(gap))
        tick = np.nanargmin(gap, axis=1)
        touch = gap < 0
        fields = dict(
            shell_mm=gap[row, tick],
            shell_ms=times[row, tick],
            guard_at_shell_mm=gaps[row, tick, i],
            guard_min_mm=gaps[:, :, i].min(1),
            force_at_shell_n=force[row, tick, i],
            peak_n=force[:, :, i].max(1),
            penetrations=touch.sum(1),
            penetrations_unloaded=(touch & (force[:, :, i] <= 1e-6)).sum(1),
            samples=np.full(len(row), gap.shape[1]),
            measured=np.isfinite(gap).sum(1),
        )
        for k, axis in enumerate("xyz"):
            fields[f"nearest_{axis}_mm"] = nearest[row, tick, k] * 1000
            fields[f"ball_{axis}_mm"] = centers[row, tick, i, k] * 1000
        a = np.empty(len(row), dtype=[(k, "<f8") for k in fields])
        for k, v in fields.items():
            a[k] = v
        results.append(a)
    return np.stack(results, axis=1)


def summarize(rows):
    if rows.ndim != 2 or rows.shape[1] != 2 or not len(rows):
        raise ValueError("Expected one row per shot and two wrists")
    i, j = map(int, np.unravel_index(rows["shell_mm"].argmin(), rows.shape))
    return dict(
        shots=len(rows),
        wrist_ticks=int(rows["samples"].sum()),
        queried=int(rows["measured"].sum()),
        overlap_shots=int((rows["shell_mm"] < 0).any(1).sum()),
        collision_shots=int((rows["peak_n"] > 1e-6).any(1).sum()),
        overlap_ticks=int(rows["penetrations"].sum()),
        unloaded_overlap_ticks=int(rows["penetrations_unloaded"].sum()),
        min_guard_mm=float(rows["guard_min_mm"].min()),
        nearest=dict(
            index=i,
            side=SIDES[j],
            **{k: float(rows[i, j][k]) for k in rows.dtype.names},
        ),
    )
