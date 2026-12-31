"""Cross-section containing both closest points of the right middle pad.

The visible rubber and the capsule can have different surface normals.
Intersect the G1 triangles and the finite cylinder with the plane through
the ball centre, the closest rubber point and the closest point on the
capsule axis. Both signed gaps are still three-dimensional distances.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from g1_guide_section import unit
from render_g1_fingertip_fit import plane_segments

from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap


@dataclass(frozen=True)
class Section:
    mesh_mm: float
    gap_mm: float
    ball_mm: float
    radius_mm: float
    point: np.ndarray
    normal: np.ndarray
    axis: np.ndarray
    segments: np.ndarray
    spine: np.ndarray
    witness: np.ndarray

    def outline(self, x):
        """Upper and lower y coordinates of the oblique capsule section in mm."""
        start, end = self.spine
        v = end - start
        length = np.linalg.norm(v)
        direction = v / length
        x = np.asarray(x, dtype=float)
        roots = []
        for a in (start, end):
            # The entire end spheres lie within the capsule.
            square = self.radius_mm**2 - (x - a[0]) ** 2 - a[2] ** 2
            dy = np.where(square >= 0.0, np.sqrt(np.maximum(0.0, square)), np.nan)
            roots.extend([a[1] - dy, a[1] + dy])
        # Solve ||P-A||² - ((P-A)·u)² = r² for P = (x,y,0).
        # Keep the cylinder only between the two end planes.
        a = 1.0 - direction[1] ** 2
        if a > 1.0e-14:
            w = (x - start[0]) * direction[0] - start[2] * direction[2]
            b = -w * direction[1]
            c = (x - start[0]) ** 2 + start[2] ** 2 - w * w - self.radius_mm**2
            square = b * b - a * c
            dx = np.sqrt(np.maximum(0.0, square))
            for u in ((-b - dx) / a, (-b + dx) / a):
                along = w + u * direction[1]
                valid = (square >= 0.0) & (along >= 0.0) & (along <= length)
                roots.append(np.where(valid, start[1] + u, np.nan))
        return np.fmax.reduce(roots), np.fmin.reduce(roots)


def section(model, data, region):
    body = model.body("right_wrist_yaw_link").id
    origin = data.xpos[body]
    rot = data.xmat[body].reshape(3, 3)
    ball = model.geom("ball")
    b = data.geom_xpos[ball.id]
    center = (b - origin) @ rot
    tip = model.geom(contact_name("right", "middle"))
    if model.geom_type[tip.id] != mj.mjtGeom.mjGEOM_CAPSULE or tip.bodyid[0] != body:
        raise ValueError("Expected the fitted middle capsule")
    radius = float(tip.size[0]) * 1000.0
    size = float(ball.size[0]) * 1000.0
    distance, witness = region.nearest(center[None])
    p = witness[0]
    normal = unit(center - p)
    longitudinal = unit(np.array([1.0, 0.0, 0.0]) - normal * normal[0])
    near = nearest_cap(model, data, tip.id, b)
    offset = (near - origin) @ rot - p
    lateral = offset - normal * (normal @ offset)
    axis = longitudinal if np.linalg.norm(lateral) < 1.0e-13 else unit(lateral)
    if axis @ longitudinal < 0.0:
        axis = -axis
    frame = np.stack((axis, normal, np.cross(axis, normal)), axis=1)
    cap = 1000.0 * (offset @ frame)
    if abs(cap[2]) > 1.0e-8:
        raise ArithmeticError("Section missed the nearest point on the capsule axis")
    lines = plane_segments(
        region.surface.triangles,
        (p - region.offset) @ region.rotation,
        region.rotation.T @ frame,
    )
    mesh = distance.item() * 1000.0 - size
    # Check the full triangle intersection, independently of the 3D lookup.
    rel = np.array([0.0, mesh + size]) - lines[:, 0]
    v = lines[:, 1] - lines[:, 0]
    s = np.sum(rel * v, 1) / np.maximum(1.0e-18, np.sum(v * v, 1))
    gap2d = np.linalg.norm(rel - np.clip(s, 0.0, 1.0)[:, None] * v, axis=1).min() - size
    np.testing.assert_allclose(gap2d, mesh, atol=2.0e-5, rtol=0.0)
    gap = np.linalg.norm(near - b) * 1000.0 - radius - size
    direction = data.geom_xmat[tip.id].reshape(3, 3)[:, 2]
    ends = (
        data.geom_xpos[tip.id]
        + np.array([-1.0, 1.0])[:, None] * tip.size[1] * direction
    )
    spine = 1000.0 * (((ends - origin) @ rot - p) @ frame)
    to_ball = unit(np.array([0.0, mesh + size]) - cap[:2])
    contact = cap[:2] + radius * to_ball
    cut = Section(
        float(mesh),
        float(gap),
        size,
        radius,
        origin + rot @ p,
        rot @ normal,
        rot @ longitudinal,
        lines,
        spine,
        contact,
    )
    y, _ = cut.outline(contact[0])
    np.testing.assert_allclose(y, contact[1], atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(
        np.hypot(contact[0], mesh + size - y) - size, gap, atol=1.0e-8, rtol=0.0
    )
    return cut
