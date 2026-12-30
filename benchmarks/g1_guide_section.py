"""Metric section through the ball, the G1 little fingertip and the cap.

The plane contains the nearest visible rubber point and both sphere
centres. The measured air gaps for the mesh and for the collision body
are therefore real three-dimensional distances on this section.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from render_g1_fingertip_fit import plane_segments

from embodiedforge.basketball.hand_geometry import contact_name


def unit(a):
    length = np.linalg.norm(a)
    if not np.isfinite(length) or length < 1e-13:
        raise ValueError("Degenerate section direction")
    return a / length


@dataclass(frozen=True)
class Section:
    mesh_mm: float
    gap_mm: float
    radius_mm: float
    ball_mm: float
    cap_mm: np.ndarray
    segments: np.ndarray
    point: np.ndarray
    normal: np.ndarray
    axis: np.ndarray


def section(model, data, region):
    body = model.body("left_wrist_yaw_link").id
    origin = data.xpos[body]
    rot = data.xmat[body].reshape(3, 3)
    ball = model.geom("ball")
    center = (data.geom_xpos[ball.id] - origin) @ rot
    tip = model.geom(contact_name("left", "little"))
    if model.geom_type[tip.id] != mj.mjtGeom.mjGEOM_SPHERE or tip.bodyid[0] != body:
        raise ValueError("Expected the fitted little fingertip sphere")
    radius = 1000.0 * tip.size[0]
    size = 1000.0 * ball.size[0]
    distance, witness = region.nearest(center[None])
    p = witness[0]
    normal = unit(center - p)
    longitudinal = unit(np.array([1.0, 0.0, 0.0]) - normal * normal[0])
    offset = tip.pos - p
    lateral = offset - normal * (normal @ offset)
    axis = longitudinal if np.linalg.norm(lateral) < 1e-13 else unit(lateral)
    if (axis @ longitudinal) < 0:
        axis = -axis
    frame = np.stack((axis, normal, np.cross(axis, normal)), axis=1)
    cap = 1000.0 * (offset @ frame)
    if abs(cap[2]) > 1.0e-8:
        raise ArithmeticError("Plane missed the little fingertip centre")
    lines = plane_segments(
        region.surface.triangles,
        (p - region.offset) @ region.rotation,
        region.rotation.T @ frame,
    )
    a = lines[:, 0]
    v = lines[:, 1] - a
    u = -np.sum(a * v, 1) / np.maximum(1.0e-18, np.sum(v * v, 1))
    miss = np.linalg.norm(a + np.clip(u, 0.0, 1.0)[:, None] * v, axis=1)
    if not len(lines) or miss.min() > 2.0e-5:
        raise ValueError("Little finger section missed its visible surface")
    mesh = distance.item() * 1000.0 - size
    gap = np.hypot(cap[0], cap[1] - mesh - size) - radius - size
    actual = 1000.0 * np.linalg.norm(tip.pos - center) - radius - size
    np.testing.assert_allclose(gap, actual, atol=1.0e-9, rtol=0)
    return Section(
        float(mesh),
        float(gap),
        float(radius),
        float(size),
        cap[:2],
        lines,
        origin + rot @ p,
        rot @ normal,
        rot @ longitudinal,
    )
