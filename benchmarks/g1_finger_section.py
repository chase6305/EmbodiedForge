"""Profile the rendered G1 hand and the active contact shape in one plane.

Measure the radial distance along the collision normal, at the incoming
pose of the force sample. A negative result is geometric overlap in a
soft contact model. Neither the mesh nor the ball is displaced for display.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from audit_g1_patches import radial_gap

from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap

PAIR = ("index", "middle")


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError("Degenerate fingertip direction")
    return vector / length


def rubber_geom(model, side):
    mesh = model.mesh(side + "_rubber_hand").id
    ids = np.flatnonzero(
        (model.geom_dataid == mesh) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
    )
    if (
        len(ids) != 1
        or model.geom_bodyid[ids[0]] != model.body(side + "_wrist_yaw_link").id
    ):
        raise ValueError("Expected one rigid rubber hand at the wrist")
    return int(ids[0])


@dataclass(frozen=True)
class Section:
    x: np.ndarray
    ball: np.ndarray
    shell: np.ndarray
    tip: np.ndarray
    visible_mm: float | None
    collider_mm: float


def profile(
    model,
    data,
    side,
    digit,
    *,
    span_mm=6.0,
    samples=161,
    loaded=True,
    radius_offset_mm=0.0,
):
    """Parallel rays across the contact, with millimetres positive toward the hand.

    The centre ray is independently checked in both directions for the STL
    and against MuJoCo's signed distance for the collision primitive.
    Gaps in the cross section are missing rays, never assigned zero.
    """
    if type(samples) is not int or samples < 3 or samples % 2 != 1:
        raise ValueError("The section needs a central ray")
    mesh = rubber_geom(model, side)
    tip = model.geom(contact_name(side, digit)).id
    sphere = model.geom("ball").id
    c = data.geom_xpos[sphere]
    radius = model.geom_size[sphere, 0]
    if not 0 < span_mm < 1000 * radius:
        raise ValueError("Invalid section width")
    # The calibration study changes only the radius of the physical shape.
    # Ray-test a local copy, leaving the shared visualization model intact.
    size = model.geom_size[tip].copy()
    size[0] += radius_offset_mm * 0.001
    if not np.isfinite(size[0]) or size[0] <= 0:
        raise ValueError("Invalid fingertip radius")
    normal = unit(nearest_cap(model, data, tip, c) - c)
    wrist = model.body(side + "_wrist_yaw_link").id
    across = -data.xmat[wrist].reshape(3, 3)[:, 2]
    tangent = unit(across - normal * (across @ normal))
    x = np.linspace(-span_mm, span_mm, samples)
    rays = c + (0.001 * x[:, None]) * tangent
    outline = np.sqrt((1000 * radius) ** 2 - x * x) - 1000 * radius
    sections = np.full((2, samples), np.nan)
    for k, origin in enumerate(rays):
        palm = mj.mj_rayMesh(model, data, mesh, origin, normal)
        shape = mj.mju_rayGeom(
            data.geom_xpos[tip],
            data.geom_xmat[tip],
            size,
            origin,
            normal,
            model.geom_type[tip],
        )
        if palm >= 0:
            sections[0, k] = (palm - radius) * 1000
        if shape >= 0:
            sections[1, k] = (shape - radius) * 1000
    visible = radial_gap(
        model, data, mesh, tip, c, ball_radius=radius, allow_occluded=not loaded
    )
    physical = (
        1000 * mj.mj_geomDistance(model, data, tip, sphere, 10.0, None)
        - radius_offset_mm
    )
    if not np.isclose(sections[1, samples // 2], physical, rtol=0, atol=1e-7):
        raise ArithmeticError("Section disagrees with the physical patch")
    if visible is not None and not np.isclose(
        sections[0, samples // 2], visible, rtol=0, atol=1e-7
    ):
        raise ArithmeticError("Section disagrees with the visible surface")
    return Section(x, outline, sections[0], sections[1], visible, physical)


def vantage(
    model,
    data,
    *,
    side="right",
    digits=PAIR,
    angle=-11.0,
    distance=0.183,
    offset=0.010,
    bias=0.012,
):
    """A tangent view rolled with the finger pair, continuous through release."""
    sphere = model.geom("ball").id
    c = data.geom_xpos[sphere]
    r = model.geom_size[sphere, 0]
    anchors, points = [], []
    for digit in digits:
        tip = model.geom(contact_name(side, digit)).id
        a = nearest_cap(model, data, tip, c)
        n = unit(a - c)
        anchors.append(a - model.geom_size[tip, 0] * n)
        points.append(c + r * n)
    middle = (points[0] + points[1]) / 2
    normal = unit(middle - c)
    across = unit(points[0] - points[1])
    # Choosing the sign by wrist position would flip at separation.
    along = unit(np.cross(across, normal)) * (1 if side == "right" else -1)
    phi = np.deg2rad(angle)
    axis = unit(np.cos(phi) * along + np.sin(phi) * across + bias * normal)
    forward = -axis
    right = unit(np.cross(forward, -normal))
    up = unit(np.cross(right, forward))
    center = (anchors[0] + anchors[1]) / 2 + offset * normal
    return center + distance * axis, forward, up, np.stack(points)


def frame(view, state, **options):
    """Keep physical poses unchanged and set both eyes to the same optical axis."""
    model, data = view.model, view.data
    data.qpos[:] = state[: model.nq]
    mj.mj_forward(model, data)
    pos, forward, up, points = vantage(model, data, **options)
    view.camera.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    view.camera.elevation = np.degrees(np.arcsin(forward[2]))
    view.camera.distance = 0.18
    view.camera.lookat[:] = pos + 0.18 * forward
    view.renderer.update_scene(data, camera=view.camera, scene_option=view.options)
    for camera in view.renderer.scene.camera:
        camera.pos[:] = pos
        camera.forward[:] = forward
        camera.up[:] = up
    return view.renderer.render(), np.stack([view.project(p) for p in points])


def wrist_frame(view, state, side, local, angle, gap_mm):
    """Look along the tangent plane at the nearest point on the yaw housing.

    The optical axis is perpendicular to the ball normal. Sample a physical
    section with parallel rays in the same plane as the rendered image.
    """
    if side not in ("left", "right") or not np.isfinite(gap_mm):
        raise ValueError("Unknown side or nonfinite wrist gap")
    model, data = view.model, view.data
    data.qpos[:] = state[: model.nq]
    mj.mj_forward(model, data)
    body = data.body(side + "_wrist_yaw_link")
    point = body.xpos + body.xmat.reshape(3, 3) @ local
    center = data.geom_xpos[model.geom("ball").id]
    normal = unit(point - center)
    radius = view.ball_radius
    np.testing.assert_allclose(
        (np.linalg.norm(point - center) - radius) * 1000, gap_mm, rtol=0, atol=1e-7
    )
    phi = np.deg2rad(angle + (98 if side == "right" else -98))
    axis = np.array([np.cos(phi), np.sin(phi), 0.0])
    forward = unit(axis - normal * (axis @ normal))
    up = -normal
    right = unit(np.cross(forward, up))
    pos = point - 0.244 * forward
    view.camera.lookat[:] = point
    view.camera.distance = 0.244
    view.camera.azimuth = np.degrees(np.arctan2(forward[1], forward[0]))
    view.camera.elevation = np.degrees(np.arcsin(forward[2]))
    view.renderer.update_scene(data, camera=view.camera, scene_option=view.options)
    for camera in view.renderer.scene.camera:
        camera.pos[:] = pos
        camera.forward[:] = forward
        camera.up[:] = up
    rgb = view.renderer.render()

    mesh = model.mesh(side + "_wrist_yaw_link").id
    geom = np.flatnonzero(
        (model.geom_dataid == mesh) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
    ).item()
    # The centre ray is known from the exact triangle witness, even if the
    # renderer misses an edge or vertex shared by two adjacent triangles.
    offsets = np.linspace(-3.0, 3.0, 151)
    ball = np.sqrt((1000 * radius) ** 2 - offsets**2) - 1000 * radius
    shell = np.full_like(offsets, np.nan)
    for i, x in enumerate(offsets):
        if x == 0:
            shell[i] = gap_mm
        else:
            distance = mj.mj_rayMesh(
                model, data, geom, center + 0.001 * x * right, normal
            )
            if distance >= 0:
                shell[i] = 1000 * (distance - radius)
    return rgb, view.project(point), (offsets, ball, shell)
