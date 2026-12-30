"""Pose a rendered scene directly from recorded MuJoCo state samples."""

import mujoco as mj
import numpy as np

from .arena import visual_model
from .court import CORD_RADIUS, CORDS
from .scene import BALL_RADIUS, DT, GRAVITY, RIM_HEIGHT, RIM_RADIUS


def _net_shape():
    """Staggered string intersections, with the upper row tied to the rim."""
    n = 12
    radii = np.array([RIM_RADIUS, 0.205, 0.171, 0.151, 0.136, 0.128, 0.135])
    z = RIM_HEIGHT - np.arange(len(radii)) * 0.068 - 0.008
    i, j = np.indices((len(radii), n))
    angle = (j + (i % 2) / 2) * (2 * np.pi / n)
    xyz = np.column_stack(
        (
            (radii[i] * np.cos(angle)).ravel(),
            (radii[i] * np.sin(angle)).ravel(),
            z[i].ravel(),
        )
    )
    a = i[:-1] * n + j[:-1]
    b = (i[:-1] + 1) * n + ((j[:-1] + 2 * (i[:-1] % 2) - 1) % n)
    edges = np.stack((np.r_[a, a].ravel(), np.r_[a + n, b].ravel()))
    return n, xyz, edges


_PINS, _NET, _STRINGS = _net_shape()


def net_motion(path):
    """One-way visual net driven by the *recorded* sphere, never used in scoring.

    Verlet integration with distance constraints and a fixed top row. The
    ball is kinematic for this visualization. The physical test uses an
    unobstructed hoop so there is no reaction force from these strings.
    """
    a, b = _STRINGS
    length = np.linalg.norm(_NET[b] - _NET[a], axis=1)
    frames = np.broadcast_to(_NET, (len(path), *_NET.shape)).copy()
    near = np.flatnonzero(
        np.linalg.norm(path - [0, 0, RIM_HEIGHT - 0.21], axis=1) < 0.56
    )
    if not len(near):
        return frames
    p = old = _NET
    for k in range(near[0], len(path)):
        q = p + 0.975 * (p - old) + 0.00057 * (_NET - p)
        q[:, 2] -= GRAVITY * DT**2
        for _ in range(3):
            delta = q[b] - q[a]
            gain = 0.13 * (1 - length / np.maximum(1e-9, np.linalg.norm(delta, axis=1)))
            jump = gain[:, None] * delta
            np.add.at(q, a, jump)
            np.add.at(q, b, -jump)
            direction = q - path[k]
            distance = np.maximum(1e-9, np.linalg.norm(direction, axis=1))
            q += (
                np.maximum(0, (BALL_RADIUS + 0.014) / distance - 1)[:, None] * direction
            )
            q[:_PINS] = _NET[:_PINS]
        frames[k] = q
        old, p = p, q
    return frames


def shot_net(recording, index):
    if recording.net is not None:
        return recording.net[index]
    return net_motion(recording.states[index, :, 36:39])


def _line(scene, points, radius, color, glow=0.0):
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    kind = mj.mjtGeom.mjGEOM_CAPSULE
    mj.mjv_initGeom(
        geom,
        kind,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.asarray(color, dtype=np.float32),
    )
    mj.mjv_connector(geom, kind, radius, *points)
    geom.emission = glow


def ball_mark(qpos, radius=BALL_RADIUS):
    """Point on the recorded sphere, matching the local mark in g1_3d_scene.js."""
    direction = np.array([0.51, -0.35, 0.78])
    offset = np.empty(3)
    mj.mju_rotVecQuat(offset, direction, np.ascontiguousarray(qpos[39:43]))
    return qpos[36:39] + offset * (radius / np.linalg.norm(direction))


def _marker(scene, qpos, radius=BALL_RADIUS):
    # An almost flat, tangent patch. The sphere occludes it on the far side.
    center = ball_mark(qpos, radius)
    direction = center - qpos[36:39]
    orientation, axes = np.empty(4), np.empty(9)
    mj.mju_quatZ2Vec(orientation, direction / radius)
    mj.mju_quat2Mat(axes, orientation)
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    mj.mjv_initGeom(
        geom,
        mj.mjtGeom.mjGEOM_ELLIPSOID,
        np.array([0.058, 0.058, 0.0015]) * radius,
        center,
        axes,
        np.array([1.0, 0.95, 0.82, 1.0], dtype=np.float32),
    )
    geom.emission = 0.45


class View:
    """A single context shared by all cameras in a replay."""

    def __init__(
        self,
        source,
        width,
        height,
        *,
        form="two-hand",
        broadcast=False,
        inscribed=False,
        middle_capsule=False,
        distal_capsules=False,
        ball_radius=BALL_RADIUS,
    ):
        self.model = visual_model(
            source,
            width,
            height,
            form=form,
            broadcast=broadcast,
            inscribed=inscribed,
            middle_capsule=middle_capsule,
            distal_capsules=distal_capsules,
            ball_radius=ball_radius,
        )
        self.ball_radius = self.model.geom("ball").size[0]
        self.data = mj.MjData(self.model)
        self.width, self.height = width, height
        self.camera = mj.MjvCamera()
        self.options = mj.MjvOption()
        self.options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.perturb = mj.MjvPerturb()
        self.renderer = mj.Renderer(
            self.model, width=width, height=height, max_geom=3600
        )

    def close(self):
        self.renderer.close()

    def project(self, pos):
        """Screen pixel for a 3D point in the last perspective frame, even if hidden."""
        cameras = self.renderer.scene.camera
        cam = mj.mjv_averageCamera(cameras[0], cameras[1])
        r = pos - cam.pos
        scale = (
            self.height
            * cam.frustum_near
            / ((cam.frustum_top - cam.frustum_bottom) * (r @ cam.forward))
        )
        x = self.width / 2 + scale * (r @ np.cross(cam.forward, cam.up))
        y = self.height / 2 - scale * (r @ cam.up)
        return round(x), round(y)

    def frame(
        self,
        data,
        tick,
        indices,
        *,
        camera,
        net=None,
        traces=False,
        marker=False,
        draw_net=True,
    ):
        """Render one or several independent trajectories at the same tick."""
        self.camera.azimuth, self.camera.elevation, self.camera.distance, target = (
            camera
        )
        self.camera.lookat[:] = target
        scene = self.renderer.scene
        for count, idx in enumerate(indices):
            self.data.qpos[:] = data.states[idx, tick, : self.model.nq]
            mj.mj_forward(self.model, self.data)
            if count == 0:
                self.renderer.update_scene(
                    self.data, camera=self.camera, scene_option=self.options
                )
            else:
                mj.mjv_addGeoms(
                    self.model,
                    self.data,
                    self.options,
                    self.perturb,
                    mj.mjtCatBit.mjCAT_DYNAMIC,
                    scene,
                )
            if marker:
                _marker(scene, self.data.qpos, self.ball_radius)
        radius = 0.0026
        if not draw_net:
            edges = ()
        elif data.net is not None:
            # Composites of independent courts have no shared physical net.
            knots = data.net[indices[0], tick] if len(indices) == 1 else data.net[0, 0]
            if data.run["court"] in ("net", "arena"):
                radius = CORD_RADIUS
            edges = CORDS
        else:
            knots = _NET if net is None else net[tick]
            edges = _STRINGS.T
            end = knots[-_PINS:]
            for j in range(_PINS):
                _line(
                    scene, (end[j - 1], end[j]), radius, (0.87, 0.87, 0.79, 0.91), 0.23
                )
        for a, b in edges:
            _line(scene, (knots[a], knots[b]), radius, (0.87, 0.87, 0.79, 0.91), 0.23)
        if traces:
            for idx in indices:
                release = round(data.shots[idx]["release_s"] / DT)
                tint = (1.0, 0.66, 0.12, 0.94) if idx < 8 else (0.21, 0.85, 1.0, 0.94)
                path = data.states[idx, release : tick + 1, 36:39]
                stride = 11 if len(indices) > 1 else 7
                for i in range(0, len(path) - stride, stride):
                    _line(scene, (path[i], path[i + stride]), 0.006, tint, 0.68)
        return self.renderer.render()
