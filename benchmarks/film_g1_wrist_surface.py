"""Render the moving rubber tips and the collision proxies at the same scale."""

import argparse
from pathlib import Path

import g1_fine_film as film
import mujoco as mj
import numpy as np
from audit_g1_digits import DIGITS, Fingers
from fit_g1_wrist_feedback import (
    Experiment,
    WristPolicy,
    court,
    load_pulses,
    load_settings,
    read_checked,
    trials,
)
from PIL import Image, ImageDraw

from embodiedforge.basketball.hand_geometry import TIPS, region
from embodiedforge.basketball.view import _line

CASES = (194, 200)
SIZE = 1600, 900


def weights(points, left):
    """Blend the two moving fingers into the original palm in wrist coordinates."""
    x, y, z = (points * 1000).T
    if left:
        y = -y

    def ramp(value):
        t = np.clip(value, 0, 1)
        return t * t * (3 - 2 * t)

    distal = ramp((x - 103) / 36) * ramp((y - 3) / 15)
    split = (TIPS["middle"][2] + TIPS["index"][2]) / 2
    lower = (TIPS["middle"][2] + TIPS["ring"][2]) / 2
    index = ramp((z - split + 1.5) / 3)
    middle = (1 - index) * ramp((z - lower + 1.5) / 3)
    return distal[:, None] * np.stack((index, middle), axis=1)


class MovingTips:
    """Only the render mesh changes. Both transforms come from measured hinge angles."""

    def __init__(self, view, m, side):
        self.view = view
        self.mesh = view.model.mesh(f"{side}_rubber_hand").id
        self.wrist = m.body(f"{side}_wrist_yaw_link").id
        self.fingers = [m.body(f"{side}_{digit}_flex").id for digit in DIGITS]
        g = next(
            view.model.geom(i)
            for i in range(view.model.ngeom)
            if view.model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
            and view.model.geom_dataid[i] == self.mesh
        )
        self.geom = g
        self.rot = np.empty(9)
        mj.mju_quat2Mat(self.rot, g.quat)
        self.rot = self.rot.reshape(3, 3)
        start = view.model.mesh_vertadr[self.mesh]
        self.dest = view.model.mesh_vert[
            start : start + view.model.mesh_vertnum[self.mesh]
        ]
        self.rest = self.dest @ self.rot.T + g.pos
        self.mix = weights(self.rest, side == "left")

    def pose(self, d):
        w = self.wrist
        wrist = d.xmat[w].reshape(3, 3)
        vertices = self.rest.copy()
        for j, b in enumerate(self.fingers):
            rotation = wrist.T @ d.xmat[b].reshape(3, 3)
            shift = (d.xpos[b] - d.xpos[w]) @ wrist
            vertices += self.mix[:, j : j + 1] * (
                self.rest @ rotation.T + shift - self.rest
            )
        self.dest[:] = (vertices - self.geom.pos) @ self.rot
        mj.mjr_uploadMesh(self.view.model, self.view.renderer._mjr_context, self.mesh)


def camera_pair(view, m, hand, *, show_pad=False):
    side = hand.side
    left = side == "left"
    tips = MovingTips(view, m, side)
    d = mj.MjData(m)
    wrist = view.model.body(f"{side}_wrist_yaw_link").id
    proxies = []
    for i in range(view.model.ngeom):
        g = view.model.geom(i)
        if g.bodyid[0] != wrist or g.type[0] == mj.mjtGeom.mjGEOM_MESH:
            continue
        proxies.append((g, m.geom(g.name).id))
        color = [0.37, 0.5, 0.62, 1]
        if "index" in g.name:
            color = [0.1, 0.9, 0.62, 1]
        elif "middle" in g.name or "hand_collision" in g.name:
            color = [0.27, 0.61, 1, 1]
        g.rgba[:] = color

    def pair(pose, angles, *, compression=None):
        if compression is not None:
            d.qpos[hand.slider] = compression
        d.qpos[hand.qids] = pose
        d.qpos[hand.q] = angles
        mj.mj_fwdPosition(m, d)
        tips.pose(d)
        data = view.data
        data.qpos[:] = pose
        mj.mj_forward(view.model, data)
        for g, source in proxies:
            data.geom_xpos[g.id] = d.geom_xpos[source]
            data.geom_xmat[g.id] = d.geom_xmat[source]
        c = view.camera
        mat = data.xmat[wrist].reshape(3, 3)
        c.lookat[:] = data.xpos[wrist] + mat @ [0.121, -0.037 if left else 0.037, 0.005]
        ray = mat @ np.array([0.24, -0.13 if left else 0.13, 1])
        c.distance = 0.33
        c.azimuth = np.degrees(np.arctan2(ray[1], ray[0]))
        c.elevation = np.degrees(np.arcsin(ray[2] / np.linalg.norm(ray)))
        for physical in (False, True):
            tips.geom.group[0] = 3 if physical else 2
            for g, _ in proxies:
                g.group[0] = 2 if physical else 3
            view.renderer.update_scene(data, camera=c, scene_option=view.options)
            scene = view.renderer.scene
            scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
            if physical or show_pad:
                pad = m.geom(f"{side}_palm_pad").id
                axis = d.geom_xmat[pad].reshape(3, 3)[:, 2] * m.geom_size[pad, 1]
                pos = d.geom_xpos[pad]
                _line(
                    scene,
                    (pos - axis, pos + axis),
                    m.geom_size[pad, 0],
                    (0.96, 0.73, 0.31, 1.0),
                    0.2,
                )
            yield Image.fromarray(view.renderer.render())

    return pair


def frames(experiment, policy, g1, *, preview=False):
    cases = list(trials("unseen"))
    for index in CASES:
        c = cases[index]
        style, left, t, f = c
        distance = t["spot"]["distance"]
        action = policy.bind(style, distance, t["delay"], left, protect=True)
        offset = load_pulses(load_settings(style, distance) @ policy.load)
        r, tr, h = experiment.run(c, action, net=True, finger_offset=offset)
        print(index, r["states_sha256"], flush=True)
        hand = Fingers(h.actor, None)
        _, cfg = court.parameters(t)
        m = hand.build(h.actor.model(), cfg, "original", 1)
        angles = np.vstack((np.zeros(2), h.angle))
        with film.camera(g1, 766, 582, radius=t["radius"]) as view:
            pair = camera_pair(view, m, hand)
            times = (
                [200, 520, 562] if preview else [*range(0, 400, 4), *range(400, 630)]
            )
            for ms in times:
                k = ms * f // 2
                image = Image.new("RGB", SIZE, film.BG)
                draw = ImageDraw.Draw(image)
                title = "左手低弧线" if left else "右手标准投篮"
                film.text(draw, 26, 42, f"{title}    /    3.20 m    ·    #{index}", 32)
                film.text(
                    draw,
                    1572,
                    42,
                    f"MuJoCo     /     {ms:03d} ms",
                    25,
                    film.FADED,
                    anchor="rm",
                )
                for j, panel in enumerate(pair(tr.states[k, :43], angles[k])):
                    x = 26 + 782 * j
                    image.paste(panel, (x, 85))
                    draw.rounded_rectangle((x + 15, 100, x + 242, 145), 8, fill=film.BG)
                    film.text(draw, x + 30, 123, ("随动手模", "仿真碰撞体")[j], 24)
                for j, name in enumerate(DIGITS):
                    x = 26 + 782 * j
                    force = tr.distal_n[k, 1, region(name)]
                    color = [film.MINT, film.BLUE][j]
                    film.text(draw, x, 719, ("食指", "中指")[j], 29, color)
                    film.number(
                        draw, x + 260, 719, f"{force:.2f} N", 28, film.WHITE, "rm"
                    )
                    film.text(draw, x + 390, 719, "关节转角", 24, film.FADED)
                    film.number(
                        draw,
                        x + 735,
                        719,
                        f"{np.degrees(angles[k, j]):+.3f}°",
                        27,
                        film.WHITE,
                        "rm",
                    )
                    draw.rectangle((x, 767, x + 764, 781), fill=film.RULE)
                    if force > 0:
                        draw.rectangle(
                            (x, 767, x + 764 * min(force / 40, 1), 781), fill=color
                        )
                film.text(
                    draw,
                    26,
                    844,
                    "同一机位与比例    ·    手模随模拟关节转动    ·    金色为额外掌垫",
                    24,
                    film.FADED,
                )
                film.text(
                    draw,
                    1572,
                    844,
                    f"离球  {r['release_ms']:.0f} ms",
                    24,
                    film.APRICOT,
                    anchor="rm",
                )
                yield image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "policy", "g1", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    experiment = Experiment(args.bundle, args.models, args.queue)
    policy = WristPolicy(read_checked(args.policy, experiment))
    args.output.mkdir()
    film.encode_frames(
        args.output, 50, args.ffmpeg, frames(experiment, policy, args.g1), SIZE
    )
