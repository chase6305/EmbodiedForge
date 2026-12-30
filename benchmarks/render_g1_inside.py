"""Look from the centre of the basketball at the two G1 rubber hands.

The outer shot uses both hands and the opaque ball. The side cameras hide
everything except their respective visual meshes. Near-surface pixels are
tested with rays on those triangles. Neither the depth buffer nor visible
overlap contributes to the displayed contact forces.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from g1_finger_loads import tip_events
from PIL import Image, ImageDraw
from render_g1_contact_shapes import measurements
from render_g1_fingertip_fit import DIGITS
from render_g1_progress import INK, MINT, PALE, SLATE, SOFT, text
from scipy.ndimage import maximum_filter

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import (
    contact_name,
    nearest_cap,
    validate_hand,
)
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

WIDTH, HEIGHT, FPS = 1920, 1080, 50
W, H = 608, 496
X = (32, 1280)
TOP = 144
MID = 656
FOCAL = 500
PARTS = ("index", "middle", "ring", "little", "thumb")
OFF = "#849bad"
LEMON = "#ffce70"
CYAN = "#50ceff"
BACK = (11, 26, 42)


def unit(x):
    length = np.linalg.norm(x)
    if not length > 1e-10:
        raise ValueError("Indeterminate ball-centre camera")
    return x / length


def basis(points, ball, side):
    """Follow the four main fingertips with room for the opposing thumb."""
    f = unit(0.78 * points[:4].mean(0) + 0.22 * points[4] - ball)
    up = unit(np.cross(points[0] - points[3], f))
    if side == "left":
        up = -up
    return np.stack((np.cross(f, up), up, f))


def project(points, ball, camera):
    local = (points - ball) @ camera.T
    if np.any(local[:, 2] <= 0):
        raise ValueError("Fingertip behind camera")
    return [W / 2, H / 2] + local[:, :2] * [FOCAL, -FOCAL] / local[:, 2:]


def rays(pixels, camera):
    x, y = np.asarray(pixels).T
    directions = (
        np.column_stack(((x - W / 2) / FOCAL, (H / 2 - y) / FOCAL, np.ones(len(x))))
        @ camera
    )
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def colour_surface(rgb, depth, view, geom, ball, camera, scale):
    """Depth only proposes pixels. A triangle hit is required for any colour."""
    radial = depth * scale - view.ball_radius
    rgb[radial > 0.25] = BACK
    # The GPU samples multiple locations near silhouettes. Check a wider
    # band and a one-pixel halo, then ray-test the actual pixel centres.
    rows, cols = np.nonzero(maximum_filter(radial <= 0.0014, size=3))
    vectors = rays(np.column_stack((cols, rows)) + 0.5, camera)
    length = np.fromiter(
        (mj.mj_rayMesh(view.model, view.data, geom, ball, v) for v in vectors),
        dtype=float,
        count=len(vectors),
    )
    mm = 1000 * (length - view.ball_radius)
    valid = length >= 0
    for selection, colour in (
        (valid & (mm <= 0), (80, 206, 255)),
        (valid & (mm > 0) & (mm <= 1), (255, 206, 112)),
    ):
        rgb[rows[selection], cols[selection]] = colour


def closeup(view, geom, ball, camera, scale):
    """Change only the draw list and lens. Restore the normal outside view."""
    m, renderer = view.model, view.renderer
    options = mj.MjvOption()
    options.geomgroup[:] = (0, 0, 0, 0, 0, 1)
    groups, material, colour = (
        m.geom_group.copy(),
        m.geom_matid[geom],
        m.geom_rgba[geom].copy(),
    )
    try:
        m.geom_group[:] = 0
        m.geom_group[geom] = 5
        # Lighten the dark rubber to keep the knuckles visible.
        m.geom_matid[geom] = -1
        m.geom_rgba[geom] = (0.33, 0.43, 0.54, 1)
        renderer.update_scene(view.data, camera=view.camera, scene_option=options)
    finally:
        m.geom_group[:] = groups
        m.geom_matid[geom] = material
        m.geom_rgba[geom] = colour
    scene = renderer.scene
    flags = scene.flags.copy()
    try:
        for key in ("SKYBOX", "SHADOW", "REFLECTION"):
            scene.flags[getattr(mj.mjtRndFlag, "mjRND_" + key)] = 0
        for lens in scene.camera:
            lens.pos[:] = ball
            lens.forward[:] = camera[2]
            lens.up[:] = camera[1]
            lens.frustum_center = 0
            lens.frustum_top = H * 0.5 / FOCAL * lens.frustum_near
            lens.frustum_bottom = -lens.frustum_top
        rgb = renderer.render()
        renderer.enable_depth_rendering()
        depth = renderer.render()
    finally:
        scene.flags[:] = flags
        renderer.disable_depth_rendering()
    colour_surface(rgb, depth, view, geom, ball, camera, scale)
    return Image.fromarray(rgb)


def sample(view, hand, patches, ball, load):
    """Visible and physical surface positions along each tip normal, in mm."""
    result = []
    for geom, force in zip(patches, load, strict=True):
        visible = radial_gap(
            view.model,
            view.data,
            hand.geom,
            geom,
            ball,
            ball_radius=view.ball_radius,
            allow_occluded=force <= 1e-6,
        )
        distance = np.linalg.norm(nearest_cap(view.model, view.data, geom, ball) - ball)
        gap = 1000 * (distance - view.ball_radius - view.model.geom_size[geom, 0])
        if force > 1e-6 and gap > 1e-5:
            raise ValueError("Positive collision gap under load")
        result.append([np.nan if visible is None else visible, gap])
    return np.array(result)


def mark(image, points, load):
    pen = ImageDraw.Draw(image)
    for j, ((x, y), force) in enumerate(zip(points, load, strict=True)):
        active = force > THRESHOLD_N
        if not (0 < x < W and 0 < y < H):
            raise ValueError("Missing projected fingertip")
        r = 22 if active else 16
        pen.ellipse((x - r, y - r, x + r, y + r), outline=INK, width=4)
        pen.ellipse(
            (x - r + 1, y - r + 1, x + r - 1, y + r - 1),
            outline=MINT if active else SOFT,
            width=3 if active else 1,
        )
        y -= r + 20
        pen.ellipse((x - 15, y - 15, x + 15, y + 15), fill=INK)
        text(pen, (x, y), str(j + 1), 21, MINT if active else PALE, "mono", "mm")


def table(draw, x, load, gaps):
    for off, label in (
        (0, "指尖"),
        (252, "外观 mm"),
        (414, "碰撞 mm"),
        (590, "法向力 N"),
    ):
        text(draw, (x + off + 6, 681), label, 23, SOFT, anchor="rm" if off else "lm")
    for j, (part, force, (a, b)) in enumerate(zip(PARTS, load, gaps, strict=True)):
        y = 734 + 55 * j
        active = force > THRESHOLD_N
        draw.rounded_rectangle(
            (x, y - 23, x + W, y + 23), 7, fill="#12333b" if active else BACK
        )
        text(draw, (x + 14, y), str(j + 1), 23, MINT if active else SOFT, "mono")
        text(draw, (x + 46, y), DIGITS[part], 22)
        for end, val in ((258, a), (420, b)):
            text(
                draw,
                (x + end, y),
                f"{val:+.2f}" if np.isfinite(val) else "  -- ",
                24,
                CYAN if val <= 0 else LEMON if val <= 1 else SOFT,
                "mono",
                "rm",
            )
        if active:
            draw.rectangle(
                (x + 460, y + 19, x + 460 + min(1, force / 35) * 136, y + 21), fill=MINT
            )
        text(
            draw,
            (x + 596, y),
            f"{force:.2f}",
            26,
            MINT if active else SOFT,
            "mono",
            "rm",
        )


def ribbon(loads, stop):
    """The shared timeline uses one two-millisecond column per physics step."""
    w = 2 * stop
    image = Image.new("RGB", (W, 330), INK)
    draw = ImageDraw.Draw(image)
    x = W - w
    for j in range(2):
        for i in range(5):
            y = 61 + j * 112 + i * 20
            if i == 0:
                text(draw, (4, y + 40), ("左", "右")[j], 20, PALE)
            text(draw, (x - 10, y), str(i + 1), 16, SOFT, "mono", "rm")
            draw.rectangle((x, y - 7, x + w - 1, y + 7), fill=SLATE)
            for k in np.flatnonzero(loads[:stop, j, i] > THRESHOLD_N):
                draw.rectangle((x + 2 * k, y - 7, x + 2 * k + 1, y + 7), fill=MINT)
    for tick in range(0, stop, 50):
        mark = x + tick * 2
        draw.line((mark, 47, mark, 277), fill="#668298")
        text(draw, (mark, 291), str(round(tick * DT * 1000)), 18, SOFT, "mono", "mm")
    return image


class Film:
    def __init__(self, root, record, view, spot):
        self.record = record
        self.spot = spot
        self.view = view
        self.name = SPOTS[spot].name
        m = view.model
        self.hands = []
        self.patches = []
        if record.run["policy_sha256"] != file_sha256(root / "deploy/policy.onnx"):
            raise ValueError("Wrong deployment for ball-centre film")
        for side in SIDES:
            validate_hand(m, side)
            self.hands.append(Surface(m, side))
            self.patches.append([m.geom(contact_name(side, part)).id for part in PARTS])
        _, contacts = measurements(root, record, spot)
        self.loads = np.zeros((len(record.states[spot]), 2, len(PARTS)))
        for k, forces in contacts.items():
            for j, side in enumerate(SIDES):
                self.loads[k, j] = [
                    forces.get(contact_name(side, part), 0.0) for part in PARTS
                ]
        self.events, self.stop = tip_events(self.loads)
        if self.stop * 2 > W - 40:
            raise ValueError("Shot exceeds timeline width")
        self.history = ribbon(self.loads, self.stop)
        y, x = np.ogrid[:H, :W]
        self.scale = np.sqrt(
            1 + ((x + 0.5 - W * 0.5) ** 2 + (y + 0.5 - H * 0.5) ** 2) / FOCAL**2
        )
        self.gaps = np.full((self.stop, 2, len(PARTS), 2), np.nan)

    def frame(self, k):
        view = self.view
        frame = Image.new("RGB", (WIDTH, HEIGHT), INK)
        draw = ImageDraw.Draw(frame)
        draw.rectangle((32, 29, 39, 75), fill=MINT)
        text(draw, (60, 48), "从球心看十个指尖", 40)
        text(draw, (480, 50), self.name + "   /   ONNX", 26, SOFT, "mono")
        text(
            draw,
            (960, 49),
            self.events.get(k, "双手托球" if k < 175 else "出手慢放"),
            34,
            MINT,
            anchor="mm",
        )
        text(
            draw,
            (1888, 49),
            f"{round(k * DT * 1000):03d} ms    500 Hz    "
            + ("HOLD" if k in self.events else "0.1x"),
            29,
            PALE,
            "mono",
            "rm",
        )
        angle = SPOTS[self.spot].angle
        blend = np.clip((k - 159) / 87, 0.0, 1.0)
        blend = blend**2 * (3 - 2 * blend)
        target = self.record.states[self.spot, k, 36:39].copy()
        target[2] -= 0.04
        camera = (angle + 160 - 106 * blend, -9, 0.76, target)
        photo = view.frame(self.record, k, [self.spot], camera=camera)
        frame.paste(Image.fromarray(photo), (MID, TOP))
        text(draw, (MID, 111), "球场视角", 26)
        text(draw, (MID + W, 111), "外观手模与篮球", 22, SOFT, anchor="rm")
        ball = view.data.geom_xpos[view.model.geom("ball").id]
        for j, side in enumerate(SIDES):
            x = X[j]
            tips = self.patches[j]
            hand = self.hands[j]
            positions = np.array(
                [nearest_cap(view.model, view.data, g, ball) for g in tips]
            )
            pose = basis(positions, ball, side)
            panel = closeup(view, hand.geom, ball, pose, self.scale)
            force = self.loads[k, j]
            gaps = sample(view, hand, tips, ball, force)
            self.gaps[k, j] = gaps
            mark(panel, project(positions, ball, pose), force)
            frame.paste(panel, (x, TOP))
            text(draw, (x, 111), ("左手", "右手")[j] + "   /   球心视角", 26)
            text(
                draw,
                (x + W, 111),
                f"承力指尖  {np.count_nonzero(force > THRESHOLD_N)} / 5",
                24,
                MINT,
                anchor="rm",
            )
            table(draw, x, force, gaps)
        frame.paste(self.history, (MID, 661))
        text(draw, (MID, 680), "指尖连续承力", 25)
        text(draw, (MID + W, 680), "每格 2 ms", 22, SOFT, anchor="rm")
        pos = MID + W - 2 * self.stop + k * 2
        draw.line((pos, 702, pos, 943), fill=PALE, width=3)
        draw.polygon([(pos - 6, 699), (pos + 6, 699), (pos, 706)], fill=PALE)
        draw.line((32, 995, 1888, 995), fill=SLATE, width=2)
        for x, tone, legend in [
            (33, CYAN, "蓝色   手模与球面重叠"),
            (369, LEMON, "黄色   手模距球面 0 至 1 mm"),
            (807, MINT, "绿圈   指尖承力超过 0.1 N"),
        ]:
            draw.ellipse((x, 1026, x + 17, 1043), fill=tone)
            text(draw, (x + 31, 1034), legend, 23)
        text(
            draw,
            (1886, 1034),
            "沿指尖法线测距   /   负值为重叠   /   -- 为遮挡",
            22,
            SOFT,
            anchor="rm",
        )
        return frame


def render(root, output, *, spot=5, g1=None, preview=False):
    record = load_recording(root / "arena")
    if not 0 <= spot < len(record.shots):
        raise ValueError("Choose a recorded shot")
    output.mkdir(parents=True, exist_ok=False)
    with closing(
        View(
            g1,
            W,
            H,
            form="adaptive",
            broadcast=True,
            inscribed=record.inscribed,
            middle_capsule=record.middle_capsule,
            distal_capsules=record.distal_capsules,
        )
    ) as view:
        film = Film(root, record, view, spot)
        if preview:
            for tick in film.events:
                film.frame(tick).save(output / f"tick-{tick}.jpg", quality=97)
            return
        chapters = []
        poster = int(film.loads[:, :, :3].min((1, 2)).argmax())
        hold = 66

        def frames():
            current = 0
            for tick in range(film.stop):
                photo = film.frame(tick)
                if tick == poster:
                    photo.save(output / "poster.jpg", quality=97)
                if tick in film.events:
                    print(tick, film.events[tick], flush=True)
                    chapters.append(
                        dict(tick=tick, focus_frame=current, title=film.events[tick])
                    )
                    yield from [photo] * hold
                    current += hold
                yield photo
                current += 1

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (WIDTH, HEIGHT))
    archive = output / "tips.npz"
    np.savez(
        archive,
        force_n=film.loads[: film.stop],
        visible_mm=film.gaps[..., 0],
        collision_mm=film.gaps[..., 1],
    )
    write_json(
        output / "run.json",
        dict(
            kind="g1-ball-centre-film",
            fps=FPS,
            dt=DT,
            stop=film.stop,
            spot=spot,
            name=film.name,
            parts=PARTS,
            threshold_n=THRESHOLD_N,
            hold=hold,
            frames=film.stop + hold * len(chapters),
            chapters=chapters,
            policy_sha256=record.run["policy_sha256"],
            court_sha256=record.run["court_sha256"],
            recording_sha256=record.run["recordings"]["policy"]["sha256"],
            points_sha256=file_sha256(root / "points/points.csv"),
            data_sha256=file_sha256(archive),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spot", type=int, default=5)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
