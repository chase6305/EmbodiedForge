"""Render the first two physical hand contacts and the corresponding shot.

The close-ups keep a fixed camera during free fall. A section of the actual
rubber mesh and nearest fingertip collision sphere is shown below each hand.
Force readouts are whole-hand normal forces at the same solver sample.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_free_start import approach, ballistic
from audit_g1_hands import LoadedMesh
from PIL import Image, ImageDraw
from render_g1_fingertip_fit import BLUE, DIGITS, R, section
from render_g1_progress import AMBER, INK, MINT, PALE, SOFT, text
from render_g1_support import recording

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import TIPS, contact_name
from embodiedforge.basketball.motion import SETTLE, SPOTS, STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    DT,
    RIM_HEIGHT,
    SIDES,
    TUBE_RADIUS,
)
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
WIDTH, HEIGHT = 904, 508
COLS = (38, 978)
TONES = (AMBER, MINT)


def detail(gap, center, lines, radius, zoom, digit):
    """Equal horizontal and vertical scales. The closest point is at (0, 0)."""
    w, h, ss = WIDTH, 250, 3
    scale = 62 if zoom else 20
    baseline = 132 if zoom else 193

    def point(x, y):
        return round(ss * (w / 2 + x * scale)), round(ss * (baseline - y * scale))

    panel = Image.new("RGB", (w * ss, h * ss), "#102536")
    draw = ImageDraw.Draw(panel, "RGBA")
    xs = np.linspace(-w / (2 * scale), w / (2 * scale), w + 1)
    ys = gap + R - np.sqrt(R**2 - xs**2)
    arc = [point(x, y) for x, y in zip(xs, ys, strict=True)]
    draw.polygon([(0, 0), (w * ss, 0), *reversed(arc)], fill=(212, 94, 29, 115))
    draw.line(arc, fill=AMBER, width=3 * ss)
    x, y = center
    draw.ellipse(
        [point(x - radius, y + radius), point(x + radius, y - radius)],
        fill=(53, 137, 206, 60),
        outline=BLUE,
        width=3 * ss,
    )
    for a, b in lines:
        draw.line([point(*a), point(*b)], fill=PALE, width=3 * ss)
    draw.line([point(0, 0), point(0, gap)], fill=MINT, width=3 * ss)
    for z in (0, gap):
        draw.line(
            [point(-10 / scale, z), point(10 / scale, z)], fill=MINT, width=3 * ss
        )
    img = panel.resize((w, h), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(img, "RGBA")
    units = 1 if zoom else 3
    d.rounded_rectangle((13, 12, 195, 58), radius=7, fill=(6, 18, 28, 215))
    d.line([(27, 35), (27 + units * scale, 35)], fill=PALE, width=3)
    text(d, (105, 35), f"{units} mm", 20, PALE, "mono")
    d.rounded_rectangle((w - 191, 12, w - 13, 58), radius=7, fill=(6, 18, 28, 215))
    text(d, (w - 102, 35), f"{DIGITS[digit]}指尖球", 21, BLUE, anchor="mm")
    return img


def timeline(early, late):
    if not 1 < early < late < SETTLE - 2 or late != early + 1:
        raise ValueError("Select a shot with successive onsets")
    return [
        ("球与双手分开", 0, 1, 1, 86),
        ("自由下落", 1, early, 1, 6),
        ("右手开始承力", early, early + 1, 1, 105),
        ("左手接上", late, late + 1, 1, 95),
        ("双手托稳", late + 1, SETTLE, 1, 3),
        ("举球", SETTLE, 215, 2, 1),
        ("出手", 215, 280, 1, 1),
        ("过圈", 280, STEPS + 1, 6, 1),
        ("原速回看", 0, STEPS, 10, 1),
    ]


class Capture:
    def __init__(self, root, g1, *, bundle="deploy", evaluation="arena"):
        actor = Deployment(root / bundle)
        clip = load_recording(root / evaluation)
        if not clip.free_start or any(
            clip.run[key] != actor.manifest[key]
            for key in ("policy_sha256", "court_sha256")
        ):
            raise ValueError("A matching free-start arena replay is required")
        self.spot = next(s for s in SPOTS if s.name == "R-Elbow")
        index = SPOTS.index(self.spot)
        self.shot = replay(
            actor.model(court="arena"),
            self.spot,
            applied_controls=clip.commands[index],
            record_net=True,
        )
        np.testing.assert_allclose(
            self.shot.states, clip.states[index], rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(self.shot.net, clip.net[index])
        np.testing.assert_allclose(
            self.shot.hand_region_loads_n,
            clip.hand_region_loads_n[index],
            rtol=0,
            atol=1e-6,
        )
        self.take = recording(self.shot)
        self.release = round(self.shot.metrics["release_s"] / DT)
        self.loads = self.shot.hand_loads_n
        self.first = (self.loads > 1e-6).argmax(0)
        self.error = ballistic(self.shot.states, int(self.first.min()))
        self.mesh = LoadedMesh(g1)
        self.gaps, self.guard = approach(self.mesh, self.shot)
        if (
            self.gaps[0].min() <= 0
            or self.guard <= 0
            or np.any((self.loads[:SETTLE] > 1e-6) & (self.gaps > 0))
        ):
            raise ValueError("Invalid initial clearance or separated load")
        self.side_cameras = []
        self.path = self.shot.states[:, 36:39]
        height = self.path[:, 2] - RIM_HEIGHT
        apex = int(height.argmax())
        below = np.flatnonzero(height[apex:] <= -(BALL_RADIUS + TUBE_RADIUS))
        self.result_tick = apex + int(below[0]) if below.size else STEPS
        model = self.mesh.model
        d = self.mesh.data
        self.tips = np.array(
            [[model.geom(contact_name(s, p)).id for p in TIPS] for s in SIDES]
        )
        d.qpos[:] = self.shot.states[0, : model.nq]
        mj.mj_fwdPosition(model, d)
        for i, j in enumerate(self.tips[:, tuple(TIPS).index("middle")]):
            tip = d.geom_xpos[j].copy()
            delta = tip - self.path[0]
            # Tangential views keep the ball and fingertips apart on screen at reset.
            self.side_cameras.append(
                (
                    self.spot.angle - 57,
                    (-14, -7)[i],
                    (0.165, 0.143)[i],
                    tip - 0.05 * delta + [0, 0, -0.008],
                )
            )
        world = actor.model()
        self.radii = np.array(
            [
                [world.geom(contact_name(s, p)).size[0] * 1000 for p in TIPS]
                for s in SIDES
            ]
        )
        self.chapters = timeline(*map(int, self.first[::-1]))

    def cut(self, k, i):
        data, model = self.mesh.data, self.mesh.model
        data.qpos[:] = self.shot.states[k, : model.nq]
        mj.mj_fwdPosition(model, data)
        surface = self.mesh.meshes[i]
        ball = surface.local(data, data.geom_xpos[self.mesh.ball])
        tips = surface.local(data, data.geom_xpos[self.tips[i]])
        j = np.argmin(1000 * np.linalg.norm(tips - ball, axis=1) - self.radii[i])
        gap, center, lines = section(surface.triangles, ball, tips[j])
        if abs(gap - self.gaps[k, i]) > 1e-6:
            raise ValueError("Triangle distance differs from the cut")
        return detail(
            gap, center, lines, self.radii[i, j], k >= self.first.min(), tuple(TIPS)[j]
        )

    def closeup(self, view, img, d, k):
        for i, x in enumerate(COLS):
            pixels = view.frame(self.take, k, [0], camera=self.side_cameras[i])
            img.paste(Image.fromarray(pixels), (x, 102))
            img.paste(self.cut(k, i), (x, 717))
            tint = TONES[i]
            text(d, (x, 663), ("左手", "右手")[i], 36, tint)
            text(d, (x + 132, 664), "间隙", 25, SOFT)
            text(
                d, (x + 474, 664), f"{self.gaps[k, i]:+.3f} mm", 34, PALE, "mono", "rm"
            )
            text(d, (x + 565, 664), "法向力", 25, SOFT)
            text(
                d, (x + WIDTH, 664), f"{self.loads[k, i]:.2f} N", 37, tint, "mono", "rm"
            )
        for x, label, color in (
            (38, "球面", AMBER),
            (213, "手模", PALE),
            (395, "指尖碰撞体", BLUE),
            (670, "最近间隙", MINT),
        ):
            d.line((x, 1020, x + 35, 1020), color, width=4)
            text(d, (x + 50, 1020), label, 24, PALE)
        text(
            d,
            (1882, 1020),
            "正值表示分离，负值表示软接触重叠。受力按整只手统计。",
            24,
            SOFT,
            anchor="rm",
        )

    def follow(self, view, img, d, k):
        s = self.spot
        wide = (s.angle + 87, -8, 6.78, [*(s.origin * 0.45), 1.81])
        if k < 277:
            focus = (s.angle + 132, -5, 1.43, self.path[k] + [0, 0, -0.16])
            note = "举球与出手"
        else:
            focus = (s.angle + 117, -10, 2.40, [-0.08, 0, 3.07])
            note = "篮圈近景"
        for x, camera in zip(COLS, (wide, focus), strict=True):
            rgb = view.frame(self.take, k, [0], camera=camera)
            img.paste(Image.fromarray(rgb), (x, 102))
        text(d, (38, 664), "全场视角", 28)
        text(d, (978, 664), note, 28)
        end = 280
        a, b, top, bot = 104, 1814, 753, 947
        peak = 10 * np.ceil(self.loads.max() / 10)

        def xy(i, f):
            return round(a + (b - a) * i / end), round(bot - (bot - top) * f / peak)

        for f in np.arange(0, peak + 1, 10):
            y = xy(0, f)[1]
            d.line((a, y, b, y), fill="#284358", width=1)
            text(d, (87, y), f"{f:.0f}", 18, SOFT, "mono", "rm")
        for i in range(0, end + 1, 40):
            x = xy(i, 0)[0]
            text(d, (x, 976), str(i * 2), 19, SOFT, "mono", "mm")
        text(d, (1860, 976), "ms", 19, SOFT, "mono", "mm")
        text(d, (40, 713), "双手法向力   /   N", 22, SOFT)
        tick = min(k, end)
        d.line([xy(tick, 0), xy(tick, peak)], fill=PALE, width=2)
        for i, h in enumerate(("左手", "右手")):
            data = self.loads[: end + 1, i]
            d.line([xy(t, y) for t, y in enumerate(data)], fill=TONES[i], width=4)
            x, y = xy(tick, data[tick])
            d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=TONES[i], outline=INK, width=1)
            text(d, (1320 + 278 * i, 664), h + f"   {data[tick]:.2f} N", 26, TONES[i])
        line = (
            "曲线显示起步后前 560 毫秒的受力变化。"
            if k < self.release
            else "双手已离球。后续轨迹由球的离手速度、重力和实际接触决定。"
        )
        text(d, (38, 1030), line, 23, SOFT)
        if k >= self.result_tick:
            m = self.shot.metrics
            label = "空心命中" if m["swish"] else ("命中" if m["made"] else "未进")
            if m["radial_cm"] is not None:
                label += f"     过圈偏差  {10 * m['radial_cm']:.2f} mm"
            text(d, (1880, 1030), label, 26, PALE, anchor="rm")

    def frame(self, view, label, k, interval, repeats):
        img = Image.new("RGB", (W, H), INK)
        d = ImageDraw.Draw(img)
        text(d, (38, 50), "双手接球", 38)
        text(
            d,
            (260, 53),
            f"G1   /   {self.spot.name}   ·   {self.spot.distance:.2f} m",
            23,
            SOFT,
            "mono",
        )
        text(d, (W // 2, 52), label, 34, PALE, anchor="mm")
        rate = FPS * DT * interval / repeats
        speed = (
            "定格"
            if repeats > 10
            else "原速"
            if rate == 1
            else f"{rate:.3f}".rstrip("0") + "×"
        )
        text(d, (1550, 52), speed, 24, SOFT, "mono" if "×" in speed else "cn", "rm")
        text(d, (1882, 52), f"{round(k * DT * 1000):04d} ms", 36, MINT, "mono", "rm")
        if interval == 1 and k < SETTLE:
            self.closeup(view, img, d, k)
        else:
            self.follow(view, img, d, k)
        return img


def render(
    root, output, *, g1=None, preview=False, bundle="deploy", evaluation="arena"
):
    shot = Capture(root, g1, bundle=bundle, evaluation=evaluation)
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    count = 0
    with closing(
        View(g1, WIDTH, HEIGHT, form="adaptive", broadcast=True, inscribed=True)
    ) as view:

        def frames():
            nonlocal count
            for label, first, stop, interval, repeats in shot.chapters:
                chapters.append(
                    dict(
                        label=label,
                        start_frame=count,
                        first=first,
                        stop=stop,
                        interval=interval,
                        repeats=repeats,
                    )
                )
                for k in range(first, stop, interval):
                    if preview and k not in (
                        0,
                        11,
                        12,
                        13,
                        22,
                        59,
                        118,
                        250,
                        322,
                        640,
                        736,
                        835,
                    ):
                        continue
                    img = shot.frame(view, label, k, interval, repeats)
                    if preview:
                        img.save(output / f"{interval}-{k}.jpg", quality=94)
                        continue
                    if k == shot.first.min() and interval == 1:
                        img.save(output / "poster.jpg", quality=95)
                    count += repeats
                    for _ in range(repeats):
                        yield img

        if preview:
            list(frames())
            return
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise FileNotFoundError("Rendering requires FFmpeg")
        encode_frames(output, FPS, ffmpeg, frames(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-free-start-film",
            dt=DT,
            fps=FPS,
            frames=count,
            chapters=chapters,
            spot=shot.spot.name,
            gravity_max_error_m=shot.error,
            first_ticks=shot.first.tolist(),
            result_tick=shot.result_tick,
            guard_min_mm=shot.guard,
            gap_mm=shot.gaps.tolist(),
            loads_n=shot.loads[:SETTLE].tolist(),
            evaluation_sha256=file_sha256(root / evaluation / "run.json"),
            policy_sha256=file_sha256(root / bundle / "policy.onnx"),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
