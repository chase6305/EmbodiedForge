"""Make a synchronized guide-hand film from an independently replayed fit.

Use one launch sample throughout. The first and last chapters compare the
same motor tick in both panes. The update chapter follows the worst return
on the selected shot and gives aggregate readings over the full fit set.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import g1_guide_exit_history as history
import mujoco as mj
import numpy as np
from audit_g1_grasp_clearance import Region
from g1_guide_section import section
from PIL import Image, ImageDraw
from render_g1_hold_history import (
    COLUMNS,
    FPS,
    PANE,
    SIZE,
    Frame,
    camera,
    header,
    number,
)
from render_g1_palm import footer, graph, value
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.grip_history import START
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import Spot, place
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

BLUE = "#61BEF6"
START_VIEW = 16
STOP_VIEW = 51


def ms(t):
    return (START + t) * DT * 1000


def events(force, gap):
    """First unload, peak of an ensuing touch or the nearest later approach."""
    active = force > 1.0e-6
    released = np.maximum.accumulate(active) & ~active
    if not released.any():
        raise ValueError("No unloading in this guide trace")
    t0 = int(np.argmax(released))
    return_load = np.where(np.maximum.accumulate(released) & active, force, 0.0)
    peak = int(np.argmax(return_load))
    closest = 31 + int(np.argmin(gap[31:57]))
    return t0, peak if return_load[peak] > 0 else closest


def schedule(clip):
    final = len(clip.left) - 1
    off, impact = events(clip.left[0], clip.gap[0])
    if not START_VIEW <= off < impact < STOP_VIEW or clip.left[0, impact] <= 1.0e-6:
        raise ValueError("The initial recontact must be visible")
    _, near = events(clip.left[final], clip.gap[final])
    for t in range(START_VIEW, STOP_VIEW):
        yield Frame("guide", final, t, 65 if t == off else 110 if t == impact else 7)
    for j, (force, gap) in enumerate(zip(clip.left, clip.gap, strict=True)):
        _, t = events(force, gap)
        if not START_VIEW <= t < STOP_VIEW:
            raise ValueError("Guide update outside the clip")
        yield Frame(
            "fit",
            j,
            t,
            85 if j == final else 62 if j in (0, 4) else 44 if j < 4 else 21,
        )
    for t in range(
        max(START_VIEW, impact - 4), min(STOP_VIEW, max(near + 3, impact + 5))
    ):
        repeat = (
            105 if t == impact else 81 if t == near else 54 if t == impact - 1 else 19
        )
        yield Frame("section", final, t, repeat)


def cutaway(cut):
    """Draw both silhouettes with the same scale on the two axes."""
    w, h = PANE
    scale = 22
    y0 = round(0.695 * h)
    ss = 3
    im = Image.new("RGB", (w * ss, h * ss), "#112637")
    d = ImageDraw.Draw(im, "RGBA")

    def px(x, y):
        return round(ss * (w * 0.5 + x * scale)), round(ss * (y0 - y * scale))

    for i in range(-21, 22):
        color = "#25455A" if i % 5 == 0 else "#19354A"
        d.line([px(i, -9), px(i, 16)], fill=color, width=ss)
        d.line([px(-21, i), px(21, i)], fill=color, width=ss)
    radius = cut.ball_mm
    x = np.linspace(-21.0, 21.0, 480)
    y = cut.mesh_mm + radius - np.sqrt(radius**2 - x**2)
    line = [px(a, b) for a, b in zip(x, y, strict=True)]
    d.polygon([(0, 0), (ss * w, 0), *reversed(line)], fill=(210, 92, 27, 157))
    d.line(line, fill=AMBER, width=ss * 3)
    x, y = cut.cap_mm
    r = cut.radius_mm
    d.ellipse(
        [px(x - r, y + r), px(x + r, y - r)],
        fill=(59, 157, 213, 63),
        outline=BLUE,
        width=ss * 3,
    )
    for a, b in cut.segments:
        d.line([px(*a), px(*b)], fill=PALE, width=3 * ss)
    shade = MINT if cut.mesh_mm > 0.0 else RED
    d.line([px(0, 0), px(0, cut.mesh_mm)], fill=shade, width=ss * 3)
    for y in (0, cut.mesh_mm):
        d.line([px(-0.39, y), px(0.39, y)], fill=shade, width=ss * 3)
    d.line([px(-19.0, -5.0), px(-14.0, -5.0)], fill=PALE, width=ss * 3)
    im = im.resize(PANE, Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(im)
    text(d, (27, 36), "篮球", 25, AMBER)
    text(d, (w - 25, 36), f"{cut.mesh_mm:+.3f} mm", 29, PALE, "mono", "rm")
    text(d, (163, y0 + 110), "5 mm", 20, PALE, "mono")
    text(d, (w - 28, h - 35), "小指碰撞体", 23, BLUE, anchor="rm")
    return im


def plot(draw, x, forces, t):
    # Draw each sampled force as a column. A single substep should not
    # be interpolated into a longer contact.
    lo, hi = START_VIEW, STOP_VIEW
    view = forces[lo:hi]
    width = 815 / len(view)
    base = 921
    for p in (0, 80, 160):
        y = base - round(p * 0.70)
        draw.line((x + 80, y, x + 896, y), fill=SLATE, width=2)
        text(draw, (x + 58, y), str(p), 18, SOFT, "mono", "rm")
    for k, f in enumerate(view):
        a = x + 80 + round(width * k)
        b = x + 80 + round(width * (k + 1)) - 3
        if f > 0:
            draw.rectangle(
                (a, base - max(2, round(f * 0.7)), b, base),
                fill=AMBER if f > 40 else BLUE,
            )
        if k == t - lo:
            draw.rectangle((a - 1, base - 119, b + 1, base + 4), outline=PALE, width=2)
    for p, xx, anchor in ((lo, x + 80, "lm"), (hi - 1, x + 896, "rm")):
        text(draw, (xx, 950), f"{ms(p):.0f} ms", 19, SOFT, "mono", anchor)
    text(draw, (x + 470, 950), "左手总法向力  /  N", 20, SOFT, anchor="mm")


class Film:
    def __init__(self, view, clip, rows):
        self.clip = clip
        self.view = view
        self.rows = rows
        p = clip.target
        angle = float(np.degrees(np.arctan2(p[1], p[0])))
        spot = Spot("guide", float(np.linalg.norm(p)), angle, angle)
        self.motion = SimpleNamespace(
            states=np.asarray([[place(q, spot) for q in row] for row in clip.poses])
        )
        little = Region(view.model, "left", "little")
        self.sections = {}
        for j in range(len(clip.poses)):
            for t in range(START_VIEW, STOP_VIEW):
                view.data.qpos[:] = self.motion.states[j, t]
                mj.mj_fwdPosition(view.model, view.data)
                s = section(view.model, view.data, little)
                np.testing.assert_allclose(
                    s.gap_mm, clip.gap[j, t], rtol=0.0, atol=1.0e-7
                )
                if clip.little[j, t] > 1.0e-6 and s.mesh_mm > 1.0e-4:
                    raise ArithmeticError(
                        "Guide load without a visible little finger contact"
                    )
                self.sections[j, t] = s

    def photo(self, j, t, angle=6.91):
        # One camera transform for all versions of the same motor tick.
        ref = self.sections[0, t]
        a = angle * np.pi / 8
        gaze = ref.axis * np.cos(a) + np.cross(ref.normal, ref.axis) * np.sin(a)
        target = ref.point + 0.003 * ref.normal - 0.006 * ref.axis
        yaw, pitch = np.rad2deg([np.arctan2(gaze[1], gaze[0]), np.arcsin(gaze[2])])
        return Image.fromarray(
            self.view.frame(
                self.motion, t, [j], camera=(yaw, pitch, 0.167, target), draw_net=False
            )
        )

    def comparison(self, image, draw, f):
        t = f.tick
        hand = f.mode == "guide"
        title = "卸力后，小指会再碰到球吗" if hand else "左小指、碰撞体与球面"
        header(
            draw,
            "01    左手慢放" if hand else "03    同步剖面",
            title,
            f"同一训练球   ·   电机时钟  {ms(t):.0f} ms",
        )
        for x, j, label in zip(
            COLUMNS, (0, f.version), ("修正前", "左臂撤离训练后"), strict=True
        ):
            c = self.sections[j, t]
            force = self.clip.little[j, t]
            text(draw, (x, 158), label, 30)
            text(
                draw,
                (x + 896, 158),
                f"左小指尖    {force:.2f} N",
                28,
                RED if force > 40.0 else PALE,
                anchor="rm",
            )
            image.paste(self.photo(j, t) if hand else cutaway(c), (x, 202))
            number(
                draw,
                (x, 737),
                "指面间隙",
                f"{c.mesh_mm:+.3f} mm",
                MINT if c.mesh_mm >= 0 else AMBER,
                delta=128,
            )
            if hand:
                right = self.clip.right[j, t, REGIONS.index("index")]
                number(
                    draw,
                    (x + 490, 737),
                    "右食指",
                    f"{right:5.2f} N",
                    RED if right > 40.0 else PALE,
                    delta=120,
                )
            else:
                number(
                    draw,
                    (x + 446, 737),
                    "碰撞体间隙",
                    f"{c.gap_mm:+.3f} mm",
                    BLUE,
                    delta=162,
                )
            plot(draw, x, self.clip.left[j], t)
        if hand:
            off, impact = events(self.clip.left[0], self.clip.gap[0])
            footer(
                draw,
                "保持起手、目标和右臂指令一致，只改左臂撤离轨迹。",
                f"{ms(off):.0f} ms 左手卸力     ·     {ms(impact):.0f} ms 原动作回碰",
            )
        else:
            footer(
                draw,
                "白线为实际手模截面，蓝圈为碰撞体，橙线为球面。",
                "正值为分离，负值为几何重叠。",
            )

    def training(self, image, draw, f):
        j, t = f.version, f.tick
        row = self.rows[j]
        header(
            draw,
            "02    APG 训练",
            "逐轮复测左手回碰",
            f"第 {j:02d} 轮   /   {len(self.rows) - 1:02d}     ·     {row['entries']} 球",
        )
        x, y = COLUMNS
        text(draw, (x, 158), "同一球的回碰峰值帧或最近帧", 28)
        text(draw, (x + 896, 158), f"{ms(t):.0f} ms", 28, SOFT, "mono", "rm")
        text(draw, (y, 158), "该帧小指剖面", 28)
        force = self.clip.little[j, t]
        text(
            draw,
            (y + 896, 158),
            f"左小指尖    {force:.2f} N",
            28,
            AMBER if force > 0 else MINT,
            anchor="rm",
        )
        image.paste(self.photo(j, t, 12.48), (x, 202))
        image.paste(cutaway(self.sections[j, t]), (y, 202))
        value(
            draw,
            x,
            "整组出现回碰的球数",
            f"{row['returns']} / {row['entries']}",
            MINT if row["returns"] == 0 else AMBER,
        )
        value(
            draw,
            y,
            "整组回碰峰值",
            f"{row['peak_n']:.2f} N",
            RED if row["peak_n"] > 40 else MINT,
        )
        graph(draw, x, [r["returns"] for r in self.rows], j, MINT, steps=True)
        graph(draw, y, [r["peak_n"] for r in self.rows], j, AMBER, steps=True)
        footer(
            draw,
            "每轮都重新仿真。左手完全卸力后再次承力，记为回碰。",
            f"整组最高驱动需求   {100 * row['max_demand']:.1f}%",
        )

    def frame(self, f):
        canvas = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(canvas)
        if f.mode == "fit":
            self.training(canvas, draw, f)
        else:
            self.comparison(canvas, draw, f)
        return canvas


def render(teacher, samples, folder, output, *, g1=None):
    clip, rows = history.history(teacher, samples, folder)
    frames = list(schedule(clip))
    first = 0
    timeline = []
    for f in frames:
        timeline.append(
            dict(
                first=first,
                count=f.repeat,
                mode=f.mode,
                version=f.version,
                tick=f.tick + START,
            )
        )
        first += f.repeat
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    trace = output / "trace.npz"
    with closing(camera(g1, clip.radius)) as view:
        film = Film(view, clip, rows)
        window = slice(START_VIEW, STOP_VIEW)
        mesh = np.array(
            [
                [film.sections[j, t].mesh_mm for t in range(START_VIEW, STOP_VIEW)]
                for j in range(len(rows))
            ]
        )
        np.savez_compressed(
            trace,
            mesh_mm=mesh,
            collider_mm=clip.gap[:, window],
            left_n=clip.left[:, window],
            little_n=clip.little[:, window],
            right_n=clip.right[:, window],
            demand=clip.demand[:, window],
            qpos=film.motion.states[:, window],
        )

        def sequence():
            for f in frames:
                picture = film.frame(f)
                for _ in range(f.repeat):
                    yield picture

        encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", sequence(), SIZE)
    off, impact = events(clip.left[0], clip.gap[0])
    report = dict(
        kind="g1-guide-learning",
        source_sha256=file_sha256(Path(folder) / "run.json"),
        samples_sha256=file_sha256(Path(samples) / "launch.npz"),
        dt=DT,
        fps=FPS,
        frames=first,
        timeline=timeline,
        start=START + START_VIEW,
        stop=START + STOP_VIEW,
        focus_tick=impact + START,
        unload_tick=off + START,
        history=rows,
        sample=clip.key,
        delay=clip.delay,
        target_m=clip.target.tolist(),
        radius_m=clip.radius,
        right_regions=list(REGIONS),
        trace_sha256=file_sha256(trace),
        video_sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "samples", "folder", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    report = render(**vars(parser.parse_args()))
    print(report["frames"], report["video_sha256"])
