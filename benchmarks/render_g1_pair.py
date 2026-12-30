"""Replay the right middle fingertip through a measured break in contact.

Every comparison uses identical camera parameters at the same motor tick.
The metric views intersect the real G1 mesh and tilted capsule. Both axes
have the same scale. The training chapter changes only the saved weights.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import g1_pair_history as history
import mujoco as mj
import numpy as np
from audit_g1_grasp_clearance import Region
from g1_pair_section import section
from PIL import Image, ImageDraw
from render_g1_hold_history import COLUMNS, FPS, PANE, SIZE, Frame, camera, header
from render_g1_palm import footer, graph, value
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.grip_history import EARLY_START
from embodiedforge.basketball.motion import Spot, place
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

BLUE = "#62C6FF"
ORANGE = "#FFAE63"
START_VIEW = 22
STOP_VIEW = 51


def ms(t):
    return round((t + EARLY_START) * DT * 1000)


def schedule(rows, focus):
    last = len(rows) - 1
    for t in range(START_VIEW, STOP_VIEW):
        count = 86 if t == focus else 14 if abs(t - focus) <= 6 else 8
        yield Frame("compare", last, t, count)
    for t in range(focus - 7, focus + 6):
        yield Frame("section", last, t, 104 if t == focus else 22)
    for i in range(len(rows)):
        repeat = 94 if i in (0, 1, 2, last) else 27
        yield Frame("weights", i, focus, repeat)


def cutaway(cut):
    """1.12 mm wide section with a uniform 100 micrometre grid."""
    ss = 2
    scale = 800 * ss
    w, h = PANE
    x0, y0 = w * ss // 2, round((h / 2 - 25) * ss)
    image = Image.new("RGB", (w * ss, h * ss), "#091E2F")
    draw = ImageDraw.Draw(image)

    def xy(x, y):
        return (x0 + round(x * scale), y0 - round(y * scale))

    x = np.arange(-1, w * ss + 2)
    mm = (x - x0) / scale
    sphere = cut.ball_mm - np.sqrt(cut.ball_mm**2 - mm**2) + cut.mesh_mm
    upper, _ = cut.outline(mm)
    if not np.isfinite(upper).all():
        raise ValueError("Middle pad left the metric view")

    def curve(samples):
        return list(
            zip(
                x.tolist(),
                (y0 - np.rint(scale * samples)).astype(int).tolist(),
                strict=True,
            )
        )

    rubber = curve(upper)
    ball = curve(sphere)
    draw.polygon(rubber + [(w * ss, h * ss), (0, h * ss)], fill="#153F5A")
    draw.polygon(ball + [(w * ss, 0), (0, 0)], fill="#6A321C")
    if (sphere < upper).any():
        draw.polygon(curve(np.minimum(sphere, upper)) + rubber[::-1], fill="#246C63")
    for i in range(-6, 7):
        xg, yg = xy(i * 0.1, i * 0.1)
        draw.line((xg, 0, xg, h * ss), fill="#37556B", width=ss)
        draw.line((0, yg, w * ss, yg), fill="#37556B", width=ss)
    draw.line(rubber, fill=BLUE, width=3 * ss)
    draw.line(ball, fill=ORANGE, width=3 * ss)
    for a, b in cut.segments:
        draw.line((xy(*a), xy(*b)), fill=PALE, width=3 * ss)
    # The white dot is the actual closest point on a triangle. The blue
    # dot follows the nearest capsule surface and may move sideways.
    for p, color in [((0.0, 0.0), PALE), (cut.witness, BLUE)]:
        a, b = xy(*p)
        r = 5 * ss
        draw.ellipse((a - r, b - r, a + r, b + r), fill=color)
    image = image.resize(PANE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    for index, (label, color) in enumerate(
        (("球面", ORANGE), ("手指表面", PALE), ("碰撞体", BLUE))
    ):
        a = (26, 172, 370)[index]
        draw.line((a, h - 37, a + 27, h - 37), fill=color, width=4)
        text(draw, (a + 39, h - 38), label, 23, color)
    draw.rounded_rectangle(
        (545, h - 49, 572, h - 25), 3, fill="#246C63", outline=MINT, width=2
    )
    text(draw, (585, h - 38), "碰撞重叠区", 23, MINT)
    draw.line((w - 118, h - 34, w - 38, h - 34), fill=PALE, width=3)
    for x in (w - 118, w - 38):
        draw.line((x, h - 40, x, h - 28), fill=PALE, width=2)
    text(draw, (w - 78, h - 66), "0.10 mm", 21, PALE, "mono", "mm")
    return image


def timeline(draw, x, series, t, limit, color):
    """Show the complete physical trace over a fixed motor-time interval."""
    start = x + 72
    end = x + 896
    left, right = limit

    def point(i, v):
        return (
            round(
                start + (i - START_VIEW) * (end - start) / (STOP_VIEW - 1 - START_VIEW)
            ),
            round(925 - (v - left) * 116 / (right - left)),
        )

    for v in np.linspace(left, right, 3):
        _, y = point(t, v)
        text(
            draw,
            (x + 58, y),
            f"{v:.1f}" if right < 10 else f"{v:.0f}",
            19,
            SOFT,
            "mono",
            "rm",
        )
        draw.line((start, y, end, y), fill=SLATE, width=2)
    threshold = THRESHOLD_N if left == 0.0 else 0.0
    _, y = point(t, threshold)
    for a in range(start, end - 8, 15):
        draw.line((a, y, a + 7, y), fill=RED, width=2)
    points = [point(i, series[i]) for i in range(START_VIEW, STOP_VIEW)]
    draw.line(points, fill="#46647D", width=4)
    if t > START_VIEW:
        draw.line(points[: t + 1 - START_VIEW], fill=color, width=4)
    a, b = points[t - START_VIEW]
    draw.line((a, 800, a, 936), fill=SOFT, width=2)
    draw.ellipse((a - 7, b - 7, a + 7, b + 7), fill=PALE)
    for i in [START_VIEW, (STOP_VIEW + START_VIEW - 1) // 2, STOP_VIEW - 1]:
        text(
            draw,
            (point(i, 0)[0], 955),
            f"{ms(i)} ms",
            20,
            SOFT,
            "mono",
            "rm" if i == STOP_VIEW - 1 else "lm" if i == START_VIEW else "mm",
        )


class Film:
    def __init__(self, view, clip, rows):
        self.clip = clip
        self.view = view
        self.rows = rows
        p = clip.target
        angle = float(np.degrees(np.arctan2(p[1], p[0])))
        spot = Spot("pair", float(np.linalg.norm(p)), angle, angle)
        self.motion = SimpleNamespace(
            states=np.array([[place(q, spot) for q in row] for row in clip.qpos])
        )
        region = Region(view.model, "right", "middle")
        self.sections = {}
        self.mesh = np.empty(clip.tips.shape[:2])
        self.gap = clip.gaps[:, :, 1, 1]
        self.load = clip.tips[:, :, 1, 1]
        for j in range(len(rows)):
            for t in range(len(clip.qpos[j])):
                view.data.qpos[:] = self.motion.states[j, t]
                mj.mj_fwdPosition(view.model, view.data)
                cut = section(view.model, view.data, region)
                np.testing.assert_allclose(
                    cut.gap_mm, self.gap[j, t], rtol=0.0, atol=1.0e-7
                )
                if self.load[j, t] > THRESHOLD_N and cut.mesh_mm > 1.0e-5:
                    raise ArithmeticError(
                        "Loaded pad separated from the visible surface"
                    )
                self.sections[j, t] = cut
                self.mesh[j, t] = cut.mesh_mm
        self.focus = int(self.mesh[0].argmax())
        if (
            not START_VIEW + 7 <= self.focus < STOP_VIEW - 5
            or not self.mesh[0, self.focus] > 0.0
        ):
            raise ValueError("No visible middle pad separation in the review window")

    def photo(self, j, t):
        ref = self.sections[0, t]
        a = 6.67 * np.pi / 8.0
        gaze = ref.axis * np.cos(a) + np.cross(ref.normal, ref.axis) * np.sin(a)
        target = ref.point + 0.004 * ref.normal - 0.004 * ref.axis
        yaw, pitch = np.rad2deg([np.arctan2(gaze[1], gaze[0]), np.arcsin(gaze[2])])
        eye = (yaw, pitch, 0.159, target)
        photo = Image.fromarray(
            self.view.frame(self.motion, t, [j], camera=eye, draw_net=False)
        )
        draw = ImageDraw.Draw(photo)
        x, y = self.view.project(self.sections[j, t].point)
        color = RED if self.load[j, t] <= THRESHOLD_N else MINT
        # The ring locates the projected contact. Never enlarge the gap in
        # the perspective view or move either surface in the metric section.
        for i in range(4):
            draw.arc(
                (x - 27, y - 27, x + 27, y + 27),
                i * 90 + 10,
                i * 90 + 80,
                fill=color,
                width=3,
            )
        draw.line(
            (x - 21, y - 21, x - 92, y - 92, x - 177, y - 92), fill=color, width=2
        )
        draw.rounded_rectangle((x - 225, y - 117, x - 100, y - 68), 10, fill=INK)
        text(draw, (x - 163, y - 93), "右手中指", 22, color, anchor="mm")
        return photo

    def comparison(self, image, draw, f):
        t = f.tick
        photo = f.mode == "compare"
        chapter, title = (
            ("01    举球慢放", "右手中指何时失去支撑")
            if photo
            else ("02    接触剖面", "同一时刻，放大指尖和球面")
        )
        header(draw, chapter, title, f"同一投篮    ·    电机时钟  {ms(t)} ms")
        for x, j, color in zip(COLUMNS, (0, f.version), (AMBER, MINT), strict=True):
            text(draw, (x, 161), "训练前" if not j else f"APG 第 {j} 步", 31, color)
            if photo:
                pane = self.photo(j, t)
                note = f"食指承力    {self.clip.tips[j, t, 1, 0]:.2f} N"
                series = self.load
                v = float(series[j, t])
                tint = RED if v <= THRESHOLD_N else color
                caption = "中指法向力"
                label = f"{v:.3f} N"
                units = (
                    0.0,
                    float(np.ceil(series[[0, -1], START_VIEW:STOP_VIEW].max())),
                )
            else:
                pane = cutaway(self.sections[j, t])
                note = f"碰撞体间隙    {self.gap[j, t] * 1000:+.1f} 微米"
                series = self.mesh * 1000.0
                v = float(series[j, t])
                tint = RED if v > 0 else color
                caption = "中指可见表面到球面的间隙"
                label = f"{v:+.1f} µm"
                units = (
                    float(
                        np.floor(series[[0, -1], START_VIEW:STOP_VIEW].min() / 100.0)
                        * 100.0
                    ),
                    100.0,
                )
            text(draw, (x + 896, 161), note, 26, PALE, anchor="rm")
            image.paste(pane, (x, 203))
            value(draw, x, caption, label, tint)
            timeline(draw, x, series[j], t, units, color)
        if photo:
            footer(
                draw,
                "红色虚线为 0.10 N。圆圈标出右手中指的接触位置。",
                "两边手指都固定，只调整双臂和手腕的指令。",
            )
        else:
            footer(
                draw,
                "横纵同尺度，每格 0.10 毫米。正值表示分离，负值表示重叠。",
                "白点和蓝点分别标出两种表面距球最近的位置。",
            )

    def learning(self, image, draw, f):
        j, t = f.version, f.tick
        r = self.rows[j]
        header(
            draw,
            "03    训练过程",
            "固定第 " + str(ms(t)) + " 毫秒，逐步重放权重",
            f"APG   {j:02d}   /   {len(self.rows) - 1:02d}",
        )
        left, right = COLUMNS
        text(draw, (left, 161), "同一投篮的中指剖面", 30, PALE)
        text(
            draw,
            (left + 896, 161),
            f"表面间隙    {self.mesh[j, t] * 1000:+.1f} 微米",
            26,
            MINT if self.mesh[j, t] <= 0.0 else RED,
            anchor="rm",
        )
        image.paste(cutaway(self.sections[j, t]), (left, 203))
        text(draw, (right, 161), "整组困难样本", 30, PALE)
        text(
            draw,
            (right + 896, 161),
            f"{r['entries']} 次训练投篮",
            26,
            SOFT,
            anchor="rm",
        )
        draw.rounded_rectangle((right, 203, right + 896, 679), 18, fill="#0F2536")
        text(draw, (right + 36, 257), "举球期间承力不足的投篮", 26, SOFT)
        text(
            draw,
            (right + 36, 341),
            str(r["weak"]),
            78,
            RED if r["weak"] else MINT,
            "mono",
        )
        text(
            draw,
            (right + 855, 353),
            f"训练前   {self.rows[0]['weak']} 次",
            26,
            SOFT,
            anchor="rm",
        )
        draw.line((right + 36, 410, right + 859, 410), fill="#345069", width=2)
        for line, (key, val) in enumerate(
            (
                ("指尖碰撞体离开球面的投篮", f"{r['separated']} 次"),
                ("单次投篮承力不足总时长峰值", f"{r['max_weak_ms']:.0f} ms"),
                ("电机需求峰值", f"{r['max_demand'] * 100:.2f} %"),
            )
        ):
            y = 463 + 77 * line
            text(draw, (right + 36, y), key, 26, SOFT)
            text(draw, (right + 855, y), val, 29, PALE, anchor="rm")
        load = self.load[j, t]
        value(
            draw,
            left,
            "这一帧的中指法向力",
            f"{load:.3f} N",
            MINT if load > THRESHOLD_N else RED,
        )
        value(
            draw,
            right,
            "所有样本中两指承力的最低值",
            f"{r['min_pair_n']:.3f} N",
            MINT if not r["weak"] else RED,
        )
        for x, series in [
            (left, self.load[:, t]),
            (right, [s["min_pair_n"] for s in self.rows]),
        ]:
            graph(
                draw,
                x,
                series,
                j,
                MINT,
                bounds=(0.0, max(0.26, max(series))),
                steps=True,
            )
        footer(
            draw,
            "每个点都用当步保存的权重重新仿真。",
            "举球区间内，食指或中指法向力不超过 0.10 N 即计为承力不足。",
        )

    def frame(self, f):
        image = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(image)
        if f.mode == "weights":
            self.learning(image, draw, f)
        else:
            self.comparison(image, draw, f)
        return image


def render(teacher, samples, folder, output, *, g1=None):
    clip, rows = history.history(teacher, samples, folder)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    trace = output / "trace.npz"
    with closing(camera(g1, clip.radius)) as view:
        film = Film(view, clip, rows)
        frames = list(schedule(rows, film.focus))
        first = 0
        timeline = []
        for f in frames:
            timeline.append(
                dict(
                    first=first,
                    count=f.repeat,
                    mode=f.mode,
                    version=f.version,
                    tick=f.tick + EARLY_START,
                )
            )
            first += f.repeat
        np.savez_compressed(
            trace,
            mesh_mm=film.mesh,
            collider_mm=film.gap,
            middle_n=film.load,
            index_n=clip.tips[:, :, 1, 0],
            right_speed_mm_s=clip.speed[:, :, 1, :2],
            demand=clip.demand,
            qpos=film.motion.states,
        )

        def sequence():
            for f in frames:
                picture = film.frame(f)
                for _ in range(f.repeat):
                    yield picture

        encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", sequence(), SIZE)
    report = dict(
        kind="g1-finger-pair-learning",
        source_sha256=file_sha256(Path(folder) / "run.json"),
        samples_sha256=file_sha256(Path(samples) / "lift.npz"),
        dt=DT,
        fps=FPS,
        frames=first,
        timeline=timeline,
        start=EARLY_START,
        stop=EARLY_START + len(film.load[0]),
        focus_tick=film.focus + EARLY_START,
        history=rows,
        sample=clip.key,
        delay=clip.lag,
        target_m=clip.target.tolist(),
        radius_m=clip.radius,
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
