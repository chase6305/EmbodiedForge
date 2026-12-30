"""A synchronized training film of the right index and middle fingers.

The side view and the cross-section are evaluated at the same incoming pose.
The opening comparison follows motor time. The middle sequence holds the
motor tick fixed and advances only the saved APG parameters. No interpolation.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import g1_hold_history as history
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, Surface, outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import HandFit, contact_name, nearest_cap
from embodiedforge.basketball.motion import SPOTS, place
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
PANE = (896, 476)
FPS = 50
COLUMNS = (48, 976)


@dataclass(frozen=True)
class Frame:
    mode: str
    version: int
    tick: int
    repeat: int


def schedule(rows, tick):
    last = len(rows) - 1
    end = history.STOP - history.BEGIN
    for t in range(end):
        yield Frame("compare", last, t, 65 if t == tick else 3)
    for i, row in enumerate(rows):
        # Each of the first 25 steps. Thereafter only stage endpoints.
        repeat = 17 if row["stage"] == 1 else 26
        boundary = i == last or (rows[i + 1]["stage"] != 1 and row["stage"] == 1)
        yield Frame("weights", i, tick, 76 if boundary else 54 if i == 0 else repeat)
    for t in range(end):
        yield Frame("cut", last, t, 88 if t == tick else 3)


def header(draw, section_name, title, aside):
    draw.rectangle((48, 39, 55, 86), fill=MINT)
    text(draw, (76, 61), section_name, 29, MINT)
    text(draw, (415, 60), title, 40)
    text(draw, (1872, 64), aside, 26, SOFT, anchor="rm")
    draw.line((48, 113, 1872, 113), fill=SLATE, width=2)


def timeline(draw, x, loads, t):
    for h, label in enumerate(("食指", "中指")):
        y = 843 + h * 45
        text(draw, (x, y), label, 22, SOFT)
        vals = loads[:, h]
        col = x + 76
        ticks = np.linspace(col, x + 895, len(vals) + 1)
        for i, val in enumerate(vals):
            color = MINT if val > THRESHOLD_N else "#6b3c3f"
            draw.rectangle(
                (round(ticks[i]), y - 10, round(ticks[i + 1]) - 2, y + 10), fill=color
            )
    a = (ticks[t] + ticks[t + 1]) / 2
    draw.line((a, 821, a, 910), fill=PALE, width=3)
    for k, i in ((0, 0), (len(vals) - 1, len(vals))):
        ms = (history.BEGIN + k) * DT * 1000
        text(
            draw, (ticks[i], 940), f"{ms:.0f} ms", 19, SOFT, "mono", "rm" if k else "lm"
        )


def number(draw, point, label, value, color, *, delta=154):
    x, y = point
    text(draw, (x, y), label, 25, SOFT)
    text(draw, (x + delta, y), value, 30, color, "mono")


def comparison(canvas, draw, film, f):
    t = f.tick
    raw = f.mode == "compare"
    title = "同一时刻的右手" if raw else "沿右食指接触法线剖开"
    header(
        draw,
        "01    抬球慢放" if raw else "03    复查接触",
        title,
        f"训练样本   ·   电机时钟  {film.time(t):.0f} ms",
    )
    for x, j, label in zip(
        COLUMNS, (0, f.version), ("训练前", "抬球训练后"), strict=True
    ):
        r = film.rows[j]
        weights = film.clip.pair()[j, history.SPAN]
        a, b = weights[t]
        text(draw, (x, 161), label, 31)
        text(
            draw,
            (x + 896, 161),
            f"双指共同承力    {r['selected_pair_ms']:.0f} / {film.window:.0f} ms",
            26,
            MINT,
            anchor="rm",
        )
        if raw:
            image = film.photo(j, t)
        else:
            image = film.slice(j, t)
        canvas.paste(image, (x, 203))
        gap = film.sections[j, t].gap
        number(
            draw,
            (x, 732),
            "指面间隙",
            f"{gap:+.3f} mm",
            AMBER if gap > 0 else BLUE,
            delta=128,
        )
        number(
            draw,
            (x + 375, 732),
            "食指",
            f"{a:5.2f} N",
            MINT if a > THRESHOLD_N else RED,
            delta=79,
        )
        number(
            draw,
            (x + 651, 732),
            "中指",
            f"{b:5.2f} N",
            MINT if b > THRESHOLD_N else RED,
            delta=79,
        )
        timeline(draw, x, weights, t)
    draw.line((48, 977, 1872, 977), fill=SLATE, width=2)
    text(draw, (48, 1026), "绿色表示指尖法向力超过 0.10 N，暗红表示未超过。", 25, SOFT)
    text(
        draw,
        (1872, 1026),
        "正间隙表示离球，负间隙表示仿真表面重叠。"
        if raw
        else "白线为可见指面，蓝色为碰撞体，橙色为篮球。",
        25,
        PALE,
        anchor="rm",
    )


def curve(draw, rows, j):
    labels = [r["weak"] for r in rows]
    xx = np.linspace(48, 1872, len(rows))
    yy = 935 - 114 * np.asarray(labels) / rows[0]["shots"]
    draw.line((48, 935, 1872, 935), fill=SLATE, width=2)
    points = list(zip(xx, yy, strict=True))
    draw.line(points, fill="#3a5060", width=4)
    if j:
        draw.line(points[: j + 1], fill=MINT, width=4)
    for i, r in enumerate(rows):
        if r["stage"] > 1:
            draw.line((xx[i], 946, xx[i], 951), width=2, fill=SOFT)
    x, y = points[j]
    draw.line((x, 812, x, 952), width=2, fill=SOFT)
    draw.ellipse((x - 8, y - 8, x + 8, y + 8), fill=PALE)


def learning(canvas, draw, film, f):
    j, t = f.version, f.tick
    r = film.rows[j]
    first = r["stage"] == 1
    status = (
        f"第 1 阶段   /   APG 第 {r['step']:02d} 步"
        if first
        else f"第 {r['stage']} 阶段   /   阶段末权重"
    )
    header(draw, "02    权重回放", status, f"固定同一球   ·   {film.time(t):.0f} ms")
    cut = film.sections[j, t]
    a, b = film.clip.pair()[j, t]
    for x, label, value in (
        (COLUMNS[0], "右食指", f"可见指面   {cut.gap:+.3f} mm"),
        (COLUMNS[1], "同帧截面", f"碰撞体   {cut.collider_gap:+.3f} mm"),
    ):
        text(draw, (x, 161), label, 31)
        text(draw, (x + 896, 161), value, 28, PALE, anchor="rm")
    canvas.paste(film.photo(j, t), (48, 203))
    canvas.paste(film.slice(j, t), (976, 203))
    number(
        draw, (48, 733), "食指法向力", f"{a:5.2f} N", MINT if a > THRESHOLD_N else RED
    )
    number(
        draw, (492, 733), "中指法向力", f"{b:5.2f} N", MINT if b > THRESHOLD_N else RED
    )
    number(
        draw,
        (976, 733),
        "双指承力不足",
        f"{r['weak']:2d} / {r['shots']}",
        AMBER if r["weak"] else MINT,
        delta=185,
    )
    number(
        draw,
        (1410, 733),
        "平均共同承力",
        f"{r['mean_pair_ms']:5.1f} ms",
        MINT,
        delta=199,
    )
    curve(draw, film.rows, j)
    draw.line((48, 977, 1872, 977), fill=SLATE, width=2)
    text(
        draw,
        (48, 1026),
        f"在 {film.window:g} 毫秒内出现双指承力中断的球数，越少越好。",
        24,
        SOFT,
    )
    note = (
        "每个点对应一次保存的更新。"
        if first
        else "后续阶段只取末次权重，在原有起手上复测。"
    )
    text(draw, (1872, 1026), note, 24, PALE, anchor="rm")


class Film:
    def __init__(self, view, clip, rows):
        self.view, self.clip, self.rows = view, clip, rows
        self.window = 1000 * DT * (history.STOP - history.BEGIN)
        self.sections = {}
        self.spot = SPOTS[5]
        self.motion = SimpleNamespace(
            states=np.array([[place(x, self.spot) for x in row] for row in clip.poses])
        )
        self.hand = Surface(view.model, "right")
        self.tip = view.model.geom(contact_name("right", "index")).id
        self.middle = view.model.geom(contact_name("right", "middle")).id
        self.centers = {}

    def time(self, t):
        return (history.BEGIN + t) * DT * 1000

    def locate(self, j, t):
        if (j, t) in self.sections:
            return
        model, d = self.view.model, self.view.data
        d.qpos[:] = self.motion.states[j, t]
        mj.mj_fwdPosition(model, d)
        cut = section(model, d, self.hand, self.tip, ball_radius=self.clip.radius)
        np.testing.assert_allclose(
            cut.collider_gap, self.clip.gap_mm[j, t, 1, 0], rtol=0, atol=2.0e-8
        )
        self.sections[j, t] = cut
        ball = d.geom_xpos[model.geom("ball").id]
        a = nearest_cap(model, d, self.tip, ball)
        b = nearest_cap(model, d, self.middle, ball)
        self.centers[j, t] = (a, b, ball.copy())

    def photo(self, j, t):
        # Look along a tangent to the sphere, from above the right thumb.
        # Its centre line goes through the index capsule in both views.
        a, b, ball = self.centers[j, t]
        normal = ball - a
        normal /= np.linalg.norm(normal)
        side = a - b
        side -= normal * (side @ normal)
        side /= np.linalg.norm(side)
        out = -np.cross(normal, side)
        yaw = np.rad2deg(np.arctan2(out[1], out[0]))
        pitch = np.rad2deg(np.arcsin(out[2]))
        camera = (yaw, pitch, 0.176, a)
        return Image.fromarray(
            self.view.frame(self.motion, t, [j], camera=camera, draw_net=False)
        )

    def slice(self, j, t):
        return outline(self.sections[j, t], 42, 0.40, size=PANE)

    def draw(self, f):
        canvas = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(canvas)
        self.locate(f.version, f.tick)
        if f.mode == "weights":
            learning(canvas, draw, self, f)
        else:
            self.locate(0, f.tick)
            comparison(canvas, draw, self, f)
        return canvas

    def measure(self):
        records = []
        for (j, t), cut in sorted(self.sections.items()):
            force = self.clip.pair()[j, t]
            records.append(
                dict(
                    index=j,
                    tick=history.BEGIN + t,
                    ms=self.time(t),
                    gap_mm=cut.gap,
                    collider_mm=cut.collider_gap,
                    index_n=float(force[0]),
                    middle_n=float(force[1]),
                )
            )
        return records


def camera(g1, radius):
    return View(
        g1, *PANE, form="adaptive", distal_capsules=HandFit.RUBBER, ball_radius=radius
    )


def render(initial, folder, output, *, g1=None):
    clip, rows = history.history(initial, folder)
    focus = int(clip.index_mm()[0].argmax())
    frames = list(schedule(rows, focus))
    output.mkdir(parents=True, exist_ok=False)
    plan = []
    index = 0
    for f in frames:
        plan.append(
            dict(
                first=index,
                count=f.repeat,
                mode=f.mode,
                version=f.version,
                tick=f.tick + history.BEGIN,
            )
        )
        index += f.repeat
    with closing(camera(g1, clip.radius)) as view:
        movie = Film(view, clip, rows)

        def sequence():
            for f in frames:
                still = movie.draw(f)
                for _ in range(f.repeat):
                    yield still

        encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", sequence(), SIZE)
        samples = movie.measure()
    report = dict(
        key=clip.key,
        radius=clip.radius,
        delay=clip.delay,
        initial_widest_tick=history.BEGIN + focus,
        history=rows,
        timeline=plan,
        fps=FPS,
        frames=index,
        samples=samples,
        video_sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    args = parser.parse_args()
    result = render(args.initial, args.history, args.output, g1=args.g1)
    print(result["video_sha256"], result["frames"])
