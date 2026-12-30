"""Make the palm gap visible in a synchronized APG pickup replay.

All poses and loads are from new MuJoCo rollouts with the saved parameters.
The section follows a nearest surface point and the ball centre. Both axes
use the same mm scale. No collision geometry is drawn in the mesh view.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import g1_palm_history as history
import mujoco as mj
import numpy as np
from audit_g1_grasp_clearance import Region
from g1_palm_geometry import REGIONS
from PIL import Image, ImageDraw
from render_g1_fingertip_fit import plane_segments
from render_g1_hold_history import COLUMNS, FPS, PANE, SIZE, Frame, camera, header
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.grip_history import WRIST
from embodiedforge.basketball.motion import SPOTS, place
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FOCUS = 80
BLUE = "#83caff"
GRAY = "#547081"
LABELS = ("左手", "右手")
NAMES = ("掌面", "拇指")


def at(t):
    return (WRIST.start + t) * DT * 1000


def unit(v):
    norm = np.linalg.norm(v)
    if not np.isfinite(norm) or norm < 1e-9:
        raise ValueError("Degenerate section plane")
    return v / norm


@dataclass(frozen=True)
class Cut:
    gap: float
    segments: np.ndarray
    witness: np.ndarray
    tangent: np.ndarray
    normal: np.ndarray


def section(model, data, region):
    """Measured in the wrist frame, then returned in mm in the cutting plane."""
    body = model.body(region.side + "_wrist_yaw_link").id
    origin = data.xpos[body]
    rot = data.xmat[body].reshape(3, 3)
    c = (data.geom_xpos[model.geom("ball").id] - origin) @ rot
    dist, p = region.nearest(c[None])
    point = p[0]
    normal = unit(c - point)
    axis = np.array([1.0, 0.0, 0.0])
    tangent = unit(axis - normal * (axis @ normal))
    basis = np.stack((tangent, normal, np.cross(tangent, normal)), axis=1)
    lines = plane_segments(
        region.surface.triangles,
        (point - region.offset) @ region.rotation,
        region.rotation.T @ basis,
    )
    # Directly test the segment distance. A closest point on a vertex or
    # edge does not necessarily straddle x=0 on a pair of different faces.
    a = lines[:, 0]
    v = lines[:, 1] - a
    along = -np.sum(a * v, axis=1) / np.maximum(1e-18, np.sum(v * v, axis=1))
    near = a + np.clip(along, 0, 1)[:, None] * v
    if len(lines) == 0 or np.linalg.norm(near, axis=1).min() > 2e-5:
        raise ValueError("The palm section missed the nearest triangle")
    gap = 1000 * (dist[0] - model.geom("ball").size[0])
    return Cut(float(gap), lines, origin + rot @ point, rot @ tangent, rot @ normal)


def draw_cut(cut):
    """Actual ball arc, clipped rubber triangles and a metric grid."""
    w, h = PANE
    scale = 31
    ss = 2
    y0 = round(0.74 * h)
    image = Image.new("RGB", (w * ss, h * ss), "#112637")
    draw = ImageDraw.Draw(image, "RGBA")

    def px(x, y):
        return round(ss * (w / 2 + scale * x)), round(ss * (y0 - scale * y))

    for i in range(-15, 16):
        color = "#234257" if i % 5 == 0 else "#193549"
        draw.line((px(i, -5), px(i, 13)), fill=color, width=ss)
        draw.line((px(-15, i), px(15, i)), fill=color, width=ss)
    r = BALL_RADIUS * 1000
    x = np.linspace(-15.0, 15.0, 180)
    y = cut.gap + r - np.sqrt(r * r - x * x)
    arc = [px(i, j) for i, j in zip(x, y, strict=True)]
    draw.polygon([(0, 0), (ss * w, 0), *reversed(arc)], fill=(209, 93, 25, 141))
    draw.line(arc, fill=AMBER, width=3 * ss)
    for a, b in cut.segments:
        draw.line((px(*a), px(*b)), fill=PALE, width=3 * ss)
    draw.line((px(0, 0), px(0, cut.gap)), fill=MINT, width=3 * ss)
    for y in (0, cut.gap):
        draw.line((px(-0.4, y), px(0.4, y)), fill=MINT, width=3 * ss)
    draw.line(
        ((w - 178) * ss, 35 * ss, (w - 178 + scale * 2) * ss, 35 * ss),
        fill=PALE,
        width=ss * 3,
    )
    image = image.resize(PANE, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    text(draw, (w - 105, 35), "2 mm", 20, PALE, "mono")
    text(draw, (24, 35), "球面", 23, AMBER)
    text(draw, (w // 2, h - 32), "手部网格", 22, PALE, anchor="mm")
    text(
        draw,
        (w // 2 + 26, y0 - cut.gap * scale * 0.5),
        f"{cut.gap:.2f} mm",
        28,
        MINT,
        "mono",
    )
    return image


class Film:
    def __init__(self, view, clip, rows):
        self.view, self.clip, self.rows = view, clip, rows
        self.motion = SimpleNamespace(
            states=np.array([[place(x, SPOTS[5]) for x in row] for row in clip.poses])
        )
        self.regions = [
            [Region(view.model, side, k) for k in REGIONS] for side in SIDES
        ]
        self.cuts = {}

    def cut(self, j, t, side=1, region=0):
        key = j, t, side, region
        if key not in self.cuts:
            m, d = self.view.model, self.view.data
            d.qpos[:] = self.motion.states[j, t]
            mj.mj_fwdPosition(m, d)
            cut = section(m, d, self.regions[side][region])
            np.testing.assert_allclose(
                cut.gap, self.clip.distances[key], rtol=0, atol=2e-7
            )
            self.cuts[key] = cut
        return self.cuts[key]

    def photo(self, j, t, side=1):
        c = self.cut(j, t, side)
        angle = (6.83 if side else 9.18) * np.pi / 8
        right = c.tangent
        up = np.cross(c.normal, right)
        gaze = right * np.cos(angle) + up * np.sin(angle)
        target = c.witness + 0.015 * c.normal + 0.029 * right
        yaw, pitch = np.rad2deg([np.arctan2(gaze[1], gaze[0]), np.arcsin(gaze[2])])
        cam = yaw, pitch, 0.246, target
        return Image.fromarray(
            self.view.frame(self.motion, t, [j], camera=cam, draw_net=False)
        )

    def frame(self, f):
        image = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(image)
        if f.mode == "weights":
            learning(image, draw, self, f)
        elif f.mode == "hands":
            hands(image, draw, self, f)
        else:
            comparison(image, draw, self, f)
        return image


def graph(draw, x, series, index, color, *, bounds=None, steps=False):
    y = 925
    vals = np.asarray(series)
    lo, hi = bounds if bounds is not None else (vals.min(), vals.max())
    points = [
        (
            round(x + 83 + j * 813 / (len(vals) - 1)),
            y - round(116 * (z - lo) / max(hi - lo, 1.0e-6)),
        )
        for j, z in enumerate(vals)
    ]
    a, b = points[index]
    for h, v in ((y, lo), (y - 58, (lo + hi) / 2), (y - 116, hi)):
        text(draw, (x + 64, h), f"{v:.2f}", 18, SOFT, "mono", "rm")
        draw.line((x + 83, h, x + 896, h), fill=SLATE, width=2)
    draw.line(points, fill=GRAY, width=3)
    if index:
        draw.line(points[: index + 1], fill=color, width=4)
    if steps:
        for j, (p, q) in enumerate(points):
            draw.ellipse(
                (p - 4, q - 4, p + 4, q + 4), fill=GRAY if j > index else color
            )
    draw.line((a, y - 125, a, y + 6), fill=SOFT, width=2)
    draw.ellipse((a - 7, b - 7, a + 7, b + 7), fill=PALE)
    for last in (0, 1):
        t = (len(vals) - 1) * last
        label = f"APG  {t:02d}" if steps else f"{at(t):.0f} ms"
        text(
            draw,
            (x + 83 + 813 * last, 954),
            label,
            19,
            SOFT,
            "mono",
            "rm" if last else "lm",
        )


def value(draw, x, caption, value, color):
    text(draw, (x, 742), caption, 25, SOFT)
    text(draw, (x + 896, 742), value, 32, color, "mono", "rm")


def footer(draw, a, b):
    draw.line((48, 983, 1872, 983), fill=SLATE, width=2)
    text(draw, (48, 1028), a, 24, SOFT)
    text(draw, (1872, 1028), b, 24, PALE, anchor="rm")


def comparison(image, draw, film, f):
    t = f.tick
    raw = f.mode == "compare"
    if raw:
        sec, title = "01    起手慢放", "右手怎样托住篮球"
    elif f.mode == "palm":
        sec, title = "03    掌面剖面", "沿右掌到球的最短距离剖开"
    else:
        sec, title = "04    拇指剖面", "沿右拇指到球的最短距离剖开"
    header(draw, sec, title, f"同一训练样本    ·    电机时钟  {at(t):.0f} ms")
    k = int(f.mode == "thumb")
    if raw:
        series = film.clip.speed[:, :, 1].mean(2)
        bounds = (0, max(1.0, series[[0, -1]].max()))
    else:
        series = film.clip.distances[:, :, 1, k]
        bounds = (0, max(1.0, series[[0, -1]].max()))
    for x, j, color in zip(COLUMNS, (0, f.version), (AMBER, MINT), strict=True):
        text(draw, (x, 161), "训练前" if not j else f"APG 第 {j} 步", 31, color)
        if raw:
            minimum = film.clip.loads[j, t, 1].min()
            annotation = f"三指最小法向力   {minimum:.2f} N"
            pane = film.photo(j, t)
            title, unit = "三指平均相对滑速", "mm/s"
        else:
            annotation = "右掌面" if not k else "右拇指"
            pane = draw_cut(film.cut(j, t, 1, k))
            title, unit = f"{NAMES[k]}到球面的距离", "mm"
        text(draw, (x + 896, 161), annotation, 26, PALE, anchor="rm")
        image.paste(pane, (x, 203))
        value(draw, x, title, f"{series[j, t]:.2f} {unit}", color)
        graph(draw, x, series[j], t, color, bounds=bounds)
    if raw:
        footer(
            draw,
            "食指、中指、无名指的受力来自接触传感器。",
            "同一副固定手指，只调整双臂和手腕的指令。",
        )
    else:
        footer(
            draw,
            "横纵同尺度，每格 1 毫米。白线来自原始手部三角网格。",
            "绿色线段是空隙，正值表示这里没有贴球。",
        )


def learning(image, draw, film, f):
    j, t = f.version, f.tick
    rows = film.rows
    header(
        draw,
        "02    权重回放",
        f"APG 第 {j:02d} 步   /   共 {len(rows) - 1} 步",
        f"固定同一训练样本    ·    {at(t):.0f} ms",
    )
    for k, x in enumerate(COLUMNS):
        text(draw, (x, 161), ("右手近景", "右掌最近点剖面")[k], 30)
        text(
            draw,
            (x + 896, 161),
            ("固定电机时刻", "网格间距  1 mm")[k],
            24,
            SOFT,
            anchor="rm",
        )
        image.paste(draw_cut(film.cut(j, t)) if k else film.photo(j, t), (x, 203))
        key, caption, unit, color = (
            ("loaded_slide_mm_s", "六指平均相对滑速", "mm/s", BLUE),
            ("mean_palm", "双手平均掌面间隙", "mm", MINT),
        )[k]
        value(draw, x, caption, f"{rows[j][key]:.2f} {unit}", color)
        graph(draw, x, [row[key] for row in rows], j, color, steps=True)
    footer(
        draw,
        f"上方只看一球，下方曲线汇总 {len(history.PROFILES)} 个训练工况。",
        "每个点都重新运行物理仿真，保留每一步的参数。",
    )


def hands(image, draw, film, f):
    j, t = f.version, f.tick
    header(
        draw,
        "05    双手复查",
        "起手时六个指端各承担多少力",
        f"APG 第 {j} 步    ·    电机时钟  {at(t):.0f} ms",
    )
    for side, x in enumerate(COLUMNS):
        image.paste(film.photo(j, t, side), (x, 203))
        text(draw, (x, 161), LABELS[side], 31)
        a, b = film.clip.distances[j, t, side]
        text(
            draw,
            (x + 896, 161),
            f"掌面  {a:.2f} mm     拇指  {b:.2f} mm",
            26,
            PALE,
            anchor="rm",
        )
        for k, label in enumerate(("食指", "中指", "无名指")):
            y = 744 + 84 * k
            force = film.clip.loads[j, t, side, k]
            color = MINT if force > THRESHOLD_N else RED
            text(draw, (x, y), label, 26)
            draw.rounded_rectangle((x + 132, y - 10, x + 685, y + 10), 9, fill=SLATE)
            length = round(553 * min(1, force / 20))
            if length > 0:
                draw.rounded_rectangle(
                    (x + 132, y - 10, x + 132 + length, y + 10),
                    min(9, length // 2),
                    fill=color,
                )
            text(draw, (x + 896, y), f"{force:.2f} N", 32, color, "mono", "rm")
    footer(
        draw,
        f"绿色代表法向力超过 {THRESHOLD_N:.2f} N。横条满量程为 20 N。",
        "本段只检查起手，不统计投篮命中率。",
    )


def schedule(rows):
    last = len(rows) - 1
    focus = FOCUS - WRIST.start
    for mode in ("compare", "weights", "palm", "thumb", "hands"):
        if mode == "weights":
            for j in range(last + 1):
                count = 76 if j == last else 57 if not j else 20
                yield Frame(mode, j, focus, count)
        else:
            for t in range(WRIST.steps):
                yield Frame(mode, last, t, 71 if t == focus else 3)


def render(initial, folder, output, *, g1=None):
    clip, source = history.history(initial, folder, g1=g1)
    rows = source["history"]
    if not np.all(clip.loads > THRESHOLD_N):
        raise ValueError("Unloaded tips in the selected pickup")
    frames = list(schedule(rows))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    trace = output / "trace.npz"
    np.savez_compressed(trace, **asdict(clip))
    timeline = []
    i = 0
    for f in frames:
        timeline.append(
            dict(
                first=i,
                count=f.repeat,
                mode=f.mode,
                version=f.version,
                tick=f.tick + WRIST.start,
            )
        )
        i += f.repeat
    with closing(camera(g1, BALL_RADIUS)) as v:
        film = Film(v, clip, rows)

        def sequence():
            for f in frames:
                picture = film.frame(f)
                for _ in range(f.repeat):
                    yield picture

        encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", sequence(), SIZE)
    report = dict(
        kind="g1-palm-learning",
        source_sha256=file_sha256(Path(folder) / "run.json"),
        fps=FPS,
        frames=i,
        dt=DT,
        focus_tick=FOCUS,
        hands=list(SIDES),
        regions=list(REGIONS),
        fingers=["index", "middle", "ring"],
        history=rows,
        profile=0,
        delay=0,
        start=WRIST.start,
        stop=WRIST.stop,
        units=dict(
            distances="mm", speed="mm/s", loads="N", guards="mm", demand="ratio"
        ),
        trace_sha256=file_sha256(trace),
        video_sha256=file_sha256(output / "replay.mp4"),
        release_evaluated=False,
        timeline=timeline,
    )
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    report = render(**vars(parser.parse_args()))
    print(report["frames"], report["video_sha256"])
