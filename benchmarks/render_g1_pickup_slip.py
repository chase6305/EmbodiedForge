"""Compare the same G1 finger before and after training on a fixed 150 ms span."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from g1_pickup_slip import PATH, SPEED, WEIGHTED, load, visible_gaps
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, NAMES, SIZE
from render_g1_rise_progress import Fingers, trend
from render_g1_wrist_clearance import PHOTO

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.motion import rotation
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

TITLES = {
    "initial": "初值滑程最长的一球",
    "train": "逐轮训练",
    "final": "末轮滑程最长的一球",
    "change": "其余球中改善最少的一球",
}


def title_for(kind, clip):
    if kind == "change" and clip.change_mm > 0:
        return "其余球中滑程增加最多的一球"
    return TITLES[kind]


def schedule(clips, last):
    """Hold the native peak even between two consecutive display frames."""
    for key, clip in clips.items():
        end = clip.speed.shape[1] - 1
        indices = set(range(0, end, max(1, clip.factor // 2)))
        for t in sorted(indices | {clip.peak, end}):
            hold = 1
            if t == 0:
                hold += 34
            if t == clip.peak:
                hold += 60
            if t == end:
                hold += 68
            yield key, last, t, hold
        if key == "initial":
            for j in range(1, last + 1):
                yield "train", j, clip.peak, 30 if j < last else 61


def summary(report):
    a, b = report["history"][1], report["history"][-1]
    rows = []
    for name, key, stat, unit, digits in (
        ("最长带载滑程", PATH, "max", "mm", 2),
        ("每球最长滑程的第 95 百分位", PATH, "p95", "mm", 2),
        ("每球最长滑程的均值", PATH, "mean", "mm", 2),
        ("瞬时滑速峰值", SPEED, "max", "mm/s", 1),
        ("按载荷加权的滑速均值", WEIGHTED, "mean", "mm/s", 1),
        ("固定时段的最弱指力", "early_span_floor_n", "min", "N", 3),
        ("腕壳最小间隙", "early_min_guard_mm", "min", "mm", 3),
    ):
        rows.append((name, unit, digits, *(r["metrics"][key][stat] for r in (a, b))))
    return rows


def movie_info(folder, measured, report, clips):
    frames, chapters = 0, []
    for key, j, tick, hold in schedule(clips, len(report["history"]) - 1):
        if not chapters or key != chapters[-1]["kind"] or hold > 1:
            if key == "train":
                title = f"第 {j - 1} 轮" if j > 1 else "训练开始"
            elif tick == clips[key].peak:
                title = ("初值" if key == "initial" else "末轮") + "滑速峰值"
            elif tick == 0:
                title = title_for(key, clips[key])
            else:
                title = "第一球滑程" if key == "initial" else "第二球滑程"
            chapters.append(
                dict(
                    kind=key,
                    update=j - 1,
                    tick=tick,
                    frame=frames,
                    hold=hold,
                    title=title,
                )
            )
        frames += hold
    chapters.append(dict(kind="summary", frame=frames, hold=198, title="全部起手复测"))
    return dict(
        kind="g1-early-slip-film",
        fps=FPS,
        frames=frames + chapters[-1]["hold"],
        chapters=chapters,
        shots=report["shots"],
        progress_sha256=file_sha256(measured / "run.json"),
        update_sha256=file_sha256(folder / "updates/run.json"),
        teacher_policy_sha256=report["teacher_policy_sha256"],
        court_sha256=report["court_sha256"],
        probes={
            key: dict(
                label=c.label,
                side=c.side,
                digit=c.digit,
                peak=c.peak,
                start=c.start,
                substeps=c.factor,
                max_error_m_s=c.error,
                force_n=c.force[1:].tolist(),
                loaded_speed_mm_s=c.speed[1:].tolist(),
                path_mm=c.path[1:].tolist(),
            )
            for key, c in clips.items()
        },
    )


def sliding_review(clips, *, g1=None):
    """Synchronize the browser table with the native pose in each unique frame."""
    mesh = {key: visible_gaps(c, g1) for key, c in clips.items()}
    groups = {}
    frame = 0
    last = len(clips["initial"].force) - 1
    for kind, j, t, hold in schedule(clips, last):
        key = "initial" if kind == "train" else kind
        clip = clips[key]
        if kind not in groups:
            groups[kind] = dict(
                kind=kind,
                label=clip.label,
                finger=("右手" if clip.side else "左手") + NAMES[clip.digit],
                step_ms=1000 * DT / clip.factor,
                rows=[],
            )
        group = groups[kind]
        if t == clip.peak and j == last:
            group["focus"] = len(group["rows"])
        readings = []
        for index in (1, j):
            force = clip.force[index, t]
            gap = mesh[key][index, t]
            readings.append(
                [
                    round(float(force), 6),
                    round(float(gap), 6) if np.isfinite(gap) else None,
                    round(float(clip.gap_mm[index, t]), 6),
                    round(float(clip.speed[index, t]), 3)
                    if force > THRESHOLD_N
                    else None,
                    round(float(clip.path[index, t]), 6),
                ]
            )
        group["rows"].append(
            dict(
                frame=frame,
                ms=(clip.start + t) * group["step_ms"],
                update=j - 1,
                readings=readings,
            )
        )
        frame += hold
        group["end"] = frame
    return list(groups.values())


def detail(camera, j, t):
    clip = camera.clip
    image = camera.show(j, t, distance=0.310)
    dr = ImageDraw.Draw(image)
    point = camera.points[j, t, clip.digit]
    x, y = camera.view.project(point)
    color = COLORS[clip.digit]
    dr.ellipse((x - 20, y - 20, x + 20, y + 20), outline=INK, width=6)
    dr.ellipse((x - 19, y - 19, x + 19, y + 19), outline=color, width=3)
    if clip.force[j, t] > THRESHOLD_N:
        v = clip.velocity[j, t].copy()
        v[:2] = rotation(camera.spot.yaw) @ v[:2]
        stop = camera.view.project(point + 0.30 * v)
        vec = np.array(stop) - [x, y]
        norm = np.linalg.norm(vec)
        if norm > 32:
            direction = vec / norm
            base = np.array(stop) - direction * 14
            tip = direction[::-1] * [9, -9]
            start = np.array([x, y]) + 21 * direction
            for shade, width in ((INK, 9), (PALE, 4)):
                dr.line([tuple(start), stop], fill=shade, width=width)
                dr.line(
                    [tuple(base + tip), stop, tuple(base - tip)],
                    fill=shade,
                    width=width,
                    joint="curve",
                )
    return image


def speed_graph(dr, x, c, j, t, tint):
    left, right, top, bottom = x + 15, x + PHOTO[0] - 16, 818, 957
    cap = 25 * np.ceil(max(1, c.speed[1:].max()) / 25)
    xs = np.linspace(left, right, c.speed.shape[1])
    dr.rectangle((left, top, right, bottom), fill="#0d2031")
    for k in range(1, 4):
        y = top + (bottom - top) * k / 4
        dr.line((left, y, right, y), fill=SLATE, width=1)
    ys = bottom - (bottom - top) * c.speed[j] / cap
    points = list(zip(xs, ys, strict=True))
    dr.line(points, fill="#466077", width=4)
    if t:
        dr.line(points[: t + 1], fill=tint, width=5)
    a, b = xs[t], ys[t]
    dr.line((a, top, a, bottom), fill=PALE, width=2)
    dr.ellipse((a - 7, b - 7, a + 7, b + 7), fill=tint, outline=INK, width=2)
    text(dr, (left, 783), "带载滑速", 23, SOFT)
    text(dr, (right, 783), f"0 – {cap:.0f} mm/s", 23, SOFT, "mono", "rm")
    for i, anchor in ((0, "lm"), (-1, "rm")):
        ms = 1000 * DT * (c.start + i % len(xs)) / c.factor
        text(dr, (xs[i], 990), f"{ms:g} ms", 20, SOFT, "mono", anchor)


def draw_frame(report, camera, event):
    kind, j, t, hold = event
    c = camera.clip
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (40, 54), title_for(kind, c), 41)
    title = ("右手" if c.side else "左手") + NAMES[c.digit]
    text(
        dr,
        (635, 57),
        f"{c.label}    ·    {title}    ·    固定 150 ms",
        29,
        COLORS[c.digit],
    )
    ms = (t + c.start) * DT * 1000 / c.factor
    text(dr, (1876, 55), f"{ms:g} ms", 39, PALE, "mono", "rm")
    for x, i, label, color in (
        (40, 1, "训练初值", AMBER),
        (980, j, f"第 {j - 1} 轮" if j > 1 else "训练开始", MINT),
    ):
        text(dr, (x, 126), label, 30, color)
        loaded = c.force[i, t] > THRESHOLD_N
        text(
            dr,
            (x + 600, 127),
            "承力" if loaded else "未承力",
            23,
            SOFT if loaded else RED,
        )
        text(dr, (x + 900, 127), f"{c.force[i, t]:.3f} N", 30, color, "mono", "rm")
        image.paste(detail(camera, i, t), (x, 166))
        text(dr, (x + 5, 705), "瞬时滑速", 25, SOFT)
        value = f"{c.speed[i, t]:.1f} mm/s" if loaded else "—"
        text(dr, (x + 397, 703), value, 33, PALE, "mono", "rm")
        text(dr, (x + 466, 705), "累计滑程", 25, SOFT)
        text(dr, (x + 891, 703), f"{c.path[i, t]:.2f} mm", 39, color, "mono", "rm")
        if kind != "train":
            speed_graph(dr, x, c, i, t, color)
    if kind == "train":
        rows = report["history"][1:]
        for k, (key, name, unit, stat) in enumerate(
            (
                (PATH, "最长滑程", "mm", "max"),
                (SPEED, "滑速峰值", "mm/s", "max"),
                (WEIGHTED, "加权均速", "mm/s", "mean"),
                ("early_span_floor_n", "最弱指力", "N", "min"),
            )
        ):
            values = [r["metrics"][key][stat] for r in rows]
            trend(
                dr,
                40 + 470 * k,
                name,
                unit,
                values,
                j - 1,
                MINT,
                digits=3 if unit == "N" else 2,
                warm_start=True,
            )
        note = f"上方同一球定格在初值滑速峰值处。下方汇总全部 {report['shots']} 个训练条件。"
    else:
        note = "双圈标出同一指垫。白箭头是球皮相对指垫的切向速度投影。指力超过 0.1 牛时累计滑程，曲线显示带载滑速。"
    text(dr, (40, 1040), note, 25, SOFT)
    return image


def card(report):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (80, 91), "接球时的指垫滑动", 51)
    text(
        dr,
        (1830, 91),
        f"{report['shots']} 次起手    ·    500 Hz 控制",
        31,
        MINT,
        "cn",
        "rm",
    )
    for x, name, anchor in (
        (98, "固定 150 毫秒复测", "lm"),
        (1205, "训练初值", "rm"),
        (1800, "末轮", "rm"),
    ):
        text(dr, (x, 220), name, 33, SOFT, "cn", anchor)
    for k, (name, unit, digits, before, after) in enumerate(summary(report)):
        y = 305 + 92 * k
        dr.rectangle(
            (80, y - 42, 1836, y + 42), fill="#0d2031" if k % 2 == 0 else "#0a1a29"
        )
        text(dr, (110, y), name, 32)
        for x, value, color in ((1205, before, AMBER), (1800, after, MINT)):
            text(dr, (x, y), f"{value:.{digits}f} {unit}", 35, color, "mono", "rm")
    text(
        dr,
        (90, 980),
        "每球固定初值选定的支撑区间，分别积分六根指垫的带载滑速，取该球最长滑程。腕壳间隙覆盖起手阶段。",
        26,
        SOFT,
    )
    return image


def render(initial, folder, measured, output, *, g1=None, preview=False):
    report, clips = load(initial, folder, measured)
    info = movie_info(folder, measured, report, clips)
    output.mkdir(exist_ok=False, parents=True)
    last = len(report["history"]) - 1

    def images():
        for key, c in clips.items():
            with closing(
                View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    inscribed=True,
                    middle_capsule=True,
                    ball_radius=c.radius,
                )
            ) as view:
                camera = Fingers(view, c, side=c.side)
                for event in schedule(clips, last):
                    kind, j, t, hold = event
                    if key != ("initial" if kind == "train" else kind):
                        continue
                    if preview and (hold == 1 or j not in (1, last)):
                        continue
                    img = draw_frame(report, camera, event)
                    if kind == "initial" and t == c.peak:
                        img.save(output / "poster.jpg", quality=96)
                    if preview:
                        img.save(output / f"{kind}-{j}-{t}.jpg", quality=95)
                    else:
                        for _ in range(hold):
                            yield img
        img = card(report)
        img.save(output / "comparison.png")
        if not preview:
            for _ in range(info["chapters"][-1]["hold"]):
                yield img

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if movie_info(folder, measured, report, clips) != info:
        raise ValueError("Pickup changed while recording the training comparison")
    write_json(
        output / "run.json",
        dict(**info, video_sha256=file_sha256(output / "replay.mp4")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("initial", "folder", "measured", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
