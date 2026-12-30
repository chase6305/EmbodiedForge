"""Render the G1 learning curve and synchronized trajectories from saved weights."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from record_g1_training import load

from embodiedforge.basketball.film import _font
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

WIDTH, HEIGHT = 1920, 1080
CELL_W, CELL_H = 356, 224
FPS = 50
STRIDE = round(1 / (FPS * DT))
NATIVE = STEPS // STRIDE
HOLD = 25
MINT = "#5df1ca"
AMBER = "#ffbc63"
RED = "#ff827d"
INK = "#07131f"
PALE = "#eff7ff"
SOFT = "#a8bfd1"
SLATE = "#193042"
STAGES = {
    "initial": "初始动作",
    "adaptive-aim": "瞄准训练",
    "adaptive-feedback": "持球反馈",
    "adaptive-robust": "接触梯度精调",
    "drive-aim": "远投弧线训练",
    "drive-feedback": "驱动变化训练",
    "drive-robust": "带阻尼梯度精调",
    "adaptive-stance": "出手后双脚支撑",
    "drive-stance": "腿部反馈训练",
    "drive-near-stance": "近投支撑训练",
    "adaptive-reach": "食指接近球面",
    "adaptive-load": "双指分担推力",
    "drive-release": "均衡出手受力",
    "drive-wrist": "右腕力矩余量",
    "drive-arm-effort": "双臂出力与落脚",
    "finger-share": "双指受力反馈",
    "finger-transition": "举球转推球",
    "finger-reach": "远近投发力调整",
    "finger-support": "指尖与脚底受力",
    "finger-balance": "双指持续推球",
    "finger-spacing": "远投撤手与瞄准",
    "finger-ease": "平缓卸力",
    "finger-taper": "辅助手卸力",
    "finger-entry": "调整入筐角度",
    "drive-residual": "校准过圈偏差",
    "drive-guide": "左手撤离训练",
}
SELECT = (0, 1, 2, 3, 4, 8, 21, 22, 26)


def text(draw, xy, string, size=24, color=PALE, style="cn", anchor="lm"):
    draw.text(xy, string, fill=color, font=_font(size, style), anchor=anchor)


def result(shot):
    if not shot["motion_valid"]:
        return "违规", RED
    if shot["swish"]:
        return "空心", MINT
    if shot["made"]:
        return "命中", AMBER
    return "未中", RED


def camera(spot):
    return (90 + 0.6 * spot.angle, -7.5, 6.88, [*(spot.origin * 0.45), 1.825])


# Each close-up uses the identical solver tick at all 16 locations.
# 50 fps playback, one frame per 10 ticks at real speed, or two at 0.2x.
def precision_timeline(*, every_tick=False):
    # Keep the 500 Hz solver samples around release. In a 50 fps movie
    # this is tenfold slow motion, including the final loaded step.
    stride = 1 if every_tick else 2
    yield from range(0, 190, 10)
    yield from range(190, 250, stride)
    yield from [250] * 24
    yield from range(250 + stride, 271, stride)
    yield from range(280, STEPS, 10)
    yield from [STEPS - 10] * 40


def hand_camera(record, i, tick):
    path = record.states[i, :, 36:39]
    pos = path[tick].copy()
    release = round(record.shots[i]["release_s"] / DT)
    if tick > release:
        pos += 0.4 * (path[release] - pos)
    pos[2] -= 0.066
    return SPOTS[i].angle + 36, -6, 0.73, pos


def hand_label(draw, x, y, loads):
    left = x + 8
    top = y + CELL_H - 39
    draw.rounded_rectangle(
        (left, top, x + CELL_W - 8, top + 33), 7, fill=(4, 15, 26, 225)
    )
    for j, (digit, cn, tint) in enumerate(
        (("middle", "中指", AMBER), ("index", "食指", MINT))
    ):
        offset = left + 12 + 168 * j
        value = loads[REGIONS.index(digit)]
        text(draw, (offset, top + 16), cn, 19, tint)
        text(draw, (offset + 129, top + 17), f"{value:.1f} N", 20, tint, "mono", "rm")


def precision_panel(draw, entries, index, tick, *, every_tick=False):
    """Use one linear mm axis for all mean radial errors, including misses."""
    entry = entries[index]
    values = [10 * e["summary"]["mean_radial_cm"] for e in entries]
    x = 1536
    text(draw, (x, 266), "16 球平均过圈偏差", 24, SOFT)
    text(draw, (x, 340), f"{values[index]:.2f}", 76, MINT, "bold")
    text(draw, (1861, 350), "mm", 32, MINT, "mono", "rm")
    row = entry["summary"]
    for j, (label, s) in enumerate(
        [
            ("最大偏差", f"{10 * row['max_radial_cm']:.2f} mm"),
            ("合格空心", f"{row['valid_swishes']} / 16"),
            ("右手单指峰值", f"{entry['digits']['right_peak_digit_n']['max']:.2f} N"),
        ]
    ):
        y = 435 + j * 54
        text(draw, (x, y), label, 23, SOFT)
        text(draw, (1862, y), s, 26, PALE, "mono", "rm")
    draw.line((x, 585, 1862, 585), fill="#274253", width=2)
    text(draw, (x, 630), "历次快照的平均偏差", 24, SOFT)
    text(draw, (1862, 630), "mm", 20, SOFT, "mono", "rm")
    x0, y0, w, h = 1574, 690, 286, 174
    top = max(4, 4 * int(np.ceil(max(values) / 4)))

    def point(i, v):
        return round(x0 + w * i / (len(entries) - 1)), round(y0 + h * (1 - v / top))

    for v in range(0, top + 1, top // 4):
        _, y = point(0, v)
        draw.line((x0, y, x0 + w, y), fill="#294355", width=1)
        text(draw, (x0 - 10, y), str(v), 17, SOFT, "mono", "rm")
    points = [point(i, v) for i, v in enumerate(values)]
    draw.line(points, fill="#405d72", width=3)
    if index:
        draw.line(points[: index + 1], fill=MINT, width=4)
    a, b = points[index]
    draw.ellipse((a - 7, b - 7, a + 7, b + 7), fill=INK, outline=MINT, width=4)
    for k in (0, (len(entries) - 1) // 2, len(entries) - 1):
        text(draw, (points[k][0], y0 + h + 26), str(k), 17, SOFT, "mono", "mm")
    text(draw, (x, 947), "球心到篮圈中心的水平距离", 21, SOFT)
    text(draw, (x, 984), "数值越小，落点越靠近中心", 20, SOFT)
    text(draw, (30, 1052), f"仿真  {round(tick * 1000 * DT):04} ms", 20, PALE)
    if 190 <= tick <= 270:
        speed = "0.1×" if every_tick else "0.2×"
        note = "出手定格" if tick == 250 else f"出手慢放    {speed}"
        legend = "右手中指与食指的瞬时法向力    /    500 Hz 仿真"
    else:
        note = "过圈结果" if tick >= 820 else "原速播放"
        legend = "各格独立仿真    /    右侧汇总本轮全部 16 球"
    text(draw, (270, 1052), note, 20, MINT)
    text(draw, (1890, 1052), legend, 20, SOFT, anchor="rm")


def grid(view, record, tick, *, precision=False):
    image = Image.new("RGB", (4 * CELL_W + 30, 4 * CELL_H + 30), INK)
    for i, spot in enumerate(SPOTS):
        close = precision and 190 <= tick <= 270
        lens = hand_camera(record, i, tick) if close else camera(spot)
        frame = view.frame(record, tick, [i], camera=lens, traces=not close)
        image.paste(
            Image.fromarray(frame), ((i % 4) * (CELL_W + 10), (i // 4) * (CELL_H + 10))
        )
    return image


def label_cells(canvas, record, tick, *, precision=False):
    draw = ImageDraw.Draw(canvas, "RGBA")
    for i, (shot, spot) in enumerate(zip(record.shots, SPOTS, strict=True)):
        x = 28 + (i % 4) * (CELL_W + 10)
        y = 98 + (i // 4) * (CELL_H + 10)
        draw.rounded_rectangle(
            (x + 7, y + 7, x + 129, y + 39), radius=6, fill=(4, 15, 26, 219)
        )
        text(draw, (x + 15, y + 23), f"{i + 1:02}", 18, SOFT, "mono")
        text(draw, (x + 51, y + 23), f"{spot.distance:.2f} m", 18, PALE, "mono")
        if precision and 190 <= tick <= 270:
            hand_label(draw, x, y, record.hand_region_loads_n[i, tick, 1])
        if tick >= 820:
            title, color = result(shot)
            if precision:
                draw.rounded_rectangle(
                    (x + 8, y + CELL_H - 48, x + 147, y + CELL_H - 10),
                    7,
                    fill=(4, 15, 26, 225),
                )
                text(
                    draw,
                    (x + 138, y + CELL_H - 29),
                    f"{10 * shot['radial_cm']:.2f} mm",
                    21,
                    PALE,
                    "mono",
                    "rm",
                )
            draw.rectangle(
                (x, y + CELL_H - 4, x + CELL_W - 1, y + CELL_H - 1), fill=color
            )
            draw.rounded_rectangle(
                (x + CELL_W - 75, y + CELL_H - 48, x + CELL_W - 10, y + CELL_H - 13),
                radius=7,
                fill=(5, 13, 19, 241),
            )
            text(
                draw, (x + CELL_W - 43, y + CELL_H - 32), title, 21, color, anchor="mm"
            )


def chart(draw, entries, index):
    x0, y0, w, h = 1574, 723, 286, 154
    values = [float(e["summary"]["mean_free_radial_cm"]) for e in entries]
    # Logarithmic axis makes sub-centimetre changes legible after the initial fit.
    top = max(100, 10 ** int(np.ceil(np.log10(max(values)))))
    bottom = min(0.1, 10 ** int(np.floor(np.log10(max(min(values), 1e-6)))))

    def pos(i, v):
        return round(x0 + i * w / (len(entries) - 1)), round(
            y0 + h * np.log(top / max(v, bottom)) / np.log(top / bottom)
        )

    for v in (100, 10, 1, 0.1):
        _, y = pos(0, v)
        draw.line((x0, y, x0 + w, y), fill="#264255", width=1)
        text(draw, (x0 - 9, y), str(v), 16, SOFT, "mono", "rm")
    for i in (0, (len(entries) - 1) // 2, len(entries) - 1):
        x = pos(i, 1)[0]
        text(draw, (x, y0 + h + 24), str(i), 17, SOFT, "mono", "mm")
    pts = [pos(i, v) for i, v in enumerate(values[: index + 1])]
    if len(pts) > 1:
        draw.line(pts, fill=MINT, width=4, joint="curve")
    for a, b in pts[:-1]:
        draw.ellipse((a - 2, b - 2, a + 2, b + 2), fill=PALE)
    a, b = pts[-1]
    draw.ellipse((a - 8, b - 8, a + 8, b + 8), fill=INK, outline=MINT, width=4)


def panel(canvas, entries, index, tick, *, precision=False, every_tick=False):
    draw = ImageDraw.Draw(canvas)
    entry = entries[index]
    row = entry["summary"]
    text(draw, (28, 46), "G1 投篮训练", 40)
    text(draw, (300, 49), "16 个独立球场  /  同一份策略", 25, SOFT)
    text(draw, (1482, 47), "EMBODIEDFORGE    /    APG", 24, MINT, "mono", "rm")
    draw.rounded_rectangle((1506, 24, 1892, 1024), radius=18, fill="#0f2131")
    x = 1536
    text(draw, (x, 68), "权重快照", 23, SOFT)
    text(
        draw, (1862, 68), f"{index:02} / {len(entries) - 1:02}", 28, MINT, "mono", "rm"
    )
    draw.rounded_rectangle((x, 105, 1862, 114), 4, fill="#233d50")
    if index:
        draw.rounded_rectangle(
            (x, 105, x + round(326 * index / (len(entries) - 1)), 114), 4, fill=MINT
        )
    text(draw, (x, 167), STAGES[entry["stage"]], 36)
    draw.line((x, 216, 1862, 216), fill="#274253", width=2)
    if precision:
        return precision_panel(draw, entries, index, tick, every_tick=every_tick)
    text(draw, (x, 266), "合规空心", 25, SOFT)
    text(draw, (x, 350), str(row["valid_swishes"]), 98, MINT, "bold")
    text(draw, (1860, 368), "/ 16", 41, SOFT, "mono", "rm")
    for j, (key, label, color) in enumerate(
        (
            ("made", "总进球", PALE),
            ("rim_contacts", "碰筐", AMBER),
            ("board_contacts", "碰板", AMBER),
        )
    ):
        y = 443 + 50 * j
        text(draw, (x, y), label, 24, SOFT)
        text(draw, (1862, y), str(row[key]), 27, color, "mono", "rm")
    draw.line((x, 585, 1862, 585), fill="#274253", width=2)
    text(draw, (x, 625), "平均偏心距", 24, SOFT)
    text(draw, (x, 670), f"{row['mean_free_radial_cm']:.2f} cm", 34, PALE, "mono")
    chart(draw, entries, index)
    text(draw, (x, 954), "从出手状态外推至篮圈高度", 21, SOFT)
    text(draw, (x, 988), "纵轴采用对数刻度", 20, SOFT)
    text(draw, (30, 1052), "单次回放", 19, SOFT)
    text(draw, (132, 1053), f"{tick * DT:.3f} s", 19, PALE, "mono")
    draw.rounded_rectangle((257, 1050, 985, 1055), radius=2, fill=SLATE)
    draw.rounded_rectangle(
        (257, 1050, 257 + round(728 * tick / STEPS), 1055), radius=2, fill=PALE
    )
    text(
        draw,
        (1890, 1052),
        "每格独立计算篮球和球网运动    ·    右侧为该轮完整回放统计",
        20,
        SOFT,
        anchor="rm",
    )


def frame(image, record, entries, index, tick, *, precision=False, every_tick=False):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), INK)
    canvas.paste(image, (28, 98))
    label_cells(canvas, record, tick, precision=precision)
    panel(canvas, entries, index, tick, precision=precision, every_tick=every_tick)
    return canvas


def render(
    history,
    output,
    *,
    g1=None,
    indices=SELECT,
    preview=False,
    precision_run=None,
    every_tick=False,
):
    data = json.loads((history / "progress.json").read_bytes())
    entries = data["snapshots"]
    if (
        len(entries) < 2
        or not indices
        or sorted(set(indices)) != list(indices)
        or indices[0] < 0
        or indices[-1] >= len(entries)
    ):
        raise ValueError("Choose distinct increasing checkpoint indices")
    precision = precision_run is not None
    if every_tick and not precision:
        raise ValueError("Use --every-tick with a calibrated precision run")
    if precision:
        run = precision_run / "run.json"
        if (
            file_sha256(run) != data["training_sha256"]
            or "inscribed_radii_mm" not in json.loads(run.read_bytes())["contract"]
        ):
            raise ValueError(
                "Training history must match the calibrated fingertip court"
            )
        if any(any(s["radial_cm"] is None for s in e["shots"]) for e in entries):
            raise ValueError("A precision comparison needs every hoop crossing")
    timeline = (
        tuple(precision_timeline(every_tick=every_tick))
        if precision
        else (*range(0, STEPS, STRIDE), *([STEPS - STRIDE] * HOLD))
    )
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(history / "progress.json", output / "progress.json")
    chapters = []
    with closing(
        View(g1, CELL_W, CELL_H, form="adaptive", broadcast=True, inscribed=precision)
    ) as view:

        def paint(record, i, k):
            base = grid(view, record, k, precision=precision)
            return frame(
                base, record, entries, i, k, precision=precision, every_tick=every_tick
            )

        if preview:
            for i in (indices[0], indices[-1]):
                record = load(history, i)
                for k in (0, 250, 910) if precision else (0, 502, 742):
                    paint(record, i, k).save(output / f"{i}-{k}.jpg", quality=95)
            return

        def frames():
            for n, i in enumerate(indices):
                record = load(history, i)
                entry = entries[i]
                start = n * len(timeline)
                chapters.append(
                    dict(
                        index=i,
                        stage=entry["stage"],
                        start_frame=start,
                        sha256=entry["checkpoint_sha256"],
                    )
                )
                print("Checkpoint", i, flush=True)
                previous = None
                for k in timeline:
                    if k != previous:
                        image = paint(record, i, k)
                        if k == (250 if precision else 510) and i == indices[-1]:
                            image.save(output / "poster.jpg", quality=96)
                        previous = k
                    yield image

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (WIDTH, HEIGHT))
    write_json(
        output / "run.json",
        dict(
            kind="g1-training-replay",
            fps=FPS,
            frames=len(indices) * len(timeline),
            **(
                dict(physics_ticks=timeline)
                if precision
                else dict(stride=STRIDE, hold_frames=HOLD)
            ),
            chapters=chapters,
            progress_sha256=file_sha256(history / "progress.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--indices", type=int, nargs="+", default=SELECT)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--precision-run",
        type=Path,
        help="Calibrated training directory for finger force and crossing measurements",
    )
    parser.add_argument(
        "--every-tick",
        action="store_true",
        help="Show every 2 ms step during the release close-up",
    )
    render(**vars(parser.parse_args()))
