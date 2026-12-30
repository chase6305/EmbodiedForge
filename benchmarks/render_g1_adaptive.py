"""Synchronized physical replay of the paired low-friction G1 trial."""

import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from embodiedforge.basketball.film import CYAN, GOLD, INK, MUTED, WHITE, _font
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, MULTI_FINGER
from embodiedforge.basketball.view import View
from embodiedforge.runtime.hashing import file_sha256

WARNING = "#ff725f"
WIDTH, HEIGHT = 960, 704
FPS = 50
TOP = 102


def _timeline(info, data):
    # Every time below is an integer MuJoCo state. The two views stop at
    # the same tick, even when contact status differs between the throws.
    gaps = info["cupped"]["left"]["breaks_ms"]
    peak = int(data["cupped_guards"][:, 0].argmax())
    pause = round(gaps[0][0] / (1000 * DT)) if gaps else 210
    for k in range(pause):
        yield k, "双手托球与上举", False, False
    for _ in range(65):
        yield pause, "左手接触检查", True, False
    for k in range(pause + 1, max(pause + 1, peak)):
        for _ in range(3):
            yield k, "左手接触检查", False, False
    if peak > pause:
        for _ in range(110):
            yield peak, "腕壳碰撞检查", True, False
    for k in range(max(pause, peak) + 1, 280):
        for _ in range(3):
            yield k, "离手过程", False, False
    for k in range(0, 800, 5):
        yield k, "同一站位的投篮结果", False, True
    for _ in range(52):
        yield 795, "同一站位的投篮结果", True, True


def _frame(info, data, views, records, k, title, frozen, wide):
    canvas = Image.new("RGB", (1920, 1080), INK)
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=26, color=WHITE, anchor="lm", style="cn"):
        draw.text((x, y), text, fill=color, anchor=anchor, font=_font(size, style))

    label(42, 50, title, 36)
    label(
        956,
        49,
        f"G1    /    {info['distance_m']:.2f} m    /    {info['mass_kg'] * 1000:.0f} g    /    μ = {info['friction']:.2f}",
        27,
        MUTED,
        "mm",
        "mono",
    )
    label(1635, 50, "定格" if frozen else "同步", 23, MUTED, "rm")
    label(1874, 52, f"{round(k * 1000 * DT):4d} ms", 36, WHITE, "rm", "mono")
    for j, form in enumerate(MULTI_FINGER):
        view, rec = views[j], records[j]
        row = rec.shots[0]
        x = WIDTH * j
        col = (GOLD, CYAN)[j]
        if wide:
            camera = (88, -6, 6.86, [-info["distance_m"] / 2, 0.0, 1.78])
        else:
            center = rec.states[0, k, 36:39].copy()
            f = np.clip((k - 90) / 114, 0, 1)
            f = f * f * (3 - 2 * f)
            dist = 1.02 - 0.31 * f + max(0, k - 245) * 0.007
            center[2] -= 0.075 - 0.031 * f
            camera = (180 + 114 * f, -9 + 10 * f, dist, center)
        frame = view.frame(rec, k, [0], camera=camera)
        canvas.paste(Image.fromarray(frame), (x, TOP))
        draw.rectangle((x, TOP - 5, x + WIDTH - 1, TOP - 1), fill=col)
        draw.rounded_rectangle(
            (x + 32, TOP + 24, x + 376, TOP + 85), radius=13, fill=INK
        )
        label(
            x + 52,
            TOP + 54,
            ("上一版    ·    早期球位反馈", "新版    ·    关节角反馈")[j],
            25,
            col,
        )
        if wide:
            status = (
                "有效空心"
                if row["motion_valid"] and row["swish"]
                else ("进球" if row["made"] else "未进球")
            )
            lead = row["hands"]["guide_lead_ms"]
            label(x + 46, 883, status, 43, col)
            label(
                x + 910,
                878,
                "动作合格"
                if row["motion_valid"]
                else "出现身体碰撞"
                if row["unexpected_body_contact"]
                else "动作未通过",
                31,
                WHITE if row["motion_valid"] else WARNING,
                "rm",
            )
            label(x + 46, 951, f"左手提前 {lead:.0f} 毫秒离球", 26, MUTED)
            label(
                x + 910,
                951,
                f"腕壳受力峰值  {row['hands']['left']['guard_peak_n']:.2f} N",
                26,
                MUTED,
                "rm",
            )
            continue
        loads = data[form + "_forces"][k]
        # Each marker is the normal-force-weighted centre of one active
        # region. It stays visible through the otherwise opaque basketball.
        for hand, digit in np.argwhere(loads >= 0.1):
            px, py = view.project(data[form + "_centers"][k, hand, digit])
            if not (12 <= px < WIDTH - 12 and 12 <= py < HEIGHT - 12):
                continue
            px += x
            py += TOP
            tint = (GOLD, CYAN)[hand]
            draw.ellipse(
                (px - 11, py - 11, px + 11, py + 11), fill=INK, outline=WHITE, width=2
            )
            draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=tint)
        force = data[form + "_guards"][k, 0]
        if force > 1e-6:
            px, py = view.project(data[form + "_locations"][k, 0])
            px += x
            py += TOP
            draw.ellipse((px - 23, py - 23, px + 23, py + 23), outline=WARNING, width=5)
            draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=WHITE)
            draw.line(
                [(px - 20, py + 14), (px - 82, py + 78), (px - 245, py + 78)],
                fill=WARNING,
                width=4,
            )
            draw.rounded_rectangle(
                (px - 259, py + 20, px - 86, py + 76), radius=10, fill=INK
            )
            label(px - 172, py + 47, "腕壳碰球", 26, WARNING, "mm")
        columns = (
            ("左手承力", loads[0].sum()),
            ("左腕壳受力", force),
            ("右手承力", loads[1].sum()),
        )
        for a, (key, value) in enumerate(columns):
            middle = x + 160 + 320 * a
            tint = (
                WARNING if a == 1 and value > 1e-6 else WHITE if value > 1e-6 else MUTED
            )
            label(middle, 854, key, 25, MUTED, "mm")
            label(middle, 912, f"{value:.2f} N", 38, tint, "mm", "mono")
            if a == 1:
                note = f"间隙 {data[form + '_gaps_mm'][k, 0]:+.2f} mm"
            else:
                fingers = np.flatnonzero(loads[a // 2, :-1] >= 0.1)
                note = f"{len(fingers)} 指受力"
                if len(fingers) == 1:
                    note += (
                        "  ·  " + ("中指", "食指", "无名指", "小指", "拇指")[fingers[0]]
                    )
            label(middle, 965, note, 22, col, "mm")
    draw.line((959, TOP, 959, 988), fill="#426077", width=2)
    draw.line((42, 999, 1878, 999), fill="#38566c", width=2)
    caption = (
        "同一初始姿态、碰撞体与篮球，均由关节驱动。画面展示独立仿真回放。"
        if wide
        else "透视受力点以橙色表示左手，青色表示右手，每指至少 0.10 N。红圈表示腕壳碰撞，不计入手部法向力。"
    )
    label(46, 1039, caption, 23, MUTED)
    label(1876, 1039, "MuJoCo   /   500 Hz", 24, MUTED, "rm", "mono")
    return canvas


def render(folder, source=None, *, preview=False):
    info = json.loads((folder / "comparison.json").read_bytes())
    if info["poses_sha256"] != file_sha256(folder / "poses.npz") or info["dt_s"] != DT:
        raise ValueError("Changed or incompatible G1 comparison")
    with np.load(folder / "poses.npz") as file:
        data = dict(file)
    with ExitStack() as stack:
        views, records = [], []
        for form in MULTI_FINGER:
            view = View(source, WIDTH, HEIGHT, form=form, broadcast=True)
            stack.callback(view.close)
            views.append(view)
            records.append(
                Recording(
                    {},
                    [info[form]["metrics"]],
                    data[form + "_states"][None],
                    data[form + "_commands"][None],
                )
            )

        def frames():
            last = None
            for args in _timeline(info, data):
                if args != last:
                    frame = _frame(info, data, views, records, *args)
                if args[2] and args != last and not args[-1]:
                    frame.save(folder / f"hold-{2 * args[0]}ms.jpg", quality=96)
                last = args
                yield frame

        if preview:
            for k, title in (
                (0, "双手托球与上举"),
                (236, "腕壳碰撞检查"),
                (500, "同一站位的投篮结果"),
            ):
                _frame(info, data, views, records, k, title, True, k >= 300).resize(
                    (960, 540)
                ).save(folder / f"sample-{k}.jpg", quality=94)
        else:
            encode_frames(folder, FPS, shutil.which("ffmpeg"), frames(), (1920, 1080))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    render(args.folder, args.g1, preview=args.preview)
