"""Film the saved G1 distal updates, actual finger loads and marginal shot.

Each point in a curve is one controller in chronological order. The film
also compares the last calibrated actor with its exported APG correction
at the same native simulation time, without shifting either trajectory.
"""

import argparse
import shutil
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from record_g1_distal_policy import FOCUS, load
from render_g1_near_reach import rim_camera
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_response import camera, recording

from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import _ring_gap
from embodiedforge.basketball.scene import BALL_RADIUS, DISTAL_COURTS, DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = (1920, 1080)
PANE = (906, 510)
LEFT = (40, 974)
BLUE = "#8cbffc"
NAMES = dict(
    source="双臂联训前",
    arm_close="食指接近球面",
    arm_share="减小带载滑动",
    arm_reserve="平衡落点与负载",
    arm_bridge="双指持续承力",
    arm_balance="减少短暂离球",
    arm_fingers="平衡双指推力",
    base="起始策略",
    apg="手指接触 APG",
    aim="瞄准校准",
    refined="二次校准",
    robust="加压校准",
    entry="入射角 APG",
    export="导出 ONNX",
)
LABELS = dict(
    open="双手投篮",
    updates="逐次训练",
    hands="出手慢放",
    rim="过圈慢放",
    close="完整回放",
)
DIGITS = ("index", "middle", "ring", "little")
REGION_KEYS = [REGIONS.index(s) for s in DIGITS]


@dataclass(frozen=True)
class Frame:
    mode: str
    index: int
    tick: int
    stride: int = 1
    count: int = 1
    mark: str = ""


def outcome(row):
    if row["swish"]:
        return "空心", MINT
    if not row["made"]:
        return "未中", RED
    if row["rim_contact"]:
        return "碰圈命中", AMBER
    if row["board_contact"]:
        return "打板命中", AMBER
    return "命中 · 余量不足", AMBER


def rebalanced(updates):
    """A second arm fit starts with the original handoff already installed."""
    return any(v["stage"] == "arm_balance" for v in updates)


def stage_name(stage, *, rebalance):
    if rebalance and stage == "source":
        return "双指调力前"
    return NAMES[stage]


def describe(r, *, rebalance=False):
    stage = r["stage"]
    label = stage_name(stage, rebalance=rebalance)
    if stage in ("source", "base", "export"):
        return label
    unit = "轮" if stage in ("aim", "refined", "robust") else "次更新"
    return f"{label}    第 {r['step']} {unit}"


def schedule(updates, delay, closest):
    """Stride is measured in native steps, count in video frames."""
    rebalance = rebalanced(updates)
    last = len(updates) - 1
    for t in range(0, STEPS, 5):
        yield Frame("open", last, t, 5, 1, "两个固定投篮" if t == 0 else "")
    for i, row in enumerate(updates):
        start = i == 0 or updates[i - 1]["stage"] != row["stage"]
        stop = i == last or updates[i + 1]["stage"] != row["stage"]
        yield Frame(
            "updates",
            i,
            -1,
            0,
            65 if stop else 30,
            stage_name(row["stage"], rebalance=rebalance) if start else "",
        )
    # Include the last completely shared pose, the pressure transfer,
    # then the final rolling contact and the separation.
    first = 160 + delay
    marks = {
        first: "出手前的手指受力",
        194 + delay: "举球",
        **({220 + delay: "双指承力"} if updates[0]["stage"] == "source" else {}),
        228 + delay: "右手推球",
        257 + delay: "指尖拨球",
    }
    for t in range(first, 298 + delay):
        yield Frame(
            "hands",
            last,
            t,
            1,
            56 if t in marks and t != first else 1,
            marks.get(t, ""),
        )
    a, b = sorted(closest)
    if not 130 < a <= b < STEPS - 126:
        raise ValueError("Unexpected closest approach")
    for t in range(a - 120, a - 30, 3):
        yield Frame("rim", last, t, 3, 1, "过圈对照" if t == a - 120 else "")
    for t in range(a - 30, b + 31):
        yield Frame(
            "rim",
            last,
            t,
            1,
            98 if t == closest[0] else 1,
            "左侧最近点" if t == closest[0] else "",
        )
    for t in range(b + 31, b + 126, 2):
        yield Frame("rim", last, t, 2)
    for t in range(0, STEPS, 10):
        yield Frame("close", last, t, 10, 1, "原速重放" if t == 0 else "")
    yield Frame("close", last, STEPS, 10, 92)


def chart(
    draw, x, y, width, height, values, index, low, high, tint, *, stops=(), ticks=True
):
    def pos(i, v):
        return (
            x + round(width * i / (len(values) - 1)),
            y + height - round(height * (v - low) / (high - low)),
        )

    for j in dict.fromkeys((high, 0, low)):
        sy = pos(0, j)[1]
        draw.line((x, sy, x + width, sy), SOFT if j == 0 else SLATE, 1)
        if ticks:
            text(draw, (x - 13, sy), f"{j:g}", 17, SOFT, "mono", "rm")
    for i in stops:
        u = pos(i - 0.5, 0)[0]
        draw.line((u, y, u, y + height), SLATE, 2)
    pts = [pos(i, v) for i, v in enumerate(values)]
    draw.line(pts, fill="#375164", width=3, joint="curve")
    if index > 0:
        draw.line(pts[: index + 1], fill=tint, width=4, joint="curve")
    if ticks:
        for j, (u, v) in enumerate(pts):
            draw.ellipse(
                (u - 3, v - 3, u + 3, v + 3), fill=tint if j <= index else "#527183"
            )
    if index < 0 or index >= len(pts):
        return
    u, v = pts[index]
    draw.line((u, y, u, y + height), PALE, 1)
    draw.ellipse((u - 8, v - 8, u + 8, v + 8), fill=tint, outline=INK, width=2)


def cells(draw, x, items):
    for i, (k, v, tint) in enumerate(items):
        at = x + i * 306
        text(draw, (at, 798), k, 25, SOFT)
        text(draw, (at, 878), v, 38, tint, "mono")


def fingers(draw, x, loads, tick):
    left, right = loads[tick]
    text(
        draw, (x, 736), f"左手 {left.sum():.2f} N    右手 {right.sum():.2f} N", 27, PALE
    )
    text(draw, (x + 905, 736), "右手各指法向力", 23, SOFT, anchor="rm")
    for j, (digit, n) in enumerate(
        zip(("食指", "中指", "无名指", "小指"), right[REGION_KEYS], strict=True)
    ):
        start = x + 234 * j
        tint = MINT if n > 0.1 else SOFT
        text(draw, (start, 808), digit, 25, SOFT)
        text(draw, (start, 866), f"{n:.2f} N", 31, tint, "mono")
        draw.rectangle((start, 916, start + 197, 924), fill=SLATE)
        if n > 0:
            draw.rectangle((start, 916, start + 197 * min(n / 35, 1), 924), fill=tint)


def titlebar(draw, title, detail, aside):
    text(draw, (40, 47), title, 42, PALE)
    draw.line((253, 27, 253, 68), fill=SLATE, width=3)
    text(draw, (285, 50), detail, 31, MINT)
    text(draw, (1879, 49), aside, 24, SOFT, anchor="rm")
    draw.line((40, 92, 1879, 92), fill=SLATE, width=2)


def gap_line(draw, x, gaps, tick, tint, close):
    start = min(close) - 46
    end = max(close) + 46
    # Show the same native interval on each side, enlarged near zero.
    section = gaps[start : end + 1]
    if section.min() < -6:
        raise ValueError("Closest contact outside the plotted range")
    chart(
        draw,
        x + 55,
        799,
        833,
        129,
        np.minimum(section, 18.0),
        tick - start,
        -6,
        18,
        tint,
        ticks=False,
    )
    for t, v in (("18+", 799), ("0", 896), ("−6", 928)):
        text(draw, (x + 41, v), t, 17, SOFT, "mono", "rm")


def hand_camera(record, spot, tick, delay):
    center = record.states[0, tick, 36:39].copy()
    if tick > 254 + delay:
        center = 0.32 * center + 0.68 * record.states[0, 254 + delay, 36:39]
    center[2] -= 0.071
    return spot.angle + 46, -11, 0.72, center


class Film:
    def __init__(self, views, info, pairs, spot, options):
        self.views = views
        self.updates = info["updates"]
        self.case = info["case"]
        self.spots = [SPOTS[FOCUS], spot]
        self.records = [[recording(shot) for shot in pair] for pair in pairs]
        self.handoff = self.updates[0]["stage"] == "source"
        self.rebalance = rebalanced(self.updates)
        self.prior = (
            0
            if self.handoff
            else max(j for j, v in enumerate(self.updates) if v["stage"] == "refined")
        )
        self.stops = [
            i
            for i in range(1, len(self.updates))
            if self.updates[i]["stage"] != self.updates[i - 1]["stage"]
        ]
        self.delay = options["delay"]
        self.radius = options["radius"]
        self.gaps = np.array(
            [
                [
                    1000 * _ring_gap(s.states[:, 36:39], r)
                    for s, r in zip(pair, (BALL_RADIUS, self.radius), strict=True)
                ]
                for pair in pairs
            ]
        )
        self.nearest = self.gaps.argmin(axis=2)
        self.close = [int(self.nearest[i, 1]) for i in (self.prior, -1)]
        self.curves = [
            [10 * r["standard"]["free_radial_cm"] for r in self.updates],
            [r["training"]["clearance_lower_mm"] for r in self.updates],
        ]
        self.plan = list(schedule(self.updates, self.delay, self.close))

    def head(self, draw, f):
        case = self.spots[1]
        note = (
            f"训练样本    {case.distance:.2f} 米    ·    指令延迟 {2 * self.delay} ms"
        )
        if f.mode == "updates":
            detail = describe(self.updates[f.index], rebalance=self.rebalance)
            side = f"保存记录    {f.index + 1:02d}   /   {len(self.updates):02d}"
        else:
            rate = "定格" if f.count > 1 else f"{f.stride * DT * FPS:g}×"
            side = f"{rate}       {2 * f.tick:04d} ms"
            opening = "双臂联训" if self.handoff else "新指尖碰撞体"
            if self.rebalance:
                opening = "双指调力"
            detail = note if f.mode != "open" else f"G1   /   {opening}   /   ONNX"
        titlebar(draw, LABELS[f.mode], detail, side)

    def panel(self, image, draw, f, j):
        update = f.mode == "updates"
        pair = f.mode in ("hands", "rim", "close")
        k = (self.prior if j == 0 else len(self.updates) - 1) if pair else f.index
        col = 1 if pair else j
        record = self.records[k][col]
        tick = int(self.nearest[k, col]) if update else f.tick
        x = LEFT[j]
        spot = self.spots[col]
        row = self.updates[k][("standard", "training")[col]]
        if pair:
            label = (
                "加压校准及 APG 后   /   ONNX"
                if any(v["stage"] == "robust" for v in self.updates)
                else "入射角 APG 后   /   ONNX"
            )
            if self.rebalance:
                name = ("双臂联训后", "双指调力及校准后   /   ONNX")[j]
            elif self.handoff:
                name = ("双臂联训前", "双臂联训及校准后   /   ONNX")[j]
            else:
                name = ("二次校准后", label)[j]
        elif j:
            name = f"浅入射训练样本    {spot.distance:.2f} 米   ·   {2 * self.delay} ms"
        else:
            name = f"标准右肘位    {spot.distance:.2f} 米"
        text(draw, (x, 136), name, 29, PALE)
        verdict, tint = outcome(row)
        text(draw, (x + 903, 136), verdict, 27, tint, anchor="rm")
        if update or f.mode == "rim":
            cam = rim_camera(spot)
        elif f.mode == "hands":
            cam = hand_camera(record, spot, tick, self.delay)
        else:
            cam = camera(record, spot, tick, "wide")
        rgb = self.views[col].frame(
            record, tick, [0], camera=cam, traces=f.mode in ("open", "close")
        )
        image.paste(Image.fromarray(rgb), (x, 175))
        if f.mode == "hands":
            fingers(draw, x, record.hand_region_loads_n[0], tick)
        elif f.mode == "updates":
            values = self.curves[col]
            low = min(0, 5 * np.floor(min(values) / 5))
            high = max(5, 5 * np.ceil(max(values) / 5))
            label = ("自由飞行预测偏差", "全程过圈余量下界")[col]
            value = values[k]
            text(draw, (x, 735), label, 28, PALE)
            color = (MINT if value > 0 else RED) if col else BLUE
            text(draw, (x + 903, 735), f"{value:.2f} mm", 36, color, "mono", "rm")
            chart(
                draw,
                x + 55,
                799,
                833,
                129,
                values,
                k,
                low,
                high,
                BLUE if col == 0 else AMBER,
                stops=self.stops,
            )
        elif f.mode == "rim":
            gaps = self.gaps[k, col]
            c = gaps[tick]
            text(draw, (x, 735), f"当前间隙  {c:+.2f} mm", 26, PALE)
            lower = row["clearance_lower_mm"]
            text(
                draw,
                (x + 905, 735),
                f"余量下界   {lower:+.2f} mm",
                30,
                MINT if lower > 0 else RED,
                anchor="rm",
            )
            gap_line(draw, x, gaps, tick, AMBER if j == 0 else MINT, self.close)
        else:
            gap = row["clearance_lower_mm"]
            cells(
                draw,
                x,
                (
                    ("预测偏差", f"{10 * row['free_radial_cm']:.2f} mm", PALE),
                    ("入射角", f"{row['free_entry_deg']:.2f}°", BLUE),
                    ("过圈余量下界", f"{gap:+.2f} mm", MINT if gap > 0 else RED),
                ),
            )

    def frame(self, f):
        canvas = Image.new("RGB", SIZE, INK)
        d = ImageDraw.Draw(canvas)
        self.head(d, f)
        for j in range(2):
            self.panel(canvas, d, f, j)
        draw_note = {
            "open": "左右两球使用同一个投篮策略。右侧选自训练集，电机延迟与传感器噪声固定。",
            "updates": "每个点对应一次保存记录。画面定格在球最接近篮圈的一步，曲线按保存顺序排列。",
            "hands": "两侧按相同的仿真时刻回放。柱长表示各指法向力，亮色表示大于 0.1 N。",
            "rim": "曲线显示最靠近篮圈的一段，间隙以毫米计。负值表示重叠，是否碰圈按实际接触判定。",
            "close": "右侧使用导出的控制器。两侧共用相同的初始姿态、噪声和电机延迟。",
        }[f.mode]
        d.line((40, 975, 1879, 975), fill=SLATE, width=2)
        text(d, (40, 1022), draw_note, 24, SOFT)
        text(
            d,
            (1879, 1023),
            "EmbodiedForge    /    G1    /    500 Hz",
            21,
            BLUE,
            "mono",
            "rm",
        )
        return canvas


def render(root, history, output, *, g1=None, preview=False):
    info, pairs, spot, options = load(root, history)
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        views = [
            stack.enter_context(
                closing(
                    View(
                        g1,
                        *PANE,
                        form="adaptive",
                        broadcast=True,
                        inscribed=True,
                        middle_capsule=True,
                        distal_capsules=DISTAL_COURTS[info["court_sha256"]],
                        ball_radius=radius,
                    )
                )
            )
            for radius in (BALL_RADIUS, options["radius"])
        ]
        movie = Film(views, info, pairs, spot, options)
        chapters = []
        elapsed = 0
        for f in movie.plan:
            if f.mark:
                chapters.append(
                    dict(
                        title=f.mark,
                        start_frame=elapsed,
                        native_step=f.tick if f.tick >= 0 else None,
                        index=f.index,
                    )
                )
            elapsed += f.count
        if preview:
            seen = set()
            for f in movie.plan:
                if (
                    (
                        f.mode == "updates"
                        and f.index in (0, movie.prior, len(movie.updates) - 1)
                    )
                    or (f.mode in ("open", "close") and f.tick == 340)
                    or (f.mode in ("hands", "rim") and f.count > 1)
                ):
                    tag = f.mode + str(f.index if f.tick < 0 else f.tick)
                    movie.frame(f).save(output / f"{tag}.jpg", quality=96)
                    seen.add(f.mode)
            if seen != set(LABELS):
                raise ValueError("Missing preview chapter")
            return

        def frames():
            for f in movie.plan:
                if f.mark:
                    print("Chapter", f.mark, flush=True)
                frame = movie.frame(f)
                if f.mode == "hands" and f.tick == 228 + movie.delay:
                    frame.save(output / "poster.jpg", quality=96)
                for _ in range(f.count):
                    yield frame

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-distal-training",
            fps=FPS,
            frames=elapsed,
            chapters=chapters,
            history_sha256=file_sha256(history / "run.json"),
            dt=DT,
            case=info["case"],
            policy_sha256=info["final_sha256"],
            court_sha256=info["court_sha256"],
            nearest_steps=movie.nearest.tolist(),
            prior_index=movie.prior,
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "history", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
