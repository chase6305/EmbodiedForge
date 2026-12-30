"""Render paired APG updates and independently replayed whole-court G1 shots."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from record_g1_substep_training import collect
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, camera, text

from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
PHOTO = (908, 498)
FPS = 50
X = (36, 976)
BLUE = "#82c3ff"
DARK = "#0e2030"
TITLE = {
    "apg": "出手训练  /  同一球逐轮更新",
    "effort": "电机负荷  /  原策略请求最高的一球",
    "swish": "投篮结果  /  恢复空心的样本",
    "aim": "投篮结果  /  偏差降幅最大的一球",
    "stance": "双脚支撑  /  最低负荷提升最大的一球",
    "limit": "复查边界  /  空心丢失或预测偏差上升",
}


def frame_range(clip, pair):
    """Show every selected instant on the same native solver tick."""
    total = len(pair[0].effort)
    if any(len(t.effort) != total for t in pair):
        raise ValueError("Cannot synchronize different clocks")
    if clip.kind == "apg":
        for i in range(0, total, 5):
            yield i, "hand", 1, 5
        return

    if clip.kind == "effort":
        focus = int(pair[0].effort.argmax())
        mode, left, right, stride = "hand", 255, 184, 4
    elif clip.kind == "stance":
        focus = int(pair[0].feet.min(axis=1).argmin())
        mode, left, right, stride = "sole", 140, 160, 2
    else:
        hits = []
        for m in pair:
            above = m.poses[:, 38] >= RIM_HEIGHT
            crossing = np.flatnonzero(above[:-1] & ~above[1:])
            if not crossing.size:
                raise ValueError("Expected a descending hoop crossing")
            hits.append(int(crossing[0]))
        # Both paths can be seen at their own descent even when a rim
        # collision delays one side. Keep the camera and clock synchronized.
        focus = min(hits)
        mode, left, right, stride = "hoop", 178, 212 + max(hits) - focus, 5
    first = max(0, focus - left)
    last = min(total, focus + right)
    for i in range(0, first, 40):
        yield i, "wide", 1, 40
    for i in reversed(range(focus - stride, first - 1, -stride)):
        yield i, mode, 1, stride
    yield focus, mode, 47, 0
    if mode == "hoop" and max(hits) > focus + 72:
        for i in range(focus + stride, max(hits), stride):
            yield i, mode, 1, stride
        focus = max(hits)
        yield focus, mode, 36, 0
    for i in range(focus + stride, last, stride):
        yield i, mode, 1, stride
    for i in range(last, total, 40):
        yield i, "wide", 1, 40
    yield total - 1, "wide", 42, 0


def timeline(clips):
    cursor = 0
    for i, clip in enumerate(clips):
        for j in range(1, len(clip.motions)):
            pair = (clip.motions[0], clip.motions[j])
            frames = list(frame_range(clip, pair))
            if clip.kind == "apg":
                peak = int(pair[0].effort.argmax())
                pos = min(range(len(frames)), key=lambda k: abs(frames[k][0] - peak))
                frames[pos] = (peak, "hand", 31 if j == len(clip.motions) - 1 else 8, 0)
            else:
                pos = next(k for k, f in enumerate(frames) if not f[3])
            focus = cursor + sum(f[2] for f in frames[:pos])
            end = cursor + sum(f[2] for f in frames)
            yield (
                dict(
                    case=i,
                    kind=clip.kind,
                    variant=j,
                    first=cursor,
                    end=end,
                    focus_frame=focus,
                    focus_ms=clip.start_ms + frames[pos][0] * clip.ms,
                ),
                frames,
            )
            cursor = end


def lens(clip, motion, mode, tick):
    bearing = clip.spot.angle
    if mode == "hand":
        # Track the ball up to release, then keep the open hand in frame.
        held = np.flatnonzero(motion.pair.sum(1) > 1e-6)
        end = int(held[-1]) if held.size else tick
        q = motion.poses[min(tick, end), 36:39].copy()
        q[2] -= 0.055
        return bearing + 37, -6, 0.77, q
    if mode == "sole":
        center = [*motion.poses[0, :2], 0.12]
        return bearing + 157, -8, 0.93, center
    if mode == "hoop":
        return (57 if bearing < 0 else -57), -25, 1.43, [0, 0, RIM_HEIGHT]
    return camera(clip.spot)


def heading(draw, chapter, clip, tick, stride):
    i = chapter["case"]
    text(draw, (36, 49), "G1", 34, MINT, "bold")
    text(draw, (111, 49), f"0{i + 1} / 05", 25, SOFT, "mono")
    title = TITLE[clip.kind]
    if clip.kind == "limit":
        a, b = (item.metrics for item in clip.motions)
        if a["swish"] and not b["swish"]:
            title = "复查边界  /  原先空心的一球"
        elif b["free_radial_cm"] > a["free_radial_cm"]:
            title = "复查边界  /  预测偏差增幅最大的一球"
        else:
            title = "复查边界  /  预测偏差降幅最小的一球"
    text(draw, (281, 46), title, 36)
    ms = clip.start_ms + tick * clip.ms
    rate = stride * FPS * clip.ms / 1000
    speed = f"{rate:g}×" if rate else "定格"
    text(draw, (1516, 53), f"{ms:6.1f} ms", 28, PALE, "mono")
    text(draw, (1884, 49), speed, 28, MINT, anchor="rm")
    if clip.kind == "apg":
        z = clip.info
        detail = (
            f"训练组 {z['profile']}    初态 {z['slot']}    仅重放出手段    瞄准校准前"
        )
    else:
        z = clip.info["trial"]
        detail = (
            f"开发样本 #{clip.info['index']}    距离 {clip.spot.distance:.2f} m    "
            f"球重 {1000 * z['mass']:.0f} g    电机延迟 {2 * z['delay']} ms    ONNX 全程推理"
        )
    text(draw, (37, 103), detail, 22, SOFT)
    text(
        draw,
        (1884, 103),
        f"控制 500 Hz    物理步长 {clip.ms:g} ms    实体篮圈，无球网",
        22,
        SOFT,
        anchor="rm",
    )


def signal(clip, motion):
    if clip.kind == "stance":
        return motion.feet.min(axis=1), "较轻侧脚底", "N"
    if clip.kind in ("swish", "aim", "limit"):
        distance = motion.poses[:-1, 38] - RIM_HEIGHT
        return distance * 100, "球心相对篮圈高度", "cm"
    return 100 * motion.effort, "电机最大力矩请求", "%"


def chart(clip, pair, tick, draw, side):
    x, y = X[side], 864
    tint = (AMBER, MINT)[side]
    signal_pair = [signal(clip, m) for m in pair]
    values, name, unit = signal_pair[side]
    if clip.kind == "apg":
        a, b = 0, len(values)
    elif clip.kind == "stance":
        a, b = 976, 1600
    elif unit == "%":
        a, b = 760, 1350
    else:
        a, b = 0, len(values)
    assert 0 <= a < b <= len(values)
    region = np.array([p[0][a:b] for p in signal_pair])
    lower = min(0, float(region.min()))
    upper = max(104 if unit == "%" else 0, float(region.max())) + 1
    text(draw, (x + 18, y - 35), name, 21, SOFT)
    text(
        draw,
        (x + 341, y - 35),
        f"{values[tick]:6.1f} {unit}",
        24,
        RED if unit == "%" and values[tick] >= 100 else tint,
        "mono",
        "rm",
    )
    span = f"{clip.start_ms + a * clip.ms:g} – {clip.start_ms + (b - 1) * clip.ms:g} ms"
    text(draw, (x + 887, y - 35), span, 19, SOFT, "mono", "rm")

    def pt(t, v):
        return (
            round(x + 19 + 869 * (t - a) / (b - a - 1)),
            round(y + 113 * (upper - v) / (upper - lower)),
        )

    for v in (lower, (lower + upper) / 2, upper):
        draw.line([pt(a, v), pt(b - 1, v)], fill="#263e50")
    h = 100 if unit == "%" else 0
    draw.line([pt(a, h), pt(b - 1, h)], fill=RED if unit == "%" else SOFT, width=2)
    draw.line([pt(t, values[t]) for t in range(a, b)], fill=tint, width=3)
    if a <= tick < b:
        p, q = pt(tick, values[tick])
        draw.line((p, y - 4, p, y + 119), fill=PALE, width=2)
        draw.ellipse((p - 6, q - 6, p + 6, q + 6), fill=PALE, outline=INK, width=2)


def labels(clip, motion, side, tick, draw):
    m = motion.metrics
    x = X[side]
    color = (AMBER, MINT)[side]
    text(draw, (x + 4, 152), motion.label, 25, color)
    if clip.kind == "apg":
        v = m["training"]
        text(
            draw,
            (x + 905, 153),
            f"训练批次中达到限幅    {v['saturated']} / {v['shots']} 球",
            21,
            SOFT,
            anchor="rm",
        )
    elif clip.kind == "stance":
        text(
            draw,
            (x + 905, 153),
            f"全程脚底最小力    {m['min_foot_load_n']:.2f} N",
            22,
            SOFT,
            anchor="rm",
        )
    else:
        result = "空心" if m["swish"] else "命中" if m["made"] else "未中"
        text(
            draw,
            (x + 905, 153),
            f"{result}    预测过圈偏差 {10 * m['free_radial_cm']:.2f} mm",
            22,
            SOFT,
            anchor="rm",
        )
    if clip.kind == "stance":
        a, b = motion.feet[tick]
        stall = (motion.feet.min(axis=1) <= 1e-6).sum() * clip.ms
        cells = [
            ("左脚", f"{a:5.1f} N"),
            ("右脚", f"{b:5.1f} N"),
            ("累计卸载", f"{stall:.1f} ms"),
        ]
    elif clip.kind in ("effort", "apg"):
        mid, idx = motion.pair[tick]
        cells = [
            ("右食指", f"{idx:5.2f} N"),
            ("右中指", f"{mid:5.2f} N"),
            ("请求峰值", f"{100 * m['peak_demand_fraction']:.1f}%"),
        ]
    else:
        cells = [
            ("入圈角", f"{m['free_entry_deg']:.1f}°"),
            ("双指同推", f"{m['dual_ms']:4.1f} ms"),
            ("碰圈", "有" if m["rim_contact"] else "无"),
        ]
    for k, (caption, value) in enumerate(cells):
        pos = x + 18 + k * 294
        text(draw, (pos, 733), caption, 23, SOFT)
        text(
            draw,
            (pos + 255, 734),
            value,
            29,
            color,
            "cn" if caption == "碰圈" else "mono",
            "rm",
        )
        if k < 2:
            draw.line((pos + 274, 711, pos + 274, 758), fill="#355064", width=2)


def picture(view, clip, chapter, tick, mode, stride):
    pair = (clip.motions[0], clip.motions[chapter["variant"]])
    frame = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(frame)
    heading(draw, chapter, clip, tick, stride)
    for j, motion in enumerate(pair):
        r = Recording(
            dict(form="adaptive", court="original"), [], motion.poses[None], np.empty(0)
        )
        photo = view.frame(
            r, tick, [0], camera=lens(clip, motion, mode, tick), draw_net=False
        )
        x = X[j]
        draw.rounded_rectangle((x, 184, x + 907, 999), radius=12, fill=DARK)
        frame.paste(Image.fromarray(photo), (x, 183))
        draw.line((x, 682, x + 907, 682), fill=(AMBER, MINT)[j], width=4)
        draw.line((x + 18, 779, x + 889, 779), fill=SLATE, width=2)
        labels(clip, motion, j, tick, draw)
        chart(clip, pair, tick, draw, j)
    if clip.kind == "apg":
        k = chapter["variant"]
        note = "固定初态与举球历史，右侧依次回放保存的 APG 动作。红线是电机限幅。"
        for j in range(1, len(clip.motions)):
            x = 1510 + int(375 * (j - 1) / (len(clip.motions) - 1))
            draw.rounded_rectangle(
                (x, 1035, x + int(330 / (len(clip.motions) - 1)), 1046),
                4,
                fill=MINT if j <= k else SLATE,
            )
    elif clip.kind == "effort":
        note = "红线为力矩上限。画面显示限幅前的请求比例，指力由当前仿真接触给出。"
    elif clip.kind == "stance":
        note = (
            "两侧仅改变出手后的腿部动作。任一脚的总法向力降至零即计为卸载，脚未必离地。"
        )
    else:
        note = "偏差与入圈角按离手后的自由飞行计算。是否碰圈和命中取自完整仿真。"
    text(draw, (37, 1039), note, 23, SOFT)
    return frame


def scoreboard(info):
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    groups = info["integration"]
    shots = groups[0]["factors"]["1"]["shots"]
    text(draw, (62, 96), "整批回放  /  三种物理步长", 49)
    text(
        draw,
        (63, 180),
        f"每行独立重放相同的 {shots} 个开发条件    控制周期 2 ms    采用同一实体篮圈",
        26,
        SOFT,
    )
    names = ["策略", "空心", "平均预测偏差", "电机限幅", "脚底卸载", "腕壳承力"]
    xs = [64, 740, 1052, 1300, 1560, 1825]
    for i, (x, name) in enumerate(zip(xs, names, strict=True)):
        text(draw, (x, 267), name, 25, SOFT, anchor="rm" if i else "lm")
    for j, f in enumerate((1, 2, 4)):
        base = 349 + 207 * j
        text(draw, (64, base + 52), f"{2 / f:g} ms", 37, PALE, "mono")
        for i, (g, label) in enumerate(
            zip(groups, ("原策略", "手臂与瞄准", "再加支撑"), strict=True)
        ):
            x = g["factors"][str(f)]
            y = base + i * 57
            color = (AMBER, PALE, MINT)[i]
            text(draw, (288, y), label, 25, color)
            values = [
                x["swishes"],
                f"{x['mean_free_radial_mm']:.2f} mm",
                x["saturated_shots"],
                x["unloaded_feet"],
                x["guard_loads"],
            ]
            for q, v in zip(xs[1:], values, strict=True):
                text(draw, (q, y), str(v), 29, color, "mono", "rm")
        draw.line((64, base + 158, 1825, base + 158), fill=SLATE, width=2)
    text(
        draw,
        (64, 1003),
        "计数单位为球。原始 2 ms 下，三套策略的指令和全身状态序列逐球一致。",
        25,
        SOFT,
    )
    return image


def render(
    initial,
    trials,
    release,
    aim,
    refined,
    output,
    *,
    g1=None,
    preview=False,
    development=None,
):
    clips, info = collect(
        initial, trials, release, aim, refined, development=development
    )
    plan = list(timeline(clips))
    output.mkdir(exist_ok=False, parents=True)
    end = plan[-1][0]["end"]
    card = scoreboard(info)
    card.save(output / "comparison.png")

    def frames():
        for i, clip in enumerate(clips):
            with closing(
                View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    inscribed=True,
                    middle_capsule=info["middle_capsule"],
                    distal_capsules=info["distal_capsules"],
                    ball_radius=clip.radius,
                )
            ) as view:
                for chapter, sequence in plan:
                    if chapter["case"] != i:
                        continue
                    if preview:
                        if i == 0 and chapter["variant"] != len(clip.motions) - 1:
                            continue
                        for j in {
                            0,
                            next(q for q, f in enumerate(sequence) if f[-1] == 0),
                            len(sequence) - 1,
                        }:
                            tick, mode, _, stride = sequence[j]
                            picture(view, clip, chapter, tick, mode, stride).save(
                                output / f"{i}-{j}.png"
                            )
                        continue
                    print(i, chapter["variant"], chapter["first"], end, flush=True)
                    for tick, mode, count, stride in sequence:
                        image = picture(view, clip, chapter, tick, mode, stride)
                        if (
                            i == 0
                            and not stride
                            and chapter["variant"] == len(clip.motions) - 1
                        ):
                            image.save(output / "poster.jpg", quality=96)
                        for _ in range(count):
                            yield image
        if not preview:
            for _ in range(5 * FPS):
                yield card

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            **info,
            fps=FPS,
            frames=end + 5 * FPS,
            scoreboard_frame=end,
            chapters=[p for p, _ in plan],
            cases=[
                dict(c.info, kind=c.kind, metrics=[m.metrics for m in c.motions])
                for c in clips
            ],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "trials", "release", "aim", "refined", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument(
        "--development",
        type=Path,
        help="Separate teacher/arm/policy integration audits and intermediate deploy. Pass the arm checkpoint as aim.",
    )
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
