"""Make a silent G1 training film from the recorded balance experiment."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from record_g1_fine_balance import collect
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, camera, text

from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = 1920, 1080
PHOTO = 1280, 720
PANEL = "#0f2333"
BLUE = "#82caff"
MUTED = "#7496ae"
CHAPTERS = [
    ("court", 1, "wide", "完整投篮", "球场复测"),
    ("first", 0, "side", "右腕发力", "初始动作"),
    ("first", 1, "side", "右腕发力", "第一次更新"),
    ("first", 8, "side", "右腕发力", "第八次更新"),
    ("second", 0, "front", "抬手推球", "扩充训练样本"),
    ("second", 8, "front", "抬手推球", "第八次更新"),
    ("court", 1, "grip", "双手托球", "出手慢放"),
    ("court", 0, "sole", "双脚支撑", "调整前"),
    ("court", 1, "sole", "双脚支撑", "调整后"),
    ("court", 1, "wide", "完整投篮", "调整后"),
]


def timeline(examples):
    """Schedule exact solver samples. A pause repeats the same measured frame."""
    refs = {x.stage: x for x in examples}
    sections = []
    k = 0
    for number, (name, index, view, title, label) in enumerate(CHAPTERS):
        c = refs[name]
        clip = c.trials[index]
        n = len(clip.demand)
        if view == "wide":
            stride = 10 * c.factor
            steps = [(i, 1) for i in range(0, n, stride)]
        elif view == "sole":
            stride = 1
            off = np.flatnonzero(c.trials[0].feet[:, 0] <= 1e-6)
            if len(off) != 2:
                raise ValueError("Expected two measured unloading steps")
            steps = [
                (i, 32 if i in off else 1)
                for i in range(int(off[0]) - 28, int(off[-1]) + 40)
            ]
        elif view == "grip":
            stride = 6
            # Follow the ball from initial pickup to the last loaded pad.
            last = int(np.flatnonzero(clip.pair.sum(1) > 1e-6)[-1])
            start = last - ((last - 112 * c.factor) // stride) * stride
            steps = [
                (i, 31 if i == last else 1)
                for i in range(start, last + stride * 16, stride)
            ]
        else:
            # Slow the two clocks equally. Stop at the same instant across
            # variants even when the largest request moves to another step.
            stride = c.factor
            t = int(c.trials[0].demand.max(axis=1).argmax())
            steps = [(i, 30 if i == t else 1) for i in range(t % stride, n, stride)]
        count = sum(frames for _, frames in steps)
        section = dict(
            number=number + 1,
            name=name,
            update=index,
            view=view,
            title=title,
            label=label,
            first=k,
            stop=k + count,
            start_ms=c.start_ms,
            dt_ms=c.ms,
            step=stride,
            frames=steps,
        )
        sections.append((section, c))
        k += count
    return sections, k


def frame_camera(c, clip, i, mode):
    if mode == "wide":
        return camera(c.spot)
    if mode == "sole":
        return c.spot.angle + 150, -10, 1.05, [*clip.poses[0, :2], 0.119]
    last = int(np.flatnonzero(clip.pair.sum(1) > 1e-6)[-1])
    goal = clip.poses[min(i, last), 36:39].copy()
    if mode == "grip":
        u = i / last
        goal[2] -= 0.05
        return c.spot.angle + 70 - 39 * u, -6, 0.77, goal
    goal[2] -= 0.055
    return (c.spot.angle + (38 if mode == "side" else 159), -6, 0.702, goal)


def series(draw, box, values, at, span, color, *, reference=None):
    x0, y0, x1, y1 = box
    low, high = span
    z = np.asarray(values, dtype=float)
    px = np.linspace(x0, x1, len(z))
    py = y1 - (np.clip(z, low, high) - low) * (y1 - y0) / (high - low)
    if reference is not None:
        top = y1 - (reference - low) * (y1 - y0) / (high - low)
        for x in range(x0, x1, 13):
            draw.line((x, top, min(x + 6, x1), top), fill=RED, width=2)
    path = list(zip(px.tolist(), py.tolist(), strict=True))
    draw.line(path, fill=MUTED, width=2)
    if at:
        draw.line(path[: at + 1], fill=color, width=4, joint="curve")
    x, y = path[at]
    draw.line((x, y0, x, y1), fill=SOFT, width=1)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline=INK, width=2)


def loading(draw, c, clip, ch, i):
    sole = ch["view"] == "sole"
    if sole:
        a, b = clip.feet[i]
        left, right = "左脚", "右脚"
        sig = clip.feet[:, 0]
        title = "左脚最低承力"
        start, end = ch["frames"][0][0], ch["frames"][-1][0] + 1
        current = "左脚承力"
        peak = f"{sig.min():.2f} N"
        actual = f"{sig[i]:.2f} N"
        color = RED if sig[i] <= 1e-6 else MINT
        box = (0.0, max(1.0, 1.06 * max(t.feet[start:end, 0].max() for t in c.trials)))
    else:
        a, b = clip.pair[i]
        left, right = "右食指", "右中指"
        sig = 100 * clip.demand.max(1)
        title = "本段峰值"
        current = "当前最大力矩需求"
        start, end = 0, len(sig)
        peak = f"{sig.max():.2f}%"
        actual = f"{sig[i]:.2f}%"
        color = RED if sig[i] >= 100 else MINT
        box = (0.0, 108.0)
    text(draw, (1390, 190), current, 26, SOFT)
    text(draw, (1390, 259), actual, 65, color, "bold")
    text(draw, (1390, 325), title, 23, SOFT)
    text(
        draw,
        (1844, 325),
        peak,
        28,
        RED if (sig.min() <= 1e-6 if sole else sig.max() >= 100) else PALE,
        "mono",
        "rm",
    )
    graph = (1392, 372, 1842, 505)
    series(
        draw,
        graph,
        sig[start:end],
        i - start,
        box,
        color,
        reference=None if sole else 100.0,
    )
    for t, x, align in ((start, 1390, "lm"), (end - 1, 1844, "rm")):
        text(draw, (x, 535), f"{c.time(t):.1f} ms", 19, MUTED, "mono", align)
    draw.line((1390, 570, 1843, 570), fill=SLATE, width=2)
    text(draw, (1390, 613), "脚底法向力" if sole else "指尖法向力", 26, SOFT)
    limit = 380 if sole else 42
    for key, v, tint, dy in ((left, a, BLUE, 664), (right, b, AMBER, 756)):
        text(draw, (1390, dy), key, 25, PALE)
        text(draw, (1844, dy), f"{v:.2f} N", 28, tint, "mono", "rm")
        draw.rounded_rectangle((1390, dy + 30, 1844, dy + 43), 6, fill=SLATE)
        if v > 0.00001:
            draw.rounded_rectangle(
                (1390, dy + 30, 1391 + int(453 * min(v / limit, 1)), dy + 43),
                6,
                fill=tint,
            )


def frame(view, c, ch, i, paused):
    index = ch["update"]
    clip = c.trials[index]
    mode = ch["view"]
    result = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(result)
    t = c.time(i)
    training = c.stage != "court"
    text(
        draw,
        (38, 43),
        "G1    /    "
        + (
            "APG    ·    01"
            if c.stage == "first"
            else "APG    ·    02"
            if training
            else "ONNX"
        ),
        25,
        MINT,
        "bold",
    )
    text(draw, (36, 97), ch["title"], 44)
    tlabel = "训练回放" if training else "实体篮圈仿真"
    text(draw, (303, 98), tlabel + "    /    " + ch["label"], 30, SOFT)
    text(draw, (1276, 87), f"{t:.1f} ms", 36, PALE, "mono", "rm")
    badge = (
        "定格"
        if paused
        else (
            "原速" if mode == "wide" else f"{0.001 * c.ms * ch['step'] * FPS:.3f} 倍速"
        )
    )
    text(draw, (1388, 86), badge, 28, AMBER if paused else MINT)
    text(
        draw,
        (1882, 86),
        f"{ch['number']:02d}  /  {len(CHAPTERS):02d}",
        27,
        SOFT,
        "mono",
        "rm",
    )
    record = SimpleNamespace(states=clip.poses[None])
    image = view.frame(
        record, i, [0], camera=frame_camera(c, clip, i, mode), draw_net=False
    )
    result.paste(Image.fromarray(image), (36, 145))
    draw.rounded_rectangle((1348, 145, 1884, 865), 18, fill=PANEL)
    loading(draw, c, clip, ch, i)
    draw.line((35, 864, 1315, 864), fill=SLATE, width=4)
    first = ch["frames"][0][0]
    end = ch["frames"][-1][0]
    x = int(1279 * (i - first) / (end - first))
    draw.line((35, 864, 35 + x, 864), fill=MINT, width=4)
    text(draw, (38, 919), f"{c.spot.distance:.2f} m", 33, PALE, "bold")
    text(draw, (225, 919), f"物理步长  {c.ms:g} ms     /     电机  500 Hz", 25, SOFT)
    if training:
        count = int(clip.report["shots"])
        failed = int(clip.report["saturated"])
        text(draw, (758, 919), f"本组    {count} 球", 25, SOFT)
        text(
            draw,
            (1279, 919),
            f"达到力矩上限    {failed} 球",
            26,
            RED if failed else MINT,
            "cn",
            "rm",
        )
        note = "同一初态逐轮复算。红色虚线为力矩上限，右侧百分比取当前需求最高的电机。"
        for j, m in enumerate(c.trials):
            x = 1382 + j * 56
            peak = 100 * m.report["max_demand"]
            top = 950 - int((peak - 94) * 5.4)
            color = SLATE if j > index else (RED if peak >= 100 else MINT)
            draw.rounded_rectangle((x, top, x + 34, 950), 4, fill=color)
            if j in (0, index, len(c.trials) - 1):
                text(
                    draw,
                    (x + 17, 978),
                    str(j),
                    19,
                    PALE if j == index else SOFT,
                    "mono",
                    "mm",
                )
        text(
            draw,
            (1625, 1025),
            f"全组峰值    {100 * clip.report['max_demand']:.2f}%    /    基线 94%",
            21,
            SOFT,
            "cn",
            "mm",
        )
    elif mode == "sole":
        a = (clip.feet[:, 0] <= 1e-6).sum()
        text(draw, (925, 919), "左脚卸力", 27, SOFT)
        text(draw, (1210, 919), f"{a} 个物理步", 26, RED if a else MINT, "cn", "rm")
        note = "曲线显示左脚法向力。调整前两次卸力各持续半毫秒。"
        text(draw, (1392, 922), "调整前", 24, SOFT)
        text(draw, (1392, 988), "调整后", 24, SOFT)
        for j, ref in enumerate(c.trials):
            text(
                draw,
                (1844, 922 + j * 66),
                f"{ref.feet[i, 0]:.2f} N",
                27,
                MINT if j else AMBER,
                "mono",
                "rm",
            )
    else:
        status = (
            "空心"
            if clip.report["swish"]
            else "命中"
            if clip.report["made"]
            else "未中"
        )
        text(draw, (934, 919), "投篮结果", 26, SOFT)
        text(draw, (1210, 919), status, 29, MINT, "cn", "rm")
        note = (
            "固定橡胶手指。食指与中指分别计力，掌心和拇指仍与球面有间隙。"
            if mode == "grip"
            else "从初始姿态连续仿真。篮圈和篮板参与碰撞，未安装柔性篮网。"
        )
        text(draw, (1392, 922), "离手时刻", 24, SOFT)
        text(
            draw,
            (1844, 922),
            f"{clip.report['release_ms']:.1f} ms",
            27,
            MINT,
            "mono",
            "rm",
        )
        text(draw, (1392, 988), "电机延迟", 24, SOFT)
        text(
            draw,
            (1844, 988),
            f"{2 * c.identifiers['trial']['delay']} ms",
            27,
            PALE,
            "mono",
            "rm",
        )
    text(draw, (38, 1004), note, 25, SOFT)
    return result


def render(finger, output, *, g1=None, preview=False, ffmpeg="ffmpeg"):
    clips, frozen = collect(finger)
    sections, n = timeline(clips)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        active = None
        renderer = None
        try:
            for section, c in sections:
                if active != c.radius:
                    if renderer is not None:
                        renderer.close()
                        renderer = None
                    renderer = View(
                        g1,
                        *PHOTO,
                        form="adaptive",
                        inscribed=True,
                        middle_capsule=True,
                        distal_capsules=True,
                        ball_radius=c.radius,
                    )
                    active = c.radius
                print(
                    section["number"],
                    section["view"],
                    section["first"],
                    section["stop"],
                    flush=True,
                )
                items = section["frames"]
                selected = {q for q, (_, count) in enumerate(items) if count > 1}
                if not selected:
                    selected.add(len(items) // 2)
                for seq, (i, repeat) in enumerate(items):
                    if preview and seq not in selected:
                        continue
                    picture = frame(renderer, c, section, i, repeat > 1)
                    if preview:
                        picture.save(
                            output / f"ch{section['number']:02d}-{i}.jpg", quality=94
                        )
                    else:
                        if section["number"] == 4 and repeat > 1:
                            picture.save(output / "poster.jpg", quality=96)
                        for _ in range(repeat):
                            yield picture
        finally:
            if renderer is not None:
                renderer.close()

    if preview:
        list(frames())
        return
    encoder = shutil.which(ffmpeg)
    if encoder is None:
        raise FileNotFoundError(ffmpeg)
    with closing(frames()) as stream:
        encode_frames(output, FPS, encoder, stream, SIZE)
    write_json(
        output / "film.json",
        dict(
            frozen=frozen,
            kind="g1-fine-balance-training",
            simulation_only=True,
            fps=FPS,
            size=SIZE,
            count=n,
            chapters=[s for s, c in sections],
            cases={c.stage: c.identifiers for c in clips},
            sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("finger", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(p.parse_args()))
