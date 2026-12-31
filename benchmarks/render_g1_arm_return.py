"""Render distance-conditioned APG returns on two complete, synchronized courts.

Compare against an identical ONNX shooter whose last setpoint stays high.
Re-run both streams from reset, preserving sensor noise and command delay.
No trajectory blending, no pose interpolation or hidden change of release.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from g1_contact_comparison import CASES, capture
from PIL import Image, ImageDraw
from render_g1_hold_history import COLUMNS, FPS, SIZE, header
from render_g1_palm import footer
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.arm_return import START
from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

END = STEPS + HOLD_STEPS
STEP = round(1 / (FPS * DT))
SCREEN = (896, 620)
TRIALS = (CASES[1], CASES[0], CASES[2], ("stress", "development", "crossed", 1117, 9))
VIEWS = ((129, 100), (94, 148), (207, 121), (122, 254))


def audit(shot):
    """No arm or leg change up through the first shared setpoint."""
    old, new = shot.results
    if (
        old["policy"] != new["policy"]
        or old.get("recovery_sha256")
        or not new.get("recovery_sha256")
    ):
        raise ValueError("Use the same shooter with and without the adaptive return")
    n = START + shot.lag + 1
    if shot.states.shape != (2, END + 1, 84) or not np.array_equal(
        shot.states[0, :n], shot.states[1, :n]
    ):
        raise ValueError("The throw changed before recovery")
    for key in ("tips", "wrist"):
        if not np.array_equal(*shot.readings[key]):
            raise ValueError(f"Pre-release {key} changed")
    ball = np.linalg.norm(shot.states[1, :, 36:39] - shot.states[0, :, 36:39], axis=1)
    return dict(
        before_hold_delta_m=float(ball[: STEPS + 1].max()),
        full_ball_delta_m=float(ball.max()),
    )


def schedule(i, first):
    for mode, start in (("court", 0), ("compare", 250)):
        count = len(range(start, END, STEP))
        yield dict(
            index=i,
            first=first,
            count=count,
            mode=mode,
            start_tick=start,
            stop_tick=END,
            stride=STEP,
            repeat=1,
        )
        first += count
    yield dict(index=i, first=first, count=55, mode="rest", tick=END)


def camera(shot, angle, wide):
    if wide:
        return (81, -8, 7.30, [*(shot.origin * 0.43), 1.93])
    return (angle, -7, 3.35, [*(shot.origin + [0.105, -0.01]), 0.88])


def view_for(g1, shot):
    return View(
        g1,
        *SCREEN,
        form="adaptive",
        distal_capsules=HandFit.RUBBER,
        ball_radius=shot.radius,
    )


def caption(draw, side, name, detail, color):
    x = COLUMNS[side]
    text(draw, (x, 159), name, 31, color)
    text(draw, (x + 896, 159), detail, 26, PALE, anchor="rm")


def reading(draw, j, key, value, color):
    x = COLUMNS[j]
    text(draw, (x, 883), key, 28, SOFT)
    text(draw, (x + 896, 883), value, 33, color, "mono", "rm")


def stage(draw, t, lag):
    first = START + lag
    sections = [
        (0, "投篮"),
        (first, "收臂"),
        (STEPS + lag, "保持"),
        (END - 250, "静止检查"),
    ]
    for j, (a, label) in enumerate(sections):
        x = 50 + j * 456
        b = sections[j + 1][0] if j < 3 else END
        color = MINT if a <= t else SLATE
        draw.rounded_rectangle((x, 939, x + 438, 946), 4, fill=SLATE)
        fill = np.clip((t - a) / (b - a), 0.0, 1.0)
        if fill > 0.0:
            draw.rounded_rectangle((x, 939, x + 438 * fill, 946), 4, fill=color)
        text(
            draw,
            (x + 222, 966),
            label,
            20,
            MINT if a <= t < b or t == b == END else SOFT,
            anchor="mm",
        )


def panel(view, shot, i, mode, t):
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    main = mode == "court"
    held = mode == "rest"
    distance = np.linalg.norm(shot.origin)
    section = (
        f"{i + 1:02}    {'双机位原速' if main else '末段检查' if held else '收臂对照'}"
    )
    title = (
        f"{distance:.2f} 米    ·    {'出手后回到站姿' if main else '同一球的两种收尾'}"
    )
    label = "训练" if shot.trial[0] == "train" else "开发"
    when = "4.10–4.60 秒" if held else f"{t * DT:.2f} 秒"
    header(
        draw,
        section,
        title,
        f"{label}样本    ·    电机延迟 {round(shot.lag * DT * 1000)} ms    ·    {when}",
    )
    motion = SimpleNamespace(states=shot.states, net=shot.net, run={"court": "arena"})
    for j, x in enumerate(COLUMNS):
        src = 1 if main else j
        color = MINT if src else AMBER
        wide = main and j == 1
        eye = camera(shot, VIEWS[i][int(not main)], wide)
        image.paste(Image.fromarray(view.frame(motion, t, [src], camera=eye)), (x, 202))
        m = shot.results[src]["metrics"]
        if held:
            result = "稳定" if m["stable_return"] else "未达静止判据"
            aside = f"角速度峰值   {m['rest_rate_rad_s']:.4f} rad/s"
            caption(
                draw,
                j,
                ("收臂" if src else "保持举臂") + "    ·    " + result,
                aside,
                color,
            )
            reading(
                draw,
                j,
                "末段骨盆速度峰值",
                f"{100 * m['rest_speed_m_s']:.2f} cm/s",
                MINT if m["stable_return"] else RED,
            )
        elif main:
            if wide:
                result = "空心命中" if m["swish"] else "命中" if m["made"] else "未进"
                aside = (
                    result
                    if t >= STEPS
                    else f"球速   {np.linalg.norm(shot.states[src, t, 78:81]):.2f} m/s"
                )
                caption(draw, j, "球场全景", aside, PALE)
                reading(
                    draw, j, "球心离地高度", f"{shot.states[src, t, 38]:.2f} m", PALE
                )
            else:
                caption(draw, j, "机器人全身", "按距离调整收臂时的站姿", color)
                a, b = shot.readings["feet"][src, t]
                reading(
                    draw, j, "左脚与右脚承重", f"{a:.1f} N    /    {b:.1f} N", color
                )
        else:
            caption(
                draw,
                j,
                "收臂回稳" if src else "保持举臂",
                f"当前较小的脚底力   {shot.readings['feet'][src, t].min():.1f} N",
                color,
            )
            reading(
                draw,
                j,
                "当前骨盆速度",
                f"{100 * np.linalg.norm(shot.states[src, t, 43:46]):.2f} cm/s",
                color,
            )
    stage(draw, t, shot.lag)
    if held:
        footer(
            draw,
            "末段速度低于 1 cm/s，角速度低于 0.020 rad/s。",
            "还需动作有效，手臂角度误差小于 0.05 rad。",
        )
    elif main:
        footer(
            draw, "两侧同步播放同一条仿真轨迹。", "控制器每 2 毫秒发出一次关节指令。"
        )
    else:
        footer(
            draw,
            "同一投篮策略，同一复位条件。",
            "收臂段从指令发出后 772 毫秒开始，另计电机延迟。",
        )
    return image


def render(previous, current, output, *, g1=None):
    output.mkdir(parents=True, exist_ok=False)
    cases = []
    plan = []
    data = {}

    def sequence():
        start = 0
        for i, shot in enumerate(capture([previous, current], cases=TRIALS)):
            result = audit(shot)
            cases.append(
                dict(
                    name=shot.title,
                    trial=shot.trial,
                    delay=shot.lag,
                    radius=shot.radius,
                    origin=shot.origin.tolist(),
                    results=shot.results,
                    **result,
                )
            )
            data[shot.title + "_states"] = shot.states
            data[shot.title + "_feet"] = shot.readings["feet"]
            data[shot.title + "_tips"] = shot.readings["tips"]
            with closing(view_for(g1, shot)) as view:
                for item in schedule(i, start):
                    plan.append(item)
                    start += item["count"]
                    mode = item["mode"]
                    if "tick" in item:
                        still = panel(view, shot, i, mode, item["tick"])
                        for _ in range(item["count"]):
                            yield still
                    else:
                        for t in range(
                            item["start_tick"], item["stop_tick"], item["stride"]
                        ):
                            yield panel(view, shot, i, mode, t)
            print(i, shot.title, start, flush=True)

    encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", sequence(), SIZE)
    trace = output / "trace.npz"
    np.savez_compressed(trace, **data)
    info = dict(
        kind="g1-arm-return-comparison",
        fps=FPS,
        dt=DT,
        frames=sum(r["count"] for r in plan),
        timeline=plan,
        cases=cases,
        trace_sha256=file_sha256(trace),
        video_sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "report.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "current", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    info = render(**vars(parser.parse_args()))
    print(info["frames"], info["video_sha256"])
