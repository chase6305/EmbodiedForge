"""Film four synchronized comparisons of independent native arena shots.

Show every 2 ms sample around each issue and an uninterrupted full-speed
court replay through a 2.7 second hold. Marker positions are projections,
never offsets of the simulated surfaces.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from g1_contact_closeup import cameras, detail, perspective
from g1_contact_comparison import capture
from PIL import Image, ImageDraw
from render_g1_hold_history import COLUMNS, FPS, SIZE, camera, header
from render_g1_palm import footer, value
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, RIM_HEIGHT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

STRIDE = round(1 / (FPS * DT))
END = STEPS + HOLD_STEPS
PAUSE = 66
SLOW = 4


def schedule(case, i, first):
    for start, stop, step, repeat in (
        (case.start, case.focus, 1, SLOW),
        (case.focus, case.focus + 1, 1, PAUSE),
        (case.focus + 1, case.stop, 1, SLOW),
        (0, END, STRIDE, 1),
    ):
        count = len(range(start, stop, step)) * repeat
        if count:
            yield dict(
                first=first,
                count=count,
                mode="close" if step == 1 else "court",
                index=i,
                label=case.name,
                start_tick=start,
                stop_tick=stop,
                stride=step,
                repeat=repeat,
            )
            first += count


def graph(draw, x, data, j, t, low, high, mark, color, close):
    series = data[j]
    ticks = range(low, high) if close else range(low, high, STRIDE)
    peak = max(float(data.max()), mark)
    unit = 0.1 if peak <= 1 else 0.5 if peak < 5 else 5.0 if peak < 50 else 20.0
    bottom = min(-unit * 0.33, np.floor(data.min() / unit) * unit)
    top = unit * np.ceil(peak / unit)
    left = x + 80
    right = x + 896

    def point(k, y):
        return left + (k - low) * (right - left) / (ticks[-1] - low), 938 - (
            y - bottom
        ) * 139 / (top - bottom)

    for val in (bottom, (bottom + top) / 2, top):
        _, v = point(low, val)
        text(
            draw,
            (left - 11, v),
            f"{val:.2f}" if peak < 5 else f"{val:.1f}",
            18,
            SOFT,
            "mono",
            "rm",
        )
        draw.line((left, v, right, v), fill=SLATE, width=2)
    _, v = point(low, mark)
    for a in range(left, right - 7, 16):
        draw.line((a, v, a + 7, v), fill=RED if close else SOFT, width=2)
    line = [point(k, y) for k, y in zip(ticks, series, strict=True)]
    draw.line(line, fill="#465F75", width=4)
    end = ticks.index(t)
    if end:
        draw.line(line[: end + 1], fill=color, width=4)
    x, y = line[end]
    draw.line((x, 799, x, 938), fill=PALE, width=2)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=PALE)
    for j, anchor in zip([0, len(ticks) // 2, -1], ["lm", "mm", "rm"], strict=True):
        k = ticks[j]
        label = f"{round(1000 * k * DT)} ms" if close else f"{k * DT:.2f} s"
        text(draw, (line[j][0], 958), label, 19, SOFT, "mono", anchor)


def side_note(shot, d, j, t, close):
    if not close:
        m = shot.results[j]["metrics"]
        score = (
            "空心命中"
            if m["swish"]
            else "擦圈命中"
            if m["rim_contact"] and m["made"]
            else "命中"
            if m["made"]
            else "未进"
        )
        if t >= STEPS:
            return f"{score}   ·   {'全程承重' if m['foot_n'] > 0 else '单脚短暂失载'}"
        return f"球速   {np.linalg.norm(shot.states[j, t, 78:81]):.2f} m/s"
    if shot.title == "middle":
        return f"右手食指承力   {shot.readings['tips'][j, t, 1, 0]:.2f} N"
    if shot.title == "stance":
        return f"左脚承力   {shot.readings['feet'][j, t, 0]:.1f} N"
    nearest = d.values[j, d.start : d.stop].min()
    return f"本段最小间隙   {nearest:+.3f} mm"


def panel(view, shot, d, item, t):
    close = item["mode"] == "close"
    title = (
        d.name
        if close
        else f"同一初始条件    ·    投篮距离 {np.linalg.norm(shot.origin):.2f} 米"
    )
    p = "定格" if close and t == d.focus else "慢放" if close else "原速"
    ident = f"{item['index'] + 1:02}    {'局部' if close else '全场'}{p}"
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    header(
        draw,
        ident,
        title,
        f"从复位起  {round(t * DT * 1000)} ms   ·   延迟 {round(shot.lag * DT * 1000)} ms",
    )
    motion = SimpleNamespace(states=shot.states, net=shot.net, run={"court": "arena"})
    pose, points = cameras(view, shot, t, close)
    if close:
        data = d.values[:, d.start : d.stop]
        low, high, mark = d.start, d.stop, d.minimum
    else:
        data = shot.states[:, :END:STRIDE, 38]
        low, high, mark = 0, END, RIM_HEIGHT
    for j, (x, color) in enumerate(zip(COLUMNS, (AMBER, MINT), strict=True)):
        text(draw, (x, 161), "优化前" if j == 0 else "优化后", 31, color)
        text(
            draw, (x + 896, 161), side_note(shot, d, j, t, close), 26, PALE, anchor="rm"
        )
        warn = close and d.values[j, t] <= mark
        frame = perspective(view, motion, t, j, pose, points, warn)
        image.paste(frame, (x, 203))
        if close:
            v = d.values[j, t]
            label = f"{v:+.3f} mm" if d.unit == "mm" else f"{v:.3f} N"
            value(draw, x, d.caption, label, RED if warn else color)
        else:
            value(draw, x, "篮球中心离地高度", f"{shot.states[j, t, 38]:.3f} m", color)
        graph(draw, x, data, j, t, low, high, mark, color, close)
    if close:
        footer(draw, d.explanation, d.note)
    else:
        tag = "训练样本" if shot.trial[0] == "train" else "开发样本"
        note = f"{tag}    ·    篮圈高度 {RIM_HEIGHT:.2f} 米    ·    虚线标出篮圈高度"
        tail = "投篮指令共 1.90 秒，随后保持末帧目标 2.70 秒。"
        if t >= STEPS:
            speed = np.linalg.norm(shot.states[:, t, 43:46], axis=1) * 100
            tail = (
                f"当前骨盆速度     左图 {speed[0]:.2f}     右图 {speed[1]:.2f} 厘米/秒"
            )
        footer(draw, note, tail)
    return image


def render(previous, current, output, *, g1=None):
    output.mkdir(parents=True, exist_ok=False)
    timeline = []
    cases = []
    signals = {}

    def sequence():
        first = 0
        for i, shot in enumerate(capture([previous, current])):
            case = detail(shot)
            cases.append(
                dict(
                    key=shot.title,
                    name=case.name,
                    trial=shot.trial,
                    radius=shot.radius,
                    origin=shot.origin.tolist(),
                    delay=shot.lag,
                    results=shot.results,
                    start=case.start,
                    stop=case.stop,
                    focus=case.focus,
                    caption=case.caption,
                    unit=case.unit,
                    threshold=case.minimum,
                )
            )
            signals[f"{shot.title}_state"] = shot.states
            signals[f"{shot.title}_detail"] = case.values
            signals.update({f"{shot.title}_{k}": v for k, v in shot.readings.items()})
            with closing(camera(g1, shot.radius)) as view:
                for item in schedule(case, i, first):
                    timeline.append(item)
                    first += item["count"]
                    for t in range(
                        item["start_tick"], item["stop_tick"], item["stride"]
                    ):
                        still = panel(view, shot, case, item, t)
                        for _ in range(item["repeat"]):
                            yield still
            print(shot.title, first, flush=True)

    encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", sequence(), SIZE)
    trace = output / "trace.npz"
    np.savez_compressed(trace, **signals)
    report = dict(
        kind="g1-contact-comparison",
        dt=DT,
        fps=FPS,
        frames=sum(x["count"] for x in timeline),
        timeline=timeline,
        cases=cases,
        trace_sha256=file_sha256(trace),
        video_sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "current", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    report = render(**vars(parser.parse_args()))
    print(report["frames"], report["video_sha256"])
