"""Render APG training windows and their per-update force or clearance traces.

The two columns start with the identical recorded state for a single training
reset. In a pause, advance only the training update. In motion, advance both
replays on the original solver grid with the final update on the right.
"""

import argparse
from pathlib import Path

import g1_fine_film as film
import g1_finger_section as section
import numpy as np
from PIL import Image
from record_g1_fine_training import load

from embodiedforge.basketball.motion import Spot
from embodiedforge.runtime.hashing import file_sha256

# Display the right middle finger in the release window and the right ring
# finger in the pickup interval. The solver measures both before each step.
TITLES = {
    "release": (
        "出手前的右手中指",
        "中指法向力",
        "N",
        "同一球的中指对照。负间距表示软接触压入，指尖法向力超过 0.1 N 才计入承力。",
    ),
    "delay": (
        "大延迟下的右腕",
        "右腕间距",
        "mm",
        "右下是最近点剖面。橙色球面越过蓝色腕壳时，间距为负。",
    ),
    "pressure": (
        "右手无名指的承力",
        "无名指法向力",
        "N",
        "取原先 150 毫秒支撑区间内的薄弱点，逐次回放右手无名指的受力变化。",
    ),
    "near": (
        "左腕与球面分开",
        "左腕间距",
        "mm",
        "圆圈跟随左腕壳的最近点。试着观察间距曲线过零时，左腕与球面的位置变化。",
    ),
    "finish": (
        "调整托球后的中指承力",
        "中指法向力",
        "N",
        "回到第一球，用更新后的托球姿态重新训练出手。右图放大显示每次更新的中指受力。",
    ),
}
PHOTO = (896, 504)


def signals(name, info, data):
    n = len(info["steps"])
    if name in ("release", "finish"):
        force = data["tips"][:, : info["stop"], 1, :2]
        center, j = np.unravel_index(force[0].argmin(), force[0].shape)
        if j != 1:
            raise ValueError("Expected the right middle fingertip")
        v = data["tips"][:, :, 1, j]
        bound = 0.1
    elif name == "pressure":
        start, stop = info["support"]
        force = data["tips"][:, start:stop]
        t, side, j = np.unravel_index(force[0].argmin(), force[0].shape)
        if (side, j) != (1, 2):
            raise ValueError("Expected the right ring fingertip")
        center = start + t
        v = data["tips"][:, :, 1, j]
        bound = 0.1
    else:
        side = int(name == "delay")
        v = data["shell"][:, :, side]
        center = v[0].argmin()
        bound = 0.0
    dt = info["dt_ms"]
    time = info["first_ms"] + np.arange(v.shape[1]) * dt
    if v.shape[0] != n or not v[-1, center] > v[0, center]:
        raise ValueError("Changed training sample")
    return v, int(center), bound, time


def chapter(name, info, data, offset):
    v, center, bound, time = signals(name, info, data)
    # At most 1 ms of recorded time per movie frame. The marked sample is
    # included even if the first measured sample falls on the other substep.
    dt = info["dt_ms"]
    stride = round(1 / dt)
    before = min(center // stride, 39)
    after = min((v.shape[1] - 1 - center) // stride, 43)
    start = center - before * stride
    stop = center + after * stride + 1
    n = len(info["steps"])
    frames = []
    for e in range(n):
        frames.append(
            (e, center, 48 if e in (0, n - 1) else max(10, 95 // n), "update")
        )
    focus = offset + sum(row[2] for row in frames[:-1])
    for t in range(start, stop, stride):
        frames.append((n - 1, t, 52 if t == center else 1, "replay"))
    length = sum(row[2] for row in frames)
    return dict(
        name=name,
        title=TITLES[name][0],
        first=offset,
        focus=focus,
        stop=offset + length,
        marker=center,
        span=(start, stop),
        marker_ms=float(time[center]),
        readings=v[:, center].tolist(),
        unit=TITLES[name][2],
        frames=frames,
    )


def witness(view, name, info, data, update, t):
    q = data["poses"][update, t]
    if name in ("pressure", "release", "finish"):
        digits = (
            ("index", "middle") if name in ("release", "finish") else ("middle", "ring")
        )
        rgb, points = section.frame(
            view, q, digits=digits, angle=-7.0, distance=0.153, offset=0.009
        )
        return rgb, points[1], None
    right = name == "delay"
    side = ("left", "right")[int(right)]
    spot = Spot(**info["trial"]["spot"])
    return section.wrist_frame(
        view,
        q,
        side,
        data["local"][update, t, int(right)],
        spot.angle,
        data["shell"][update, t, int(right)],
    )


def panel(canvas, d, view, name, info, data, x, k, t, value, tag, color):
    rgb, (xx, yy), cut = witness(view, name, info, data, k, t)
    canvas.paste(Image.fromarray(rgb), (x, 144))
    px, py = x + int(xx), 144 + int(yy)
    if not (18 <= xx < PHOTO[0] - 18 and 18 <= yy < PHOTO[1] - 18):
        raise ValueError(f"Marked feature out of frame at {name} {t} {(xx, yy)}")
    for r, tint, w in ((16, film.BG, 5), (16, color, 3)):
        d.ellipse((px - r, py - r, px + r, py + r), outline=tint, width=w)
    d.rounded_rectangle((x + 19, 163, x + 248, 211), 9, fill=film.BG)
    film.text(d, x + 37, 186, tag, 25, color)
    d.rectangle((x, 648, x + 896, 713), fill=film.CARD)
    _, metric, unit, _ = TITLES[name]
    if cut is not None:
        film.wrist_inset(d, x, cut)
    if unit == "N":
        digit = "ring" if name == "pressure" else "middle"
        p = section.profile(
            view.model,
            view.data,
            "right",
            digit,
            samples=3,
            span_mm=0.15,
            loaded=value > 0.1,
        )
        if value > 0.1 and p.collider_mm > 1e-6:
            raise ArithmeticError("Force on a separated fingertip")
        d.rounded_rectangle((x + 534, 534, x + 878, 629), radius=10, fill=film.BG)
        for label, gap, h in (
            ("手模间距", p.visible_mm, 562),
            ("碰撞体间距", p.collider_mm, 601),
        ):
            film.text(d, x + 551, h, label, 22, film.FADED)
            msg = f"{gap:+.4f} mm" if gap is not None else "—"
            film.number(d, x + 861, h, msg, 23, film.WHITE, "rm")
    film.text(d, x + 22, 680, metric, 26)
    film.number(d, x + 870, 679, f"{value:.4f} {unit}", 32, color, "rm")


def frame(view, ch, info, data, signals, row, chapter_num, chapter_total):
    values, center, bound, times = signals
    k, t, repeats, mode = row
    name = ch["name"]
    title, metric, unit, note = TITLES[name]
    phase = "逐次更新" if mode == "update" else ("定格" if repeats > 1 else "1/20 倍速")
    stamp = f"{info['windows']} 个训练窗口    /    延迟 {2 * info['trial']['delay']} ms"
    canvas, d = film.top(
        f"APG    /    TRAINING     {chapter_num:02}   —   {chapter_total:02}",
        title,
        f"同一起点    ·    {phase}     {times[t]:.1f} ms",
        stamp,
    )
    panel(
        canvas,
        d,
        view,
        name,
        info,
        data,
        52,
        0,
        t,
        values[0, t],
        "更新前",
        film.APRICOT,
    )
    panel(
        canvas,
        d,
        view,
        name,
        info,
        data,
        972,
        k,
        t,
        values[k, t],
        f"第 {k} / {len(values) - 1} 次更新",
        film.MINT,
    )
    a, b = ch["span"]
    film.text(d, 52, 751, f"同一时段   /   {metric}  ({unit})", 23)
    film.text(
        d,
        948,
        751,
        "低载区放大显示    /    虚线为 0.1 N" if bound else "虚线为零间距",
        20,
        film.FADED,
        anchor="rm",
    )
    film.trace_panel(
        d,
        (146, 800, 942, 917),
        times[a:b],
        [(values[0, a:b], film.APRICOT), (values[k, a:b], film.MINT)],
        t - a,
        ref=bound,
        lo=0.0 if bound else None,
        hi=1.12 * max(bound, values[:, a:b].max()) if bound else None,
        force_detail=bool(bound),
    )
    film.text(
        d, 972, 751, f"每次更新   /   固定在 {times[center]:.1f} ms  ({unit})", 23
    )
    film.number(d, 1868, 751, f"{values[k, center]:.4f} {unit}", 23, film.MINT, "rm")
    film.trace_panel(
        d,
        (1068, 800, 1863, 917),
        np.arange(len(values)),
        [(values[:, center], film.MINT)],
        k,
        dots=True,
        ref=bound,
        unit="",
        digits=3,
    )
    film.bottom(d, note, f"局部开环重放    /    物理步长 {info['dt_ms']:g} ms")
    return canvas


def render(
    release, pickup, output, *, finish=None, preview=False, g1=None, ffmpeg="ffmpeg"
):
    payload = [load(p) for p in (release, pickup)]
    if set(payload[0]) != {"release"} or set(payload[1]) != {
        "near",
        "delay",
        "pressure",
    }:
        raise ValueError("Expected all four training strips")
    stages = {**payload[0], **payload[1]}
    sources = [release, pickup]
    if finish is not None:
        paired = load(finish)
        if set(paired) != {"finish"}:
            raise ValueError("Expected the final release window")
        stages.update(paired)
        sources.append(finish)
        first = stages["release"][0]
        last = stages["finish"][0]
        if any(
            first[k] != last[k]
            for k in ("trial", "case", "slot", "first_tick", "dt_ms")
        ):
            raise ValueError("Release stages must use the same training reset")
    chapters = []
    count = 0
    for name in TITLES:
        if name not in stages:
            continue
        ch = chapter(name, *stages[name], count)
        count = ch["stop"]
        chapters.append(ch)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        for i, ch in enumerate(chapters, 1):
            name = ch["name"]
            info, data = stages[name]
            curves = signals(name, info, data)
            print(name, ch["first"], ch["stop"], ch["marker_ms"], flush=True)
            with film.camera(g1, *PHOTO, radius=info["trial"]["radius"]) as view:
                for j, row in enumerate(ch["frames"]):
                    poster = j == len(info["steps"]) - 1
                    if preview and not (
                        poster or j in (len(info["steps"]), len(ch["frames"]) - 1)
                    ):
                        continue
                    image = frame(view, ch, info, data, curves, row, i, len(chapters))
                    if poster:
                        image.save(output / (name + ".jpg"), quality=95)
                    if preview:
                        if not poster:
                            image.save(output / f"{name}-{j}.jpg", quality=93)
                        continue
                    for _ in range(row[2]):
                        yield image

    if preview:
        list(frames())
        return
    meta = dict(
        kind="g1-apg-windows-film",
        recordings=[file_sha256(p / "run.json") for p in sources],
        count=count,
        chapters=chapters,
    )
    film.encode(output, frames(), ffmpeg, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("release", "pickup", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--finish", type=Path)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--g1", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(p.parse_args()))
