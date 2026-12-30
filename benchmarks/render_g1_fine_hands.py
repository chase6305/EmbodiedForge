"""Inspect one deployed G1 shot with a moving contact section and native loads.

All frames are sampled from the same ball, court and solver clock. A cross
section is the true radial profile of the projected patch through the
recorded pose. There is no interpolation or offset of hand or ball geometry.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import audit_g1_fine_arena as arena
import g1_fine_film as film
import g1_finger_section as section
import numpy as np
from g1_fine_film import (
    APRICOT,
    BG,
    BLUE,
    CARD,
    FADED,
    MINT,
    RULE,
    WHITE,
    number,
    text,
)
from PIL import Image, ImageDraw

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1136, 639)
PAIR = tuple(SUPPORT[:2])
DIGITS = [REGIONS.index(s) for s in SUPPORT]
TITLES = (
    (
        "hold",
        "双手托球",
        "掌心和拇指留有空隙。六根手指能否托住球，要分开看每个指尖的法向力。",
    ),
    (
        "normal",
        "指尖和球面贴合吗",
        "圆圈标出球面投影。剖面沿碰撞法线量距离，负值代表软接触中的重叠。",
    ),
    (
        "guide",
        "左手撤离，右手继续推球",
        "两侧取自同一时刻。小圆圈标出指尖在球面上的投影，曲线是整只手的法向力之和。",
    ),
    (
        "separate",
        "篮球离开右手",
        "通过球速变化和重力反推接触力，逐步核对求解器记录。离手后，球继续自由飞行。",
    ),
)


def schedule(hands):
    force = hands["hands"]
    ends = [int(np.flatnonzero(x > arena.court.EPS_N)[-1]) + 1 for x in force.T]
    if not 830 < ends[0] < ends[1] < 1160:
        raise ValueError("Unexpected handoff in the chosen shot")
    # The exact last loaded step and the first free one both appear, including on a pause.
    flow = (
        (0, 992, 4, [396]),
        (312, 1068, 2, [400, 880]),
        (890, ends[1] + 36, 1, [ends[0] - 1, ends[0], ends[1] - 1]),
        (ends[1] - 80, ends[1] + 116, 1, [ends[1]]),
    )
    chapters = []
    offset = 0
    for (name, title, note), (a, b, s, holds) in zip(TITLES, flow, strict=True):
        if not 0 <= a < b <= len(force) or not set(holds).issubset(range(a, b, s)):
            raise ValueError("Invalid native hand-motion schedule")
        seq = []
        for t in range(a, b, s):
            repeat = 1
            if t in holds:
                repeat = 66 if t != ends[0] - 1 else 24
            seq.append((t, repeat))
        count = sum(q for _, q in seq)
        first_pause = offset + sum(q for t, q in seq if t < holds[0])
        chapters.append(
            dict(
                name=name,
                title=title,
                note=note,
                first=offset,
                stop=offset + count,
                focus=first_pause,
                stride=s,
                frames=seq,
            )
        )
        offset += count
    return chapters, offset


def section_chart(d, x, y, p, unit_name, load):
    # X is in mm in the tangent direction. The vertical axis is rescaled
    # explicitly so a submillimetre gap is visible on a phone display.
    val = p.visible_mm
    label = "射线未穿过" if val is None else f"{val:+.3f} mm"
    text(d, x, y, unit_name, 27)
    number(
        d, x + 580, y, f"{load:.3f} N", 25, MINT if load > THRESHOLD_N else FADED, "rm"
    )
    left, top = x + 70, y + 36
    width, height = 502, 155
    d.rectangle((left, top, left + width, top + height), fill="#071822")
    lo = min(-1.2, p.collider_mm - 0.15)
    hi = max(1.65, p.collider_mm + 1.65)

    def v(z):
        return top + height * (hi - z) / (hi - lo)

    xx = (p.x - p.x[0]) / (p.x[-1] - p.x[0]) * width
    plot = Image.new("RGB", (width + 1, height + 1), "#071822")
    pen = ImageDraw.Draw(plot)
    for u in (0, 0.25, 0.5, 0.75, 1):
        pen.line(
            (u * width, 0, u * width, height), fill=FADED if u == 0.5 else RULE, width=1
        )
    for zz, tint in ((p.ball, APRICOT), (p.shell, WHITE), (p.tip, MINT)):
        z = np.asarray(zz)
        pairs = np.column_stack((xx, v(z) - top))
        mask = np.isfinite(z)
        ids = np.flatnonzero(mask)
        if not len(ids):
            continue
        for group in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1):
            if len(group) < 2:
                continue
            block = [tuple(pairs[i]) for i in group]
            if tint == MINT:
                for i in range(0, len(block), 6):
                    pen.line(block[i : i + 4], fill=tint, width=3)
            else:
                pen.line(block, fill=tint, width=3)
    for value in (hi, 0.0, lo):
        if value == lo and abs(v(lo) - v(0)) < 20:
            continue
        number(d, left - 10, v(value), f"{value:.1f}", 18, FADED, "rm")
    text(d, x, y + 218, "手面", 21, WHITE)
    text(d, x + 65, y + 218, label, 23, WHITE, "mono" if val is not None else "cn")
    text(d, x + 306, y + 218, "碰撞体", 21, MINT)
    number(d, x + 572, y + 218, f"{p.collider_mm:+.3f} mm", 23, MINT, "rm")
    return plot, (left, top)


def circle(d, u, v, r, color):
    d.ellipse((u - r, v - r, u + r, v + r), outline=BG, width=5)
    d.ellipse((u - r, v - r, u + r, v + r), outline=color, width=3)


def callouts(draw, x, y, values, side, max_force):
    tint = APRICOT if side == 0 else MINT
    text(draw, x, y, ("左手", "右手")[side], 27, tint)
    for i, (k, name) in enumerate(zip(DIGITS, ("食指", "中指", "无名指"), strict=True)):
        load = values["distal"][side, k]
        cy = y + 56 + 49 * i
        text(draw, x, cy, name, 24)
        left = x + 102
        bar = left + int(275 * load / max_force)
        draw.rectangle((left, cy - 7, left + 275, cy + 7), fill=RULE)
        draw.rectangle(
            (left, cy - 7, bar, cy + 7), fill=tint if load > THRESHOLD_N else FADED
        )
        number(
            draw,
            x + 574,
            cy,
            f"{load:.3f} N",
            24,
            tint if load > THRESHOLD_N else FADED,
            "rm",
        )
    palm, thumb = values["proximal"][side]
    text(
        draw,
        x,
        y + 210,
        f"掌面间距  {palm:.1f} mm       拇指间距  {thumb:.1f} mm",
        22,
        FADED,
    )


def hand_view(view, state, side, digits):
    return section.frame(
        view,
        state,
        side=side,
        digits=digits,
        angle=-7.0,
        distance=0.153 if side == "right" else 0.174,
        offset=0.009,
    )


def photo(canvas, d, view, spot, hands, t, name, metrics):
    state = hands["qpos"][t]
    color_map = (BLUE, MINT)
    values = {k: a[t] for k, a in hands.items()}
    if name == "normal":
        rgb, points = hand_view(view, state, "right", PAIR)
        canvas.paste(Image.fromarray(rgb), (52, 141))
        text(d, 1248, 179, "球面", 23, APRICOT)
        text(d, 1342, 179, "手面", 23, WHITE)
        text(d, 1433, 179, "碰撞体", 23, MINT)
        text(d, 1818, 179, "剖面宽 10 mm", 21, FADED, anchor="rm")
        snapshots = []
        for j, (name_cn, digit) in enumerate(zip(("食指", "中指"), PAIR, strict=True)):
            normal = hands["distal"][t, 1, DIGITS[j]]
            cut = section.profile(
                view.model,
                view.data,
                "right",
                digit,
                span_mm=5.0,
                samples=161,
                loaded=normal > arena.court.EPS_N,
            )
            col = color_map[j]
            px, py = points[j]
            circle(d, 52 + px, 141 + py, 14, col)
            film.dot(d, (1239, 231 + 272 * j), col, 8)
            chart, location = section_chart(
                d, 1258, 231 + 272 * j, cut, "右手" + name_cn, normal
            )
            canvas.paste(chart, location)
            snapshots.append(
                dict(
                    visible_mm=cut.visible_mm,
                    collider_mm=cut.collider_mm,
                    n=float(normal),
                )
            )
        metrics.append(dict(step=t, index=snapshots[0], middle=snapshots[1]))
        return
    if name == "guide":
        for j, (side, pair) in enumerate(
            (("left", ("ring", "little")), ("right", PAIR))
        ):
            rgb, points = hand_view(view, state, side, pair)
            pic = Image.fromarray(rgb).resize((896, 504), Image.Resampling.LANCZOS)
            x = 52 + 920 * j
            tint = (APRICOT, MINT)[j]
            canvas.paste(pic, (x, 144))
            for u, v in points:
                px = x + round(u * 896 / 1136)
                py = 144 + round(v * 504 / 639)
                if x + 16 < px < x + 880 and 160 < py < 632:
                    circle(d, px, py, 11, tint)
            d.rectangle((x, 648, x + 896, 777), fill=CARD)
            text(d, x + 26, 680, ("左手   /   扶球", "右手   /   推球")[j], 26, tint)
            number(d, x + 872, 680, f"{hands['hands'][t, j]:.3f} N", 28, tint, "rm")
            for p, (k, tag) in enumerate(
                zip(
                    pair,
                    ("无名指", "小指") if j == 0 else ("食指", "中指"),
                    strict=True,
                )
            ):
                load = hands["distal"][t, j, REGIONS.index(k)]
                text(d, x + 26 + 405 * p, 739, tag, 23, FADED)
                number(d, x + 133 + 405 * p, 739, f"{load:.3f} N", 25)
        return
    center = state[36:39].copy()
    goal = hands["qpos"][1060, 36:39]
    if name == "hold":
        center[2] -= 0.04
        cam = (spot.angle + 155, -4, 0.92, center)
    else:
        center = 0.45 * center + 0.55 * goal
        center[2] -= 0.045
        cam = (spot.angle + 42, 7, 0.86, center)
    rgb = view.frame(
        SimpleNamespace(states=hands["qpos"][None]), t, [0], camera=cam, draw_net=False
    )
    canvas.paste(Image.fromarray(rgb), (52, 141))
    if name == "hold":
        for j in range(2):
            callouts(d, 1247, 205 + 273 * j, values, j, hands["distal"].max())
    else:
        text(d, 1246, 198, "竖直方向的接触力", 29)
        for i, (label, value, tint) in enumerate(
            (
                ("左手", values["force"][0, 2], APRICOT),
                ("右手", values["force"][1, 2], MINT),
                ("篮球动量反推", values["inferred"][2], BLUE),
            )
        ):
            text(d, 1246, 281 + 86 * i, label, 24, FADED)
            number(d, 1832, 281 + 86 * i, f"{value:+.4f} N", 28, tint, "rm")
        d.line((1246, 518, 1832, 518), fill=RULE, width=2)
        text(d, 1246, 576, "篮球重力已扣除，向上为正。", 24)
        text(d, 1246, 630, "接触力包含法向力和摩擦力。", 24, FADED)
        text(d, 1246, 683, "离手后，手对球的力应降至零。", 24, FADED)


def panel(d, hands, ch, t):
    n = ch["name"]
    start = ch["frames"][0][0]
    stop = ch["frames"][-1][0] + 1
    if n == "normal":
        labels = ("右手食指", "右手中指")
        colors = (BLUE, MINT)
        data = hands["distal"][:, 1][:, DIGITS[:2]]
    elif n == "separate":
        labels = ("接触力竖直分量", "由球速反推")
        colors = (MINT, BLUE)
        data = np.column_stack(
            [hands["force"][:, :2, 2].sum(axis=-1), hands["inferred"][:, 2]]
        )
    else:
        labels = ("左手法向力之和", "右手法向力之和")
        colors = (APRICOT, MINT)
        data = hands["hands"]
    for j, (label, tint) in enumerate(zip(labels, colors, strict=True)):
        text(d, 54, 840 + 62 * j, label, 23, tint)
        number(d, 435, 840 + 62 * j, f"{data[t, j]:.3f} N", 24, tint, "rm")
    times = np.arange(start, stop) * 0.5
    curves = [(data[start:stop, i], col) for i, col in enumerate(colors)]
    film.trace_panel(
        d,
        (560, 824, 1862, 925),
        times,
        curves,
        t - start,
        ref=0.0 if n == "separate" else None,
        digits=1,
    )


def render(recording, output, *, spot=11, g1=None, preview=False, ffmpeg="ffmpeg"):
    rec, states, _ = arena.load_movie(recording)
    arrays = arena.load_hands(recording, rec, states)
    spot_index = arena.FOCUS.index(spot)
    hands = {k: v[spot_index] for k, v in arrays.items()}
    aim = SPOTS[spot]
    chapters, count = schedule(hands)
    output.mkdir(parents=True, exist_ok=False)
    metrics = []

    def frames():
        with film.camera(g1, *SIZE) as view:
            for i, ch in enumerate(chapters, 1):
                name = ch["name"]
                print(name, ch["first"], ch["stop"], flush=True)
                for j, (t, repeat) in enumerate(ch["frames"]):
                    if preview and repeat == 1 and j not in (0, len(ch["frames"]) - 1):
                        continue
                    rate = "定格" if repeat > 1 else f"1/{40 // ch['stride']} 倍速"
                    heading = (
                        f"{aim.distance:.2f} m     /     {rate}      {0.5 * t:.1f} ms"
                    )
                    canvas, d = film.top(
                        f"ONNX    /    HAND CONTACT     {i:02}   —   04",
                        ch["title"],
                        heading,
                        "指令 500 Hz    /    仿真 2 kHz",
                    )
                    d.rectangle((1214, 141, 1868, 780), fill=CARD)
                    photo(canvas, d, view, aim, hands, t, name, metrics)
                    panel(d, hands, ch, t)
                    film.bottom(d, ch["note"], "固定橡胶手    /    队列 0 ms")
                    if preview or repeat > 1:
                        canvas.save(output / f"{name}-{t}.jpg", quality=95)
                    if not preview:
                        for _ in range(repeat):
                            yield canvas

    if preview:
        list(frames())
        return
    meta = dict(
        kind="g1-onsite-hands",
        recording=file_sha256(recording / "run.json"),
        spot=spot,
        count=count,
        chapters=chapters,
        sections=metrics,
    )
    film.encode(output, frames(), ffmpeg, meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--spot", type=int, choices=arena.FOCUS, default=11)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--g1", type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(p.parse_args()))
