"""Slow motion at the solver's native 0.5 ms clock, including zero-force contact."""

import argparse
from pathlib import Path

import audit_g1_fine_detach as constraints
import audit_g1_fine_distance as survey
import g1_fine_film as film
import g1_finger_section as section
import numpy as np
import render_g1_fine_hands as close
from g1_fine_film import APRICOT, CARD, FADED, MINT, WHITE, text
from PIL import Image

from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.hashing import file_sha256

LABELS = ("食指", "中指", "无名指", "小指", "拇指")
REPEAT = 4
FREEZE = 40


def schedule(report, hand, gaps):
    """Select the deepest overlap after unloading, then each hand's last tip."""
    event = report["after_deepest"]
    if not event:
        raise ValueError("No residual overlap after the last force")
    spot = event["spot"]
    first = SIDES.index(event["side"]), survey.DIGITS.index(event["digit"])
    forces = hand["distal"][spot][..., survey.INDEX]
    times = np.arange(len(forces))
    last = np.where(forces > close.arena.court.EPS_N, times[:, None, None], -1).max(0)
    order = [first]
    for side in range(2):
        key = side, int(last[side].argmax())
        if key not in order:
            order.append(key)
    offset, chapters = 0, []
    for side, digit in order:
        stop = int(last[side, digit]) + 1
        mesh = gaps[spot, :, side, digit, 0]
        crosses = np.flatnonzero((times >= stop) & (mesh > 0))
        if not stop or not len(crosses) or digit == 4:
            raise ValueError("Expected a loaded long finger and a visible separation")
        clear = int(crosses[0])
        hold = {stop, clear}
        if (side, digit) == first:
            worst = int(round(2 * event["ms"]))
            if worst < stop or mesh[worst] != event["mesh_mm"]:
                raise ValueError("Unmatched post-contact sample")
            hold.add(worst)
        ticks = range(stop - 12, max(clear + 9, stop + 20))
        if ticks.start < 0 or ticks.stop > len(forces):
            raise ValueError("Short clip around separation")
        frames = [(t, REPEAT + FREEZE * (t in hold)) for t in ticks]
        count = sum(n for _, n in frames)
        label = ("左手" if side == 0 else "右手") + LABELS[digit]
        chapters.append(
            dict(
                title=label,
                spot=spot,
                side=side,
                digit=digit,
                first=offset,
                stop=offset + count,
                focus=offset + (stop - ticks.start) * REPEAT,
                unloaded=stop,
                separated=clear,
                frames=frames,
            )
        )
        offset += count
    return chapters, offset


def frame(view, hand, gaps, data, chapter, tick, paused):
    s, i, j = (chapter[k] for k in ("spot", "side", "digit"))
    side, digit = SIDES[i], survey.DIGITS[j]
    point = (s, tick, i, j)
    mesh, pad = gaps[point]
    force = data["normal_n"][point]
    speed = data["speed_m_s"][point] * 1000
    state = data["state"][point]
    label = chapter["title"]
    if tick < chapter["unloaded"]:
        event = "卸力前"
    elif mesh <= 0:
        event = "已卸力，手模仍与球重叠"
    else:
        event = "手模与球已经分开"
    status = "定格" if paused else f"1/{40 * REPEAT} 倍速"
    picture, d = film.top(
        f"G1    /    SEPARATION     {s + 1:02}    {SPOTS[s].name}",
        label + "    /    " + event,
        f"{status}     /     {tick / 2:g} ms",
        "接触复算    /    步长 0.5 ms",
    )
    digits = ("ring", "little") if j >= 2 else ("index", "middle")
    image, points = close.hand_view(view, hand["qpos"][s, tick], side, digits)
    picture.paste(Image.fromarray(image), (52, 141))
    x, y = points[digits.index(digit)]
    close.circle(d, 52 + x, 141 + y, 15, APRICOT)
    profile = section.profile(
        view.model,
        view.data,
        side,
        digit,
        span_mm=5,
        loaded=force > close.arena.court.EPS_N,
    )
    if not np.isclose(profile.collider_mm, pad, rtol=0, atol=1e-7):
        raise ArithmeticError("Render contact shape does not match the solver")
    text(d, 1235, 170, "球面", 23, APRICOT)
    text(d, 1332, 170, "手模", 23, WHITE)
    text(d, 1435, 170, "碰撞体", 23, MINT)
    text(d, 1845, 170, "剖面宽 10 mm", 21, FADED, anchor="rm")
    graph, at = close.section_chart(d, 1240, 231, profile, "沿碰撞法线量取", force)
    picture.paste(graph, at)
    d.rounded_rectangle((1218, 502, 1868, 780), 12, fill=CARD)
    rows = [
        ("手模最近距离", f"{mesh:+.4f} mm", WHITE),
        (
            "指尖碰撞体的法向速度",
            f"{speed:+.2f} mm/s" if state >= 0 else "无接触",
            MINT,
        ),
        ("左手法向力之和", f"{hand['hands'][s, tick, 0]:.3f} N", APRICOT),
        ("右手法向力之和", f"{hand['hands'][s, tick, 1]:.3f} N", APRICOT),
    ]
    for k, (tag, value, color) in enumerate(rows):
        y = 546 + k * 64
        text(d, 1244, y, tag, 25, FADED)
        text(d, 1842, y, value, 28, color, "cn" if value == "无接触" else "mono", "rm")
    times = np.array([t for t, _ in chapter["frames"]])
    ix = int(tick - times[0])
    for x, tag, values, color in (
        (52, "该指尖法向力    /    N", data["normal_n"][s, times, i, j], MINT),
        (972, "手模最近距离    /    mm", gaps[s, times, i, j, 0], WHITE),
    ):
        text(d, x, 817, tag, 22, color)
        film.trace_panel(
            d,
            (x + 80, 849, x + 888, 928),
            times / 2,
            [(values, color)],
            ix,
            ref=0,
            digits=2,
            dots=True,
        )
    film.bottom(
        d,
        "距离为负表示几何重叠。法向速度为正表示正在分离。手模最近点可能在剖面之外。",
        f"卸力 {chapter['unloaded'] / 2:g} ms    /    分开 {chapter['separated'] / 2:g} ms",
    )
    return picture


def render(folder, distances, output, *, g1=None, preview=False, ffmpeg="ffmpeg"):
    gaps, report = survey.checked(folder, distances)
    solver, _ = constraints.checked(folder, distances, distances / "solver", gaps)
    _, hand = survey.inputs(folder)
    chapters, count = schedule(report, hand, gaps)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        with film.camera(g1, *close.SIZE) as view:
            for k, chapter in enumerate(chapters):
                for tick, repeat in chapter["frames"]:
                    stop = repeat > REPEAT
                    if preview and not stop and tick != chapter["unloaded"] - 1:
                        continue
                    image = frame(view, hand, gaps, solver, chapter, tick, stop)
                    if stop or preview:
                        image.save(output / f"{k + 1:02}-{tick}.jpg", quality=94)
                    if not preview:
                        for _ in range(repeat):
                            yield image
                print(chapter["title"], chapter["stop"], flush=True)

    if preview:
        list(frames())
        return
    meta = dict(
        kind="g1-tip-separation",
        recording=file_sha256(folder / "run.json"),
        distances=file_sha256(distances / "run.json"),
        solver=file_sha256(distances / "solver/run.json"),
        count=count,
        chapters=chapters,
    )
    film.encode(output, frames(), ffmpeg, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "distances", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    render(**vars(parser.parse_args()))
