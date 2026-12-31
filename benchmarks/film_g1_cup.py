"""Synchronized court, moving rubber fingers and collision geometry for four shots."""

import argparse
import time
from pathlib import Path

import fit_g1_cup as fit
import g1_fine_film as film
import mujoco as mj
import numpy as np
from film_g1_wrist_surface import MovingTips, camera_pair
from g1_fine_film import APRICOT, BG, BLUE, FADED, MINT, RULE, WHITE, number, text
from PIL import Image, ImageDraw

from embodiedforge.basketball.hand_geometry import region
from embodiedforge.basketball.view import CORD_RADIUS, CORDS, _line

SIZE = 1600, 900
CASES = (8, 16, 61, 43)
NAMES = dict(base="标准", high="高弧线", spin="加强后旋", direct="低弧线")
TIMES = [
    *range(0, 400, 5),
    *range(400, 610),
    *range(610, 1050, 4),
    *range(1050, 1850, 8),
]


def court(view, t, knots, *, close=False, insert=None):
    data = view.data
    c = view.camera
    if close:
        c.lookat[:] = [0, 0, 3.05]
        c.distance = 1.68
        c.azimuth = 58
        c.elevation = -11
    else:
        c.lookat[:] = [*(data.qpos[:2] * 0.48), 1.88]
        c.azimuth = t["spot"]["angle"] + 72
        c.elevation = -8
        c.distance = 7.15
        if insert is not None:
            c.lookat[2] = 1.98
            c.distance = 6.78
            c.elevation = -6
            c.azimuth = t["spot"]["angle"] + 86
    view.renderer.update_scene(data, camera=c, scene_option=view.options)
    scene = view.renderer.scene
    scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = False
    if insert is not None:
        pos, axis, radius = insert
        _line(scene, (pos - axis, pos + axis), radius, (0.96, 0.73, 0.31, 1.0), 0.2)
    for u, w in CORDS:
        _line(scene, (knots[u], knots[w]), CORD_RADIUS, (0.87, 0.87, 0.79, 0.91), 0.23)
    return Image.fromarray(view.renderer.render())


def panel(draw, x, label):
    draw.rounded_rectangle((x + 14, 103, x + 188, 145), 7, fill=BG)
    text(draw, x + 27, 124, label, 23)


def card(draw, r):
    text(draw, 1100, 138, "出手数据", 29, MINT)
    for j, (label, value) in enumerate(
        (
            ("离手时刻", f"{r['release_ms']:.1f} ms"),
            ("离手高度", f"{r['release_height_m']:.2f} m"),
            ("出手速度", f"{r['release_speed_m_s']:.2f} m/s"),
            ("后旋", f"{r['backspin_rad_s']:.2f} rad/s"),
            ("掌垫至少 1 N", f"{r['pad_ms']:.1f} ms"),
        )
    ):
        y = 210 + j * 64
        text(draw, 1100, y, label, 25, FADED)
        number(draw, 1545, y, value, 25, WHITE, "rm")


def chart(draw, ms, loads, angles, release):
    x0, x1 = 43, 1000
    for j, (label, values, color) in enumerate(
        zip(("食指", "中指", "掌垫"), loads.T, (MINT, BLUE, APRICOT), strict=True)
    ):
        y = 636 + j * 76
        text(draw, 1071, y, label, 26, color)
        number(draw, 1340, y, f"{values[ms]:.2f} N", 26, WHITE, "rm")
        if j < 2:
            number(draw, 1567, y, f"{angles[ms, j]:+.2f}°", 26, WHITE, "rm")
        else:
            text(draw, 1567, y, "法向力", 22, FADED, anchor="rm")
    text(draw, x0, 588, "接触力   /   0 – 600 ms", 24)
    text(draw, x1, 588, "掌垫曲线放大 5 倍", 22, APRICOT, anchor="rm")
    for tick in range(0, 601, 100):
        x = x0 + (x1 - x0) * tick / 600
        draw.line((x, 623, x, 777), fill=RULE, width=1)
        number(draw, x, 800, str(tick), 18, FADED, "mm")
    for j, col in enumerate((MINT, BLUE, APRICOT)):
        curve = loads[:601, j] * (5 if j == 2 else 1)
        draw.line(
            [(x0 + (x1 - x0) * k / 600, 777 - 4 * v) for k, v in enumerate(curve)],
            fill=col,
            width=3,
        )
    for t, color in ((release, FADED), (ms, WHITE)):
        if t > 600:
            continue
        x = x0 + (x1 - x0) * t / 600
        draw.line((x, 622, x, 777), fill=color, width=2)
    text(
        draw,
        30,
        857,
        "金色为附加掌垫    ·    角度来自仿真关节    ·    白线为当前时刻，灰线为离手时刻",
        23,
        FADED,
    )
    text(draw, 1568, 857, f"离球   {release:.1f} ms", 25, WHITE, anchor="rm")


def wide_shot(g1, case, hand, m, tr, angles, preview, pause, *, travel=None):
    """One fixed full-court camera for the entire 1.9 second shot."""
    style, left, t, f = case
    d = mj.MjData(m)
    pad = m.geom(hand.side + "_palm_pad").id
    with film.camera(g1, *SIZE, radius=t["radius"]) as view:
        tips = MovingTips(view, m, hand.side)
        times = [0, 520, 940, 1520] if preview else range(0, 1900, 20)
        for ms in times:
            k = ms * f // 2
            pose = tr.states[k, :43]
            d.qpos[hand.qids] = pose
            d.qpos[hand.q] = angles[k]
            if travel is not None:
                d.qpos[hand.slider] = travel[k]
            mj.mj_fwdPosition(m, d)
            tips.pose(d)
            view.data.qpos[:] = pose
            mj.mj_forward(view.model, view.data)
            pos = d.geom_xpos[pad]
            axis = d.geom_xmat[pad].reshape(3, 3)[:, 2] * m.geom_size[pad, 1]
            im = court(view, t, tr.net[k], insert=(pos, axis, m.geom_size[pad, 0]))
            draw = ImageDraw.Draw(im)
            draw.rounded_rectangle((30, 28, 450, 98), 10, fill=BG)
            title = ("左手" if left else "右手") + NAMES[style]
            text(draw, 51, 63, title, 32, WHITE)
            number(draw, 421, 63, f"{t['spot']['distance']:.2f} m", 29, MINT, "rm")
            yield im
            if pause:
                time.sleep(pause)


def clip(exp, policy, g1, case, index, *, preview=False, pause=0, wide=False):
    style, left, t, f = case
    result, tr, h = fit.evaluate(exp, policy.parent, policy, case, "cup")
    print(index, result["states_sha256"], flush=True)
    hand = fit.cup.CupFingers(h.actor, None)
    _, cfg = fit.wrist.court.parameters(t)
    m = hand.build(h.actor.model(), cfg, "original", 1)
    if wide:
        yield from wide_shot(
            g1, case, hand, m, tr, np.vstack([np.zeros(2), h.angle]), preview, pause
        )
        return
    steps = np.arange(1851) * f // 2
    angles = np.vstack([np.zeros(2), h.angle])[steps]
    loads = np.column_stack(
        [
            tr.distal_n[steps, 1][:, [region("index"), region("middle")]],
            tr.pad_n[steps, 1],
        ]
    )
    degrees = np.degrees(angles)
    degrees[abs(degrees) < 0.005] = 0.0
    with film.camera(g1, 504, 456, radius=t["radius"]) as view:
        groups = view.model.geom_group.copy()
        pair = camera_pair(view, m, hand, show_pad=True)
        for ms in [150, 510, 745, 1390] if preview else TIMES:
            k = steps[ms]
            im = Image.new("RGB", SIZE, BG)
            draw = ImageDraw.Draw(im)
            title = ("左手" if left else "右手") + NAMES[style]
            text(
                draw,
                27,
                43,
                f"{title}    /    {t['spot']['distance']:.2f} m    ·    #{index}",
                32,
            )
            text(
                draw,
                1572,
                43,
                f"G1    /    MuJoCo      {ms:04d} ms",
                26,
                FADED,
                anchor="rm",
            )
            if ms < 1050:
                for j, frame in enumerate(pair(tr.states[k, :43], angles[ms])):
                    x = 548 + j * 522
                    im.paste(frame, (x, 85))
                    panel(draw, x, ("随动手模", "碰撞体")[j])
                # Restore visual groups before drawing the full court.
                view.model.geom_group[:] = groups
            else:
                view.data.qpos[:] = tr.states[k, :43]
                mj.mj_forward(view.model, view.data)
                im.paste(court(view, t, tr.net[k], close=True), (548, 85))
                panel(draw, 548, "篮圈与球网")
                card(draw, result)
            im.paste(court(view, t, tr.net[k]), (26, 85))
            panel(draw, 26, "全场轨迹")
            chart(draw, ms, loads, degrees, result["release_ms"])
            yield im
            if pause:
                time.sleep(pause)


def frames(exp, policy, g1, **kwargs):
    cases = list(fit.trials("new"))
    for index in CASES:
        yield from clip(exp, policy, g1, cases[index], index, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "policy", "g1", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--pause", type=float, default=0)
    parser.add_argument(
        "--court", action="store_true", help="Render only the full court at real speed"
    )
    args = parser.parse_args()
    exp = fit.wrist.Experiment(args.bundle, args.models, args.queue)
    policy = fit.load_policy(exp, args.wrist, args.policy)
    args.output.mkdir()
    stream = frames(exp, policy, args.g1, pause=args.pause, wide=args.court)
    film.encode_frames(args.output, 50, args.ffmpeg, stream, SIZE)
