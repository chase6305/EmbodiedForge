"""Show G1 with a moving palm insert, measured slide motion and contact depths."""

import argparse
import copy
import time
from pathlib import Path

import film_g1_cup as movie
import fit_g1_flex as flex
import mujoco as mj
import numpy as np
from g1_fine_film import APRICOT, BG, BLUE, FADED, MINT, RULE, WHITE, dot, number, text
from PIL import Image, ImageDraw

TIMES = [*range(0, 600, 2), *range(600, 1900, 13)]


def series(trace, hand, f):
    steps = np.arange(601) * f // 2
    return np.column_stack(
        [
            trace.pad_n[steps, 1],
            hand.travel[steps] * 1000,
            trace.pad_overlap_m[steps, 1] * 1000,
        ]
    )


def chart(draw, ms, data, reference):
    x0, x1 = 42, 974
    text(draw, x0, 586, "持球阶段   /   前 600 ms", 25)
    text(draw, x1, 586, "灰线为原固定掌垫的接触重叠", 23, FADED, anchor="rm")
    for tick in range(0, 601, 100):
        x = x0 + (x1 - x0) * tick / 600
        draw.line((x, 628, x, 813), RULE, 1)
        number(draw, x, 839, tick, 19, FADED, "mm")
    points = [
        (reference, FADED),
        (data[:, 0], MINT),
        (data[:, 1], BLUE),
        (data[:, 2], APRICOT),
    ]
    for values, color in points:
        line = [(x0 + (x1 - x0) * i / 600, 785 - 40 * v) for i, v in enumerate(values)]
        draw.line(line, color, 3)
        if ms <= 600:
            dot(draw, line[ms], color, 6)
    if ms <= 600:
        x = x0 + (x1 - x0) * ms / 600
        draw.line((x, 617, x, 812), WHITE, 2)
    text(draw, 1042, 586, "当前读数" if ms <= 600 else "持球阶段峰值", 26)
    for j, (name, unit) in enumerate(
        (
            ("原垫重叠", "mm"),
            ("掌垫法向力", "N"),
            ("回缩行程", "mm"),
            ("新垫重叠", "mm"),
        )
    ):
        values, color = points[j]
        value = values[ms] if ms <= 600 else values.max()
        y = 644 + j * 57
        text(draw, 1042, y, name, 25, color)
        number(draw, 1568, y, f"{value:.2f} {unit}", 27, WHITE, "rm")
    text(draw, 32, 875, "掌垫沿法向被动滑动。回缩行程与球面重叠量分别测量。", 20, FADED)


def clip(exp, base, policy, g1, index, case, *, wide=False, preview=False, pause=0):
    style, left, t, f = case
    result, tr, h = flex.evaluate(exp, policy, case)
    print(index, result["states_sha256"], flush=True)
    hand = copy.copy(h)
    _, cfg = flex.fit.wrist.court.parameters(t)
    m = hand.build(hand.actor.model(), cfg, "original", 1)
    angles = np.vstack((np.zeros(2), h.angle))
    if wide:
        yield from movie.wide_shot(
            g1, case, hand, m, tr, angles, preview, pause, travel=h.travel
        )
        return
    _, old, _ = flex.fit.evaluate(exp, base.parent, base, case, "steady")
    data = series(tr, h, f)
    reference = old.pad_overlap_m[np.arange(601) * f // 2, 1] * 1000
    with movie.film.camera(g1, 504, 456, radius=t["radius"]) as view:
        groups = view.model.geom_group.copy()
        pair = movie.camera_pair(view, m, hand, show_pad=True)
        for ms in [160, 526, 1354] if preview else TIMES:
            k = ms * f // 2
            pose = tr.states[k, :43]
            im = Image.new("RGB", movie.SIZE, BG)
            draw = ImageDraw.Draw(im)
            title = ("左手" if left else "右手") + movie.NAMES[style]
            text(
                draw,
                26,
                43,
                f"{title}   /   {t['spot']['distance']:.2f} m    ·    #{index}",
                32,
            )
            text(
                draw,
                1572,
                43,
                f"G1    /    被动掌垫     {ms:04d} ms",
                26,
                FADED,
                anchor="rm",
            )
            if ms < 1020:
                for j, frame in enumerate(
                    pair(pose, angles[k], compression=h.travel[k])
                ):
                    x = 548 + j * 522
                    im.paste(frame, (x, 85))
                    movie.panel(draw, x, ("随动手模", "碰撞体")[j])
                view.model.geom_group[:] = groups
            else:
                view.data.qpos[:] = pose
                mj.mj_forward(view.model, view.data)
                im.paste(movie.court(view, t, tr.net[k], close=True), (548, 85))
                movie.panel(draw, 548, "篮圈与球网")
                movie.card(draw, result)
            im.paste(movie.court(view, t, tr.net[k]), (26, 85))
            movie.panel(draw, 26, "全场轨迹")
            chart(draw, ms, data, reference)
            yield im
            if pause:
                time.sleep(pause)


LIMIT_CASES = (193, 602, 872)


def frames(exp, base, policy, g1, *, limits=False, **kwargs):
    cases = list(flex.trials("fresh" if limits else "new"))
    for i in LIMIT_CASES if limits else movie.CASES:
        yield from clip(exp, base, policy, g1, i, cases[i], **kwargs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "cup", "policy", "g1", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--pause", type=float, default=0)
    p.add_argument("--court", action="store_true")
    p.add_argument(
        "--limits",
        action="store_true",
        help="Show minimum palm load, maximum pad overlap and deepest loaded digit mesh sample in the fresh suite",
    )
    args = p.parse_args()
    exp = flex.fit.wrist.Experiment(args.bundle, args.models, args.queue)
    base = flex.fit.load_policy(exp, args.wrist, args.cup)
    model = flex.load(base, args.cup, args.policy)
    args.output.mkdir()
    stream = frames(
        exp, base, model, args.g1, wide=args.court, pause=args.pause, limits=args.limits
    )
    movie.film.encode_frames(args.output, 50, args.ffmpeg, stream, movie.SIZE)
