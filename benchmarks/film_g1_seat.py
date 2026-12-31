"""Side-by-side force and motion for three simulated G1 palm mounts."""

import argparse
import copy
import time
from pathlib import Path

import film_g1_cup as film
import fit_g1_seat as seat
import mujoco as mj
import numpy as np
from g1_fine_film import APRICOT, BG, BLUE, FADED, MINT, RULE, WHITE, dot, number, text
from PIL import Image, ImageDraw

INDICES = (954, 845, 468, 397)
TIMES = (*range(0, 640, 2), *(640 + 15 * i for i in range(80)))
TITLES = ("原滑轨", "9 号  /  均衡", "90 号  /  加强承重")
COLORS = (BLUE, MINT, APRICOT)


def scene(exp, policy, case, mount):
    r, tr, h = seat.evaluate(exp, policy, case, mount, balance=mount == 9)
    print(mount, r["states_sha256"], flush=True)
    hand = copy.copy(h)
    _, cfg = seat.fit.wrist.court.parameters(case[2])
    m = hand.build(hand.actor.model(), cfg, "original", 1)
    angles = np.vstack((np.zeros(2), h.angle))
    return r, tr, h, hand, m, angles


def plot(draw, x, ms, force, color):
    for tick in (0, 200, 400, 600):
        u = x + 22 + tick * 0.72
        draw.line((u, 648, u, 793), RULE, 1)
        number(draw, u, 817, tick, 18, FADED, "mm")
    for val in (0, 1, 3):
        y = 793 - val * 36
        draw.line((x + 22, y, x + 482, y), FADED if val == 1 else RULE, 1)
        number(draw, x + 10, y, val, 17, FADED, "mm")
    line = [(x + 22 + i * 1.44, 793 - v * 36) for i, v in enumerate(force)]
    draw.line(line, color, 3)
    if ms < 640:
        u, y = line[ms // 2]
        draw.line((u, 645, u, 798), WHITE, 1)
        dot(draw, (u, y), color, 6)


def clip(exp, policies, g1, case, index, *, court=False, physical=False, pause=0):
    style, left, t, f = case
    if court:
        _, tr, h, hand, m, angles = scene(exp, policies[9], case, 9)
        yield from film.wide_shot(
            g1, case, hand, m, tr, angles, False, pause, travel=h.travel
        )
        return
    shots = [scene(exp, policies[k], case, k) for k in (0, 9, 90)]
    with film.film.camera(g1, 504, 352, radius=t["radius"]) as view:
        groups = view.model.geom_group.copy()
        cameras = [
            film.camera_pair(view, m, hand, show_pad=True)
            for _, _, _, hand, m, _ in shots
        ]
        curves = [tr.pad_n[: 320 * f : f, 1] for _, tr, *_ in shots]
        for ms in TIMES:
            k = ms * f // 2
            im = Image.new("RGB", film.SIZE, BG)
            draw = ImageDraw.Draw(im)
            title = ("左手" if left else "右手") + film.NAMES[style]
            text(
                draw,
                26,
                40,
                f"{title}   /   {t['spot']['distance']:.2f} m   ·   #{index}",
                32,
            )
            text(
                draw,
                1570,
                40,
                f"初始球心相同   /   {ms:04d} ms",
                26,
                FADED,
                anchor="rm",
            )
            for j, (r, tr, h, _hand, _m, angles) in enumerate(shots):
                x = 26 + j * 522
                color = COLORS[j]
                text(draw, x, 97, TITLES[j], 26, color)
                number(draw, x + 500, 97, f"{r['pad_ms']:.1f} ms", 26, WHITE, "rm")
                pose = tr.states[k, :43]
                if ms < 990:
                    views = cameras[j](pose, angles[k], compression=h.travel[k])
                    frame = next(views)
                    if physical:
                        frame = next(views)
                    view.model.geom_group[:] = groups
                else:
                    view.data.qpos[:] = pose
                    mj.mj_forward(view.model, view.data)
                    frame = film.court(view, t, tr.net[k], close=True)
                im.paste(frame, (x, 130))
                for n, (label, val) in enumerate(
                    [
                        ("掌垫法向力", f"{tr.pad_n[k, 1]:.3f} N"),
                        ("滑轨回缩", f"{h.travel[k] * 1000:.2f} mm"),
                        ("球面重叠", f"{tr.pad_overlap_m[k, 1] * 1000:.2f} mm"),
                    ]
                ):
                    y = 515 + n * 46
                    text(draw, x, y, label, 24, FADED)
                    number(draw, x + 500, y, val, 26, color if n == 0 else WHITE, "rm")
                plot(draw, x, ms, curves[j], color)
            text(
                draw,
                30,
                871,
                "曲线为掌垫法向力（N），横轴为时间（ms）。各栏右上角是整投达到 1 N 的累计时长。",
                23,
                FADED,
            )
            yield im
            if pause:
                time.sleep(pause)


def frames(exp, policies, g1, **options):
    cases = list(seat.trials("blind"))
    for i in INDICES:
        yield from clip(exp, policies, g1, cases[i], i, **options)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "bundle",
        "models",
        "queue",
        "wrist",
        "cup",
        "flex",
        "folder",
        "g1",
        "output",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("--pause", type=float, default=0)
    view = p.add_mutually_exclusive_group()
    view.add_argument("--court", action="store_true")
    view.add_argument("--physical", action="store_true")
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()
    exp = seat.fit.wrist.Experiment(args.bundle, args.models, args.queue)
    base = seat.fit.load_policy(exp, args.wrist, args.cup)
    policies = {
        j: seat.load(
            base, args.cup, args.folder / f"seat-{j}.npz" if j else args.flex, j
        )
        for j in (0, 9, 90)
    }
    args.output.mkdir()
    stream = frames(
        exp,
        policies,
        args.g1,
        court=args.court,
        physical=args.physical,
        pause=args.pause,
    )
    film.film.encode_frames(args.output, 50, args.ffmpeg, stream, film.SIZE)
