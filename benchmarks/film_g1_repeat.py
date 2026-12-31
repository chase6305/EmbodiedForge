"""Compare a low-arc shot with and without an earlier eight-shot calibration."""

import argparse
import json
import time
from pathlib import Path

import calibrate_g1_repeat as repeat
import film_g1_cup as movie
import fit_g1_cup as fit
import mujoco as mj
import numpy as np
from g1_fine_film import APRICOT, BG, FADED, MINT, RULE, WHITE, number, text
from PIL import Image, ImageDraw

TIMES = [
    *range(0, 400, 8),
    *range(400, 620, 2),
    *range(620, 1220, 10),
    *range(1220, 1570),
    *range(1570, 1870, 5),
]


def frames(exp, policy, g1, row, pause):
    case = list(repeat.blocks("repeat"))[1][19]
    _, _, trial, f = case
    _, cfg = fit.wrist.court.parameters(trial)
    shots = []
    for key, trim in (("before", 0.0), ("after", row["trim_mm"])):
        result, tr, h = fit.run(
            exp,
            policy.parent,
            case,
            fit.wrist.inputs(case) @ policy.load,
            correction=repeat.correction(policy, trim),
            net=True,
        )
        if result["states_sha256"] != row[key]["states_sha256"]:
            raise ValueError("Calibration record does not match the simulated shot")
        shots.append((result, tr, np.vstack([np.zeros(2), h.angle])))
    hand = fit.cup.CupFingers(h.actor, None)
    model = hand.build(h.actor.model(), cfg, "original", 1)
    with movie.film.camera(g1, 760, 558, radius=trial["radius"]) as view:
        groups = view.model.geom_group.copy()
        pair = movie.camera_pair(view, model, hand, show_pad=True)
        for ms in TIMES:
            k = ms * f // 2
            im = Image.new("RGB", movie.SIZE, BG)
            draw = ImageDraw.Draw(im)
            text(
                draw,
                32,
                44,
                "右手低弧线    /    同一站位与扰动    ·    2.60 m",
                32,
                WHITE,
            )
            number(draw, 1568, 44, f"{ms:04d} ms", 28, FADED, "rm")
            for i, (result, tr, angles) in enumerate(shots):
                x = 32 + 776 * i
                color = (APRICOT, MINT)[i]
                title = ("校准前", "前八投校准后")[i]
                text(draw, x, 111, title, 27, color)
                text(
                    draw,
                    x + 760,
                    111,
                    f"离球  {result['release_ms']:.1f} ms",
                    23,
                    FADED,
                    anchor="rm",
                )
                pose = tr.states[k, :43]
                if 400 <= ms < 620:
                    frame = next(pair(pose, angles[k]))
                    view.model.geom_group[:] = groups
                else:
                    view.data.qpos[:] = pose
                    mj.mj_forward(view.model, view.data)
                    frame = movie.court(view, trial, tr.net[k], close=ms >= 1220)
                im.paste(frame, (x, 144))
                text(
                    draw,
                    x,
                    748,
                    "触圈入网" if result["rim_contact"] else "未触圈入网",
                    29,
                    color,
                )
                text(
                    draw,
                    x + 760,
                    748,
                    f"前向偏差   {result['free_forward_mm']:+.1f} mm",
                    26,
                    WHITE,
                    anchor="rm",
                )
                draw.line((x, 793, x + 760, 793), RULE, width=4)
                draw.line((x, 793, x + 760 * ms / TIMES[-1], 793), color, width=4)
            text(
                draw,
                32,
                849,
                "MuJoCo 仿真    /    50 Hz 球心采样    ·    每轴噪声标准差 5 mm",
                24,
                FADED,
            )
            text(draw, 1568, 849, "两侧同步慢放", 24, FADED, anchor="rm")
            yield im
            if pause:
                time.sleep(pause)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "bundle",
        "models",
        "queue",
        "wrist",
        "policy",
        "g1",
        "records",
        "output",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--pause", type=float, default=0)
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()
    with args.records.open() as file:
        row = next(
            r for r in map(json.loads, file) if r["station"] == 1 and r["shot"] == 19
        )
    exp = fit.wrist.Experiment(args.bundle, args.models, args.queue)
    policy = fit.load_policy(exp, args.wrist, args.policy)
    args.output.mkdir()
    movie.film.encode_frames(
        args.output,
        50,
        args.ffmpeg,
        frames(exp, policy, args.g1, row, args.pause),
        movie.SIZE,
    )
