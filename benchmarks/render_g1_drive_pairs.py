"""Re-run and film an improvement and a regression from a paired G1 test."""

import argparse
import shutil
from contextlib import closing
from itertools import groupby
from pathlib import Path

from evaluate_g1_drive_transfer import LABELS, verified_pairs
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SOFT, result, text

from embodiedforge.basketball.motion import STEPS, Spot
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
CW, CH = 906, 742
TOP = 164


def frame(view, report, case, k, close):
    i, trial, records = case
    spot = Spot(**trial["spot"])
    canvas = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(canvas, "RGBA")
    text(draw, (30, 51), "同一条件下的两次投篮", 42)
    text(draw, (540, 55), f"样本 {i:04}   /   {spot.distance:.2f} m", 28, SOFT)
    text(
        draw,
        (1890, 53),
        "篮圈近景    0.2×" if close else "全程回放    0.5×",
        28,
        MINT,
        anchor="rm",
    )
    if "radius" in trial:
        text(draw, (1040, 55), f"半径  {1000 * trial['radius']:.2f} mm", 27, PALE)
    side = -1 if spot.angle > 0 else 1
    if close:
        camera = (side * 52, -18, 2.37, [0, 0, 3.03])
    else:
        camera = (spot.angle + side * 82, -6, 6.98, [*(spot.origin * 0.44), 1.82])
    for j, (label, record) in enumerate(zip(LABELS, records, strict=True)):
        x = 30 + j * (W - CW - 60)
        color = (AMBER, MINT)[j]
        rgb = view.frame(record, k, [0], camera=camera, traces=not close)
        canvas.paste(Image.fromarray(rgb), (x, TOP))
        draw.rectangle((x, TOP - 5, x + CW - 1, TOP - 1), fill=color)
        title = report["labels"][j]
        text(draw, (x, 123), title, 28, color)
        n = report[label]["valid_swishes"]
        text(
            draw,
            (x + CW, 123),
            f"合规空心总计   {n} / {report['trials']}",
            24,
            PALE,
            anchor="rm",
        )
        shot = record.shots[0]
        if k >= 794:
            word, tint = result(shot)
            if not shot["swish"] and shot["rim_contact"]:
                word, tint = ("碰筐命中", AMBER) if shot["made"] else ("碰筐未中", RED)
            draw.rounded_rectangle(
                (x + 18, TOP + 16, x + 198, TOP + 74), 8, fill=(7, 19, 31, 236)
            )
            text(draw, (x + 108, TOP + 44), word, 28, tint, anchor="mm")
        delta = shot["free_radial_cm"]
        value = (
            "—" if k * DT < shot["release_s"] or delta is None else f"{delta:.2f} cm"
        )
        text(draw, (x, 954), "出手外推偏心距", 25, SOFT)
        text(draw, (x + 215, 955), value, 29, PALE, "mono")
        text(
            draw, (x + CW, 954), f"{round(k * 1000 * DT):04} ms", 26, SOFT, "mono", "rm"
        )
        draw.rectangle((x, 990, x + CW - 1, 993), fill="#233849")
        draw.rectangle((x, 990, x + round((CW - 1) * k / STEPS), 993), fill=color)
    motor = trial["dynamics"]
    params = (
        f"球重  {trial['mass'] * 1000:.0f} g      摩擦系数  {trial['friction']:.3f}      "
        f"指令延迟  {round(1000 * trial['delay'] * DT)} ms      "
        f"位置增益  {motor['kp_scale'] - 1:+.2%}      速度增益  {motor['kv_scale'] - 1:+.2%}"
    )
    text(draw, (30, 1031), params, 23, SOFT)
    text(draw, (1890, 1031), "G1   /   ONNX   /   500 Hz", 22, MINT, "mono", "rm")
    return canvas


def render(
    root,
    output,
    indices,
    *,
    g1=None,
    preview=False,
    previous=None,
    report_name="paired",
    labels=("原策略", "驱动变化训练后"),
):
    report, cases = verified_pairs(
        root, indices, previous=previous, report_name=report_name
    )
    report["labels"] = labels
    records = []
    for i, trial, checks in cases:
        items = [
            Recording(
                {"court": "arena", "form": "adaptive"},
                [r.metrics],
                r.states[None],
                r.commands[None],
                r.net[None],
                r.hand_region_loads_n[None],
            )
            for r in checks
        ]
        records.append((i, trial, items))
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def replays():
        for radius, batch in groupby(
            records, key=lambda row: row[1].get("radius", BALL_RADIUS)
        ):
            with closing(
                View(
                    g1,
                    CW,
                    CH,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    ball_radius=radius,
                )
            ) as view:
                for case in batch:
                    yield case, view

    if preview:
        for case, view in replays():
            for k, close in [(502, False), (730, True), (810, True)]:
                frame(view, report, case, k, close).save(
                    output / f"{case[0]}-{k}.jpg", quality=95
                )
        return

    def frames():
        start = 0
        for case, view in replays():
            print("Pair", case[0], flush=True)
            for close, ticks, hold in (
                (False, range(0, STEPS, 5), 14),
                (True, range(594, 876, 2), 36),
            ):
                chapters.append(
                    dict(
                        index=case[0],
                        ball_radius_m=view.ball_radius,
                        close=close,
                        start_frame=start,
                        step=ticks.step,
                        first=ticks.start,
                        last=ticks[-1],
                        hold=hold,
                    )
                )
                for tick in ticks:
                    image = frame(view, report, case, tick, close)
                    if tick == 500 and case is records[0]:
                        image.save(output / "poster.jpg", quality=96)
                    yield image
                for _ in range(hold):
                    yield image
                start += len(ticks) + hold

    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-drive-pairs",
            fps=FPS,
            chapters=chapters,
            pairs_sha256=report["pairs_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--indices", type=int, nargs="+", required=True)
    p.add_argument("--previous", type=Path)
    p.add_argument("--report-name", default="paired")
    p.add_argument("--labels", nargs=2, default=("原策略", "驱动变化训练后"))
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    render(**vars(p.parse_args()))
