"""Film the same release at each pressure fit and in the recalibrated ONNX.

The diagnostic grid measures every trial at each stage. The training loss
uses a different set of launches. The final physical replay deliberately
keeps the original teacher's hardest shared push on screen.
"""

import argparse
import json
import shutil
from contextlib import closing
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from evaluate_g1_drive_transfer import verified_pairs
from PIL import Image, ImageDraw
from record_g1_pad_training import (
    DURATION,
    check_final,
    measure,
    restore,
    select,
    shoot,
    summarize,
)
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_push import (
    COLORS,
    FIRST,
    FPS,
    IMAGE,
    LAST,
    SIZE,
    THRESHOLD_N,
    focus,
    graph,
    signals,
)
from render_g1_response import camera

from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, MIDDLE_CAPSULE_SHA256, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

GRID = (16, 8)


def verify(teacher, pulses, root, *, preview=False):
    torch.set_num_threads(1)
    actors, losses, fit = restore(teacher, pulses)
    progress = root / "pressure_progress/run.json"
    history = json.loads(progress.read_bytes())
    rows = history["history"]
    trials = history["trials"]
    i = history["selected"]
    if (
        history["kind"] != "g1-pressure-snapshots"
        or history["pressure_run_sha256"] != file_sha256(pulses / "run.json")
        or history["teacher_sha256"] != fit["teacher_sha256"]
        or history["court_sha256"] != fit["court_sha256"]
        or history["pulses_sha256"] != fit["stages"][-1]["sha256"]
        or history["pressure_sha256"] != fit["pressure_sha256"]
        or len(trials) != GRID[0] * GRID[1]
        or select(rows[0]["shots"]) != i
    ):
        raise ValueError("Expected 128 pressure replays of the given training run")
    shots = []
    for n, (actor, loss, row) in enumerate(zip(actors, losses, rows, strict=True)):
        shot = shoot(actor, trials[i])
        if (
            row["step"] != n
            or row["loss"] != loss
            or len(row["shots"]) != len(trials)
            or measure(shot, trials[i]) != row["shots"][i]
            or summarize(row["shots"]) != row["summary"]
        ):
            raise ValueError("Replayed pressure trial differs from its recording")
        shots.append(shot)
    if preview and not (root / "tight/summary.json").is_file():
        return history, shots, None

    report, replay = verified_pairs(
        root, [i], previous=teacher / "deploy", report_name="tight"
    )
    check_final(actors, root)
    with (root / "tight/pairs.jsonl").open() as stream:
        table = [json.loads(line) for line in islice(stream, len(trials))]
    if trials != [r["trial"] for r in table]:
        raise ValueError("The deployment must face exactly the same pressure trials")
    scores = [
        r["digits"]["current"]
        | dict(valid=r["current"]["motion_valid"], swish=r["current"]["swish"])
        for r in table
    ]
    shots.append(replay[0][2][1])
    rows.append(dict(step=None, loss=None, shots=scores, summary=summarize(scores)))
    return history, shots, report


def title(step):
    if step is None:
        return "重新瞄准 · ONNX"
    return "调整前" if not step else f"第 {step} 次更新"


def grid(draw, current, index):
    results, summary = current["shots"], current["summary"]
    text(draw, (983, 764), "全组双指持续受力", 25, PALE)
    text(
        draw, (1416, 764), f"{summary['full']} / {len(results)}", 28, MINT, "mono", "rm"
    )
    for i, row in enumerate(results):
        y, x = divmod(i, GRID[0])
        left, top = 985 + x * 27, 800 + y * 21
        color = (
            RED
            if row["min_weaker_finger_n"] < THRESHOLD_N
            else (AMBER if row["min_weaker_finger_n"] < 1.0 else MINT)
        )
        draw.rounded_rectangle((left, top, left + 21, top + 14), 3, fill=color)
        if i == index:
            draw.rectangle(
                (left - 3, top - 3, left + 24, top + 17), outline=PALE, width=2
            )
    for k, (label, amount) in enumerate(
        (
            ("双指最小受力", f"{summary['min_n']:.2f} N"),
            ("右手单指峰值", f"{summary['peak_n']:.2f} N"),
            ("合规空心", f"{summary['valid_swishes']} / {len(results)}"),
        )
    ):
        y = 817 + 62 * k
        text(draw, (1486, y), label, 24, SOFT)
        text(draw, (1872, y), amount, 29, PALE, "mono", "rm")


def net_ticks(clip):
    height = clip.states[0, :, 38] - RIM_HEIGHT
    down = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0))
    if not len(down):
        raise ValueError("Missing descending basket crossing")
    k = int(down[0])
    return range(k - 95, min(k + 153, len(height)), 2)


def frame(view, trial, data, pane, entry, tick, limit, *, held=False, basket=False):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    clip = pane["clip"]
    spot = Spot(**trial["spot"])
    q = LAST - FIRST if basket else tick - FIRST - trial["delay"]
    info = entry["shots"][data["selected"]]
    heading = "指腹减滑训练" if "traction_from" in data else "双指推球训练"
    text(draw, (40, 50), heading, 43)
    text(draw, (349, 52), title(entry["step"]), 34, MINT)
    if entry["step"] is not None:
        text(
            draw,
            (728, 52),
            f"{data['training_shots']} 球训练损失   {entry['loss']:.1f}",
            25,
            SOFT,
        )
    else:
        text(draw, (728, 52), "固定手臂权重 · 更新瞄准", 25, SOFT)
    text(
        draw,
        (1242, 52),
        f"{spot.distance:.1f} m    延迟 {2 * trial['delay']} ms",
        25,
        SOFT,
    )
    text(
        draw,
        (1640, 52),
        "定格" if held else "0.2×" if basket else "0.1×",
        27,
        SOFT,
        anchor="rm",
    )
    text(draw, (1878, 51), f"{round(1000 * DT * tick):03d} ms", 34, PALE, "mono", "rm")
    draw.line((40, 94, 1877, 94), SLATE, 2)
    text(draw, (40, 135), "篮筐" if basket else "右手指尖", 29, MINT)
    text(
        draw,
        (455, 135),
        f"双指共同受力   {pane['together']} / {DURATION} ms",
        25,
        PALE,
        anchor="mm",
    )
    text(draw, (934, 135), f"单指峰值   {pane['peak']:.1f} N", 25, PALE, anchor="rm")
    text(draw, (983, 135), "同一球 · 侧面", 29, PALE)
    text(
        draw,
        (1876, 135),
        f"球半径  {trial['radius'] * 1000:.2f} mm",
        25,
        SOFT,
        anchor="rm",
    )
    if basket:
        close = camera(clip, spot, tick, "net")
    else:
        center = pane["centers"][q].mean(0)
        center[2] -= 0.009
        close = (np.rad2deg(spot.yaw) + 46, -11, 0.399, center)
    photo = Image.fromarray(view.frame(clip, tick, [0], camera=close))
    if held and not basket:
        overlay = ImageDraw.Draw(photo)
        for pt, color in zip(pane["centers"][q], COLORS, strict=True):
            x, y = view.project(pt)
            for pen, width in [(INK, 8), (color, 4)]:
                overlay.ellipse(
                    (x - 12, y - 12, x + 12, y + 12), outline=pen, width=width
                )
    img.paste(photo, (40, 175))
    side = camera(clip, spot, tick, "wide")
    img.paste(
        Image.fromarray(view.frame(clip, tick, [0], camera=side, traces=basket)),
        (978, 175),
    )
    if basket:
        shot = clip.shots[0]
        status = "空心命中" if info["swish"] else "碰筐命中" if shot["made"] else "未进"
        text(draw, (46, 815), "本球结果", 26, SOFT)
        text(draw, (46, 905), status, 44, MINT if info["swish"] else AMBER)
        text(draw, (460, 815), "出手轨迹预计过圈偏差", 26, SOFT)
        text(
            draw, (460, 905), f"{shot['free_radial_cm'] * 10:.2f} mm", 44, PALE, "mono"
        )
    else:
        graph(draw, 40, pane["load"], pane["gap"], q, limit)
    grid(draw, entry, data["selected"])
    draw.line((40, 989, 1877, 989), SLATE, 2)
    text(
        draw,
        (40, 1032),
        "只更新手臂推球动作，最后重训瞄准模型。"
        if basket
        else "实心点表示受力达到 0.1 N。正间隙表示分离，负值为软接触重叠。",
        22,
        SOFT,
    )
    text(draw, (983, 1032), "每格一球，白框为本球。推球全程的较小力", 22, SOFT)
    text(draw, (1432, 1032), "< 0.1 N", 22, RED, "mono")
    text(draw, (1556, 1032), "0.1–1 N", 22, AMBER, "mono")
    text(draw, (1734, 1032), "≥ 1 N", 22, MINT, "mono")
    return img


def render(teacher, pulses, root, output, *, g1=None, preview=False):
    data, shots, report = verify(teacher, pulses, root, preview=preview)
    trial = data["trials"][data["selected"]]
    output.mkdir(exist_ok=False, parents=True)
    chapters = []
    with closing(
        View(
            g1,
            *IMAGE,
            form="adaptive",
            broadcast=True,
            inscribed=True,
            middle_capsule=data["court_sha256"] == MIDDLE_CAPSULE_SHA256,
            ball_radius=trial["radius"],
        )
    ) as view:
        panes = signals(view, shots, trial)
        q = focus([panes[0], panes[-1]], 0)
        start = FIRST + trial["delay"]
        limit = 5 * int(np.ceil(max(p["peak"] for p in panes) / 5))

        def frames():
            cursor = 0
            for i, (pane, entry) in enumerate(zip(panes, data["history"], strict=True)):
                step = entry["step"]
                print(title(step), flush=True)
                hold = 78 if step in (0, None) else 55
                clip = pane["clip"]
                mark = dict(
                    step=step,
                    title=title(step),
                    start_frame=cursor,
                    focus_frame=cursor + q,
                    focus_tick=start + q,
                    hold=hold,
                    index_middle_force_n=pane["load"][q].tolist(),
                    visible_gap_mm=pane["gap"][q].tolist(),
                    pair_ms=pane["together"],
                    peak_n=pane["peak"],
                    group=entry["summary"],
                    swish=clip.shots[0]["swish"],
                    made=clip.shots[0]["made"],
                )
                chapters.append(mark)
                basket = net_ticks(clip)

                def show(k, held=False, basket=False, pane=pane, entry=entry):
                    return frame(
                        view,
                        trial,
                        data,
                        pane,
                        entry,
                        k,
                        limit,
                        held=held,
                        basket=basket,
                    )

                if preview:
                    show(start + q, held=True).save(
                        output / f"{i}-grip.jpg", quality=96
                    )
                    if i == 0 or i == len(panes) - 1:
                        show(basket[50], basket=True).save(
                            output / f"{i}-basket.jpg", quality=96
                        )
                    continue
                for j in range(LAST - FIRST + 1):
                    count = 1 + (hold if j == q else 0)
                    photo = show(start + j, held=j == q)
                    if step is None and j == q:
                        photo.save(output / "poster.jpg", quality=96)
                    yield from [photo] * count
                    cursor += count
                if step in (0, None) or i == len(panes) - 2:
                    mark["basket_frame"] = cursor
                    for tick in basket:
                        photo = show(tick, basket=True)
                        yield photo
                        cursor += 1
                    yield from [show(basket[-1], held=True, basket=True)] * 35
                    cursor += 35
                mark["end_frame"] = cursor

        if preview:
            list(frames())
            return
        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-pressure-film",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            selected=data["selected"],
            trial=trial,
            chapters=chapters,
            threshold_n=THRESHOLD_N,
            report="tight",
            pairs_sha256=report["pairs_sha256"],
            policy_sha256=report["current"]["policy_sha256"],
            previous_sha256=report["previous"]["policy_sha256"],
            history_sha256=file_sha256(root / "pressure_progress/run.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
