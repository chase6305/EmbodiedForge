"""Replay the same sixteen difficult pushes throughout real APG updates.

All 128 paired trials contribute to the panel. The initial controller
determines the sixteen close-ups. Each cell gets its own measured ball
radius and physical net. The displayed tick excludes that trial's motor lag.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from evaluate_g1_drive_transfer import verified_pairs
from g1_push_grid import (
    COUNT,
    END,
    FIRST,
    MS,
    THRESHOLD_N,
    check_grid,
    focus,
    schedule,
    steps,
    weakest,
)
from PIL import Image, ImageDraw
from record_g1_pad_training import measure, restore, shoot
from render_g1_pad_training import title, verify
from render_g1_progress import (
    AMBER,
    CELL_H,
    CELL_W,
    FPS,
    INK,
    MINT,
    PALE,
    RED,
    SLATE,
    SOFT,
    camera,
    result,
    text,
)
from render_g1_push import FIRST as PROBE
from render_g1_push import signals

from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, MIDDLE_CAPSULE_SHA256
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
CELL = (CELL_W, CELL_H)
CROP = slice(FIRST - PROBE, END - PROBE)
BLUE = "#83c6ff"


def tile(view, pane, trial, index, mode, tick):
    k = tick + trial["delay"]
    clip = pane["clip"]
    spot = Spot(**trial["spot"])
    hand = mode == "hand"
    if hand:
        centre = pane["centers"][tick - PROBE].mean(0)
        centre[2] -= 0.012
        lens = (np.rad2deg(spot.yaw) + 46, -11, 0.48, centre)
    else:
        lens = camera(spot)
    frame = view.frame(clip, k, [0], camera=lens, traces=not hand)
    photo = Image.fromarray(frame).resize(CELL, Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(photo, "RGBA")
    width, height = CELL
    shade = (4, 14, 25, 218)
    draw.rounded_rectangle((7, 7, 141, 37), 5, fill=shade)
    text(draw, (15, 22), f"#{index:03d}  {spot.distance:.1f} m", 18, PALE, "mono")
    if hand:
        force = pane["load"][tick - PROBE]
        active = force >= THRESHOLD_N
        in_push = FIRST <= tick < END
        if in_push:
            passed = bool(active.all())
            label, tint = ("双指承力", MINT) if passed else ("单指不足", RED)
            if not active.any():
                label = "双指不足"
            draw.rounded_rectangle((width - 114, 7, width - 7, 37), 5, fill=shade)
            text(draw, (width - 60, 22), label, 19, tint, anchor="mm")
        y = height - 28
        draw.rounded_rectangle((7, y - 22, width - 7, height - 5), 6, fill=shade)
        for j, (label, color) in enumerate((("食指", BLUE), ("中指", AMBER))):
            x = 17 + 168 * j
            value = force[j]
            text(draw, (x, y - 3), label, 18, color)
            text(
                draw,
                (x + 151, y - 3),
                f"{value:.2f} N",
                20,
                RED if in_push and not active[j] else PALE,
                "mono",
                "rm",
            )
        for i, ok in enumerate((pane["load"][CROP] >= THRESHOLD_N).all(1)):
            x = 19 + i * 11
            draw.rectangle((x, y + 12, x + 9, y + 16), MINT if ok else RED)
            if tick == FIRST + i:
                draw.rectangle((x - 1, y + 9, x + 9, y + 19), outline=PALE, width=2)
    elif tick >= 840:
        label, color = result(clip.shots[0])
        draw.rounded_rectangle((width - 113, 7, width - 7, 37), 5, fill=shade)
        text(draw, (width - 60, 22), label, 19, color, anchor="mm")
    return np.asarray(photo)


def panel(canvas, rows, index, mode, tick, hold, now):
    draw = ImageDraw.Draw(canvas)
    row = rows[index]
    summary = row["summary"]
    hand = mode == "hand"
    draw.rectangle((28, 27, 35, 78), fill=MINT)
    text(draw, (54, 50), "16 球训练回放", 40)
    text(draw, (380, 51), "右手推球" if hand else "完整投篮", 29, SOFT)
    text(
        draw,
        (575, 51),
        ("APG  " if row["step"] is not None else "") + title(row["step"]),
        31,
        MINT,
    )
    rate = "定格" if hold else ("0.1×" if hand else "1×")
    text(draw, (1232, 51), rate, 26, SOFT, anchor="rm")
    text(draw, (1480, 52), f"{tick * MS:04d} ms", 33, PALE, "mono", "rm")
    text(draw, (1510, 51), "按电机延迟对齐", 26, SOFT)
    x, right = 1512, 1886
    draw.rounded_rectangle((1499, 104, 1895, 1029), 12, fill="#0d2131")
    text(draw, (x + 10, 147), "复测组 128 球", 31)
    metrics = [
        ("双指推满 58 ms", f"{summary['full']} / 128", MINT),
        ("合规空心", f"{summary['valid_swishes']} / 128", PALE),
        ("双指最低力", f"{summary['min_n']:.2f} N", PALE),
    ]
    for j, (label, value, color) in enumerate(metrics):
        y = 214 + j * 61
        text(draw, (x + 10, y), label, 22, SOFT)
        text(draw, (right - 8, y), value, 26, color, "mono", "rm")
    draw.line((x + 10, 386, right - 10, 386), SLATE, 2)
    text(draw, (x + 10, 429), "推满 58 ms 的球数", 25)
    for j, item in enumerate(rows):
        y = 486 + 48 * j
        step = item["step"]
        name = "ONNX" if step is None else (f"第 {step} 次" if step else "调整前")
        n = item["summary"]["full"]
        tint = MINT if j == index else SOFT if j < index else "#63788b"
        text(draw, (x + 10, y), name, 22, tint)
        draw.rounded_rectangle((x + 112, y - 7, x + 286, y + 7), 3, fill=SLATE)
        if j <= index:
            if n:
                draw.rounded_rectangle(
                    (x + 112, y - 7, x + 112 + round(174 * n / 128), y + 7),
                    3,
                    fill=tint,
                )
            text(draw, (right - 9, y), str(n), 25, tint, "mono", "rm")
    draw.line((x + 10, 824, right - 10, 824), SLATE, 2)
    if hand:
        label = "当前双指均承力"
        value = str(now) if now is not None else "—"
        sub = "两指各达到 0.1 N" if now is not None else "推球窗口外"
    else:
        label = "画面中合规空心"
        value = str(now) if tick >= 840 else "—"
        sub = "按各球完整轨迹判定"
    text(draw, (x + 10, 865), label, 23, SOFT)
    text(draw, (x + 10, 927), value + " / 16", 45, MINT, "mono")
    text(draw, (x + 10, 991), sub, 22, SOFT)
    text(
        draw,
        (30, 1054),
        "从复测组中选取调整前双指推球最弱的 16 球，顺序固定。",
        22,
        SOFT,
    )
    if hand:
        text(
            draw,
            (1890, 1054),
            "下方细条每格 2 ms     绿  双指承力     红  未达阈值     白  当前帧",
            21,
            SOFT,
            anchor="rm",
        )
    else:
        text(draw, (1890, 1054), "每格为一次独立的球场仿真", 22, SOFT, anchor="rm")


def render(teacher, pulses, root, output, *, g1=None, preview=False):
    data, _, report = verify(teacher, pulses, root)
    actors, _, _ = restore(teacher, pulses)
    selected = weakest(data["history"][0]["shots"])
    order = steps(len(actors) - 1)
    rows = [data["history"][j if j is not None else -1] for j in order]
    if [row["step"] for row in rows] != order:
        raise ValueError("Unexpected order in the pressure snapshots")
    _, deployed = verified_pairs(
        root, selected, previous=teacher / "deploy", report_name="tight"
    )
    forces = np.empty((len(rows), COUNT, END - FIRST, 2))
    gaps = np.empty_like(forces)
    sequences = list(schedule(rows, FIRST))
    samples = [
        (j, mode, k)
        for j, mode, ticks, _, _ in sequences
        for k in ticks
        if not preview or k == (FIRST + 7 if mode == "hand" else 920)
    ]
    chapters = []
    output.mkdir(parents=True, exist_ok=False)
    # Render one radius and one cell at a time. Disk-backed tiles avoid
    # retaining all the snapshots and sixteen active OpenGL contexts.
    with TemporaryDirectory(dir=output) as tmp:
        shape = (len(samples), CELL_H, CELL_W, 3)
        paths = []
        for pos, (i, trial, shots) in enumerate(deployed):
            if i != selected[pos] or trial != data["trials"][i]:
                raise ValueError("Misaligned push trial")
            strip = [
                shoot(actors[j], trial) if j is not None else shots[1] for j in order
            ]
            for shot, row in zip(strip, rows, strict=True):
                score = measure(shot, trial)
                if any(score[key] != value for key, value in row["shots"][i].items()):
                    raise ValueError("Pressure replay does not match the logged trial")
            path = Path(tmp) / f"cell-{pos}"
            paths.append(path)
            with closing(
                View(
                    g1,
                    2 * CELL_W,
                    2 * CELL_H,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    middle_capsule=data["court_sha256"] == MIDDLE_CAPSULE_SHA256,
                    ball_radius=trial["radius"],
                )
            ) as view:
                panes = signals(view, strip, trial)
                for j, pane in enumerate(panes):
                    forces[j, pos] = pane["load"][CROP]
                    gaps[j, pos] = pane["gap"][CROP]
                with path.open("wb") as cache:
                    for j, mode, k in samples:
                        cache.write(tile(view, panes[j], trial, i, mode, k).tobytes())
            print("cell", pos + 1, "trial", i, flush=True)
        check_grid(rows, selected, forces, gaps)
        mark = focus(forces[0])
        views = [np.memmap(p, dtype=np.uint8, shape=shape, mode="r") for p in paths]

        def frames():
            current = position = 0
            for j, mode, ticks, stop, repeat in schedule(rows, mark):
                row = rows[j]
                chapter = dict(
                    step=row["step"],
                    mode=mode,
                    start_frame=current,
                    tick=stop,
                    hold=repeat,
                    group=row["summary"],
                )
                chapters.append(chapter)
                for k in ticks:
                    if preview and k != (FIRST + 7 if mode == "hand" else 920):
                        continue
                    if samples[position] != (j, mode, k):
                        raise ValueError("Cell frame order changed")
                    frame = Image.new("RGB", SIZE, INK)
                    for slot, view in enumerate(views):
                        xy = (
                            28 + (slot % 4) * (CELL_W + 10),
                            104 + (slot // 4) * (CELL_H + 10),
                        )
                        frame.paste(Image.fromarray(view[position]), xy)
                    position += 1
                    if mode == "wide":
                        count = sum(
                            row["shots"][i]["valid"] and row["shots"][i]["swish"]
                            for i in selected
                        )
                    else:
                        count = (
                            int(
                                np.sum((forces[j, :, k - FIRST] >= THRESHOLD_N).all(-1))
                            )
                            if FIRST <= k < END
                            else None
                        )
                    frozen = k == stop or preview
                    panel(frame, rows, j, mode, k, frozen, count)
                    if frozen:
                        chapter["focus_frame"] = current
                        frame.save(output / f"{mode}-{j}.jpg", quality=96)
                        if mode == "hand" and j == 0:
                            frame.save(output / "poster.jpg", quality=96)
                    if not preview:
                        n = 1 + repeat * int(frozen)
                        yield from [frame] * n
                        current += n
                chapter["stop_frame"] = current
            if position != len(samples):
                raise ValueError("Unused pressure frames")

        if preview:
            list(frames())
            return
        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
        views.clear()
    archive = output / "traces.npz"
    np.savez(archive, force_n=forces, visible_mm=gaps)
    write_json(
        output / "run.json",
        dict(
            kind="g1-push-grid",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["stop_frame"],
            report="tight",
            steps=order,
            selected=selected,
            focus=mark,
            policy_sha256=report["current"]["policy_sha256"],
            previous_sha256=report["previous"]["policy_sha256"],
            history_sha256=file_sha256(root / "pressure_progress/run.json"),
            pairs_sha256=report["pairs_sha256"],
            traces_sha256=file_sha256(archive),
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
