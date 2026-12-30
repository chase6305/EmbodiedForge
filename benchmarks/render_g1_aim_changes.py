"""Film both improving and worsening shots at the same command tick.

The first inverse epoch and ONNX receive identical initial states, sensor
noise, delay and material. All pressure traces are recomputed with MuJoCo.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from g1_aim_changes import FIRST, FPS, MS, STOP, changes, chapter, pressure
from PIL import Image, ImageDraw
from record_g1_response import launch, metrics, policies, summarize
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_response import BLUE, camera, outcome, recording

from embodiedforge.basketball.finger_loads import PUSH
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, MIDDLE_CAPSULE_SHA256, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
VIDEO = (906, 552)
FRAME = (36, 978)
COLORS = (BLUE, MINT, AMBER)


def measure(root):
    deploy, actors = policies(root)
    history = root / "progress/run.json"
    report = json.loads(history.read_bytes())
    rows, trials = report["history"], report["trials"]
    if (
        report["training_sha256"] != file_sha256(root / "train/run.json")
        or report["policy_sha256"] != deploy.manifest["policy_sha256"]
        or report["court_sha256"] != deploy.manifest["court_sha256"]
        or [r["epoch"] for r in rows] != [*actors, None]
        or any(r["summary"] != summarize(r["shots"]) for r in rows)
    ):
        raise ValueError("Expected the matching response history")
    score = changes(report)
    ids = {case["index"] for case in score["cases"]}
    pair = {i: [] for i in ids}
    trace = np.empty((len(trials), 2, STOP - FIRST, 3))
    crossing = np.empty((len(trials), 2), dtype=np.int32)
    release = np.empty((len(trials), 2, 6))
    digits = [REGIONS.index(s) for s in ("index", "middle")]
    for i, trial in enumerate(trials):
        delay = trial["delay"]
        for j, actor in enumerate((actors[1].act, deploy)):
            shot = launch(deploy, actor, trial, net=i in ids)
            entry = rows[0 if j == 0 else -1]["shots"][i]
            if metrics(shot, trial) != entry:
                raise ValueError(f"Measured aim differs for trial {i}, endpoint {j}")
            state = shot.states[round(entry["release_s"] / DT)]
            release[i, j] = np.r_[state[36:39], state[-6:-3]]
            loads = shot.hand_region_loads_n[FIRST + delay : STOP + delay]
            trace[i, j, :, :2] = loads[:, 1, digits]
            trace[i, j, :, 2] = loads[:, 0].sum(-1)
            height = shot.states[:, 38] - RIM_HEIGHT
            reaches = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0))
            for k in reaches:
                u = height[k] / (height[k] - height[k + 1])
                pos = (1 - u) * shot.states[k, 36:38] + u * shot.states[k + 1, 36:38]
                if abs(np.linalg.norm(pos) * 100 - entry["radial_cm"]) < 1e-8:
                    crossing[i, j] = k + 1 - delay
                    break
            else:
                raise ValueError("Unable to locate the recorded crossing")
            if i in ids:
                pair[i].append(recording(shot))
        if (i + 1) % 16 == 0:
            print("paired aim", i + 1, len(trials), flush=True)
    pressure(trace)
    return report, score, pair, trace, crossing, release


def chart(draw, x, values, tick, extent):
    start, end = x + 68, x + VIDEO[0] - 22
    y, h = 950, 105

    def u(t):
        return start + round((end - start) * (t - FIRST) / (STOP - FIRST - 1))

    def v(f):
        return y - round(f * h / extent)

    draw.rectangle((u(PUSH[0]), y - h, u(PUSH[1] - 1), y), fill="#123144")
    for level in (0, extent // 2, extent):
        draw.line((start, v(level), end, v(level)), fill=SLATE, width=2)
        text(draw, (start - 12, v(level)), str(level), 19, SOFT, "mono", "rm")
    for step in (FIRST, PUSH[0], 246, PUSH[1], STOP - 1):
        text(draw, (u(step), y + 23), str(step * MS), 19, SOFT, "mono", "mm")
    upto = min(tick - FIRST + 1, len(values))
    if upto < 1:
        return
    for channel, color in enumerate(COLORS):
        coords = [(u(i + FIRST), v(f)) for i, f in enumerate(values[:upto, channel])]
        if len(coords) > 1:
            draw.line(coords, fill=color, width=3, joint="curve")
        a, b = coords[-1]
        draw.ellipse((a - 5, b - 5, a + 5, b + 5), fill=color)
    if tick < STOP:
        draw.line((u(tick), y - h, u(tick), y), fill=PALE, width=2)


def frame(view, report, score, entry, records, trace, mode, tick, stride, frozen):
    i = entry["index"]
    trial = report["trials"][i]
    k = tick + trial["delay"]
    spot = Spot(**trial["spot"])
    rows = report["history"]
    count = len(report["trials"])
    extent = 10 * max(1, int(np.ceil(trace.max() / 10)))
    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas, "RGBA")
    text(draw, (36, 47), "瞄准训练前后", 40)
    text(draw, (345, 49), f"#{i:03d}   " + "  /  ".join(entry["reasons"][:2]), 29, SOFT)
    text(
        draw,
        (1884, 48),
        f"{spot.distance:.2f} m    半径 {1000 * trial['radius']:.2f} mm    电机延迟 {MS * trial['delay']} ms",
        26,
        SOFT,
        anchor="rm",
    )
    title = {"hand": "双指推球", "wide": "全景", "net": "过圈"}[mode]
    speed = "定格" if frozen else f"{stride * FPS * DT:g}×"
    text(draw, (1110, 49), f"{title}    {speed}", 25, PALE, anchor="mm")
    cam = camera(records[0], spot, k, mode)
    if mode == "hand":
        # Use the same target for the two frames, even as the hands part.
        cam = (*cam[:3], (cam[3] + camera(records[1], spot, k, mode)[3]) * 0.5)
    for side, x in enumerate(FRAME):
        row = rows[0 if side == 0 else -1]
        shot = row["shots"][i]
        tint = MINT if side else SOFT
        name = "部署 ONNX" if side else "第 1 轮"
        if side and report["foot_load"]:
            name += "  ·  离手后承重校正"
        text(draw, (x, 104), name, 28, tint)
        text(
            draw,
            (x + VIDEO[0], 104),
            f"平均偏差 {row['summary']['mean_mm']:.2f} mm",
            23,
            SOFT,
            anchor="rm",
        )
        rgb = view.frame(records[side], k, [0], camera=cam, traces=mode == "wide")
        canvas.paste(Image.fromarray(rgb), (x, 142))
        draw.rectangle((x, 137, x + VIDEO[0] - 1, 141), fill=tint)
        if tick >= min(entry["crosses"]):
            label, shade = outcome(shot)
            if tick >= entry["crosses"][side] or frozen:
                draw.rounded_rectangle(
                    (x + 18, 161, x + 382, 222), radius=9, fill=(6, 18, 28, 226)
                )
                text(draw, (x + 39, 191), label, 26, shade)
                text(
                    draw,
                    (x + 357, 191),
                    f"偏差 {10 * shot['radial_cm']:.2f} mm",
                    26,
                    PALE,
                    anchor="rm",
                )
        if mode == "hand":
            dt = round(shot["release_s"] / DT) - trial["delay"]
            status = "已离手" if tick >= dt else "仍在接触"
            draw.rounded_rectangle(
                (x + 16, 609, x + 339, 673), radius=8, fill=(6, 18, 28, 223)
            )
            text(draw, (x + 39, 640), f"{status}   {MS * (tick - dt):+d} ms", 25, PALE)
        text(
            draw,
            (x, 736),
            f"#{i:03d}    过圈偏差 {10 * shot['radial_cm']:.2f} mm",
            29,
            tint,
        )
        text(
            draw,
            (x + VIDEO[0], 736),
            f"离手 {round(shot['release_s'] * 1000) - trial['delay'] * MS} ms",
            25,
            SOFT,
            anchor="rm",
        )
        for channel, (label, color) in enumerate(
            zip(("右食指", "右中指", "左手合计"), COLORS, strict=True)
        ):
            load = (
                trace[side, tick - FIRST, channel]
                if mode == "hand"
                else trace[side, :, channel].max()
            )
            prefix = "" if mode == "hand" else "峰值 "
            text(
                draw,
                (x + channel * 306, 797),
                f"{label}   {prefix}{load:.2f} N",
                24,
                color,
            )
        chart(draw, x, trace[side], tick, extent)
    text(draw, (36, 1032), f"指令时刻   {MS * tick:04d} ms", 26, PALE)
    text(draw, (399, 1032), "蓝底为 462–520 ms，曲线为各接触区的法向力。", 22, SOFT)
    text(
        draw,
        (1884, 1032),
        f"固定 {count} 球   偏差减小 {score['improved']}   增大 {score['worse']}",
        25,
        PALE,
        anchor="rm",
    )
    return canvas


@torch.no_grad()
def render(root, output, *, g1=None, preview=False):
    torch.set_num_threads(1)
    from g1_aim_changes import flight

    report, score, pairs, trace, crossing, release = measure(root)
    flight(release, report)
    report["foot_load"] = "foot_load" in json.loads(
        (root / "train/run.json").read_bytes()
    )
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def frames():
        cursor = 0
        for case in score["cases"]:
            i = case["index"]
            row = chapter(report, case, crossing[i].tolist(), cursor)
            print("trial", i, case["reasons"], flush=True)
            chapters.append(row)
            with closing(
                View(
                    g1,
                    *VIDEO,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    middle_capsule=report["court_sha256"] == MIDDLE_CAPSULE_SHA256,
                    ball_radius=report["trials"][i]["radius"],
                )
            ) as view:
                for j, s in enumerate(row["segments"]):
                    ticks = range(s["first"], s["stop"], s["stride"])
                    if preview:
                        ticks = [s["tick"] or ticks[len(ticks) // 2]]
                    for tick in ticks:
                        hold = s["hold"] if tick == s["tick"] else 0
                        canvas = frame(
                            view,
                            report,
                            score,
                            row,
                            pairs[i],
                            trace[i],
                            s["mode"],
                            tick,
                            s["stride"],
                            bool(hold),
                        )
                        if preview:
                            canvas.save(output / f"case-{i}-{j}.jpg", quality=95)
                            continue
                        if (
                            i == score["cases"][0]["index"]
                            and hold
                            and s["mode"] == "hand"
                        ):
                            canvas.save(output / "poster.jpg", quality=95)
                        for _ in range(1 + hold):
                            cursor += 1
                            yield canvas
            if preview:
                cursor = row["end_frame"]
            if cursor != row["end_frame"]:
                raise ValueError("Inconsistent paired aim timeline")

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    path = output / "loads.npz"
    np.savez(path, loads=trace, crossing=crossing, release=release)
    write_json(
        output / "run.json",
        dict(
            kind="g1-aim-changes",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            chapters=chapters,
            policy_sha256=report["policy_sha256"],
            history_sha256=file_sha256(root / "progress/run.json"),
            measurements_sha256=file_sha256(path),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
