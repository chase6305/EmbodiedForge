"""Film a G1 wrist fit, including the visible casting, and replay the frozen throws.

The training panel always shows the same input at the same simulation tick.
All later scenes compare complete ONNX runs. The contact section depicts
the simulated capsule. Its distance differs from that of the visible mesh.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import g1_wrist_replay as replay
import numpy as np
import render_g1_distal_comparison as game
import render_g1_distal_policy as film
import torch
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_response import recording
from render_g1_wrist_clearance import BLUE, PHOTO, WristPair

from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = film.FPS
LABELS = ("双指调力", "腕部退让")


def train_frame(pair, data, history, j, t):
    canvas = Image.new("RGB", film.SIZE, INK)
    dr = ImageDraw.Draw(canvas)
    current = history[j]
    shell = "min_shell_mm" in current
    metric = "overlaps" if shell else "contacts"
    film.titlebar(
        dr,
        "腕部训练",
        f"可微接触梯度   /   APG  {current['update']:02d}  /  {history[-1]['update']:02d}",
        f"同一训练球   ·   右腕   ·   {pair.clip.time_ms(t):g} ms",
    )
    x, y = 40, 980
    text(dr, (x, 135), "可见外壳", 30, PALE)
    text(dr, (y, 135), "腕板保护体", 30, PALE)
    for k, (left, title, gap) in enumerate(
        ((x, "表面", data[j, t, 1]), (y, "碰撞体", pair.clip.gap[j, t]))
    ):
        color = BLUE if gap >= 0 else RED
        text(
            dr,
            (left + 898, 135),
            f"{title}间隙    {gap:+.3f} mm",
            29,
            color,
            anchor="rm",
        )
        canvas.paste(pair.show(j, t, k), (left, 171))
    dr.line((40, 690, 1880, 690), fill=SLATE, width=2)
    text(
        dr,
        (40, 735),
        f"第 {current['stage'] + 1} 阶段   ·   {current['shots']} 次复位",
        28,
        MINT,
    )
    text(dr, (678, 735), "外壳重叠" if shell else "腕板接触", 24, SOFT)
    text(dr, (1000, 735), "六指支撑不足", 24, SOFT)
    text(dr, (1340, 735), "最小外壳间隙" if shell else "最小腕板间隙", 24, SOFT)
    text(dr, (1660, 735), "最大驱动占比", 24, SOFT)
    text(
        dr,
        (678, 805),
        str(current[metric]),
        46,
        AMBER if current[metric] else MINT,
        "mono",
    )
    text(
        dr,
        (1000, 805),
        str(current["weak"]),
        46,
        AMBER if current["weak"] else MINT,
        "mono",
    )
    val = current["min_shell_mm" if shell else "min_gap_mm"]
    text(dr, (1340, 805), f"{val:+.3f} mm", 34, BLUE if val > 0 else RED, "mono")
    text(dr, (1660, 805), f"{current['max_demand']:.1%}", 37, PALE, "mono")
    caption = "外壳重叠的复位次数" if shell else "腕板接触的复位次数"
    text(dr, (40, 802), f"下方曲线显示{caption}。", 23, SOFT)
    stage = [i for i, p in enumerate(history) if p["shots"] == current["shots"]]
    left, right = 44, 1876
    xx = np.linspace(left, right, len(stage))
    count = [history[i][metric] for i in stage]
    top = max(max(count), 1)
    yy = 950 - 94 * np.asarray(count) / top
    dr.line((left, 950, right, 950), fill=SLATE, width=2)
    p = stage.index(j)
    dr.line(list(zip(xx, yy, strict=True)), fill="#415467", width=4)
    if p:
        dr.line(list(zip(xx[: p + 1], yy[: p + 1], strict=True)), fill=MINT, width=4)
    a, b = xx[p], yy[p]
    dr.line((a, 848, a, 958), fill=PALE, width=2)
    dr.ellipse((a - 7, b - 7, a + 7, b + 7), fill=MINT)
    dr.line((40, 982, 1880, 982), fill=SLATE, width=2)
    text(
        dr,
        (40, 1027),
        "负间隙表示表面重叠。腕板不承力时，可见外壳仍可能穿入球面。",
        24,
        SOFT,
    )
    text(
        dr,
        (1880, 1027),
        f"当前腕板法向力   {pair.clip.normal[j, t]:.3f} N",
        26,
        PALE,
        anchor="rm",
    )
    return canvas


def detail_frame(pair, item, mode, t, held):
    label = "定格" if held else "慢放"
    canvas = pair.frame(mode, t, LABELS, freeze_label=label)
    dr = ImageDraw.Draw(canvas)
    side = SIDES.index(item.clip.side)
    for j, x in enumerate((40, 980)):
        g = item.surfaces[j, t, side]
        dr.rounded_rectangle((x + 12, 181, x + 355, 230), radius=9, fill=INK)
        text(dr, (x + 28, 205), f"可见腕壳     {g:+.3f} mm", 25, RED if g < 0 else BLUE)
    return canvas


def schedule(points, takes):
    """Keep every accepted step and the original clock on both sides."""
    for j, point in enumerate(points):
        first = (
            j == 0
            or point["stage"] != points[j - 1]["stage"]
            or point["shots"] != points[j - 1]["shots"]
        )
        final = (
            j + 1 == len(points)
            or point["stage"] != points[j + 1]["stage"]
            or point["shots"] != points[j + 1]["shots"]
        )
        mark = f"APG  第 {point['stage'] + 1} 阶段" if first else ""
        yield film.Frame("learn", -1, j, 1, 77 if final else 56 if first else 7, mark)
    for i, item in enumerate(takes):
        meta = item.description
        clip = item.clip
        side = SIDES.index(clip.side)
        # Review peak force and closest visible approach at their actual ticks.
        near = int(item.surfaces[1, :, side].argmin())
        if i != 1:
            for mode, label, hold in (
                ("mesh", "外壳", 28),
                ("guard", "腕板受力", 51),
                ("section", "剖面", 62),
            ):
                low = max(0, min(near, clip.focus) - (15 if mode == "section" else 32))
                high = min(
                    len(clip.gap[0]),
                    max(near, clip.focus) + (17 if mode == "section" else 26),
                )
                for tick in range(low, high):
                    stop = clip.focus if mode == "guard" else near
                    yield film.Frame(
                        mode,
                        i,
                        tick,
                        1,
                        hold if tick == stop else 1,
                        label if tick == low else "",
                    )
        for f in game.schedule(i, meta["delay"], meta["nearest"]):
            if (f.mode == "hands" and i != 2) or (f.mode == "rim" and i == 0):
                continue
            yield f


def describe(plan, points, takes):
    chapters = []
    timeline = []
    cursor = 0
    for f in plan:
        record = dict(start_frame=cursor, count=f.count, mode=f.mode, case=f.index)
        if f.mode == "learn":
            record["point"] = f.tick
            record["update"] = points[f.tick]["update"]
            record["stage"] = points[f.tick]["stage"]
        elif f.mode in ("mesh", "guard", "section"):
            record["tick"] = f.tick + takes[f.index].clip.start
        else:
            record["tick"] = f.tick
        if f.mark:
            chapters.append(dict(**record, title=f.mark))
        timeline.append(record)
        cursor += f.count
    return dict(
        fps=FPS,
        frames=cursor,
        timeline=timeline,
        chapters=chapters,
        training=points,
        examples=[v.description for v in takes],
    )


def camera(g1, size, radius, *, arena=False):
    return View(
        g1,
        *size,
        form="adaptive",
        broadcast=arena,
        inscribed=True,
        middle_capsule=True,
        distal_capsules=HandFit.RUBBER,
        ball_radius=radius,
    )


def prepare(initial, root, g1):
    audit = replay.audit
    actors = audit.verify(initial, root)
    digest = audit.check_snapshot(initial, root, actors)
    meshes = replay.visible(g1)
    clip, casing, points = replay.history(initial, root, meshes, replay.stages(root))
    held, original = replay.held_out(initial, root, actors)
    cases = [
        replay.take(initial, actors, meshes, k)
        for k in (replay.FOCUS, replay.DIFFICULT)
    ]
    cases.append(replay.take(initial, actors, meshes, held, reference=original))
    # Different use of float32 in the deployed graph can cause microradian
    # differences. Compare both actors through the end of the APG window only.
    for j in range(2):
        tr = cases[0].clip
        np.testing.assert_allclose(
            tr.poses[j, : clip.poses.shape[1]],
            clip.poses[0 if not j else -1],
            rtol=0,
            atol=1.0e-6,
        )
    for item in cases:
        item.description.update(labels=LABELS)
    data = dict(
        kind="g1-wrist-feedback-film",
        frozen_sha256=digest,
        dt=DT,
        policy_sha256=actors[1].manifest["policy_sha256"],
        previous_sha256=actors[0].manifest["policy_sha256"],
        mesh_sha256=replay.shell.identity(meshes),
        training_slot=replay.FOCUS,
        held_out_sha256=file_sha256(root / "stress_validation/run.json"),
    )
    return clip, casing, points, cases, data


def sequence(initial, root, g1=None):
    """Share one verified physical timeline between encoder and interactive review."""
    clip, casing, points, cases, meta = prepare(initial, root, g1)
    plan = list(schedule(points, cases))
    meta.update(describe(plan, points, cases))
    # Freeze the input tick while changing APG parameters.
    last_plate = max(i for i, p in enumerate(points) if "min_shell_mm" not in p)
    focus = int(casing[last_plate, :, 1].argmin())
    meta["training_tick"] = int(clip.start + focus)
    for i, p in enumerate(points):
        p["visible_at_tick_mm"] = float(casing[i, focus, 1])
        p["guard_at_tick_mm"] = float(clip.gap[i, focus])
        p["force_at_tick_n"] = float(clip.normal[i, focus])
    return clip, casing, points, cases, meta, plan, focus


def render(initial, root, output, *, g1=None, preview=False):
    clip, casing, points, cases, meta, plan, focus = sequence(initial, root, g1)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        count = 0
        with closing(camera(g1, PHOTO, clip.radius)) as view:
            pair = WristPair(view, clip)
            for f in plan:
                if f.mode != "learn" or (preview and f.count == 7):
                    continue
                still = train_frame(pair, casing, points, f.tick, focus)
                if preview:
                    still.save(output / f"train-{f.tick:03}.jpg", quality=94)
                    continue
                for _ in range(f.count):
                    count += 1
                    yield still
        for i, item in enumerate(cases):
            selected = [f for f in plan if f.index == i]
            modes = ("mesh", "guard", "section")
            close = [f for f in selected if f.mode in modes]
            if close:
                with closing(camera(g1, PHOTO, item.clip.radius)) as view:
                    pair = WristPair(view, item.clip)
                    for f in close:
                        if preview and f.count == 1:
                            continue
                        still = detail_frame(
                            pair, item, modes.index(f.mode), f.tick, f.count > 1
                        )
                        if preview:
                            still.save(output / f"{i}-{f.mode}.jpg", quality=94)
                            continue
                        if f.mode == "guard" and i == 2 and f.count > 1:
                            still.save(output / "poster.jpg", quality=95, subsampling=0)
                        for _ in range(f.count):
                            count += 1
                            yield still
            with closing(camera(g1, film.PANE, item.clip.radius, arena=True)) as view:
                records = [recording(shot) for shot in item.shots]
                for f in selected:
                    if f.mode in modes or (preview and f.count == 1 and f.tick != 340):
                        continue
                    still = game.frame(
                        view, item.description, f, item.spot, records, item.gaps
                    )
                    if preview:
                        still.save(output / f"{i}-{f.mode}-{f.tick}.jpg", quality=94)
                        continue
                    for _ in range(f.count):
                        count += 1
                        yield still
            print("Case", i, "frames", count, flush=True)
        if not preview and count != meta["frames"]:
            raise ArithmeticError("Missing video frames")

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), film.SIZE)
    if meta["frozen_sha256"] != replay.audit.check_snapshot(
        initial, root, replay.audit.verify(initial, root)
    ) or meta["held_out_sha256"] != file_sha256(root / "stress_validation/run.json"):
        raise ValueError("The source wrist controllers or replay changed")
    write_json(
        output / "run.json",
        dict(
            meta,
            video_sha256=file_sha256(output / "replay.mp4"),
            poster_sha256=file_sha256(output / "poster.jpg"),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "root", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    render(**vars(p.parse_args()))
