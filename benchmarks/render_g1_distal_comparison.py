"""Replay paired held-out shots of two deployed G1 controllers.

The comparison is read-only. Choose the smallest observed clearance for
each controller on the stress batch, plus the largest ordinary clearance
loss. Reload the noisy native lift and require both deployments to reproduce
the recorded arena metrics, without aligning either release in time.
"""

import argparse
import re
import shutil
from contextlib import closing
from pathlib import Path

import audit_g1_distal_policy as audit
import compare_g1_distal_policy as pair
import numpy as np
import render_g1_distal_policy as film
import torch
from PIL import Image, ImageDraw
from record_g1_distal_policy import evidence
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_response import camera, recording

from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import _ring_gap
from embodiedforge.basketball.scene import DISTAL_COURTS, DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

POPULATIONS = ("validation", "stress_validation")
KIND = "g1-distal-matched-film"


def cases(reports):
    """Resolve ties in shard, slot order and skip duplicate extremes."""

    def gap(row, name):
        return row[name]["metrics"]["clearance_lower_mm"]

    regular, stressed = (reports[p]["trials"] for p in POPULATIONS)
    before, after = (min(stressed, key=lambda t: gap(t, name)) for name in pair.LABELS)
    yield "加压组 · 原版余量最小", True, before
    if before != after:
        yield "加压组 · 新版余量最小", True, after
    yield (
        "常规组 · 余量降幅最大",
        False,
        min(regular, key=lambda t: gap(t, "current") - gap(t, "previous")),
    )


def take(models, source, row, stress, *, separate=False):
    """Rebuild the entire noisy batch with each distinct pickup before selecting a slot."""
    shard, i = row["shard"], row["index"]
    p, k = divmod(i, audit.SHOTS)
    sampler = audit.challenge if stress else audit.samples
    index = audit.trial_profile(shard, p, stress=stress)
    batches = [
        sampler.collect(source, teacher, index)["launch"]
        for teacher, _ in (models if separate else models[:1])
    ]
    if separate:
        pair.check_inputs(*batches)
    spot, options = audit.condition(shard, i, batches[0][k], stress=stress)
    shots = []
    for j, (label, (_, actor)) in enumerate(zip(pair.LABELS, models, strict=True)):
        raw = batches[j if separate else 0][k]
        shot, data = audit.arena(actor, shard, i, raw, stress=stress)
        if any(row[label][name] != value for name, value in data.items()):
            raise ValueError("A replay differs from its held-out arena throw")
        shots.append(shot)
    return spot, options["radius"], shots


def schedule(i, delay, nearest):
    """Play at 1x then revisit both contacts at the 500 Hz integration rate."""
    start, stop = min(nearest) - 46, max(nearest) + 46
    if not 298 + delay < start < stop < STEPS:
        raise ValueError("Missing matched approach to rim")
    for t in range(0, STEPS, 10):
        yield film.Frame("close", i, t, 10, 1, f"第 {i + 1} 球" if t == 0 else "")
    for t in range(165 + delay, 293 + delay):
        yield film.Frame(
            "hands",
            i,
            t,
            1,
            28 if t == 228 + delay else 1,
            "指尖受力" if t == 165 + delay else "",
        )
    for t in range(start, stop + 1):
        yield film.Frame(
            "rim", i, t, 1, 46 if t in nearest else 1, "过圈余量" if t == start else ""
        )


def replay(root, previous):
    """Read both source reports, verify score arrays, and derive the timeline."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", previous) or previous == root.name:
        raise ValueError("Expected another local experiment name")
    roots = [root.parent / previous, root]
    models = [audit.verified(path) for path in roots]
    reports = {key: pair.checked_match(roots, models, key) for key in POPULATIONS}
    separate = reports[POPULATIONS[0]]["kind"] == pair.HANDOFF
    if any((v["kind"] == pair.HANDOFF) != separate for v in reports.values()) or [
        "stress_training" in audit.read(p / "entry/train/run.json") for p in roots
    ] != [separate, True]:
        raise ValueError("Different pickup lineage or stress training")
    rebalance = separate and "prior_release_rad" in audit.read(
        root / "base/train/run.json"
    )
    first, second = [m[1].manifest for m in models]
    if first["policy_sha256"] == second["policy_sha256"]:
        raise ValueError("Need distinct policies")
    controller = second["court_sha256"]
    items, plan, labels, chapters = [], [], [], []
    count = 0
    for i, (title, stress, row) in enumerate(cases(reports)):
        spot, radius, shots = take(
            models, roots[0] / "base/deploy/court.xml", row, stress, separate=separate
        )
        gaps = np.stack(
            [1000 * _ring_gap(shot.states[:, 36:39], radius) for shot in shots]
        )
        nearest = gaps.argmin(axis=1).tolist()
        delay = row["current"]["delay_ticks"]
        items.append((spot, radius, shots, gaps))
        labels.append(
            dict(
                **({"handoff": True} if separate else {}),
                **({"rebalance": True} if rebalance else {}),
                title=title,
                stress=stress,
                shard=row["shard"],
                index=row["index"],
                radius=radius,
                delay=delay,
                distance=spot.distance,
                nearest=nearest,
                records=[evidence(shot) for shot in shots],
            )
        )
        for f in schedule(i, delay, nearest):
            if f.mark:
                chapters.append(
                    dict(title=f.mark, start_frame=count, native_step=f.tick, index=i)
                )
            count += f.count
            plan.append(f)
    meta = dict(
        kind=KIND,
        previous=previous,
        policy_sha256=second["policy_sha256"],
        previous_sha256=first["policy_sha256"],
        court_sha256=controller,
        matched_sha256={
            k: file_sha256(root / "matched" / f"{k}.json") for k in POPULATIONS
        },
        fps=film.FPS,
        dt=DT,
        frames=count,
        chapters=chapters,
        examples=labels,
    )
    return meta, items, plan, reports


def frame(view, case, f, spot, records, gaps):
    canvas = Image.new("RGB", film.SIZE, INK)
    draw = ImageDraw.Draw(canvas)
    i, t = f.index, f.tick
    factor = "定格" if f.count > 1 else f"{f.stride * DT * film.FPS:g}×"
    film.titlebar(
        draw,
        f"第 {i + 1} 球",
        f"{case['title']}    {spot.distance:.3f} 米    ·    延迟 {case['delay'] * 2} ms",
        f"{factor}      {t * 2:04d} ms",
    )
    if f.mode == "hands":
        cam = film.hand_camera(records[0], spot, t, case["delay"])
        note = "同一初始状态、噪声与延迟。柱长表示法向力，亮色表示大于 0.1 N。"
    elif f.mode == "rim":
        cam = film.rim_camera(spot)
        note = (
            "曲线放大显示靠近篮圈时的间隙。负值表示几何重叠，碰圈按实际仿真接触判定。"
        )
    else:
        cam = camera(records[0], spot, t, "wide")
        note = (
            "从保留测试中选择的极端样本。两侧均由导出的 ONNX 从初始姿态完成同一次投篮。"
        )
    if case.get("wrist"):
        versions = tuple(case["labels"])
        if f.mode == "close":
            note = "两侧从同一复位开始，各自读取关节角，完整执行 ONNX 控制。"
    elif case.get("rebalance"):
        versions = ("原版   /   双臂联训", "新版   /   双指调力")
    elif case.get("handoff"):
        versions = ("原版   /   加压训练", "新版   /   双臂联训")
    else:
        versions = ("原版   /   全手拟合", "新版   /   加压训练")
    for j, (x, rec, m) in enumerate(
        zip(film.LEFT, records, case["records"], strict=True)
    ):
        text(draw, (x, 136), versions[j], 29, PALE)
        verdict, tint = film.outcome(m)
        if case.get("wrist") and not m["motion_valid"]:
            verdict, tint = verdict + "   ·   动作无效", RED
        text(draw, (x + 903, 136), verdict, 27, tint, anchor="rm")
        pixels = view.frame(rec, t, [0], camera=cam, traces=f.mode == "close")
        canvas.paste(Image.fromarray(pixels), (x, 175))
        margin = m["clearance_lower_mm"]
        color = MINT if margin > 0 else RED
        if f.mode == "hands":
            film.fingers(draw, x, rec.hand_region_loads_n[0], t)
        elif f.mode == "rim":
            text(draw, (x, 735), f"当前间隙    {gaps[j, t]:+.2f} mm", 26, PALE)
            text(
                draw,
                (x + 905, 735),
                f"余量下界    {margin:+.2f} mm",
                30,
                color,
                anchor="rm",
            )
            film.gap_line(
                draw, x, gaps[j], t, AMBER if j == 0 else MINT, case["nearest"]
            )
        else:
            film.cells(
                draw,
                x,
                (
                    ("预测偏差", f"{10 * m['free_radial_cm']:.2f} mm", PALE),
                    ("入射角", f"{m['free_entry_deg']:.2f}°", film.BLUE),
                    ("过圈余量下界", f"{margin:+.2f} mm", color),
                ),
            )
    draw.line((40, 975, 1879, 975), fill=SLATE, width=2)
    text(draw, (40, 1022), note, 24, SOFT)
    text(
        draw,
        (1879, 1023),
        f"500 Hz    /    {case['shard']} · {case['index']}",
        21,
        film.BLUE,
        "mono",
        "rm",
    )
    return canvas


def render(root, previous, output, *, g1=None, preview=False):
    torch.set_num_threads(1)
    meta, items, plan, _ = replay(root, previous)
    output.mkdir(parents=True, exist_ok=False)

    def images():
        for i, (spot, radius, shots, gaps) in enumerate(items):
            case = meta["examples"][i]
            records = [recording(shot) for shot in shots]
            with closing(
                View(
                    g1,
                    *film.PANE,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    middle_capsule=True,
                    distal_capsules=DISTAL_COURTS[meta["court_sha256"]],
                    ball_radius=radius,
                )
            ) as view:
                for f in plan:
                    if f.index != i:
                        continue
                    if f.mark:
                        print("Chapter", case["title"], f.mark, flush=True)
                    if preview and f.tick != 330 and f.count == 1:
                        continue
                    image = frame(view, case, f, spot, records, gaps)
                    if preview:
                        image.save(output / f"{i}-{f.mode}-{f.tick}.jpg", quality=95)
                        continue
                    if i == 0 and f.mode == "rim" and f.tick == case["nearest"][0]:
                        image.save(output / "poster.jpg", quality=96)
                    for _ in range(f.count):
                        yield image

    if preview:
        list(images())
        return
    encode_frames(output, film.FPS, shutil.which("ffmpeg"), images(), film.SIZE)
    write_json(
        output / "run.json",
        dict(
            meta,
            video_sha256=file_sha256(output / "replay.mp4"),
            poster_sha256=file_sha256(output / "poster.jpg"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "previous",
        help="Name of the earlier experiment under the same parent directory",
    )
    p.add_argument("output", type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    render(**vars(p.parse_args()))
