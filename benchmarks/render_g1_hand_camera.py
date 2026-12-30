"""Make a slow replay from a verified native recording and Cycles stills.

The scene archive stays local. The small public table in run.json gives
pre-integration forces and two independent distances at each sampled pose.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from render_g1_progress import INK, MINT, PALE, SLATE, SOFT, text
from render_g1_rise import COLORS, NAMES

from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
IMAGE = (1440, 810)
SIZE = (1920, 1080)
TIPS = ("index", "middle", "ring")
EXTENDED_TIPS = TIPS + ("little",)
LABELS = NAMES + ("小指",)
PALETTE = COLORS + ("#68e5af",)
TITLES = dict(full="双手接球", track="右手举球", left="左手撤离", detail="右手推球")
# First, last (inclusive), native steps per sample, repetitions at 50 fps.
TAKES = dict(
    full=(0, 296, 4, 2),
    track=(110, 216, 2, 3),
    left=(205, 260, 1, 4),
    detail=(180, 277, 1, 5),
)
# Freeze recorded poses at these timestamps. Never interpolate positions.
HOLDS = dict(
    full=(36,),
    track=(150, 186),
    left=(215, 231, 240),
    detail=(190, 202, 220, 226, 227, 228, 229, 250, 266, 267),
)


def schedule(*, detail_only=False, clean=False):
    """Return the start frame and visible physics time for every image."""
    frame = 0
    for view, (first, end, stride, repeats) in TAKES.items():
        if detail_only and view != "detail":
            continue
        for tick in range(first, end + 1, stride):
            held = not clean and tick in HOLDS[view]
            count = (
                (2 if view == "detail" else 1) if clean else (55 if held else repeats)
            )
            yield dict(view=view, tick=tick, frame=frame, count=count, held=held)
            frame += count


def validate(meta, spec, forces, visual, contact, hand):
    """Reject a changed clock, wrong hand order or inconsistent contact."""
    if (
        meta["kind"] != "g1-hand-camera"
        or spec["kind"] != "g1-hand-camera-frames"
        or spec["scene_sha256"] != meta["scene_sha256"]
        or (spec["width"], spec["height"]) != IMAGE
        or meta["dt"] != DT
        or tuple(meta["sides"]) != tuple(SIDES)
        or tuple(meta["tips"]) not in (TIPS, EXTENDED_TIPS)
        or not (0 < meta["release"] < meta["count"])
        or meta["positive_rays"]
        or meta["positive_colliders"]
    ):
        raise ValueError("Mismatched hand camera or positive loaded gap")
    shape = (meta["count"], len(SIDES), len(meta["tips"]))
    if (
        hand.shape != shape[:2]
        or not np.isfinite(hand).all()
        or any(
            x.shape != shape or not np.isfinite(x).all()
            for x in (forces, visual, contact)
        )
        or (forces < 0).any()
        or (hand < 0).any()
        or (forces.sum(-1) > hand + 1e-6).any()
        or np.any((forces > 1e-6) & ((visual > 1e-5) | (contact > 1e-5)))
    ):
        raise ValueError("Inconsistent fingertip readings")


def load(capture, folder):
    meta = json.loads((capture / "run.json").read_bytes())
    spec = json.loads((folder / "run.json").read_bytes())
    for key in ("scene", "surfaces"):
        if file_sha256(capture / f"{key}.npz") != meta[f"{key}_sha256"]:
            raise ValueError(f"Changed {key} data")
    with np.load(capture / "scene.npz", allow_pickle=False) as data:
        force = data["forces"]
        center = data["transforms"][:, None, None, -1, :3, 3]
        pads = data["pads"]
    with np.load(capture / "surfaces.npz", allow_pickle=False) as data:
        if tuple(meta["tips"]) == EXTENDED_TIPS:
            pads = np.concatenate((pads, data["little_pad_m"][:, :, None, :]), axis=2)
            force = np.concatenate((force, data["little_load_n"][:, :, None]), axis=2)
        visual = data["mesh_gap_mm"]
        contact = data["collider_gap_mm"]
        hand = data["hand_loads_n"]
    gap = 1000 * (np.linalg.norm(pads - center, axis=-1) - meta["radius"])
    validate(meta, spec, force, visual, contact, hand)
    np.testing.assert_allclose(contact, gap, atol=1e-6, rtol=0)
    return (
        meta,
        spec,
        dict(force_n=force, mesh_mm=visual, collider_mm=contact, hand_n=hand),
    )


def image(folder, row):
    path = folder / f"{row['view']}-{row['tick']:04d}.png"
    expected = path.with_suffix(".sha256").read_text()
    if file_sha256(path) != expected:
        raise ValueError(f"Rendering changed at {path}")
    with Image.open(path) as source:
        if source.size != IMAGE or source.mode != "RGB":
            raise ValueError("Expected full RGB render")
        return source.copy(), expected


def digits(draw, x, y, value, size, color=PALE):
    text(draw, (x, y), value, size, color, "mono", "rm")


def panel(draw, row, values, meta):
    view, tick = row["view"], row["tick"]
    right = int(view != "left")
    x = 1476
    text(draw, (x, 50), "G1    /    " + meta["name"], 24, SOFT, "bold")
    text(draw, (x, 115), TITLES[view], 48)
    digits(draw, 1882, 121, f"{round(1000 * DT * tick)} ms", 34, MINT)
    first, end, stride, repeat = TAKES[view]
    slowdown = repeat / (FPS * DT * stride)
    speed = "定格" if row["held"] else f"慢放 {slowdown:g} 倍"
    text(draw, (x, 182), f"{speed}    /    同一球场回放", 25, SOFT)
    draw.line((x, 226, 1882, 226), fill=SLATE, width=3)
    side = "右手" if right else "左手"
    text(draw, (x, 273), side + "指尖", 31)
    text(draw, (1882, 273), "法向力   N", 23, SOFT, anchor="rm")
    n = len(meta["tips"])
    entries = list(zip(LABELS[:n], PALETTE[:n], strict=True))
    for i, (name, color) in enumerate(entries):
        y = 335 + 58 * i
        text(draw, (x, y), name, 26, color)
        force = values["force_n"][tick, right, i]
        digits(draw, 1882, y, f"{force:.3f}", 31, color if force > 1e-6 else SOFT)
        draw.rounded_rectangle((x + 100, y - 7, x + 274, y + 7), radius=7, fill=SLATE)
        if force > 1e-6:
            length = max(2, round(min(force / 30, 1) * 174))
            draw.rounded_rectangle(
                (x + 100, y - 7, x + 100 + length, y + 7),
                radius=min(length // 2, 7),
                fill=color,
            )
    draw.line((x, 549, 1882, 549), fill=SLATE, width=3)
    text(draw, (x, 603), "间隙", 25)
    text(draw, (1718, 603), "手模", 24, SOFT, anchor="rm")
    text(draw, (1882, 603), "碰撞体", 24, SOFT, anchor="rm")
    for i, (name, color) in enumerate(entries):
        y = 655 + 45 * i
        text(draw, (x, y), name, 25, color)
        for key, pos in (("mesh_mm", 1718), ("collider_mm", 1882)):
            value = values[key][tick, right, i]
            digits(draw, pos, y, f"{value:+.3f}", 26)
    text(draw, (x, 849), "间隙单位为毫米", 26)
    text(draw, (x, 902), "正值分离，负值几何重叠", 24, SOFT)
    text(draw, (x, 946), "以仿真法向力判断是否承力", 24, SOFT)
    draw.line((x, 979, 1882, 979), fill=SLATE, width=3)
    text(draw, (x, 1026), "左右手总法向力", 22, SOFT)
    pair = values["hand_n"][tick]
    digits(draw, 1882, 1026, f"{pair[0]:.1f} / {pair[1]:.1f} N", 22)


def plot(draw, row, force):
    view, tick = row["view"], row["tick"]
    side = int(view != "left")
    first, end = TAKES[view][:2]
    series = force[first : end + 1, side]
    top = max(30, 10 * np.ceil(series.max() / 10))
    x0, x1 = 106, 1380
    y0, y1 = 887, 1021
    X = np.linspace(x0, x1, len(series)).round().astype(int)
    Y = (y1 - (y1 - y0) * series / top).round().astype(int)
    hand = "右手" if side else "左手"
    text(draw, (34, 848), hand + "指尖法向力", 25)
    colors = PALETTE[: series.shape[-1]]
    for i, (name, color) in enumerate(zip(LABELS[: len(colors)], colors, strict=True)):
        x = 280 + 136 * i
        draw.line((x, 849, x + 28, 849), fill=color, width=5)
        text(draw, (x + 40, 848), name, 23, color)
    text(draw, (1400, 848), "每个采样点间隔 2 毫秒", 22, SOFT, anchor="rm")
    for fraction in (0.0, 0.5, 1.0):
        y = round(y1 + (y0 - y1) * fraction)
        draw.line((x0, y, x1, y), fill=SLATE, width=2)
        digits(draw, 88, y, f"{top * fraction:g} N", 19, SOFT)
    for k in np.linspace(first, end, 5).round().astype(int):
        x = int(X[k - first])
        text(draw, (x, 1050), f"{round(1000 * DT * k)} ms", 19, SOFT, "mono", "mm")
    for i, color in enumerate(colors):
        draw.line(
            list(zip(X.tolist(), Y[:, i].tolist(), strict=True)),
            fill=color,
            width=4,
            joint="curve",
        )
    k = tick - first
    x = int(X[k])
    draw.line((x, y0 - 8, x, y1 + 4), fill=PALE, width=2)
    for i, color in enumerate(colors):
        y = int(Y[k, i])
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color, outline=INK, width=2)


def annotate(rendered, row, values, meta):
    frame = Image.new("RGB", SIZE, INK)
    frame.paste(rendered, (0, 0))
    draw = ImageDraw.Draw(frame)
    panel(draw, row, values, meta)
    plot(draw, row, values["force_n"])
    return frame


def title(row):
    return f"{TITLES[row['view']]}  {round(1000 * DT * row['tick'])} 毫秒"


def render(capture, folder, output, *, detail_only=False, clean=False, stills=None):
    meta, spec, values = load(capture, folder)
    timeline = list(schedule(detail_only=detail_only, clean=clean))
    if max(r["tick"] for r in timeline) >= meta["count"]:
        raise ValueError("Capture is shorter than this camera sequence")
    if stills:
        chosen = {(view, int(tick)) for view, tick in stills}
        timeline = [r for r in timeline if (r["view"], r["tick"]) in chosen]
        if not timeline or len(timeline) != len(chosen):
            raise ValueError("Choose sampled camera poses")
    ffmpeg = shutil.which("ffmpeg")
    if not stills and not ffmpeg:
        raise RuntimeError("ffmpeg is required for video output")
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def frames():
        previous = None
        for row in timeline:
            still, sha = image(folder, row)
            row["image_sha256"] = sha
            if row["held"] or previous != row["view"]:
                chapters.append(dict(frame=row["frame"], title=title(row)))
            previous = row["view"]
            film = still if clean else annotate(still, row, values, meta)
            if stills:
                film.save(output / f"{row['view']}-{row['tick']:04d}.png")
                continue
            if row["view"] == "detail" and row["tick"] == 229:
                film.save(output / "poster.jpg", quality=96, subsampling=0)
            for _ in range(row["count"]):
                yield film

    if stills:
        list(frames())
        return
    encode_frames(output, FPS, ffmpeg, frames(), IMAGE if clean else SIZE)
    if any(
        file_sha256(capture / f"{key}.npz") != meta[f"{key}_sha256"]
        for key in ("scene", "surfaces")
    ):
        raise ValueError("Capture changed during rendering")
    write_json(
        output / "run.json",
        dict(
            kind="g1-hand-camera-film",
            fps=FPS,
            dt=DT,
            detail_only=detail_only,
            clean=clean,
            capture=meta,
            render=spec,
            chapters=chapters,
            timeline=timeline,
            readings={k: a.round(9).tolist() for k, a in values.items()},
            frames=timeline[-1]["frame"] + timeline[-1]["count"],
            video_sha256=file_sha256(output / "replay.mp4"),
            poster_sha256=file_sha256(output / "poster.jpg"),
        ),
    )
    print(chapters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for directory in ("capture", "folder", "output"):
        parser.add_argument(directory, type=Path)
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--detail-only", action="store_true")
    parser.add_argument("--still", nargs=2, action="append", dest="stills")
    render(**vars(parser.parse_args()))
