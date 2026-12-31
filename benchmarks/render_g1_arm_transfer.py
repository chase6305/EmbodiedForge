"""Compare the same right-hand transfer from two native G1 recordings."""

import argparse
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from render_g1_hand_camera import FPS, PALETTE, SIZE, image, load
from render_g1_progress import INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, RUBBER_CAPSULES_SHA256
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FIRST = 201
STOP = 229
FOCUS = 220
THRESHOLD_N = 0.1
KEYS = (
    "dt",
    "spot",
    "name",
    "court_sha256",
    "g1_sha256",
    "sides",
    "tips",
    "radius",
    "materials",
    "bodies",
)


def paired(left, right):
    before, spec, _ = left
    after, other, _ = right
    if (
        any(before[k] != after[k] for k in KEYS)
        or before["court_sha256"] != RUBBER_CAPSULES_SHA256
        or before["policy_sha256"] == after["policy_sha256"]
        or any(a["release"] < STOP for a in (before, after))
        or any(
            spec[k] != other[k]
            for k in ("width", "height", "samples", "script_sha256", "blender")
        )
    ):
        raise ValueError("Expected different policies in identical G1 hand scenes")


def reading(values):
    scores = {}
    for key in ("force_n", "mesh_mm", "collider_mm"):
        scores[key] = values[key][FIRST:STOP, 1, :2].tolist()
    force = values["force_n"][FIRST:STOP, 1, :2]
    scores["loaded_index_ticks"] = int((force[:, 0] > THRESHOLD_N).sum())
    scores["loaded_pair_ticks"] = int((force > THRESHOLD_N).all(1).sum())
    scores["min_index_n"] = float(force[:, 0].min())
    return scores


def panel(draw, x, label, color, values, tick):
    text(draw, (x, 115), label, 32, color)
    y = 115
    loaded = values["loaded_pair_ticks"]
    text(
        draw,
        (x + 897, y),
        f"双指同时承力    {loaded} / {STOP - FIRST}  帧",
        25,
        SOFT,
        anchor="rm",
    )
    i = tick - FIRST
    index, middle = values["force_n"][i]
    fields = (
        ("食指法向力", f"{index:.2f} N", PALETTE[0]),
        ("中指法向力", f"{middle:.2f} N", PALETTE[1]),
        ("食指手模间隙", f"{values['mesh_mm'][i][0]:+.2f} mm", PALE),
        ("食指碰撞体间隙", f"{values['collider_mm'][i][0]:+.2f} mm", PALE),
    )
    for j, (name, digits, shade) in enumerate(fields):
        a = x + 3 + 224 * j
        text(draw, (a, 696), name, 24, SOFT)
        text(draw, (a, 745), digits, 34, shade, "mono")
    series = np.asarray(values["force_n"])
    top = max(30, int(np.ceil(np.max(series) / 10)) * 10)

    def coord(t):
        return x + 58 + round(805 * (t - FIRST) / (STOP - 1 - FIRST))

    def vertical(f):
        return 935 - round(129 * f / top)

    for force in (0, top // 2, top):
        h = vertical(force)
        draw.line((coord(FIRST), h, coord(STOP - 1), h), fill=SLATE, width=2)
        text(draw, (x + 39, h), str(force), 20, SOFT, "mono", "rm")
    for t in (FIRST, 210, 219, STOP - 1):
        text(
            draw, (coord(t), 969), f"{round(1000 * t * DT)} ms", 21, SOFT, "mono", "mm"
        )
    cursor = coord(tick)
    draw.line((cursor, 790, cursor, 947), fill=PALE, width=2)
    for j in (1, 0):
        points = [(coord(FIRST + k), vertical(v)) for k, v in enumerate(series[:, j])]
        draw.line(points, fill=PALETTE[j], width=5, joint="curve")
        cx, cy = points[i]
        draw.ellipse(
            (cx - 8, cy - 8, cx + 8, cy + 8), fill=PALETTE[j], outline=INK, width=2
        )


def frame(images, readings, name, tick, *, preview, held, rebalance=False):
    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas)
    text(draw, (34, 43), "右手推球", 40)
    text(draw, (244, 48), "G1   /   " + name, 26, SOFT, "bold")
    text(draw, (960, 44), f"{round(1000 * DT * tick)} ms", 42, MINT, "mono", "mm")
    text(
        draw,
        (1883, 43),
        "指尖跟拍    /    " + ("定格" if held else "100 倍慢放"),
        24,
        SOFT,
        anchor="rm",
    )
    draw.line((34, 79, 1885, 79), fill=SLATE, width=2)
    draw.line((960, 105, 960, 989), fill=SLATE, width=2)
    for j, photo in enumerate(images):
        x = 34 + 944 * j
        canvas.paste(photo.resize((912, 513), Image.Resampling.LANCZOS), (x, 151))
        labels = ("双臂联训", "双指调力") if rebalance else ("原控制器", "双臂联训")
        label = labels[j] + (" · 瞄准校准前" if j and preview else "")
        panel(draw, x + 5, label, MINT if j else PALE, readings[j], tick)
    draw.line((34, 1000, 1885, 1000), fill=SLATE, width=2)
    text(
        draw,
        (36, 1040),
        "同一球位和碰撞体，仿真每 2 毫秒采样一次。食指和中指各超过 0.1 牛时计为双指承力。",
        24,
        SOFT,
    )
    text(
        draw,
        (1883, 1040),
        "间隙为正表示分离，为负表示几何重叠。",
        24,
        SOFT,
        anchor="rm",
    )
    return canvas


def timing(tick):
    """The film holds selected poses without adding physical samples."""
    if not FIRST <= tick < STOP:
        raise ValueError("Expected a physical sample in the transfer window")
    held = tick in (FOCUS, 222, 228)
    return held, 64 if held else 10


def frames_for_pair(images):
    """Reconstruct every source image and the duration of its appearance."""
    result = []
    position = 0
    for t in range(FIRST, STOP):
        held, count = timing(t)
        result.append(
            dict(
                view="detail",
                tick=t,
                frame=position,
                held=held,
                count=count,
                images_sha256=[index[t] for index in images],
            )
        )
        position += count
    return result


def check_measurements(recorded, tips):
    """Verify loaded ticks and displayed measurements against the arena audit."""
    if tips.shape != (STOP - FIRST, 2, 3) or not np.isfinite(tips).all():
        raise ValueError("Expected all physical samples for the two right fingertips")
    for i, key in enumerate(("force_n", "mesh_mm", "collider_mm")):
        a = np.asarray(recorded[key])
        if a.shape != tips.shape[:2] or not np.allclose(
            a, tips[..., i], rtol=0, atol=1.0e-6
        ):
            raise ValueError(f"Incorrect right fingertip {key}")
    load = tips[..., 0] > THRESHOLD_N
    if (
        recorded["loaded_pair_ticks"] != load.all(1).sum()
        or recorded["loaded_index_ticks"] != load[:, 0].sum()
        or not np.isclose(
            recorded["min_index_n"], tips[:, 0, 0].min(), atol=1.0e-6, rtol=0
        )
    ):
        raise ValueError("Different loaded finger frames")


def render(
    before,
    old_frames,
    after,
    new_frames,
    output,
    *,
    preview=False,
    still=False,
    previous=None,
    rebalance=False,
):
    if previous is not None and (
        not re.fullmatch(r"[A-Za-z0-9_-]+", previous) or preview or still
    ):
        raise ValueError("Specify a sibling experiment only for a complete final movie")
    source = load(before, old_frames)
    current = load(after, new_frames)
    paired(source, current)
    records = [reading(a[2]) for a in (source, current)]
    name = source[0]["name"]
    output.mkdir(parents=True, exist_ok=False)
    timeline = []
    poster = output / ("poster.png" if previous is None else "poster.jpg")

    def frames():
        start = 0
        for tick in [FOCUS] if still else range(FIRST, STOP):
            held, count = timing(tick)
            if still:
                count = 1
            row = dict(tick=tick, view="detail", frame=start, count=count, held=held)
            images, hashes = zip(
                *(image(folder, row) for folder in (old_frames, new_frames)),
                strict=True,
            )
            canvas = frame(
                images,
                records,
                name,
                tick,
                preview=preview,
                held=held,
                rebalance=rebalance,
            )
            if tick == FOCUS:
                canvas.save(poster, quality=96, subsampling=0)
            timeline.append(dict(**row, images_sha256=hashes))
            start += count
            for _ in range(count):
                yield canvas

    if still:
        list(frames())
    else:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Need ffmpeg to encode the handoff comparison")
        encode_frames(output, FPS, ffmpeg, frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-arm-handoff-comparison",
            preview=preview,
            **({"rebalance": True} if rebalance else {}),
            fps=FPS,
            dt=DT,
            start=FIRST,
            stop=STOP,
            threshold_n=THRESHOLD_N,
            captures=[source[0], current[0]],
            renders=[source[1], current[1]],
            readings=records,
            timeline=timeline,
            frames=sum(row["count"] for row in timeline),
            video_sha256=None if still else file_sha256(output / "replay.mp4"),
            poster_sha256=file_sha256(poster),
            **(
                dict(
                    previous=previous,
                    policy_sha256=current[0]["policy_sha256"],
                    court_sha256=current[0]["court_sha256"],
                )
                if previous is not None
                else {}
            ),
        ),
    )
    print("Loaded pair", *[r["loaded_pair_ticks"] for r in records])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "old_frames", "after", "new_frames", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--still", action="store_true")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--rebalance",
        action="store_true",
        help="Label a paired handoff and the subsequent two-finger refinement",
    )
    parser.add_argument(
        "--previous",
        help="Sibling experiment name when publishing an interactive comparison",
    )
    render(**vars(parser.parse_args()))
