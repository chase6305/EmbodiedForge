"""Render actual pose samples and the simulated net, one independent trial per shot."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import g1_fine_film as film
import numpy as np
from PIL import Image, ImageDraw

from embodiedforge.basketball.motion import Spot
from embodiedforge.runtime.hashing import file_sha256

BANK = [
    (1, "wide", 0, 240, 2),
    (41, "release", 30, 77, 1),
    (41, "pads", 0, 64, 1),
    (41, "basket", 121, 215, 1),
    (65, "wide", 0, 240, 2),
    (105, "basket", 118, 224, 1),
    (81, "wide", 0, 240, 2),
    (89, "rear", 0, 240, 2),
    (89, "basket", 126, 235, 1),
]
COURT = [
    (4, "wide", 0, 190, 2),
    (4, "release", 26, 76, 1),
    (4, "pads", 0, 64, 1),
    (4, "basket", 120, 180, 1),
    (11, "wide", 0, 190, 2),
    (11, "rear", 0, 190, 2),
    (11, "basket", 125, 181, 1),
    (7, "wide", 0, 190, 2),
]
TITLES = {
    "bank": "打板投篮",
    "base": "原版出手",
    "high": "高弧线",
    "direct": "低弧线",
    "spin": "加强后旋",
}


def camera(spot, mode, tick, left, data):
    a = spot.angle
    origin = spot.origin
    direction = -1 if left else 1
    if mode == "pads":
        # Follow the actual ball through release, then let it leave the frame.
        center = data.states[0, min(tick, int(data.release // 20)), 36:39]
        return a + direction * 68, 12, 0.68, center
    if mode == "wide":
        return a + 82, -8.0, 7.50, [*(origin * 0.48), 1.84]
    if mode == "release":
        h = np.clip((tick - 32) / 23, 0, 1)
        return (
            a + 180 + direction * 45,
            -6,
            2.56,
            [*(origin * 0.923), 1.07 + 0.50 * h * h * (3 - 2 * h)],
        )
    if mode == "basket":
        return 45 if a <= 0 else -45, -10, 3.05, [0, 0, 3.09]
    if mode == "rear":
        return a + direction * 16, -9, 6.9, [*(origin * 0.53), 1.97]
    raise ValueError("Unknown camera")


def load(folder, name):
    manifest = json.loads((folder / "run.json").read_text())
    source = folder / "shots.jsonl"
    if not manifest["net"] or file_sha256(source) != manifest["shots"]:
        raise ValueError("Expected matching court records")
    rows = [json.loads(x) for x in source.read_text().splitlines()]
    chapters = BANK if name == "bank" else COURT
    clips = []
    for idx, mode, start, end, step in chapters:
        row = rows[idx]
        path = folder / (f"{idx:03}.npz" if name == "bank" else f"{idx:02}.npz")
        with np.load(path, allow_pickle=False) as z:
            pose = z["pose"]
            net = z["net"]
            distal = z["distal"][:, 1, [1, 0]]
            release = int(z["release"])
            if (
                row["slot"] != idx
                or row["substeps"] != 4
                or row["trial"]["delay"]
                or len(pose) < end
                or len(net) != len(pose)
                or z["release"] * 0.5 != row["shot"]["release_ms"]
            ):
                raise ValueError("Recording and trial disagree")
        data = SimpleNamespace(
            distal=distal,
            release=release,
            states=pose[None],
            net=net[None],
            run={"court": "arena"},
        )
        hand = row.get("hand", manifest.get("hand"))
        clips.append((mode, range(start, end, step), data, row, hand == "left"))
    return clips


def caption(frame, spot, name, side, mode, tick, speed, result, data):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rounded_rectangle((44, 36, 462, 152), 16, fill=(4, 16, 26, 221))
    film.text(draw, 68, 72, TITLES[name], 34)
    film.text(draw, 430, 72, side, 26, film.MINT, anchor="rm")
    film.number(
        draw, 68, 118, f"{spot.distance:.2f} m   {spot.angle:+.0f}°", 24, film.FADED
    )
    film.text(
        draw, 430, 118, "半速" if speed == 1 else "实速", 23, film.FADED, anchor="rm"
    )
    draw.rounded_rectangle((44, 980, 519, 1048), 16, fill=(4, 16, 26, 221))
    film.text(draw, 68, 1013, "G1    /    MuJoCo 仿真", 23)
    film.number(draw, 484, 1013, f"{tick / 100:.2f} s", 24, film.MINT, "rm")
    if mode == "pads":
        for i, label in enumerate(("食指", "中指")):
            y = 915 + 68 * i
            draw.rounded_rectangle((1498, y, 1870, y + 57), 13, fill=(4, 16, 26, 221))
            film.text(
                draw, 1524, y + 27, label, 23, film.MINT if i == 0 else film.APRICOT
            )
            film.number(
                draw,
                1847,
                y + 28,
                f"{data.distal[tick * 20, i]:.2f} N",
                23,
                film.WHITE,
                "rm",
            )
    if mode == "basket" and name == "bank":
        for i, (key, label) in enumerate(
            [("first_board_tick", "触板"), ("first_rim_tick", "触圈")]
        ):
            native = result[key]
            if native is not None and tick * 20 >= native:
                y = 915 + 68 * i
                draw.rounded_rectangle(
                    (1498, y, 1870, y + 57), 13, fill=(4, 16, 26, 221)
                )
                film.text(
                    draw, 1524, y + 27, label, 23, film.APRICOT if i == 0 else film.MINT
                )
                film.number(
                    draw, 1847, y + 28, f"{native * 0.5:.1f} ms", 23, film.WHITE, "rm"
                )
    return image


def render(folder, output, name, g1, interval, preview):
    clips = load(folder, name)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
        with film.camera(g1, *film.SIZE) as view:
            for k, (mode, ticks, data, row, left) in enumerate(clips):
                spot = Spot(**row["trial"]["spot"])
                print(k, spot.name, mode, flush=True)
                for tick in ticks:
                    if preview and tick != ticks[len(ticks) // 2]:
                        continue
                    start = time.monotonic()
                    frame = view.frame(
                        data, tick, [0], camera=camera(spot, mode, tick, left, data)
                    )
                    image = caption(
                        frame,
                        spot,
                        name,
                        "左手" if left else "右手",
                        mode,
                        tick,
                        ticks.step,
                        row["shot"],
                        data,
                    )
                    if preview:
                        image.save(output / f"{k}.jpg", quality=91)
                    else:
                        yield image
                    if interval:
                        time.sleep(max(0, interval + start - time.monotonic()))

    if preview:
        list(frames())
    else:
        film.encode(
            output,
            frames(),
            "ffmpeg",
            dict(
                style=name,
                source=file_sha256(folder / "shots.jsonl"),
                chapters=BANK if name == "bank" else COURT,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("name", choices=TITLES)
    p.add_argument("--g1", type=Path)
    p.add_argument("--interval", type=float, default=0.0)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    render(a.folder, a.output, a.name, a.g1, a.interval, a.preview)
