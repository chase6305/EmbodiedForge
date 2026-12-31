"""Show two loaded holds and align the right-hand releases of verified shots."""

import argparse
import csv
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

from PIL import Image, ImageDraw

from embodiedforge.basketball.film import CYAN, GOLD, INK, MUTED, WHITE, _font
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View


def frames(sources, info, readings, spot, index, fps, output):
    def label(x, y, text, size=28, color=WHITE, anchor="lm", style="cn"):
        draw.text((x, y), text, anchor=anchor, font=_font(size, style), fill=color)

    for i in range(12 * fps):
        # First orbit a single recorded pose. Then match the release
        # phases, showing each simulation clock separately.
        frozen = i < 4 * fps
        u = i / (4 * fps - 1) if frozen else (i - 4 * fps) / (8 * fps - 1)
        f = u * u * (3 - 2 * u)
        az = 96 + 183 * f if frozen else 95 - 30 * f
        dist = 0.84 if frozen else 0.87 + 0.25 * f
        image = Image.new("RGB", (1920, 1080), INK)
        draw = ImageDraw.Draw(image)
        title = "起手定格" if frozen else "右手离球对齐"
        label(
            44,
            47,
            f"G1     /     {spot.name}     ·     {spot.distance:.2f} m",
            26,
            MUTED,
            style="mono",
        )
        label(1876, 47, f"{title}     /     同视角跟球", 28, WHITE, "rm")
        for j, (data, view, key) in enumerate(sources):
            row = info[key]
            release = round(row["right"]["off_ms"] / (DT * 1000))
            if frozen:
                k = 0
            elif u <= 0.92:
                k = round(u * release / 0.92)
            else:
                k = release + round((u - 0.92) * 13 / 0.08)
            x = 960 * j
            center = data.states[index, k, 36:39].copy()
            center[2] -= 0.055 + (0 if frozen else 0.053 * f)
            camera = (spot.angle + az, -6, dist, center)
            frame = view.frame(data, k, [index], camera=camera)
            image.paste(Image.fromarray(frame), (x, 96))
            color = (GOLD, CYAN)[j]
            draw.rectangle((x, 92, x + 959, 95), fill=color)
            draw.rounded_rectangle((x + 34, 127, x + 344, 196), radius=15, fill=INK)
            label(x + 60, 160, ("旧版  ·  单点支撑", "新版  ·  分区接触")[j], 29, color)
            ms = round(k * DT * 1000)
            draw.rounded_rectangle((x + 730, 127, x + 923, 196), radius=15, fill=INK)
            label(x + 894, 160, f"{ms:3d} ms", 30, WHITE, "rm", "mono")
            for n, side in enumerate(SIDES):
                measure = readings[row["form"], side, ms]
                y = 865 + n * 65
                label(x + 50, y, ("左手", "右手")[n], 28, color)
                label(x + 151, y, "掌区间隙", 23, MUTED)
                label(
                    x + 453,
                    y,
                    f"{float(measure['palm_gap_mm']):.1f} mm",
                    32,
                    WHITE,
                    "rm",
                    "mono",
                )
                label(x + 520, y, "受力指", 23, MUTED)
                label(x + 640, y, measure["loaded_digits"], 32, WHITE, "rm", "mono")
                label(
                    x + 909,
                    y,
                    f"{float(measure['normal_n']):.2f} N",
                    32,
                    WHITE,
                    "rm",
                    "mono",
                )
        draw.line((960, 96, 960, 959), fill="#476277", width=2)
        draw.line((44, 984, 1876, 984), fill="#38576c", width=2)
        label(
            44,
            1030,
            "掌区按腕部向前 105 mm 截取，间隙按三维网格测量。每指法向力达到 0.10 N 计为受力。",
            24,
            MUTED,
        )
        label(1876, 1030, "刚性手模     /     500 Hz", 24, MUTED, "rm")
        if i == 0:
            image.save(output / "poster.jpg", quality=96)
        yield image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path, help="compare_g1_grip.py output directory")
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--fps", type=int, choices=(25, 50), default=50)
    args = parser.parse_args()
    info = json.loads((args.output / "comparison.json").read_text(encoding="utf-8"))
    index = [s.name for s in SPOTS].index(info["spot"])
    with (args.output / "contact.csv").open(encoding="utf-8") as stream:
        readings = {
            (r["form"], r["hand"], int(r["time_ms"])): r for r in csv.DictReader(stream)
        }
    sources = []
    with ExitStack() as stack:
        for key in ("previous", "current"):
            record = load_recording(getattr(args, key))
            if (
                record.run["recordings"]["policy"]["sha256"]
                != info[key]["recording_sha256"]
            ):
                raise ValueError("Mismatched recording and contact samples")
            view = View(args.g1, 960, 715, form=record.run["form"], broadcast=True)
            stack.callback(view.close)
            sources.append((record, view, key))
        reel = frames(
            sources, info, readings, SPOTS[index], index, args.fps, args.output
        )
        encode_frames(args.output, args.fps, shutil.which("ffmpeg"), reel, (1920, 1080))


if __name__ == "__main__":
    main()
