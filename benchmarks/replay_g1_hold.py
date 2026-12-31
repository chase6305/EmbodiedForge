"""Film two matched 500 Hz G1 trajectories with synchronized hand and foot traces."""

import argparse
import shutil
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from audit_g1_hold import kinematics, paired
from PIL import Image, ImageDraw

from embodiedforge.basketball.film import _font
from embodiedforge.basketball.motion import SPOTS, STEPS, rotation
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

WIDTH, HEIGHT, TOP, IMAGE = 800, 900, 76, 692
FPS = 50
INK, LIGHT, GREY = "#08141f", "#f6fafb", "#abbcc9"
COLORS = ("#60e6c0", "#ffc47c")


@dataclass(frozen=True)
class Take:
    title: str
    index: int
    ticks: range
    azimuth: float
    distance: float
    height: float
    pitch: float = -3
    sweep: float = 0
    feet: bool = False


TAKES = (
    Take("原速", 5, range(0, STEPS, 10), 107, 3.12, 0.87, -6),
    Take("侧面随挥", 5, range(156, 460), 83, 1.45, 1.30, -2, 12),
    Take("正面收手", 5, range(163, 576, 2), 168, 1.74, 1.195, -5, 23),
    Take("脚跟落地", 5, range(198, 328), 110, 0.61, 0.123, -8, 0, True),
    Take("远投随挥", 11, range(146, 597, 3), 65, 1.84, 1.17, -4, 21),
    Take("全身回稳", 11, range(0, STEPS, 10), 154, 3.15, 0.86, -5),
)


def camera(take, tick):
    spot = SPOTS[take.index]
    x = (tick - take.ticks.start) / (take.ticks.stop - take.ticks.start)
    focus = 0.041 if take.feet else (0.15 if take.distance > 2 else 0.218)
    pos = spot.origin + rotation(spot.yaw) @ [focus, 0]
    angle = take.azimuth + take.sweep * (3 - 2 * x) * x * x
    return spot.angle + angle, take.pitch, take.distance, [*pos, take.height]


def text(draw, x, y, label, size, color=LIGHT, font="cn", anchor="lm"):
    draw.text((x, y), label, font=_font(size, font), fill=color, anchor=anchor)


def _trace(draw, x, y, values, k, first, stop, lo, hi, color):
    """Display the whole trajectory faintly. Color is elapsed physical time."""
    v = values[first:stop]
    i = min(max(k - first, 0), len(v) - 1)
    xx = np.linspace(x, x + 246, len(v))
    yy = y + 27 - 54 * np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    if lo < 0 < hi:
        level = y + 27 + 54 * lo / (hi - lo)
        draw.line((x, level, x + 246, level), fill="#6a7d8d")
    points = list(zip(xx, yy, strict=True))
    draw.line(points, fill="#344858", width=3)
    draw.line(points[: i + 1], fill=color, width=3)
    draw.ellipse((xx[i] - 5, yy[i] - 5, xx[i] + 5, yy[i] + 5), fill=color)


def panel(draw, left, take, trace, tick, color):
    first, stop = take.ticks.start, take.ticks.stop
    if take.feet:
        names, series = ("左脚跟", "右脚跟"), trace.heel.T * 1000
        units, limits = "mm", ((-2, 7), (-2, 7))
    else:
        names = ("右手指轴", "左腕高度")
        series = (trace.finger[:, 1], trace.wrist[:, 0, 2] * 100)
        units, limits = "cm", ((-70, 90), (65, 150))
    for i, (name, values, bounds) in enumerate(zip(names, series, limits, strict=True)):
        x = left + 26 + i * 392
        text(draw, x, 799, name, 21, GREY)
        label = (
            f"{values[tick]:+.1f}°"
            if not take.feet and not i
            else f"{values[tick]:.1f} {units}"
        )
        text(draw, x + 351, 800, label, 25, color, "mono", "rm")
        _trace(draw, x + 48, 852, values, tick, first, stop, *bounds, color)
    draw.line((left + WIDTH // 2, 793, left + WIDTH // 2, 870), fill="#233644", width=2)


def draw_frame(view, records, traces, take, tick, release):
    image = Image.new("RGB", (WIDTH * 2, HEIGHT), INK)
    draw = ImageDraw.Draw(image)
    spot = SPOTS[take.index]
    distance = f"{spot.name}  {spot.distance:.2f} m"
    speed = take.ticks.step * DT * FPS
    ms = round((tick - release) * DT * 1000)
    for i, (rec, trace, color) in enumerate(zip(records, traces, COLORS, strict=True)):
        left = i * WIDTH
        frame = view.frame(rec, tick, [take.index], camera=camera(take, tick))
        image.paste(Image.fromarray(frame), (left, TOP))
        draw.rectangle((left + 28, 23, left + 34, 54), fill=color)
        label = "双手保持" if i == 0 else "上一版"
        text(draw, left + 49, 38, label, 28, color)
        if i == 0:
            text(draw, left + WIDTH - 26, 38, distance, 23, LIGHT, "mono", "rm")
        else:
            text(draw, left + WIDTH - 24, 38, f"{ms:+d} ms", 27, LIGHT, "mono", "rm")
            text(draw, left + WIDTH - 182, 39, "相对离球", 18, GREY, "cn", "rm")
        panel(draw, left, take, trace, tick, color)
    draw.line((WIDTH - 2, 0, WIDTH - 2, HEIGHT), fill=INK, width=4)
    x = WIDTH
    draw.rounded_rectangle((x - 138, TOP + 16, x + 138, TOP + 65), 12, fill=INK)
    text(draw, x - 118, TOP + 40, take.title, 22)
    text(draw, x + 116, TOP + 40, f"{speed:g}x", 21, COLORS[0], "mono", "rm")
    progress = (tick - take.ticks.start + take.ticks.step) / (
        take.ticks.stop - take.ticks.start
    )
    draw.rectangle((0, HEIGHT - 4, round(2 * WIDTH * progress), HEIGHT), fill=COLORS[0])
    return image


def frames(source, records, directory, still):
    with closing(View(source, WIDTH, IMAGE, form="overhead", broadcast=True)) as view:
        # On the tight side view the black fingers coincide with the back
        # wall. Raise its luminance on both panels, keeping the hand mesh,
        # lighting and all recorded joint and ball positions unchanged.
        for material, rgb in (
            ("wall", (0.34, 0.49, 0.64)),
            ("pad", (0.38, 0.54, 0.68)),
            ("rib", (0.30, 0.45, 0.58)),
            ("rail", (0.28, 0.42, 0.56)),
            ("trim", (0.32, 0.46, 0.59)),
        ):
            index = view.model.material(material).id
            view.model.mat_rgba[index, :3] = rgb
            view.model.mat_emission[index] = 0.15
        traces = {}
        for i, take in enumerate(TAKES):
            index = take.index
            if index not in traces:
                traces[index] = [
                    kinematics(view.model, r.states[index]) for r in records
                ]
            release = round(records[0].shots[index]["release_s"] / DT)
            poster = min(take.ticks, key=lambda k: abs(k - release - 125))
            sample = take.ticks[len(take.ticks) // 2] if take.feet else poster
            ticks = [sample] if still else take.ticks
            for k in ticks:
                frame = draw_frame(view, records, traces[index], take, k, release)
                if k == sample and (still or i == 1):
                    frame.save(
                        directory / ("poster.jpg" if i == 1 else f"view-{i}.jpg"),
                        quality=95,
                    )
                yield frame


def render(current, previous, output, *, source=None, still=False):
    old, new = paired(previous, current)
    if not _font(22, "cn"):
        raise RuntimeError("Install Noto Sans CJK Bold to render the captions")
    ffmpeg = shutil.which("ffmpeg")
    if not still and not ffmpeg:
        raise FileNotFoundError("Install FFmpeg with libx264 to encode the video")
    output.mkdir(parents=True, exist_ok=False)
    with closing(frames(source, (new, old), output, still)) as sequence:
        if still:
            for _ in sequence:
                pass
        else:
            encode_frames(output, FPS, ffmpeg, sequence, (WIDTH * 2, HEIGHT))
    scenes = []
    total = 0
    for take in TAKES:
        scenes.append(
            dict(
                title=take.title,
                spot=SPOTS[take.index].name,
                frame=total,
                frames=len(take.ticks),
                tick=take.ticks.start,
                step=take.ticks.step,
            )
        )
        total += len(take.ticks)
    write_json(
        output / "run.json",
        dict(
            simulation_only=True,
            dt=DT,
            panels=["current", "previous"],
            fps=FPS,
            recordings=[r.run["recordings"]["policy"]["sha256"] for r in (new, old)],
            scenes=scenes,
            frames=total,
            poster_sha256=file_sha256(output / "poster.jpg"),
            video_sha256=None if still else file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--still", action="store_true")
    render(**vars(parser.parse_args()))
