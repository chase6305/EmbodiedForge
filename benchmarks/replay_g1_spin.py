"""Synchronous, silent replay of the G1 shooting hand and the spinning ball.

Only the camera, surface marker and readouts are added at render time.
Every pose, including the ball's orientation and physical net, comes from
the matching 500 Hz evaluation. One tick is two milliseconds.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np
from audit_g1_hold import kinematics
from audit_g1_hold import paired as matched_hold
from audit_g1_spin import ball_metrics, paired, rotation_trace
from PIL import Image, ImageDraw

from embodiedforge.basketball.film import _font
from embodiedforge.basketball.motion import SPOTS, STEPS, rotation
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
TOP, HEIGHT = 88, 814
INK, SNOW, SOFT = "#071420", "#f0f8ff", "#adc1d1"
MINT, GOLD = "#65edd2", "#ffc284"
LINE = "#263b4f"


@dataclass(frozen=True)
class Clip:
    scene: str
    label: str
    spot: int
    ticks: range
    sample: int
    comparison: str = ""

    @property
    def width(self):
        return W // 2 if self.comparison else W


def storyboard():
    normal = range(0, STEPS, 10)
    return (
        Clip("open", "右肘区投篮", 5, normal, 380),
        Clip("release", "托球与出手", 5, range(123, 241), 182, "hold"),
        Clip("pose", "定腕与随挥", 5, range(183, 451), 308, "previous"),
        Clip("spin", "球面跟踪", 5, range(183, 578, 2), 433, "hold"),
        Clip("net", "穿过篮网", 5, range(565, 743, 2), 623, "hold"),
        Clip("stance", "脚跟落地", 11, range(175, 339), 245, "hold"),
        Clip("return", "双手回收", 5, range(190, 901, 4), 414),
        Clip("deep", "弧顶远投", 11, normal, 420),
    )


def smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def camera(clip, k, rec):
    """Direct the camera in the local frame of each measured shot."""
    spot = SPOTS[clip.spot]
    t = smooth((k - clip.ticks.start) / (clip.ticks[-1] - clip.ticks.start))

    def robot(az, pitch, distance, x, y, z):
        xy = spot.origin + rotation(spot.yaw) @ [x, y]
        return spot.angle + az, pitch, distance, [*xy, z]

    if clip.scene == "release":
        z = 1.18 + 0.31 * smooth((k - 122) / 56) - 0.075 * smooth((k - 206) / 34)
        return robot(139 - 36 * t, -8, 1.55, 0.192, -0.038, z)
    if clip.scene == "pose":
        z = 1.45 - 0.16 * smooth((k - 185) / 83)
        return robot(85 + 15 * t, -4, 1.44, 0.205, -0.01, z)
    if clip.scene == "stance":
        return robot(114 - 10 * t, -8, 0.69, 0.035, 0, 0.119)
    if clip.scene == "spin":
        ball = rec.states[clip.spot, k, 36:39]
        retreat = smooth((k - 447) / 130)
        return (
            spot.angle + 91 - 8 * t,
            -3 - 7 * t,
            0.82 + 0.79 * (1 - smooth((k - 183) / 65)) + 1.13 * retreat,
            ball,
        )
    if clip.scene == "net":
        return 46 - 9 * t, -12 + 6 * t, 1.83, [0, 0, 3.06 - 0.27 * t]
    if clip.scene == "return":
        return robot(103 + 45 * t, -8, 3.17 - 0.3 * t, 0.065, 0, 0.83)
    side = 83 if spot.angle <= 0 else -82
    return spot.angle + side + 7 * t, -7, 6.48, [*(spot.origin * 0.48), 1.75]


def _txt(draw, pos, value, size, color=SNOW, font="cn", anchor="lm"):
    draw.text(pos, value, font=_font(size, font), fill=color, anchor=anchor)


@dataclass
class Signals:
    release: int
    spin: np.ndarray
    turns: np.ndarray
    height: np.ndarray
    wrist: np.ndarray
    finger: np.ndarray
    forearm: np.ndarray
    hand_rate: np.ndarray
    heels: np.ndarray
    offset: np.ndarray
    crossing: int

    @classmethod
    def measure(cls, model, rec, index):
        shot, s = rec.shots[index], rec.states[index]
        release = ball_metrics(s, shot)["release_tick"]
        spin = rotation_trace(s, shot["angle"])[:, 1]
        turns = np.cumsum(spin) * DT / (2 * np.pi)
        turns = np.where(np.arange(len(s)) <= release, 0, turns - turns[release])
        trace = kinematics(model, s)
        hand = trace.frame[:, 1]
        cosine = ((hand[1:] * hand[:-1]).sum((1, 2)) - 1) / 2
        rate = np.r_[0.0, np.arccos(cosine.clip(-1, 1)) / DT]
        z = s[:, 38]
        descending = np.flatnonzero((z[1:] <= RIM_HEIGHT) & (z[:-1] > RIM_HEIGHT))
        if not len(descending):
            raise ValueError("Expected a descending rim crossing")
        return cls(
            release,
            spin,
            turns,
            z,
            trace.wrist[:, :, 2] * 100,
            trace.finger[:, 1],
            trace.forearm[:, 1],
            rate,
            trace.heel * 1000,
            np.linalg.norm(s[:, 36:38], axis=1) * 100,
            int(descending[0]) + 1,
        )


def charts(clip, s):
    speed = ("篮球后旋", s.spin, "rad/s", -7, 27, 1)
    elevation = ("右手指轴", s.finger, "°", -76, 90, 1)
    forearm = ("右前臂仰角", s.forearm, "°", -25, 90, 1)
    ball = ("球心高度", s.height, "m", 0.0, 3.60, 2)
    guide = ("左腕高度", s.wrist[:, 0], "cm", 55, 160, 1)
    if clip.scene == "release":
        return ("右手角速度", s.hand_rate, "rad/s", 0, 25, 1), speed
    if clip.scene == "pose":
        return guide, elevation
    if clip.scene == "spin":
        return speed, ("离球后累计后旋", s.turns, "圈", 0, 3, 2)
    if clip.scene == "net":
        return ball, ("距篮心的水平距离", s.offset, "cm", 0, 90, 1)
    if clip.scene == "stance":
        return tuple(
            (label, y, "mm", -2, 7, 2)
            for label, y in zip(("左脚跟间隙", "右脚跟间隙"), s.heels.T, strict=True)
        )
    if clip.scene == "return":
        return guide, ("右腕高度", s.wrist[:, 1], "cm", 55, 160, 1), forearm, elevation
    return ball, speed, guide, elevation


def graph(draw, x, clip, k, series, color, crossing):
    name, y, unit, lo, hi, digits = series
    left, right = x + 36, x + 444
    _txt(draw, (left, 945), name, 25, SOFT)
    _txt(draw, (right, 945), unit, 20, SOFT, "cn", "rm")
    units = draw.textlength(unit, font=_font(20, "cn"))
    _txt(draw, (right - units - 12, 944), f"{y[k]:.{digits}f}", 31, color, "mono", "rm")
    first, stop = clip.ticks.start, clip.ticks.stop
    samples = y[first:stop]
    hi = max(hi, float(samples.max()))
    lo = min(lo, float(samples.min()))
    xx = np.linspace(left, right, len(samples))
    yy = 1041 - (samples - lo) * 65 / (hi - lo)
    line = list(zip(xx, yy, strict=True))
    if lo < 0 < hi:
        level = 1041 + 65 * lo / (hi - lo)
        draw.line((left, level, right, level), fill="#465b70", width=1)
    i = k - first
    if clip.scene == "net" and first <= crossing < stop:
        x_rim = xx[crossing - first]
        draw.line((x_rim, 974, x_rim, 1041), fill=SOFT, width=2)
        _txt(draw, (x_rim + 7, 982), "过框", 17, SOFT)
    draw.line(line, fill="#30475b", width=3)
    draw.line(line[: i + 1], fill=color, width=3)
    draw.ellipse((xx[i] - 6, yy[i] - 6, xx[i] + 6, yy[i] + 6), fill=color)
    if x:
        draw.line((x, 936, x, 1045), fill=LINE, width=2)


def header(draw, clip, num, k, release):
    spot = SPOTS[clip.spot]
    _txt(draw, (34, 43), f"{num:02d}", 36, MINT, "mono")
    draw.rectangle((104, 26, 109, 61), fill=LINE)
    _txt(draw, (140, 43), clip.label, 34)
    _txt(
        draw,
        (535, 44),
        f"G1    /    {spot.name}   {spot.distance:.2f} m",
        24,
        SOFT,
        "mono",
    )
    speed = clip.ticks.step * FPS * DT
    _txt(draw, (1306, 44), "仿真回放", 23, SOFT)
    _txt(draw, (1464, 43), f"{speed:g}x", 28, MINT, "mono")
    _txt(draw, (1623, 44), "离球", 23, SOFT)
    elapsed = round((k - release) * DT * 1000)
    _txt(draw, (1885, 43), f"{elapsed:+d} ms", 30, SNOW, "mono", "rm")
    progress = (k - clip.ticks.start + clip.ticks.step) / (
        clip.ticks[-1] - clip.ticks.start + clip.ticks.step
    )
    draw.rectangle((0, H - 5, round(W * progress), H), fill=MINT)


def tag(draw, left, color, caption):
    x, y = left + 28, TOP + 23
    width = draw.textlength(caption, font=_font(23, "cn"))
    draw.rounded_rectangle((x, y, x + width + 55, y + 49), 10, fill=INK)
    draw.ellipse((x + 16, y + 18, x + 29, y + 31), fill=color)
    _txt(draw, (x + 39, y + 24), caption, 23, color)


def compose(view, records, signals, clip, num, k):
    image = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(image)
    names = ("current", clip.comparison) if clip.comparison else ("current",)
    labels = {"current": "后旋投篮", "previous": "早期收手动作", "hold": "双手保持版"}
    header(draw, clip, num, k, signals["current"].release)
    for i, name in enumerate(names):
        rec, info = records[name], signals[name]
        left, tint = i * clip.width, (MINT, GOLD)[i]
        pixels = view.frame(
            rec,
            k,
            [clip.spot],
            camera=camera(clip, k, rec),
            traces=clip.scene == "deep",
            marker=True,
        )
        image.paste(Image.fromarray(pixels), (left, TOP))
        if clip.comparison:
            tag(draw, left, tint, labels[name])
        for j, chart in enumerate(charts(clip, info)):
            graph(draw, left + j * (W // 4), clip, k, chart, tint, info.crossing)
    if clip.comparison:
        draw.rectangle((W // 2 - 3, TOP, W // 2 + 2, TOP + HEIGHT), fill=INK)
    return image


def lights(model):
    # Make the static black fingers legible against the wall on both halves.
    for name, rgb in (
        ("wall", (0.29, 0.41, 0.56)),
        ("pad", (0.36, 0.49, 0.65)),
        ("rib", (0.24, 0.36, 0.49)),
        ("rail", (0.22, 0.33, 0.46)),
        ("trim", (0.28, 0.4, 0.53)),
    ):
        i = model.material(name).id
        model.mat_rgba[i, :3] = rgb
        model.mat_emission[i] = 0.14


def frames(records, output, source, still):
    for width, group in groupby(enumerate(storyboard(), 1), key=lambda q: q[1].width):
        with closing(
            View(source, width, HEIGHT, form="overhead", broadcast=True)
        ) as view:
            lights(view.model)
            cache = {}
            for i, clip in group:
                if clip.sample not in clip.ticks:
                    raise ValueError("Still frame is off the playback grid")
                if clip.spot not in cache:
                    cache[clip.spot] = {
                        key: Signals.measure(view.model, rec, clip.spot)
                        for key, rec in records.items()
                    }
                info = cache[clip.spot]
                if (
                    clip.comparison
                    and info["current"].release != info[clip.comparison].release
                ):
                    raise ValueError("Reference and new release ticks are not aligned")
                ticks = [clip.sample] if still else clip.ticks
                for k in ticks:
                    image = compose(view, records, info, clip, i, k)
                    if k == clip.sample and (
                        still or clip.scene in ("pose", "spin", "release")
                    ):
                        name = "poster" if clip.scene == "pose" else clip.scene
                        image.save(output / f"{name}.jpg", quality=95)
                    yield image


def render(current, output, *, previous, hold, source=None, still=False):
    unchanged, updated = paired(hold, current)
    original, _ = matched_hold(previous, hold)
    records = dict(current=updated, previous=original, hold=unchanged)
    if any(r.net is None or r.run["court"] != "arena" for r in records.values()):
        raise ValueError("Expected recorded arena net poses")
    if not all(updated.shots[c.spot]["spin_active"] for c in storyboard()):
        raise ValueError("Select shots where the backspin controller was active")
    if not _font(23, "cn"):
        raise RuntimeError("Install Noto Sans CJK Bold to render the captions")
    ffmpeg = shutil.which("ffmpeg")
    if not still and not ffmpeg:
        raise FileNotFoundError("Install FFmpeg with libx264 to encode the video")
    output.mkdir(parents=True, exist_ok=False)
    with closing(frames(records, output, source, still)) as stream:
        if still:
            for _ in stream:
                pass
        else:
            encode_frames(output, FPS, ffmpeg, stream, (W, H))
    total = 0
    scenes = []
    for clip in storyboard():
        scenes.append(
            dict(
                label=clip.label,
                scene=clip.scene,
                spot=SPOTS[clip.spot].name,
                frame=total,
                frames=len(clip.ticks),
                first_tick=clip.ticks.start,
                step=clip.ticks.step,
                sample=clip.sample,
                comparison=clip.comparison or None,
            )
        )
        total += len(clip.ticks)
    write_json(
        output / "run.json",
        dict(
            simulation_only=True,
            dt=DT,
            fps=FPS,
            frames=total,
            scenes=scenes,
            recordings={
                k: r.run["recordings"]["policy"]["sha256"] for k, r in records.items()
            },
            marks="render-only sphere at local unit direction (0.51, -0.35, 0.78) normalized",
            stills={f.name: file_sha256(f) for f in sorted(output.glob("*.jpg"))},
            video_sha256=None if still else file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--previous", type=Path, required=True, help="Before the two-arm hold"
    )
    parser.add_argument(
        "--hold", type=Path, required=True, help="Two-arm hold without backspin pulse"
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument("--still", action="store_true")
    render(**vars(parser.parse_args()))
