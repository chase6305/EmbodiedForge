"""Render synchronized views of an overhead G1 recording from a physical net court.

Each image comes from a single 2 ms sample. The sixteen independent shots
share a tick counter. Only the pre-contact segment is overlaid on one hoop.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from embodiedforge.basketball.film import _font, _offset
from embodiedforge.basketball.motion import SPOTS, STEPS, rotation
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import DT, PADS, build_scene
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

WIDTH, HEIGHT, FPS = 1920, 1080, 50
TILE = (478, 232)
MINT, ORANGE, LIGHT, INK = "#64f3d6", "#ffad54", "#f3fbff", "#061322"
FOCUS = 5


@dataclass(frozen=True)
class Clip:
    scene: str
    index: int
    ticks: range
    title: str

    @property
    def speed(self):
        return self.ticks.step * DT * FPS


def storyboard(realtime=False):
    normal = range(0, STEPS, round(1 / (FPS * DT)))
    if realtime:
        return [Clip("wide", i, normal, spot.name) for i, spot in enumerate(SPOTS)]
    return [
        Clip("wide", FOCUS, normal, "G1  原地投篮"),
        Clip("wide", 11, normal, "G1  原地投篮"),
        Clip("grid", -1, range(0, STEPS, 5), "十六个站位"),
        Clip("arcs", -1, range(20, 546, 2), "十六条球路"),
        Clip("grip", FOCUS, range(50, 201), "护球与出手"),
        Clip("wrist", FOCUS, range(201, 320), "右手随挥"),
        Clip("flight", FOCUS, range(320, 590, 2), "飞行"),
        Clip("net", FOCUS, range(590, 736), "穿网"),
        Clip("return", FOCUS, range(184, STEPS, 4), "收臂与回稳"),
        Clip("wide", 14, normal, "右侧远投"),
        Clip("wide", 10, normal, "左侧远投"),
    ]


def _ease(t):
    x = min(1.0, max(0.0, t))
    return x * x * (3 - 2 * x)


def _wide(index, turn=0.0):
    spot = SPOTS[index]
    # Keep the stanchion behind the hoop, especially at the baseline.
    az = (78 if spot.angle <= 0 else -78) + turn
    return (
        spot.angle + az,
        -8.5,
        6.85 + 0.22 * (spot.distance - 2.0),
        [*(spot.origin * 0.475), 1.77],
    )


def viewpoint(clip, tick, data):
    t = (tick - clip.ticks.start) / max(1, clip.ticks[-1] - clip.ticks.start)
    scene = clip.scene
    if scene == "arcs":
        return (-21 + 39 * t, -26 - 9 * t, 10.12 - 0.32 * t, [-1.41, 0, 1.62])
    spot = SPOTS[clip.index]
    if scene == "grip":
        center = spot.origin + rotation(spot.yaw) @ [0.18, -0.05]
        return _offset(
            (
                spot.angle + 160 - 15 * t,
                -10,
                1.50 - 0.10 * t,
                [*center, 1.24 + 0.33 * _ease((tick - 137) / 69)],
            ),
            0.15,
        )
    if scene == "wrist":
        center = spot.origin + rotation(spot.yaw) @ [0.18, -0.07]
        return _offset(
            (
                spot.angle + 97 - 14 * t,
                -19,
                1.39 + 0.14 * t,
                [*center, 1.56 - 0.14 * _ease(t * 2.2)],
            ),
            0.09,
        )
    if scene == "flight":
        ball = data.states[clip.index, tick, 36:39]
        target = ball + _ease((t - 0.52) / 0.48) * (np.array([0.0, 0.0, 2.98]) - ball)
        return (
            spot.angle + 90 - 34 * t,
            -9 - 7 * t,
            1.52 + 0.64 * np.sin(np.pi * t),
            target,
        )
    if scene == "net":
        return (
            40 + 17 * t,
            -16 + 10 * t,
            1.52 + 0.1 * t,
            [0.08 * _ease(t), 0, 2.98 - 0.29 * _ease(t)],
        )
    if scene == "return":
        return _offset(
            (
                spot.angle + 133 + 25 * t,
                -12,
                3.32 - 0.33 * t,
                [*spot.origin, 0.89 - 0.13 * t],
            ),
            0.21,
        )
    return _wide(clip.index, 6 * t - 3)


@lru_cache(maxsize=1)
def _shade():
    y = np.linspace(0, 1, HEIGHT)
    alpha = np.maximum(
        0.86 * np.clip(1 - y / 0.17, 0, 1), 0.88 * np.clip((y - 0.80) / 0.20, 0, 1)
    )
    return Image.fromarray((255 * alpha[:, None]).astype(np.uint8)).resize(
        (WIDTH, HEIGHT)
    )


def _text(d, xy, text, size, fill=LIGHT, *, font="cn", anchor="lm"):
    d.text(xy, text, fill=fill, font=_font(size, font), anchor=anchor)


def _header(draw, clip, tick, num, realtime):
    for i, color in enumerate([ORANGE, MINT, LIGHT]):
        x = 57 + 15 * i
        draw.polygon([(x, 80), (x + 10, 80), (x + 27, 43), (x + 17, 43)], fill=color)
    _text(draw, (144, 60), clip.title, 36, font="bold" if realtime else "cn")
    if realtime:
        _text(draw, (144, 111), f"{num:02d} / 16", 24, MINT, font="mono")
    elif clip.scene == "arcs":
        _text(draw, (144, 111), "独立仿真叠加", 24, MINT)
    _text(draw, (WIDTH - 56, 57), f"{tick * DT:0.3f} s", 34, font="mono", anchor="rm")
    _text(
        draw, (WIDTH - 56, 104), f"{clip.speed:g}×", 27, MINT, font="mono", anchor="rm"
    )


def _meter(draw, tick, end):
    draw.rectangle([56, HEIGHT - 34, WIDTH - 56, HEIGHT - 30], fill="#4c6373")
    draw.rectangle(
        [56, HEIGHT - 34, 56 + round((WIDTH - 112) * tick / end), HEIGHT - 30],
        fill=MINT,
    )


def _grid(view, data, clip, tick):
    result = Image.new("RGB", (WIDTH, HEIGHT), INK)
    d = ImageDraw.Draw(result)
    _header(d, clip, tick, 0, False)
    _text(d, (144, 107), "独立仿真同步回放", 24, MINT)
    if tick >= 740:
        clean = sum(r["swish"] and r["motion_valid"] for r in data.shots)
        _text(
            d,
            (WIDTH // 2, 65),
            f"有效空心    {clean} / {len(SPOTS)}",
            36,
            MINT,
            anchor="mm",
        )
    for i, spot in enumerate(SPOTS):
        x, y = (i % 4) * 480 + 1, 130 + (i // 4) * 234
        pixels = view.frame(data, tick, [i], camera=_wide(i))
        result.paste(Image.fromarray(pixels), (x, y))
        d.rectangle([x, y, x + 120, y + 31], fill=INK)
        _text(d, (x + 9, y + 14), f"{i + 1:02d}", 17, MINT, font="mono")
        _text(d, (x + 42, y + 14), f"{spot.distance:.2f} m", 17, font="mono")
    return result


def _forces(draw, forces, tick, left, release):
    # Forces act during the interval [tick, tick+1). Tick 183 is the first
    # unloaded sample on the right in the 2.20 m shot.
    for side, (name, color, stop) in enumerate(
        (("左手", ORANGE, left), ("右手", MINT, release))
    ):
        y = HEIGHT - 146 + side * 65
        force = forces[tick, side]
        _text(draw, (58, y), name, 30, color)
        _text(draw, (264, y), f"{force:5.1f} N", 29, font="mono", anchor="rm")
        draw.rectangle((292, y - 5, 600, y + 5), fill="#445561")
        if force > 0:
            draw.rectangle(
                (292, y - 5, 292 + round(force * 308 / forces.max()), y + 5), fill=color
            )
        if tick >= stop:
            _text(draw, (628, y), f"{stop * 2} ms 卸力", 29, color)


def _angles(view):
    model = view.model
    pad = model.geom(PADS[1]).id
    link = model.geom_bodyid[pad]
    v = model.geom_pos[pad]
    row = view.data.xmat[link, 6:9]
    return np.degrees(np.arcsin(np.clip([row[0], row @ v / np.linalg.norm(v)], -1, 1)))


def draw_frame(view, data, forces, clip, tick, number, realtime):
    if clip.scene == "grid":
        return _grid(view, data, clip, tick)
    overlay = clip.scene == "arcs"
    ids = range(len(SPOTS)) if overlay else [clip.index]
    pixels = view.frame(
        data, tick, ids, camera=viewpoint(clip, tick, data), traces=overlay
    )
    image = Image.fromarray(pixels)
    image.paste(INK, (0, 0, WIDTH, HEIGHT), _shade())
    draw = ImageDraw.Draw(image)
    _header(draw, clip, tick, number, realtime)
    _meter(draw, tick, STEPS)
    y = HEIGHT - 88
    if overlay:
        _text(draw, (58, y), "2.00 – 3.20 m", 34, font="mono")
        _text(draw, (WIDTH - 56, y), "可微仿真  /  APG", 30, anchor="rm")
        return image
    row = data.shots[clip.index]
    release = round(row["release_s"] / DT)
    spot = SPOTS[clip.index]
    if clip.scene in ("grip", "wrist"):
        left = round(row["hands"]["left"]["last_load_s"] / DT)
        if tick >= release:
            _text(
                draw, (144, 111), f"左手提前 {2 * (release - left)} ms 卸力", 25, MINT
            )
    if clip.scene == "grip":
        _forces(draw, forces, tick, left, release)
    elif clip.scene == "wrist":
        _text(draw, (58, y), f"离手后 {2 * (tick - release)} ms", 32)
        finger, center = _angles(view)
        _text(
            draw,
            (WIDTH - 505, y),
            f"接触中心仰角   {center:+.1f}°",
            31,
            ORANGE,
            anchor="rm",
        )
        _text(
            draw,
            (WIDTH - 56, y),
            f"右手指轴仰角   {finger:+.1f}°",
            34,
            MINT,
            anchor="rm",
        )
    elif clip.scene == "flight":
        height = data.states[clip.index, tick, 38]
        _text(draw, (58, y), f"球心高度   {height:.3f} m", 34)
        _text(
            draw,
            (WIDTH - 56, y),
            f"离手速度   {row['release_speed_m_s']:.2f} m/s",
            30,
            anchor="rm",
        )
    elif clip.scene == "net":
        start = row["net"]["first_contact_s"]
        end = row["net"]["last_contact_s"]
        _text(draw, (58, y), "物理球网   /   84 个节点", 32)
        if start is not None and tick >= round(start / DT):
            label = "篮球触网" if tick <= round(end / DT) else "球网回弹"
            _text(draw, (WIDTH - 56, y), label, 36, MINT, anchor="rm")
    elif clip.scene == "return":
        _text(draw, (58, y), "右肘区   /   2.20 m", 30)
        if row["foot_min_n"] > 0:
            _text(draw, (WIDTH - 56, y), "双脚持续承力", 30, anchor="rm")
    else:
        _text(
            draw,
            (58, y),
            f"{spot.distance:.2f} m    {spot.angle:+.0f}°",
            32,
            font="mono",
        )
        label = "G1   /   仿真回放"
        if tick >= 740 and row["net"]["cleared_below_net"]:
            label = (
                "有效空心"
                if row["swish"] and row["motion_valid"]
                else "命中"
                if row["made"]
                else "投失"
            )
        _text(draw, (WIDTH - 56, y), label, 31, MINT, anchor="rm")
    return image


def check_focus(data, source):
    """Regenerate the forces and check the close-up against the sensor recording."""
    if data.run.get("form") != "overhead" or data.net is None:
        raise ValueError("Use a recorded overhead evaluation with a physical net")
    model = build_scene(source, form="overhead", court=data.run["court"])
    shot = replay(
        model, SPOTS[FOCUS], applied_controls=data.commands[FOCUS], record_net=True
    )
    np.testing.assert_allclose(shot.states, data.states[FOCUS], rtol=0, atol=1e-7)
    np.testing.assert_allclose(shot.net, data.net[FOCUS], rtol=0, atol=2e-6)
    for side in ("left", "right"):
        value = shot.metrics["hands"][side]["last_load_s"]
        if value is None or value != data.shots[FOCUS]["hands"][side]["last_load_s"]:
            raise ValueError("Hand timeline disagrees with the recording")
    if data.shots[FOCUS]["release_s"] != shot.metrics["release_s"]:
        raise ValueError("Inconsistent release time")
    return shot.hand_loads_n


def frames(source, data, forces, clips, output, *, still, realtime):
    for num, clip in enumerate(clips, 1):
        size = TILE if clip.scene == "grid" else (WIDTH, HEIGHT)
        print(num, clip.scene, len(clip.ticks), flush=True)
        with closing(View(source, *size, form="overhead", broadcast=True)) as view:
            if still:
                # Beginning, middle and end of each cut for checking framing.
                selected = [
                    clip.ticks[0],
                    clip.ticks[len(clip.ticks) // 2],
                    clip.ticks[-1],
                ]
                if clip.scene == "arcs":
                    selected.append(356)
            else:
                selected = clip.ticks
            for tick in selected:
                image = draw_frame(view, data, forces, clip, tick, num, realtime)
                if (clip.scene == "arcs" and tick == 356) or (
                    realtime and num == 1 and tick == clip.ticks[len(clip.ticks) // 2]
                ):
                    image.save(output / "poster.jpg", quality=95, subsampling=0)
                if still:
                    image.save(
                        output / f"{num:02d}-{clip.scene}-{tick:03d}.jpg", quality=93
                    )
                yield image


def render(recording, output, *, source=None, realtime=False, still=False):
    data = load_recording(recording)
    clips = storyboard(realtime)
    if _font(24, "cn") is None:
        raise RuntimeError("Install Noto Sans CJK Bold to render the Chinese captions")
    ffmpeg = shutil.which("ffmpeg")
    if not still and not ffmpeg:
        raise FileNotFoundError("Install FFmpeg with libx264 to encode video")
    forces = check_focus(data, source)
    for clip in clips:
        if clip.scene == "arcs" and any(
            row["net"]["first_contact_s"] is not None
            and row["net"]["first_contact_s"] <= clip.ticks[-1] * DT
            for row in data.shots
        ):
            raise ValueError("Composite must end before the first physical net contact")
    output.mkdir(parents=True, exist_ok=False)
    with closing(
        frames(source, data, forces, clips, output, still=still, realtime=realtime)
    ) as movie:
        if still:
            for _ in movie:
                pass
        else:
            encode_frames(output, FPS, ffmpeg, movie, (WIDTH, HEIGHT))
    count = 0
    scenes = []
    for clip in clips:
        scenes.append(
            dict(
                name=clip.scene,
                frame=count,
                title=clip.title,
                station=SPOTS[clip.index].name if clip.index >= 0 else None,
                start_tick=clip.ticks.start,
                step=clip.ticks.step,
                frames=len(clip.ticks),
            )
        )
        count += len(clip.ticks)
    write_json(
        output / "run.json",
        dict(
            recording_sha256=data.run["recordings"]["policy"]["sha256"],
            court=data.run["court"],
            simulation_only=True,
            dt=DT,
            fps=FPS,
            frames=count,
            video_sha256=None if still else file_sha256(output / "replay.mp4"),
            poster_sha256=file_sha256(output / "poster.jpg"),
            scenes=scenes,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--realtime", action="store_true", help="all sixteen shots at 1×"
    )
    parser.add_argument(
        "--still", action="store_true", help="export camera samples only"
    )
    render(**vars(parser.parse_args()))
