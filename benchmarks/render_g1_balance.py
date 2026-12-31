"""Show the measured vertical force and momentum of the basketball in close-up."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from audit_g1_ball_balance import HORIZON, marks, summarize
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.hand_geometry import contact_name
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import (
    BALL_MASS,
    DT,
    GRAVITY,
    SIDES,
)
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = (1920, 1080)
PHOTO = (1140, 592)
FOCUS = next(i for i, s in enumerate(SPOTS) if s.name == "R-Elbow")
PERIOD = round(1000 * DT)
NET = "#c8cfff"
BLUE = "#8db9eb"
COLORS = (MINT, AMBER, NET)
SURFACE = "#102535"
WEIGHT = -GRAVITY * BALL_MASS


def read(root):
    folder = root / "balance"
    info = json.loads((folder / "run.json").read_bytes())
    record = load_recording(root / "arena")
    i = FOCUS
    if (
        info["kind"] != "g1-ball-momentum"
        or info["steps"] != HORIZON
        or info["dt"] != DT
        or info["sides"] != list(SIDES)
        or info["recording_sha256"] != file_sha256(root / "arena/run.json")
        or info["manifest_sha256"] != file_sha256(root / "deploy/manifest.json")
        or info["samples_sha256"] != file_sha256(folder / "samples.npz")
        or info["mass_kg"] != BALL_MASS
        or info["gravity_m_s2"] != [0, 0, -GRAVITY]
        or info["shots"][i]["name"] != record.shots[i]["name"]
    ):
        raise ValueError("Expected verified contact and momentum data")
    release = round(record.shots[i]["release_s"] / DT)
    with np.load(folder / "samples.npz", allow_pickle=False) as values:
        trace = {key: values[key][i] for key in values.files}
    shot = summarize(trace, release, BALL_MASS, np.array(info["gravity_m_s2"]))
    if dict(name=record.shots[i]["name"], **shot) != info["shots"][i]:
        raise ValueError("Balance markers changed since replay")
    return record, trace, shot


def camera(record, tick, release):
    pos = record.states[FOCUS, tick, 36:39].copy()
    angle = SPOTS[FOCUS].angle
    if tick < 165:
        pos[2] -= 0.020
        return angle + 140 + 5 * tick / 165, -4, 0.58, pos
    if tick < release + 16:
        pos[2] -= 0.056
        z = max(0.0, (tick - release) / 16)
        if z:
            pos += 0.38 * (record.states[FOCUS, release, 36:39] - pos)
        return angle + 54 - (tick - 165) * 0.11, -6, 0.68 + 0.16 * z, pos
    # Widen to keep the ball and empty hands in view together.
    start = record.states[FOCUS, release, 36:39]
    return angle + 72, -7, 1.28 + 0.017 * (tick - release), (start + pos) * 0.5


def signed(value):
    return f"{value:+.2f}" if abs(value) >= 0.005 else "0.00"


def labels(view, photo):
    """Identify hands in the front view. Left and right refer to the robot."""
    d = ImageDraw.Draw(photo)
    for i, side in enumerate(SIDES):
        ref = contact_name(side, "middle_base")
        x, y = view.project(view.data.geom(ref).xpos)
        tint = COLORS[i]
        left = 20 if x < PHOTO[0] // 2 else PHOTO[0] - 126
        top = int(np.clip(y - 23, 20, PHOTO[1] - 68))
        d.line((left + 53, top + 23, x, y), fill=INK, width=5)
        d.line((left + 53, top + 23, x, y), fill=tint, width=2)
        d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=tint, outline=INK, width=2)
        d.rounded_rectangle((left, top, left + 106, top + 46), radius=9, fill=INK)
        text(d, (left + 53, top + 23), ("左手", "右手")[i], 25, tint, anchor="mm")


class Chart:
    def __init__(self, trace, shot):
        self.normal = trace["normal_n"][:, :, 2]
        self.shear = trace["friction_n"][:, :, 2]
        hands = self.normal + self.shear
        self.series = np.column_stack((hands, hands.sum(1) + WEIGHT))
        self.inferred = trace["inferred_n"][:, 2] + WEIGHT
        self.release = shot["release_step"]
        self.low = np.floor(self.series.min() / 10) * 10
        self.high = np.ceil(self.series.max() / 10) * 10
        self.back = Image.new("RGB", SIZE, INK)
        d = ImageDraw.Draw(self.back)
        d.rounded_rectangle((1215, 105, 1874, 697), radius=16, fill=SURFACE)
        text(d, (1244, 151), "竖直力    /    向上为正", 32)
        text(d, (1844, 151), "N", 27, SOFT, "mono", "rm")
        for x, title in [(1520, "法向"), (1680, "摩擦"), (1844, "合计")]:
            text(d, (x, 218), title, 26, SOFT, anchor="rm")
        for y in [246, 483, 595]:
            d.line((1246, y, 1844, y), fill="#2a4659", width=2)
        text(d, (1246, 444), "重力", 30, SOFT)
        text(d, (1844, 444), signed(WEIGHT), 32, SOFT, "mono", "rm")
        text(d, (1246, 537), "竖直合力", 35, NET)
        text(d, (1246, 647), "由球速变化反推", 26, SOFT)
        for j, (label, color) in enumerate(
            zip(("左手", "右手", "合力"), COLORS, strict=True)
        ):
            x = 46 + j * 192
            d.line((x, 749, x + 45, 749), fill=color, width=4)
            text(d, (x + 62, 750), label, 28, color)
        text(d, (1874, 750), "阴影为离手后    /    每格 100 ms", 24, SOFT, anchor="rm")
        left, right = self.x(0), self.x(HORIZON - 1)
        d.rectangle((self.x(self.release), 798, right, 994), fill="#132332")
        for j in range(0, HORIZON, 50):
            x = self.x(j)
            d.line((x, 798, x, 994), fill=SLATE, width=2)
            text(d, (x, 1031), str(PERIOD * j), 25, SOFT, "mono", "mm")
        text(d, (1874, 1031), "ms", 25, SOFT, "mono", "rm")
        for force in [self.high, 0.0, self.low]:
            y = self.y(force)
            d.line(
                (left, y, right, y),
                fill="#516777" if force == 0 else "#294154",
                width=2,
            )
            text(d, (left - 18, y), str(int(force)), 24, SOFT, "mono", "rm")
        for j, color in enumerate(COLORS):
            points = [(self.x(t), self.y(n)) for t, n in enumerate(self.series[:, j])]
            if j < 2:
                d.line(points, fill=color, width=4, joint="curve")
            else:
                for i in range(0, len(points), 5):
                    d.line(points[i : i + 4], fill=color, width=3)

    def x(self, t):
        return 108 + round(1764 * t / (HORIZON - 1))

    def y(self, n):
        return 798 + round(196 * (self.high - n) / (self.high - self.low))

    def frame(self, photo, tick, phase, held):
        im = self.back.copy()
        im.paste(photo, (46, 105))
        d = ImageDraw.Draw(im)
        text(d, (46, 53), "篮球受力", 42)
        text(d, (300, 54), phase, 36, MINT)
        text(d, (1186, 54), "右肘位   /   R-Elbow", 26, SOFT, anchor="rm")
        text(
            d, (1246, 54), "定格" if held else "0.1× 慢放", 28, AMBER if held else SOFT
        )
        text(d, (1874, 54), f"{PERIOD * tick:3d} ms", 38, PALE, "mono", "rm")
        for j, (label, y) in enumerate((("左手", 292), ("右手", 367))):
            text(d, (1246, y), label, 32, COLORS[j])
            for x, value in [
                (1520, self.normal[tick, j]),
                (1680, self.shear[tick, j]),
                (1844, self.series[tick, j]),
            ]:
                text(
                    d,
                    (x, y),
                    signed(value),
                    32,
                    COLORS[j] if x == 1844 else PALE,
                    "mono",
                    "rm",
                )
        text(d, (1844, 537), signed(self.series[tick, 2]), 50, NET, "mono", "rm")
        text(d, (1844, 647), signed(self.inferred[tick]), 32, PALE, "mono", "rm")
        x = self.x(tick)
        d.line((x, 784, x, 999), fill=PALE, width=2)
        for j, color in enumerate(COLORS):
            y = self.y(self.series[tick, j])
            d.ellipse((x - 8, y - 8, x + 8, y + 8), fill=color, outline=INK, width=2)
        return im


def render(root, output, *, g1=None, preview=False):
    record, trace, shot = read(root)
    events = marks(shot)
    chart = Chart(trace, shot)
    output.mkdir(exist_ok=False, parents=True)
    chapters = []

    def frames():
        elapsed = 0
        with closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                broadcast=True,
                inscribed=record.inscribed,
                middle_capsule=record.middle_capsule,
                distal_capsules=record.distal_capsules,
            )
        ) as view:
            for k in range(HORIZON):
                if preview and k not in events and k not in (165, 208, 231, 305, 379):
                    continue
                t = min(shot["first_steps"])
                if k < t:
                    phase = "自由下落"
                elif k < max(shot["first_steps"]):
                    phase = "接触开始"
                elif k < 60:
                    phase = "双手接球"
                elif k < 165:
                    phase = "双手控球"
                elif k <= shot["last_steps"][0]:
                    phase = "举球发力"
                elif k < chart.release:
                    phase = "右手推球"
                else:
                    phase = "离手飞行"
                photo = Image.fromarray(
                    view.frame(
                        record, k, [FOCUS], camera=camera(record, k, chart.release)
                    )
                )
                held = k in events
                if k < 165:
                    labels(view, photo)
                image = chart.frame(photo, k, events.get(k, phase), held)
                count = 64 if held else 1
                if held:
                    chapters.append(
                        dict(
                            title=events[k],
                            focus_frame=elapsed,
                            focus_tick=k,
                            force_n=chart.series[k].tolist(),
                            inferred_n=chart.inferred[k],
                        )
                    )
                    if k == 106:
                        image.save(output / "poster.jpg", quality=96)
                if preview:
                    image.save(output / f"{k:03d}.jpg", quality=94)
                else:
                    for _ in range(count):
                        yield image
                elapsed += count

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-ball-force-film",
            fps=FPS,
            dt=DT,
            frames=HORIZON + 63 * len(events),
            shot=SPOTS[FOCUS].name,
            policy_sha256=record.run["policy_sha256"],
            recording_sha256=file_sha256(root / "arena/run.json"),
            audit_sha256=file_sha256(root / "balance/run.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
