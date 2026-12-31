"""Compare the deterministic part of two free-ball lifts on the same clock.

All measurements and renders use the native MuJoCo state at the indicated
tick. Both lifts finish before the first target-conditioned PD command.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.motion import SPOTS, contract
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import DT, SIDES, build_scene
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
WIDTH, HEIGHT = 900, 592
END = grip_history.START
COLORS = AMBER, MINT
LEFT = 44, 976


def axes(model, states):
    """Measure the forearm and hand axes in 3D, independently of the camera."""
    data = mj.MjData(model)
    origin, forearm, fingers = np.empty((3, len(states), 2, 3))
    for i, state in enumerate(states):
        data.qpos[:] = state[: model.nq]
        mj.mj_kinematics(model, data)
        for j, side in enumerate(SIDES):
            elbow = data.body(f"{side}_elbow_link")
            hand = data.body(f"{side}_wrist_yaw_link")
            origin[i, j] = hand.xpos
            forearm[i, j] = elbow.xmat.reshape(3, 3)[:, 0]
            fingers[i, j] = hand.xmat.reshape(3, 3)[:, 0]
    cosine = (forearm * fingers).sum(axis=-1)
    bend = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return origin, forearm, fingers, bend


class Lift:
    def __init__(self, source, spot, relaxed, *, smooth=False):
        model = build_scene(
            source, form="adaptive", free_start=True, relaxed=relaxed, smooth=smooth
        )
        shot = replay(model, spot)
        # No policy decisions can affect these controls, including the last one.
        self.recording = Recording(
            {"form": "adaptive", "court": "original"},
            [shot.metrics],
            shot.states[None, : END + 1],
            shot.commands[None, :END],
            hand_region_loads_n=shot.hand_region_loads_n[None, :END],
        )
        self.states = self.recording.states[0]
        self.pose, self.arm, self.hand, self.angle = axes(model, self.states)
        self.loads = shot.hand_region_loads_n[:END].sum(axis=2)
        active = self.loads > 1e-6
        first = active.argmax(axis=0)
        if not active.any(axis=0).all():
            raise ValueError("Expected contact on both hands")
        if active[0].any():
            raise ValueError("The ball must start clear of both hands")
        missing = (~active) & (np.arange(END)[:, None] >= first)
        self.report = {
            "contract": contract(model),
            "first_loaded_tick": first.tolist(),
            "unloaded_ticks_after_pickup": missing.sum(axis=0).tolist(),
            "peak_load_n": self.loads.max(axis=0).tolist(),
            "initial_deg": self.angle[0].tolist(),
            "peak_deg": self.angle[:END].max(axis=0).tolist(),
            "peak_tick": self.angle[:END].argmax(axis=0).tolist(),
        }


def timeline(lifts):
    """Freeze on exact measured samples. Each moving close-up shows every tick."""
    left = lifts[0].report["peak_tick"][0]
    # The secondary maximum is the lifted wrist, independent of the ready pose.
    right = int(lifts[0].angle[90:END, 1].argmax() + 90)
    yield 1, 0, 0, 45
    yield 1, 1, 25, 60
    yield 1, 26, right, 74
    yield 1, right + 1, END - 1, 22
    yield 0, 80, left, 70
    yield 0, left + 1, END - 1, 36


def camera(spot, lifts, k, side):
    # Keep both panels at identical focal length, orientation and world position.
    origin = (lifts[0].pose[k, side] + lifts[1].pose[k, side]) / 2
    ball = (lifts[0].states[k, 36:39] + lifts[1].states[k, 36:39]) / 2
    center = origin * 0.49 + ball * 0.51
    center[2] -= 0.04
    center[:2] += spot.origin * (0.058 / spot.distance)
    if side:
        return spot.angle + 79, -4, 0.925, center
    center[2] += 0.036
    return spot.angle - 121, -41, 0.90, center


def draw_axes(view, image, lift, k, side, color):
    """Project the two physical link axes and the straight wrist continuation."""
    base = lift.pose[k, side]
    vector = lift.arm[k, side]
    hand = lift.hand[k, side]
    layer = Image.new("RGBA", (WIDTH * 2, HEIGHT * 2))
    d = ImageDraw.Draw(layer)

    def pos(p):
        return tuple(2 * v for v in view.project(p))

    a, b = pos(base - vector * 0.133), pos(base)
    for left, right, tint in ((a, b, "#f0f6fc"), (b, pos(base + hand * 0.14), color)):
        d.line((left, right), fill="#001422c8", width=13)
        d.line((left, right), fill=tint, width=6)
    for i in range(6):
        d.line(
            (
                pos(base + vector * (0.013 + 0.016 * i)),
                pos(base + vector * (0.022 + 0.016 * i)),
            ),
            fill="#e6f4ffdf",
            width=5,
        )
    x, y = b
    d.ellipse((x - 15, y - 15, x + 15, y + 15), fill=INK, outline=color, width=6)
    layer = layer.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    image.paste(layer, mask=layer)


def chart(draw, left, values, k, color):
    """Use shared angle and time scales for the two panels."""
    x0, x1, y0, y1 = left + 56, left + WIDTH - 244, 848, 995

    def point(i):
        return round(x0 + (x1 - x0) * i / (END - 1)), round(
            y1 - (y1 - y0) * (values[i] - 40) / 45
        )

    for deg in (45, 60, 75):
        y = round(y1 - (y1 - y0) * (deg - 40) / 45)
        draw.line((x0, y, x1, y), fill="#24394b", width=2)
        text(draw, (x0 - 12, y), f"{deg}°", 19, SOFT, "mono", "rm")
    pts = [point(i) for i in range(END)]
    draw.line(pts, fill="#496278", width=3)
    if k:
        draw.line(pts[: k + 1], fill=color, width=5, joint="curve")
    x, y = pts[k]
    draw.line((x, y0, x, y1), fill=SOFT, width=2)
    draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)
    for i in (0, 100, 200):
        text(draw, (pts[i][0], 1018), f"{2 * i} ms", 19, SOFT, "mono", "mm")
    text(draw, (left + WIDTH, 871), "腕部弯折", 24, SOFT, anchor="rm")
    text(draw, (left + WIDTH + 4, 930), f"{values[k]:.1f}°", 57, color, "mono", "rm")
    text(draw, (left + WIDTH, 996), f"峰值  {max(values):.1f}°", 22, PALE, anchor="rm")


def frame(view, spot, lifts, k, side, *, guides=False):
    panel = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(panel)
    title = "右手举球" if side else "左手扶球"
    text(d, (44, 55), title, 46)
    text(d, (297, 58), "R-ELBOW   /   2.20 m", 26, SOFT, "mono")
    text(d, (1874, 55), f"{k * 2:03d} ms", 36, PALE, "mono", "rm")
    text(d, (1590, 56), "定格" if guides else "0.1×", 25, SOFT, anchor="rm")
    text(
        d,
        (960, 55),
        "白线为前臂方向，彩线为手部方向" if guides else "同一时刻  ·  相同机位",
        25,
        SOFT,
        anchor="mm",
    )
    d.line((44, 106, W - 44, 106), fill=SLATE, width=2)
    cam = camera(spot, lifts, k, side)
    for i, (lift, color, left) in enumerate(zip(lifts, COLORS, LEFT, strict=True)):
        d.rectangle((left, 131, left + 6, 163), fill=color)
        text(d, (left + 22, 146), "原版" if not i else "优化后", 32, PALE)
        load = lift.loads[k, side]
        label = f"法向力  {load:.1f} N" if load > 1e-6 else "尚未接触"
        text(d, (left + WIDTH, 148), label, 26, color, anchor="rm")
        image = Image.fromarray(view.frame(lift.recording, k, [0], camera=cam))
        if guides:
            draw_axes(view, image, lift, k, side, color)
        panel.paste(image, (left, 190))
        chart(d, left, lift.angle[:END, side], k, color)
    return panel


def render(output, *, g1=None, preview=False, smooth=False):
    spot = next(s for s in SPOTS if s.name == "R-Elbow")
    lifts = [Lift(g1, spot, False), Lift(g1, spot, True, smooth=smooth)]
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    with closing(
        View(g1, WIDTH, HEIGHT, form="adaptive", broadcast=True, inscribed=True)
    ) as view:
        if preview:
            for k, side in ((25, 1), (167, 1), (196, 0)):
                frame(view, spot, lifts, k, side, guides=True).save(
                    output / f"{k}.jpg", quality=96
                )
            return

        def images():
            count = 0
            for side, start, stop, pause in timeline(lifts):
                for k in range(start, stop + 1):
                    yield frame(view, spot, lifts, k, side)
                    count += 1
                still = frame(view, spot, lifts, stop, side, guides=True)
                if stop == 25:
                    still.save(output / "poster.jpg", quality=96)
                chapters.append(
                    dict(
                        hand=SIDES[side],
                        tick=stop,
                        seconds=count / FPS,
                        hold_frames=pause,
                    )
                )
                for _ in range(pause):
                    yield still
                count += pause

        encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", images(), (W, H))
    report = {
        "kind": "g1-relaxed-lift-comparison",
        "shot": spot.name,
        "hands": list(SIDES),
        "dt": DT,
        "fps": FPS,
        "end_exclusive": END,
        "before": lifts[0].report,
        "after": lifts[1].report,
        "chapters": chapters,
        "video_sha256": file_sha256(output / "replay.mp4"),
    }
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--smooth",
        action="store_true",
        help="Use the final progressive rubber profile for the new lift",
    )
    print(json.dumps(render(**vars(parser.parse_args())), ensure_ascii=False))
