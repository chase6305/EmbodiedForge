"""Reconstruct the left ring finger in one high diagonal development trial.

Both policies start from the same physical draw, including the other 27
encoder noise slots. Compare the actual fingertip and its visible surface.
The ring trace shows force in newtons. Its radial mesh distance is an
independent measurement and can remain negative without sufficient force.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import g1_hold_profiles as profiles
import g1_hold_replay as hr
import g1_support_sensors as sensors
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, Surface, outline, section
from render_g1_hold_history import COLUMNS, FPS, PANE, SIZE, camera, header, number
from render_g1_progress import INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap
from embodiedforge.basketball.motion import SPOTS, place
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PROFILE = 548
SLOT = 7
FOCUS = 97


@dataclass(frozen=True)
class Clip:
    poses: np.ndarray
    normal: np.ndarray
    separation: np.ndarray
    ball_radius: float
    records: list


def compare(baseline, candidate):
    trial = profiles.draw("corners", PROFILE, split="development")
    poses, forces, gaps, records = [], [], [], []
    radius = None
    xml = baseline / "deploy" / "court.xml"
    for folder in (baseline, candidate):
        policy = folder / "deploy"
        if file_sha256(policy / "court.xml") != file_sha256(xml):
            raise ValueError("Both policies must use the same physical court")
        rep = hr.simulate(xml, Deployment(policy), trial)
        radius = float(rep.model.geom("ball").size[0])
        clock = rep.interval(LIFT.start, LIFT.stop)
        poses.append(rep.states[SLOT, clock, 1:44].copy())
        loads = rep.tips()[SLOT, clock]
        forces.append(loads)
        _, dist = sensors.tip_motion(rep.model, rep.readings)
        gaps.append(dist[SLOT, clock, 0, 2] * 1e3)
        measured = hr.scores(rep)[SLOT]
        records.append(
            dict(
                sha256=file_sha256(policy / "policy.onnx"),
                six_n=float(measured["six_n"]),
                longest_ms=float(measured["six_longest_ms"]),
                start_tick=int(measured["six_start_tick"]),
                pair_n=float(measured["pair_n"]),
                demand=float(measured["demand"]),
                error_mm=float(measured["error_mm"]),
            )
        )
    if not np.array_equal(poses[0][:30], poses[1][:30]):
        raise ValueError("Proposed comparison differs before the first wrist command")
    return Clip(np.stack(poses), np.stack(forces), np.stack(gaps), radius, records)


class RingView:
    def __init__(self, view, clip):
        self.view, self.clip = view, clip
        self.hand = Surface(view.model, "left")
        self.ring = view.model.geom(contact_name("left", "ring")).id
        self.middle = view.model.geom(contact_name("left", "middle")).id
        poses = np.array([[place(x, SPOTS[5]) for x in row] for row in clip.poses])
        self.motion = SimpleNamespace(states=poses)
        self.cuts = {}
        self.views = {}

    def locate(self, side, t):
        if (side, t) in self.cuts:
            return
        model, d = self.view.model, self.view.data
        d.qpos[:] = self.motion.states[side, t]
        mj.mj_fwdPosition(model, d)
        cut = section(model, d, self.hand, self.ring, ball_radius=self.clip.ball_radius)
        np.testing.assert_allclose(
            cut.collider_gap, self.clip.separation[side, t], rtol=0.0, atol=2e-8
        )
        self.cuts[side, t] = cut
        ball = d.geom_xpos[model.geom("ball").id]
        ring = nearest_cap(model, d, self.ring, ball)
        middle = nearest_cap(model, d, self.middle, ball)
        normal = ball - ring
        normal /= np.linalg.norm(normal)
        axis = ring - middle
        axis -= normal * (axis @ normal)
        axis /= np.linalg.norm(axis)
        self.views[side, t] = (ring, normal, axis)

    def photo(self, side, t):
        self.locate(side, t)
        ring, normal, axis = self.views[side, t]
        look = -np.cross(normal, axis) + 0.46 * axis
        look /= np.linalg.norm(look)
        yaw = np.rad2deg(np.arctan2(look[1], look[0]))
        pitch = np.rad2deg(np.arcsin(look[2]))
        camera = (yaw, pitch, 0.161, ring)
        return Image.fromarray(
            self.view.frame(self.motion, t, [side], camera=camera, draw_net=False)
        )

    def panel(self, crop, j, t):
        self.locate(j, t)
        if crop:
            return outline(self.cuts[j, t], 63, 0.0, size=PANE)
        image = self.photo(j, t)
        draw = ImageDraw.Draw(image, "RGBA")
        cx, cy = PANE[0] // 2, PANE[1] // 2
        for a in range(15, 375, 90):
            for r, c, w in ((32, (6, 18, 31, 200), 6), (32, PALE, 2)):
                draw.arc((cx - r, cy - r, cx + r, cy + r), a, a + 60, fill=c, width=w)
        return image

    def frame(self, crop, t):
        canvas = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(canvas)
        ms = round(1000 * DT * (LIFT.start + t))
        header(
            draw,
            "02    指面剖面" if crop else "01    起球慢放",
            "左手无名指的接触截面" if crop else "左手无名指何时开始卸力",
            "开发样本   ·   同步回放     " + str(ms) + " ms",
        )
        for j, x in enumerate(COLUMNS):
            stats = self.clip.records[j]
            text(draw, (x, 159), ("调整前", "调整后")[j], 32)
            color = MINT if stats["longest_ms"] >= 150 else RED
            text(
                draw,
                (x + PANE[0], 159),
                f"六指同时承力   最长   {stats['longest_ms']:.0f} ms",
                27,
                color,
                anchor="rm",
            )
            canvas.paste(self.panel(crop, j, t), (x, 198))
            section = self.cuts[j, t]
            force = self.clip.normal[j, t, 0, 2]
            number(
                draw,
                (x, 721),
                "无名指",
                f"{force:.3f} N",
                MINT if force > THRESHOLD_N else RED,
                delta=106,
            )
            number(
                draw, (x + 315, 721), "指面", f"{section.gap:+.3f} mm", PALE, delta=75
            )
            number(
                draw,
                (x + 611, 721),
                "碰撞体",
                f"{section.collider_gap:+.3f} mm",
                BLUE,
                delta=99,
            )
            plot(draw, x, self.clip.normal[j], t)
        draw.line((48, 1000, 1872, 1000), fill=SLATE, width=2)
        legend = (
            "白线是手部网格，蓝线是碰撞体。负间隙表示表面重叠。"
            if crop
            else "白圈定位左手无名指。左右画面使用相同的初始条件。"
        )
        text(draw, (48, 1038), legend, 24, SOFT)
        text(
            draw,
            (1872, 1038),
            "绿色表示单指超过 0.10 N   ·   六指同时承力目标为 150 ms",
            24,
            MINT,
            anchor="rm",
        )
        return canvas

    def samples(self):
        return [
            dict(
                version=j,
                tick=LIFT.start + t,
                ms=round(1000 * DT * (LIFT.start + t)),
                left_ring_n=float(self.clip.normal[j, t, 0, 2]),
                signed_mesh_mm=cut.gap,
                signed_collider_mm=cut.collider_gap,
            )
            for (j, t), cut in sorted(self.cuts.items())
        ]


def plot(draw, x, loads, t):
    start = x + 125
    bounds = np.linspace(start, x + PANE[0], len(loads) + 1)
    for hand in range(2):
        for j, label in enumerate(("食指", "中指", "无名指")):
            y = 778 + 30 * j + 99 * hand
            emphasis = hand == 0 and j == 2
            text(
                draw,
                (x, y),
                ("左" if hand == 0 else "右") + "  " + label,
                21,
                PALE if emphasis else SOFT,
            )
            vals = loads[:, hand, j]
            for i, v in enumerate(vals):
                color = MINT if v > THRESHOLD_N else "#653941"
                draw.rectangle(
                    (round(bounds[i]), y - 8, round(bounds[i + 1]) - 1, y + 8),
                    fill=color,
                )
    col = (bounds[t] + bounds[t + 1]) / 2
    draw.line((col, 760, col, 953), fill=PALE, width=3)
    for tick in (30, 60, 90, 120, 165):
        val = bounds[tick - LIFT.start]
        align = "lm" if tick == 30 else "rm" if tick == 165 else "mm"
        text(draw, (val, 973), f"{round(tick * 1000 * DT)} ms", 18, SOFT, "mono", align)


def schedule():
    for crop, start, stop, count, hold in (
        (False, 30, 165, 2, 72),
        (True, 74, 116, 5, 115),
    ):
        for tick in range(start, stop):
            yield crop, tick - LIFT.start, hold if tick == FOCUS else count


def render(before, after, output, *, g1=None):
    clip = compare(before, after)
    output.mkdir(parents=True, exist_ok=False)
    plan = []
    with closing(camera(g1, clip.ball_radius)) as view:
        movie = RingView(view, clip)

        def sequence():
            first = 0
            for crop, t, count in schedule():
                plan.append(
                    dict(first=first, count=count, crop=crop, tick=LIFT.start + t)
                )
                first += count
                img = movie.frame(crop, t)
                for _ in range(count):
                    yield img

        encode_frames(output, FPS, shutil.which("ffmpeg") or "ffmpeg", sequence(), SIZE)
        samples = movie.samples()
    np.savez_compressed(
        output / "trace.npz",
        poses=clip.poses,
        normal_n=clip.normal,
        separation_mm=clip.separation,
    )
    metadata = dict(
        trace_sha256=file_sha256(output / "trace.npz"),
        split="development",
        kind="corners",
        profile=PROFILE,
        slot=SLOT,
        focus_tick=FOCUS,
        ball_radius_m=clip.ball_radius,
        comparison=clip.records,
        threshold_n=THRESHOLD_N,
        fps=FPS,
        frames=sum(row["count"] for row in plan),
        plan=plan,
        measurements=samples,
        sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "report.json", metadata)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    args = parser.parse_args()
    print(render(args.before, args.after, args.output, g1=args.g1)["comparison"])
