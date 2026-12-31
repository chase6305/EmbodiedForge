"""Render the visible hands beside the actual MuJoCo contact shapes.

Both halves use the same camera and state. Only render groups, color and
alpha change. Free-start replays include the measured air gap on approach
and departure. Loaded samples are verified against audit_g1_contact_mesh.py.
"""

import argparse
import math
import shutil
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_contact_mesh import measurements
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.hand_geometry import (
    GEOMETRY,
    REGIONS,
    contact_name,
    validate_hand,
)
from embodiedforge.basketball.motion import CUP_END, SETTLE, SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
PANE, HEIGHT = 912, 646
COLUMNS = (38, W - PANE - 38)
TONES = (AMBER, MINT)
NAMES = ("拇指", "食指", "中指", "无名指", "小指", "掌面")
ORDER = [
    REGIONS.index(k) for k in ("thumb", "index", "middle", "ring", "little", "palm")
]
ACTIVE = 0.1


@dataclass(frozen=True)
class Segment:
    label: str
    view: str
    start: int
    end: int
    hold: int


def sequence(guide, release, onsets=None, *, transfer=False):
    """Timing in 2 ms simulation steps. Holds are measured in film frames."""
    if not 181 < guide < 250 < release < 290:
        raise ValueError("Expected a supported release near 530 ms")
    opening = (
        Segment("起手托球", "front", 0, 0, 54),
        Segment("双手抬球", "front", 1, 106, 10),
    )
    if onsets is not None:
        left, right = map(int, onsets)
        first, last = sorted((left, right))
        if not 0 < first <= last < SETTLE:
            raise ValueError("Expected a free ball before both hands take load")
        opening = [Segment("自由下落", "front", 0, 0, 45)]
        if first > 1:
            opening.append(Segment("自由下落", "front", 1, first - 1, 0))
        if first != last:
            side = "左手" if first == left else "右手"
            opening.append(Segment(side + "先承力", "front", first, last - 1, 50))
        opening.append(Segment("双手接球", "front", last, last, 48))
        if last + 1 < SETTLE:
            opening.append(Segment("双手托稳", "front", last + 1, SETTLE - 1, 0))
        opening.append(Segment("双手抬球", "front", SETTLE, 106, 10))
    middle = [Segment("左手扶球", "left", 107, 180, 28)]
    next_tick = 181
    if transfer:
        # Follow the same physical clock as the three-tip training cut.
        # Limit these inserts to the approach before the guide leaves.
        for tick, label in (
            (190, "右手无名指"),
            (194, "右手食指"),
            (200, "右手接力"),
            (213, "右手分担"),
            (217, "推球前的食指"),
            (228, "推球开始"),
        ):
            if tick >= guide - 1:
                break
            middle.append(Segment(label, "right", next_tick, tick, 78))
            next_tick = tick + 1
    middle.append(Segment("左手最后承力", "left", next_tick, guide - 1, 83))
    middle.append(Segment("辅助手撤开", "left", guide, min(guide + 3, 250), 30))
    if guide + 4 <= 250:
        middle.append(Segment("右手推球", "right", guide + 4, 250, 78))
    return (
        *opening,
        *middle,
        Segment("指尖拨球", "right", 251, release - 1, 45),
        Segment("球离手", "right", release, release + 19, 28),
    )


def contact_timeline(segments):
    """Index the first video frame of each physics step, skipping held frames."""
    chapters, starts = [], []
    frame = 0
    for cut in segments:
        if cut.start != len(starts) or cut.end < cut.start or cut.hold < 0:
            raise ValueError("Expected one continuous contact timeline")
        chapters.append(dict(**vars(cut), start_frame=frame))
        stop = frame + cut.end - cut.start + 1
        starts.extend(range(frame, stop))
        frame = stop + cut.hold
    return chapters, starts, frame


def load_caption(force):
    """Name each right-hand patch above the same threshold as the overlay."""
    force = np.asarray(force)
    if (
        force.shape != (len(REGIONS),)
        or not np.isfinite(force).all()
        or np.any(force < 0)
    ):
        raise ValueError("Expected a finite nonnegative regional force vector")
    parts = [k for k, v in zip(NAMES, force[ORDER], strict=True) if v > ACTIVE]
    if not parts:
        return "右手各区域均 ≤ 0.1 N"
    if len(parts) > 4:
        return f"右手 {len(parts)} 个区域承力"
    return "右手" + "、".join(parts) + "承力"


def title(cut, tick, loads):
    if cut.view == "right" and cut.end < 250:
        return load_caption(loads[tick, 1])
    if tick < cut.end and cut.label == "左手最后承力":
        return "左手扶球"
    return cut.label


def contact_sequence(clip, spot, *, transfer, measured=True):
    hands = clip.shots[spot]["hands"]
    guide, release = (round(hands[side]["last_load_s"] / DT) for side in SIDES)
    loads = clip.hand_region_loads_n[spot]
    first = (loads.sum(axis=2) > 1e-6).argmax(0) if clip.free_start else None
    cuts = sequence(guide, release, first, transfer=transfer)
    if not measured:
        return cuts
    return tuple(replace(c, label=title(c, c.end, loads)) for c in cuts)


class Hands:
    def __init__(self, view, root, i, clip, *, g1=None):
        self.v = view
        self.i = i
        self.clip = clip
        if self.clip.run["policy_sha256"] != file_sha256(root / "deploy/policy.onnx"):
            raise ValueError("Wrong policy for this recording")
        self.gap, self.contacts = measurements(root, self.clip, i)
        if clip.free_start:
            from audit_g1_hands import LoadedMesh

            signed = LoadedMesh(
                g1,
                middle_capsule=clip.middle_capsule,
                distal_capsules=clip.distal_capsules,
            ).gaps(clip.states[i, : CUP_END + 1])
            measured = self.gap[: len(signed)]
            loaded = np.isfinite(measured)
            np.testing.assert_allclose(signed[loaded], measured[loaded], atol=1e-6)
            measured[:] = signed
        self.loads = self.clip.hand_region_loads_n[i]
        self.release = round(clip.shots[i]["hands"]["right"]["last_load_s"] / DT)
        self.parts = {}
        m = view.model
        self.ball = m.geom("ball").id
        self.leather = m.geom_matid[self.ball]
        for j, side in enumerate(SIDES):
            validate_hand(m, side)
            wrist = m.body(f"{side}_wrist_yaw_link").id
            mesh = (m.geom_bodyid == wrist) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
            if not mesh.any():
                raise ValueError("Missing visual hand")
            m.geom_group[mesh] = 4
            for part in GEOMETRY:
                idx = m.geom(contact_name(side, part)).id
                self.parts[idx] = j
                m.geom_group[idx] = 5
                m.geom_matid[idx] = -1

    def camera(self, mode, tick):
        angle = SPOTS[self.i].angle
        path = self.clip.states[self.i, :, 36:39]
        p = path[tick].copy()
        if mode == "front":
            p[2] -= 0.023
            return angle + 174, -7, 0.73, p
        if mode == "left":
            p[2] -= 0.044
            return angle + 231, -10, 0.65, p
        if tick > self.release:
            p += 0.55 * (path[self.release] - p)
        p[2] -= 0.092
        return angle + 38, -6, 0.52, p

    def pane(self, mode, tick, collision):
        m = self.v.model
        self.v.options.geomgroup[4:6] = [not collision, collision]
        m.mat_rgba[self.leather, 3] = 0.29 if collision else 1.0
        active = {
            m.geom(name).id
            for name, load in self.contacts.get(tick, {}).items()
            if load > ACTIVE
        }
        if collision:
            for idx, side in self.parts.items():
                color = ((1, 0.57, 0.09), (0.1, 0.97, 0.72))[side]
                m.geom_rgba[idx] = (
                    *(color if idx in active else (0.34, 0.51, 0.67)),
                    1,
                )
        frame = self.v.frame(self.clip, tick, [self.i], camera=self.camera(mode, tick))
        panel = Image.fromarray(frame)
        if collision:
            self.mark(ImageDraw.Draw(panel), active)
        return panel

    def mark(self, draw, active):
        cameras = self.v.renderer.scene.camera
        eye = 0.5 * (cameras[0].pos + cameras[1].pos)
        forward, up = cameras[0].forward, cameras[0].up
        right = np.cross(forward, up)
        scale = HEIGHT / (2 * math.tan(math.radians(self.v.model.vis.global_.fovy / 2)))
        found = set()
        for contact in self.v.data.contact:
            a, b = contact.geom
            if self.ball not in (a, b):
                continue
            idx = b if a == self.ball else a
            if idx not in active:
                continue
            found.add(idx)
            d = contact.pos - eye
            x = PANE / 2 + scale * (right @ d) / (forward @ d)
            y = HEIGHT / 2 - scale * (up @ d) / (forward @ d)
            color = TONES[self.parts[idx]]
            draw.ellipse(
                (x - 12, y - 12, x + 12, y + 12), fill=INK, outline=color, width=3
            )
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=color)
        if active != found:
            raise ValueError("A loaded patch is absent from the visual contact set")

    def frame(self, segment, tick, hold=False):
        canvas = Image.new("RGB", (W, H), INK)
        draw = ImageDraw.Draw(canvas)
        text(draw, (38, 52), "投篮手部接触", 39)
        text(
            draw,
            (327, 55),
            "G1   /   ONNX     ·     " + SPOTS[self.i].name,
            23,
            SOFT,
            "mono",
        )
        text(draw, (W / 2, 53), title(segment, tick, self.loads), 32, PALE, anchor="mm")
        text(draw, (1610, 53), "定格" if hold else "0.1× 慢放", 24, SOFT, anchor="rm")
        text(draw, (1882, 53), f"{tick * 2:04d} ms", 36, MINT, "mono", "rm")
        for j, x in enumerate(COLUMNS):
            canvas.paste(self.pane(segment.view, tick, j), (x, 100))
            text(draw, (x, 789), ("左手  /  辅助", "右手  /  投篮")[j], 29, TONES[j])
            force = self.loads[tick, j]
            text(draw, (x + 265, 789), f"{force.sum():.2f} N", 31, PALE, "mono")
            gap = self.gap[tick, j]
            value = f"{gap:+.3f} mm" if np.isfinite(gap) else "—"
            text(draw, (x + PANE, 789), "手模间隙   " + value, 24, SOFT, anchor="rm")
            for col, (name, v) in enumerate(zip(NAMES, force[ORDER], strict=True)):
                a = x + col * 152
                color = TONES[j] if v > ACTIVE else SOFT
                text(draw, (a, 853), name, 23, SOFT)
                text(draw, (a, 898), f"{v:.2f}", 30, color, "mono")
                draw.rectangle((a, 933, a + 129, 942), fill=SLATE)
                if v > 0:
                    draw.rectangle((a, 933, a + 129 * min(1, v / 35), 942), fill=color)
        for x, name in zip(COLUMNS, ("可见手模", "碰撞体  /  球半透明"), strict=True):
            draw.rounded_rectangle(
                (x + 16, 116, x + 42 + 28 * len(name), 162), 7, fill=INK
            )
            text(draw, (x + 30, 138), name, 23)
        draw.line((38, 980, 1882, 980), fill=SLATE, width=2)
        text(
            draw,
            (38, 1025),
            "同一时刻与视角    /    圆点为法向力 > 0.1 N 的接触位置投影",
            22,
            SOFT,
        )
        text(
            draw,
            (1882, 1025),
            "间隙取手模到球面最近距离    /    负值表示重叠    /    "
            + ("正值表示分离" if self.clip.free_start else "无载荷时不显示"),
            22,
            SOFT,
            anchor="rm",
        )
        return canvas


def render(root, output, *, g1=None, spot=3, preview=False, transfer=False):
    clip = load_recording(root / "arena")
    with closing(
        View(
            g1,
            PANE,
            HEIGHT,
            form="adaptive",
            broadcast=True,
            inscribed=clip.inscribed,
            middle_capsule=clip.middle_capsule,
            distal_capsules=clip.distal_capsules,
        )
    ) as view:
        film = Hands(view, root, spot, clip, g1=g1)
        segments = contact_sequence(clip, spot, transfer=transfer)
        output.mkdir(parents=True, exist_ok=False)
        if preview:
            for segment in segments:
                film.frame(segment, segment.end, True).save(
                    output / f"{segment.end}.jpg", quality=95
                )
            return
        chapters, _, count = contact_timeline(segments)

        def frames():
            for segment in segments:
                for tick in range(segment.start, segment.end + 1):
                    yield film.frame(segment, tick)
                hold = film.frame(segment, segment.end, True)
                if segment.end == 250:
                    hold.save(output / "poster.jpg", quality=95)
                for _ in range(segment.hold):
                    yield hold

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-contact-shapes",
            policy_sha256=film.clip.run["policy_sha256"],
            points_sha256=file_sha256(root / "points/points.csv"),
            recording_sha256=film.clip.run["recordings"]["policy"]["sha256"],
            spot=SPOTS[spot].name,
            frames=count,
            fps=FPS,
            dt=DT,
            min_force_n=ACTIVE,
            load_captions=True,
            court_sha256=film.clip.run["court_sha256"],
            **({"transfer": True} if transfer else {}),
            chapters=chapters,
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--spot", type=int, choices=range(len(SPOTS)), default=3)
    parser.add_argument(
        "--transfer",
        action="store_true",
        help="Show the right-hand contact shapes at the same times as the transfer film.",
    )
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
