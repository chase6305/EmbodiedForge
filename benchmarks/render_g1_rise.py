"""Show three fingers exchanging load on the way up to a G1 shot.

Both sides are pickup checkpoints. Stop before the release command and
rebuild the visible triangles at the same poses used by the contact solver.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from g1_rise import RISE, SEED, THRESHOLD_N, TICKS, example, prepared, replay
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.finger_loads import SUPPORT
from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
IMAGE = (900, 540)
FPS = 50
MS = round(1000 * DT)
NAMES = ("食指", "中指", "无名指")
COLORS = (BLUE, AMBER, "#e4abff")
DIM = ("#345b7d", "#8b6234", "#724c80")
LABELS = ("训练前", "换指训练后")
LOCATIONS = (40, 978)


def schedule(focus, *, sections=True):
    """One native sample per moving frame at 0.1×. Freeze the same clock twice."""
    if not 0 <= focus < TICKS:
        raise ValueError("Focus outside the rise interval")
    for k in range(TICKS):
        hold = 76 if k == focus else 26 if k in (0, TICKS - 1) else 1
        yield "hands", k, hold
        if k == focus and sections:
            yield "section", k, 155
            yield "hands", k, 32


def midpoint(take):
    """Best shared middle/ring load during the original ring-only interval."""
    ring, middle = 2, 1
    before, after = (entry.tips[:, 1] for entry in take)
    other = take[0].forces[:, 1].sum(-1) - before[:, ring]
    solo = (before[:, ring] > THRESHOLD_N) & (other <= THRESHOLD_N)
    if not solo.any():
        return int(np.argmax(before[:, ring]))
    weak = after[:, [middle, ring]].min(-1)
    return int(np.where(solo, weak, -1.0).argmax())


def focus_tick(index, stages):
    """Keep the near-shot cross section on the same 368 ms pose."""
    return 184 - RISE.start if index == 8322 else midpoint(stages)


def panel(draw, x, take, mesh, k, top):
    """Use a common scale for the full three traces, including unloaded tips."""
    load = take.tips[:, 1]
    times = np.linspace(x + 45, x + 408, TICKS)
    lo, hi = 953, 784
    for v in (0, top / 2, top):
        y = lo - (lo - hi) * v / top
        text(draw, (x + 34, y), f"{v:g}", 20, SOFT, "mono", "rm")
        draw.line((times[0], y, times[-1], y), fill=SLATE, width=2)
    draw.line((times[k], hi, times[k], lo), fill=SOFT, width=2)
    text(draw, (x + 45, 748), "右手指尖法向力   /   N", 22, SOFT)
    text(draw, (x + 487, 748), "指尖", 23, SOFT)
    for right, title in ((670, "法向力  N"), (887, "手模间隙  mm")):
        text(draw, (x + right, 748), title, 23, SOFT, anchor="rm")
    for j, (title, color) in enumerate(zip(NAMES, COLORS, strict=True)):
        levels = lo - (lo - hi) * load[:, j] / top
        points = list(zip(times, levels, strict=True))
        draw.line(points, fill=DIM[j], width=3)
        draw.line(points[: k + 1], fill=color, width=4)
        a, b = points[k]
        draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=color, outline=INK, width=2)
        y = 805 + j * 69
        active = load[k, j] > THRESHOLD_N
        draw.ellipse(
            (x + 453, y - 8, x + 469, y + 8),
            outline=color,
            fill=color if active else INK,
            width=2,
        )
        text(draw, (x + 484, y), title, 26, color)
        text(
            draw,
            (x + 670, y),
            f"{load[k, j]:.2f}",
            31,
            color if active else SOFT,
            "mono",
            "rm",
        )
        text(draw, (x + 887, y), f"{mesh[k, j]:+.3f}", 30, PALE, "mono", "rm")


class Film:
    def __init__(self, view, trial, take):
        self.view = view
        self.trial = trial
        self.take = take
        model = view.model
        self.hand = Surface(model, "right")
        self.ids = [model.geom(contact_name("right", key)).id for key in SUPPORT]
        self.clip = SimpleNamespace(states=np.stack([z.states for z in take]))
        self.points, self.mesh = self.scan()
        self.top = max(5, int(5 * np.ceil(max(z.tips[:, 1].max() for z in take) / 5)))
        self.start = RISE.start + trial["delay"]

    def scan(self):
        model, data = self.view.model, self.view.data
        points = np.empty((2, TICKS, 3, 3))
        mesh = np.empty((2, TICKS, 3))
        radius = self.trial["radius"]
        for j, trace in enumerate(self.take):
            for k, pose in enumerate(trace.states):
                data.qpos[:] = pose[: model.nq]
                mj.mj_fwdPosition(model, data)
                ball = pose[36:39]
                for h, geom in enumerate(self.ids):
                    center = nearest_cap(model, data, geom, ball)
                    points[j, k, h] = center
                    clearance = (
                        np.linalg.norm(ball - center)
                        - model.geom_size[geom, 0]
                        - radius
                    )
                    if abs(1000 * clearance - trace.gaps[k, 1, h]) > 1e-6:
                        raise ArithmeticError(
                            "Inconsistent collision geometry at the incoming pose"
                        )
                    mesh[j, k, h] = radial_gap(
                        model, data, self.hand.geom, geom, ball, ball_radius=radius
                    )
            loaded = trace.tips[:, 1] > 1e-6
            if not np.isfinite(mesh[j]).all() or (mesh[j][loaded] > 1e-4).any():
                raise ArithmeticError(
                    "Loaded fingertip is separated from the hand surface"
                )
        return points, mesh

    def overview(self, k, held):
        center = self.points[:, k].mean((0, 1)) + [0, 0, -0.015]
        camera = (43 + 9 * k / (TICKS - 1), -13, 0.272, center)
        photos = []
        for j in range(2):
            img = Image.fromarray(
                self.view.frame(self.clip, k, [j], camera=camera, draw_net=False)
            )
            draw = ImageDraw.Draw(img)
            for h, (point, color) in enumerate(
                zip(self.points[j, k], COLORS, strict=True)
            ):
                a, b = self.view.project(point)
                active = self.take[j].tips[k, 1, h] > THRESHOLD_N
                r = 13 if held else 10
                for shade, width in ((INK, 7), (color, 3)):
                    draw.ellipse(
                        (a - r, b - r, a + r, b + r), outline=shade, width=width
                    )
                if active:
                    draw.ellipse((a - 5, b - 5, a + 5, b + 5), fill=color, outline=INK)
            photos.append(img)
        return photos

    def cuts(self, k):
        model, data = self.view.model, self.view.data
        cases = []
        for j, trace in enumerate(self.take):
            data.qpos[:] = trace.states[k, : model.nq]
            mj.mj_fwdPosition(model, data)
            pair = [
                section(model, data, self.hand, geom, ball_radius=self.trial["radius"])
                for geom in self.ids[1:]
            ]
            np.testing.assert_allclose(
                [s.gap for s in pair], self.mesh[j, k, 1:], atol=1e-6
            )
            cases.append(pair)
        heights = [
            v
            for row in cases
            for s in row
            for v in (0, s.collider_gap, s.collider_gap - s.gap)
        ]
        lo, hi = min(heights), max(heights)
        scale = min(128.0, 165 / max(hi - lo, 1e-6))
        images = []
        for pair in cases:
            img = Image.new("RGB", IMAGE, INK)
            draw = ImageDraw.Draw(img)
            for h, shape in enumerate(pair):
                y = h * 273
                img.paste(outline(shape, scale, (hi + lo) / 2), (172, y))
                text(draw, (5, y + 41), NAMES[h + 1], 32, COLORS[h + 1])
                text(draw, (5, y + 111), "碰撞体间隙", 22, SOFT)
                text(draw, (5, y + 160), f"{shape.collider_gap:+.3f}", 30, BLUE, "mono")
                text(draw, (5, y + 198), "mm", 21, SOFT, "mono")
            images.append(img)
        return images

    def frame(self, mode, k, held):
        img = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(img)
        cut = mode == "section"
        pictures = self.cuts(k) if cut else self.overview(k, held)
        text(draw, (40, 51), "指垫剖面" if cut else "举球换指", 42)
        text(draw, (260, 53), self.trial["spot"]["name"], 29, MINT, "mono")
        title = (
            "橙色为球面，白色为手模，蓝色为碰撞体"
            if cut
            else "APG 训练回放     举球阶段     同一起手和编码器噪声"
        )
        text(draw, (980, 52), title, 26, SOFT, anchor="mm")
        text(draw, (1610, 53), "定格" if held else "0.1×", 26, SOFT, anchor="rm")
        text(draw, (1878, 52), f"{MS * (self.start + k)} ms", 34, PALE, "mono", "rm")
        draw.line((40, 94, 1877, 94), SLATE, 2)
        for j, x in enumerate(LOCATIONS):
            stats = self.take[j].metrics
            text(draw, (x + 5, 135), LABELS[j], 29, (AMBER, MINT)[j])
            text(
                draw,
                (x + 464, 136),
                f"右手单指 {stats['right_single_ms']:.0f} ms",
                25,
                PALE,
                anchor="rm",
            )
            text(
                draw,
                (x + 891, 136),
                f"无名指独自承力 {stats['right_ring_only_ms']:.0f} ms",
                25,
                PALE,
                anchor="rm",
            )
            img.paste(pictures[j], (x, 162))
            panel(draw, x, self.take[j], self.mesh[j], k, self.top)
        draw.line((40, 990, 1878, 990), SLATE, 2)
        note = (
            "剖面沿实际接触方向切开。正值表示分离，负值表示软接触重叠。"
            if cut
            else "实心点表示指尖法向力超过 0.1 N。圆环标出指尖碰撞体的位置。"
        )
        text(draw, (40, 1034), note, 23, SOFT)
        text(
            draw,
            (1877, 1034),
            "时长按举球后段 160 ms 统计，仅展示出手前的动作。",
            23,
            SOFT,
            anchor="rm",
        )
        return img

    def record(self, index):
        return dict(
            pad_index=index,
            trial=self.trial,
            first_tick=self.start,
            stages=[
                dict(
                    metrics=trace.metrics,
                    right_tip_n=trace.tips[:, 1].tolist(),
                    right_mesh_mm=self.mesh[j].tolist(),
                    right_collider_mm=trace.gaps[:, 1].tolist(),
                    right_tip_mm_s=trace.speeds[:, 1].tolist(),
                )
                for j, trace in enumerate(self.take)
            ],
        )


def render(
    source, previous, current, output, *, indices=(8322, 7640), g1=None, preview=False
):
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("Choose distinct rise cases")
    paths = [previous, current]
    digests = list(map(file_sha256, paths))
    weights = prepared(paths)
    output.mkdir(exist_ok=False, parents=True)
    clips, chapters = [], []

    def frames():
        frame = 0
        for index in indices:
            model, trial = example(source, index)
            traces = replay(model, trial, weights)
            focus = focus_tick(index, traces)
            with closing(
                View(
                    g1,
                    *IMAGE,
                    form="adaptive",
                    inscribed=True,
                    middle_capsule=True,
                    ball_radius=trial["radius"],
                )
            ) as view:
                film = Film(view, trial, traces)
                clips.append(film.record(index))
                for mode, k, hold in schedule(focus, sections=index == indices[0]):
                    if hold > 1:
                        chapters.append(
                            dict(
                                frame=frame,
                                pad_index=index,
                                kind=mode,
                                tick=film.start + k,
                                hold=hold,
                            )
                        )
                    frame += hold
                    if preview and hold == 1:
                        continue
                    img = film.frame(mode, k, hold > 1)
                    if preview or (k == focus and mode == "section"):
                        img.save(output / f"{index}-{k}-{mode}.jpg", quality=96)
                    if k == focus and mode == "hands" and index == indices[0]:
                        img.save(output / "poster.jpg", quality=96)
                    if not preview:
                        for _ in range(hold):
                            yield img

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    if digests != list(map(file_sha256, paths)):
        raise ValueError("Pickup weights changed during rendering")
    report = dict(
        kind="g1-rise-film",
        development=True,
        seed=SEED,
        court_sha256=file_sha256(source),
        policies=digests,
        digits=SUPPORT,
        labels=LABELS,
        fps=FPS,
        dt=DT,
        threshold_n=THRESHOLD_N,
        frames=chapters[-1]["frame"] + chapters[-1]["hold"],
        chapters=chapters,
        clips=clips,
        video_sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "run.json", report)
    print(chapters)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "previous", "current", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--indices", type=int, nargs="+", default=(8322, 7640))
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
