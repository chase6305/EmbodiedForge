"""Compare actual wrist clearance, guide forces and six-tip loading on two resets."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_wrist_clearance import compare, compare_clocks, compare_rise
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.hand_geometry import (
    GEOMETRY,
    HOUSING,
    PALM,
    contact_name,
    nearest_cap,
    validate_hand,
)
from embodiedforge.basketball.motion import SPOTS, place
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
PHOTO = (900, 482)
FPS = 50
HOT = "#ff8566"
BLUE = "#76c8ff"
TICK_MS = round(DT * 1000)
VIEWS = ("可见手模", "腕壳保护体", "碰撞体剖面")


def schedule(traces):
    cursor = 0
    for row, clip in enumerate(traces):
        t = clip.focus
        for mode, freeze in enumerate((32, 60, 72)):
            first, last = 0, len(clip.gap[0])
            if mode == 2:
                first, last = max(0, t - 18), min(last, t + 19)
            step = dict(
                case=row,
                mode=mode,
                side=clip.side,
                first=first,
                last=last,
                start_frame=cursor,
                focus_frame=cursor + t - first,
                end_frame=cursor + last - first + freeze,
                freeze=freeze,
                focus_tick=t + clip.start,
            )
            yield step
            cursor = step["end_frame"]


def section(p, ball_radius, plate_radius, gap):
    """Draw the analytic capsule and ball in a common, equal-scale plane.

    The projected spine contains both endpoints measured relative to
    the point on its axis nearest the ball. The normal points upwards.
    """
    width, height = PHOTO
    scale = 38.0
    cx, cy = width / 2, height * 0.44

    def point(x, y):
        return round(cx + x * scale), round(cy - (y - plate_radius) * scale)

    def disk(pos, r):
        left, top = point(pos[0] - r, pos[1] + r)
        right, bottom = point(pos[0] + r, pos[1] - r)
        return left, top, right, bottom

    img = Image.new("RGB", PHOTO, "#102131")
    dr = ImageDraw.Draw(img)
    for x in range(-11, 12):
        dr.line((point(x, -6), point(x, 12)), fill=SLATE)
    ink = HOT if gap < 0 else BLUE
    ends = [point(*v) for v in p]
    dr.line(ends, fill=ink, width=round(2 * scale * plate_radius) + 3)
    for v in p:
        dr.ellipse(disk(v, plate_radius + 0.03), fill=ink)
    dr.line(ends, fill="#224960", width=round(2 * scale * plate_radius) - 2)
    for v in p:
        dr.ellipse(disk(v, plate_radius - 0.03), fill="#224960")
    center = plate_radius + gap + ball_radius
    dr.ellipse(disk((0, center), ball_radius), fill="#884321", outline=AMBER, width=3)
    # Redraw only the capsule boundary over an overlap. A wholly hidden
    # shell would otherwise appear to be truncated at the ball surface.
    x = np.linspace(-10.0, 10.0, 501)
    if gap <= 0.25:
        surfaces = []
        for start in np.linspace(p[0], p[1], 81):
            dx = x - start[0]
            surfaces.append(
                np.where(
                    abs(dx) <= plate_radius,
                    start[1] + np.sqrt(np.maximum(0.0, plate_radius**2 - dx**2)),
                    -np.inf,
                )
            )
        y = np.max(surfaces, axis=0)
        points = [point(a, b) for a, b in zip(x, y, strict=True) if np.isfinite(b)]
        if len(points) > 1:
            dr.line(points, fill=ink, width=3)
    dr.line((cx, 75, cx, height - 58), fill=PALE, width=1)
    for h, tint in ((plate_radius + gap, AMBER), (plate_radius, ink)):
        x0, y0 = point(0, h)
        dr.line((x0 - 24, y0, x0 + 24, y0), fill=tint, width=4)
    dr.rounded_rectangle((20, 16, 200, 64), 10, fill=INK)
    text(dr, (38, 39), "篮球表面", 26, AMBER)
    dr.rounded_rectangle((20, height - 68, 236, height - 16), 10, fill=INK)
    text(dr, (38, height - 42), "腕板保护胶囊", 25, ink)
    dr.rounded_rectangle((675, height - 67, 880, height - 16), 9, fill=INK)
    x0, y0 = 702, height - 41
    x1 = x0 + round(2 * scale)
    dr.line((x0, y0, x1, y0), fill=PALE, width=3)
    for a in [x0, x1]:
        dr.line((a, y0 - 8, a, y0 + 8), fill=PALE, width=2)
    text(dr, (803, y0), "2 mm", 22, PALE)
    return img


class WristPair:
    def __init__(self, view, clip):
        self.view = view
        self.clip = clip
        self.spot = SPOTS[5]
        poses = np.array([[place(q, self.spot) for q in row] for row in clip.poses])
        self.record = Recording(
            dict(form="adaptive", court="original"), [], poses, np.empty(0)
        )
        m = view.model
        self.plate = m.geom(contact_name(clip.side, "plate_guard")).id
        self.material = m.geom_matid[m.geom("ball").id]
        for side in SIDES:
            validate_hand(m, side)
            wrist = m.body(f"{side}_wrist_yaw_link").id
            mesh = (m.geom_bodyid == wrist) & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)
            if not mesh.any():
                raise ValueError("Missing rubber hand mesh")
            m.geom_group[mesh] = 4
            for key in GEOMETRY:
                i = m.geom(contact_name(side, key)).id
                m.geom_group[i] = 5
                alpha = 0.13 if key in HOUSING or key in PALM else 0.44
                m.geom_rgba[i] = (0.20, 0.38, 0.54, alpha)
        self.centres = np.empty((*poses.shape[:2], 3))
        self.spines = np.empty((*poses.shape[:2], 2, 2))
        self.radius = m.geom_size[self.plate, 0]
        for j, t in np.ndindex(poses.shape[:2]):
            data = view.data
            data.qpos[:] = poses[j, t]
            mj.mj_forward(m, data)
            ball = poses[j, t, 36:39]
            q = nearest_cap(m, data, self.plate, ball)
            length = np.linalg.norm(ball - q)
            gap = (length - self.radius - view.ball_radius) * 1000
            if abs(gap - clip.gap[j, t]) > 1e-6:
                raise ValueError(
                    "The rendered wrist plate or ball differs from the simulated surface"
                )
            normal = (ball - q) / length
            self.centres[j, t] = q + self.radius * normal
            axis = data.geom_xmat[self.plate].reshape(3, 3)[:, 2]
            a = axis - (axis @ normal) * normal
            if np.linalg.norm(a) < 1e-9:
                raise ValueError("Degenerate wrist section")
            basis = np.stack((a / np.linalg.norm(a), normal), axis=1)
            ends = (
                data.geom_xpos[self.plate]
                + np.outer([-1, 1], axis) * m.geom_size[self.plate, 1]
            )
            self.spines[j, t] = 1000 * (ends - q) @ basis

    def show(self, j, t, mode):
        view = self.view
        m = view.model
        if mode == 2:
            return section(
                self.spines[j, t],
                1000 * view.ball_radius,
                1000 * self.radius,
                self.clip.gap[j, t],
            )
        loaded = self.clip.normal[j, t] > 1e-6
        view.options.geomgroup[4:6] = [mode == 0, mode == 1]
        m.mat_rgba[self.material, 3] = 0.31 if mode else 1.0
        m.geom_rgba[self.plate] = (
            (1.0, 0.28, 0.09, 1.0) if loaded else (0.33, 0.95, 0.86, 1.0)
        )
        left = self.clip.side == "left"
        aim = self.centres[:, t].mean(axis=0)
        aim[2] += 0.023 if not mode else 0.009
        angle = (251 if left else 99) if mode else (231 if left else 68)
        camera = (
            self.spot.angle + angle,
            -8,
            0.207 if mode else 0.453,
            aim,
        )
        image = Image.fromarray(view.frame(self.record, t, [j], camera=camera))
        draw = ImageDraw.Draw(image)
        x, y = view.project(self.centres[j, t])
        tint = HOT if loaded else PALE
        if not 26 < x < PHOTO[0] - 26 or not 26 < y < PHOTO[1] - 26:
            raise ValueError("Guard projection outside wrist detail")
        for radius, color, width in ((26, INK, 6), (26, tint, 3)):
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                outline=color,
                width=width,
            )
        return image

    def frame(self, mode, t, labels, *, freeze_label=None):
        image = Image.new("RGB", SIZE, INK)
        dr = ImageDraw.Draw(image)
        clip = self.clip
        hand = "左腕" if clip.side == "left" else "右腕"
        text(dr, (40, 47), f"{hand}与篮球", 40, PALE)
        text(dr, (335, 47), VIEWS[mode], 32, MINT)
        text(
            dr,
            (763, 47),
            f"球半径 {1000 * clip.radius:.1f} mm    驱动延迟 {clip.delay * TICK_MS} ms",
            26,
            SOFT,
        )
        if freeze_label is None:
            freeze_label = "定格" if t == clip.focus else "慢放"
        text(dr, (1604, 47), freeze_label, 25, AMBER)
        text(dr, (1880, 47), f"{clip.time_ms(t):g} ms", 36, PALE, anchor="rm")
        dr.line((40, 90, 1880, 90), fill=SLATE, width=2)
        for j, x in enumerate((40, 980)):
            text(dr, (x, 133), labels[j], 30, PALE if not j else MINT)
            weak = clip.tips[j, t].min()
            text(
                dr,
                (x + 900, 133),
                f"六指中最低受力   {weak:.2f} N",
                24,
                SOFT,
                anchor="rm",
            )
            image.paste(self.show(j, t, mode), (x, 170))
            gap = clip.gap[j, t]
            load = clip.normal[j, t]
            text(dr, (x + 4, 703), "腕板间隙", 25, SOFT)
            text(dr, (x + 151, 703), f"{gap:+.3f} mm", 32, HOT if gap < 0 else BLUE)
            text(dr, (x + 507, 703), "腕板受力", 25, SOFT)
            text(
                dr,
                (x + 894, 703),
                f"{load:.3f} N",
                33,
                HOT if load > 1e-6 else MINT,
                anchor="rm",
            )
            graph(dr, x, clip, j, t)
        dr.line((40, 982, 1880, 982), fill=SLATE, width=2)
        text(
            dr,
            (40, 1029),
            (
                "白圈标记腕板与球的最近位置，可能被手模遮挡。红圈表示腕板承力。",
                "半透明球显示腕壳保护体。腕板呈青色，承力时变红。其他碰撞体显示为灰蓝色。",
                "沿腕板胶囊轴线和球心剖开。负间隙表示几何重叠，是否承力请看法向力。",
            )[mode],
            23,
            SOFT,
        )
        text(
            dr,
            (1880, 1029),
            clip.caption
            or (
                f"开发组 {clip.profile}   /   物理步长 {TICK_MS / clip.factor:g} ms   /   同一含噪读数"
                if clip.factor > 1
                else "托球训练开发组   /   相同的含噪读数"
            ),
            23,
            SOFT,
            anchor="rm",
        )
        return image


def graph(draw, left, clip, j, t):
    x0 = left + 126
    right = left + 890
    xx = np.linspace(x0, right, clip.gap.shape[1])
    for y, values, scale, caption, tint in (
        (813, clip.gap, max(1.0, clip.gap.max()), "间隙", BLUE),
        (925, clip.normal, max(0.5, clip.normal.max()), "受力", HOT),
    ):
        text(draw, (left + 6, y - 29), caption, 24, tint)
        draw.line((x0, y, right, y), fill=SLATE, width=2)
        h = 66 / scale
        for i in (1 - j, j):
            points = list(zip(xx, y - h * values[i], strict=True))
            draw.line(
                points, fill=tint if i == j else "#435568", width=3 if i == j else 2
            )
        a, b = xx[t], y - h * values[j, t]
        draw.line((a, y - 70, a, y + 6), fill=SOFT, width=2)
        draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=tint)
    for step in [0, len(xx) - 1]:
        text(
            draw,
            (xx[step], 952),
            f"{clip.time_ms(step):g} ms",
            19,
            SOFT,
            anchor="lm" if not step else "rm",
        )
    text(
        draw,
        ((x0 + right) / 2, 952),
        "灰线为另一侧画面中的同一腕板",
        19,
        SOFT,
        anchor="mm",
    )


def render(
    source,
    previous,
    current,
    output,
    *,
    g1=None,
    preview=False,
    refined=False,
    rise=False,
):
    if refined and rise:
        raise ValueError("Choose one wrist comparison")
    compare_pair = compare_rise if rise else compare_clocks if refined else compare
    report, traces = compare_pair(source, previous, current)
    output.mkdir(parents=True, exist_ok=False)
    chapters = list(schedule(traces))
    labels = report["labels"]

    def frames():
        for row, clip in enumerate(traces):
            with closing(
                View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    inscribed=True,
                    ball_radius=clip.radius,
                    middle_capsule=rise,
                )
            ) as view:
                pair = WristPair(view, clip)
                for chapter in chapters:
                    if chapter["case"] != row:
                        continue
                    mode = chapter["mode"]
                    if preview:
                        for i in {chapter["first"], clip.focus, chapter["last"] - 1}:
                            pair.frame(mode, i, labels).save(
                                output / f"{row}-{mode}-{i}.jpg", quality=95
                            )
                        continue
                    for i in range(chapter["first"], chapter["last"]):
                        image = pair.frame(mode, i, labels)
                        focus = i == clip.focus
                        if focus and row == 1 and mode == 1:
                            image.save(output / "poster.jpg", quality=95)
                        for _ in range(1 + chapter["freeze"] * focus):
                            yield image

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    files = [
        p if refined else p / ("lift.npz" if rise else "support.npz")
        for p in (previous, current)
    ]
    if list(map(file_sha256, files)) != report["policies"]:
        raise ValueError("The support calibrations changed during rendering")
    write_json(
        output / "run.json",
        dict(
            report,
            kind=report["kind"] + "-film",
            fps=FPS,
            frames=chapters[-1]["end_frame"],
            chapters=chapters,
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "current", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--refined",
        action="store_true",
        help="Compare lift.npz files on fine-clock wrist incidents",
    )
    parser.add_argument(
        "--rise", action="store_true", help="Compare paired trials and a rise update"
    )
    render(**vars(parser.parse_args()))
