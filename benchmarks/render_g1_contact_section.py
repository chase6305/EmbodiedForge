"""Track the two supporting fingertips on a verified arena replay.

The moving plane contains the ball centre and the entire fingertip axis.
For a sphere, the wrist's longitudinal direction orients the section.
The signed gap on the normal comes from two independent mesh rays. The
outlines intersect actual G1 triangles. No fingertip offsets or nonuniform
image scales are applied. Force values use the physical tip patch alone.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from PIL import Image, ImageDraw
from render_g1_contact_shapes import measurements
from render_g1_fingertip_fit import DIGITS, plane_segments
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.hand_geometry import (
    TIPS,
    contact_name,
    nearest_cap,
    validate_hand,
)
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

WIDTH, HEIGHT, FPS = 1920, 1080, 50
VIDEO = (1072, 708)
PLOT = (728, 251)
BLUE = "#78baff"
COLORS = MINT, "#e2baff"
R = 1000 * BALL_RADIUS


@dataclass(frozen=True)
class Phase:
    title: str
    side: int
    fingers: tuple
    first: int
    focus: int
    last: int
    azimuth: int
    elevation: int
    distance: float


@dataclass(frozen=True)
class Section:
    gap: float
    collider_gap: float
    radius: float
    segments: np.ndarray
    point: np.ndarray
    ball_radius_mm: float = R
    centerline_mm: np.ndarray | None = None
    axes: np.ndarray | None = None

    def sphere_cut(self, center, radius_mm):
        """Actual intersection with a reference sphere off the capsule axis."""
        x, y, offset = (np.asarray(center) - self.point) @ self.axes * 1000
        squared = radius_mm**2 - offset**2
        if squared <= 0:
            raise ValueError("Sphere does not cross the section plane")
        return x, y, np.sqrt(squared)


def section(model, data, hand, patch, *, ball_radius=BALL_RADIUS, housing=False):
    """Find the two surfaces along the contact normal, in millimetres."""
    if model.geom_bodyid[patch] != hand.body or not any(
        model.geom(patch).name == contact_name(side, tip)
        for side in SIDES
        for tip in (("plate_guard",) if housing else TIPS)
    ):
        raise ValueError(
            "Expected a spherical or capsule fingertip or the wrist plate on this hand"
        )
    if housing:
        expected = model.body(hand.body).name
        if model.geom_dataid[hand.geom] != model.mesh(expected).id:
            raise ValueError("The plate must be paired with the visible wrist shell")
    ball = data.geom_xpos[model.geom("ball").id]
    center = nearest_cap(model, data, patch, ball)
    radius = float(model.geom_size[patch, 0])
    length = float(np.linalg.norm(ball - center))
    normal = (ball - center) / length
    point = center + radius * normal
    if housing:
        # A hollow casing has both an inner and an outer wall. Only the
        # outer wall facing the ball corresponds to the visible surface.
        hit = mj.mj_rayMesh(model, data, hand.geom, ball, -normal)
        if hit < 0:
            raise ValueError("Plate normal missed the visible wrist housing")
        gap = 1000 * (hit - ball_radius)
    else:
        gap = radial_gap(model, data, hand.geom, patch, ball, ball_radius=ball_radius)
    collider = 1000 * (length - radius - ball_radius)
    half = model.geom_size[patch, 1]
    axis = data.xmat[hand.body].reshape(3, 3)[:, 0]
    spine = None
    if half:
        # In a longitudinal cut the exact capsule outline is a stadium.
        axis = data.geom_xmat[patch].reshape(3, 3)[:, 2]
        spine = data.geom_xpos[patch] + np.array([-half, half])[:, None] * axis
        if np.linalg.norm(np.cross(normal, axis)) < 1e-5:
            axis = data.xmat[hand.body].reshape(3, 3)[:, 0]
    tangent = axis - normal * (normal @ axis)
    if np.linalg.norm(tangent) < 1e-5:
        raise ValueError("Degenerate fingertip cross section")
    tangent /= np.linalg.norm(tangent)
    rotation = data.geom_xmat[hand.geom].reshape(3, 3)
    frame = np.stack((tangent, normal, np.cross(tangent, normal)), axis=1)
    axes = rotation.T @ frame
    lines = plane_segments(hand.triangles, hand.local(data, point), axes)
    # The geometry drawn under the centre marker must reproduce the mesh ray.
    hit = lines[(lines[:, 0, 0] > 0) != (lines[:, 1, 0] > 0)]
    a, b = hit[:, 0], hit[:, 1]
    heights = a[:, 1] - a[:, 0] * (b[:, 1] - a[:, 1]) / (b[:, 0] - a[:, 0])
    if not np.any(np.abs(heights - (collider - gap)) < 1e-5):
        raise ValueError("Mesh ray and section plane disagree")
    if spine is not None:
        spine = 1000 * (spine - point) @ np.stack((tangent, normal), axis=1)
    return Section(
        float(gap),
        collider,
        radius * 1000,
        lines,
        point,
        ball_radius * 1000,
        spine,
        frame,
    )


def capsule_outline_mm(centerline, radius):
    a, b = centerline
    direction = b - a
    angle = np.arctan2(direction[1], direction[0])
    theta = angle + np.linspace(-np.pi / 2, np.pi / 2, 129)
    ring = radius * np.column_stack((np.cos(theta), np.sin(theta)))
    return np.concatenate((a - ring, b + ring))


def phases(clip, spot):
    """Times are in 2 ms control ticks and include physical separation."""
    shots = clip.shots[spot]["hands"]
    left, right = [round(shots[s]["last_load_s"] / DT) for s in SIDES]
    if not (236 <= left <= 248 and 260 <= right <= 270):
        raise ValueError("Expected a late guide release and a free flight")
    yield Phase("接球", 1, ("middle", "ring"), 0, 15, 60, 97, -8, 0.51)
    yield Phase("托球上举", 0, ("middle", "ring"), 61, 114, 143, 238, -14, 0.54)
    yield Phase(
        "辅助手撤开",
        0,
        ("ring", "little"),
        left - 23,
        left - 7,
        left + 2,
        247,
        -2,
        0.43,
    )
    yield Phase("双指推球", 1, ("index", "middle"), 225, 240, right + 2, 40, -8, 0.43)


def outline(sample, scale, focus, *, size=PLOT, sphere_color=None, sphere=None):
    """Equal horizontal and vertical scales. Align the origin to the collider."""
    if sphere_color is not None and sphere is None:
        raise ValueError("The old sphere requires an actual section")
    if (
        not np.isfinite([scale, focus, sample.ball_radius_mm]).all()
        or scale <= 0
        or sample.ball_radius_mm <= 0
    ):
        raise ValueError("Expected a positive finite scale and ball radius")
    w, h = size
    ss = 3
    image = Image.new("RGB", (w * ss, h * ss), "#102536")
    draw = ImageDraw.Draw(image, "RGBA")

    def pixel(x, y):
        return round(ss * (w / 2 + scale * x)), round(
            ss * (h / 2 + scale * (focus - y))
        )

    for k in range(-12, 13):
        draw.line((pixel(k, -12), pixel(k, 12)), fill="#1a3345", width=ss)
        draw.line((pixel(-12, k), pixel(12, k)), fill="#1a3345", width=ss)
    cx = w / 2
    r_ball = sample.ball_radius_mm
    center = sample.collider_gap + r_ball
    if cx >= r_ball * scale or focus + h / (2 * scale) >= center:
        # A wide view can include the sides or upper half of the ball.
        draw.ellipse(
            (pixel(-r_ball, center + r_ball), pixel(r_ball, center - r_ball)),
            fill=(207, 96, 29, 124),
            outline=AMBER,
            width=ss * 3,
        )
    else:
        x = (np.arange(0, w + 1, 4) - cx) / scale
        y = center - np.sqrt(r_ball * r_ball - x * x)
        edge = [pixel(i, j) for i, j in zip(x, y, strict=True)]
        draw.polygon([(0, 0), (w * ss, 0), *reversed(edge)], fill=(207, 96, 29, 124))
        draw.line(edge, fill=AMBER, width=ss * 3)
    r = sample.radius
    if sample.centerline_mm is None:
        draw.ellipse(
            (pixel(-r, 0), pixel(r, -2 * r)),
            fill=(64, 151, 204, 116),
            outline=BLUE,
            width=ss * 3,
        )
    else:
        edge = [pixel(*p) for p in capsule_outline_mm(sample.centerline_mm, r)]
        draw.polygon(edge, fill=(64, 151, 204, 116))
        draw.line([*edge, edge[0]], fill=BLUE, width=ss * 3, joint="curve")
    if sphere_color is not None:
        a, b, old_radius = sphere
        ring = (
            pixel(a - old_radius, b + old_radius),
            pixel(a + old_radius, b - old_radius),
        )
        for angle in range(0, 360, 3):
            draw.arc(ring, angle, angle + 1.6, fill=sphere_color, width=ss * 2)
    for a, b in sample.segments:
        draw.line((pixel(*a), pixel(*b)), fill=PALE, width=ss * 3)
    # Measure the radial gap from the white mesh to the orange ball.
    high = sample.collider_gap
    low = high - sample.gap
    for k in range(0, h, 12):
        draw.line(
            (round(ss * cx), k * ss, round(ss * cx), (k + 5) * ss),
            fill="#d4e6ed",
            width=ss,
        )
    draw.line((pixel(0, low), pixel(0, high)), fill=MINT, width=ss * 3)
    for k in [low, high]:
        draw.line(
            (pixel(-11 / scale, k), pixel(11 / scale, k)), fill=MINT, width=ss * 3
        )
    draw.rectangle((0, (h - 40) * ss, (97 + scale) * ss, h * ss), fill=(7, 19, 31, 217))
    draw.line(
        (18 * ss, (h - 21) * ss, round((18 + scale) * ss), (h - 21) * ss),
        fill=PALE,
        width=ss * 3,
    )
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    text(ImageDraw.Draw(image), (28 + scale, h - 21), "1 mm", 18, PALE, "mono")
    return image


def trace(draw, phase, ticks, loads, k):
    # The horizontal span is the full phase, with the played samples in colour.
    x0, x1, y0, y1 = 116, 1106, 1031, 879
    x = np.linspace(x0, x1, len(ticks))
    top = max(10, int(np.ceil(loads.max() / 5)) * 5)
    y = y0 - loads * ((y0 - y1) / top)
    for v in [0, top / 2, top]:
        ofs = y0 - (y0 - y1) * v / top
        text(draw, (92, ofs), f"{v:g}", 20, SOFT, "mono", "rm")
        draw.line((x0, ofs, x1, ofs), fill=SLATE, width=2)
    draw.line((x[k], y1, x[k], y0), fill=SOFT, width=2)
    for i, col in enumerate(COLORS):
        line = list(zip(x, y[:, i], strict=True))
        draw.line(line, fill=("#21675d", "#67587f")[i], width=3)
        draw.line(line[: k + 1], fill=col, width=4)
        u, v = line[k]
        draw.ellipse((u - 6, v - 6, u + 6, v + 6), fill=col, outline=INK, width=2)
    text(draw, (42, 839), "指尖法向力   /   N", 23, PALE)
    for i, col in enumerate(COLORS):
        text(draw, (425 + i * 117, 840), DIGITS[phase.fingers[i]], 23, col)
    text(
        draw,
        (1106, 839),
        f"{2 * ticks[0]} – {2 * ticks[-1]} ms",
        22,
        SOFT,
        "mono",
        "rm",
    )


class Film:
    def __init__(self, view, clip, root, spot):
        self.view, self.clip, self.spot = view, clip, spot
        self.model, self.data = view.model, view.data
        self.hands = [Surface(self.model, side) for side in SIDES]
        self.contacts = measurements(root, clip, spot)[1]
        self.shot = SPOTS[spot]
        for side in SIDES:
            validate_hand(self.model, side)

    def scan(self, phase):
        self.phase = phase
        side = SIDES[phase.side]
        names = [contact_name(side, part) for part in phase.fingers]
        ids = [self.model.geom(n).id for n in names]
        self.ticks = list(range(phase.first, phase.last + 1))
        self.loads = np.array(
            [[self.contacts.get(t, {}).get(n, 0.0) for n in names] for t in self.ticks]
        )
        self.sections = []
        samples = []
        for k, t in enumerate(self.ticks):
            self.data.qpos[:] = self.clip.states[self.spot, t, : self.model.nq]
            mj.mj_fwdPosition(self.model, self.data)
            pair = [
                section(self.model, self.data, self.hands[phase.side], p) for p in ids
            ]
            self.sections.append(pair)
            for j, s in enumerate(pair):
                f = float(self.loads[k, j])
                if f > 0 and s.collider_gap >= 0:
                    raise ValueError(
                        "Positive tip load at a separated collision surface"
                    )
                samples.append(
                    dict(
                        tick=t,
                        side=side,
                        tip=phase.fingers[j],
                        normal_n=f,
                        mesh_mm=s.gap,
                        collider_mm=s.collider_gap,
                    )
                )
        return samples

    def frame(self, tick, *, hold=False):
        phase = self.phase
        k = tick - phase.first
        pair = self.sections[k]
        center = (pair[0].point + pair[1].point) / 2
        center[2] -= 0.024
        camera = (
            self.shot.angle + phase.azimuth,
            phase.elevation,
            phase.distance,
            center,
        )
        photo = self.view.frame(self.clip, tick, [self.spot], camera=camera)
        image = Image.new("RGB", (WIDTH, HEIGHT), INK)
        image.paste(Image.fromarray(photo), (40, 95))
        draw = ImageDraw.Draw(image)
        text(draw, (40, 48), "指尖接触剖面", 37)
        text(draw, (320, 50), "G1   /   " + self.shot.name.upper(), 23, SOFT, "mono")
        text(
            draw,
            (950, 48),
            ("左手" if not phase.side else "右手") + "   ·   " + phase.title,
            32,
            PALE,
            anchor="mm",
        )
        text(draw, (1632, 49), "定格" if hold else "0.1× 慢放", 23, SOFT, anchor="rm")
        text(draw, (1880, 49), f"{2 * tick:04d} ms", 36, MINT, "mono", "rm")
        high = max(1.25, *[s.collider_gap for s in pair])
        low = min(-1.25, *[s.collider_gap for s in pair])
        scale = min(72.0, (PLOT[1] - 46) / (high - low))
        for i, (s, color) in enumerate(zip(pair, COLORS, strict=True)):
            a, b = self.view.project(s.point)
            a += 40
            b += 95
            draw.ellipse((a - 16, b - 16, a + 16, b + 16), outline=INK, width=6)
            draw.ellipse((a - 14, b - 14, a + 14, b + 14), outline=color, width=4)
            y = 95 + 368 * i
            text(draw, (1152, y + 25), DIGITS[phase.fingers[i]], 30, color)
            text(draw, (1273, y + 25), f"{self.loads[k, i]:.2f} N", 27, PALE, "mono")
            text(
                draw,
                (1880, y + 25),
                "法线间隙   " + f"{s.gap:+.3f} mm",
                24,
                PALE,
                anchor="rm",
            )
            image.paste(outline(s, scale, (high + low) / 2), (1152, y + 60))
        trace(draw, phase, self.ticks, self.loads, k)
        draw.line((1152, 806, 1880, 806), fill=SLATE, width=2)
        for j, (label, c) in enumerate(
            zip(
                ("篮球表面", "可见手模", "指尖碰撞体"), (AMBER, PALE, BLUE), strict=True
            )
        ):
            x = 1152 + 240 * j
            draw.line((x, 855, x + 41, 855), fill=c, width=5)
            text(draw, (x + 57, 855), label, 24, c)
        text(draw, (1152, 919), "圆环标出指尖碰撞体上最靠近球心的点。", 23, SOFT)
        text(draw, (1152, 964), "沿指尖接触法线测量手模与篮球的间隙。", 23, SOFT)
        text(draw, (1152, 1009), "正值表示分离，负值表示表面重叠。", 23, SOFT)
        return image


def render(root, output, *, spot=5, g1=None, preview=False):
    clip = load_recording(root / "arena")
    if (
        not clip.inscribed
        or not clip.free_start
        or clip.run["policy_sha256"] != file_sha256(root / "deploy/policy.onnx")
    ):
        raise ValueError("Expected an inscribed, free-start recording of this policy")
    output.mkdir(parents=True, exist_ok=False)
    samples, chapters = [], []
    count = 0
    with closing(
        View(
            g1,
            *VIDEO,
            form="adaptive",
            broadcast=True,
            inscribed=True,
            middle_capsule=clip.middle_capsule,
            distal_capsules=clip.distal_capsules,
        )
    ) as view:
        film = Film(view, clip, root, spot)

        def frames():
            nonlocal count
            for phase in phases(clip, spot):
                samples.extend(film.scan(phase))
                opening = 55 if phase.first == 0 else 0
                chapters.append(
                    dict(
                        **vars(phase),
                        start_frame=count,
                        focus_frame=count + opening + phase.focus - phase.first,
                        last_frame=count + opening + 77 + phase.last - phase.first,
                    )
                )
                if preview:
                    for t in (phase.first, phase.focus, phase.last):
                        film.frame(t, hold=True).save(output / f"{t}.jpg", quality=95)
                    continue
                if opening:
                    still = film.frame(phase.first, hold=True)
                    for _ in range(opening):
                        yield still
                        count += 1
                for tick in film.ticks:
                    yield film.frame(tick)
                    count += 1
                    if tick in (phase.focus, phase.last):
                        still = film.frame(tick, hold=True)
                        if phase.title == "双指推球" and tick == phase.focus:
                            still.save(output / "poster.jpg", quality=95)
                        for _ in range(77 if tick == phase.focus else 23):
                            yield still
                            count += 1

        if preview:
            list(frames())
        else:
            encode_frames(
                output, FPS, shutil.which("ffmpeg"), frames(), (WIDTH, HEIGHT)
            )
    write_json(output / "samples.json", samples)
    write_json(
        output / "run.json",
        dict(
            kind="g1-radial-contact-sections",
            spot=SPOTS[spot].name,
            policy_sha256=clip.run["policy_sha256"],
            court_sha256=clip.run["court_sha256"],
            points_sha256=file_sha256(root / "points/points.csv"),
            recording_sha256=clip.run["recordings"]["policy"]["sha256"],
            samples_sha256=file_sha256(output / "samples.json"),
            frames=count,
            dt=DT,
            fps=FPS,
            chapters=chapters,
            video_sha256=file_sha256(output / "replay.mp4") if count else None,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--spot", type=int, choices=range(len(SPOTS)), default=5)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
