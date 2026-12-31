"""Show measured hand and ball cross sections from the same randomized trial.

The planes pass through the ball centre, the nearest point on the rubber
mesh and the active fingertip sphere centre from the corresponding trial. Replay
the original policy and the calibrated actor on their respective courts.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import LoadedMesh, Surface
from audit_g1_patches import radial_gap
from evaluate_g1_drive_transfer import stance_check, verified_pairs
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SOFT, text
from render_g1_support import recording
from trimesh.triangles import closest_point

from embodiedforge.basketball.hand_geometry import PATCHES, TIPS, contact_name
from embodiedforge.basketball.motion import STEPS, Spot
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES, build_scene
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H, FPS = 1920, 1080, 50
WIDTH, HEIGHT = 904, 508
LEFT = (38, 978)
BLUE = "#76bdff"
DIGITS = dict(index="食指", middle="中指", ring="无名指", little="小指", thumb="拇指")
R = 1000 * BALL_RADIUS


def local_patch(triangles, ball, tip, *, radius_mm=5.0):
    """Keep all faces intersecting a 5 mm sphere about this contact normal.

    A neighbour finger can be closer to the ball. The nearest point of the
    candidate triangles must itself be inside the search volume. This makes
    its distance exact on the local surface, including straddling triangles.
    """
    center = ball + (tip - ball) * (BALL_RADIUS / np.linalg.norm(tip - ball))
    near = closest_point(triangles, np.broadcast_to(center, (len(triangles), 3)))
    region = triangles[np.linalg.norm(near - center, axis=1) <= radius_mm / 1000]
    if not len(region):
        raise ValueError("No visual triangles near the selected contact")
    points = closest_point(region, np.broadcast_to(ball, (len(region), 3)))
    witness = points[np.linalg.norm(points - ball, axis=1).argmin()]
    if np.linalg.norm(witness - center) > radius_mm / 1000:
        raise ValueError("Local closest point is outside the contact region")
    return region


def section(triangles, ball, tip):
    """Intersect a plane through the three centres with the original triangles."""
    candidates = closest_point(triangles, np.broadcast_to(ball, (len(triangles), 3)))
    origin = candidates[np.linalg.norm(candidates - ball, axis=1).argmin()]
    up = ball - origin
    radius = np.linalg.norm(up)
    up = up / radius
    delta = tip - origin
    right = delta - up * (delta @ up)
    size = np.linalg.norm(right)
    if size <= 1e-10:
        axis = np.eye(3)[np.abs(up).argmin()]
        right = np.cross(axis, up)
        size = np.linalg.norm(right)
    right /= size
    axes = np.stack((right, up, np.cross(right, up)), axis=-1)
    center = delta @ axes * 1000
    hits = plane_segments(triangles, origin, axes)
    return float(1000 * radius - R), center[:2], hits


def plane_segments(triangles, origin, axes):
    """Intersect the mesh with local z=0 and return line segments in mm."""
    loc = (triangles - origin) @ axes * 1000
    # Treat zero as inside. Triangles with mixed signs have two crossed
    # edges, including a zero-length segment at an isolated contact vertex.
    positive = loc[:, :, 2] > 0
    i, a = np.nonzero(positive ^ np.roll(positive, -1, axis=1))
    f = loc[i, a]
    g = loc[i, (a + 1) % 3]
    t = f[:, 2] / (f[:, 2] - g[:, 2])
    return (f + (g - f) * t[:, None])[:, :2].reshape(-1, 2, 2)


def cross_section(gap, center, mesh, radius):
    """True millimetre scale on both axes, with no gap exaggeration."""
    w, h, ss = WIDTH, 236, 3
    scale = 425
    image = Image.new("RGB", (w * ss, h * ss), "#102536")
    draw = ImageDraw.Draw(image, "RGBA")

    def pixel(x, y):
        return (round(ss * (w / 2 + scale * x)), round(ss * (h / 2 - scale * y)))

    x = np.arange(w * ss) / (scale * ss) - w / (2 * scale)
    y = gap + R - np.sqrt(R * R - x * x)
    line = [pixel(a, b) for a, b in zip(x, y, strict=True)]
    draw.polygon([(0, 0), (w * ss, 0), *reversed(line)], fill=(204, 94, 34, 103))
    draw.line(line, fill=AMBER, width=ss * 3)
    cx, cy = center
    draw.ellipse(
        [pixel(cx - radius, cy + radius), pixel(cx + radius, cy - radius)],
        fill=(64, 145, 192, 57),
        outline=BLUE,
        width=ss * 3,
    )
    for a, b in mesh:
        draw.line([pixel(*a), pixel(*b)], fill=PALE, width=ss * 3)
    draw.line([pixel(0, 0), pixel(0, gap)], fill=MINT, width=ss * 2)
    for k in [0, gap]:
        draw.line([pixel(-0.019, k), pixel(0.019, k)], fill=MINT, width=ss * 3)
    draw.line(
        [
            (24 * ss, 31 * ss),
            (round((24 + 0.2 * scale) * ss), 31 * ss),
        ],
        fill=PALE,
        width=3 * ss,
    )
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(image, "RGBA")
    text(d, (124, 31), "0.20 mm", 18, PALE, "mono")
    text(d, (w - 23, 31), f"{gap:+.3f} mm", 25, PALE, "mono", "rm")
    return image


class Shot:
    def __init__(
        self, model, mesh, visual, record, side, event, part, spot, *, local=False
    ):
        self.local = local
        self.take = recording(record)
        self.index = SIDES.index(side)
        self.part = part
        self.spot = spot
        self.event = event
        self.force = record.hand_patch_loads_n[:, self.index, list(PATCHES).index(part)]
        self.load = record.hand_loads_n[:, self.index]
        finger = model.geom(contact_name(side, part))
        self.radius = float(finger.size[0] * 1000)
        data = mj.MjData(model)
        self.xyz = []
        for k in range(STEPS):
            data.qpos[:] = record.states[k, : model.nq]
            mj.mj_fwdPosition(model, data)
            self.xyz.append(data.geom_xpos[finger.id].copy())
        self.xyz = np.stack(self.xyz)
        # Mesh coordinates from the visual asset, contact sizes and load
        # from the respective physical world. No hand-surface offset.
        data = mj.MjData(visual)
        data.qpos[:] = record.states[event, : visual.nq]
        mj.mj_fwdPosition(visual, data)
        center = mesh.local(data, data.geom_xpos[visual.geom("ball").id])
        tip = mesh.local(data, self.xyz[event])
        triangles = (
            local_patch(mesh.triangles, center, tip) if local else mesh.triangles
        )
        gap, xy, lines = section(triangles, center, tip)
        check = float(mesh.distance(center[None])[0] * 1000 - R)
        if local:
            if gap < check - 1e-6:
                raise ValueError("Local gap below whole-hand minimum")
            if abs(gap) > 0.25:
                raise ValueError("Outside the magnified section window")
        elif abs(gap - check) > 1e-6:
            raise ValueError("Closest triangle differs from the signed distance audit")
        self.gap = gap
        self.panel = cross_section(gap, xy, lines, self.radius)
        self.data = {
            **(
                dict(
                    whole_hand_gap_mm=check,
                    neighbourhood_mm=5.0,
                    radial_gap_mm=radial_gap(
                        visual,
                        data,
                        mesh.geom,
                        visual.geom(contact_name(side, part)).id,
                        data.geom_xpos[visual.geom("ball").id],
                    ),
                )
                if local
                else {}
            ),
            "force_n": float(self.force[event]),
            "hand_n": float(self.load[event]),
            "signed_gap_mm": gap,
            "radius_mm": self.radius,
            "collision_gap_mm": float(
                1000 * np.linalg.norm(tip - center) - R - self.radius
            ),
            "radial_cm": record.metrics["radial_cm"],
            "valid_swish": bool(
                record.metrics["motion_valid"] and record.metrics["swish"]
            ),
        }

    def camera(self, k, close):
        angle = self.spot.angle
        if close:
            ball = self.take.states[0, k, 36:39]
            target = 0.76 * self.xyz[k] + 0.24 * ball
            return (angle + (233 if self.index == 0 else 38), -7, 0.53, target)
        return (90 + 0.65 * angle, -8, 6.55, [*(self.spot.origin * 0.50), 1.92])


def chart(draw, shot, x, k, start, stop, maximum):
    top, floor = 767, 949
    width = WIDTH - 95
    a, b = x + 58, x + 58 + width

    def point(i, force):
        return (
            round(a + width * (i - start) / (stop - start)),
            round(floor - (floor - top) * force / maximum),
        )

    for n in (0, 0.5, 1):
        _, y = point(start, maximum * n)
        draw.line((a, y, b, y), fill="#294355", width=2)
        text(draw, (a - 11, y), f"{maximum * n:.0f}", 19, SOFT, "mono", "rm")
    for i in (start, shot.event, stop):
        t, _ = point(i, 0)
        text(draw, (t, floor + 30), f"{i * 2}", 19, SOFT, "mono", "mm")
    for curve, color in ((shot.load, SOFT), (shot.force, MINT)):
        pts = [point(i, curve[i]) for i in range(start, stop + 1)]
        draw.line(pts, fill=color, width=4, joint="curve")
        if start <= k <= stop:
            u, v = point(k, curve[k])
            draw.line((u, top, u, floor), fill=PALE, width=2)
            draw.ellipse((u - 7, v - 7, u + 7, v + 7), fill=color, outline=INK, width=2)


class Comparison:
    def __init__(self, spot, samples, i, side, part, event):
        self.spot, self.samples, self.i = spot, samples, i
        self.side, self.part, self.event = side, part, event
        self.local = samples[0].local
        self.label = ("左手" if side == "left" else "右手") + DIGITS[part]
        self.start, self.stop = max(0, event - 65), min(STEPS - 1, event + 25)
        peak = max(s.load[self.start : self.stop + 1].max() for s in samples)
        self.peak = 10 * np.ceil(peak / 10)

    def frame(self, view, k, *, hold=False, close=True):
        canvas = Image.new("RGB", (W, H), INK)
        draw = ImageDraw.Draw(canvas, "RGBA")
        text(draw, (38, 58), "逐指看接触" if self.local else "指尖与球面", 43)
        text(
            draw,
            (347, 60),
            f"{self.label}   /   样本 {self.i:04}   /   {self.spot.distance:.2f} m",
            28,
            SOFT,
        )
        rate = "截面定格" if hold else ("0.1×" if close else "1×")
        text(draw, (1882, 58), f"{2 * k:04} ms     {rate}", 32, MINT, anchor="rm")
        for j, shot in enumerate(self.samples):
            x = LEFT[j]
            ink = [AMBER, MINT][j]
            titles = (
                ["旧版 · 托球", "双臂版 · 接球"]
                if self.local
                else ["原碰撞体", "内收后重训"]
            )
            text(draw, (x, 118), titles[j], 27, ink)
            msg = f"指尖半径  {shot.radius:.2f} mm    /    {self.label}  {shot.force[k]:.2f} N"
            text(draw, (x + WIDTH, 118), msg, 24, PALE, anchor="rm")
            draw.rectangle((x, 150, x + WIDTH - 1, 153), fill=ink)
            rgb = view.frame(shot.take, k, [0], camera=shot.camera(k, close))
            canvas.paste(Image.fromarray(rgb), (x, 154))
            if close:
                px, py = view.project(shot.xyz[k])
                px += x
                py += 154
                # Hollow ring at the selected fingertip, independent of load.
                box = (px - 24, py - 24, px + 24, py + 24)
                draw.ellipse(box, outline=INK, width=5)
                draw.ellipse(box, outline=ink, width=3)
            if hold:
                caption = (
                    f"整手 {shot.load[k]:.2f} N    /    {self.label}局部"
                    if self.local
                    else "球面与手模的最近间隙"
                )
                text(draw, (x, 704), caption, 26, PALE)
                sign = "分离" if shot.gap > 0 else "重叠"
                text(
                    draw,
                    (x + WIDTH, 704),
                    f"{sign}  {abs(shot.gap):.3f} mm",
                    28,
                    ink,
                    anchor="rm",
                )
                canvas.paste(shot.panel, (x, 746))
            else:
                text(draw, (x, 706), f"该手合计  {shot.load[k]:.2f} N", 25, SOFT)
                text(
                    draw,
                    (x + WIDTH, 706),
                    f"{self.label}  {shot.force[k]:.2f} N",
                    25,
                    MINT,
                    anchor="rm",
                )
                chart(draw, shot, x, k, self.start, self.stop, self.peak)
        if hold:
            text(draw, (38, 1030), "截面", 25, SOFT)
            for x, name, color in [
                (139, "篮球", AMBER),
                (288, "手模外表面", PALE),
                (507, "指尖碰撞球", BLUE),
                (720, "有符号间隙", MINT),
            ]:
                draw.line((x, 1030, x + 26, 1030), fill=color, width=5)
                text(draw, (x + 37, 1030), name, 23, color)
            text(
                draw,
                (1882, 1030),
                "局部半径 5 mm    /    等比截面    /    正值为分离，负值为重叠"
                if self.local
                else "圆环标示指尖    /    等比截面    /    正值为分离，负值为重叠",
                24,
                SOFT,
                anchor="rm",
            )
        else:
            text(
                draw,
                (38, 1030),
                "相同摆放扰动与驱动参数   /   两版分别从托球和接球起步"
                if self.local
                else "相同投篮条件   /   左右分别重放两版 ONNX 轨迹",
                24,
                SOFT,
            )
            text(
                draw,
                (1882, 1030),
                "时间   ms     /     法向力   N     /     500 Hz 仿真",
                24,
                SOFT,
                anchor="rm",
            )
        return canvas

    def scenes(self):
        stride = round(1 / (FPS * DT))
        return [
            ("起手", range(0, self.start, stride), False, False),
            ("慢放", range(self.start, self.event + 1), True, False),
            ("截面", [self.event] * 150, True, True),
            ("松手", range(self.event + 1, self.stop + 1), True, False),
            ("过圈", range(self.stop + 1, STEPS, stride), False, False),
        ]


def impact_point(shot, audit):
    """Find the largest loaded gap in the reference, without using the new run."""
    side = max(SIDES, key=lambda s: audit[s]["max_signed_gap_mm"])
    k = audit[side]["max_gap_tick"]
    force = shot.hand_patch_loads_n[k, SIDES.index(side)]
    part = list(PATCHES)[int(force.argmax())]
    if audit[side]["max_signed_gap_mm"] <= 0 or force.max() <= 1e-6 or part not in TIPS:
        raise ValueError("Select a trial with load on a separated fingertip sphere")
    return side, k, part


def patch_events(root, patches):
    """Choose events by the original model's largest loaded radial gap."""
    path = root / "balance/phases-padmatch.json"
    audit = json.loads(path.read_bytes())
    if audit["pairs_sha256"] != file_sha256(root / "balance/padmatch/pairs.jsonl"):
        raise ValueError("Patch audit and baseline test do not match")
    result = {}
    for spec in patches:
        side, part = spec.split(":")
        if side not in SIDES or part not in TIPS:
            raise ValueError("Specify a left or right fingertip sphere")
        event = audit["patch_rays"][side][part]["maximum"]
        if event["mm"] <= 0 or event["index"] in result:
            raise ValueError("Use distinct trials showing a separated radial sample")
        result[event["index"]] = (side, event["tick"], part, event)
    return result


def render(root, output, indices=None, *, preview=False, g1=None, patches=None):
    if bool(patches) == bool(indices):
        raise ValueError("Specify either hand trial indices or finger patches")
    events = patch_events(root, patches) if patches else {}
    stage = "power" if patches else "surface"
    if patches:
        indices = list(events)
    reference, older = verified_pairs(
        root / "balance",
        indices,
        previous=root / "guide/deploy",
        report_name="padmatch" if patches else "post",
    )
    calibrated, newer = verified_pairs(
        root / stage,
        indices,
        previous=root / ("aimed/deploy" if patches else "surface/base"),
        report_name="matched",
    )
    models = [
        build_scene(root / name / "deploy/court.xml", form="adaptive")
        for name in ("balance", stage)
    ]
    audit = LoadedMesh(g1)
    clips, cases, chapters = [], [], []
    with closing(
        View(g1, WIDTH, HEIGHT, form="adaptive", broadcast=True, inscribed=True)
    ) as view:
        for (i, trial, old), (j, other, new) in zip(older, newer, strict=True):
            if i != j or trial != other:
                raise ValueError(
                    "The two court evaluations used different disturbances"
                )
            stance_check(*old, trial["delay"])
            before, after = old[1], new[1]
            if patches:
                side, event, part, selected = events[i]
            else:
                np.testing.assert_array_equal(before.states[0], after.states[0])
                side, event, part = impact_point(before, audit(before))
            mesh = Surface(view.model, side)
            spot = Spot(**trial["spot"])
            samples = [
                Shot(
                    m, mesh, view.model, r, side, event, part, spot, local=bool(patches)
                )
                for m, r in zip(models, [before, after], strict=True)
            ]
            if patches:
                left = samples[0].data
                np.testing.assert_allclose(
                    [left["force_n"], left["radial_gap_mm"]],
                    [selected["force_n"], selected["mm"]],
                    rtol=0,
                    atol=1e-8,
                )
                if left["signed_gap_mm"] <= 0:
                    raise ValueError(
                        "The local finger surface still intersects the ball"
                    )
            clips.append(Comparison(spot, samples, i, side, part, event))
            cases.append(
                dict(
                    index=i,
                    side=side,
                    part=part,
                    event=event,
                    trial=trial,
                    previous=samples[0].data,
                    current=samples[1].data,
                )
            )
        output.mkdir(parents=True, exist_ok=False)
        if preview:
            for clip in clips:
                for k, close, hold in [
                    (clip.event - 5, True, False),
                    (clip.event, True, True),
                    (725, False, False),
                ]:
                    clip.frame(view, k, close=close, hold=hold).save(
                        output / f"{clip.i}-{k}.jpg", quality=96
                    )
            return

        def frames():
            start = 0
            for clip in clips:
                for label, ticks, close, hold in clip.scenes():
                    chapters.append(
                        dict(
                            index=clip.i,
                            label=f"{clip.label} · {label}",
                            start_frame=start,
                            first=ticks[0],
                            last=ticks[-1],
                            frames=len(ticks),
                            event=clip.event,
                        )
                    )
                    for n, k in enumerate(ticks):
                        if not (hold and n):
                            canvas = clip.frame(view, k, close=close, hold=hold)
                            if hold and clip is clips[0]:
                                canvas.save(output / "poster.jpg", quality=96)
                        yield canvas
                    start += len(ticks)

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-local-finger-section" if patches else "g1-fingertip-section",
            fps=FPS,
            dt=DT,
            frames=sum(c["frames"] for c in chapters),
            chapters=chapters,
            cases=cases,
            policy_sha256=calibrated["current"]["policy_sha256"],
            prior_sha256=reference["current"]["policy_sha256"],
            matched_sha256=calibrated["pairs_sha256"],
            **(
                dict(
                    padmatch_sha256=reference["pairs_sha256"],
                    patch_audit_sha256=file_sha256(
                        root / "balance/phases-padmatch.json"
                    ),
                )
                if patches
                else dict(post_sha256=reference["pairs_sha256"])
            ),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--indices", type=int, nargs="+")
    group.add_argument(
        "--patches",
        nargs="+",
        metavar="SIDE:FINGER",
        help="Use the largest radial gap of each named fingertip in the original policy",
    )
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
