"""Replay the very same 150 ms in two fitted pickups, including every missed tip."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from g1_fixed_grip_replay import describe, load
from PIL import Image, ImageDraw
from render_g1_pickup_slip import detail
from render_g1_prepared import tip_detail, tip_sections
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise_progress import Fingers
from render_g1_wrist_clearance import BLUE, FPS, PHOTO, SIZE

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def sequence(clip, index):
    """Show every physical sample at 80x slow motion. Pause at the loss."""
    duration = round(clip.step_ms * FPS * 80 / 1000)
    if not duration or duration * 1000 != clip.step_ms * FPS * 80:
        raise ValueError("The recording clock would skip a native sample")
    for t in range(len(clip.clock)):
        yield "motion", t, duration + (30 if t == clip.focus else 0)
        if index < 2 and t == clip.focus:
            yield "section", t, 100


def movie_info(measured, report, clips):
    chapters = []
    samples = []
    frames = 0
    for i, c in enumerate(clips):
        shot = describe(c)
        for kind, t, hold in sequence(c, i):
            if kind == "motion":
                shot["rows"][t].update(frame=frames, hold=hold)
            if t == 0 or t == c.focus:
                title = (
                    "受力变化" if not t else "最低点" if kind == "motion" else "截面"
                )
                chapters.append(
                    dict(
                        shot=i,
                        tick=t,
                        kind=kind,
                        frame=frames,
                        hold=hold,
                        title=f"{i + 1:02d}   {c.finger}  ·  {title}",
                    )
                )
            frames += hold
        samples.append(shot)
    chapters.append(dict(frame=frames, hold=210, kind="summary", title="原时段复测"))
    before, after = (set(s["lost_fixed"]) for s in report["scores"][2:])
    return dict(
        kind="g1-fixed-grip-film",
        fps=FPS,
        frames=frames + chapters[-1]["hold"],
        shots=report["shots"],
        measured_sha256=file_sha256(measured / "run.json"),
        update_hashes=report["update_hashes"],
        teacher_policy_sha256=report["teacher_policy_sha256"],
        court_sha256=report["court_sha256"],
        threshold_n=THRESHOLD_N,
        span_ms=report["span_ms"],
        recovered=sorted(before - after),
        still_weak=sorted(before & after),
        new_losses=sorted(after - before),
        chapters=chapters,
        samples=samples,
    )


def graph(dr, x, c, j, t, tint):
    """Magnify small loads identically on either side, including zero."""
    left, right = x + 28, x + 870
    bottom, top = 911, 805
    height = max(THRESHOLD_N * 1.85, float(c.force[1:].max()) * 1.06)

    def pos(k, f):
        return round(left + (right - left) * k / (len(c.clock) - 1)), round(
            bottom
            - (bottom - top)
            * np.log1p(f / THRESHOLD_N)
            / np.log1p(height / THRESHOLD_N)
        )

    threshold = pos(0, THRESHOLD_N)[1]
    start = pos(c.focus, 0)[0]
    dr.rounded_rectangle((x, 771, x + 900, 966), radius=14, fill="#102536")
    begin, end = np.searchsorted(c.clock, [c.start, c.start + 150])
    dr.rectangle((pos(begin, 0)[0], top, pos(end - 1, 0)[0], bottom), fill=SLATE)
    dr.line((start, top, start, bottom), fill=PALE, width=2)
    dr.line((left, threshold, right, threshold), fill=RED, width=2)
    dr.line((left, bottom, right, bottom), fill=SOFT, width=1)
    points = [pos(k, f) for k, f in enumerate(c.force[j])]
    dr.line(points, fill=tint, width=4, joint="curve")
    for k, (a, b) in enumerate(points):
        if c.force[j, k] <= THRESHOLD_N:
            dr.ellipse((a - 3, b - 3, a + 3, b + 3), fill=RED)
    a, b = points[t]
    dr.line((a, top, a, bottom), fill=tint, width=3)
    dr.ellipse((a - 8, b - 8, a + 8, b + 8), outline=INK, width=2, fill=PALE)
    text(dr, (left, 791), f"{height:.2f} N   对数缩放", 19, SOFT)
    text(
        dr,
        (start, 791),
        "原时段起点" if c.clock[c.focus] == c.start else "减滑后最低点",
        20,
        PALE,
        anchor="mm",
    )
    text(dr, (right, 791), f"门槛  {THRESHOLD_N:.1f} N", 20, RED, anchor="rm")
    for k, align in ((0, "lm"), (c.focus, "mm"), (-1, "rm")):
        text(
            dr,
            (pos(k % len(c.clock), 0)[0], 937),
            f"{c.clock[k]:g} ms",
            22,
            SOFT,
            "mono",
            align,
        )


def frame(camera, i, count, kind, t):
    c = camera.clip
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    section = kind == "section"
    text(dr, (42, 49), f"{i + 1:02d} / {count:02d}", 33, BLUE, "mono")
    text(dr, (242, 48), f"同一持球时段   ·   {c.finger}", 40)
    text(dr, (1000, 49), c.name, 27, SOFT)
    text(
        dr,
        (1878, 49),
        f"{c.clock[t]:g} ms   /   步长 {c.step_ms:g} ms",
        28,
        PALE,
        anchor="rm",
    )
    for x, j, label, tint in (
        (42, 1, "减滑训练后", AMBER),
        (978, 2, "加入原时段受力约束后", MINT),
    ):
        text(dr, (x, 111), label, 31, tint)
        force = c.force[j, t]
        text(
            dr,
            (x + 900, 112),
            f"{c.finger}   {force:.3f} N",
            33,
            RED if force <= THRESHOLD_N else PALE,
            anchor="rm",
        )
        panel = tip_detail(c, j) if section else detail(camera, j, t)
        image.paste(panel, (x, 153))
        mesh = c.mesh_mm[j, t]
        gap = f"{mesh:+.3f} mm" if np.isfinite(mesh) else "无交点"
        if section:
            text(dr, (x, 674), "白线为手模外缘，蓝线为碰撞体，橙线为球面", 26, SOFT)
        else:
            text(dr, (x, 674), f"手模间隙   {gap}", 26, SOFT)
            text(
                dr,
                (x + 900, 674),
                f"碰撞体间隙   {c.gap_mm[j, t]:+.3f} mm",
                26,
                SOFT,
                anchor="rm",
            )
        lost = c.lost_ms[j - 1]
        text(
            dr,
            (x, 731),
            f"原 150 ms 内六指受力不足   {lost:g} ms",
            27,
            RED if lost else MINT,
        )
        text(
            dr,
            (x + 900, 731),
            f"最低   {c.floor_n[j - 1]:.3f} N",
            28,
            PALE,
            anchor="rm",
        )
        graph(dr, x, c, j, t, tint)
    text(dr, (42, 1019), "截面定格" if section else "慢放 80 倍", 28, BLUE)
    text(
        dr,
        (270, 1019),
        "大圈标出观察手指，实心点表示受力超过门槛。负间隙表示几何重叠，是否承力看法向力。"
        if not section
        else "两侧截面比例相同。取减滑训练后受力最弱的手指与时刻，沿各自接触法线测距。",
        26,
        SOFT,
    )
    return image


def card(info):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (74, 83), "固定原来的 150 毫秒，六指能否持续承力？", 49)
    text(
        dr,
        (76, 165),
        f"训练集复测   /   {info['shots']} 球      每个仿真步都要求左右手的食指、中指、无名指分别超过 {THRESHOLD_N:g} N。",
        29,
        SOFT,
    )
    a, b, c = map(len, (info["recovered"], info["still_weak"], info["new_losses"]))
    for x, title, value, tint in (
        (76, "减滑训练后受力不足", a + b, AMBER),
        (676, "其中恢复持续承力", a, MINT),
        (1276, "本轮新增受力不足", c, RED if c else PALE),
    ):
        dr.rounded_rectangle((x, 238, x + 560, 486), radius=24, fill="#102536")
        text(dr, (x + 36, 304), title, 34, tint)
        text(dr, (x + 36, 409), f"{value} 球", 62, PALE)
    text(dr, (76, 581), "同一时段内，六指全程承力的球数", 35)
    for y, key, k, tint in (
        (682, "减滑训练后", a + b, AMBER),
        (802, "加入受力约束后", b + c, MINT),
    ):
        good = info["shots"] - k
        text(dr, (76, y), key, 31, tint)
        dr.rounded_rectangle((406, y - 16, 1510, y + 16), radius=9, fill=SLATE)
        if good:
            dr.rounded_rectangle(
                (406, y - 16, 406 + round(1104 * good / info["shots"]), y + 16),
                radius=9,
                fill=tint,
            )
        text(dr, (1836, y), f"{good} / {info['shots']}", 37, PALE, "mono", "rm")
    text(
        dr,
        (76, 969),
        "受力不足表示至少有一根手指低于或等于门槛。仅检查举球动作，未统计投篮命中率。",
        30,
        SOFT,
    )
    return image


def render(initial, anchor, before, after, measured, output, *, g1=None, preview=False):
    report, clips = load(initial, anchor, before, after, measured, g1=g1)
    info = movie_info(measured, report, clips)
    output.mkdir(exist_ok=False, parents=True)

    def images():
        for i, c in enumerate(clips):
            if i < 2:
                c.profiles = tip_sections(c, g1)
                for j in (1, 2):
                    p = c.profiles[j]
                    np.testing.assert_allclose(
                        [p.gap, p.collider_gap],
                        [c.mesh_mm[j, c.focus], c.gap_mm[j, c.focus]],
                        rtol=0,
                        atol=1e-5,
                    )
            if preview and i >= 2 and i != len(clips) - 1:
                continue
            with closing(
                View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    inscribed=True,
                    middle_capsule=True,
                    ball_radius=c.radius,
                )
            ) as view:
                camera = Fingers(view, c, side=c.side)
                for kind, t, hold in sequence(c, i):
                    if preview and t != c.focus:
                        continue
                    img = frame(camera, i, len(clips), kind, t)
                    if i == 0 and kind == "motion" and t == c.focus:
                        img.save(output / "poster.jpg", quality=96)
                    if preview:
                        img.save(output / f"{i}-{kind}.jpg", quality=95)
                    else:
                        for _ in range(hold):
                            yield img
        img = card(info)
        img.save(output / "comparison.png")
        if not preview:
            for _ in range(info["chapters"][-1]["hold"]):
                yield img

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if info != movie_info(measured, report, clips):
        raise ValueError("Grip audit changed while recording")
    write_json(
        output / "run.json",
        dict(**info, video_sha256=file_sha256(output / "replay.mp4")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("initial", "anchor", "before", "after", "measured", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
