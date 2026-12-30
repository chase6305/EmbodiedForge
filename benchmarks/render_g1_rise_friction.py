"""Show how load, shear and sliding change between pickup and launch."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from audit_g1_pad_friction import NEAR_LIMIT
from g1_rise_friction_replay import load
from PIL import Image, ImageDraw
from render_g1_pickup_slip import detail
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise_progress import Fingers
from render_g1_wrist_clearance import BLUE, FPS, PHOTO, SIZE

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def schedule(c):
    for k in range(len(c.time)):
        extra = 38 if k in c.peaks else 0
        if k == len(c.time) - 1:
            extra += 28
        yield k, 8 + extra


def readings(c, t, j):
    n = c.force[j, t]
    gap = c.mesh_mm[j, t]
    loaded = n > THRESHOLD_N
    return dict(
        normal_n=float(n),
        shear_n=float(c.shear[j, t]),
        mesh_mm=float(gap) if np.isfinite(gap) else None,
        collider_mm=float(c.gap_mm[j, t]),
        utilization=float(c.utilization[j, t]) if loaded else None,
        speed_mm_s=float(c.speed[j, t]) if loaded else None,
        distance_mm=float(c.travel[j, t]),
    )


def movie_info(folder, report, stats, clips):
    frame = 0
    chapters = []
    shots = []
    for i, c in enumerate(clips):
        rows = []
        for k, hold in schedule(c):
            rows.append(
                dict(
                    frame=frame,
                    hold=hold,
                    ms=round(c.time[k]),
                    values=[readings(c, k, j) for j in (0, 1)],
                )
            )
            if k == 0 or k in c.peaks:
                which = (
                    "两栏"
                    if c.peaks[0] == c.peaks[1]
                    else "左栏"
                    if k == c.peaks[0]
                    else "右栏"
                )
                caption = (
                    which + "滑速峰值" if k in c.peaks else f"{round(c.time[0])} ms"
                )
                chapters.append(
                    dict(
                        frame=frame,
                        hold=hold,
                        shot=i,
                        tick=k,
                        title=f"{c.finger}  ·  {caption}",
                    )
                )
            frame += hold
        shots.append(
            dict(
                finger=c.finger,
                side=c.side,
                digit=c.digit,
                phase=c.phase,
                peaks=c.peaks,
                rows=rows,
                max_error_m_s=c.max_error,
            )
        )
    chapters.append(dict(frame=frame, hold=266, title="两段举球中的摩擦余量"))
    return dict(
        kind="g1-rise-friction-film",
        frames=frame + chapters[-1]["hold"],
        fps=FPS,
        teacher_policy_sha256=report["teacher_policy_sha256"],
        court_sha256=report["court_sha256"],
        audit_sha256=file_sha256(folder / "friction/run.json"),
        parent_sha256=file_sha256(folder / "updates/run.json"),
        update_sha256=file_sha256(folder / "tail/run.json"),
        threshold_n=THRESHOLD_N,
        near_limit=NEAR_LIMIT,
        comparisons=len(report["cases"]),
        chapters=chapters,
        probes=shots,
        segments=stats,
    )


def chart(dr, x, c, t, j, tint):
    left = x + 25
    right = x + 877
    top = 806
    h = 98
    speed = c.speed[j]
    cap = max(50, 25 * np.ceil(c.speed.max() / 25))
    active = c.force[j] > THRESHOLD_N
    limited = c.utilization[j] >= NEAR_LIMIT
    dr.rounded_rectangle((x, 758, x + 900, 966), 14, fill="#102536")
    text(dr, (left, 781), "带载滑速", 22, PALE)
    text(dr, (left + 130, 781), f"0 - {cap:.0f} mm/s", 22, SOFT, "mono")
    text(dr, (right, 781), "色带表示摩擦利用率", 22, SOFT, anchor="rm")
    w = (right - left) / len(active)

    def pos(k):
        return round(left + (k + 0.5) * w), round(top + h - h * speed[k] / cap)

    dr.line((left, top + h, right, top + h), fill=SOFT, width=1)
    for k, loaded in enumerate(active):
        a = round(left + k * w)
        color = SLATE if not loaded else RED if limited[k] else BLUE
        dr.rectangle(
            (a + 1, top + h + 8, round(left + (k + 1) * w) - 1, top + h + 26),
            fill=color,
        )
        if loaded:
            if k and active[k - 1]:
                dr.line([pos(k - 1), pos(k)], fill=tint, width=4)
            u, v = pos(k)
            dr.ellipse((u - 3, v - 3, u + 3, v + 3), fill=tint)
    u, v = pos(t)
    dr.line((u, top, u, top + h + 26), fill=PALE, width=3)
    dr.ellipse((u - 7, v - 7, u + 7, v + 7), fill=PALE, outline=INK, width=2)
    text(dr, (left, 948), f"{c.time[0]:.0f} ms", 20, SOFT, "mono")
    text(dr, (right, 948), f"{c.time[-1]:.0f} ms", 20, SOFT, "mono", "rm")


def picture(camera, i, t):
    c = camera.clip
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (42, 48), f"{i + 1:02d}", 36, BLUE, "mono")
    text(dr, (132, 46), f"指尖摩擦与滑动   ·   {c.finger}", 40)
    text(dr, (1120, 46), "标称起手    /    每步 2 毫秒", 27, SOFT)
    text(dr, (1878, 48), f"{c.time[t]:.0f} ms", 38, BLUE, "mono", "rm")
    for x, j, label, tint in (
        (42, 0, "换指训练前", AMBER),
        (978, 1, "换指训练后", MINT),
    ):
        n = c.force[j, t]
        active = n > THRESHOLD_N
        peak = t == c.peaks[j]
        title = label + ("   ·   滑速峰值" if peak else "")
        text(dr, (x, 111), title, 30, tint)
        level = c.utilization[j, t]
        head = f"摩擦利用率   {level:.1%}" if active else "指力未超过 0.1 N"
        hue = RED if active and level >= NEAR_LIMIT else BLUE if active else SOFT
        text(dr, (x + 900, 111), head, 29, hue, anchor="rm")
        image.paste(detail(camera, j, t), (x, 148))
        text(dr, (x, 667), f"法向力   {n:.2f} N", 28)
        text(dr, (x + 379, 667), f"切向力   {c.shear[j, t]:.2f} N", 28)
        text(
            dr, (x + 900, 667), f"滑程   {c.travel[j, t]:.2f} mm", 28, tint, anchor="rm"
        )
        g = c.mesh_mm[j, t]
        name = f"{g:+.3f} mm" if np.isfinite(g) else "无交点"
        text(dr, (x, 720), f"手模间隙   {name}", 25, SOFT)
        text(dr, (x + 379, 720), f"碰撞体   {c.gap_mm[j, t]:+.3f} mm", 25, SOFT)
        value = f"{c.speed[j, t]:.1f} mm/s" if active else "未计滑速"
        text(dr, (x + 900, 720), value, 26, PALE, anchor="rm")
        chart(dr, x, c, t, j, tint)
    text(dr, (42, 1019), "慢放 80 倍", 28, BLUE)
    for x, color, label in (
        (282, RED, "接近上限   ≥ 99%"),
        (620, BLUE, "仍有余量"),
        (865, SLATE, "未达指力门槛"),
    ):
        dr.rounded_rectangle((x, 1007, x + 33, 1031), 5, fill=color)
        text(dr, (x + 47, 1019), label, 25, SOFT)
    text(dr, (1878, 1019), "白箭头表示球皮相对指尖的滑动方向", 25, SOFT, anchor="rm")
    return image


def card(stats):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (66, 68), "换指时的摩擦余量", 49)
    text(
        dr,
        (68, 149),
        "21 组起手条件   ×   3 种仿真步长     /     左侧为训练前，右侧为训练后",
        30,
        SOFT,
    )
    digs = (
        (("右无名指", 1, 2), ("左食指", 0, 0)),
        (("右食指", 1, 0), ("左无名指", 0, 2)),
    )
    for x, span, segment, rows in zip(
        (66, 990), ("330 – 380 ms", "380 – 440 ms"), stats, digs, strict=True
    ):
        dr.rounded_rectangle((x, 219, x + 863, 822), 24, fill="#102536")
        text(dr, (x + 40, 288), span, 40, PALE, "mono")
        text(dr, (x + 40, 377), "接近摩擦上限时承担的法向冲量占比", 30, SOFT)
        for u, j, tint in ((x + 40, 0, AMBER), (x + 468, 1, MINT)):
            text(
                dr,
                (u, 476),
                f"{segment[j]['near_load_fraction']:.1%}",
                63,
                tint,
                "mono",
            )
        text(dr, (x + 350, 472), "→", 51, PALE)
        dr.line((x + 40, 554, x + 823, 554), fill=SLATE, width=2)
        text(dr, (x + 40, 605), "平均带载滑程", 28, SOFT)
        for y, (name, h, k) in zip((686, 764), rows, strict=True):
            text(dr, (x + 40, y), name, 31)
            for u, j, tint in ((x + 502, 0, AMBER), (x + 813, 1, MINT)):
                v = segment[j]["mean"]["travel_mm"][h][k]
                text(dr, (u, y), f"{v:.2f} mm", 34, tint, "mono", "rm")
    text(
        dr,
        (68, 912),
        "指力超过 0.1 牛才计入滑程。摩擦利用率达到 99% 时，视为接近当前接触点的摩擦上限。",
        29,
        SOFT,
    )
    text(
        dr,
        (68, 983),
        "冲量占比按左右手共六根指尖的载荷计算。占比越高，越多载荷集中在摩擦余量较小的接触上。",
        29,
        SOFT,
    )
    return image


def render(initial, folder, output, *, g1=None, preview=False):
    report, stats, clips = load(initial, folder, g1=g1)
    info = movie_info(folder, report, stats, clips)
    output.mkdir(exist_ok=False, parents=True)

    def images():
        with closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                inscribed=True,
                middle_capsule=True,
                ball_radius=clips[0].radius,
            )
        ) as view:
            for i, c in enumerate(clips):
                camera = Fingers(view, c, side=c.side)
                for t, hold in schedule(c):
                    if preview and t not in c.peaks:
                        continue
                    image = picture(camera, i, t)
                    if not i and t == c.peaks[0]:
                        image.save(output / "poster.jpg", quality=96)
                    if preview:
                        image.save(output / f"trial-{i}-{t}.jpg", quality=95)
                    else:
                        for _ in range(hold):
                            yield image
        image = card(stats)
        image.save(output / "comparison.png")
        if not preview:
            for _ in range(info["chapters"][-1]["hold"]):
                yield image

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if movie_info(folder, report, stats, clips) != info:
        raise ValueError("The friction fit changed during recording")
    write_json(
        output / "run.json",
        dict(**info, video_sha256=file_sha256(output / "replay.mp4")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "folder", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
