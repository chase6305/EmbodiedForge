"""Compare load sharing during the same 150 ms on two G1 rubber hands.

Use a fixed-grip audit with --tip-shares and two early support updates.
At peak concentration show all three physical sections on the same clock.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from g1_tip_share_replay import load
from g1_tip_sharing import DOMINANT
from PIL import Image, ImageDraw
from render_g1_contact_section import outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, NAMES, SIZE
from render_g1_rise_progress import Fingers

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import contact_name
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PHOTO = (896, 352)
HEADINGS = ("初始动作", "重新分配指力后")
HANDS = ("左手", "右手")
PANELS = ((40, 0, AMBER), (984, 1, MINT))


def schedule(c):
    """One slow-motion clock across integrators, no interpolated poses."""
    for t in range(len(c.clock)):
        if t == c.focus:
            yield t, False, 73
            yield t, True, 104
        else:
            yield t, False, round(2 * c.step)


def movie_info(measured, run, clips):
    chapters, samples, count = [], [], 0
    for i, c in enumerate(clips):
        rows = []
        for t, cut, hold in schedule(c):
            if t == 0 or t == c.focus:
                title = (
                    "三指剖面" if cut else ("原峰值" if t == c.focus else HANDS[c.side])
                )
                chapters.append(dict(frame=count, title=f"{i + 1} · {title}"))
            if cut:
                rows[-1]["section"] = count
            else:
                rows.append(
                    dict(
                        frame=count,
                        ms=float(c.clock[t]),
                        force=c.tips[:, t, c.side].tolist(),
                        fraction=c.ratio[:, t].tolist(),
                        high=c.high[:, t].tolist(),
                        mesh=c.mesh[:, t].tolist(),
                        gap=c.gaps[:, t].tolist(),
                        speed=c.speed[:, t].tolist(),
                    )
                )
            count += hold
        samples.append(
            dict(
                index=c.index,
                side=c.side,
                name=c.name,
                title=c.title,
                focus=c.focus,
                step_ms=c.step,
                radius_m=c.radius,
                dominant_ms=(c.high.sum(1) * c.step).tolist(),
                max_error_m_s=c.error,
                rows=rows,
            )
        )
    chapters.append(dict(frame=count, title="全部复测"))
    table = []
    for j in (2, 3):
        r = run["scores"][j]
        table.append(
            dict(
                duration_ms=[
                    run["tip_shares"][j][s]["mean_dominant_ms"] for s in SIDES
                ],
                middle=[run["tip_shares"][j][s]["fractions"]["middle"] for s in SIDES],
                interrupted=r["interrupted_fixed"],
                guards=r["guard_contacts"],
                saturations=r["saturations"],
                travel_mm=r["metrics"]["early_span_loaded_travel_mm"]["mean"],
            )
        )
    return dict(
        kind="g1-tip-share-film",
        population="training",
        deployment=False,
        teacher_policy_sha256=run["teacher_policy_sha256"],
        audit_sha256=file_sha256(measured / "run.json"),
        update_hashes=run["update_hashes"],
        shots=run["shots"],
        threshold_n=THRESHOLD_N,
        dominant_fraction=DOMINANT,
        frames=count + 249,
        fps=FPS,
        chapters=chapters,
        samples=samples,
        table=table,
    )


def cuts(view, c):
    """Measure each pad along its own normal, without rotating the motion."""
    m, d = view.model, view.data
    side = SIDES[c.side]
    hand = Surface(m, side)
    results = []
    for j in range(2):
        d.qpos[:] = c.poses[j, c.focus]
        mj.mj_fwdPosition(m, d)
        row = []
        for k, tip in enumerate(SUPPORT):
            patch = m.geom(contact_name(side, tip)).id
            profile = section(m, d, hand, patch, ball_radius=c.radius)
            np.testing.assert_allclose(
                [profile.gap, profile.collider_gap],
                [c.mesh[j, c.focus, k], c.gaps[j, c.focus, k]],
                rtol=0,
                atol=1e-5,
            )
            row.append(outline(profile, 47, -0.42, size=(288, PHOTO[1])))
        results.append(row)
    return results


def plot(dr, c, x, j, t, tint):
    top, bottom = 825, 929
    text(dr, (x, 788), "最强一指占三指法向力的比例", 24, SOFT)
    duration = c.high[j].sum() * c.step
    text(
        dr,
        (x + 896, 788),
        f"达到 {DOMINANT:.0%} 的时长    {duration:g} ms",
        25,
        tint,
        "cn",
        "rm",
    )
    left, right = x + 61, x + 892

    # Keep a common scale across both columns and the whole shot.
    low = min(0.80, np.floor(c.ratio.min() * 10) / 10)

    def y(value):
        return round(bottom - (value - low) / (1 - low) * (bottom - top))

    dr.rectangle((left, top, right, y(DOMINANT)), fill="#2c2726")
    for v in (low, DOMINANT):
        k = y(v)
        text(dr, (x, k), f"{v:.0%}", 19, SOFT, "mono")
        dr.line((left, k, right, k), SLATE if v < DOMINANT else "#946544", 2)
    points = [
        (round(left + (right - left) * i / (len(c.clock) - 1)), y(v))
        for i, v in enumerate(c.ratio[j])
    ]
    dr.line(points, fill=tint, width=3)
    a, b = points[t]
    dr.line((a, top - 5, a, bottom + 4), PALE, 2)
    dr.ellipse((a - 6, b - 6, a + 6, b + 6), fill=PALE, outline=INK, width=2)
    for k, anchor in ((0, "lm"), (-1, "rm")):
        text(dr, (points[k][0], 965), f"{c.clock[k]:g} ms", 20, SOFT, "mono", anchor)


def frame(camera, planes, sample, t, cut, failed):
    c = camera.clip
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (40, 49), f"{sample + 1:02d}     {HANDS[c.side]}   ·   {c.title}", 36)
    if failed:
        text(dr, (801, 49), "右栏未通过复测", 27, RED)
    text(dr, (1120, 49), c.name, 28, SOFT)
    text(dr, (1880, 49), f"{c.clock[t]:g} ms", 35, PALE, "mono", "rm")
    for x, j, tint in PANELS:
        text(dr, (x, 114), HEADINGS[j], 30, tint)
        forces = c.tips[j, t, c.side]
        lead = NAMES[int(forces.argmax())]
        ratio = c.ratio[j, t]
        text(
            dr,
            (x + 896, 114),
            f"{lead}   {ratio:.1%}" if ratio else "三指均未过承力门槛",
            32,
            PALE,
            "cn",
            "rm",
        )
        if cut:
            for k, p in enumerate(planes[j]):
                image.paste(p, (x + 304 * k, 149))
        else:
            image.paste(camera.show(j, t, distance=0.256), (x, 149))
        total = float(forces.sum())
        p = 0
        dr.rectangle((x, 524, x + 896, 541), fill=SLATE)
        for k, value in enumerate(forces):
            col = x + k * 304
            end = round(896 * forces[: k + 1].sum() / total) if total else 0
            if end > p:
                dr.rectangle((x + p, 524, x + end - 1, 541), COLORS[k])
            p = end
            text(dr, (col, 587), NAMES[k], 26, COLORS[k])
            text(
                dr,
                (col + 283, 587),
                f"{value:.3f} N",
                29,
                PALE if value > THRESHOLD_N else RED,
                "mono",
                "rm",
            )
            for y, label, m in (
                (643, "手模", c.mesh[j, t, k]),
                (691, "碰撞体", c.gaps[j, t, k]),
            ):
                text(dr, (col, y), label, 23, SOFT)
                text(dr, (col + 283, y), f"{m:+.3f} mm", 23, PALE, "mono", "rm")
        dr.line((x, 741, x + 896, 741), SLATE, 2)
        plot(dr, c, x, j, t, tint)
    dr.line((40, 1001, 1880, 1001), SLATE, 2)
    note = (
        "沿各自接触法线剖开三指。橙线是球面，白线是手模，蓝线是碰撞体。负值表示局部重叠。"
        if cut
        else "实心点表示指力超过 0.1 牛。色条表示同手三指的法向力占比。两侧使用同一球径、延迟和起手条件。"
    )
    text(dr, (40, 1042), note, 23, SOFT)
    text(dr, (1880, 1042), f"物理步长   {c.step:g} ms", 23, SOFT, "cn", "rm")
    return image


def card(info):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (70, 88), "三指如何分担球的载荷", 53)
    text(
        dr,
        (1848, 88),
        f"{info['shots']:,} 次固定时段复测    /    150 ms",
        31,
        MINT,
        "cn",
        "rm",
    )
    for x, label, tint in (
        (70, "每次起手", SOFT),
        (1230, HEADINGS[0], AMBER),
        (1830, HEADINGS[1], MINT),
    ):
        text(dr, (x, 222), label, 32, tint, "cn", "lm" if x == 70 else "rm")
    for i, (label, key, side, fmt) in enumerate(
        (
            ("左手一指分担至少九成的平均时长", "duration_ms", 0, ".2f"),
            ("右手一指分担至少九成的平均时长", "duration_ms", 1, ".2f"),
            ("左中指法向冲量占左手三指的比例", "middle", 0, ".2%"),
            ("右中指法向冲量占右手三指的比例", "middle", 1, ".2%"),
            ("每球最长带载滑程的均值", "travel_mm", None, ".3f"),
            ("原时段六指承力中断的球数", "interrupted", None, "d"),
            ("腕板承力的球数", "guards", None, "d"),
            ("电机请求达到上限的球数", "saturations", None, "d"),
        )
    ):
        y = 303 + 83 * i
        dr.line((70, y - 41, 1850, y - 41), SLATE, 2)
        text(dr, (70, y), label, 31, PALE)
        for x, j, tint in ((1230, 0, AMBER), (1830, 1, MINT)):
            value = info["table"][j][key]
            if side is not None:
                value = value[side]
            suffix = {"duration_ms": " ms", "travel_mm": " mm"}.get(key, "")
            text(
                dr,
                (x, y),
                format(value, fmt) + suffix,
                34,
                RED if i >= 5 and value else tint,
                "mono",
                "rm",
            )
    text(
        dr,
        (70, 988),
        "逐球保留原始的 150 毫秒。分别检查指力分布、相对滑动和腕板承力。数据仅覆盖接球及举球训练。",
        26,
        SOFT,
    )
    return image


def render(initial, anchor, before, after, measured, output, *, g1=None, preview=False):
    run, clips = load(initial, anchor, before, after, measured, g1=g1)
    info = movie_info(measured, run, clips)
    output.mkdir(exist_ok=False, parents=True)

    failed = any(
        info["table"][1][key] for key in ("interrupted", "guards", "saturations")
    )

    def images():
        for i, c in enumerate(clips):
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
                planes = cuts(view, c)
                for t, cut, hold in schedule(c):
                    if preview and t != c.focus:
                        continue
                    img = frame(camera, planes, i, t, cut, failed)
                    if t == c.focus and not cut and not i:
                        img.save(output / "poster.jpg", quality=96)
                    if preview:
                        img.save(output / f"sample{i}-{int(cut)}.jpg", quality=95)
                    else:
                        for _ in range(hold):
                            yield img
        summary = card(info)
        summary.save(output / "comparison.png")
        if not preview:
            for _ in range(info["frames"] - info["chapters"][-1]["frame"]):
                yield summary

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if movie_info(measured, run, clips) != info:
        raise ValueError("Changed fingertip audit during rendering")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "anchor", "before", "after", "measured", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
