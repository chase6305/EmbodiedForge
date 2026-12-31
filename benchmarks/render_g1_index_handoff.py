"""Show the real index approach, first pressure and paired push on one clock."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from g1_index_handoff_replay import load
from PIL import Image, ImageDraw
from record_g1_index_handoff import DRIVE, FRAME_MS, TAKE
from render_g1_contact_section import outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, NAMES, SIZE
from render_g1_rise_progress import Fingers

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import contact_name
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PHOTO = (896, 342)
PANELS = (40, 984)


def schedule(c, first):
    """Every 2 ms pose once, a native cross-section and a fixed-time update sweep."""
    last = len(c.samples) - 1
    for t in range(len(c.clock)):
        hold = 8 if TAKE.start <= t < TAKE.stop else 4
        yield t, last, "pose", 72 if t == c.focus else hold
        if t == c.focus:
            yield t, last, "section", 104
    if first:
        for j in range(last + 1):
            yield c.focus, j, "training", 62


def state(f, gap):
    if f > THRESHOLD_N:
        return "承力", MINT
    if not np.isfinite(gap):
        return "未承力", SOFT
    if gap > 0:
        return "离球", SOFT
    return "贴面未过门槛", AMBER


def readings(c, t, j):
    result = []
    for i in (0, 1):
        f = c.tips[j, t, i]
        gap = c.mesh[j, t, i]
        result.append(
            dict(
                force_n=float(f),
                state=state(f, gap)[0],
                mesh_mm=float(gap) if np.isfinite(gap) else None,
                gap_mm=float(c.gaps[j, t, i]),
                speed_mm_s=float(c.speed[j, t, i]) if f > THRESHOLD_N else None,
                utilization=float(c.samples["utilization"][j, t, i])
                if f > THRESHOLD_N
                else None,
            )
        )
    return result


def movie_info(measured, run, clips):
    cursor, chapters, samples = 0, [], []
    labels = ["训练初值"] + [f"第 {i} 轮" for i in range(1, len(run["losses"]))]
    if run["deployed_policy_sha256"]:
        labels.append("重新瞄准 · ONNX")
    for i, c in enumerate(clips):
        rows = []
        for t, j, mode, hold in schedule(c, i == 0):
            if t == 0:
                chapter = c.title
            elif mode == "section":
                chapter = "两指剖面"
            elif mode == "training" and j == 0:
                chapter = "固定时刻看每轮"
            elif t == c.focus and mode == "pose":
                chapter = "接力定格"
            elif t == DRIVE.start:
                chapter = "双指推球"
            else:
                chapter = None
            if chapter:
                chapters.append(dict(frame=cursor, title=f"{i + 1} · {chapter}"))
            rows.append(
                dict(
                    frame=cursor,
                    mode=mode,
                    step=t,
                    stage=j,
                    ms=float(c.clock[t]),
                    before=readings(c, t, 0),
                    after=readings(c, t, j),
                )
            )
            cursor += hold
        samples.append(
            dict(
                title=c.title,
                name=c.name,
                index=c.index,
                focus=c.focus,
                rows=rows,
                delay_ms=FRAME_MS * c.delay,
                radius_m=c.radius,
                scores={k: v.tolist() for k, v in c.scores.items()},
            )
        )
    chapters.append(dict(frame=cursor, title="同球复测"))
    return dict(
        kind="g1-index-handoff-film",
        development=True,
        fps=FPS,
        frames=cursor + 294,
        audit_sha256=file_sha256(measured / "run.json"),
        parent_arm_sha256=run["parent_arm_sha256"],
        pulses_sha256=run["pulses_sha256"],
        deployed_policy_sha256=run["deployed_policy_sha256"],
        threshold_n=THRESHOLD_N,
        dt=run["dt"],
        tips=list(SUPPORT[:2]),
        labels=labels,
        samples=samples,
        chapters=chapters,
        groups=run["groups"],
    )


def cuts(view, c):
    """Match both local sections to the independently measured radial rays."""
    m, d = view.model, view.data
    hand = Surface(m, "right")
    panes = {}
    for j in (0, len(c.samples) - 1):
        d.qpos[:] = c.poses[j, c.focus]
        mj.mj_fwdPosition(m, d)
        for i in (0, 1):
            pad = m.geom(contact_name("right", SUPPORT[i])).id
            a = section(m, d, hand, pad, ball_radius=c.radius)
            np.testing.assert_allclose(
                [a.gap, a.collider_gap],
                [c.mesh[j, c.focus, i], c.gaps[j, c.focus, i]],
                atol=1e-5,
                rtol=0,
            )
            panes[j, i] = outline(a, 41, -0.35, size=(440, PHOTO[1]))
    return panes


def plot(dr, c, x, t, j):
    start, end = 730, 872
    width = PHOTO[0]
    limit = max(5, int(np.ceil(c.tips[..., :2].max() / 5)) * 5)

    def col(k):
        return x + round((width - 1) * k / (len(c.clock) - 1))

    dr.rectangle((x, start, x + width - 1, end), "#0c1a28")
    dr.rectangle((col(TAKE.start), start, col(TAKE.stop), end), "#213349")
    for k in (TAKE.start, DRIVE.start, DRIVE.stop):
        dr.line((col(k), start, col(k), end), SOFT)
    for i in (0, 1):
        y = c.tips[j, :, i]
        points = [
            (col(k), end - 3 - round((end - start - 6) * v / limit))
            for k, v in enumerate(y)
        ]
        dr.line(points, COLORS[i], 4, joint="curve")
        a, b = points[t]
        dr.ellipse((a - 6, b - 6, a + 6, b + 6), COLORS[i], INK, 1)
    dr.line((col(t), start - 3, col(t), end + 1), PALE, 2)
    text(dr, (x + 8, start + 18), f"{limit} N", 20, SOFT, "mono")
    for k, name in (
        (TAKE.start, "接力"),
        (DRIVE.start, "推球"),
        (DRIVE.stop, "推球窗结束"),
    ):
        text(dr, (col(k), 900), f"{name}   {c.clock[k]:g} ms", 20, SOFT, "cn", "mm")


def frame(camera, planes, sample, item, labels):
    c = camera.clip
    t, step, mode, _ = item
    picture = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(picture)
    title = "定格同一时刻，逐轮看食指" if mode == "training" else c.title
    text(dr, (40, 47), f"{sample + 1:02d}    {title}", 37)
    text(
        dr,
        (1024, 47),
        f"{c.spot.distance:.2f} m    电机延迟 {c.delay * FRAME_MS:g} ms",
        26,
        SOFT,
    )
    text(dr, (1880, 47), f"{c.clock[t]:g} ms", 35, PALE, "mono", "rm")
    for x, j, tint in zip(PANELS, (0, step), (AMBER, MINT), strict=True):
        text(dr, (x, 111), labels[j], 32, tint)
        status, color = state(c.tips[j, t, 0], c.mesh[j, t, 0])
        text(dr, (x + 896, 111), "右食指    " + status, 31, color, "cn", "rm")
        if mode == "section":
            for k in (0, 1):
                pos = x + k * 456
                picture.paste(planes[j, k], (pos, 144))
                dr.rounded_rectangle((pos + 8, 153, pos + 88, 194), 6, INK)
                text(dr, (pos + 48, 174), NAMES[k], 24, COLORS[k], "cn", "mm")
        else:
            picture.paste(camera.show(j, t, distance=0.323, count=2), (x, 144))
        columns = (207, 379, 545, 734, 890)
        for dx, label in zip(
            columns,
            ("法向力 N", "手模 mm", "碰撞体 mm", "滑速 mm/s", "摩擦占用"),
            strict=True,
        ):
            text(dr, (x + dx, 528), label, 23, SOFT, "cn", "rm")
        for k, row in enumerate(readings(c, t, j)):
            y = 581 + 53 * k
            text(dr, (x, y), NAMES[k], 27, COLORS[k])
            vals = [
                f"{row['force_n']:.3f}",
                f"{row['mesh_mm']:+.3f}" if row["mesh_mm"] is not None else "—",
                f"{row['gap_mm']:+.3f}",
                f"{row['speed_mm_s']:.1f}" if row["speed_mm_s"] is not None else "—",
                f"{row['utilization']:.1%}" if row["utilization"] is not None else "—",
            ]
            for dx, val in zip(columns, vals, strict=True):
                text(dr, (x + dx, y), val, 27, PALE, "mono", "rm")
        text(dr, (x, 696), "右手指力   ·   蓝色区间为推球前 22 毫秒", 21, SOFT)
        plot(dr, c, x, t, j)
        for k, (name, metric, unit) in enumerate(
            (
                ("连续接力", "lead_ms", "ms"),
                ("双指推球", "push_ms", "ms"),
                ("推球合计滑程", "push_path_mm", "mm"),
            )
        ):
            pos = x + (0, 285, 563)[k]
            value = c.scores[metric][j]
            text(dr, (pos, 965), name, 24, SOFT)
            number = f"{value:g}" if unit == "ms" else f"{value:.2f}"
            text(
                dr,
                (pos + (160 if k == 2 else 115), 965),
                f"{number} {unit}",
                27,
                tint,
                "mono",
            )
    dr.line((40, 1005, 1880, 1005), SLATE, 2)
    if mode == "section":
        note = "橙线为球面，白线为手模，蓝色为物理碰撞体。每根指尖沿自身法线剖开，网格间距 1 毫米。"
    else:
        note = "实心标记表示指尖力超过 0.1 牛。正间隙表示离球，负值表示几何重叠。连续接力从推球开始向前回数，最多 22 毫秒。"
    text(dr, (40, 1040), note, 23, SOFT)
    return picture


def comparison(info):
    img = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(img)
    text(dr, (50, 72), "推球前，食指何时分担压力", 50)
    text(dr, (1860, 72), "按实际电机延迟对齐", 28, SOFT, "cn", "rm")
    for x, (name, stages) in zip(PANELS, info["groups"].items(), strict=False):
        title = "标准站位" if name == "reference" else "扰动复测"
        text(dr, (x, 183), f"{title}    ·    {stages[0]['trials']} 球", 32)
        a, b = x + 650, x + 883
        text(dr, (a, 252), info["labels"][0], 27, AMBER, "cn", "rm")
        text(dr, (b, 252), info["labels"][-1], 27, MINT, "cn", "rm")
        values = (
            ("接力阶段双指承力均值 ms", "pair_ms", "mean", 2),
            ("紧接推球的双指时长均值 ms", "lead_ms", "mean", 2),
            ("右食指带载滑速峰值 mm/s", "index_peak_mm_s", "maximum", 1),
            ("右中指带载滑程均值 mm", "middle_path_mm", "mean", 3),
            ("推球 58 毫秒双指全程承力", "full_push", None, 0),
            ("推球最低指力 N", "push_floor_n", "minimum", 3),
            ("推球合计滑程均值 mm", "push_path_mm", "mean", 3),
            ("合规空心球", "valid_swishes", None, 0),
        )
        for k, (label, key, field, precision) in enumerate(values):
            y = 332 + 83 * k
            dr.line((x, y - 41, x + 892, y - 41), SLATE, 2)
            text(dr, (x, y), label, 27)
            for pos, row, tint in ((a, stages[0], AMBER), (b, stages[-1], MINT)):
                v = row["metrics"][key][field] if field else row[key]
                text(dr, (pos, y), f"{v:.{precision}f}", 31, tint, "mono", "rm")
    note = "初值及各轮沿用原瞄准参数。"
    if info["deployed_policy_sha256"]:
        note += "右栏是重校瞄准后的 ONNX 策略。"
    else:
        note += "这些完整投篮用于检查接力，尚未重校瞄准。"
    text(dr, (40, 1014), note + " 碰撞体与球的属性在同一次对照中保持不变。", 25, SOFT)
    return img


def render(
    teacher, pulses, measured, output, *, deployment=None, g1=None, preview=False
):
    report, clips = load(teacher, pulses, measured, deployment, g1=g1)
    info = movie_info(measured, report, clips)
    output.mkdir(parents=True, exist_ok=False)

    def frames():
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
                camera = Fingers(view, c, arena_spot=c.spot)
                planes = cuts(view, c)
                for item in schedule(c, i == 0):
                    t, j, mode, hold = item
                    if preview and (t != c.focus or mode == "training"):
                        continue
                    img = frame(camera, planes, i, item, info["labels"])
                    if not i and t == c.focus and mode == "pose":
                        img.save(output / "poster.jpg", quality=96)
                    if preview:
                        img.save(output / f"take-{i}-{mode}.jpg", quality=95)
                    else:
                        for _ in range(hold):
                            yield img
        summary = comparison(info)
        summary.save(output / "comparison.png")
        if not preview:
            for _ in range(info["frames"] - info["chapters"][-1]["frame"]):
                yield summary

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    if info != movie_info(measured, report, clips):
        raise ValueError("Measured handoff changed during movie")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "measured", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
