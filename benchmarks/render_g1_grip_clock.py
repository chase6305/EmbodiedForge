"""Show when one of the six supporting tips loses pressure within a fixed interval."""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
from audit_g1_grip_clock import FACTORS, SPAN
from g1_grip_clock_replay import load
from PIL import Image, ImageDraw
from render_g1_contact_section import outline
from render_g1_pickup_slip import detail
from render_g1_prepared import tip_sections
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_rise import FPS, SIZE
from render_g1_rise_progress import Fingers

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PHOTO = (896, 384)
PANELS = (40, 984)
SPAN_MS = round(1000 * DT * SPAN)
LABELS = ("原始训练", "更新后")
CARD_FRAMES = 314


def schedule(c):
    """Three film frames per native half-millisecond, plus two frozen views."""
    for t in range(len(c.clock)):
        yield t, "pose", 72 if t == c.focus else 3
        if t == c.focus:
            yield t, "section", 115


def status(force, gap):
    if force > THRESHOLD_N:
        return "承力", MINT
    if gap > 0:
        return "离球", AMBER
    return "贴面，指力偏低", AMBER


def intervals(native):
    """Half-open intervals on each native clock. Never resample a lost step."""
    result = []
    for f, values in zip(FACTORS, native, strict=True):
        if (
            values.shape != (2, SPAN * f)
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError("Incomplete native force trace")
        dt = 1000 * DT / f
        spans = []
        for series in values:
            cuts = np.flatnonzero(np.diff(np.r_[False, series <= THRESHOLD_N, False]))
            spans.append((dt * cuts.reshape(-1, 2)).tolist())
        result.append(
            dict(
                step_ms=dt,
                low_ms=spans,
                total_ms=(
                    dt * np.count_nonzero(values <= THRESHOLD_N, axis=1)
                ).tolist(),
                floor_n=values.min(axis=1).tolist(),
            )
        )
    return result


def reading(c, j, t):
    speed = float(np.linalg.norm(c.velocity[j, t])) * 1000
    mesh = c.mesh_mm[j, t]
    return dict(
        force_n=float(c.force[j, t]),
        gap_mm=float(c.gap_mm[j, t]),
        mesh_mm=float(mesh) if np.isfinite(mesh) else None,
        speed_mm_s=speed if c.force[j, t] > THRESHOLD_N else None,
    )


def movie_info(report, clips, labels=LABELS):
    cursor, chapters, samples = 0, [], []
    if len(labels) != 2 or not all(
        isinstance(s, str) and 1 <= len(s) <= 12 for s in labels
    ):
        raise ValueError("Need two short captions")
    for i, c in enumerate(clips):
        rows = []
        for t, mode, hold in schedule(c):
            title = (
                "接触截面"
                if mode == "section"
                else c.title
                if t == 0
                else "同一时刻"
                if t == c.focus
                else None
            )
            if title:
                chapters.append(dict(title=f"{i + 1} · {title}", frame=cursor))
            rows.append(
                dict(
                    frame=cursor,
                    mode=mode,
                    step=t,
                    ms=float(c.clock[t]),
                    before=reading(c, 0, t),
                    after=reading(c, 1, t),
                )
            )
            cursor += hold
        samples.append(
            dict(
                name=c.name,
                title=c.title,
                focus=c.focus,
                rows=rows,
                finger=c.finger,
                reserved=c.held,
                radius_m=c.radius,
                delay_ms=c.lag_ms,
                start_ms=c.start,
                native=intervals(c.native),
            )
        )
    chapters.append(dict(title="三种步长复测", frame=cursor))
    return dict(
        kind="g1-grip-clock-film",
        development=True,
        labels=list(labels),
        frames=cursor + CARD_FRAMES,
        fps=FPS,
        threshold_n=THRESHOLD_N,
        span_ms=SPAN_MS,
        samples=samples,
        chapters=chapters,
        **report,
    )


def review(info, clips):
    """Link the two views to one physics tick for the offline frame inspector."""
    shots, cuts = [], {}
    for i, (sample, c) in enumerate(zip(info["samples"], clips, strict=True)):
        rows = []
        for row in sample["rows"]:
            if row["mode"] == "section":
                cuts[str(i)] = row["frame"]
                continue
            values = []
            for j, key in enumerate(("before", "after")):
                reading = row[key]
                values.append(
                    dict(
                        finger_n=reading["force_n"],
                        min_tip_n=float(c.tips[j, row["step"]].min()),
                        normal_mm=reading["mesh_mm"],
                        collider_mm=reading["gap_mm"],
                    )
                )
            rows.append(dict(frame=row["frame"], ms=row["ms"], values=values))
        shots.append(
            dict(
                name=c.name,
                finger=c.finger,
                focus=c.focus,
                lead=c.focus_stage,
                title=c.title,
                reserved=c.held,
                start_ms=c.start,
                step_ms=1000 * DT / 4,
                native=sample["native"],
                rows=rows,
            )
        )
    return dict(
        samples=shots,
        summary=info["chapters"][-1]["frame"],
        sections=cuts,
        threshold=info["threshold_n"],
        labels=info["labels"],
    )


def sections(c, g1):
    profiles = tip_sections(c, g1)
    heights = [v for s in profiles for v in (0, s.collider_gap, s.collider_gap - s.gap)]
    hi, lo = max(heights), min(heights)
    scale = min(240.0, (PHOTO[1] - 95) / max(hi - lo, 1e-6))
    planes = []
    for j, sample in enumerate(profiles):
        np.testing.assert_allclose(
            [sample.gap, sample.collider_gap],
            [c.mesh_mm[j, c.focus], c.gap_mm[j, c.focus]],
            atol=1e-5,
            rtol=0,
        )
        planes.append(outline(sample, scale, (hi + lo) / 2, size=PHOTO))
    return planes


def bars(dr, x, native, j, at):
    left, right = x + 124, x + 739
    scale = (right - left) / SPAN_MS
    text(dr, (x, 705), "物理步长", 22, SOFT)
    text(dr, (x + 896, 705), "累计低载", 22, SOFT, "cn", "rm")
    for tick in (0, 50, 100, SPAN_MS):
        text(dr, (left + tick * scale, 705), f"{tick} ms", 19, SOFT, "mono", "mm")
    for k, a in enumerate(native):
        y = 761 + 59 * k
        text(dr, (x, y), f"{a['step_ms']:g} ms", 25, PALE, "mono")
        dr.rectangle((left, y - 11, right, y + 11), fill="#24675f")
        for first, last in a["low_ms"][j]:
            dr.rectangle(
                (left + first * scale, y - 11, left + last * scale - 1, y + 11),
                fill=AMBER,
            )
        total = a["total_ms"][j]
        text(
            dr,
            (x + 896, y),
            f"{total:g} ms",
            27,
            AMBER if total else MINT,
            "mono",
            "rm",
        )
    if 0 <= at < SPAN_MS:
        p = left + scale * at
        dr.line((p, 733, p, 906), PALE, 2)
        dr.polygon([(p - 7, 729), (p + 7, 729), (p, 739)], PALE)


def frame(camera, planes, sample, i, t, mode, labels):
    c = camera.clip
    picture = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(picture)
    text(dr, (40, 47), f"{i + 1:02d}    {c.title}    ·    {c.finger}", 36)
    tag = "保留复测" if c.held else "开发样本"
    text(dr, (1012, 47), f"{tag}    {c.name}", 26, SOFT)
    text(dr, (1880, 47), f"{c.clock[t]:g} ms", 35, PALE, "mono", "rm")
    for j, (x, tint) in enumerate(zip(PANELS, ("#9bc8ff", MINT), strict=True)):
        text(dr, (x, 110), labels[j], 31, tint)
        row = reading(c, j, t)
        label, color = status(row["force_n"], row["gap_mm"])
        text(dr, (x + 896, 110), label, 29, color, "cn", "rm")
        img = planes[j] if mode == "section" else detail(camera, j, t)
        picture.paste(img, (x, 144))
        for col, (name, key, fmt) in enumerate(
            (
                ("指尖法向力  N", "force_n", ".3f"),
                ("手模间隙  mm", "mesh_mm", "+.3f"),
                ("碰撞体间隙  mm", "gap_mm", "+.3f"),
                ("滑速  mm/s", "speed_mm_s", ".1f"),
            )
        ):
            pos = x + (0, 206, 433, 707)[col]
            text(dr, (pos, 569), name, 23, SOFT)
            value = row[key]
            text(
                dr,
                (pos, 620),
                format(value, fmt) if value is not None else "—",
                36,
                color if col == 0 else PALE,
                "mono",
            )
        dr.line((x, 662, x + 896, 662), SLATE, 2)
        bars(dr, x, sample["native"], j, c.clock[t] - c.start)
        text(dr, (x, 954), "六指同时承力", 24, MINT)
        text(dr, (x + 222, 954), "任一指低载", 24, AMBER)
        text(
            dr,
            (x + 896, 954),
            f"固定时段   {c.start:g} 至 {c.start + SPAN_MS:g} 毫秒",
            23,
            SOFT,
            "cn",
            "rm",
        )
    dr.line((40, 997, 1880, 997), SLATE, 2)
    note = (
        "橙线为球面，白线为可见手模，蓝色为碰撞体。沿指尖法线剖开，网格间距 1 毫米。负间隙表示几何重叠。"
        if mode == "section"
        else "画面每步 0.5 毫秒。大圈标出当前手指，实心点表示指力超过 0.1 牛。下方三行分别使用三种步长独立仿真。"
    )
    text(dr, (40, 1040), note, 24, SOFT)
    return picture


def comparison(info):
    picture = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(picture)
    text(dr, (73, 106), "固定同一段持球时间，再看六根手指", 50)
    text(
        dr,
        (75, 201),
        f"复测 {info['shots']:,} 个高风险起手。沿用每球原来的 {SPAN_MS} 毫秒，任一步有一根指尖不超过 0.1 牛就计入低载。",
        30,
        SOFT,
    )
    columns = (330, 615, 886, 1154, 1430, 1808)
    headers = ("仿真步长", *info["labels"], "恢复", "新增", "最长累计低载")
    for x, title in zip(columns, headers, strict=True):
        text(dr, (x, 338), title, 27, SOFT, "cn", "rm")
    for k, row in enumerate(info["summary"]):
        y = 456 + k * 137
        dr.line((82, y - 68, 1824, y - 68), SLATE, 2)
        a, b = row["failed"]
        old, new = row["maximum_ms"]
        vals = (
            f"{row['step_ms']:g} ms",
            str(a),
            str(b),
            str(row["recovered"]),
            str(row["added"]),
            f"{old:g} → {new:g} ms",
        )
        for x, s, color in zip(
            columns,
            vals,
            (PALE, "#9bc8ff", MINT, MINT, AMBER if row["added"] else PALE, PALE),
            strict=True,
        ):
            text(dr, (x, y), s, 37, color, "mono", "rm")
    dr.line((82, 807, 1824, 807), SLATE, 2)
    text(
        dr,
        (82, 888),
        "每行独立统计低载的起手数，同一球可能出现在多行。末列取单球在固定时段内的累计低载时间最大值。",
        27,
    )
    text(
        dr,
        (82, 966),
        "这是手指接触的开发复测。短暂低载仍可能贴着球，不能据此判定脱手或推算投篮命中率。",
        26,
        SOFT,
    )
    return picture


def render(
    initial,
    anchor,
    before,
    after,
    reserve,
    output,
    *,
    labels=LABELS,
    g1=None,
    preview=False,
):
    report, clips = load(initial, anchor, before, after, reserve, g1=g1)
    info = movie_info(report, clips, labels)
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
                camera = Fingers(view, c, side=c.side)
                planes = sections(c, g1)
                for t, mode, hold in schedule(c):
                    if preview and t != c.focus:
                        continue
                    img = frame(camera, planes, info["samples"][i], i, t, mode, labels)
                    if not i and t == c.focus and mode == "pose":
                        img.save(output / "poster.jpg", quality=96)
                    if preview:
                        img.save(output / f"take-{i}-{mode}.jpg", quality=95)
                    else:
                        for _ in range(hold):
                            yield img
        card = comparison(info)
        card.save(output / "comparison.png")
        if not preview:
            for _ in range(CARD_FRAMES):
                yield card

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    if info != movie_info(
        *load(initial, anchor, before, after, reserve, g1=g1), labels=labels
    ):
        raise ValueError("Pickup clock changed during movie")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "anchor", "before", "after", "reserve", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--labels", nargs=2, default=LABELS)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
