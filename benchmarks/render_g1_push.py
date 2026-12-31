"""Replay measured right-hand load transfer on two G1 policies, frame by frame.

Use the three largest challenges in a paired report and also show the
largest rise in peak load. Selection and per-finger data are saved with
the film. No changes to simulation or interpolation between trajectories.
"""

import argparse
import json
import shutil
from contextlib import closing
from functools import partial
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from evaluate_g1_drive_transfer import LABELS, verified_pairs
from g1_finger_loads import PUSH, THRESHOLD_N
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, PLOT, outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS, contact_name
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT, MIDDLE_CAPSULE_SHA256
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
IMAGE = (900, 552)
FPS = 50
FIRST, LAST = 175, 283
TIPS = ("index", "middle")
COLORS = ("#7ccafa", AMBER)
CAPTIONS = ("食指", "中指")
REASONS = (
    "原策略双指共同受力最短",
    "原策略单指峰值最高",
    "新策略单指峰值最高",
    "单指峰值上升最多",
)


def choices(path):
    """Select cases before examining video. Resolve ties by the trial order."""
    entries = []
    with path.open() as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            old, new = (row["digits"][name] for name in LABELS)
            peak, big = old["right_peak_digit_n"], new["right_peak_digit_n"]
            entries.append((i, (-old["push_pair_ms"], peak, big, big - peak)))
    if not entries:
        raise ValueError("No paired shots")
    selected = {}
    for j in range(4):
        i, values = max(entries, key=lambda pair: pair[1][j])
        if j == 3 and values[j] <= 0:
            continue
        selected.setdefault(i, []).append(j)
    return selected


def signals(view, results, trial):
    start = trial["delay"] + FIRST
    ticks = np.arange(start, start + LAST - FIRST + 1)
    nominal = slice(PUSH[0] - FIRST, PUSH[1] - FIRST)
    model, data = view.model, view.data
    right = Surface(model, "right")
    ids = [model.geom(contact_name("right", tip)).id for tip in TIPS]
    radius = trial.get("radius", BALL_RADIUS)
    panes = []
    for shot in results:
        clip = Recording(
            dict(court="arena", form="adaptive"),
            [shot.metrics],
            shot.states[None],
            shot.commands[None],
            shot.net[None],
            shot.hand_region_loads_n[None],
        )
        load = shot.hand_patch_loads_n[ticks, 1][
            :, [list(PATCHES).index(t) for t in TIPS]
        ]
        regions = shot.hand_region_loads_n[ticks, 1][
            :, [REGIONS.index(t) for t in TIPS]
        ]
        np.testing.assert_allclose(load, regions, rtol=1.0e-6, atol=1.0e-6)
        gaps = np.empty_like(load, dtype=float)
        centers = np.empty((*load.shape, 3))
        for q, k in enumerate(ticks):
            ball = shot.states[k, 36:39]
            data.qpos[:] = shot.states[k, : model.nq]
            mj.mj_fwdPosition(model, data)
            for j, g in enumerate(ids):
                centers[q, j] = data.geom_xpos[g]
                gaps[q, j] = radial_gap(
                    model, data, right.geom, g, ball, ball_radius=radius
                )
        if not np.isfinite(gaps).all() or (gaps[load > 1.0e-6] > 1.0e-4).any():
            raise ArithmeticError("A loaded patch is separated from the visible mesh")
        active = (load[nominal] >= THRESHOLD_N).all(-1)
        panes.append(
            dict(
                clip=clip,
                centers=centers,
                gap=gaps,
                load=load,
                peak=float(load.max()),
                together=int(active.sum()) * int(DT * 1000),
            )
        )
    return panes


def focus(panes, reason):
    if reason == 0:
        window = slice(PUSH[0] - FIRST, PUSH[1] - FIRST)
        before, after = (pane["load"][window].min(1) for pane in panes)
        missing = before < THRESHOLD_N
        if missing.any():
            return window.start + int(np.where(missing, after, -1).argmax())
        return window.start + int(before.argmin())
    trace = panes[0 if reason == 1 else 1]["load"]
    return int(trace.max(1).argmax())


def graph(draw, x, load, gap, q, limit):
    x0, x1 = x + 116, x + 513

    def at(j):
        return round(x0 + (x1 - x0) * j / (len(load) - 1))

    draw.rounded_rectangle(
        (at(PUSH[0] - FIRST), 795, at(PUSH[1] - 1 - FIRST), 960), 5, fill="#15373f"
    )
    text(draw, (x + 8, 764), "右手", 23, SOFT)
    text(draw, (x0, 764), "推球时段", 22, MINT)
    text(draw, (x1, 764), f"0 – {limit} N", 21, SOFT, "mono", "rm")
    text(draw, (x + 675, 764), "法向力  N", 24, SOFT, anchor="rm")
    text(draw, (x + 885, 764), "表面间隙  mm", 24, SOFT, anchor="rm")
    for j, (name, color) in enumerate(zip(CAPTIONS, COLORS, strict=True)):
        y = 829 + j * 90
        active = load[q, j] >= THRESHOLD_N
        text(draw, (x + 7, y), name, 28, PALE)
        draw.ellipse(
            (x + 79, y - 8, x + 95, y + 8),
            outline=color,
            fill=color if active else INK,
            width=2,
        )
        points = [
            (at(k), round(y + 28 - f / limit * 59)) for k, f in enumerate(load[:, j])
        ]
        draw.line((x0, y + 28, x1, y + 28), SLATE, 2)
        draw.line(points, "#476477", 3, joint="curve")
        if q:
            draw.line(points[: q + 1], color, 3, joint="curve")
        a, b = points[q]
        draw.line((a, y - 34, a, y + 32), PALE, 1)
        draw.ellipse((a - 5, b - 5, a + 5, b + 5), fill=color)
        text(
            draw,
            (x + 675, y),
            f"{load[q, j]:.2f}",
            32,
            color if active else SOFT,
            "mono",
            "rm",
        )
        text(draw, (x + 885, y), f"{gap[q, j]:+.2f}", 32, PALE, "mono", "rm")


def draw_pair(view, trial, panes, q, caption, held, limit):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    tick = q + FIRST + trial["delay"]
    center = np.mean([p["centers"][q].mean(0) for p in panes], axis=0)
    center[2] -= 0.009
    spot = Spot(**trial["spot"])
    camera = (np.rad2deg(spot.yaw) + 46, -11, 0.399, center)
    text(draw, (39, 51), "指尖推球", 42)
    text(draw, (264, 52), caption, 28, MINT)
    text(
        draw,
        (1132, 51),
        f"{spot.distance:.1f} 米    球半径 {trial.get('radius', BALL_RADIUS) * 1000:.2f} mm    延迟 {trial['delay'] * 2} ms",
        25,
        SOFT,
        anchor="mm",
    )
    text(draw, (1640, 52), "定格" if held else "0.1×", 26, SOFT, anchor="rm")
    text(draw, (1878, 51), f"{round(1000 * DT * tick):03d} ms", 34, PALE, "mono", "rm")
    draw.line((40, 94, 1877, 94), SLATE, 2)
    for j, (p, x) in enumerate(zip(panes, (40, 978), strict=True)):
        tint = (AMBER, MINT)[j]
        text(draw, (x + 6, 135), ("原策略", "新策略")[j], 29, tint)
        text(
            draw,
            (x + 439, 135),
            f"双指共同受力  {p['together']} / 58 ms",
            25,
            PALE,
            anchor="mm",
        )
        text(draw, (x + 893, 135), f"单指峰值 {p['peak']:.1f} N", 26, PALE, anchor="rm")
        photo = Image.fromarray(view.frame(p["clip"], tick, [0], camera=camera))
        if held:
            overlay = ImageDraw.Draw(photo)
            for pt, color in zip(p["centers"][q], COLORS, strict=True):
                a, b = view.project(pt)
                for pen, width in [(INK, 7), (color, 4)]:
                    overlay.ellipse(
                        (a - 11, b - 11, a + 11, b + 11), outline=pen, width=width
                    )
        img.paste(photo, (x, 175))
        graph(draw, x, p["load"], p["gap"], q, limit)
    draw.line((40, 989, 1878, 989), SLATE, 2)
    text(draw, (40, 1032), "圆环标出指尖投影。实心点表示法向力达到 0.1 N。", 23, SOFT)
    text(
        draw,
        (1877, 1032),
        "沿接触方向测量手模与球面。正值为间隙，负值为软接触重叠。",
        23,
        SOFT,
        anchor="rm",
    )
    return img


def cross_sections(frame, view, trial, panes, q):
    """At the held step compare the actual mesh, collision cap and ball."""
    img = frame.copy()
    draw = ImageDraw.Draw(img)
    model, data = view.model, view.data
    tick = q + FIRST + trial["delay"]
    right = Surface(model, "right")
    ids = [model.geom(contact_name("right", tip)).id for tip in TIPS]
    radius = trial.get("radius", BALL_RADIUS)
    samples = []
    for p in panes:
        data.qpos[:] = p["clip"].states[0, tick, : model.nq]
        mj.mj_fwdPosition(model, data)
        shapes = [section(model, data, right, g, ball_radius=radius) for g in ids]
        np.testing.assert_allclose([s.gap for s in shapes], p["gap"][q], atol=1.0e-6)
        samples.append(shapes)
    heights = [
        v
        for both in samples
        for s in both
        for v in (0.0, s.collider_gap, s.collider_gap - s.gap)
    ]
    lo, hi = min(heights), max(heights)
    scale = min(62.0, (PLOT[1] - 70) / max(hi - lo, 1.0e-8))
    focus = (hi + lo) * 0.5
    for x, both in zip((40, 978), samples, strict=True):
        draw.rectangle((x, 175, x + IMAGE[0], 175 + IMAGE[1]), fill=INK)
        for j, s in enumerate(both):
            y = 186 + 276 * j
            img.paste(outline(s, scale, focus), (x + 172, y))
            text(draw, (x + 7, y + 44), CAPTIONS[j], 32, COLORS[j])
            text(draw, (x + 7, y + 114), "碰撞体间隙", 23, SOFT)
            text(draw, (x + 7, y + 164), f"{s.collider_gap:+.2f}", 31, BLUE, "mono")
            text(draw, (x + 7, y + 204), "mm", 21, SOFT, "mono")
    draw.rectangle((0, 995, SIZE[0], SIZE[1]), fill=INK)
    for j, (name, color) in enumerate(
        zip(
            ("篮球表面", "可见手模", "指尖碰撞体", "表面间隙"),
            (AMBER, PALE, BLUE, MINT),
            strict=True,
        )
    ):
        x = 43 + j * 236
        draw.line((x, 1032, x + 38, 1032), color, 5)
        text(draw, (x + 54, 1032), name, 23, PALE)
    text(
        draw,
        (1877, 1032),
        "沿接触法线等比例剖切。负值表示软接触重叠，正值表示分离。",
        23,
        SOFT,
        anchor="rm",
    )
    return img, samples


def render(root, output, previous=None, report_name="holdout", g1=None, preview=False):
    selection = choices(root / report_name / "pairs.jsonl")
    report, cases = verified_pairs(
        root, list(selection), previous=previous, report_name=report_name
    )
    output.mkdir(parents=True, exist_ok=False)
    holds = (24, 65, 22)
    cut_hold = 143
    chapters = []

    def frames():
        start = 0
        for index, trial, shots in cases:
            reasons = selection[index]
            title = " · ".join(REASONS[j] for j in reasons)
            print("Case", index, title, flush=True)
            with closing(
                View(
                    g1,
                    *IMAGE,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    middle_capsule=report["current"]["court_sha256"]
                    == MIDDLE_CAPSULE_SHA256,
                    ball_radius=trial.get("radius", BALL_RADIUS),
                )
            ) as view:
                panes = signals(view, shots, trial)
                q = focus(panes, reasons[0])
                limit = max(10, 5 * int(np.ceil(max(p["peak"] for p in panes) / 5)))
                first = FIRST + trial["delay"]
                chapters.append(
                    dict(
                        index=index,
                        title=title,
                        trial=trial,
                        first_tick=first,
                        last_tick=first + LAST - FIRST,
                        start_frame=start,
                        focus_frame=start + holds[0] + q,
                        focus_tick=first + q,
                        limit_n=limit,
                        **{
                            label: dict(
                                push_pair_ms=p["together"],
                                peak_n=p["peak"],
                                force_n=p["load"].tolist(),
                                visible_mesh_gap_mm=p["gap"].tolist(),
                            )
                            for p, label in zip(panes, LABELS, strict=True)
                        },
                    )
                )
                still = draw_pair(view, trial, panes, q, title, True, limit)
                detail, shapes = cross_sections(still, view, trial, panes, q)
                chapters[-1]["section_frame"] = start + holds[0] + q + 1 + holds[1]
                for label, both in zip(LABELS, shapes, strict=True):
                    chapters[-1][label]["focus_collider_gap_mm"] = [
                        s.collider_gap for s in both
                    ]
                if preview:
                    detail.save(output / f"{index}-section.jpg", quality=96)
                    for k in (0, q, PUSH[1] - 1 - FIRST, LAST - FIRST):
                        draw_pair(view, trial, panes, k, title, k == q, limit).save(
                            output / f"{index}-{first + k}.jpg", quality=96
                        )
                    continue
                show = partial(
                    draw_pair, view, trial, panes, caption=title, limit=limit
                )
                for k in range(LAST - FIRST + 1):
                    if k == 0:
                        yield from [show(k, held=True)] * holds[0]
                    yield show(k, held=False)
                    if k == q:
                        if start == 0:
                            still.save(output / "poster.jpg", quality=96)
                            detail.save(output / "section.jpg", quality=96)
                        yield from [still] * holds[1]
                        yield from [detail] * cut_hold
                yield from [show(LAST - FIRST, held=True)] * holds[2]
                start += LAST - FIRST + 1 + sum(holds) + cut_hold

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-push-fingers",
            fps=FPS,
            dt=DT,
            chapters=chapters,
            extra_hold_frames=holds,
            section_frames=cut_hold,
            frames=len(chapters) * (LAST - FIRST + 1 + sum(holds) + cut_hold),
            digits=TIPS,
            threshold_n=THRESHOLD_N,
            push_ticks=PUSH,
            report=report_name,
            pairs_sha256=report["pairs_sha256"],
            previous_sha256=report[LABELS[0]]["policy_sha256"],
            policy_sha256=report[LABELS[1]]["policy_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--report-name", default="holdout")
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
