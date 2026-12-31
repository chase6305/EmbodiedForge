"""Render every accepted APG wrist update with two replayed training examples."""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import record_g1_rise as progress
from audit_g1_rise import metrics
from audit_g1_wrist_clearance import WristTrace, verify_guard
from g1_ball_trials import paired
from g1_lift_storage import verify_samples
from g1_rise_design import PRE, START, STEPS
from g1_support_sensors import GUARDS, TIPS, housing_gap_mm, patch_forces
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, MS, NAMES, SIZE
from render_g1_wrist_clearance import PHOTO, WristPair

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name, nearest_cap
from embodiedforge.basketball.motion import SPOTS, place
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def read(path):
    return json.loads(path.read_bytes())


def load(initial, update, measured):
    """Bind the film to its teacher, optimizer and force records."""
    source = initial / "deploy/court.xml"
    teacher = read(initial / "deploy/manifest.json")
    train = read(initial / "train/run.json")
    weights, fit = progress.snapshots(update, source, train["lift_sha256"])
    report = read(measured / "run.json")
    if (
        report["kind"] != "g1-rise-progress"
        or report["population"] != "training"
        or report["dt"] != DT
        or report["threshold_n"] != THRESHOLD_N
        or report["shots"] != fit["shots"]
        or report["court_sha256"] != teacher["court_sha256"]
        or report["court_sha256"] != fit["court_sha256"]
        or report["teacher_policy_sha256"] != teacher["policy_sha256"]
        or report["teacher_policy_sha256"] != fit["teacher_policy_sha256"]
        or report["teacher_policy_sha256"]
        != file_sha256(initial / "deploy/policy.onnx")
        or report["pairs_sha256"] != fit["pairs_sha256"]
        or report["pairs_sha256"] != train["pairs_sha256"]
        or report["update_sha256"] != file_sha256(update / "run.json")
    ):
        raise ValueError("Mismatched rise progress and deployment")
    verify_samples(measured / "metrics.npy", report["metrics_sha256"])
    records = np.load(measured / "metrics.npy", allow_pickle=False)
    if (
        progress.epochs(records, fit) != report["history"]
        or progress.select(records) != report["selected"]
    ):
        raise ValueError("Inconsistent selection or training statistics")
    entries = [(case, slot) for case in fit["cases"] for slot in case["slots"]]
    clips = {}
    for name, index in report["selected"].items():
        case, slot = entries[index]
        if case["kind"] == "paired":
            i = case["profile"]
            rows = paired(source, i, lift=weights[0])
            trial = cases.paired_group(rows, i, nominal=case["nominal"])
        else:
            trial = cases.training_trial(None, case)
        factor = progress.substeps(fit, case)
        blocks = []
        for model, lag, ctrl, states, raw in progress.replay(
            source, trial, [slot], weights, factor=factor
        ):
            levels = metrics(
                model, np.repeat(lag, len(ctrl)), ctrl, states, raw, factor
            )
            # Each image shows the incoming pose at a motor tick. The
            # lower plots use every native substep, including in-between peaks.
            start = START + int(lag[0])
            t = np.arange(start, start + STEPS)
            blocks.append(
                (states[:, t * factor - 1], ctrl[:, t], raw[:, t * factor], levels)
            )
        for field in records.dtype.names:
            np.testing.assert_allclose(
                np.concatenate([v[3][field] for v in blocks]),
                records[field][:, index],
                atol=1e-6,
                rtol=1e-8,
            )
        x, u, sensor = [np.concatenate([v[i] for v in blocks]) for i in range(3)]
        pad = patch_forces(sensor)
        number = f"{case['profile']:04d} · {slot:02d}"
        if case["kind"] == "corner":
            label = "边界 " + number
        else:
            label = ("标称 " if case["nominal"] else "变径 ") + number
        if factor > 1:
            label += f" · {MS / factor:g} ms"
        trace = SimpleNamespace(
            poses=x[..., 1 : model.nq + 1],
            tips=pad[..., TIPS],
            start=start,
            label=label,
            radius=float(model.geom("ball").size[0]),
        )
        if name == "wrist":
            gaps = housing_gap_mm(model, x, sensor)
            plates = [GUARDS.index(contact_name(s, "plate_guard")) for s in SIDES]
            guard = plates[int(gaps[:2, :, plates].min((0, 1)).argmin())]
            gap, force = verify_guard(model, x, u, guard)
            np.testing.assert_allclose(gap, gaps[..., guard], atol=1e-6, rtol=0)
            normal = pad[..., len(PATCHES) :].reshape(gaps.shape)
            np.testing.assert_allclose(force, normal[..., guard], atol=2e-6, rtol=2e-6)
            trace.wrist = WristTrace(
                start,
                SIDES[plates.index(guard)],
                trace.poses,
                gap,
                force,
                trace.tips,
                gap.min(1),
                force.max(1),
                radius=trace.radius,
                delay=start - START,
            )
            trace.focus = trace.wrist.focus
        else:
            f = trace.tips[:, PRE:, 1]
            ring_only = (f[0, :, 2] > THRESHOLD_N) & (
                f[0, :, :2].sum(-1) <= THRESHOLD_N
            )
            shared = f[-1, :, 1:].min(-1)
            trace.focus = (
                PRE + int(np.argmax(np.where(ring_only, shared, -1)))
                if ring_only.any()
                else PRE + int(np.argmax(shared))
            )
        clips[name] = trace
    return report, clips


def schedule(count, wrist, finger):
    """During the update sweep both views stop at their own fixed incoming pose."""
    if count < 3 or not (0 <= wrist < STEPS and PRE <= finger < STEPS):
        raise ValueError("Invalid rise schedule")
    for j in range(count):
        if j not in (0, 1, count - 1):
            yield j, wrist, finger, 2, 72 if j in (2, 4) else 39
            continue
        for k in range(STEPS):
            hold = (
                62
                if k == wrist
                else 64
                if k == finger
                else 16
                if k in (0, STEPS - 1)
                else 1
            )
            yield j, k, k, 0, hold
            if k == wrist:
                yield j, k, k, 1, 45
                yield j, k, k, 2, 68


def name(j):
    return "原动作" if j == 0 else "优化初值" if j == 1 else f"第 {j - 1} 轮"


def timeline(count, clips):
    frame, chapters = 0, []
    for j, a, b, mode, hold in schedule(
        count, clips["wrist"].focus, clips["finger"].focus
    ):
        if hold > 16:
            label = (
                "换指"
                if a == b == clips["finger"].focus and mode == 0
                else ("腕板", "碰撞体", "剖面")[mode]
            )
            chapters.append(
                dict(
                    index=j,
                    frame=frame,
                    ticks=[a, b],
                    mode=mode,
                    hold=hold,
                    title=f"{name(j)} · {label}",
                )
            )
        frame += hold
    return chapters, frame


def movie_info(update, measured, report, clips):
    chapters, length = timeline(len(report["history"]), clips)
    return dict(
        kind="g1-rise-progress-film",
        population="training",
        fps=FPS,
        frames=length,
        progress_sha256=file_sha256(measured / "run.json"),
        update_sha256=file_sha256(update / "run.json"),
        teacher_policy_sha256=report["teacher_policy_sha256"],
        court_sha256=report["court_sha256"],
        shots=report["shots"],
        chapters=chapters,
        selected=report["selected"],
        wrist=clips["wrist"].wrist.side,
        focus={
            key: dict(start=clip.start, tick=clip.start + clip.focus, label=clip.label)
            for key, clip in clips.items()
        },
    )


class Fingers:
    def __init__(self, view, clip, *, side=1, arena_spot=None):
        self.side = side
        self.view = view
        self.clip = clip
        if arena_spot is None:
            self.spot = SPOTS[5]
            q = np.array([[place(x, self.spot) for x in row] for row in clip.poses])
            self.tips = clip.tips[:, :, side]
        else:
            # Full arena snapshots are already in world coordinates.
            self.spot = arena_spot
            q = clip.poses
            self.tips = clip.tips
        if self.tips.shape != (*q.shape[:2], len(SUPPORT)):
            raise ValueError("Expected three fingertip loads on every rendered pose")
        self.motion = SimpleNamespace(states=q)
        m, d = view.model, view.data
        ids = [m.geom(contact_name(SIDES[side], key)).id for key in SUPPORT]
        self.points = np.empty((*q.shape[:2], 3, 3))
        for j, t in np.ndindex(q.shape[:2]):
            d.qpos[:] = q[j, t]
            mj.mj_fwdPosition(m, d)
            ball = q[j, t, 36:39]
            for h, i in enumerate(ids):
                pos = nearest_cap(m, d, i, ball)
                self.points[j, t, h] = pos
                if (
                    self.tips[j, t, h] > THRESHOLD_N
                    and np.linalg.norm(pos - ball)
                    > clip.radius + m.geom_size[i, 0] + 1e-7
                ):
                    raise ArithmeticError("Loaded tip outside the collision surface")

    def show(self, j, t, *, distance=0.295, count=3):
        view = self.view
        centre = self.points[:, t].mean((0, 1)) + [0, 0, -0.013]
        camera = (self.spot.angle + (47 if self.side else 240), -13, distance, centre)
        img = Image.fromarray(
            view.frame(self.motion, t, [j], camera=camera, draw_net=False)
        )
        dr = ImageDraw.Draw(img)
        for h, point in enumerate(self.points[j, t, :count]):
            a, b = view.project(point)
            for width, color in ((7, INK), (3, COLORS[h])):
                dr.ellipse((a - 11, b - 11, a + 11, b + 11), outline=color, width=width)
            if self.tips[j, t, h] > THRESHOLD_N:
                dr.ellipse((a - 4, b - 4, a + 4, b + 4), fill=COLORS[h])
        return img


def trend(
    dr,
    x,
    title,
    unit,
    values,
    j,
    color,
    *,
    limit=None,
    low=False,
    digits=None,
    warm_start=False,
):
    left, right, top, bottom = x + 10, x + 418, 827, 945
    numbers = np.array(values)
    lo, hi = numbers.min(), numbers.max()
    if limit is not None:
        lo, hi = min(limit, lo), max(limit, hi)
    span = max(hi - lo, 1e-5)
    X = np.linspace(left, right, len(numbers))
    Y = bottom - (bottom - top) * (numbers - lo) / span
    value = values[j]
    if digits is None:
        digits = 3 if unit == "mm" else 1
    warn = limit is not None and (value <= limit if low else value >= limit)
    text(dr, (x + 10, 775), title, 24, SOFT)
    text(
        dr,
        (right, 775),
        f"{value:.{digits}f} {unit}",
        25,
        RED if warn else color,
        "mono",
        "rm",
    )
    dr.rectangle((left, top - 6, right, bottom + 6), fill="#0e2031")
    if limit is not None:
        y = bottom - (bottom - top) * (limit - lo) / span
        dr.line((left, y, right, y), fill="#944956", width=2)
    dr.line((X[j], top - 6, X[j], bottom + 6), fill=SOFT, width=1)
    pairs = list(zip(X, Y, strict=True))
    dr.line(pairs, fill="#40546a", width=3)
    if j:
        dr.line(pairs[: j + 1], fill=color, width=4)
    dr.ellipse(
        (X[j] - 6, Y[j] - 6, X[j] + 6, Y[j] + 6), fill=color, outline=INK, width=2
    )
    first = 1 if warm_start else 0
    text(dr, (left, 975), name(first), 19, SOFT)
    text(dr, (right, 975), name(first + len(values) - 1), 19, SOFT, anchor="rm")


def frame(report, clips, views, item):
    j, a, b, mode, hold = item
    wrist, hand = clips["wrist"], clips["finger"]
    w = wrist.wrist
    row = report["history"][j]
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (40, 52), "APG 举球训练", 41)
    text(dr, (405, 54), name(j), 34, MINT)
    text(
        dr,
        (970, 53),
        f"{report['shots']} 次训练起手    同一批条件逐轮重放",
        26,
        SOFT,
        anchor="mm",
    )
    text(
        dr,
        (1875, 53),
        "固定两个样本的姿态时刻" if a != b else "定格" if hold > 1 else "0.1× 慢放",
        27,
        AMBER,
        anchor="rm",
    )
    dr.line((40, 95, 1878, 95), fill=SLATE, width=2)
    side = "左" if w.side == "left" else "右"
    for x, clip, t, title in (
        (40, wrist, a, side + "腕板"),
        (980, hand, b, "右手指尖"),
    ):
        text(dr, (x + 3, 138), title, 30, PALE)
        text(dr, (x + 229, 138), clip.label, 24, SOFT)
        text(dr, (x + 896, 138), f"{(clip.start + t) * MS} ms", 28, PALE, "mono", "rm")
    image.paste(views[0].show(j, a, mode), (40, 172))
    image.paste(views[1].show(j, b), (980, 172))
    gap, force = w.gap[j, a], w.normal[j, a]
    tone = MINT if gap >= 0 else RED
    text(dr, (44, 700), "腕板间隙", 25, SOFT)
    text(dr, (229, 700), f"{gap:+.3f} mm", 29, tone, "mono")
    text(dr, (519, 700), "法向力", 25, SOFT)
    text(dr, (810, 700), f"{force:.2f} N", 29, tone, "mono", "rm")
    for h, (label, v) in enumerate(zip(NAMES, hand.tips[j, b, 1], strict=True)):
        x = 983 + 311 * h
        text(dr, (x, 700), label, 26, COLORS[h])
        text(
            dr,
            (x + 269, 700),
            f"{v:.2f} N",
            28,
            PALE if v > THRESHOLD_N else SOFT,
            "mono",
            "rm",
        )
    dr.line((40, 738, 1878, 738), fill=SLATE, width=2)

    def column(key, kind, scale=1):
        return [r["metrics"][key][kind] * scale for r in report["history"]]

    trend(
        dr,
        40,
        "最小腕壳间隙",
        "mm",
        column("min_guard_mm", "min"),
        j,
        MINT,
        limit=0,
        low=True,
    )
    trend(
        dr,
        510,
        "电机请求峰值",
        "%",
        column("peak_demand", "max", 100),
        j,
        AMBER,
        limit=100,
    )
    trend(
        dr, 980, "右手单指均值", "ms", column("right_single_ms", "mean"), j, COLORS[2]
    )
    trend(
        dr,
        1450,
        "指尖加权滑速",
        "mm/s",
        column("weighted_speed_mm_s", "mean"),
        j,
        COLORS[0],
    )
    dr.line((40, 1003, 1878, 1003), fill=SLATE, width=2)
    text(
        dr,
        (40, 1040),
        f"举球阶段    腕壳承力 {row['guard_contacts']} 次    电机饱和 {row['saturations']} 次    整手卸力 {row['hand_unloaded']} 次",
        24,
        PALE,
    )
    text(
        dr,
        (1875, 1040),
        "上方为两次起手，曲线统计全部训练样本。",
        23,
        SOFT,
        anchor="rm",
    )
    return image


def render(initial, update, measured, output, *, g1=None, preview=False):
    report, clips = load(initial, update, measured)
    info = movie_info(update, measured, report, clips)
    output.mkdir(exist_ok=False, parents=True)

    def open_view(clip):
        return closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                inscribed=True,
                middle_capsule=True,
                ball_radius=clip.radius,
            )
        )

    def images():
        left, right = clips["wrist"], clips["finger"]
        with open_view(left) as first, open_view(right) as second:
            views = (WristPair(first, left.wrist), Fingers(second, right))
            for item in schedule(len(report["history"]), left.focus, right.focus):
                j, a, b, mode, hold = item
                if preview and (
                    hold < 32 or j not in (0, 1, 2, 4, len(report["history"]) - 1)
                ):
                    continue
                image = frame(report, clips, views, item)
                if j == len(report["history"]) - 1 and b == right.focus and mode == 0:
                    image.save(output / "poster.jpg", quality=95)
                if preview:
                    image.save(output / f"{j}-{a}-{mode}.jpg", quality=95)
                else:
                    for _ in range(hold):
                        yield image

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if info["progress_sha256"] != file_sha256(measured / "run.json") or info[
        "update_sha256"
    ] != file_sha256(update / "run.json"):
        raise ValueError("Training inputs changed during filming")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "update", "measured", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    render(**vars(p.parse_args()))
