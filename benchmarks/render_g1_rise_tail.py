"""Compare the two pre-release motor peaks on native, measured G1 rollouts."""

import argparse
import shutil
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import record_g1_rise_tail as progress
from g1_ball_trials import paired
from g1_lift_storage import verify_samples
from g1_support_sensors import GROUPS, TIPS, effort_ratio, patch_forces, tip_motion
from PIL import Image, ImageDraw
from render_g1_prepared import demand_chart, tip_detail, tip_sections
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, NAMES, SIZE
from render_g1_rise_progress import Fingers, name, read, trend
from render_g1_wrist_clearance import PHOTO

from embodiedforge.basketball.finger_loads import (
    LIFT,
    RISE,
    SUPPORT,
    THRESHOLD_N,
    support_order,
)
from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

TRANSFERS = {
    "sharing": "左手换指",
    "right_share": "右手换指",
    "remaining": "右手单指峰值",
}


def joint_name(motor):
    for prefix, side in (("left_", "左"), ("right_", "右")):
        if motor.startswith(prefix):
            group, _, axis = motor.removeprefix(prefix).partition("_")
            part = {"shoulder": "肩", "wrist": "腕", "elbow": "肘"}.get(group)
            direction = {"yaw": "偏航", "pitch": "俯仰", "roll": "滚转", "": ""}.get(
                axis
            )
            if part and direction is not None:
                return side + part + direction
    return motor


def contact_focus(tips, gaps, kind, regions):
    """Choose the comparison time from the same physical shot and hand."""
    if (
        kind not in TRANSFERS
        or tips.shape != gaps.shape
        or tips.ndim != 3
        or tips.shape[-1] != len(SUPPORT)
        or regions.shape[:-1] != tips.shape[:-1]
    ):
        raise ValueError("Expected paired forces and fingertip clearances")
    order, solo = support_order(regions)
    if kind in ("sharing", "right_share"):
        old, new = tips[1], tips[-1]
        # Prefer a frame on which a second tip starts taking load while
        # the original strongest finger still bears part of the load.
        old_id = old.argmax(axis=-1)
        other = np.arange(3) != old_id[:, None]
        gain = np.where(other, new - old, -np.inf)
        second = np.sort(new, axis=-1)[:, 1]
        retained = new[np.arange(len(old)), old_id] > THRESHOLD_N
        recovered = (
            solo[1] & (old.max(-1) > THRESHOLD_N) & retained & (second > THRESHOLD_N)
        )
        score = np.where(recovered, second, -np.inf)
        if not recovered.any():
            score = second - np.sort(old, axis=-1)[:, 1]
        t = int(score.argmax())
        return t, int(gain[t].argmax())
    # Worst remaining single-finger load. Inspect the nearest other tip.
    if not solo[-1].any():
        raise ValueError("Expected a single supporting digit in the late lift")
    t = int(np.where(solo[-1], order[-1, :, -1], -np.inf).argmax())
    dominant = regions[-1, t, : REGIONS.index("palm")].argmax()
    other = np.array([REGIONS.index(d) for d in SUPPORT]) != dominant
    return t, int(np.where(other, gaps[-1, t], np.inf).argmin())


def transfer_chart(dr, x, clip, index, tick):
    """Use a common force axis for the two hands being compared."""
    force = clip.tips[:, :, clip.side]
    row, digit = force[index], clip.digit
    text(dr, (x, 777), "举球单指承力", 24, SOFT)
    text(
        dr,
        (x + 378, 777),
        f"{clip.single[index]:g} ms",
        26,
        AMBER if index == 1 else MINT,
        "mono",
        "rm",
    )
    text(dr, (x + 448, 777), NAMES[digit] + "碰撞间隙", 24, COLORS[digit])
    text(
        dr,
        (x + 898, 777),
        f"{clip.gaps[index, tick, digit]:+.3f} mm",
        26,
        PALE,
        "mono",
        "rm",
    )
    left, right, top, bottom = x + 5, x + 895, 819, 953
    dr.rectangle((left, top, right, bottom), fill="#0e2031")
    xs = np.linspace(left, right, len(row))
    peak = max(1.0, float(force[[1, -1]].max()) * 1.06)
    ys = bottom - (bottom - top) * row / peak
    dr.line((xs[tick], top, xs[tick], bottom), fill=PALE, width=1)
    for k in range(3):
        dr.line(list(zip(xs, ys[:, k], strict=True)), fill=COLORS[k], width=3)
        a, b = xs[tick], ys[tick, k]
        dr.ellipse((a - 6, b - 6, a + 6, b + 6), fill=COLORS[k], outline=INK, width=2)
    for i, anchor in ((0, "lm"), (len(row) - 1, "rm")):
        ms = (clip.start + i) * DT * 1000 / clip.factor
        text(dr, (xs[i], 980), f"{ms:g} ms", 19, SOFT, "mono", anchor)
    text(dr, (x + 450, 980), f"指尖法向力    0 – {peak:.1f} N", 21, SOFT, anchor="mm")


def trace(source, key, weights, case, slot, expected):
    if case["kind"] == "paired":
        i = case["profile"]
        rows = paired(source, i, lift=weights[0])
        trial = cases.paired_group(rows, i, nominal=case["nominal"])
        label = "标称" if case["nominal"] else "变径"
    else:
        trial = cases.training_trial(None, case)
        label = {"corner": "边界", "center": "近标称", "supplement": "补充"}[
            case["kind"]
        ]
    factor = case["substeps"]
    delay = int(trial.delay[slot])
    start = (LIFT.stop + delay) * factor
    times = np.arange(start, (RISE.stop + delay) * factor)
    samples = []

    def observe(m, lag, u, path, raw):
        x = path[0, times - 1]
        samples.append((m, x, u[0, times // factor], raw[0, times]))

    data = progress.measure(
        source,
        trial,
        [slot],
        weights,
        factor=factor,
        observer=observe,
        exchange="delta_speed_mm_s" in expected.dtype.names,
    )
    if expected.dtype != data.dtype:
        raise ValueError("Different motor records")
    for k in data.dtype.names:
        np.testing.assert_allclose(data[:, 0][k], expected[k], atol=1e-6, rtol=1e-8)
    m = samples[0][0]
    x, u, raw = [np.stack([a[k] for a in samples]) for k in (1, 2, 3)]
    effort = effort_ratio(m, x, u)
    np.testing.assert_allclose(
        effort.max((1, 2)), expected["tail_peak_demand"], atol=1e-7
    )
    pads = patch_forces(raw)
    tips = pads[..., TIPS]
    details = {}
    if key in TRANSFERS:
        side = int(key != "sharing")
        which = "right" if side else "left"
        velocity, gaps = tip_motion(m, raw)
        gaps = 1000 * gaps[:, :, side]
        regions = pads[:, :, side, : len(PATCHES)] @ GROUPS
        focus, digit = contact_focus(tips[:, :, side], gaps, key, regions)
        motor = int(m.actuator(which + "_wrist_yaw").id)
        details = dict(
            digit=digit,
            gaps=gaps,
            speed=1000 * np.linalg.norm(velocity[:, :, side], axis=-1),
            regions=regions,
            single=expected[which + "_single_ms"],
        )
    elif key in progress.MOTORS:
        motor = int(expected[1][key + "_motor"])
        focus = round((expected[1][key + "_tick"] - LIFT.stop) * factor)
        value = expected[1][key + "_demand"]
        np.testing.assert_allclose(effort[1, focus, motor], value, atol=1e-7)
    else:
        focus, motor = map(int, np.unravel_index(effort[-1].argmax(), effort[-1].shape))
    title = m.actuator(motor).name
    return SimpleNamespace(
        start=start,
        delay=delay,
        factor=factor,
        radius=float(m.geom("ball").size[0]),
        poses=x[..., 1 : 1 + m.nq],
        label=f"{label} {case['profile']:04d} · {slot:02d}",
        tips=tips,
        **details,
        side=int(title.startswith("right_")),
        demand=effort[..., motor],
        motor=title,
        joint=int(m.actuator_trnid[motor, 0]),
        limit=float(m.actuator_forcerange[motor, 1]),
        focus=focus,
    )


def load(initial, tail, measured, *, g1=None):
    source = initial / "deploy/court.xml"
    manifest = read(initial / "deploy/manifest.json")
    teacher = read(initial / "train/run.json")
    weights, update = progress.snapshots(tail, source, teacher["lift_sha256"])
    report = read(measured / "run.json")
    fit = update["tail"]
    if (
        report["kind"] != "g1-rise-tail-progress"
        or report["control_dt_s"] != DT
        or report["threshold_n"] != THRESHOLD_N
        or report["frozen_until"] != LIFT.stop
        or report["mujoco"] != mj.__version__
        or report["shots"] != fit["shots"]
        or report["court_sha256"] != manifest["court_sha256"]
        or report["teacher_policy_sha256"] != manifest["policy_sha256"]
        or report["teacher_policy_sha256"]
        != file_sha256(initial / "deploy/policy.onnx")
        or report["pairs_sha256"] != teacher["pairs_sha256"]
        or any(
            report[k] != update[k]
            for k in ("pairs_sha256", "court_sha256", "teacher_policy_sha256")
        )
        or report["update_sha256"] != file_sha256(tail / "run.json")
    ):
        raise ValueError("Different late arm measurements or teacher")
    verify_samples(measured / "metrics.npy", report["metrics_sha256"])
    data = np.load(measured / "metrics.npy", allow_pickle=False)
    # Older films only compare the left-hand recovery and remaining right-hand load.
    paired = "right_durations" in report
    if paired and (
        "continuation_ticks" not in fit
        or report["right_durations"] != progress.right_durations(data)
    ):
        raise ValueError("Different paired right-hand transfer counts")
    if report["history"] != progress.epochs(data, fit) or report[
        "selected"
    ] != progress.select(data, right_transfer=paired):
        raise ValueError("Mismatch in the late arm timeline or sample selection")
    entries = [(case, slot) for case in fit["cases"] for slot in case["slots"]]
    clips = {
        key: trace(source, key, weights, *entries[i], data[:, i])
        for key, i in report["selected"].items()
        if key != "drift"
    }
    for key in TRANSFERS:
        if key in clips:
            clip = clips[key]
            clip.profiles = tip_sections(clip, g1)
            np.testing.assert_allclose(
                [p.collider_gap for p in clip.profiles],
                clip.gaps[:, clip.focus, clip.digit],
                atol=1e-5,
                rtol=0,
            )
    return report, clips


def schedule(report, clips):
    """Compare the same joint and same physical frame even when its peak shifts."""
    last = len(report["history"]) - 1
    for key, title in (("wrist", "腕部峰值"), ("shoulder", "肩部峰值")):
        clip = clips[key]
        ticks = sorted(set(range(0, clip.poses.shape[1], clip.factor)) | {clip.focus})
        for t in ticks:
            frozen = t == clip.focus
            yield key, last, t, 0, 87 if frozen else 1, title if frozen else ""
            if frozen:
                yield key, last, t, 1, 85, title[:2] + "与指尖"
    for j in range(1, last + 1):
        yield "train", j, 0, 0, 78 if j in (1, last) else 43, name(j)
    for key, title in TRANSFERS.items():
        if key not in clips:
            continue
        clip = clips[key]
        for t in sorted(set(range(0, clip.poses.shape[1], clip.factor)) | {clip.focus}):
            frozen = t == clip.focus
            yield key, last, t, 1, 102 if frozen else 1, title if frozen else ""
            if frozen:
                yield key, last, t, 2, 116, title[:2] + NAMES[clip.digit] + "剖面"
    clip = clips["highest"]
    for t in sorted(set(range(0, clip.poses.shape[1], clip.factor)) | {clip.focus}):
        frozen = t == clip.focus
        yield "highest", last, t, 0, 112 if frozen else 1, "末轮峰值" if frozen else ""
    yield "summary", last, 0, 0, 230, "全组复测"
    if "delta_speed_mm_s" in report["history"][-1]["metrics"]:
        yield "exchange", last, 0, 0, 280, "换指与滑动"


def transfer_review(report, clips):
    """Link only the displayed native samples to the comparison player.

    Both holds of a cross-section and the preceding close-up share a pose.
    The ray to the visible mesh is measured only at this marked instant.
    """
    selected = {}
    cursor = 0
    for key, last, tick, mode, hold, _ in schedule(report, clips):
        if key in TRANSFERS:
            c = clips[key]
            if key not in selected:
                selected[key] = dict(
                    side=c.side,
                    label=c.label,
                    digit=c.digit,
                    rows=[],
                    mesh=[float(c.profiles[j].gap) for j in (1, last)],
                )
            group = selected[key]
            if mode == 2:
                if tick != c.focus or group.get("focus") != len(group["rows"]) - 1:
                    raise ValueError("Section must follow the marked fingertip pose")
                group["section"] = cursor
            else:
                if tick == c.focus:
                    group["focus"] = len(group["rows"])
                readings = []
                for j in (1, last):
                    load = c.tips[j, tick, c.side]
                    speed = c.speed[j, tick]
                    regions = c.regions[j, tick]
                    _, solo = support_order(regions)
                    readings.append(
                        dict(
                            solo=bool(solo),
                            hand=round(float(regions.sum()), 4),
                            tips=[
                                [
                                    round(float(f), 5),
                                    round(float(g), 5),
                                    round(float(v), 3) if f > THRESHOLD_N else None,
                                ]
                                for f, g, v in zip(
                                    load, c.gaps[j, tick], speed, strict=True
                                )
                            ],
                        )
                    )
                ms = (c.start + tick) * 1000 * DT / c.factor
                group["rows"].append(
                    dict(frame=cursor, step=int(tick), ms=ms, readings=readings)
                )
            group["end"] = cursor + hold
        cursor += hold
    return list(selected.values())


def movie_info(tail, measured, report, clips):
    frames, chapters = 0, []
    for _, _, _, _, hold, title in schedule(report, clips):
        if title:
            chapters.append(dict(title=title, frame=frames, hold=hold))
        frames += hold
    return dict(
        kind="g1-rise-tail-film",
        frames=frames,
        chapters=chapters,
        fps=FPS,
        shots=report["shots"],
        focus={
            key: dict(
                label=c.label,
                substeps=c.factor,
                native_step=c.start + c.focus,
                delay=c.delay,
                motor=c.motor,
                limit_nm=c.limit,
                demand_nm=(c.limit * c.demand[:, c.focus]).tolist(),
                tips_n=c.tips[:, c.focus, c.side].tolist(),
                **(
                    dict(
                        digit=c.digit,
                        visual_gap_mm=[p.gap for p in c.profiles],
                        collision_gap_mm=[p.collider_gap for p in c.profiles],
                        single_ms=c.single.tolist(),
                    )
                    if hasattr(c, "profiles")
                    else {}
                ),
            )
            for key, c in clips.items()
        },
        teacher_policy_sha256=report["teacher_policy_sha256"],
        update_sha256=file_sha256(tail / "run.json"),
        progress_sha256=file_sha256(measured / "run.json"),
    )


class Arm:
    def __init__(self, view, clip):
        self.clip = c = clip
        self.fingers = Fingers(view, c, side=c.side)
        self.view = view
        self.pivots = np.empty((*c.poses.shape[:2], 3))
        m, d = view.model, view.data
        for j, t in np.ndindex(c.poses.shape[:2]):
            d.qpos[:] = self.fingers.motion.states[j, t]
            mj.mj_fwdPosition(m, d)
            self.pivots[j, t] = d.xanchor[c.joint]

    def show(self, j, t, detail):
        if detail:
            return self.fingers.show(j, t, distance=0.39)
        f, c = self.fingers, self.clip
        pivot = self.pivots[1, t]
        ball = f.motion.states[1, t, 36:39]
        center = (pivot + ball) / 2
        center[2] -= 0.055
        distance = 1.03 if "shoulder" in c.motor else 0.81
        angle = f.spot.angle + (67 if c.side else 250)
        camera = (angle, -9, distance, center)
        image = Image.fromarray(
            self.view.frame(f.motion, t, [j], camera=camera, draw_net=False)
        )
        x, y = self.view.project(self.pivots[j, t])
        dr = ImageDraw.Draw(image)
        for width, color in ((7, INK), (3, MINT if j > 1 else AMBER)):
            dr.ellipse((x - 18, y - 18, x + 18, y + 18), outline=color, width=width)
        return image


def comparison(report, *, exchange=False):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    before, last = report["history"][1], report["history"][-1]
    text(dr, (82, 92), "换指与滑动" if exchange else "举球后段复测", 54)
    text(
        dr,
        (1838, 92),
        f"{report['shots']} 次训练起手   /   500 Hz 电机",
        32,
        MINT,
        anchor="rm",
    )
    dr.line((82, 159, 1838, 159), SLATE, 2)
    text(dr, (100, 219), "逐球复位，保留原始传感器噪声和指令延迟", 31, SOFT)
    text(dr, (1302, 219), "优化初值", 32, AMBER, anchor="rm")
    text(dr, (1790, 219), "完成训练", 32, MINT, anchor="rm")
    rows = (
        ("后段电机请求峰值   330–440 ms", "tail_peak_demand", "max", 100, "%"),
        ("完整举球的电机请求峰值", "peak_demand", "max", 100, "%"),
        ("右手单指承力时间均值", "right_single_ms", "mean", 1, "ms"),
        ("各球最长带载滑程的均值", "max_loaded_travel_mm", "mean", 1, "mm"),
        ("连续 150 ms 的六指承力下限", "best_150ms_floor_n", "min", 1, "N"),
        ("推球前最大球心偏移", "max_ball_shift_mm", "max", 1, "mm"),
    )
    if exchange:
        rows = (
            ("左手单指承力时间均值", "left_single_ms", "mean", 1, "ms"),
            ("右手单指承力时间均值", "right_single_ms", "mean", 1, "ms"),
            ("双手同时仅靠单指承重的时间均值", "both_single_ms", "mean", 1, "ms"),
            ("指尖滑速均值，按法向力加权", "weighted_speed_mm_s", "mean", 1, "mm/s"),
            ("最重一指的载荷峰值", "peak_digit_n", "max", 1, "N"),
            ("推球前最大球速矢量变化", "delta_speed_mm_s", "max", 1, "mm/s"),
            ("推球前最大角速度矢量变化", "delta_spin_rad_s", "max", 1, "rad/s"),
        )
    for i, (title, key, op, scale, unit) in enumerate(rows):
        y = 308 + i * (86 if exchange else 97)
        dr.rounded_rectangle((82, y - 41, 1838, y + 41), 13, fill="#102535")
        text(dr, (116, y), title, 33)
        for x, row in ((1302, before), (1790, last)):
            v = scale * row["metrics"][key][op]
            warn = (unit == "%" and v >= 100) or (unit == "N" and v <= THRESHOLD_N)
            text(
                dr,
                (x, y),
                f"{v:.{2 if unit == '%' else 3}f} {unit}",
                34,
                RED if warn else PALE,
                "mono",
                "rm",
            )
    text(
        dr,
        (86, 931),
        "统计区间为 280–440 毫秒。单指承力指一指超过 0.1 牛，另外四指和掌心的总力不超过 0.1 牛。"
        if exchange
        else "已逐步核对前 330 毫秒的控制、姿态和受力。六指下限取每球最稳的连续 150 毫秒，再取全组最低值。",
        26,
        MINT,
    )
    note = "表中时间以未延迟的指令为准。球心偏移与优化初值比较。本片止于推球前，出手需要重新训练。"
    if exchange:
        note = "滑速按每球六个指尖的受力加权，再对所有起手取平均。速度变化与同一球的优化初值比较。"
        if "right_durations" in report:
            counts = report["right_durations"]
            note = (
                f"与初值逐球比较右手单指时间，{counts['shorter']} 球缩短，"
                f"{counts['equal']} 球不变，{counts['longer']} 球变长。滑速先按每球六指受力加权，再取平均。"
            )
    text(dr, (86, 1005), note, 26, SOFT)
    return image


def frame(report, clips, views, item):
    kind, j, t, mode, hold, _ = item
    if kind in ("summary", "exchange"):
        return comparison(report, exchange=kind == "exchange")
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    training = kind == "train"
    title = {
        "wrist": "举球时的手腕",
        "shoulder": "举球时的肩部",
        "train": "APG 后段训练",
        "highest": "末轮最高请求",
        **TRANSFERS,
        "remaining": "右手剩余单指承力",
    }[kind]
    text(dr, (42, 57), title, 43)
    text(
        dr,
        (500, 58),
        f"{report['shots']} 次起手   ·   电机 500 Hz   ·   {name(j)} / 共 {len(report['history']) - 2} 轮",
        28,
        MINT,
    )
    text(dr, (1878, 58), "定格" if hold > 1 else "0.1×", 30, SOFT, anchor="rm")
    dr.line((40, 106, 1878, 106), SLATE, 2)
    for col, x in enumerate((40, 978)):
        key = ("wrist", "shoulder")[col] if training else kind
        c = clips[key]
        index = j if training or col else 1
        tick = c.focus if training else t
        tint = AMBER if index == 1 else MINT
        label = (name(index) + "    ") if not training else ""
        part = NAMES[c.digit] if hasattr(c, "digit") else joint_name(c.motor)
        label += f"{part}    {c.label}"
        ms = (c.start + tick) * 1000 * DT / c.factor
        text(dr, (x, 150), label, 27, tint)
        text(dr, (x + 900, 150), f"{ms:g} ms", 28, PALE, "mono", "rm")
        picture = (
            tip_detail(c, index) if mode == 2 else views[key].show(index, tick, mode)
        )
        image.paste(picture, (x, 191))
        if training:
            v = c.demand[index, tick]
            text(dr, (x, 710), "该时刻电机请求", 25, SOFT)
            text(
                dr,
                (x + 890, 710),
                f"{v * c.limit:.3f} / {c.limit:g} Nm     {100 * v:.2f} %",
                29,
                RED if v >= 1 else PALE,
                "mono",
                "rm",
            )
        else:
            for k, value in enumerate(c.tips[index, tick, c.side]):
                text(dr, (x + 306 * k, 710), NAMES[k], 25, COLORS[k])
                text(
                    dr,
                    (x + 306 * k + 277, 710),
                    f"{value:.3f} N",
                    26,
                    PALE if value > THRESHOLD_N else SOFT,
                    "mono",
                    "rm",
                )
            if hasattr(c, "digit"):
                transfer_chart(dr, x, c, index, tick)
            else:
                demand_chart(dr, x, c, index, tick)
    dr.line((40, 743, 1878, 743), SLATE, 2)
    if training:
        for i, (label, key, op, unit, color) in enumerate(
            (
                ("后段请求峰值", "tail_peak_demand", "max", "%", MINT),
                ("右手单指均值", "right_single_ms", "mean", "ms", COLORS[0]),
                ("带载滑程均值", "max_loaded_travel_mm", "mean", "mm", AMBER),
                ("最大球心变化", "max_ball_shift_mm", "max", "mm", COLORS[2]),
            )
        ):
            values = [
                row["metrics"][key][op] * (100 if unit == "%" else 1)
                for row in report["history"]
            ]
            trend(
                dr,
                40 + 470 * i,
                label,
                unit,
                values,
                j,
                color,
                limit=100 if unit == "%" else None,
                digits=2,
            )
    dr.line((40, 1002, 1878, 1002), SLATE, 2)
    if training:
        msg = "两个起手分别取优化初值的腕部与肩部峰值时刻。下图统计全组，球心变化以优化初值为基准。"
    elif mode == 2:
        msg = "沿标记手指的法线剖开。橙线为球面，白线为可见手模，蓝线为碰撞体。间隙为负时仍需核对受力。"
    elif kind in ("sharing", "right_share"):
        hand = "左手" if kind == "sharing" else "右手"
        msg = (
            hand
            + "单指时间缩短最多的一球。下图标出三根指尖，单指时间按五指和掌心的实际受力统计。"
        )
    elif kind == "remaining":
        msg = "末轮后 110 毫秒右手单指冲量最大的一球。剖面显示单指峰值时，另两个指尖中更靠近球的一根。"
    elif mode:
        msg = "同一时刻看指尖。圆心实点表示法向力超过 0.1 牛，指尖载荷取自碰撞体。下图为限幅前的力矩请求。"
    else:
        msg = "两侧同一球，圆圈标出关节中心。力矩取限幅前的绝对值，红线为上限。画面时间包含指令延迟。"
    text(dr, (42, 1040), msg, 25, SOFT)
    return image


def render(initial, tail, measured, output, *, g1=None, preview=False):
    report, clips = load(initial, tail, measured, g1=g1)
    info = movie_info(tail, measured, report, clips)
    output.mkdir(parents=True, exist_ok=False)

    def images():
        with ExitStack() as stack:
            views = {}
            for key, clip in clips.items():
                view = View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    inscribed=True,
                    middle_capsule=True,
                    ball_radius=clip.radius,
                )
                views[key] = Arm(stack.enter_context(closing(view)), clip)
            for item in schedule(report, clips):
                key, j, t, mode, hold, _ = item
                if preview and (hold == 1 or j not in (1, len(report["history"]) - 1)):
                    continue
                image = frame(report, clips, views, item)
                if key == "wrist" and mode == 0 and hold > 1:
                    image.save(output / "poster.jpg", quality=96)
                if preview:
                    image.save(output / f"{key}-{j}-{mode}.jpg", quality=95)
                else:
                    for _ in range(hold):
                        yield image

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if movie_info(tail, measured, report, clips) != info:
        raise ValueError("Changed late arm records during rendering")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "tail", "measured", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
