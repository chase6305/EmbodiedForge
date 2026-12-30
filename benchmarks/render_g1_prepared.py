"""Compare the wrist shell and the weakest six-tip interval on held motor commands."""

import argparse
import shutil
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import record_g1_prepared as progress
from audit_g1_hands import Surface
from audit_g1_wrist_clearance import WristTrace, verify_guard
from g1_ball_trials import paired
from g1_lift_storage import verify_samples
from g1_prepared_support import WINDOW
from g1_support_sensors import GUARDS, TIPS, effort_ratio, housing_gap_mm, patch_forces
from PIL import Image, ImageDraw
from render_g1_contact_section import outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, NAMES, SIZE
from render_g1_rise_progress import Fingers, name, read, trend
from render_g1_wrist_clearance import PHOTO, WristPair

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.finger_loads import LIFT, SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def interval(tips, factor):
    """Use the same native samples for selection and the film, including ties."""
    count = 75 * factor
    floor = tips.min((1, 2))
    spans = np.lib.stride_tricks.sliding_window_view(floor, count)
    i = int(spans.min(1).argmax())
    k, h, j = map(
        int, np.unravel_index(tips[i : i + count].argmin(), tips[i : i + count].shape)
    )
    return i, i + k, h, j


def trace(
    source, kind, weights, case, slot, expected, *, continuous=False, plate_side=None
):
    if case["kind"] == "paired":
        i = case["profile"]
        rows = paired(source, i, lift=weights[0])
        trial = cases.paired_group(rows, i, nominal=case["nominal"])
        label = "标称" if case["nominal"] else "变径"
    else:
        trial = cases.training_trial(None, case)
        label = "边界" if case["kind"] == "corner" else "补充"
    factor = case["substeps"]
    delay = int(trial.delay[slot])
    first, last = (
        (WINDOW.start, grip.LIFT.start)
        if kind in ("wrist", "motor")
        else (LIFT.start, LIFT.stop)
    )
    if kind == "guard":
        if plate_side not in SIDES:
            raise ValueError("Missing plate side for the lift comparison")
        first = grip.LIFT.start
    times = np.arange((first + delay) * factor, (last + delay) * factor)
    samples = []

    def observe(m, lag, u, x, raw):
        samples.append((m, x[0, times - 1], u[0, times // factor], raw[0, times]))

    result = progress.measure(
        source,
        trial,
        [slot],
        weights,
        factor=factor,
        observer=observe,
        continuous=continuous,
        sliding="early_peak_span_travel_mm" in expected.dtype.names,
        retain_support="early_min_retained_n" in expected.dtype.names,
        guard_lift="early_min_lift_guard_mm" in expected.dtype.names,
        shell_clearance="early_min_shell_mm" in expected.dtype.names,
    )
    # Earlier recordings include only the full-window peak.
    missing = set(result.dtype.names) - set(expected.dtype.names)
    if missing - {"tail_peak_demand"}:
        raise ValueError("Incomplete prepared contact trace")
    for key in expected.dtype.names:
        np.testing.assert_allclose(
            expected[key], result[:, 0][key], atol=1e-6, rtol=1e-8
        )
    model = samples[0][0]
    x, u, sensors = [np.stack([r[k] for r in samples]) for k in (1, 2, 3)]
    pads = patch_forces(sensors)
    clip = SimpleNamespace(
        factor=factor,
        delay=delay,
        start=int(times[0]),
        radius=float(model.geom("ball").size[0]),
        poses=x[..., 1 : 1 + model.nq],
        tips=pads[..., TIPS],
        label=f"{label} {case['profile']:04d} · {slot:02d}",
    )
    if kind in ("wrist", "guard"):
        gaps = housing_gap_mm(model, x, sensors)
        guards = [GUARDS.index(contact_name(s, "plate_guard")) for s in SIDES]
        cut = gaps[1][:, guards]
        k = SIDES.index(plate_side) if kind == "guard" else int(cut.min(0).argmin())
        chosen = guards[k]
        gap, force = verify_guard(model, x, u, chosen)
        normal = pads[..., len(PATCHES) :].reshape(gaps.shape)
        np.testing.assert_allclose(gap, gaps[..., chosen], atol=1e-6, rtol=0)
        np.testing.assert_allclose(force, normal[..., chosen], atol=2e-6, rtol=2e-6)
        clip.wrist = WristTrace(
            clip.start,
            SIDES[k],
            clip.poses,
            gap,
            force,
            clip.tips,
            gap.min(1),
            force.max(1),
            radius=clip.radius,
            factor=factor,
            delay=delay,
        )
        clip.focus = int(
            force[1].argmax() if force[1].max() > 1e-6 else gap[1].argmin()
        )
        clip.side = k
    elif kind == "motor":
        effort = effort_ratio(model, x, u)
        np.testing.assert_allclose(
            effort.max((1, 2)), expected["early_peak_demand"], atol=1e-7, rtol=0
        )
        clip.focus, motor = map(
            int, np.unravel_index(effort[1].argmax(), effort[1].shape)
        )
        clip.motor = model.actuator(motor).name
        clip.limit = float(model.actuator_forcerange[motor, 1])
        clip.demand = effort[..., motor]
        clip.side = int(clip.motor.startswith("right_"))
    else:
        index = 1 if kind == "weak" else -1
        clip.span, clip.focus, clip.side, clip.digit = interval(
            clip.tips[index], factor
        )
        np.testing.assert_allclose(
            clip.tips[index, clip.focus].min(),
            expected[index]["best_150ms_floor_n"],
            atol=1e-6,
        )
    return clip


def tip_sections(clip, g1):
    """Recover the actual rubber triangles along the weakest fingertip normal."""
    m = visual_model(
        g1, 80, 60, form="adaptive", middle_capsule=True, ball_radius=clip.radius
    )
    d = mj.MjData(m)
    side = SIDES[clip.side]
    hand = Surface(m, side)
    patch = m.geom(contact_name(side, SUPPORT[clip.digit])).id
    profiles = []
    for i, poses in enumerate(clip.poses):
        d.qpos[:] = poses[clip.focus]
        mj.mj_fwdPosition(m, d)
        profile = section(m, d, hand, patch, ball_radius=clip.radius)
        force = clip.tips[i, clip.focus, clip.side, clip.digit]
        if force > 1e-6 and max(profile.gap, profile.collider_gap) > 1e-4:
            raise ArithmeticError("Loaded tip separated from ball")
        profiles.append(profile)
    return profiles


def tip_detail(clip, index):
    pair = [clip.profiles[i] for i in (1, -1)]
    heights = [
        v for item in pair for v in (0, item.collider_gap, item.collider_gap - item.gap)
    ]
    lo, hi = min(heights), max(heights)
    scale = min(200.0, 290 / max(hi - lo, 1e-6))
    section = clip.profiles[index]
    img = outline(section, scale, (hi + lo) / 2, size=PHOTO)
    dr = ImageDraw.Draw(img)
    for x, key, value, tint in (
        (14, "可见手模", section.gap, PALE),
        (470, "碰撞体", section.collider_gap, COLORS[0]),
    ):
        dr.rounded_rectangle((x, 14, x + 408, 72), 10, fill=INK)
        text(dr, (x + 15, 42), key, 25, tint)
        text(dr, (x + 385, 43), f"{value:+.3f} mm", 28, tint, "mono", "rm")
    return img


def read_progress(initial, folder):
    """Verify the recorded training batch before selecting a shot for replay."""
    source = initial / "deploy/court.xml"
    train = read(initial / "train/run.json")
    teacher = read(initial / "deploy/manifest.json")
    weights, fit, config = progress.snapshots(folder, source, train["lift_sha256"])
    measured = folder / "progress"
    report = read(measured / "run.json")
    if (
        report["kind"] != "g1-prepared-progress"
        or report["population"] != "training"
        or report["threshold_n"] != THRESHOLD_N
        or report["dt"] != DT
        or report["mujoco"] != mj.__version__
        or report["shots"] != fit["shots"]
        or report["court_sha256"] != teacher["court_sha256"]
        or report["court_sha256"] != config["court_sha256"]
        or report["teacher_policy_sha256"]
        != file_sha256(initial / "deploy/policy.onnx")
        or report["teacher_policy_sha256"] != teacher["policy_sha256"]
        or report["teacher_policy_sha256"] != config["teacher_policy_sha256"]
        or report["pairs_sha256"] != train["pairs_sha256"]
        or report["pairs_sha256"] != fit["pairs_sha256"]
        or report["update_sha256"] != file_sha256(folder / "updates/run.json")
    ):
        raise ValueError("Different prepared support measurements or teacher")
    verify_samples(measured / "metrics.npy", report["metrics_sha256"])
    data = np.load(measured / "metrics.npy", allow_pickle=False)
    if (
        progress.epochs(data, fit) != report["history"]
        or progress.select(data, detailed=fit.get("continuous_span", False))
        != report["selected"]
    ):
        raise ValueError("Mismatched training rows or shots")
    entries = [(case, slot) for case in fit["cases"] for slot in case["slots"]]
    return source, weights, fit, report, entries, data


def load(initial, folder, *, g1=None):
    source, weights, fit, report, entries, data = read_progress(initial, folder)
    clips = {
        key: trace(
            source,
            key,
            weights,
            *entries[i],
            data[:, i],
            continuous=fit.get("continuous_span", False),
        )
        for key, i in report["selected"].items()
    }
    for key in ("weak", "finger"):
        if key in clips:
            clips[key].profiles = tip_sections(clips[key], g1)
    return report, clips


def schedule(count, clips):
    wrist = clips["wrist"]
    final = count - 1
    for t in sorted(set(range(0, wrist.tips.shape[1], wrist.factor)) | {wrist.focus}):
        yield "wrist", final, t, 0, 54 if t == wrist.focus else 1
        if t == wrist.focus:
            yield "wrist", final, t, 1, 74
            yield "wrist", final, t, 2, 105
    for j in range(count):
        yield "train", j, wrist.focus, 2, 86 if j in (0, 1, final) else 43
    for kind in ("motor", "weak", "finger"):
        if kind not in clips:
            continue
        hand = clips[kind]
        for t in sorted(set(range(0, hand.tips.shape[1], hand.factor)) | {hand.focus}):
            yield kind, final, t, 0, 116 if t == hand.focus else 1
        if kind != "motor":
            yield kind, final, hand.focus, 2, 172


def effect(row):
    return dict(
        interrupted=row["interrupted_six"],
        saturated=row["saturations"],
        contacts=row["guard_contacts"],
        guard_mm=row["metrics"]["min_guard_mm"]["min"],
        load_n=row["metrics"]["best_150ms_floor_n"]["min"],
        demand=row["metrics"]["peak_demand"]["max"],
    )


def matched_series(folder, report):
    """Only show a comparison tied to this exact pickup and earlier lift."""
    from audit_g1_prepared import LABELS
    from audit_g1_rise import summary

    location = folder / "matched"
    path = location / "run.json"
    run = read(path)
    update = read(folder / "updates/run.json")
    if (
        run["kind"] != "g1-matched-support"
        or run["population"] != "rise"
        or run["selection_sha256"] is not None
        or run["shots"] < 1
        or run["development"] is not True
        or run["labels"] != list(LABELS)
        or run["mujoco"] != mj.__version__
        or run["control_dt_s"] != DT
        or run["threshold_n"] != THRESHOLD_N
        or run["guard_start_tick"] != WINDOW.start
        or run["rise_run_sha256"] != update["rise_run_sha256"]
        or any(
            run[k] != report[k]
            for k in (
                "teacher_policy_sha256",
                "update_sha256",
                "court_sha256",
                "pairs_sha256",
            )
        )
        or sum(len(c["slots"]) for c in run["cases"]) != run["shots"]
    ):
        raise ValueError("Different matched support evaluation")
    reference = folder.parent / "rise_clock/updates/run.json"
    if reference.exists() and (
        file_sha256(reference) != run["rise_run_sha256"]
        or read(reference)["cases"] != run["cases"]
    ):
        raise ValueError("Different matched rise cases")
    verify_samples(location / "metrics.npy", run["metrics_sha256"])
    data = np.load(location / "metrics.npy", allow_pickle=False)
    if data.shape != (len(LABELS), run["shots"]) or any(
        summary(x) != run[k] for k, x in zip(LABELS, data, strict=True)
    ):
        raise ValueError("Different matched support scores")
    return dict(
        run_sha256=file_sha256(path),
        shots=run["shots"],
        rows=[effect(run[k]) for k in LABELS],
    )


def score_card(report, matched):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (80, 83), "分别复测起手与举球", 49)
    text(dr, (1838, 82), "MuJoCo   /   500 Hz 电机控制", 29, MINT, anchor="rm")
    dr.line((80, 146, 1840, 146), SLATE, 2)
    cols = (110, 592, 830, 1077, 1325, 1560, 1800)
    names = (
        "控制阶段",
        "腕壳承力",
        "最小间隙",
        "六指中断",
        "支撑下限",
        "电机超限",
        "请求峰值",
    )
    for j, (x, label) in enumerate(zip(cols, names, strict=True)):
        text(dr, (x, 202), label, 28, SOFT, anchor="rm" if j else "lm")
    for title, y, names, rows in (
        (
            f"本轮起手训练   ·   {report['shots']} 次",
            279,
            ("优化初值", "完成训练"),
            [effect(report["history"][i]) for i in (1, -1)],
        ),
        (
            f"原举球训练样本   ·   {matched['shots']} 次",
            562,
            ("原动作", "只改举球后段", "起手和后段"),
            matched["rows"],
        ),
    ):
        text(dr, (96, y), title, 30, PALE)
        for j, (label, row) in enumerate(zip(names, rows, strict=True)):
            v = y + 84 + j * 93
            final = j + 1 == len(names)
            dr.rounded_rectangle(
                (80, v - 39, 1840, v + 39), 11, fill="#103137" if final else "#102435"
            )
            text(dr, (110, v), label, 30, MINT if final else SOFT)
            values = (
                str(row["contacts"]),
                f"{row['guard_mm']:+.3f} mm",
                str(row["interrupted"]),
                f"{row['load_n']:.3f} N",
                str(row["saturated"]),
                f"{100 * row['demand']:.2f} %",
            )
            flags = (
                row["contacts"] > 0,
                row["guard_mm"] < 0,
                row["interrupted"] > 0,
                row["load_n"] <= THRESHOLD_N,
                row["saturated"] > 0,
                row["demand"] >= 1,
            )
            for x, number, warn in zip(cols[1:], values, flags, strict=True):
                text(
                    dr,
                    (x, v),
                    number,
                    30,
                    RED if warn else MINT if final else PALE,
                    "mono",
                    "rm",
                )
    text(
        dr,
        (92, 946),
        "六指中断表示找不到连续 150 毫秒，让两手各三个指尖的法向力都超过 0.1 牛。电机超限按限幅前的请求统计。",
        26,
        SOFT,
    )
    text(
        dr,
        (92, 1008),
        "两组开发样本可能重叠。复测截至出手动作开始前，未统计离手和命中。",
        26,
        SOFT,
    )
    return image


def movie_info(folder, report, clips):
    n = len(report["history"])
    chapters = []
    frame = 0
    for kind, j, t, mode, hold in schedule(n, clips):
        if kind == "train":
            title = name(j)
        elif kind == "wrist":
            title = ("腕板对照", "碰撞体", "法向剖面")[mode]
        elif kind == "motor":
            title = "峰值电机请求"
        elif kind == "weak":
            title = "初值指尖剖面" if mode else "初值最弱支撑"
        else:
            title = "指尖剖面" if mode else "六指支撑"
        if hold > 1:
            chapters.append(
                dict(
                    frame=frame,
                    index=j,
                    t=t,
                    hold=hold,
                    mode=mode,
                    title=title,
                    kind=kind,
                )
            )
        frame += hold
    details = {}
    if "motor" in clips:
        if (folder / "matched/run.json").is_file():
            details["matched"] = matched_series(folder, report)
            chapters.append(
                dict(frame=frame, kind="matched", hold=6 * FPS, title="两组复测")
            )
            frame += 6 * FPS
        c = clips["motor"]
        details["motor"] = dict(
            name=c.motor,
            limit_nm=c.limit,
            peak_fraction=c.demand.max(1).tolist(),
            at_focus=c.demand[:, c.focus].tolist(),
        )
        for key in ("weak", "finger"):
            if key in clips:
                clip = clips[key]
                details[key + "_support"] = dict(
                    digit=SUPPORT[clip.digit],
                    mesh_mm=[s.gap for s in clip.profiles],
                    collider_mm=[s.collider_gap for s in clip.profiles],
                    best=[span_stats(tips, clip.factor) for tips in clip.tips],
                )
    return dict(
        **details,
        kind="g1-prepared-film",
        population="training",
        fps=FPS,
        frames=frame,
        chapters=chapters,
        teacher_policy_sha256=report["teacher_policy_sha256"],
        court_sha256=report["court_sha256"],
        progress_sha256=file_sha256(folder / "progress/run.json"),
        update_sha256=report["update_sha256"],
        shots=report["shots"],
        selected=report["selected"],
        focus={
            k: dict(
                label=c.label,
                substeps=c.factor,
                side=SIDES[c.side],
                native_step=c.start + c.focus,
                tips_n=c.tips[:, c.focus].tolist(),
            )
            for k, c in clips.items()
        },
        sections=dict(
            digit=SUPPORT[clips["finger"].digit],
            mesh_mm=[s.gap for s in clips["finger"].profiles],
            collider_mm=[s.collider_gap for s in clips["finger"].profiles],
        ),
        plate_mm=clips["wrist"].wrist.gap[:, clips["wrist"].focus].tolist(),
        plate_n=clips["wrist"].wrist.normal[:, clips["wrist"].focus].tolist(),
    )


def span_stats(tips, factor):
    """Duration of genuine simultaneous support and weakest native sample."""
    start, focus, side, digit = interval(tips, factor)
    loaded = tips.min((1, 2)) > THRESHOLD_N
    edges = np.flatnonzero(np.diff(np.r_[False, loaded, False]))
    longest = (edges[1::2] - edges[::2]).max(initial=0)
    return dict(
        first=int(start),
        stop=int(start + 75 * factor),
        longest_ms=float(longest * (DT * 1000) / factor),
        floor_n=float(tips[focus, side, digit]),
    )


def load_bands(dr, x, c, index, tick):
    """One strip per fingertip. Never downsample away an unloaded substep."""
    tips = c.tips[index]
    stats = span_stats(tips, c.factor)
    loaded = tips > THRESHOLD_N
    text(dr, (x, 776), "六指连续受力最长", 24, SOFT)
    text(
        dr,
        (x + 366, 776),
        f"{stats['longest_ms']:g} ms",
        26,
        MINT if stats["longest_ms"] >= 150 else RED,
        "mono",
        "rm",
    )
    text(dr, (x + 461, 776), "最佳 150 ms 内最低", 24, SOFT)
    text(
        dr,
        (x + 898, 776),
        f"{stats['floor_n']:.3f} N",
        26,
        MINT if stats["floor_n"] > THRESHOLD_N else RED,
        "mono",
        "rm",
    )
    edges = np.rint(np.linspace(x + 114, x + 745, len(tips) + 1)).astype(int)
    for i in range(6):
        h, digit = divmod(i, 3)
        y = 821 + i * 28 + (6 if h else 0)
        name = ("左" if h == 0 else "右") + NAMES[digit]
        text(dr, (x, y), name, 21, COLORS[digit])
        dr.rectangle((int(edges[0]), y - 10, int(edges[-1]) - 1, y + 9), fill="#713746")
        marks = np.flatnonzero(np.diff(np.r_[False, loaded[:, h, digit], False]))
        for a, b in marks.reshape(-1, 2):
            dr.rectangle(
                (int(edges[a]), y - 10, int(edges[b]) - 1, y + 9), fill=COLORS[digit]
            )
        force = tips[tick, h, digit]
        text(
            dr,
            (x + 898, y),
            f"{force:.3f} N",
            21,
            PALE if force > THRESHOLD_N else RED,
            "mono",
            "rm",
        )
    dr.rectangle(
        (int(edges[stats["first"]]), 804, int(edges[stats["stop"]]), 985),
        outline=PALE,
        width=2,
    )
    current = int(edges[tick])
    dr.line((current, 800, current, 991), fill=INK, width=5)
    dr.line((current, 800, current, 991), fill=PALE, width=2)


def demand_chart(dr, x, c, index, tick):
    row = c.demand[index]
    peak = float(row.max())
    tint = MINT if index > 1 else AMBER
    text(dr, (x, 776), "请求峰值", 24, SOFT)
    text(
        dr,
        (x + 327, 776),
        f"{100 * peak:.2f} %",
        27,
        RED if peak >= 1 else tint,
        "mono",
        "rm",
    )
    text(dr, (x + 401, 776), "当前力矩请求 / 上限", 22, SOFT)
    text(
        dr,
        (x + 898, 776),
        f"{row[tick] * c.limit:.2f} / {c.limit:g} Nm",
        24,
        PALE,
        "mono",
        "rm",
    )
    left, right, top, bottom = x + 4, x + 894, 817, 958
    dr.rectangle((left, top, right, bottom), fill="#0E2031")
    scale = (bottom - top) / max(1.13, float(c.demand.max()) * 1.06)
    warning = bottom - scale
    dr.line((left, warning, right, warning), fill=RED, width=2)
    xs = np.linspace(left, right, len(row))
    ys = bottom - row * scale
    dr.line(list(zip(xs, ys, strict=True)), fill=tint, width=3)
    a, b = xs[tick], ys[tick]
    dr.line((a, top, a, bottom), fill=PALE, width=1)
    dr.ellipse(
        (a - 7, b - 7, a + 7, b + 7),
        fill=RED if row[tick] >= 1 else tint,
        outline=INK,
        width=2,
    )
    for tick_at, anchor in ((0, "lm"), (len(row) - 1, "rm")):
        end = (c.start + tick_at) * DT * 1000 / c.factor
        text(dr, (xs[tick_at], 979), f"{end:g} ms", 18, SOFT, "mono", anchor)
    text(dr, (x + 450, 979), c.motor, 20, SOFT, "mono", "mm")


def frame(report, clips, views, item):
    kind, j, t, mode, hold = item
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    header = {
        "wrist": "腕壳避碰",
        "train": "APG 训练回放",
        "finger": "末轮最弱指尖",
        "weak": "初值最弱指尖",
        "motor": "电机负荷复查",
    }[kind]
    text(dr, (42, 58), header, 43)
    text(
        dr,
        (424, 60),
        f"{report['shots']} 次起手   ·   500 Hz 电机    {name(j)} / 共 {len(report['history']) - 2} 轮",
        28,
        MINT,
    )
    text(dr, (1878, 60), "定格" if hold > 1 else "0.1×", 30, SOFT, anchor="rm")
    dr.line((40, 108, 1878, 108), SLATE, 2)
    for col, x in enumerate((40, 978)):
        key = ("wrist", "finger")[col] if kind == "train" else kind
        c = clips[key]
        index = j if kind == "train" or col else 1
        tick = c.focus if kind == "train" else t
        tint = MINT if index > 1 else AMBER
        hand = ("左", "右")[c.side]
        ms = (tick + c.start) * DT * 1000 / c.factor
        title = hand + ("手腕板" if key == "wrist" else "手指尖")
        if key == "motor":
            title = hand + "腕偏航" if c.motor.endswith("wrist_yaw") else "电机峰值"
        if kind in ("weak", "finger") and mode:
            title = hand + "手" + NAMES[c.digit] + "剖面"
        text(dr, (x, 151), f"{name(index)}    {title}    {c.label}", 27, tint)
        text(dr, (x + 900, 151), f"{ms:g} ms", 29, PALE, "mono", "rm")
        if key == "wrist":
            gap = float(c.wrist.gap[index, tick])
            normal = c.wrist.normal[index, tick]
            image.paste(views[key].show(index, tick, mode), (x, 191))
            text(dr, (x, 710), "腕板间隙", 25, SOFT)
            text(
                dr,
                (x + 400, 710),
                f"{gap:+.6f} mm" if 0 < abs(gap) < 0.0005 else f"{gap:+.3f} mm",
                30,
                RED if gap < 0 else MINT,
                "mono",
                "rm",
            )
            text(dr, (x + 465, 710), "腕板受力", 25, SOFT)
            text(
                dr,
                (x + 900, 710),
                f"{normal:.2f} N",
                30,
                RED if normal > 1e-6 else PALE,
                "mono",
                "rm",
            )
        else:
            cut = kind in ("weak", "finger") and mode == 2
            if cut:
                pic = tip_detail(c, index)
            elif key == "motor":
                pic = views[key].show(index, tick, distance=0.48)
            else:
                pic = views[key].show(index, tick)
            image.paste(pic, (x, 191))
            for k, value in enumerate(c.tips[index, tick, c.side]):
                text(dr, (x + 306 * k, 710), NAMES[k], 25, COLORS[k])
                text(
                    dr,
                    (x + 306 * k + 277, 710),
                    f"{value:.3f} N",
                    26,
                    PALE if value > THRESHOLD_N else RED,
                    "mono",
                    "rm",
                )
    dr.line((40, 743, 1878, 743), SLATE, 2)
    timeline = "motor" in clips and kind in ("weak", "finger", "motor")
    if timeline:
        panel = demand_chart if kind == "motor" else load_bands
        for index, x in ((1, 40), (j, 978)):
            panel(dr, x, clips[kind], index, t)
    for i, (label, key, op, unit, level, color) in enumerate(
        ()
        if timeline
        else (
            ("最小腕壳间隙", "min_guard_mm", "min", "mm", 0, MINT),
            ("六指 150 ms", "best_150ms_floor_n", "min", "N", THRESHOLD_N, COLORS[0]),
            ("峰值电机请求", "peak_demand", "max", "%", 100, AMBER),
            ("最大球位变化", "early_max_drift_mm", "max", "mm", None, COLORS[2]),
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
            limit=level,
            low=op == "min",
            digits=1 if unit == "%" else 3,
        )
    dr.line((40, 1002, 1878, 1002), SLATE, 2)
    msg = {
        "wrist": "两侧同一球。圆圈标记腕板，负值表示软接触重叠。下图统计全部训练起手，球位在第 140 步与优化初值比较。",
        "train": "上方为两个起手样本。下图取全部训练起手中最小的连续 150 毫秒六指力，红线为判定阈值。",
        "weak": "初值中连续受力最弱的一球。红色表示该指尖未超过 0.1 牛，白框为各自最佳的 150 毫秒。",
        "motor": "初值中电机请求最高的一球。两侧比较同一个关节，红线为电机力矩上限。相机对准手部，图中力矩取限幅前的绝对值。",
        "finger": "取末轮连续支撑力最弱的一球。定格在这球最佳 150 毫秒内受力最小的时刻。圆心实点表示该指尖超过 0.1 牛。",
    }[kind]
    if kind == "finger" and timeline:
        msg = "末轮中连续受力最弱的一球。红色表示该指尖未超过 0.1 牛，白框为各自最佳的 150 毫秒。竖线对应上方画面。"
    if kind in ("finger", "weak") and mode:
        msg = "同一时刻沿指尖接触法线剖开。橙线为球面，白线为原始手模，蓝线为碰撞体。负值表示软接触重叠。"
    text(dr, (42, 1041), msg, 24, SOFT)
    return image


def render(initial, folder, output, *, g1=None, preview=False):
    report, clips = load(initial, folder, g1=g1)
    info = movie_info(folder, report, clips)
    output.mkdir(exist_ok=False, parents=True)

    def camera(key):
        return closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                inscribed=True,
                middle_capsule=True,
                ball_radius=clips[key].radius,
            )
        )

    def images():
        with ExitStack() as stack:
            views = {}
            for key, clip in clips.items():
                view = stack.enter_context(camera(key))
                views[key] = (
                    WristPair(view, clip.wrist)
                    if key == "wrist"
                    else Fingers(view, clip, side=clip.side)
                )
            for item in schedule(len(report["history"]), clips):
                key, j, t, mode, hold = item
                if preview and (
                    hold == 1 or j not in (0, 1, 3, len(report["history"]) - 1)
                ):
                    continue
                image = frame(report, clips, views, item)
                if key == "wrist" and mode == 0 and hold > 1:
                    image.save(output / "poster.jpg", quality=96)
                if preview:
                    image.save(output / f"{key}-{j}-{mode}.jpg", quality=95)
                else:
                    for _ in range(hold):
                        yield image
        if "matched" in info:
            card = score_card(report, info["matched"])
            if preview:
                card.save(output / "comparison.png")
            else:
                for _ in range(info["chapters"][-1]["hold"]):
                    yield card

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    if "matched" in info and matched_series(folder, report) != info["matched"]:
        raise ValueError("Changed matched support evaluation during recording")
    if info["progress_sha256"] != file_sha256(folder / "progress/run.json") or info[
        "update_sha256"
    ] != file_sha256(folder / "updates/run.json"):
        raise ValueError("Prepared support changed during recording")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("initial", "folder", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
