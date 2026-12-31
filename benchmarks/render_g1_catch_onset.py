"""Track the ball from free fall to bilateral support in a prepared G1 pickup.

Show the earliest and latest first contacts on the finest available clock.
Each moving movie frame corresponds to one physical sample. The hand profile
uses the very same incoming pose as the force and collision measurement.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import audit_g1_catch_onset as onset
import g1_onset_surface as surface
import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import record_g1_prepared as progress
from audit_g1_hands import LoadedMesh
from g1_ball_trials import paired
from g1_lift_storage import verify_samples
from g1_prepared_support import WINDOW
from g1_support_sensors import GROUPS, TIPS
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_rise import COLORS, FPS, NAMES, SIZE
from render_g1_rise_progress import Fingers, read
from render_g1_wrist_clearance import PHOTO

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS, DT, G1_SHA256, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def select(values):
    """Pick extremes by first load time, without filtering on the outcome."""
    if not values.size or not np.isin(values["factor"], [1, 2, 4]).all():
        raise ValueError("Expected physical onset clocks")
    ids = np.flatnonzero(values["factor"] == values["factor"].max())
    first = values["first_ms"][ids]
    return list(dict.fromkeys([int(ids[first.argmin()]), int(ids[first.argmax()])]))


def trace(mesh, source, case, slot, prior, expected):
    profile = case["profile"]
    if case["kind"] == "paired":
        rows = paired(source, profile, lift=prior)
        trial = cases.paired_group(rows, profile, nominal=case["nominal"])
        group = "标称" if case["nominal"] else "变径"
    else:
        trial = cases.training_trial(None, case)
        group = "边界" if case["kind"] == "corner" else "补充"
    factor = case["substeps"]
    radius = BALL_RADIUS + 0.001 * trial.shift[0]
    *values, velocity = next(
        onset.rollout(source, trial, [slot], factor, with_velocity=True)
    )
    states, pads, hand, _, _, gap = values
    row = onset.metrics(*values, factor=factor)
    row.update(surface.measure(mesh, states, pads, hand, factor, radius))
    if set(expected.dtype.names) != set(row):
        raise ValueError("Onset metrics differ from the displayed measurements")
    for k, value in row.items():
        np.testing.assert_allclose(value, expected[k], atol=1e-8, rtol=1e-9, err_msg=k)
    first, pair, _ = onset.events(hand)
    side = int(first.argmin())
    touch = int(first[side])
    tips = pads[..., TIPS]
    digit = int(tips[touch, side].argmax())
    if tips[touch, side, digit] <= 0:
        raise ValueError("First load did not come from a supporting fingertip")
    poses = states[:, 1:44]
    model, data = mesh.model, mesh.data
    patch = model.geom(contact_name(SIDES[side], SUPPORT[digit])).id
    cuts = []
    for t, q in enumerate(poses):
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        cut = section(model, data, mesh.meshes[side], patch, ball_radius=radius)
        if abs(cut.collider_gap - gap[t, side, digit] * 1000) > 1e-5:
            raise ValueError("Section and native fingertip sensor disagree")
        cuts.append(cut)
    return SimpleNamespace(
        label=f"{group} {profile:04d} / {slot:02d}",
        poses=poses[None],
        tips=tips[None],
        regions=pads[..., : len(PATCHES)] @ GROUPS,
        speed=1000 * np.linalg.norm(velocity, axis=-1),
        gaps=1000 * gap,
        hand=hand,
        drop=(poses[0, 38] - poses[:, 38]) * 1000,
        side=side,
        digit=digit,
        touch=touch,
        pair=pair,
        cuts=cuts,
        radius=radius,
        factor=factor,
        ms=1000 * DT / factor,
    )


def load(initial, study, *, g1=None):
    source = initial / "deploy/court.xml"
    teacher = read(initial / "deploy/manifest.json")
    train = read(initial / "train/run.json")
    weights, fit, config = progress.snapshots(study, source, train["lift_sha256"])
    path = study / "onset"
    report = read(path / "run.json")
    if (
        report["kind"] != "g1-catch-onset"
        or report.get("surface", {}).get("g1_sha256") != G1_SHA256
        or report["surface"]["threshold_n"] != surface.EPSILON_N
        or report["stop"] != WINDOW.start
        or report["threshold_n"] != THRESHOLD_N
        or report["dt"] != DT
        or report["mujoco"] != mj.__version__
        or report["support_run_sha256"] != config["support_run_sha256"]
        or report["shots"] != fit["shots"]
        or report["court_sha256"] != teacher["court_sha256"]
        or report["court_sha256"] != config["court_sha256"]
        or report["pairs_sha256"] != train["pairs_sha256"]
        or report["pairs_sha256"] != fit["pairs_sha256"]
        or config["teacher_policy_sha256"] != teacher["policy_sha256"]
        or config["teacher_policy_sha256"]
        != file_sha256(initial / "deploy/policy.onnx")
    ):
        raise ValueError("Different onset audit, pickup or teacher")
    verify_samples(path / "metrics.npy", report["metrics_sha256"])
    values = np.load(path / "metrics.npy", allow_pickle=False)
    if any(report[k] != v for k, v in onset.summary(values).items()):
        raise ValueError("Onset summary differs from measured trajectories")
    entries = [(c, j) for c in fit["cases"] for j in c["slots"]]
    if len(entries) != len(values):
        raise ValueError("Missing onset trajectory")
    mesh = LoadedMesh(g1, middle_capsule=True)
    clips = {
        i: trace(mesh, source, *entries[i], weights[0], values[i])
        for i in select(values)
    }
    return report, clips


def cues(clip):
    """Keep timing unambiguous when both hands settle in the first impact."""
    points = {0: ("初始间隙", 39), clip.touch: ("首次受力", 67)}
    points.setdefault(clip.touch - 1, ("触球前", 38))
    points.setdefault(clip.pair, ("双手承力", 49))
    points.setdefault(len(clip.hand) - 1, ("校正指令生效前", 31))
    return points


def timeline(clips):
    """Map native steps to film frames once, including each held pose."""
    cursor = 0
    for i, clip in clips.items():
        points = cues(clip)
        frames = []
        for t in range(len(clip.hand)):
            frames.append(cursor)
            cursor += points.get(t, ("", 1))[1]
        yield i, clip, frames, cursor


def catch_review(clips, shots):
    """Expose the rechecked film readings on a slider with no repeated steps."""
    groups = []
    for (i, clip, frames, end), shot in zip(timeline(clips), shots, strict=True):
        if shot["sample"] != i or len(shot["hands_n"]) != len(frames):
            raise ValueError("Misaligned first contact replay")
        groups.append(dict(shot, ms=clip.ms, frames=frames, end=end))
    return groups


def movie_info(study, report, clips):
    cursor, chapters, shots = 0, [], []
    for i, clip, frames, end in timeline(clips):
        cursor = end
        for t, (title, hold) in sorted(cues(clip).items()):
            chapters.append(
                dict(title=title, frame=frames[t], sample=i, step=t, hold=hold)
            )
        shots.append(
            dict(
                sample=i,
                label=clip.label,
                factor=clip.factor,
                side=clip.side,
                digit=clip.digit,
                touch=clip.touch,
                pair=clip.pair,
                mesh_mm=[cut.gap for cut in clip.cuts],
                collider_mm=[cut.collider_gap for cut in clip.cuts],
                drop_mm=clip.drop.tolist(),
                hands_n=clip.hand.tolist(),
                finger_n=clip.tips[0, :, clip.side, clip.digit].tolist(),
            )
        )
    chapters.append(dict(title="全部起手", frame=cursor, hold=6 * FPS))
    return dict(
        kind="g1-catch-onset-film",
        fps=FPS,
        frames=cursor + 6 * FPS,
        chapters=chapters,
        shots=shots,
        audit_sha256=file_sha256(study / "onset/run.json"),
        support_run_sha256=report["support_run_sha256"],
        court_sha256=report["court_sha256"],
    )


def chart(draw, x, label, unit, series, t):
    """Two comparable lines, with a zero reference for signed gaps."""
    lo = min(0.0, *(min(values) for _, values, _ in series))
    hi = max(0.01, *(max(values) for _, values, _ in series))
    left, top, right, bottom = x + 92, 835, x + 875, 972

    def y(z):
        return bottom - (z - lo) * (bottom - top) / (hi - lo)

    text(draw, (x, 772), label, 28)
    for i, (name, data, tint) in enumerate(series):
        suffix = f"{data[t]:+.3f}" if unit == "mm" else f"{data[t]:.2f}"
        text(draw, (x + 307 + 290 * i, 773), name, 23, tint)
        text(draw, (x + 567 + 290 * i, 772), f"{suffix} {unit}", 26, tint, "mono", "rm")
    for v in (hi, lo):
        text(draw, (left - 18, y(v)), f"{v:.1f}", 19, SOFT, "mono", "rm")
        draw.line((left, y(v), right, y(v)), SLATE, 2)
    draw.line((left, y(0), right, y(0)), "#58758a", 2)
    ticks = np.linspace(left, right, len(series[0][1]))
    draw.line((ticks[t], top - 5, ticks[t], bottom + 5), PALE, 2)
    for _, data, tint in series:
        points = [(a, y(b)) for a, b in zip(ticks, data, strict=True)]
        draw.line(points, tint, 4, joint="curve")
        a, b = points[t]
        draw.ellipse((a - 7, b - 7, a + 7, b + 7), fill=tint, outline=INK, width=2)


def side_view(view, clip, t):
    """Look tangentially along the ball at the first loaded fingertip.

    Lock the camera to the reset pose so a few millimetres of fall are
    visible without relying on a change in zoom or a moving camera.
    """
    point = view.points[0, 0, clip.digit]
    normal = view.motion.states[0, 0, 36:39] - point
    normal /= np.linalg.norm(normal)
    horizon = np.cross(normal, [0, 0, 1])
    if np.linalg.norm(horizon) < 1e-8:
        horizon = np.cross(normal, [1, 0, 0])
    horizon /= np.linalg.norm(horizon)
    tilt = np.deg2rad(-45 if clip.side else 191.25)
    axis = horizon * np.cos(tilt) + np.cross(horizon, normal) * np.sin(tilt)
    camera = (
        np.rad2deg(np.arctan2(axis[1], axis[0])),
        np.rad2deg(np.arcsin(np.clip(axis[2], -1, 1))),
        0.238,
        point + normal * clip.cuts[0].radius / 1000,
    )
    return Image.fromarray(
        view.view.frame(view.motion, t, [0], camera=camera, draw_net=False)
    )


def frame(view, clip, t, order, action):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    side = "右" if clip.side else "左"
    digit = NAMES[clip.digit]
    subtitle, _ = action
    text(draw, (40, 54), "球何时碰到手指", 42)
    text(draw, (475, 55), f"{order:02d}    {clip.label}", 27, MINT)
    text(
        draw,
        (1070, 55),
        f"球半径 {clip.radius * 1000:.2f} mm   ·   每步 {clip.ms:g} ms",
        25,
        SOFT,
        anchor="mm",
    )
    text(
        draw,
        (1590, 55),
        subtitle or f"{clip.ms * FPS / 1000:g}×",
        28,
        PALE,
        anchor="rm",
    )
    text(draw, (1870, 54), f"{clip.ms * t:.1f} ms", 36, AMBER, "mono", "rm")
    draw.line((40, 105, 1880, 105), SLATE, 2)
    text(draw, (40, 151), f"{side}手   ·   球心下落 {clip.drop[t]:.2f} mm", 30)
    profile = t < max(clip.pair, clip.touch + 1)
    if profile:
        text(draw, (926, 151), f"追踪{side}{digit}", 26, MINT, anchor="rm")
    else:
        for x, color, label in zip((560, 695, 830), COLORS, NAMES, strict=True):
            draw.ellipse((x, 143, x + 16, 159), fill=color)
            text(draw, (x + 27, 151), label, 23, color)
    text(draw, (978, 151), f"{side}{digit}剖面", 30)
    load = clip.tips[0, t, clip.side, clip.digit]
    text(
        draw,
        (1876, 151),
        f"指尖法向力   {load:.3f} N",
        28,
        MINT if load > THRESHOLD_N else SOFT,
        anchor="rm",
    )
    exposure = side_view(view, clip, t) if profile else view.show(0, t, distance=0.274)
    img.paste(exposure, (40, 193))
    sample = clip.cuts[t]
    height = max(c.collider_gap for c in clip.cuts)
    low = min(c.collider_gap for c in clip.cuts)
    # A fixed physical scale for each clip. No artificial enlargement of gaps.
    scale = min(154, 336 / max(2, height - low))
    focus = (height + low) / 2
    plot = outline(sample, scale, focus, size=PHOTO)
    img.paste(plot, (978, 193))
    text(
        draw,
        (42, 711),
        "侧面固定机位，观察球面与指尖之间的空隙。"
        if profile
        else "换到手背一侧。实心圆表示该指尖承力超过 0.1 牛。",
        22,
        SOFT,
    )
    text(
        draw,
        (984, 711),
        "橙线为球面，白线为手模，蓝线为碰撞体。负间隙表示软接触重叠。",
        22,
        SOFT,
    )
    chart(
        draw,
        40,
        "双手承力",
        "N",
        [("左手", clip.hand[:, 0], MINT), ("右手", clip.hand[:, 1], AMBER)],
        t,
    )
    chart(
        draw,
        978,
        "指尖间隙",
        "mm",
        [
            ("手模", [c.gap for c in clip.cuts], PALE),
            ("碰撞体", [c.collider_gap for c in clip.cuts], BLUE),
        ],
        t,
    )
    if t < clip.touch:
        note = "球从静止开始下落。首次受力前，逐步核对重力轨迹。"
    elif t == clip.touch:
        note = f"第一处接触在{side}{digit}。用这一步施力前的球和手的位置测量间隙。"
    elif t < clip.pair:
        note = "一只手先接球，另一只手正在靠近。双手同时承力要求每只手都超过 0.1 牛。"
    else:
        note = f"双手首次同时承力在 {clip.pair * clip.ms:g} 毫秒。后面的举球校正还没有作用到手臂。"
    text(draw, (40, 1036), note, 26, PALE)
    text(
        draw,
        (1880, 1036),
        f"完整窗口  0 – {(len(clip.hand) - 1) * clip.ms:g} ms",
        23,
        SOFT,
        anchor="rm",
    )
    return img


def card(report):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    stats = report["metrics"]
    audit = report["surface"]
    text(draw, (86, 98), "起手时，手指与球隔多远", 53)
    text(
        draw,
        (89, 184),
        f"共 {report['shots']:,} 次起手   ·   从复位到第一组校正指令生效前   ·   逐个物理步测量",
        30,
        SOFT,
    )
    for x, label in zip(
        (100, 946, 1350, 1770),
        ("两手与球的距离及受力时间", "最小", "均值", "最大"),
        strict=True,
    ):
        text(draw, (x, 292), label, 29, SOFT, anchor="lm" if x == 100 else "rm")
    fields = [
        ("复位时较近一只手的可见间隙", "initial_mesh_mm", "mm"),
        ("首次受力前球心下落距离", "first_drop_mm", "mm"),
        ("第一只手开始受力", "first_ms", "ms"),
        ("双手同时超过 0.1 牛", "pair_ms", "ms"),
        ("各手承力前的最大可见重叠", "max_free_overlap_mm", "mm"),
    ]
    for i, (title, field, unit) in enumerate(fields):
        y = 377 + i * 84
        draw.line((90, y - 43, 1815, y - 43), SLATE, 2)
        text(draw, (100, y), title, 31)
        for x, k in zip((946, 1350, 1770), ("min", "mean", "max"), strict=True):
            text(draw, (x, y), f"{stats[field][k]:.3f} {unit}", 32, MINT, "mono", "rm")
    for y, k, n in (
        (845, "hand_samples", "整手最近点"),
        (905, "patch_rays", "受力部位射线"),
    ):
        count = audit["loaded_" + k]
        failures = audit["separated_" + k]
        text(draw, (102, y), f"{n}     {count:,} 个受力采样", 28, PALE)
        text(
            draw,
            (1770, y),
            f"可见间隙为正     {failures:,} 次",
            30,
            RED if failures else MINT,
            anchor="rm",
        )
    text(
        draw,
        (101, 1007),
        "几何检查统计法向力大于 0.000001 牛的采样。每只手可以有多个受力点，同一次投篮有多个相关采样。",
        25,
        SOFT,
    )
    return img


def render(initial, study, output, *, g1=None, preview=False):
    report, clips = load(initial, study, g1=g1)
    info = movie_info(study, report, clips)
    output.mkdir(exist_ok=False, parents=True)
    final = card(report)
    final.save(output / "summary.png")

    def frames():
        for i, clip in enumerate(clips.values(), 1):
            points = cues(clip)
            with closing(
                View(
                    g1,
                    *PHOTO,
                    form="adaptive",
                    inscribed=True,
                    middle_capsule=True,
                    ball_radius=clip.radius,
                )
            ) as camera:
                view = Fingers(camera, clip, side=clip.side)
                for t in range(len(clip.hand)):
                    if preview and t not in points:
                        continue
                    action = points.get(t, ("", 1))
                    img = frame(view, clip, t, i, action)
                    if t == clip.touch and i == 1:
                        img.save(output / "poster.jpg", quality=95)
                    if preview:
                        img.save(output / f"shot-{i}-{t:03d}.png")
                    else:
                        for _ in range(action[1]):
                            yield img
        if not preview:
            for _ in range(6 * FPS):
                yield final

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(**info, video_sha256=file_sha256(output / "replay.mp4")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "study", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
