"""Replay a plate collision after a new lift command takes effect.

Pick the worst plate clearance in the second decision's first 50 ms on the
reference run. Rebuild the same reset and original noise on each APG update,
including its own lift readout. Keep the two views on the same physics tick.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_distal_surfaces import nearest_rubber
from audit_g1_hands import Surface
from g1_support_sensors import GUARDS
from PIL import Image, ImageDraw
from render_g1_contact_section import outline, section
from render_g1_prepared import read_progress, trace
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_wrist_clearance import BLUE, FPS, HOT, PHOTO, SIZE, VIEWS, WristPair

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.basketball.hand_geometry import contact_name
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def choose(rows):
    """Choose only a reference shot whose absolute minimum is in this window."""
    plates = [GUARDS.index(contact_name(side, "plate_guard")) for side in SIDES]
    tick = rows["nearest_guard_tick"]
    mask = (tick >= grip.LIFT.start) & (tick < LIFT.stop)
    mask &= np.isin(rows["nearest_guard_id"], plates)
    if not mask.any():
        raise ValueError("No plate minimum inside the lift interval")
    i = int(np.where(mask, rows["min_guard_mm"], np.inf).argmin())
    return i, SIDES[plates.index(int(rows["nearest_guard_id"][i]))]


def replay(batch, i, side):
    source, weights, fit, _, entries, data = batch
    return trace(
        source,
        "guard",
        weights,
        *entries[i],
        data[:, i],
        continuous=fit.get("continuous_span", False),
        plate_side=side,
    )


def combine(clip, reference):
    """Keep the left column fixed while reviewing updates in the right column."""
    current = clip.wrist
    other = current if reference is None else reference.wrist
    if any(
        getattr(current, k) != getattr(other, k)
        for k in ("start", "side", "radius", "factor", "delay")
    ):
        raise ValueError("Different wrist clock, side or ball")
    for k in ("poses", "gap", "normal", "tips"):
        np.testing.assert_array_equal(getattr(other, k)[1], getattr(current, k)[1])
    left = 1 if reference is None else -1

    def join(k):
        return np.concatenate((getattr(other, k)[[left]], getattr(current, k)[1:]))

    return replace(
        current,
        **{k: join(k) for k in ("poses", "gap", "normal", "tips", "minimum", "peak")},
        caption=f"{clip.label}    /    物理步长 {1000 * DT / clip.factor:g} ms",
    )


def timeline(wrist, ref):
    """Each frame range identifies exactly one solver step and one checkpoint."""
    final = len(wrist.gap) - 1
    base = 0 if ref else final
    focus = int(wrist.gap[base].argmin())
    peak = int(wrist.normal[base].argmax()) if wrist.peak[base] > 1e-6 else focus
    rows = []
    chapters = []
    frame = 0

    def add(mode, j, t, hold, title=None):
        nonlocal frame
        rows.append(dict(frame=frame, mode=mode, update=j - 1, tick=t, hold=hold))
        if title:
            chapters.append(dict(frame=frame, title=title))
        frame += hold

    for mode, hold in enumerate((70, 88, 110)):
        for t in range(wrist.gap.shape[1]):
            if mode == 1 and t == peak and peak != focus:
                add(mode, final, t, 72, "腕板受力峰值")
                continue
            add(
                mode,
                final,
                t,
                hold if t == focus else 1,
                VIEWS[mode] if t == focus else None,
            )
    for j in range(1, final + 1):
        t = int(wrist.gap[j].argmin())
        add(3, j, t, 80 if j in (1, final) else 47, "逐轮最低间隙" if j == 1 else None)
    add(4, final, focus, 175, "全段受力")
    return rows, chapters, frame, focus


def casing(wrist, g1):
    """Exact global nearest triangles, independent of the plate-normal cut."""
    model = visual_model(
        g1, 80, 60, form="adaptive", middle_capsule=True, ball_radius=wrist.radius
    )
    mesh = Surface(model, wrist.side, housing=True)
    data = mj.MjData(model)
    local = np.empty((*wrist.gap.shape, 3))
    for j, t in np.ndindex(wrist.gap.shape):
        data.qpos[:] = wrist.poses[j, t]
        mj.mj_kinematics(model, data)
        local[j, t] = (data.qpos[36:39] - data.xpos[mesh.body]) @ data.xmat[
            mesh.body
        ].reshape(3, 3)
    return nearest_rubber(model, mesh, local, radius=wrist.radius)[0]


def load(initial, folder, reference=None, *, g1=None):
    main = read_progress(initial, folder)
    other = read_progress(initial, reference) if reference else main
    i, side = choose(other[5][-1])
    case, slot = other[4][i]
    if reference:
        for k in ("cases", "warm_start_sha256", "rise_run_sha256"):
            if main[2].get(k) != other[2].get(k):
                raise ValueError(f"Unmatched plate training runs at {k}")
    clip = replay(main, i, side)
    compare = replay(other, i, side) if reference else None
    wrist = combine(clip, compare)
    rows, chapters, count, focus = timeline(wrist, reference is not None)
    ref = other[5][-1, i]
    np.testing.assert_allclose(
        (
            wrist.minimum[0 if reference else -1],
            wrist.time_ms(focus) - 1000 * DT * wrist.delay,
        ),
        (ref["min_guard_mm"], ref["nearest_guard_tick"] * DT * 1000),
        atol=1e-6,
        rtol=0,
    )

    def digest(path):
        return {k: file_sha256(path / k / "run.json") for k in ("progress", "updates")}

    labels = ["对照组末轮" if reference else "训练初值", "训练初值"]
    labels.extend(f"第 {j} 轮" for j in range(1, len(wrist.gap) - 1))
    info = dict(
        kind="g1-lift-plate-window",
        population="training",
        deployment=False,
        mujoco=mj.__version__,
        dt=DT,
        fps=FPS,
        frames=count,
        chapters=chapters,
        teacher_policy_sha256=main[3]["teacher_policy_sha256"],
        source=digest(folder),
        reference=digest(reference) if reference else None,
        sample={**case, "slots": [slot]},
        row=i,
        side=side,
        delay=wrist.delay,
        radius=wrist.radius,
        focus=focus,
        start=wrist.start,
        labels=labels,
        minimum_mm=wrist.minimum.tolist(),
        shell_mm=casing(wrist, g1).tolist(),
        peak_n=wrist.peak.tolist(),
        loaded_ms=((wrist.normal > 1e-6).sum(1) * (1000 * DT / wrist.factor)).tolist(),
        at_minimum_ms=[wrist.time_ms(int(row.argmin())) for row in wrist.gap],
        focus_time_ms=wrist.time_ms(focus),
        timeline=rows,
    )
    return info, wrist


def review(info, wrist):
    """Send paired direct geometry and constraint readings to the offline player."""
    result = []
    for row in info["timeline"]:
        j, t = row["update"] + 1, row["tick"]

        def point(i, t=t):
            return dict(
                label=info["labels"][i],
                gap_mm=float(wrist.gap[i, t]),
                shell_mm=info["shell_mm"][i][t],
                force_n=float(wrist.normal[i, t]),
                tip_n=float(wrist.tips[i, t].min()),
                peak_n=float(wrist.peak[i]),
                loaded_ms=info["loaded_ms"][i],
                minimum_mm=float(wrist.minimum[i]),
            )

        result.append(
            dict(
                frame=row["frame"],
                mode=row["mode"],
                ms=wrist.time_ms(t),
                left=point(0),
                right=point(j),
            )
        )
    return result


def report(info, wrist):
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    side = "左" if wrist.side == "left" else "右"
    text(dr, (72, 80), f"{side}腕板与篮球   /   举球开始后 50 毫秒", 43)
    text(dr, (1840, 80), wrist.caption, 28, MINT, anchor="rm")
    dr.line((72, 144, 1848, 144), SLATE, 2)
    x = (113, 670, 963, 1285, 1520, 1796)
    for i, label in enumerate(
        (
            "同一起手",
            "外壳最小 mm",
            "胶囊最小 mm",
            "胶囊最近 ms",
            "峰值力 N",
            "承力时间 ms",
        )
    ):
        text(dr, (x[i], 215), label, 30, SOFT, anchor="lm" if not i else "rm")
    items = [0, len(wrist.gap) - 1]
    if info["reference"]:
        items.insert(1, 1)
    else:
        ids = np.flatnonzero(wrist.peak[1:-1] > 1e-6)
        if len(ids):
            items.insert(1, int(ids[0]) + 1)
    for r, i in enumerate(items):
        y = 333 + r * 146
        dr.rounded_rectangle((73, y - 58, 1847, y + 58), 14, fill="#102638")
        label = info["labels"][i]
        if not info["reference"] and i == items[1] and len(items) == 3:
            label += "  ·  首次承力"
        tint = HOT if wrist.peak[i] > 1e-6 else MINT
        values = [
            label,
            f"{min(info['shell_mm'][i]):+.4f}",
            f"{wrist.minimum[i]:+.4f}",
            f"{info['at_minimum_ms'][i]:g}",
            f"{wrist.peak[i]:.3f}",
            f"{info['loaded_ms'][i]:g}",
        ]
        for k, v in enumerate(values):
            text(
                dr,
                (x[k], y),
                v,
                34,
                PALE
                if k == 0
                else HOT
                if k == 1 and min(info["shell_mm"][i]) < 0
                else tint,
                anchor="lm" if not k else "rm",
            )
    dr.line((72, 760, 1848, 760), SLATE, 2)
    text(
        dr,
        (88, 834),
        f"同一球、同一侧腕板。时刻从实际开始仿真算起，包含 {1000 * DT * wrist.delay:g} 毫秒的驱动延迟。",
        29,
    )
    text(
        dr,
        (88, 905),
        "负间隙表示几何重叠。承力时间按法向力超过 0.000001 牛的物理步累计。",
        28,
        SOFT,
    )
    text(dr, (88, 980), "训练条件复查    /    单次举球    /    未接入实机", 26, AMBER)
    return image


def render(initial, folder, output, *, reference=None, g1=None, preview=False):
    info, wrist = load(initial, folder, reference, g1=g1)
    output.mkdir(exist_ok=False, parents=True)
    pair = replace(
        wrist,
        **{
            key: getattr(wrist, key)[[0, -1]]
            for key in ("poses", "gap", "normal", "tips", "minimum", "peak")
        },
    )

    def images():
        with closing(
            View(
                g1,
                *PHOTO,
                form="adaptive",
                inscribed=True,
                middle_capsule=True,
                ball_radius=wrist.radius,
            )
        ) as view:
            camera = WristPair(view, pair)
            training = WristPair(view, wrist)
            shell = Surface(view.model, wrist.side, housing=True)
            for row in info["timeline"]:
                mode, j, t, hold = (
                    row["mode"],
                    row["update"] + 1,
                    row["tick"],
                    row["hold"],
                )
                if preview and (
                    hold == 1 or mode == 3 and j not in (1, 4, len(wrist.gap) - 1)
                ):
                    continue
                labels = (info["labels"][0], info["labels"][j])
                if mode < 3:
                    freeze = (
                        "慢放"
                        if hold == 1
                        else "最近"
                        if t == info["focus"]
                        else "峰值"
                    )
                    image = camera.frame(mode, t, labels, freeze_label=freeze)
                    if mode == 2:
                        sections(image, training, shell, j, t, info)
                        dr = ImageDraw.Draw(image)
                        dr.rectangle((28, 991, 1310, 1060), fill=INK)
                        text(
                            dr,
                            (40, 1029),
                            "白线是腕壳外形，蓝线是保护胶囊。标注间隙取整个腕壳到球的最短距离，最近点可能在剖面外。",
                            23,
                            SOFT,
                        )
                    if t == info["focus"] and mode == 1:
                        image.save(output / "poster.jpg", quality=96)
                elif mode == 3:
                    image = update_frame(training, j, t, labels)
                    sections(image, training, shell, j, t, info)
                else:
                    image = report(info, wrist)
                if preview:
                    image.save(output / f"{mode}-{j}-{t}.jpg", quality=96)
                else:
                    for _ in range(hold):
                        yield image

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    for path, key in ((folder, "source"), (reference, "reference")):
        if path and any(
            file_sha256(path / k / "run.json") != v for k, v in info[key].items()
        ):
            raise ValueError("Training data changed during rendering")
    write_json(
        output / "run.json", dict(info, video_sha256=file_sha256(output / "replay.mp4"))
    )


def sections(image, camera, shell, j, t, info):
    model, data = camera.view.model, camera.view.data
    items = []
    for i in (0, j):
        data.qpos[:] = camera.clip.poses[i, t]
        mj.mj_fwdPosition(model, data)
        item = section(
            model,
            data,
            shell,
            camera.plate,
            ball_radius=camera.clip.radius,
            housing=True,
        )
        if (
            abs(camera.clip.gap[i, t] - item.collider_gap) > 1e-6
            or item.gap < info["shell_mm"][i][t] - 1e-6
        ):
            raise ArithmeticError("Wrist profile conflicts with the plate or shell")
        items.append(item)
    height = [v for p in items for v in (0, p.collider_gap, p.collider_gap - p.gap)]
    lo, hi = min(height), max(height)
    scale = min(242, 280 / max(hi - lo, 1e-7))
    for i, x, item in zip((0, j), (40, 980), items, strict=True):
        panel = outline(item, scale, (lo + hi) / 2, size=PHOTO)
        dr = ImageDraw.Draw(panel)
        gap = info["shell_mm"][i][t]
        dr.rounded_rectangle((14, 14, 490, 70), 10, fill=INK)
        text(dr, (32, 42), "可见腕壳最小间隙", 24, PALE)
        text(dr, (470, 42), f"{gap:+.4f} mm", 27, HOT if gap < 0 else MINT, anchor="rm")
        image.paste(panel, (x, 170))


def update_frame(camera, j, t, labels):
    clip = camera.clip
    image = Image.new("RGB", SIZE, INK)
    dr = ImageDraw.Draw(image)
    text(dr, (40, 49), "逐轮复查    /    腕板离篮球最近的一刻", 39, PALE)
    text(dr, (1415, 49), f"{clip.time_ms(t):g} ms", 31, AMBER, anchor="rm")
    text(dr, (1880, 49), f"APG    {j - 1} / {len(clip.gap) - 2}", 31, MINT, anchor="rm")
    dr.line((40, 91, 1880, 91), fill=SLATE, width=2)
    for i, x, label in ((0, 40, labels[0]), (j, 980, labels[1])):
        text(dr, (x, 134), label, 31, PALE if i == 0 else MINT)
        gap, force = clip.gap[i, t], clip.normal[i, t]
        text(
            dr,
            (x + 540, 134),
            f"{gap:+.4f} mm",
            30,
            HOT if gap < 0 else BLUE,
            anchor="rm",
        )
        text(
            dr,
            (x + 896, 134),
            f"{force:.3f} N",
            30,
            HOT if force > 1e-6 else MINT,
            anchor="rm",
        )

    for x, title, v, tint, unit in (
        (40, "最低间隙", clip.minimum[1:], BLUE, "mm"),
        (980, "腕板受力峰值", clip.peak[1:], HOT, "N"),
    ):
        text(dr, (x + 8, 709), title, 27, PALE)
        text(dr, (x + 895, 709), f"{v[j - 1]:.4f} {unit}", 30, tint, anchor="rm")
        lo, hi = min(v.min(), 0), max(v.max(), 1e-4)
        step = (hi - lo) / 149

        def y(b, lo=lo, step=step):
            return 900 - (b - lo) / step

        xx = np.linspace(x + 45, x + 855, len(v))
        dr.line((xx[0], y(0), xx[-1], y(0)), fill=SOFT, width=2)
        dr.line([(a, y(b)) for a, b in zip(xx, v, strict=True)], fill=SLATE, width=5)
        for index, (a, b) in enumerate(zip(xx, v, strict=True)):
            active = index == j - 1
            r = 9 if active else 5
            dr.ellipse(
                (a - r, y(b) - r, a + r, y(b) + r), fill=tint if active else SOFT
            )
            if len(v) < 17 or active or index % 4 == 0:
                text(
                    dr, (a, 948), str(index), 22, tint if active else SOFT, anchor="mm"
                )
    dr.line((40, 985, 1880, 985), fill=SLATE, width=2)
    text(
        dr,
        (40, 1032),
        "两栏对齐到右栏这一轮的最低间隙时刻。下图统计每轮最初 50 毫秒的最低间隙和最大法向力。",
        23,
        SOFT,
    )
    text(dr, (1880, 1032), clip.caption, 23, MINT, anchor="rm")
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("initial", "folder", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
