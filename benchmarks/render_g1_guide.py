"""Replay guide-hand recontacts with the original physics and net.

The pad-edge examples and any selected paired rows are development regressions.
Find the first unloaded interval and subsequent contact from the measured
normal force. Align both sides to the original recontact peak, including
the three adjacent physical cross sections. For a control where neither
policy recontacts the ball, align to the previous policy's final loaded
step. Measure the visible little fingertip along its collision normal.
"""

import argparse
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from audit_g1_patches import radial_gap
from evaluate_g1_drive_transfer import LABELS, verified_pairs
from g1_pad_edges import RECONTACTS
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, PLOT, outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_response import camera

from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, MIDDLE_CAPSULE_SHA256, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

W, H = 1920, 1080
IMAGE = (900, 552)
FPS = 50
MS = round(1000 * DT)
EPS = 1e-6
TINT = AMBER, MINT


def intervals(normal):
    """First loaded step and exclusive end of each uninterrupted contact."""
    active = np.asarray(normal) > EPS
    edges = np.flatnonzero(np.diff(np.r_[False, active, False]))
    return edges.reshape(-1, 2).tolist()


def guide_peak(loads, *, allow_clean=False):
    """Use the recontact peak or the old hand's last loaded step for a clean pair."""
    runs = [intervals(y) for y in loads]
    if allow_clean and all(len(run) == 1 for run in runs):
        leave = runs[0][0][1]
        if leave < 18 or leave + 3 >= min(map(len, loads)):
            raise ValueError("Incomplete guide withdrawal")
        return runs, leave, leave - 1
    if len(runs[0]) != 2 or len(runs[1]) != 1:
        raise ValueError(
            "Expected one earlier recontact and an uninterrupted updated throw"
        )
    leave = runs[0][0][1]
    first, end = runs[0][1]
    if runs[1][0][1] > first or leave + 2 >= first:
        raise ValueError("Expected a separate contact after both hands withdrew")
    peak = first + int(np.argmax(loads[0][first:end]))
    return runs, leave, peak


def measure(view, trial, shots):
    left = Surface(view.model, "left")
    patch = view.model.geom(contact_name("left", "little")).id
    radius = trial["radius"]
    loads = [r.hand_region_loads_n[:, 0].sum(-1) for r in shots]
    runs, leave, onset = guide_peak(
        loads, allow_clean=trial["spot"]["name"].startswith("paired-")
    )
    ticks = np.arange(leave - 18, onset + 5)
    panes = []
    for r, hand, contacts in zip(shots, loads, runs, strict=True):
        clip = Recording(
            dict(court="arena", form="adaptive"),
            [r.metrics],
            r.states[None],
            r.commands[None],
            r.net[None],
            r.hand_region_loads_n[None],
        )
        little = r.hand_patch_loads_n[:, 0, list(PATCHES).index("little")]
        model, data = view.model, view.data
        gaps = []
        centers = []
        samples = {}
        for k in ticks:
            data.qpos[:] = r.states[k, : model.nq]
            mj.mj_fwdPosition(model, data)
            gap = radial_gap(
                model, data, left.geom, patch, r.states[k, 36:39], ball_radius=radius
            )
            if little[k] > EPS and gap > 1.0e-4:
                raise ArithmeticError("Loaded finger outside the visible contact")
            gaps.append(float(gap))
            centers.append(data.geom_xpos[patch].copy())
            if abs(k - onset) <= 1:
                samples[k] = section(model, data, left, patch, ball_radius=radius)
        if len(runs[0]) > 1:
            first, end = runs[0][1]
            if np.any(np.abs(little[first:end] - hand[first:end]) > EPS):
                raise ArithmeticError(
                    "The guide contact is not isolated to the little finger"
                )
        meta = dict(
            contacts=contacts,
            hand_n=hand[ticks].tolist(),
            little_n=little[ticks].tolist(),
            mesh_gap_mm=gaps,
            sections=[
                dict(tick=int(k), mesh_mm=s.gap, collider_mm=s.collider_gap)
                for k, s in samples.items()
            ],
            made=r.metrics["made"],
            swish=r.metrics["swish"],
            release_s=r.metrics["release_s"],
            peak_demand_fraction=r.metrics["peak_demand_fraction"],
            free_radial_cm=r.metrics["free_radial_cm"],
            radial_cm=r.metrics["radial_cm"],
        )
        panes.append(
            dict(clip=clip, data=meta, centers=np.asarray(centers), samples=samples)
        )
    return leave, onset, ticks, panes


def cuts(clip, leave, onset):
    """Each tuple gives a view, simulation tick, frame count and optional caption."""
    for k in range(0, len(clip.states[0]) - 1, 10):
        yield "wide", k, 1, "全程回放"
    pause = {
        leave: (47, "左手卸力"),
        (onset + leave) // 2: (34, "小指与篮球分离"),
        onset: (82, "同一时刻的左手"),
    }
    clean = onset < leave
    if clean:
        pause = {onset: (82, "固定动作的末次承力")}
    for k in range(leave - 18, onset + 1):
        count, title = pause.get(k, (2, "辅助手撤离"))
        yield "hand", k, count, title
    for k, count, title in (
        (onset - 1, 55, "前一帧"),
        (onset, 145, "卸力对照" if clean else "二次接触"),
        (onset + 1, 55, "后一帧"),
    ):
        yield "slice", k, count, title
    for k in range(onset + 1, onset + 5):
        yield "hand", k, 2, "辅助手撤离"
    path = clip.states[0, :, 38] - RIM_HEIGHT
    descending = np.flatnonzero((path[1:] <= 0) & (path[:-1] > 0))
    if not len(descending):
        raise ValueError("No descending crossing in the updated reference shot")
    crossing = int(descending[0])
    stop = min(crossing + 130, len(path) - 1)
    for k in range(crossing - 126, stop, 2):
        yield "net", k, 1, "篮筐回放"
    yield "net", stop, 52, "两次出手的结果"


def chart(draw, x, ticks, data, index, peak):
    y = 855
    left, right = x + 120, x + 615
    text(draw, (x + 3, y - 38), "左手", 24, SOFT)
    text(draw, (x + 3, y + 1), "法向力", 24, SOFT)
    text(draw, (left, y + 58), f"{ticks[0] * MS} ms", 21, SOFT, "mono")
    text(draw, (right, y + 58), f"{ticks[-1] * MS} ms", 21, SOFT, "mono", "rm")
    coords = np.linspace(left, right, len(ticks)).round().astype(int)
    h = data["hand_n"]
    height = np.round(y + 30 - np.asarray(h) * 122 / peak).astype(int)
    draw.line((left, y + 30, right, y + 30), SLATE, 3)
    draw.line((left, y - 92, right, y - 92), SLATE, 2)
    text(draw, (left, y - 115), f"{peak} N", 19, SOFT, "mono")
    draw.line(list(zip(coords.tolist(), height.tolist(), strict=True)), SOFT, 4)
    if index is None:
        return
    a, b = int(coords[index]), int(height[index])
    draw.line((a, y - 99, a, y + 31), BLUE, 2)
    draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=PALE)
    gap = data["mesh_gap_mm"][index]
    text(draw, (x + 896, 781), f"{h[index]:.2f} N", 37, PALE, "mono", "rm")
    text(draw, (x + 896, 838), "小指表面间隙", 22, SOFT, anchor="rm")
    text(
        draw,
        (x + 896, 889),
        f"{gap:+.2f} mm",
        32,
        MINT if gap > 0 else AMBER,
        "mono",
        "rm",
    )


def outcome(pane):
    d = pane["data"]
    if d["swish"]:
        return "空心"
    return "碰筐命中" if d["made"] else "未中"


def still_layout(img, panes, tick):
    draw = ImageDraw.Draw(img)
    samples = [p["samples"][tick] for p in panes]
    low = min(min(s.collider_gap, s.collider_gap - s.gap, 0.0) for s in samples)
    high = max(max(s.collider_gap, s.collider_gap - s.gap, 0.0) for s in samples)
    scale = min(73.0, (PLOT[1] - 70) / max(1.0e-8, high - low))
    for x, sample in zip((40, 978), samples, strict=True):
        img.paste(outline(sample, scale, (high + low) / 2), (x + 172, 475))
        draw.rectangle((x, 475, x + 171, 726), fill=INK)
        text(draw, (x + 6, 514), "碰撞体间隙", 24, SOFT)
        text(draw, (x + 6, 590), f"{sample.collider_gap:+.2f}", 32, BLUE, "mono")
        text(draw, (x + 6, 638), "mm", 25, SOFT, "mono")


def frame(view, trial, index, panes, ticks, leave, onset, action):
    style, tick, count, title = action
    hand = style in ("hand", "slice")
    still = count > 2
    img = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(img)
    spot = Spot(**trial["spot"])
    rate = {"wide": "1×", "hand": "0.05×", "net": "0.2×"}
    text(draw, (41, 49), "左手撤离", 42)
    text(draw, (263, 52), f"第 {index + 1} 球    {title}", 29, MINT)
    text(
        draw,
        (1096, 52),
        f"{spot.distance:.1f} 米    球半径 {trial['radius'] * 1000:.1f} mm    延迟 {trial['delay'] * MS} ms",
        25,
        SOFT,
        anchor="mm",
    )
    text(draw, (1618, 52), "定格" if still else rate[style], 27, SOFT, anchor="rm")
    text(draw, (1878, 51), f"{MS * tick:03d} ms", 34, PALE, "mono", "rm")
    draw.line((40, 95, 1878, 95), SLATE, 2)
    peak = max(10, 10 * int(np.ceil(max(max(p["data"]["hand_n"]) for p in panes) / 10)))
    q = int(tick - ticks[0])
    if hand:
        center = np.mean([p["centers"][q] for p in panes], axis=0)
        start = leave if onset > leave else leave - 18
        fraction = np.clip((tick - start) / (onset - start), 0.0, 1.0)
        blend = fraction * fraction * (3 - 2 * fraction)
        # During the first unloading the little finger is still on the
        # far side in the recontact view. Track it from outside the hand.
        angle = -48 + 42 * blend if onset > leave else -104 + 25 * blend
        center[2] -= 0.018 if style == "slice" else 0.001
        shot_camera = (
            float(np.rad2deg(spot.yaw) + angle),
            -9,
            0.196 if style == "slice" else 0.347,
            center,
        )
    else:
        shot_camera = camera(panes[0]["clip"], spot, tick, style)
    for j, (p, x) in enumerate(zip(panes, (40, 978), strict=True)):
        record = p["clip"]
        data = p["data"]
        tint = TINT[j]
        title = ("早期策略", "更新策略")[j]
        if spot.name.startswith("paired-"):
            title = ("固定推球动作", "指压反馈与重新瞄准")[j]
        text(draw, (x + 6, 136), title, 29, tint)
        if hand:
            state = "受力" if data["hand_n"][q] > EPS else "无载"
            if tick == onset and j == 0 and onset > leave:
                state = "小指再次碰球"
            text(draw, (x + 894, 136), state, 27, tint, anchor="rm")
        elif style == "net":
            text(draw, (x + 894, 136), outcome(p), 29, tint, anchor="rm")
        else:
            text(
                draw,
                (x + 894, 136),
                f"出手  {round(data['release_s'] * 1000)} ms",
                24,
                SOFT,
                anchor="rm",
            )
        im = Image.fromarray(
            view.frame(record, tick, [0], camera=shot_camera, traces=style == "wide")
        )
        if hand and still:
            a, b = view.project(p["centers"][q])
            overlay = ImageDraw.Draw(im)
            for pen, width in [(INK, 7), (tint, 4)]:
                overlay.ellipse(
                    (a - 14, b - 14, a + 14, b + 14), outline=pen, width=width
                )
        img.paste(im, (x, 175))
        chart(draw, x, ticks, data, q if hand else None, peak)
        if not hand:
            text(draw, (x + 891, 785), "左手再接触", 23, SOFT, anchor="rm")
            text(
                draw,
                (x + 891, 849),
                f"{len(data['contacts']) - 1} 次",
                37,
                tint,
                anchor="rm",
            )
    draw.line((40, 946, 1878, 946), SLATE, 2)
    if style == "slice":
        still_layout(img, panes, tick)
        for i, (label, tint) in enumerate(
            (("篮球表面", AMBER), ("手模", PALE), ("碰撞体", BLUE), ("间隙", MINT))
        ):
            a = 44 + 196 * i
            draw.line((a, 1010, a + 34, 1010), tint, 5)
            text(draw, (a + 50, 1010), label, 24)
        footer = "剖面按同一比例绘制。负值表示软接触重叠，正值表示分离。"
    elif hand:
        text(
            draw, (42, 1011), "圆圈标出左手小指。法向力取左手全部接触点之和。", 25, SOFT
        )
        footer = f"两次回放对齐到同一物理步。每步 {MS} 毫秒。"
    else:
        caption = "复现压力测试中的撤手回碰，按原始条件重新投篮。"
        if spot.name.startswith("paired-"):
            case = "已知回碰样本" if onset > leave else "两次都无回碰"
            caption = f"{spot.name}    {case}，两侧均从复位开始运行 ONNX。"
        text(draw, (42, 1011), caption, 25, SOFT)
        footer = "两侧使用相同的初始姿态、指垫参数和传感器噪声。"
    text(draw, (1878, 1011), footer, 24, SOFT, anchor="rm")
    return img


def paired_card(chapter):
    """Summarize one known regression, including all arena contacts."""
    image = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(image)
    tick = chapter["focus_tick"]
    t = tick - chapter["first_tick"]
    text(draw, (84, 86), "左手撤离与投篮结果", 49)
    text(draw, (1820, 86), chapter["trial"]["spot"]["name"], 33, MINT, "mono", "rm")
    draw.line((84, 154, 1830, 154), SLATE, 3)
    headings = (
        "左手回碰时长",
        f"{tick * MS} 毫秒时的左小指力",
        "同一时刻的小指表面间隙",
        "全程最大力矩请求占上限",
        "离手预测的过圈偏差",
        "完整球场结果",
    )
    for i, label in enumerate(headings):
        text(draw, (105, 315 + 97 * i), label, 34, PALE)
        draw.line((95, 362 + 97 * i, 1825, 362 + 97 * i), SLATE, 2)
    for key, x, title, color in (
        ("previous", 1190, "固定推球动作", AMBER),
        ("current", 1800, "指压反馈与重新瞄准", MINT),
    ):
        text(draw, (x, 220), title, 36, color, anchor="rm")
        row = chapter[key]
        duration = sum(b - a for a, b in row["contacts"][1:]) * MS
        miss = row["free_radial_cm"]
        values = (
            f"{duration} ms",
            f"{row['little_n'][t]:.2f} N",
            f"{row['mesh_gap_mm'][t]:+.2f} mm",
            f"{100 * row['peak_demand_fraction']:.2f} %",
            "—" if miss is None else f"{10 * miss:.2f} mm",
            outcome(dict(data=row)),
        )
        for i, value in enumerate(values):
            text(
                draw,
                (x, 315 + 97 * i),
                value,
                39,
                color,
                "mono" if i < 5 else "cn",
                "rm",
            )
    text(
        draw,
        (101, 930),
        "两份 ONNX 使用相同的初态与编码器噪声。力矩请求取限幅前数值，正间隙表示小指已离开球面。",
        28,
        SOFT,
    )
    text(
        draw,
        (101, 1000),
        "两次都未回碰，定格在固定动作最后承力的时刻。请同时比较撤手和投篮结果。"
        if chapter["recontact_tick"] is None
        else "已知回碰的开发样本，不能据此估计其他投篮的命中率。",
        28,
        SOFT,
    )
    return image


def render(root, previous, output, *, report_name="edges", g1=None, preview=False):
    import json

    stored = json.loads((root / report_name / "summary.json").read_bytes())
    paired = stored.get("response") == "paired-row"
    focus = stored["paired_rows"] if paired else stored.get("pad_indices", RECONTACTS)
    report, cases = verified_pairs(
        root, list(range(len(focus))), previous=previous, report_name=report_name
    )
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def images():
        start = 0
        for i, trial, shots in cases:
            if paired:
                profile, slot = focus[i]
                expected = f"paired-{profile:05d}-{slot:02d}"
            else:
                expected = f"pad-{focus[i]:05d}"
            if trial["spot"]["name"] != expected:
                raise ValueError("Expected the recorded guide-hand trial sequence")
            with closing(
                View(
                    g1,
                    *IMAGE,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    middle_capsule=report["current"]["court_sha256"]
                    == MIDDLE_CAPSULE_SHA256,
                    ball_radius=trial["radius"],
                )
            ) as view:
                leave, onset, ticks, panes = measure(view, trial, shots)
                record = dict(
                    index=i,
                    trial=trial,
                    leave_tick=leave,
                    recontact_tick=panes[0]["data"]["contacts"][1][0]
                    if onset > leave
                    else None,
                    peak_tick=onset if onset > leave else None,
                    focus_tick=onset,
                    start_frame=start,
                    first_tick=int(ticks[0]),
                    last_tick=int(ticks[-1]),
                    **{k: p["data"] for k, p in zip(LABELS, panes, strict=True)},
                )
                chapters.append(record)
                # The missed shot can rebound above the hoop until recording ends.
                # Keep both clocks aligned to the updated shot's descending pass.
                for action in cuts(panes[1]["clip"], leave, onset):
                    style, tick, count, title = action
                    if preview and not (count > 2 or (style == "wide" and tick == 460)):
                        continue
                    image = frame(view, trial, i, panes, ticks, leave, onset, action)
                    if preview:
                        image.save(output / f"{i}-{style}-{tick}.jpg", quality=95)
                        continue
                    if tick == onset:
                        if style == "hand":
                            record["focus_frame"] = start
                            if i == 0:
                                image.save(output / "poster.jpg", quality=96)
                        if style == "slice":
                            record["section_frame"] = start
                            image.save(output / f"section-{i}.jpg", quality=96)
                    if style == "net":
                        record.setdefault("net_frame", start)
                    for _ in range(count):
                        yield image
                    start += count
                if paired:
                    card = paired_card(record)
                    record["summary_frame"] = start
                    if preview:
                        card.save(output / f"{i}-result.jpg", quality=96)
                    else:
                        for _ in range(FPS * 5):
                            yield card
                        start += FPS * 5
                record["end_frame"] = start
                print(i, start, flush=True)

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-guide-release",
            dt=DT,
            fps=FPS,
            frames=chapters[-1]["end_frame"],
            report=report_name,
            chapters=chapters,
            pairs_sha256=report["pairs_sha256"],
            policy_sha256=report["current"]["policy_sha256"],
            previous_sha256=report["previous"]["policy_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--report-name", default="edges")
    p.add_argument("--g1", type=Path)
    p.add_argument("--preview", action="store_true")
    render(**vars(p.parse_args()))
