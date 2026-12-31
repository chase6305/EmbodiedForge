"""Recheck interruptions of six-finger support in matched ONNX shots.

Replay an entire throw even for a single close-up. Show the old strategy's
largest loss and shortest hold, then the new strategy's shortest hold.
Align by actual motor delay. Each fingertip pressure is a single MuJoCo
patch. All other hand contacts are excluded from the contact stripes.
"""

import argparse
import json
import shutil
from contextlib import ExitStack, closing
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from evaluate_g1_drive_transfer import LABELS, verified_pairs
from g1_finger_loads import LIFT, SUPPORT, THRESHOLD_N, lift_loads
from g1_support_cases import COUNT, STRESS_COUNT, trial
from PIL import Image, ImageDraw
from render_g1_contact_section import BLUE, PLOT, outline, section
from render_g1_cradle import END, FPS, LABEL, PANES, VIDEO, Lift, camera, contact_panels
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_six_fingers import SIZE, interval

from embodiedforge.basketball.grip_history import support_from_contract
from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS, contact_name
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, MIDDLE_CAPSULE_SHA256, SIDES
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

MS = round(1000 * DT)
TITLES = {
    "regression": "对照版曾退步最多",
    "gain": "本次连续时间增加最多",
    "stress": "减滑片末段的同一球",
    "minimum": "对照版连续时间最短",
    "shortest": "新版连续时间最短",
    "loss": "本次连续时间减少最多",
    "restart": "本次六指共托中断最长",
    "held": "共托满 20 ms 后中断最长",
    "restored": "对照版中断后本次已连续",
    "single": "本次最长单段托球",
}


def choices(previous, root):
    """Rank the original two cases on their own matched development grid."""
    folder = previous / "support_trials"
    report = json.loads((folder / "run.json").read_bytes())
    path = folder / "trials.npy"
    training = json.loads((previous / "train/run.json").read_bytes())
    if (
        report["trials_sha256"] != file_sha256(path)
        or report["lift_sha256"] != training["lift_sha256"]
        or report["kind"] != "g1-support-training-grid"
    ):
        raise ValueError("Unverified reference pickup")
    ticks = np.load(path, allow_pickle=False)[
        :, :, report["metrics"].index("both_longest_ms")
    ]
    if len(ticks) != COUNT or not np.isfinite(ticks).all():
        raise ValueError("Expected the full support reference")
    change = ticks[:, -1] - ticks[:, -2]
    ids = {"regression": int(change.argmin()), "minimum": int(ticks[:, -1].argmin())}
    if change.min() >= 0 or any(report["selected"][k] != v for k, v in ids.items()):
        raise ValueError("Expected the recorded first support regression")
    spans = []
    with (root / "support_grid/pairs.jsonl").open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            entry = json.loads(line)
            if entry["trial"] != trial(i):
                raise ValueError("Changed support reset")
            spans.append([entry["lift"][k]["both"]["longest_ms"] for k in LABELS])
    spans = np.asarray(spans)
    if spans.shape != (COUNT, 2) or not np.isfinite(spans).all():
        raise ValueError("Expected every paired ONNX pickup")
    ids["shortest"] = int(spans[:, 1].argmin())
    delta = spans[:, 1] - spans[:, 0]
    if delta.min() < 0:
        ids["loss"] = int(delta.argmin())
    selected = {}
    for name, index in ids.items():
        selected.setdefault(index, name)
    return selected


def margin_choices(folder, stress):
    """Compare true tip loads over contiguous time, including regressions."""
    spans = []
    with (folder / "pairs.jsonl").open(encoding="utf8") as stream:
        for i, line in enumerate(stream):
            entry = json.loads(line)
            if entry["trial"] != trial(i, stress=stress):
                raise ValueError("Changed grip reset")
            spans.append(
                [entry["lift"][k]["tips"]["longest_over_half_n_ms"] for k in LABELS]
            )
    values = np.asarray(spans)
    count = STRESS_COUNT if stress else COUNT
    if values.shape != (count, 2) or not np.isfinite(values).all():
        raise ValueError("Expected the complete paired tip record")
    delta = values[:, 1] - values[:, 0]
    selected = {}
    if stress:
        # The earlier low-slip film measures this case before the second
        # pickup command. Compare both *full* policies on the same reset.
        selected[9579] = "stress"
    selected.setdefault(int(values[:, 0].argmin()), "minimum")
    if delta.max() > 0:
        selected.setdefault(int(delta.argmax()), "gain")
    selected.setdefault(int(values[:, 1].argmin()), "shortest")
    if delta.min() < 0:
        selected.setdefault(int(delta.argmin()), "loss")
    return selected


def breaks(runs, *, held=False):
    """Lengths of gaps bounded by two periods of simultaneous support."""
    return [
        (start - end, end, start)
        for (first, end), (start, _) in zip(runs[:-1], runs[1:], strict=True)
        if not held or (end - first) * MS >= 20
    ]


def restart_choices(rows):
    """Keep up to two ties and distinguish initial taps from longer holds."""
    gaps, settled, fixes, singles = [], [], [], []
    for i, row in enumerate(rows):
        spans = row["tip_intervals"]
        before, after = (spans[label] for label in LABELS)
        if len(after) == 1:
            duration = (after[0][1] - after[0][0]) * MS
            singles.append((duration, i))
            if len(before) > 1 and duration >= 150:
                fixes.append((max(breaks(before))[0], i))
        if len(after) > 1:
            gaps.append((max(breaks(after))[0], i))
            late = breaks(after, held=True)
            if late:
                settled.append((max(late)[0], i))
    selected = {}
    if gaps:
        longest = max(gaps)[0]
        for length, i in gaps:
            if length == longest and len(selected) < 2:
                selected[i] = "restart"
    if settled:
        selected.setdefault(max(settled)[1], "held")
    if fixes:
        selected.setdefault(max(fixes)[1], "restored")
    if not selected and singles:
        selected[max(singles)[1]] = "single"
    if not selected:
        raise ValueError("No simultaneous fingertip support to replay")
    return selected


NEW_CASES = ("shortest", "loss", "restart", "held", "single")


def select_tick(forces, key, threshold=THRESHOLD_N):
    """Choose a complete internal break, even if both policies lose pressure.

    Prioritize the interruption that splits the longest pair of holds.
    Prefer one where the other version stays loaded for the same ticks.
    A slow onset or a final release is never counted as an interruption.
    """
    active = forces.min((2, 3)) > threshold
    spans = [interval(y) for y in active]
    target = int(key in NEW_CASES)
    prior, other = active[target], active[1 - target]
    runs = np.flatnonzero(np.diff(np.r_[False, prior[LIFT], False])).reshape(-1, 2)
    runs += LIFT.start
    candidates = []
    for (a, end), (start, b) in zip(runs[:-1], runs[1:], strict=True):
        score = (end - a + b - start, int(other[end:start].sum()), start - end)
        candidates.append((score, int(end), int(start)))
    _, left, right = max(candidates, default=((), 0, 0))
    if key in ("restart", "held", "restored"):
        gaps = breaks(runs.tolist(), held=key == "held")
        if not gaps:
            raise ValueError("No matching internal break in the replay")
        _, left, right = max(gaps)
    if right > left:
        tick = (left + right) // 2
    else:
        a, b = spans[target]
        if a == b:
            a, b = LIFT.start, LIFT.stop
        tick = a + int(forces[target, a:b].min((1, 2)).argmin())
    hand, digit = map(int, np.unravel_index(forces[target, tick].argmin(), (2, 3)))
    return tick, hand, digit, spans, (left, right)


def aligned(shots, delay):
    loads = []
    clips = []
    for shot in shots:
        cut = slice(delay, delay + END)
        tips = shot.hand_patch_loads_n[cut][
            :, :, [list(PATCHES).index(p) for p in SUPPORT]
        ]
        finger = shot.hand_region_loads_n[cut][
            :, :, [REGIONS.index(p) for p in SUPPORT]
        ]
        np.testing.assert_array_equal(
            tips[LIFT] > THRESHOLD_N, finger[LIFT] > THRESHOLD_N
        )
        if tips.shape != (END, 2, 3) or not np.isfinite(tips).all():
            raise ValueError("Incomplete fingertip replay")
        loads.append(tips)
        clips.append(
            Recording(
                dict(court="arena", form="adaptive"),
                [shot.metrics],
                shot.states[None, cut],
                shot.commands[None, cut],
                shot.net[None, cut],
            )
        )
    return clips, np.stack(loads)


def describe(view, shots, delay, key, threshold=THRESHOLD_N, *, prior=None):
    clips, loads = aligned(shots, delay)
    tick, hand, digit, spans, split = select_tick(loads, key, threshold)
    panels = []
    views = (view if prior is None else prior, view)
    for view, shot, (a, b), clip, taps in zip(
        views, shots, spans, clips, loads, strict=True
    ):
        model, data = view.model, view.data
        surface = Surface(model, SIDES[hand])
        patch = model.geom(contact_name(SIDES[hand], SUPPORT[digit])).id
        lift = Lift(view, clip, 0, taps)
        data.qpos[:] = clip.states[0, tick, : model.nq]
        mj.mj_fwdPosition(model, data)
        sample = section(model, data, surface, patch, ball_radius=view.ball_radius)
        np.testing.assert_allclose(sample.gap, lift.gaps[tick, hand, digit], atol=1e-7)
        stats = lift_loads(
            shot.hand_region_loads_n, delay, patches=shot.hand_patch_loads_n
        )
        metric = "longest_over_half_n_ms" if threshold == 0.5 else "longest_ms"
        active = taps[LIFT].min((1, 2)) > threshold
        report = dict(six_ms=float(MS * active.sum()), longest_ms=stats["tips"][metric])
        if report["longest_ms"] != MS * (b - a):
            raise ValueError("Different fingertip contact intervals")
        reading = dict(
            threshold_n=threshold,
            tips=stats["tips"],
            force_n=taps[tick].tolist(),
            tip_n=float(taps[tick, hand, digit]),
            signed_mesh_mm=sample.gap,
            collider_mm=float(sample.collider_gap),
            both=report,
            hold_ticks=[a, b],
            loads_n=taps[LIFT].tolist(),
            valid_swish=bool(shot.metrics["motion_valid"] and shot.metrics["swish"]),
            radial_mm=float(10 * shot.metrics["radial_cm"]),
        )
        panels.append((lift, sample, reading))
    info = dict(
        case=key,
        threshold_n=threshold,
        focus_tick=tick,
        physics_tick=tick + delay,
        hand=SIDES[hand],
        digit=SUPPORT[digit],
        break_ticks=list(split),
        **{label: v[2] for label, v in zip(LABELS, panels, strict=True)},
    )
    return info, panels


def version_labels(previous, root):
    labels = []
    for folder, name in ((previous, "对照"), (root, "本次")):
        manifest = json.loads((folder / "deploy/manifest.json").read_bytes())
        window = support_from_contract(manifest.get("support_feedback"))
        when = f"{MS * window.readout} ms 读数"
        if window.preset:
            when = f"{MS * window.feedback_start} ms 反馈"
        labels.append(f"{name} · {when}")
    return labels


def digit(info):
    return ("左", "右")[SIDES.index(info["hand"])] + LABEL[SUPPORT.index(info["digit"])]


def closeup(view, panels, info, tick):
    hand = SIDES.index(info["hand"])
    cam = camera([p[0] for p in panels], hand, tick)
    views = []
    for (lift, _, reading), label in zip(panels, info["labels"], strict=True):
        views.append(
            (lift, hand, cam, label, f"六指连续 {reading['both']['longest_ms']:.0f} ms")
        )
    caption = (
        f"样本 {info['index']}    /    {TITLES[info['case']]}    /    "
        f"已对齐 {info['trial']['delay'] * MS} ms 延迟"
    )
    return contact_panels(
        view,
        views,
        tick,
        tick == info["focus_tick"],
        "托球复测" if info["threshold_n"] == THRESHOLD_N else "0.5 N 复测",
        digit(info),
        caption,
        threshold=info["threshold_n"],
    )


def timeline(draw, x, reading, tick, tint):
    """One column per solver step. Grey is below the force threshold."""
    taps = np.asarray(reading["loads_n"])
    active = (taps > reading["threshold_n"]).reshape(len(taps), 6).T
    signals = np.vstack([active, active.all(axis=0)])
    names = [h + finger for h in ("左", "右") for finger in LABEL] + ["六指同时"]
    start = x + 134
    width = 5.4
    for j, (row, label) in enumerate(zip(signals, names, strict=True)):
        y = 626 + j * 39 + (14 if j == 6 else 0)
        color = MINT if j == 6 else tint
        text(draw, (x + 7, y), label, 22, PALE if j == 6 else SOFT)
        draw.rectangle(
            (start, y - 9, start + round(len(taps) * width) - 1, y + 9), fill=SLATE
        )
        for a, b in np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2):
            draw.rectangle(
                (start + round(width * a), y - 9, start + round(width * b) - 1, y + 9),
                fill=color,
            )
    pos = start + round(width * (tick - LIFT.start + 0.5))
    draw.line((pos, 601, pos, 892), PALE, 3)
    for t in (60, 120, 180, 240, 300, 330):
        x0 = start + round((t // MS - LIFT.start) * width)
        text(draw, (x0, 924), str(t), 19, SOFT, "mono", "mm")


def section_image(panels, info):
    """Show both real radial sections at a common scale and a shared instant."""
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    tick = info["focus_tick"]
    text(draw, (40, 52), "指尖剖面", 42)
    text(draw, (262, 55), digit(info), 30, MINT)
    span = info["break_ticks"]
    threshold = info["threshold_n"]
    caption = (
        f"样本 {info['index']}    /    球半径 {1000 * info['trial']['radius']:.1f} mm"
        f"    /    电机延迟 {MS * info['trial']['delay']} ms"
    )
    text(draw, (958, 55), caption, 24, SOFT, anchor="mm")
    text(draw, (1878, 51), f"{tick * MS:03d} ms", 34, PALE, "mono", "rm")
    draw.line((40, 94, 1878, 94), SLATE, 2)
    samples = [p[1] for p in panels]
    low = min(min(s.collider_gap, s.collider_gap - s.gap, 0) for s in samples)
    high = max(max(s.collider_gap, s.collider_gap - s.gap, 0) for s in samples)
    scale = min(105.0, (PLOT[1] - 60) / max(high - low, 1e-8))
    for x, label, (_, s, reading), color in zip(
        PANES, info["labels"], panels, (AMBER, MINT), strict=True
    ):
        text(draw, (x + 6, 140), label, 30)
        value = reading["tip_n"]
        text(
            draw,
            (x + 469, 140),
            f"{digit(info)}  {value:.3f} N",
            29,
            color,
            anchor="mm",
        )
        text(
            draw,
            (x + 892, 140),
            ("超过 " if value > threshold else "未超过 ") + f"{threshold:g} N",
            24,
            SOFT,
            anchor="rm",
        )
        img.paste(outline(s, scale, (high + low) / 2), (x + 172, 188))
        for j, (name, dist, tone) in enumerate(
            (("手模间隙", s.gap, PALE), ("碰撞体间隙", s.collider_gap, BLUE))
        ):
            y = 224 + 115 * j
            text(draw, (x + 6, y), name, 24, SOFT)
            text(draw, (x + 6, y + 42), f"{dist:+.3f}", 30, tone, "mono")
        text(draw, (x + 6, 484), "单位 mm", 20, SOFT)
        text(
            draw,
            (x + 900, 484),
            "橙线为球面，白线为可见手模，蓝线为碰撞体",
            21,
            SOFT,
            anchor="rm",
        )
        draw.line((x, 523, x + 900, 523), SLATE, 2)
        both = reading["both"]
        text(draw, (x + 6, 568), "六指共托", 24)
        text(
            draw, (x + 458, 568), f"累计 {both['six_ms']:.0f} ms", 25, SOFT, anchor="mm"
        )
        text(
            draw,
            (x + 898, 568),
            f"最长连续 {both['longest_ms']:.0f} ms",
            28,
            MINT,
            anchor="rm",
        )
        timeline(draw, x, reading, tick, color)
    draw.line((40, 965, 1878, 965), SLATE, 2)
    note = f"以各指尖法向力超过 {threshold:g} N 的时段统计。"
    if span[0] < span[1]:
        target = "新版" if info["case"] in NEW_CASES else "对照版"
        note = f"{target}在 {MS * span[0]} 至 {MS * span[1]} ms 有指尖未超过 {threshold:g} N，持续 {(span[1] - span[0]) * MS} ms。"
    text(draw, (40, 1018), note, 24, PALE)
    text(
        draw,
        (1878, 1018),
        "按指令时间对齐。负间隙表示软接触重叠，仍需检查实际压力。",
        23,
        SOFT,
        anchor="rm",
    )
    return img


def render(
    root,
    previous,
    output,
    *,
    g1=None,
    preview=False,
    firmness=False,
    stress=False,
    restarts=False,
):
    if restarts and (firmness or stress):
        raise ValueError("Choose the boundary comparison or a development grid")
    if stress and not firmness:
        raise ValueError("Stress film requires the 0.5 N fingertip check")
    report_name = "support_stress" if stress else "support_grid"
    threshold = 0.5 if firmness else THRESHOLD_N
    if restarts:
        report_name = "support_boundary"
    grid = root / report_name
    if restarts:
        with (grid / "pairs.jsonl").open(encoding="utf8") as lines:
            selection = restart_choices(json.loads(line) for line in lines)
    else:
        selection = (
            margin_choices(grid, stress) if firmness else choices(previous, root)
        )
    labels = version_labels(previous, root)
    report, cases = verified_pairs(
        root, list(selection), previous=previous / "deploy", report_name=report_name
    )
    if restarts:
        if (
            report["response"] != "boundary"
            or not report.get("tip_intervals")
            or report["trials"] != 1024
            or report["seed"] != 947337216
        ):
            raise ValueError("Expected paired boundary trials with fingertip times")
    elif report["response"] != report_name.replace("_", "-") or report["trials"] != (
        STRESS_COUNT if stress else COUNT
    ):
        raise ValueError("Expected paired R-Elbow support grid")
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def frames():
        current = 0
        for i, params, shots in cases:
            with ExitStack() as stack:
                views = {}
                for label in LABELS:
                    capsule = report[label]["court_sha256"] == MIDDLE_CAPSULE_SHA256
                    if capsule not in views:
                        item = View(
                            g1,
                            *VIDEO,
                            form="adaptive",
                            broadcast=True,
                            inscribed=True,
                            middle_capsule=capsule,
                            ball_radius=params["radius"],
                        )
                        views[capsule] = stack.enter_context(closing(item))
                prior, view = (
                    views[report[label]["court_sha256"] == MIDDLE_CAPSULE_SHA256]
                    for label in LABELS
                )
                entry, panels = describe(
                    view, shots, params["delay"], selection[i], threshold, prior=prior
                )
                entry.update(index=i, trial=params, start_frame=current, labels=labels)
                chapters.append(entry)
                for tick in range(LIFT.start, LIFT.stop):
                    freeze = tick == entry["focus_tick"]
                    if preview and not freeze:
                        continue
                    image = closeup(view, panels, entry, tick)
                    if freeze:
                        entry["focus_frame"] = current
                        image.save(output / f"hand-{i}.jpg", quality=96)
                        if len(chapters) == 1:
                            image.save(output / "poster.jpg", quality=96)
                    count = 55 if freeze else 1
                    if not preview:
                        for _ in range(count):
                            yield image
                    current += count
                    if freeze:
                        entry["section_frame"] = current
                        image = section_image(panels, entry)
                        image.save(output / f"section-{i}.jpg", quality=96)
                        if not preview:
                            for _ in range(160):
                                yield image
                        current += 160
                entry["end_frame"] = current
                print(entry["case"], i, current, flush=True)

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-continuity-film",
            report=report_name,
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            threshold_n=threshold,
            policy_sha256=report["current"]["policy_sha256"],
            previous_sha256=report["previous"]["policy_sha256"],
            court_sha256=report["current"]["court_sha256"],
            summary_sha256=file_sha256(grid / "summary.json"),
            pairs_sha256=report["pairs_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
            chapters=chapters,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--firmness", action="store_true", help="Check 0.5 N at the six tips"
    )
    parser.add_argument(
        "--stress", action="store_true", help="Use the 12,288 paired resets"
    )
    parser.add_argument(
        "--restarts",
        action="store_true",
        help="Show internal support gaps on the boundary set",
    )
    render(**vars(parser.parse_args()))
