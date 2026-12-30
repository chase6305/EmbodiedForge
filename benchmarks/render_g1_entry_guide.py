"""Compare two measured G1 guide errors, including an intermediate regression.

The first pair uses the original and final ONNX calls. The second shows the
worst intermediate return beside the final release. Then freeze the physical
time on both balls and replay every update. Every rendered pose comes from
a measured pre-integration state, including the locally varying ball radius.
"""

import argparse
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from g1_lift_storage import verify_samples
from g1_substep_corners import EPS_N
from PIL import Image, ImageDraw
from record_g1_entry_guide import contacts
from render_g1_contact_section import BLUE, outline, section
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.hand_geometry import REGIONS, contact_name
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import CAPSULE_COURTS, DISTAL_COURTS, DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
SIDE = (900, 438)
FPS = 50
MS = round(DT * 1000)
RING, LITTLE = map(REGIONS.index, ("ring", "little"))
TITLES = {
    "before": "训练前 · ONNX",
    "right": "先调整右臂",
    "withdraw": "左手撤离",
    "support": "保持支撑",
    "separate": "避免回碰",
    "after": "最终策略 · ONNX",
}
VIEWS = (40, 980)
FIRST, LAST = 14, 30


def read(path):
    return json.loads(path.read_bytes())


def check(data, meta):
    states = data["states"]
    forces = data["regions"]
    labels = meta["history"]
    if (
        states.ndim != 3
        or len(labels) != len(states)
        or states.shape[1:] != (84, 84)
        or forces.shape != (*states.shape[:2], len(REGIONS))
        or data["commands"].shape != (*states.shape[:2], 29)
        or not np.isfinite(states).all()
        or not np.isfinite(forces).all()
        or not np.isfinite(data["commands"]).all()
        or (forces < 0).any()
        or meta["start_tick"] != grip.START + int(data["launch"]["lag"][0])
        or labels[0]["stage"] != "before"
        or labels[-1]["stage"] != "after"
        or not np.array_equal(
            states[:, 0], np.tile(data["launch"]["state"][:, 1:], (len(states), 1))
        )
    ):
        raise ValueError("Different release, timing or first pose")
    for loads, record in zip(forces, labels, strict=True):
        force = loads.sum(-1)
        spans = contacts(force)
        peak = max((float(force[a:b].max()) for a, b in spans[1:]), default=0.0)
        if spans != record["contacts"] or peak != record["peak_return_n"]:
            raise ValueError("Recorded guide force changed")
    return data


def focus(history, *, regression):
    values = [r["peak_return_n"] for r in history]
    stage = int(np.argmax(values)) if regression else 0
    if (
        values[stage] <= EPS_N
        or values[-1] > EPS_N
        or (regression and (values[0] > EPS_N or stage < 2))
    ):
        raise ValueError("Need an initial return and a separate training regression")
    return stage


def sample(meta, data, index):
    stage = focus(meta["history"], regression=bool(index))
    intervals = meta["history"][stage]["contacts"]
    force = data["regions"][stage].sum(-1)
    tick = max(
        (i for a, b in intervals[1:] for i in range(a, b)), key=lambda i: force[i]
    )
    if not FIRST < intervals[0][1] < tick < LAST - 1:
        raise ValueError("Return outside the comparison interval")
    return dict(index=index, stage=stage, leave=intervals[0][1], peak=tick)


def schedule(samples, count):
    """Use held native frames and fixed-time policy updates, without blending."""
    cursor = 0
    for s in samples:
        for tick in range(FIRST, LAST + 1):
            hold = 13
            if tick in (s["leave"] - 1, s["leave"], s["peak"], s["peak"] + 1):
                hold += 64 if tick == s["peak"] else 39
            yield dict(
                kind="motion",
                sample=s["index"],
                step=s["stage"],
                tick=tick,
                frame=cursor,
                hold=hold,
            )
            cursor += hold
    for i in range(count):
        hold = 31 if i not in (0, 1, count - 1, samples[1]["stage"]) else 76
        yield dict(kind="update", step=i, frame=cursor, hold=hold)
        cursor += hold
    yield dict(kind="summary", frame=cursor, hold=6 * FPS)


def caption(record):
    return TITLES[record["stage"]] + (
        f" · 第 {record['update']} 次" if record["update"] else ""
    )


def chart(draw, x, tick, f, ceiling):
    y = 909
    h = 150

    def point(k):
        return int(x + 17 + (k - FIRST) * 24), int(y - h * f[k] / ceiling)

    for j in range(3):
        a = y - j * h // 2
        draw.line((x + 17, a, x + 401, a), SLATE, 2)
        text(draw, (x + 423, a), str(ceiling * j // 2), 18, SOFT, "mono", "rm")
    focus_x = point(tick)[0]
    draw.line((focus_x, y - h - 7, focus_x, y + 7), PALE, 2)
    draw.line([point(i) for i in range(FIRST, LAST + 1)], MINT, 4, joint="curve")
    runs = contacts(f)
    for i in range(FIRST, LAST + 1):
        a, b = point(i)
        color = RED if any(start <= i < end for start, end in runs[1:]) else MINT
        radius = 8 if i == tick else 4
        draw.ellipse(
            (a - radius, b - radius, a + radius, b + radius),
            fill=color,
            outline=PALE if i == tick else None,
            width=2,
        )


def name_at(row, tick):
    intervals = row["contacts"]
    if any(start <= tick < stop for start, stop in intervals[1:]):
        return "再次接触", RED
    if any(start <= tick < stop for start, stop in intervals):
        return "承力中", MINT
    if tick < intervals[-1][-1]:
        return "暂时无载", AMBER
    return "已卸力", SOFT


def surface(view, case, j, tick):
    data, model = view.data, view.model
    data.qpos[:] = case["states"][j, tick, : model.nq]
    mj.mj_fwdPosition(model, data)
    return data.geom_xpos[model.geom(contact_name("left", "little")).id].copy()


def pane(image, view, clip, case, meta, x, j, tick, title, center, ceiling):
    h = meta["history"][j]
    f = case["regions"][j]
    total = f.sum(1)
    status, tone = name_at(h, tick)
    draw = ImageDraw.Draw(image)
    text(draw, (x, 136), title, 31)
    text(
        draw,
        (x + 720, 136),
        f"{(meta['start_tick'] + tick) * MS} ms",
        27,
        SOFT,
        "mono",
        "rm",
    )
    text(draw, (x + 900, 136), status, 28, tone, anchor="rm")
    # Both sides of a shot use one camera. The circle follows only the
    # projection of the measured little fingertip, never a drawn contact.
    camera = (122, -20, 0.237, center + np.array([0.0, 0.0, 0.009]))
    frame = Image.fromarray(view.frame(clip, tick, [j], camera=camera, draw_net=False))
    model, data = view.model, view.data
    patch = model.geom(contact_name("left", "little")).id
    sec = section(
        model, data, Surface(model, "left"), patch, ball_radius=meta["radius_m"]
    )
    if f[tick, LITTLE] > EPS_N and sec.gap > 1.0e-4:
        raise ArithmeticError("Loaded little finger has a visible gap")
    a, b = view.project(data.geom_xpos[patch])
    marker = ImageDraw.Draw(frame)
    for color, w in ((INK, 7), (PALE, 3)):
        marker.ellipse((a - 19, b - 19, a + 19, b + 19), outline=color, width=w)
    image.paste(frame, (x, 173))
    values = (
        ("左手总和", total[tick], tone),
        ("无名指", f[tick, RING], PALE),
        ("小指", f[tick, LITTLE], PALE),
    )
    for k, (label, value, tint) in enumerate(values):
        left = x + k * 305
        text(draw, (left + 4, 661), label, 25, SOFT)
        text(draw, (left + 270, 661), f"{value:.2f} N", 31, tint, "mono", "rm")
    draw.line((x, 702, x + 900, 702), SLATE, 2)
    text(draw, (x + 4, 731), "左手法向力之和  /  N", 23, SOFT)
    chart(draw, x, tick, total, ceiling)
    for t in (FIRST, (FIRST + LAST) // 2, LAST):
        text(
            draw,
            (x + 17 + (t - FIRST) * 24, 944),
            str((meta["start_tick"] + t) * MS),
            19,
            SOFT,
            "mono",
            "mm",
        )
    text(draw, (x + 461, 731), "小指截面", 23, SOFT)
    off = 0.5 * sec.collider_gap
    scale = min(56.0, 120.0 / max(2, abs(sec.collider_gap) + 0.25))
    image.paste(outline(sec, scale, off, size=(439, 150)), (x + 461, 756))
    for delta, label, value, tint in (
        (461, "手模", sec.gap, PALE),
        (686, "碰撞体", sec.collider_gap, BLUE),
    ):
        text(draw, (x + delta, 943), label, 21, tint)
        text(draw, (x + delta + 211, 943), f"{value:+.3f} mm", 20, tint, "mono", "rm")
    return dict(
        row=meta["row"],
        update=j,
        tick=tick,
        time_ms=(meta["start_tick"] + tick) * MS,
        hand_n=float(total[tick]),
        ring_n=float(f[tick, RING]),
        little_n=float(f[tick, LITTLE]),
        mesh_mm=sec.gap,
        collider_mm=sec.collider_gap,
        peak_return_n=h["peak_return_n"],
    )


def board(fit):
    """Report the same rows at each stage, with validation kept separate."""
    result = fit["candidates"][fit["selected"]]
    guide = result["guide_release"]
    before, after = fit["validation"]["previous"], fit["validation"]["current"]
    rows = [("训练前", fit["teacher"]), ("调整右臂", guide["initial"])]
    rows.extend((TITLES[v["stage"]], v["training"]) for v in guide["stages"])
    rows.extend([("留出 · 训练前", before), ("留出 · 最终", after)])
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    text(draw, (82, 86), "左手回碰减少，球过篮圈高度时更接近中心", 49)
    text(
        draw,
        (82, 167),
        "统计所有触发低弧线调整的投篮。最后两行使用未参加训练的物理参数组。",
        28,
        SOFT,
    )
    positions = (94, 681, 941, 1243, 1535, 1818)
    headings = ("阶段", "轨迹数", "回碰球数", "预测触圈", "平均偏差", "脚底最低力")
    for i, (pos, heading) in enumerate(zip(positions, headings, strict=True)):
        text(draw, (pos, 249), heading, 26, SOFT, anchor="rm" if i else "lm")
    for i, (label, m) in enumerate(rows):
        y = 325 + 80 * i + (39 if i >= 5 else 0)
        tint = MINT if i in (4, 6) else PALE
        draw.rounded_rectangle(
            (76, y - 37, 1840, y + 37), 8, fill="#103633" if i in (4, 6) else "#102435"
        )
        text(draw, (94, y), label, 29, tint)
        values = [
            f"{m['count']:,}",
            str(m["recontacts"]),
            f"{m['predicted_touches']:,}",
            f"{m['mean_error_mm']:.2f} mm",
            f"{m['min_sole_n']:.2f} N",
        ]
        for pos, v in zip(positions[1:], values, strict=True):
            text(draw, (pos, y), v, 31, tint, "mono", "rm")
    text(
        draw,
        (82, 944),
        f"留出组有 {after['worse_by_3mm']} 条轨迹的偏差增加超过 3 mm。平均值改善不代表每球都更准。",
        28,
        AMBER,
    )
    text(
        draw,
        (82, 1012),
        "回碰按接触法向力实测。触圈和偏差按离手后的自由飞行估计，实际命中以完整球场回放为准。",
        26,
        SOFT,
    )
    return image


def picture(chapter, samples, views, pairs, clips, ceiling):
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    moving = chapter["kind"] == "motion"
    step = chapter["step"]
    if moving:
        i = chapter["sample"]
        meta, data = pairs[i]
        title = ("卸力后，小指又碰到了球", "训练中途，另一球出现回碰")[i]
        note = f"样本 #{meta['row']}    目标 {meta['target_m'][0]:.2f} m    延迟 {MS * meta['lag_ticks']} ms"
        ids = (step, len(meta["history"]) - 1)
        ticks = [chapter["tick"]] * 2
        names = [caption(meta["history"][j]) for j in ids]
        which = [i, i]
        center = np.mean([surface(views[i], data, j, ticks[0]) for j in ids], axis=0)
        centers = [center, center]
    else:
        which = [0, 1]
        title = "固定两球各自的回碰时刻"
        note = caption(pairs[0][0]["history"][step])
        ids = [step, step]
        ticks = [s["peak"] for s in samples]
        names = [
            f"样本 #{meta['row']}    {meta['target_m'][0]:.2f} m" for meta, _ in pairs
        ]
        centers = [
            surface(views[i], pairs[i][1], samples[i]["stage"], ticks[i]) for i in which
        ]
    text(draw, (40, 54), title, 43)
    text(draw, (1880, 57), note, 30, MINT, anchor="rm")
    draw.line((40, 99, 1880, 99), SLATE, 2)
    if not moving:
        draw.line(
            (40, 99, 40 + 1840 * step / (len(pairs[0][0]["history"]) - 1), 99), MINT, 4
        )
    readings = []
    for i, j, tick, name, center, x in zip(
        which, ids, ticks, names, centers, VIEWS, strict=True
    ):
        meta, case = pairs[i]
        readings.append(
            pane(
                image, views[i], clips[i], case, meta, x, j, tick, name, center, ceiling
            )
        )
    draw.line((40, 978, 1880, 978), SLATE, 2)
    text(draw, (40, 1025), "每步 2 ms    红点为回碰    白圈标记小指", 23, SOFT)
    text(
        draw,
        (1880, 1025),
        "剖面中的橙色为球，白线为手模，蓝线为碰撞体。正值表示分离，负值表示软接触重叠。",
        23,
        SOFT,
        anchor="rm",
    )
    return image, readings


def inputs(root, recording):
    """Verify both recordings and the selected deployment before viewing."""
    run = read(recording / "run.json")
    fit = read(root / "train/run.json")
    deployment = read(root / "deploy/manifest.json")
    if (
        run["kind"] != "g1-entry-guide-updates"
        or run["dt"] != DT
        or tuple(run["regions"]) != REGIONS
        or run["fit_sha256"] != file_sha256(root / "train/run.json")
        or run["court_sha256"] != deployment["court_sha256"]
        or run["court_sha256"] not in CAPSULE_COURTS
        or run["policy_sha256"] != deployment["policy_sha256"]
        or run["parent_policy_sha256"] != fit["teacher_policy_sha256"]
        or run["mujoco"] != mj.__version__
        or fit["checkpoint_sha256"] != deployment["checkpoint_sha256"]
        or len(run["samples"]) != 2
    ):
        raise ValueError("Expected matching recorded and deployed guide releases")
    guide = fit["candidates"][fit["selected"]]["guide_release"]
    timeline = [("before", 0), ("right", 0)]
    ends = [1]
    for stage in guide["stages"]:
        timeline.extend((stage["stage"], k) for k in range(1, len(stage["history"])))
        ends.append(len(timeline) - 1)
    timeline.append(("after", 0))
    pairs = []
    samples = []
    clips = []
    for i, meta in enumerate(run["samples"]):
        file = recording / f"launch-{meta['row']}.npz"
        verify_samples(file, meta["sha256"])
        with np.load(file, allow_pickle=False) as arrays:
            case = check(dict(arrays), meta)
        if (
            not 0 <= meta["row"] < fit["teacher"]["count"]
            or meta["case"] != fit["cases"][meta["row"]]
            or not meta["case"]["training"]
            or meta["lag_ticks"] != case["launch"]["lag"][0]
            or meta["target_m"] != case["launch"]["target"][0].tolist()
            or meta["endpoints"] != ends
            or [(h["stage"], h["update"]) for h in meta["history"]] != timeline
        ):
            raise ValueError("Guide shot or training schedule changed")
        samples.append(sample(meta, case, i))
        pairs.append((meta, case))
        clips.append(
            Recording(
                dict(court="arena", form="adaptive", court_sha256=run["court_sha256"]),
                [],
                case["states"],
                case["commands"],
            )
        )
    count = len(timeline)
    return run, fit, pairs, samples, clips, list(schedule(samples, count))


def verify_timing(movie, pairs, samples, plan):
    """Reject frame holds, pane swaps or measured forces from a different shot."""
    if (
        movie["focus"] != samples
        or len(movie["chapters"]) != len(plan)
        or movie["frames"] != plan[-1]["frame"] + plan[-1]["hold"]
    ):
        raise ValueError("Different guide-hand comparison length")
    for frame, expected in zip(movie["chapters"], plan, strict=True):
        actual = frame.copy()
        panes = actual.pop("panes", [])
        if actual != expected or len(panes) != (
            0 if actual["kind"] == "summary" else 2
        ):
            raise ValueError("Different guide comparison frame")
        for side, reading in enumerate(panes):
            moving = frame["kind"] == "motion"
            sample_id = frame["sample"] if moving else side
            meta, case = pairs[sample_id]
            j = len(meta["history"]) - 1 if moving and side else frame["step"]
            tick = frame["tick"] if moving else samples[sample_id]["peak"]
            load = case["regions"][j, tick]
            if (
                reading["row"] != meta["row"]
                or reading["update"] != j
                or reading["tick"] != tick
                or reading["time_ms"] != (meta["start_tick"] + tick) * MS
                or reading["peak_return_n"] != meta["history"][j]["peak_return_n"]
                or reading["hand_n"] != float(load.sum())
                or reading["ring_n"] != float(load[RING])
                or reading["little_n"] != float(load[LITTLE])
                or not np.isfinite([reading["mesh_mm"], reading["collider_mm"]]).all()
                or (load[LITTLE] > EPS_N and reading["mesh_mm"] > 0.10)
            ):
                raise ValueError("Different guide recording and contact caption")


def verify_film(root, movie):
    recording = root / "guide_updates"
    run, _, pairs, samples, _, plan = inputs(root, recording)
    if (
        movie["kind"] != "g1-entry-guide-film"
        or movie["dt"] != DT
        or movie["fps"] != FPS
        or movie["recording_sha256"] != file_sha256(recording / "run.json")
        or any(
            movie[key] != run[key]
            for key in ("policy_sha256", "fit_sha256", "court_sha256")
        )
    ):
        raise ValueError("Different supporting-hand recording")
    verify_timing(movie, pairs, samples, plan)


def render(root, recording, output, *, g1=None, preview=False):
    run, fit, pairs, samples, clips, plan = inputs(root, recording)
    peak = max(float(x["regions"][:, FIRST : LAST + 1].sum(-1).max()) for _, x in pairs)
    top = max(2, 2 * int(np.ceil(peak / 2)))
    output.mkdir(parents=True, exist_ok=False)
    final = board(fit)
    final.save(output / "summary.png")

    def frames():
        with ExitStack() as stack:
            views = []
            for meta, _ in pairs:
                distal = DISTAL_COURTS.get(run["court_sha256"], False)
                view = View(
                    g1,
                    *SIDE,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    middle_capsule=not distal,
                    distal_capsules=distal,
                    ball_radius=meta["radius_m"],
                )
                stack.callback(view.close)
                views.append(view)
            for item in plan:
                kind = item["kind"]
                if kind == "summary":
                    image = final
                else:
                    still = None
                    if kind == "motion":
                        i = item["sample"]
                        if item["tick"] in (
                            FIRST,
                            samples[i]["leave"],
                            samples[i]["peak"],
                            LAST,
                        ):
                            still = f"shot-{i}-{item['tick']:02d}.png"
                    elif item["step"] in (0, 1, samples[1]["stage"], plan[-2]["step"]):
                        still = f"step-{item['step']:02d}.png"
                    if preview and not still:
                        continue
                    image, readings = picture(item, samples, views, pairs, clips, top)
                    item["panes"] = readings
                    if still:
                        image.save(output / still)
                        if still == f"shot-0-{samples[0]['peak']:02d}.png":
                            image.save(output / "poster.jpg", quality=96, subsampling=0)
                if not preview:
                    for _ in range(item["hold"]):
                        yield image

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-entry-guide-film",
            fps=FPS,
            dt=DT,
            frames=plan[-1]["frame"] + plan[-1]["hold"],
            chapters=plan,
            focus=samples,
            policy_sha256=run["policy_sha256"],
            fit_sha256=run["fit_sha256"],
            court_sha256=run["court_sha256"],
            recording_sha256=file_sha256(recording / "run.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )
    print(
        "Rendered",
        len(plan),
        "chapters",
        plan[-1]["frame"] + plan[-1]["hold"],
        "frames",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "recording", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
