"""Replay the twelve low-clearance discoveries on the physical arena.

These development cases were found using a free-flight screen on the
pressure-corrected arm before refitting its aim. Both controllers receive
the same noisy lift. Render the smallest swept clearances, once ranked by
the original aim and once by the new aim, with both clocks synchronized.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from g1_pad_edges import edge_case
from PIL import Image, ImageDraw
from record_g1_pad_training import restore, shoot
from render_g1_guide import FPS, IMAGE, MS, TINT
from render_g1_progress import INK, MINT, PALE, SLATE, SOFT, text
from render_g1_response import camera

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import _ring_gap
from embodiedforge.basketball.scene import DT, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# (motor profile, independent rubber sign mask, radius shift in mm,
#  joint delay/reset slot, range index). The first screen used the
# opposite target bearing. Save each encoder seed, including at zero shift.
SCREENS = (
    (
        629177,
        True,
        (
            (42, 0, 1.5, 3, 0),
            (44, 0, 1.5, 19, 0),
            (46, 0, 1.5, 11, 0),
            (46, 0, 1.5, 19, 0),
            (46, 0, 1.5, 19, 2),
            (46, 9, 1.5, 11, 0),
            (46, 9, 1.5, 11, 2),
            (102, 0, 0.0, 27, 0),
            (102, 3, 0.0, 31, 2),
            (102, 11, 0.0, 31, 0),
            (102, 11, 0.0, 31, 2),
        ),
    ),
    (7149051, False, ((101, 11, 1.5, 13, 0),)),
)
SIZE = (1920, 1080)


def cases():
    for seed, opposite, group in SCREENS:
        for profile, mask, delta, slot, reach in group:
            index = (6 * profile + 3 + reach) * 32 + slot
            trial = edge_case(
                index,
                seed,
                1.0,
                1.0,
                120.0,
                delta,
                0.04,
                random_pads=True,
                opposite_bearing=opposite,
            )
            trial["noise_seed"] = seed + profile + (26 if delta else 13) + 9871 * mask
            trial["rubber"] = {
                key: 1.04 if not mask & (1 << i) else 0.96
                for i, key in enumerate(trial["rubber"])
            }
            trial["spot"]["name"] = f"clearance-{profile}-{mask}-{slot}-{reach}"
            yield trial


def evidence(shot, trial):
    gap = 1000 * _ring_gap(shot.states[:, 36:39], trial["radius"])
    metrics = shot.metrics
    closest = int(np.argmin(gap))
    if (
        not np.isfinite(gap).all()
        or metrics["clearance_lower_mm"] > gap[closest] + 1e-8
    ):
        raise ValueError(
            "The swept rim bound must include every recorded ball position"
        )
    return {
        "closest_tick": closest,
        "min_sampled_mm": float(gap[closest]),
        **{
            k: metrics[k]
            for k in (
                "release_s",
                "free_radial_cm",
                "clearance_lower_mm",
                "made",
                "swish",
                "rim_contact",
                "motion_valid",
                "saturated_joints",
            )
        },
    }


def collect(teacher, pulses, root):
    torch.set_num_threads(1)
    actors, _, fit = restore(teacher, pulses)
    deployed = Deployment(root / "deploy")
    inverse = json.loads((root / "train/run.json").read_bytes())
    if (
        inverse["checkpoint_sha256"] != deployed.manifest["checkpoint_sha256"]
        or inverse["court_sha256"] != deployed.manifest["court_sha256"]
        or inverse["court_sha256"] != fit["court_sha256"]
        or inverse["pulses_sha256"] != fit["stages"][-1]["sha256"]
        or inverse["pressure_sha256"] != fit["pressure_sha256"]
        or inverse.get("lift_sha256") != fit.get("lift_sha256")
    ):
        raise ValueError("The pressure fit, pickup, court and deployment must agree")
    rows = []
    recordings = []
    for trial in cases():
        a, b = (shoot(actor, trial) for actor in (actors[-1], deployed))
        stop = grip_history.START + trial["delay"]
        np.testing.assert_allclose(
            a.states[: stop + 1], b.states[: stop + 1], rtol=0, atol=2e-5
        )
        rows.append(
            dict(trial=trial, original=evidence(a, trial), updated=evidence(b, trial))
        )
        recordings.append((a, b))
    return rows, recordings, deployed.manifest


def select(rows):
    result = []
    for name in ("original", "updated"):
        order = sorted(
            range(len(rows)), key=lambda i: rows[i][name]["clearance_lower_mm"]
        )
        result.append(next(i for i in order if i not in result))
    return result


def schedule(shot, focus):
    height = shot.states[:, 38] - RIM_HEIGHT
    down = np.flatnonzero((height[:-1] > 0) & (height[1:] <= 0))
    start = min(focus, int(down[0]) if len(down) else focus)
    if start < 370:
        raise ValueError("Expected a descending entry after release")
    for k in range(0, start - 71, 10):
        yield "wide", k, 1
    for k in range(start - 71, focus - 27, 3):
        yield "net", k, 1
    for k in range(focus - 27, focus + 24):
        yield "net", k, 72 if k == focus else 1
    stop = min(len(height) - 1, focus + 138)
    for k in range(focus + 24, stop, 2):
        yield "net", k, 1
    yield "net", stop, 45


def chart(image, left, panes, focus, k):
    draw = ImageDraw.Draw(image)
    tgts = [panes[0][1], panes[1][1]]
    lo = max(0, min(focus, min(z.argmin() for z in tgts)) - 23)
    hi = min(len(tgts[0]) - 1, max(focus, max(z.argmin() for z in tgts)) + 23)

    def x(tick):
        return int(left + 535 * (tick - lo) / (hi - lo))

    def y(mm):
        return int(913 - 2.42 * np.clip(mm, -9, 49))

    draw.rectangle((left, 793, left + 535, 942), fill="#102332")
    for value in (0, 20, 40):
        draw.line(
            (left, y(value), left + 535, y(value)), SOFT if not value else SLATE, 1
        )
    for j, z in enumerate(tgts):
        pts = [(x(tick), y(z[tick])) for tick in range(lo, hi + 1)]
        draw.line(pts, TINT[j], 4, joint="curve")
        if lo <= k <= hi:
            a, b = x(k), y(z[k])
            draw.ellipse(
                (a - 6, b - 6, a + 6, b + 6), fill=TINT[j], outline=PALE, width=2
            )
    if lo <= k <= hi:
        draw.line((x(k), 794, x(k), 941), PALE, 1)
    text(draw, (left, 763), "过圈慢放 · 近圈间隙", 24)
    text(draw, (left + 535, 763), "0 / 20 / 40  mm", 20, SOFT, "mono", "rm")


def frame(view, row, panes, focus, action, case, rank, checks):
    style, k, hold = action
    trial = row["trial"]
    spot = Spot(**trial["spot"])
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    text(draw, (40, 52), "瞄准校准", 42)
    title = ("原瞄准的最小余量", "新瞄准的最小余量")[rank]
    text(draw, (258, 54), f"案例 {case + 1:02d}    {title}", 27, MINT)
    text(
        draw,
        (1166, 53),
        f"{spot.distance:.1f} 米   半径 {1000 * trial['radius']:.1f} mm   延迟 {trial['delay'] * MS} ms",
        24,
        SOFT,
        anchor="mm",
    )
    rate = (
        "定格"
        if hold > 1
        else "1×"
        if style == "wide"
        else "0.3×"
        if k < focus - 27
        else "0.1×"
        if k < focus + 24
        else "0.2×"
    )
    text(draw, (1604, 51), rate, 27, SOFT, anchor="rm")
    text(draw, (1876, 51), f"{MS * k} ms", 34, PALE, "mono", "rm")
    draw.line((40, 94, 1878, 94), SLATE, 2)
    cam = camera(panes[0][0], spot, k, style)
    if style == "net":
        cam = (spot.angle - 78, -13, 1.38, [0, 0, 3.058])
    for j, ((clip, _gap), start, key) in enumerate(
        zip(panes, (40, 978), ("original", "updated"), strict=True)
    ):
        metrics = row[key]
        tint = TINT[j]
        label = ("调整推球后 · 原瞄准", "重新瞄准 · ONNX")[j]
        text(draw, (start, 134), label, 29, tint)
        if style == "wide":
            legend = f"出手  {round(metrics['release_s'] * 1000)} ms"
        elif k < metrics["closest_tick"]:
            legend = "接近篮圈"
        elif metrics["rim_contact"]:
            legend = "碰圈得分" if metrics["made"] else "碰圈未中"
        else:
            legend = (
                "空心" if metrics["swish"] else ("得分" if metrics["made"] else "未中")
            )
        text(draw, (start + 894, 134), legend, 27, tint, anchor="rm")
        img = Image.fromarray(
            view.frame(clip, k, [0], camera=cam, traces=style == "wide")
        )
        image.paste(img, (start, 168))
        text(draw, (start + 606, 767), "合规空心", 24, SOFT)
        text(
            draw,
            (start + 897, 764),
            f"{sum(checks[j]):2d} / {len(checks[j])}",
            28,
            tint,
            "mono",
            "rm",
        )
        for i, ok in enumerate(checks[j]):
            a = start + 606 + (i % 6) * 50
            b = 802 + 47 * (i // 6)
            draw.rounded_rectangle(
                (a, b, a + 38, b + 34),
                5,
                fill=MINT if ok else "#945235",
                outline=PALE if i == case else None,
                width=3,
            )
        text(draw, (start + 606, 919), "最小间隙", 23, SOFT)
        text(
            draw,
            (start + 898, 919),
            f"{metrics['min_sampled_mm']:+.2f} mm",
            27,
            tint,
            "mono",
            "rm",
        )
    chart(image, 40, panes, focus, k)
    text(draw, (978, 766), "同一时刻的球面间隙", 24)
    for j, y in enumerate((819, 891)):
        tint = TINT[j]
        text(draw, (978, y), ("原瞄准", "新瞄准")[j], 24, tint)
        text(draw, (1513, y), f"{panes[j][1][k]:+.2f} mm", 30, tint, "mono", "rm")
    draw.line((40, 963, 1878, 963), SLATE, 2)
    text(
        draw,
        (40, 1014),
        "间隙按实际球半径和 48 段篮圈计算，每 2 毫秒采样。负值表示接触重叠。",
        23,
        SOFT,
    )
    text(
        draw,
        (1878, 1014),
        "方格对应 12 个擦圈风险样本，白框是当前球。",
        23,
        SOFT,
        anchor="rm",
    )
    return image


def render(teacher, pulses, root, output, *, g1=None, preview=False):
    rows, replays, manifest = collect(teacher, pulses, root)
    flags = [
        [z[key]["motion_valid"] and z[key]["swish"] for z in rows]
        for key in ("original", "updated")
    ]
    output.mkdir(parents=True, exist_ok=False)
    chapters = []

    def images():
        elapsed = 0
        for rank, i in enumerate(select(rows)):
            trial = rows[i]["trial"]
            focus = rows[i][("original", "updated")[rank]]["closest_tick"]
            panes = []
            for shot in replays[i]:
                clip = Recording(
                    dict(court="arena", form="adaptive"),
                    [shot.metrics],
                    shot.states[None],
                    shot.commands[None],
                    shot.net[None],
                    shot.hand_region_loads_n[None],
                )
                panes.append(
                    (clip, 1000 * _ring_gap(shot.states[:, 36:39], trial["radius"]))
                )
            rec = dict(index=i, start_frame=elapsed, focus_tick=focus)
            chapters.append(rec)
            with closing(
                View(
                    g1,
                    *IMAGE,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    ball_radius=trial["radius"],
                )
            ) as view:
                for action in schedule(replays[i][1], focus):
                    style, tick, count = action
                    if preview and tick not in (focus, focus + 10, 370):
                        continue
                    img = frame(view, rows[i], panes, focus, action, i, rank, flags)
                    if preview:
                        img.save(output / f"{rank}-{tick}.jpg", quality=96)
                        continue
                    if style == "net":
                        rec.setdefault("net_frame", elapsed)
                    if tick == focus:
                        rec["focus_frame"] = elapsed
                        img.save(output / f"closest-{rank}.jpg", quality=96)
                        if not rank:
                            img.save(output / "poster.jpg", quality=96)
                    for _ in range(count):
                        yield img
                    elapsed += count
            rec["end_frame"] = elapsed
            print(i, elapsed, flush=True)

    if preview:
        list(images())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-rim-clearance",
            policy_sha256=manifest["policy_sha256"],
            court_sha256=manifest["court_sha256"],
            pressure_run_sha256=file_sha256(pulses / "run.json"),
            training_sha256=file_sha256(root / "train/run.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
            rows=rows,
            chapters=chapters,
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
