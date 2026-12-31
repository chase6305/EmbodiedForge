"""Contrast the weakest two-finger push with a separate shot at the rim.

The two arena trials use the same training snapshot at each stage. Their
clocks differ. Freeze the left clock at the original weak tick on every
replay and the right clock at the closest sampled approach for that shot.
"""

import argparse
import shutil
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
from evaluate_g1_drive_transfer import verified_pairs
from g1_pressure_margin import FIRST, LAST, milestones, schedule, select
from PIL import Image, ImageDraw
from record_g1_pad_training import measure, restore, shoot
from render_g1_pad_training import title, verify
from render_g1_progress import AMBER, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_push import COLORS, FPS, IMAGE, SIZE, focus, signals
from render_g1_push import FIRST as PROBE
from render_g1_response import recording
from render_g1_rim import evidence

from embodiedforge.basketball.finger_loads import PUSH, THRESHOLD_N
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import _ring_gap
from embodiedforge.basketball.scene import DT, MIDDLE_CAPSULE_SHA256, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

MS = round(1000 * DT)


def collect(teacher, pulses, root):
    data, hand_shots, report = verify(teacher, pulses, root)
    history = data["history"][:-1]
    hand = data["selected"]
    rim = select(history, hand)
    actors, _, _ = restore(teacher, pulses)
    trial = data["trials"][rim]
    _, replay = verified_pairs(
        root, [rim], previous=teacher / "deploy", report_name="tight"
    )
    rim_shots = []
    for i, actor in enumerate(actors):
        shot = shoot(actor, trial)
        if measure(shot, trial) != history[i]["shots"][rim]:
            raise ValueError("Different pressure trial at the rim")
        rim_shots.append(shot)
    rim_shots.append(replay[0][2][1])
    return data, hand_shots, rim_shots, report, rim, milestones(history, rim)


def chart(draw, start, series, colors, low, high, delta):
    left, top = start, 798
    width, height = 565, 146

    def x(offset):
        return int(left + width * (offset - FIRST) / (LAST - FIRST))

    def y(value):
        return int(top + height * (1 - np.clip((value - low) / (high - low), 0, 1)))

    draw.rounded_rectangle((left, top, left + width, top + height), 8, fill="#102433")
    for v in (low, (high + low) / 2, high):
        draw.line((left, y(v), left + width, y(v)), SLATE, 1)
    if low < 0:
        draw.line((left, y(0), left + width, y(0)), SOFT, 2)
    draw.line((x(0), top, x(0), top + height), SLATE, 2)
    draw.line((x(delta), top, x(delta), top + height), PALE, 1)
    for values, tint in zip(series.T, colors, strict=True):
        points = [(x(FIRST + i), y(v)) for i, v in enumerate(values)]
        draw.line(points, tint, 4, joint="curve")
        a, b = points[delta - FIRST]
        draw.ellipse((a - 6, b - 6, a + 6, b + 6), fill=tint, outline=PALE, width=2)
    for k, align in [(FIRST, "lm"), (0, "mm"), (LAST, "rm")]:
        text(
            draw, (x(k), 970), f"{MS * k:+d} ms" if k else "0", 19, SOFT, "mono", align
        )


def picture(views, trials, pane, hoop, rec, row, hand, rim, delta, high):
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image)
    text(draw, (42, 53), "推球与过圈", 41)
    text(draw, (310, 54), title(rec["step"]), 33, MINT)
    text(draw, (931, 54), "同一版动作   ·   两个独立样本", 25, SOFT, anchor="mm")
    text(
        draw,
        (1665, 54),
        "分屏定格" if delta == 0 else "0.1 倍速",
        25,
        PALE,
        anchor="rm",
    )
    text(draw, (1876, 54), f"{MS * delta:+d} ms", 31, PALE, "mono", "rm")
    draw.line((40, 94, 1878, 94), SLATE, 2)
    a = rec["hand_tick"] + delta
    b = rec["rim"]["closest_tick"] + delta
    q = a - trials[0]["delay"] - PROBE
    spot = Spot(**trials[0]["spot"])
    center = pane["centers"][q].mean(0)
    center[2] -= 0.012
    lens = (np.rad2deg(spot.yaw) + 46, -12, 0.46, center)
    camera = (trials[1]["spot"]["angle"] - 84, -9, 0.92, [0, 0, RIM_HEIGHT])
    for view, x, caption, clock, shot, cam in [
        (views[0], 40, f"#{hand:03d}     右手指尖", a, pane["clip"], lens),
        (views[1], 978, f"#{rim:03d}     篮圈与球面", b, hoop, camera),
    ]:
        text(draw, (x, 133), caption, 30)
        text(draw, (x + IMAGE[0], 133), f"{MS * clock} ms", 25, SOFT, "mono", "rm")
        photo = view.frame(shot, clock, [0], camera=cam, traces=False)
        image.paste(Image.fromarray(photo), (x, 166))

    def badge(x, caption, ok):
        draw.rounded_rectangle((x, 182, x + 222, 231), 8, fill=INK)
        text(draw, (x + 111, 206), caption, 23, MINT if ok else AMBER, anchor="mm")

    f = pane["load"][q]
    ok = bool(np.min(f) >= THRESHOLD_N)
    if PUSH[0] <= q + PROBE < PUSH[1]:
        badge(56, "双指承力" if ok else "双指承力不足", ok)
    else:
        badge(56, "推球窗口前" if q + PROBE < PUSH[0] else "推球窗口后", True)
    result = rec["rim"]
    label = "空心" if result["swish"] else "进球" if result["made"] else "未中"
    if result["rim_contact"]:
        label = "碰圈" + label
    badge(994, "本球结果    " + label, result["swish"])
    text(draw, (40, 757), "指尖法向力", 25)
    text(draw, (605, 757), f"0 – {high} N", 22, SOFT, "mono", "rm")
    chart(draw, 40, np.asarray(rec["loads_n"]), COLORS, 0, high, delta)
    for j, kind in enumerate(("食指", "中指")):
        y = 809 + j * 73
        text(draw, (643, y), kind, 26, COLORS[j])
        text(draw, (936, y), f"{f[j]:.2f} N", 27, COLORS[j], "mono", "rm")
        text(
            draw, (936, y + 30), f"{pane['gap'][q, j]:+.3f} mm", 21, SOFT, "mono", "rm"
        )
    text(draw, (642, 965), "下行显示手模间隙", 21, SOFT)
    gap = np.asarray(rec["rim_mm"])
    shade = RED if result["rim_contact"] else MINT
    top = max(20, int(np.ceil(gap.max() / 10)) * 10)
    low = min(-5, int(np.floor(gap.min() / 5)) * 5)
    text(draw, (978, 757), "球面到篮圈的间隙", 25)
    text(draw, (1543, 757), f"{low} – {top} mm", 22, SOFT, "mono", "rm")
    chart(draw, 978, gap[:, None], [shade], low, top, delta)
    for j, (kind, mm) in enumerate([("当前", gap[delta - FIRST]), ("最小", gap.min())]):
        y = 815 + j * 70
        text(draw, (1576, y), kind, 25, SOFT)
        text(draw, (1875, y), f"{mm:+.2f} mm", 27, shade, "mono", "rm")
    text(draw, (1576, 960), "负值表示几何重叠", 21, SOFT)
    draw.line((40, 999, 1878, 999), SLATE, 2)
    text(
        draw, (40, 1039), "左侧对齐初始弱指时刻，右侧对齐本球最近篮圈的时刻。", 24, SOFT
    )
    summary = row["summary"]
    text(
        draw,
        (1876, 1039),
        f"全组 128 球    双指全程承力 {summary['full']}    合规空心 {summary['valid_swishes']}",
        24,
        PALE,
        anchor="rm",
    )
    return image


def render(teacher, pulses, root, output, *, g1=None, preview=False):
    data, hands, hoops, report, rim, steps = collect(teacher, pulses, root)
    hand = data["selected"]
    trials = [data["trials"][i] for i in (hand, rim)]
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    with ExitStack() as stack:
        views = [
            stack.enter_context(
                closing(
                    View(
                        g1,
                        *IMAGE,
                        form="adaptive",
                        broadcast=True,
                        inscribed=True,
                        middle_capsule=data["court_sha256"] == MIDDLE_CAPSULE_SHA256,
                        ball_radius=trial["radius"],
                    )
                )
            )
            for trial in trials
        ]
        panes = signals(views[0], hands, trials[0])
        focus_tick = focus([panes[0], panes[-1]], 0)
        if not PUSH[0] <= focus_tick + PROBE < PUSH[1]:
            raise ValueError("Selected pressure tick outside propulsion")
        crop = slice(focus_tick + FIRST, focus_tick + LAST + 1)
        limit = max(5, 5 * int(np.ceil(max(x["load"][crop].max() for x in panes) / 5)))

        def images():
            frame = 0
            for step in steps:
                i = -1 if step is None else step
                row = data["history"][i]
                pane = panes[i]
                shot = hoops[i]
                score = evidence(shot, trials[1])
                tick = score["closest_tick"]
                gaps = 1000 * _ring_gap(shot.states[:, 36:39], trials[1]["radius"])
                rec = dict(
                    step=step,
                    title=title(step),
                    start_frame=frame,
                    hand_tick=PROBE + focus_tick + trials[0]["delay"],
                    loads_n=pane["load"][crop].tolist(),
                    visible_mm=pane["gap"][crop].tolist(),
                    rim_mm=gaps[tick + FIRST : tick + LAST + 1].tolist(),
                    rim=score,
                    summary=row["summary"],
                )
                if (
                    row["shots"][rim]["swish"] != score["swish"]
                    or len(rec["rim_mm"]) != LAST - FIRST + 1
                ):
                    raise ValueError("Incomplete shot or incorrect hoop label")
                clip = recording(shot)
                chapters.append(rec)
                print(
                    title(step),
                    hand,
                    rim,
                    round(score["min_sampled_mm"], 2),
                    flush=True,
                )
                for delta, hold in schedule(step):
                    if preview and delta:
                        continue
                    picture_now = picture(
                        views, trials, pane, clip, rec, row, hand, rim, delta, limit
                    )
                    if delta == 0:
                        rec.update(focus_frame=frame, hold=hold)
                        picture_now.save(output / f"focus-{i}.jpg", quality=96)
                        if i == 1:
                            picture_now.save(output / "poster.jpg", quality=96)
                    if not preview:
                        for _ in range(hold):
                            yield picture_now
                    frame += hold
                rec["end_frame"] = frame

        if preview:
            list(images())
            return
        encode_frames(output, FPS, shutil.which("ffmpeg"), images(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-pressure-margin",
            report="tight",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            chapters=chapters,
            hand=hand,
            rim=rim,
            trials=trials,
            pairs_sha256=report["pairs_sha256"],
            policy_sha256=report["current"]["policy_sha256"],
            previous_sha256=report["previous"]["policy_sha256"],
            history_sha256=file_sha256(root / "pressure_progress/run.json"),
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
