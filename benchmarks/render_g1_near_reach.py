"""Show a reproducible, matched near shot from the development corner set.

The two films use streaming ONNX in a physical arena. The checkpoint is
queried separately on its recorded input to explain the arm coordinates.
Only the last card uses the free-flight forecasts from the training set.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from audit_g1_substeps import parameters
from evaluate_g1_ball_transfer import rollout
from evaluate_g1_drive_transfer import LABELS, replay_metrics
from fit_g1_near_reach import LIMITS_M, choose, report
from g1_entry_challenge import near_challenge
from g1_lift_storage import verify_samples
from g1_pad_edges import edge_case
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from render_g1_push import FIRST, FPS, IMAGE, LAST, SIZE, draw_pair, signals
from render_g1_response import camera
from render_g1_rim import chart, evidence

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import finger_loads, guide_handoff
from embodiedforge.basketball.hand_geometry import (
    hand_fit,
    has_middle_capsule,
    inscribed,
)
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import _ring_gap
from embodiedforge.basketball.scene import DT, RIM_HEIGHT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

MS = round(1000 * DT)
SEED = 2346915
CASE = 8322


class Observed(Deployment):
    """Copy the final encoder input without changing any policy responses."""

    def __call__(self, obs):
        self.observation = obs.copy()
        return super().__call__(obs)


def verify(training):
    info = json.loads((training / "run.json").read_bytes())
    if info["kind"] != "g1-near-reach":
        raise ValueError("Expected a near-range calibration")
    if "wrist_reserve" in info:
        from g1_near_wrist import verify_fit

        verify_fit(training, info)
    path = training / "releases.npy"
    verify_samples(path, info["releases_sha256"])
    data = np.load(path, allow_pickle=False)
    n = sum(key["training"] for key in info["cases"])
    records = info["candidates"]
    if (
        [key["training"] for key in info["cases"]]
        != [True] * n + [False] * (len(data) - n)
        or [r["limit_m"] for r in records] != list(LIMITS_M)
        or choose(data[:n], [r["command_bounds"]["min_margin_rad"] for r in records])
        != info["selected"]
    ):
        raise ValueError("Incorrect reach selection or training split")
    for i, row in enumerate(records):
        for key, block in (("training", data[:n]), ("validation", data[n:])):
            if report(block[:, i], block[:, 0]) != row[key]:
                raise ValueError("Different near-range forecasts")
    return info


@torch.no_grad()
def collect(before, after, index=CASE):
    torch.set_num_threads(1)
    info = verify(after / "train")
    trial = edge_case(index, SEED, 1, 1, 120, 1.5, 0.04)
    spot, cfg = parameters(trial)
    results, rows, inputs = [], [], []
    for root, key in ((before, "teacher_sha256"), (after, "checkpoint_sha256")):
        actor = Observed(root / "deploy")
        model = actor.model()
        if key == "checkpoint_sha256" and "wrist_reserve" in info:
            from g1_near_wrist import verify_fit

            verify_fit(root / "train", info, model=model, teacher=before / "train")
        policy = read_policy(model, root / "train").eval().requires_grad_(False)
        if (
            actor.manifest["checkpoint_sha256"] != policy.source_sha256
            or policy.source_sha256 != info[key]
            or actor.manifest["court_sha256"] != info["court_sha256"]
        ):
            raise ValueError("Film requires both original near-calibration actors")
        shot, discrepancy = rollout(actor, spot, court="arena", **cfg)
        inputs.append(actor.observation)
        x = torch.from_numpy(actor.observation[None].astype(np.float64))
        aim = policy.corrected_aim(x)
        limit = policy.near_reach
        expected = 0 if key == "teacher_sha256" else LIMITS_M[info["selected"]]
        if (float(limit[0]) if limit is not None else 0) != expected:
            raise ValueError("Checkpoint has the wrong reach")
        rows.append(
            dict(
                **evidence(shot, trial),
                sha256=actor.manifest["policy_sha256"],
                stream_max_error=discrepancy,
                proposal_m=aim[0].tolist(),
                applied_m=policy.applied_aim(aim)[0].tolist(),
                entry_deg=shot.metrics["free_entry_deg"],
                fingers=finger_loads(
                    shot.hand_region_loads_n, shot.metrics["release_s"], cfg["delay"]
                ),
                guide=guide_handoff(shot.hand_region_loads_n, cfg["delay"]),
            )
        )
        results.append(shot)
    np.testing.assert_array_equal(*inputs)
    np.testing.assert_array_equal(*(r["proposal_m"] for r in rows))
    end = grip_history.START + cfg["delay"]
    np.testing.assert_array_equal(*(s.states[: end + 1] for s in results))
    return results, dict(
        kind="g1-near-reach-film",
        seed=SEED,
        pad_index=index,
        trial=trial,
        outcomes=rows,
        middle_capsule=has_middle_capsule(model),
        distal_capsules=hand_fit(model).flag,
        inscribed=inscribed(model),
        court_sha256=info["court_sha256"],
        selected=info["selected"],
        forecasts=info["candidates"],
        **({"wrist_reserve": info["wrist_reserve"]} if "wrist_reserve" in info else {}),
        fit_sha256=file_sha256(after / "train/run.json"),
    )


def sequence(info):
    """Keep both views on the same tick, even after a rim collision."""
    delay = info["trial"]["delay"]
    for tick in range(0, 541, 5):
        yield "wide", tick, 5, 1
    for tick in range(FIRST + delay, LAST + delay + 1):
        yield "hand", tick, 1, 54 if tick == 236 + delay else 1
    rows = info["outcomes"]
    a, b = sorted(r["closest_tick"] for r in rows)
    for tick in range(a - 120, a - 30, 3):
        yield "net", tick, 3, 1
    for tick in range(a - 30, b + 31):
        yield "net", tick, 1, 65 if tick == rows[0]["closest_tick"] else 1
    for tick in range(b + 31, b + 126, 2):
        yield "net", tick, 2, 1
    yield "net", b + 126, 2, 48


def rim_camera(spot):
    """Keep the same sideline as the wide view, in front of the backboard."""
    side = -1 if spot.angle > 0 else 1
    return spot.angle + side * 78, -17, 1.38, [0, 0, RIM_HEIGHT]


def picture(view, info, hands, paths, action):
    trial = info["trial"]
    mode, tick, stride, hold = action
    name = trial["spot"]["name"]
    entry = "entry_amount" in info
    if mode == "hand":
        hi = int(np.ceil(max(z["peak"] for z in hands) / 5) * 5)
        return draw_pair(
            view, trial, hands, tick - FIRST - trial["delay"], name, hold > 1, hi
        )
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    spot = Spot(**trial["spot"])
    wide = mode == "wide"
    label = "弧线调整" if entry else "近投校准"
    text(draw, (40, 51), label if wide else "过圈慢放", 42)
    text(draw, (267, 53), f"{name}     ONNX", 29, MINT, "mono")
    text(
        draw,
        (990, 53),
        f"同一球   {spot.distance:.2f} 米     半径 {1000 * trial['radius']:.1f} mm     质量 {trial['mass']:.2f} kg",
        25,
        SOFT,
        anchor="mm",
    )
    text(
        draw,
        (1610, 52),
        "定格" if hold > 1 else f"{stride / 10:.1f}×",
        27,
        SOFT,
        anchor="rm",
    )
    text(draw, (1878, 52), f"{tick * MS} ms", 34, PALE, "mono", "rm")
    draw.line((40, 94, 1878, 94), SLATE, 2)
    cam = camera(paths[0][0], spot, tick, mode) if wide else rim_camera(spot)
    rows = info["outcomes"]
    for i, (x, row, (rec, gap)) in enumerate(zip((40, 978), rows, paths, strict=True)):
        tint = (AMBER, MINT)[i]
        names = ("近投校准", "加入弧线调整") if entry else ("原策略", "近投校准后")
        text(draw, (x, 135), names[i], 29, tint)
        if wide:
            verdict = f"离手  {1000 * row['release_s']:.0f} ms"
        elif tick < row["closest_tick"]:
            verdict = "接近篮圈"
        else:
            verdict = (
                "空心"
                if row["swish"]
                else ("碰圈" if row["rim_contact"] else "")
                + ("得分" if row["made"] else "未中")
            )
        text(draw, (x + 900, 135), verdict, 27, tint, anchor="rm")
        img.paste(
            Image.fromarray(view.frame(rec, tick, [0], camera=cam, traces=wide)),
            (x, 166),
        )
        if wide:
            measures = (
                ("请求的瞄准坐标", f"{row['proposal_m'][0]:.4f} m"),
                ("实际采用", f"{row['applied_m'][0]:.4f} m"),
                ("离手预测偏差", f"{10 * row['free_radial_cm']:.2f} mm"),
            )
            if entry:
                measures = (
                    ("实际瞄准坐标", f"{row['applied_m'][0]:.4f} m"),
                    ("预测入圈角", f"{row['entry_deg']:.2f}°"),
                    (
                        "两指中较小的力¹",
                        f"{row['fingers']['min_weaker_finger_n']:.2f} N",
                    ),
                )
            for j, (label, value) in enumerate(measures):
                center = x + 145 + 303 * j
                text(draw, (center, 800), label, 25, SOFT, anchor="mm")
                text(draw, (center, 875), value, 36, tint, "mono", "mm")
        else:
            for j, (label, value) in enumerate(
                (("当前间隙", gap[tick]), ("扫掠下界", row["clearance_lower_mm"]))
                if entry
                else (("当前间隙", gap[tick]), ("全程最小", row["min_sampled_mm"]))
            ):
                text(draw, (x + 566, 815 + 85 * j), label, 23, SOFT)
                text(
                    draw,
                    (x + 898, 815 + 85 * j),
                    f"{value:+.2f} mm",
                    28,
                    tint,
                    "mono",
                    "rm",
                )
    if not wide:
        chart(img, 40, paths, rows[0]["closest_tick"], tick)
        text(draw, (978, 760), "自由飞行预测", 25)
        for j, row in enumerate(rows):
            text(
                draw, (978, 815 + 85 * j), ("原策略", "校准后")[j], 24, (AMBER, MINT)[j]
            )
            text(
                draw,
                (1493, 815 + 85 * j),
                f"{row['entry_deg']:.1f}°    {10 * row['free_radial_cm']:.2f} mm",
                28,
                (AMBER, MINT)[j],
                "mono",
                "rm",
            )
    draw.line((40, 974, 1878, 974), SLATE, 2)
    note = (
        "两侧使用相同的目标和举球反馈。瞄准坐标控制出手动作，篮圈位置保持不变。"
        if wide
        else "间隙取球面到篮圈的距离，每 2 毫秒采样。负值表示接触重叠。是否碰圈、命中以完整球场仿真为准。"
    )
    if wide and "edge_selection" in info:
        audit = info["edge_selection"]
        reason = (
            "在偏差变化的近投中按原策略的过圈间隙下界最小选球。"
            if audit["changed"]
            else "未检测到过圈偏差变化。画面展示近距离对照球。"
        )
        note = f"边界近投 {audit['count']:,} 球，{audit['changed']} 球的预测偏差发生变化。{reason}"
    if wide and "wrist_reserve" in info and not entry:
        note = "两侧使用同一举球记录。右侧同时调整近投范围和右臂脉冲，在右腕达到力矩上限前留出余量。"
    if entry:
        gain = info["entry_amount"]
        note = (
            f"弧线调整幅度 {100 * gain:.1f}%    两侧的瞄准坐标和举球动作一致。    ¹ 推球 58 毫秒内，取右手食指和中指法向力的最小值。"
            if wide
            else "当前间隙按 2 毫秒采样。扫掠下界也覆盖相邻两帧间的球路。命中与碰圈取自球场仿真，预测角和偏差来自离手状态。"
        )
        if wide and info.get("guide_release"):
            note = f"右臂弧线调整 {100 * gain:.1f}%    左臂按距离调整撤手。两侧举球和瞄准一致。    ¹ 取 58 毫秒推球内右食指和中指法向力的最小值。"
    text(draw, (40, 1027), note, 25, SOFT)
    return img


def card(info):
    img = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(img)
    records = info["forecasts"]
    n = records[0]["training"]["count"]
    v = records[0]["validation"]["count"]
    text(draw, (100, 106), "近投校准如何选择", 53)
    text(
        draw,
        (102, 199),
        f"只比较瞄准坐标触及原下限的样本。按 {n} 条训练轨迹选择，另有 {v} 条留出轨迹。",
        30,
        SOFT,
    )
    if "wrist_reserve" in info:
        wrist = info["wrist_reserve"]
        peak = 100 * records[info["selected"]]["training"]["max_demand"]
        text(
            draw,
            (102, 258),
            f"每个扩展方案共用同一组右臂脉冲。选中方案的峰值力矩需求为上限的 {peak:.1f}%（调整前 {100 * wrist['uncorrected_peak_demand']:.1f}%，{1000 * wrist['fit_limit_m']:.0f} mm）。",
            27,
            MINT,
        )
    xs = (128, 519, 923, 1327, 1746)
    for x, label in zip(
        xs,
        ("额外范围", "训练平均偏差", "训练最大偏差", "预计触圈数", "留出平均偏差"),
        strict=True,
    ):
        text(draw, (x, 335), label, 28, SOFT, anchor="mm" if x != 128 else "lm")
    for j, row in enumerate(records):
        a, b = row["training"], row["validation"]
        y = 436 + 99 * j
        tint = MINT if j == info["selected"] else AMBER if not j else PALE
        if j == info["selected"]:
            draw.rounded_rectangle((95, y - 45, 1880, y + 45), 10, fill="#123e40")
        values = (
            f"{1000 * row['limit_m']:.0f} mm",
            f"{a['mean_error_mm']:.2f} mm",
            f"{a['peak_error_mm']:.2f} mm",
            str(a["predicted_touches"]),
            f"{b['mean_error_mm']:.2f} mm" if v else "—",
        )
        for x, s in zip(xs, values, strict=True):
            text(draw, (x, y), s, 34, tint, "mono", "mm" if x != 128 else "lm")
    text(
        draw,
        (102, 963),
        "绿色为选中方案。表中偏差与触圈数按离手后的自由飞行估算，未计球撞圈后的反弹。",
        28,
        SOFT,
    )
    return img


def shot_frames(
    results, info, plan, output, chapters, g1, preview, *, elapsed=0, prefix="", **tag
):
    """Emit two synchronised views with chapter times in output frames."""
    with closing(
        View(
            g1,
            *IMAGE,
            form="adaptive",
            inscribed=info["inscribed"],
            middle_capsule=info["middle_capsule"],
            distal_capsules=info.get("distal_capsules", False),
            ball_radius=info["trial"]["radius"],
        )
    ) as view:
        hands = signals(view, results, info["trial"])
        paths = [
            (
                p["clip"],
                1000 * _ring_gap(s.states[:, 36:39], info["trial"]["radius"]),
            )
            for p, s in zip(hands, results, strict=True)
        ]
        for row, p in zip(info["outcomes"], hands, strict=True):
            row.update(
                tip_first_tick=FIRST + info["trial"]["delay"],
                tip_n=p["load"].tolist(),
                tip_gap_mm=p["gap"].tolist(),
            )
        for action in plan:
            kind, tick, _, count = action
            if not chapters or chapters[-1]["kind"] != kind or count > 1:
                chapters.append(
                    dict(kind=kind, tick=tick, frame=elapsed, hold=count, **tag)
                )
            elapsed += count
            if preview and count == 1 and not (kind == "wide" and tick in (205, 350)):
                continue
            image = picture(view, info, hands, paths, action)
            if preview:
                image.save(output / f"{prefix}{kind}-{tick}.jpg", quality=96)
                continue
            if count > 1 and kind == "hand":
                image.save(output / f"{prefix}poster.jpg", quality=96)
            for _ in range(count):
                yield image
    return elapsed


def edge_replay(before, after):
    """Re-run the ranked development example through both streaming graphs."""
    audit, row, actors = near_challenge(after, SEED)
    index = int(row["trial"]["spot"]["name"].removeprefix("pad-"))
    results, info = collect(before, after, index)
    if row["trial"] != info["trial"]:
        raise ValueError("Different near shot")
    for label, actor, shot, outcome in zip(
        LABELS, actors, results, info["outcomes"], strict=True
    ):
        if (
            actor["policy_sha256"] != outcome["sha256"]
            or actor["court_sha256"] != info["court_sha256"]
            or replay_metrics(
                shot, outcome["stream_max_error"], audit["metrics_version"]
            )
            != row[label]
        ):
            raise ValueError("Different near arena replay")
    return results, dict(info, edge_selection=audit)


def render(
    before, after, output, *, index=None, from_edges=False, g1=None, preview=False
):
    if from_edges:
        if index is not None:
            raise ValueError("Choose an index or rank the edge test")
        results, info = edge_replay(before, after)
    else:
        results, info = collect(before, after, CASE if index is None else index)
    plan = list(sequence(info))
    board = card(info)
    output.mkdir(parents=True, exist_ok=False)
    board.save(output / "comparison.png")
    chapters = []

    def frames():
        elapsed = yield from shot_frames(
            results, info, plan, output, chapters, g1, preview
        )
        chapters.append(dict(kind="calibration", frame=elapsed))
        if not preview:
            for _ in range(5 * FPS):
                yield board

    if preview:
        list(frames())
        return
    encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    info.update(
        fps=FPS,
        chapters=chapters,
        frames=chapters[-1]["frame"] + 5 * FPS,
        video_sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "run.json", info)
    print(info["chapters"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument(key, type=Path)
    example = parser.add_mutually_exclusive_group()
    example.add_argument("--index", type=int)
    example.add_argument(
        "--from-edges",
        action="store_true",
        help="Use the least original clearance among changed near edge shots",
    )
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
