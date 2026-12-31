"""Replay measured pickup checkpoints, including the largest regression.

Each comparison uses the same reset and physical model on both sides.
Draw directly from native states, with one 2 ms sample per moving frame
in the slow close-ups. Re-evaluate the saved early input and both terminal
errors before drawing. The actual ball radius also sets the visual mesh.
"""

import argparse
import json
import shutil
from contextlib import closing
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_ball_trials import SHOTS, domain, unpack
from g1_contact_trials import trial_model
from g1_lift_readout import encode, predict
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, INK, MINT, PALE, SLATE, SOFT, text
from review_g1_lift_response import stages

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.hands import HandTrace
from embodiedforge.basketball.motion import SPOTS, place, reference
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import BALL_RADIUS
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
SIZE = (1920, 1080)
VIDEO = (906, 590)
LEFT = (36, 976)
Y = 166
SPOT = next(s for s in SPOTS if s.name == "R-Elbow")
BLUE = "#80c9ff"
NAMES = (
    "无提前修正",
    "第 1 阶段    半径修正",
    "第 2 阶段    半径非线性修正",
    "第 3 阶段    负载和驱动",
    "第 4 阶段    橡胶参数扰动",
    "第 5 阶段    连同出手训练",
    "第 6 阶段    扩展边界样本",
)


def trace(model, case, weights):
    """Run from rest and make one decision using only the observed prefix."""
    q, base = reference(model)
    q[36:39] += case["offset"]
    lag = case["lag"]
    end = grip.START + lag
    data = mj.MjData(model)
    data.qpos[:] = q
    cmds = base.copy()
    states = np.empty((end + 1, model.nq + model.nv))
    hand = HandTrace(model, end)
    ball = model.geom("ball").id
    force = np.empty(6)
    for tick in range(end + 1):
        states[tick] = np.r_[data.qpos, data.qvel]
        if tick == end:
            break
        if tick == grip.EARLY_READOUT and weights is not None:
            # Match the sensor noise from this member of the original batch.
            _, _, _, sigma, rng = domain._contact_reset(case["profile"], smooth=True)
            history = np.broadcast_to(states[: tick + 1, 7:36], (SHOTS, tick + 1, 29))
            means = grip.measure(
                history, first_step=0, sigma=sigma, seed=rng, windows=grip.EARLY_WINDOWS
            )[case["shot"]]
            np.testing.assert_array_equal(means, case["early_means"])
            delta = encode(means, weights) @ weights["waves"].reshape(
                len(weights["waves"]), -1
            )
            cmds[grip.EARLY_START : grip.START, 12:] += delta.reshape(
                grip.EARLY_STEPS, 17
            )
        data.ctrl[:] = cmds[max(0, tick - lag)]
        mj.mj_step(model, data)
        for index, pair in enumerate(data.contact.geom):
            if ball not in pair:
                continue
            other = int(pair.sum() - ball)
            if other in hand.pads:
                mj.mj_contactForce(model, data, index, force)
                hand.record(data, tick, other, force[0])
    if data.warning.number.any() or not np.isfinite(states).all():
        raise ArithmeticError("Invalid filmed lift")
    return states, hand


class Sample:
    def __init__(self, source, case, snapshots):
        self.case = case
        profile = unpack(case["dynamic"])
        twin = trial_model(source, profile, np.zeros(5))
        model = trial_model(source, profile, case["change"])
        self.radius = model.geom("ball").size[0]
        self.estimate = predict(np.asarray(case["early_means"]), snapshots[-1])[0]
        self.first = grip.EARLY_START + case["lag"]
        self.end = grip.START + case["lag"]
        reference_states, _ = trace(twin, case, None)
        poses, gaps, speeds, loads = [], [], [], []
        for j, weights in enumerate([None, *snapshots]):
            states, hand = trace(model, case, weights)
            delta = states - reference_states
            gaps.append(1000 * np.linalg.norm(delta[:, 36:39], axis=1))
            speeds.append(1000 * np.linalg.norm(delta[:, 78:81], axis=1))
            np.testing.assert_allclose(
                [gaps[-1][-1], speeds[-1][-1]], case["errors"][j], rtol=1e-7, atol=1e-6
            )
            poses.append(np.stack([place(s[: model.nq], SPOT) for s in states]))
            loads.append(hand.load)
            np.testing.assert_array_equal(
                poses[-1][: self.first + 1], poses[0][: self.first + 1]
            )
        self.gaps = np.array(gaps)
        self.speed = np.array(speeds)
        self.loads = np.array(loads)
        self.record = Recording(
            dict(form="adaptive", court="original"), [], np.stack(poses), np.empty(0)
        )

    def camera(self, stage, k, close):
        ball = self.record.states[[0, stage], k, 36:39].mean(0)
        if close:
            if self.radius > BALL_RADIUS:
                return SPOT.angle + 225, 2, 0.57, ball + [0.008, 0, -0.025]
            return SPOT.angle + 62, -9, 0.596, ball + [0.008, 0, -0.025]
        return SPOT.angle + 75, -8, 1.51, ball + [-0.14, 0, -0.045]

    def report(self):
        return dict(
            profile=self.case["profile"],
            shot=self.case["shot"],
            ball_radius_m=self.radius,
            estimated_change_mm=self.estimate,
            motor_delay_ticks=self.case["lag"],
            peak_hand_n=self.loads.max(axis=1).tolist(),
            min_hand_n_after_readout=self.loads[:, grip.EARLY_READOUT :]
            .min(axis=1)
            .tolist(),
            terminal_mm=self.gaps[:, -1].tolist(),
            terminal_mm_s=self.speed[:, -1].tolist(),
            centre_difference_mm=self.gaps.tolist(),
        )


def chart(draw, sample, stage, k):
    """Use a common millimetre axis while keeping the filmed poses unscaled."""
    x0, x1, top, bottom = 58, 1028, 842, 994
    limit = int(max(4, np.ceil(sample.gaps.max())))
    text(draw, (x0, 795), "球心偏差   /   mm", 26, PALE)
    text(draw, (x1, 795), "同一初态，参考半径 120 mm 的球", 22, SOFT, anchor="rm")

    def x(i):
        return round(x0 + (x1 - x0) * i / sample.end)

    def y(z):
        return round(bottom - (bottom - top) * z / limit)

    draw.rectangle((x(sample.first), top, x1, bottom), fill=(40, 120, 139, 30))
    for z in (0, limit / 2, limit):
        draw.line((x0, y(z), x1, y(z)), fill="#314b60", width=1)
        text(draw, (x0 - 8, y(z)), f"{z:g}", 17, SOFT, "mono", "rm")
    for tick, label, color, anchor in (
        (grip.EARLY_READOUT, "264 ms   读取", BLUE, "rm"),
        (sample.first, f"{sample.first * 2} ms   调整", MINT, "lm"),
    ):
        xx = x(tick)
        draw.line((xx, top - 4, xx, bottom + 5), fill=color, width=2)
        text(draw, (xx, 1027), label, 19, color, anchor=anchor)
    text(draw, (x0, 1027), "起手", 20, SOFT)
    text(draw, (x1, 1027), f"{sample.end * 2} ms", 20, SOFT, "mono", "rm")
    for index, tint in ((0, AMBER), (stage, MINT)):
        path = [(x(i), y(v)) for i, v in enumerate(sample.gaps[index, : k + 1])]
        if len(path) > 1:
            draw.line(
                path, fill=tint if k > sample.first else PALE, width=4, joint="curve"
            )
        px, py = path[-1]
        draw.ellipse(
            (px - 6, py - 6, px + 6, py + 6), fill=tint if k > sample.first else PALE
        )


def episode(sample, stage, name, first):
    start = 0 if first or name != "smaller" else grip.EARLY_READOUT
    if not start:
        for k in range(0, grip.EARLY_READOUT, 2):
            yield k, 1, False, "0.2×"
    yield grip.EARLY_READOUT, 41 if first else 23, False, "定格"
    for k in range(grip.EARLY_READOUT + 1, sample.end):
        yield k, 1, True, "0.1×"
    yield sample.end, 75 if stage == len(sample.gaps) - 1 else 43, True, "定格"


def frame(view, sample, name, stage, k, close, rate, stats):
    image = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(image, "RGBA")
    case = sample.case
    text(draw, (36, 49), "托球反馈训练", 41)
    title = {
        "smaller": "小球   /   修正前偏差最大",
        "larger": "大球   /   修正前偏差最大",
        "largest_change_against": "校正改善最少"
        if sample.gaps[-1, -1] <= sample.gaps[0, -1]
        else "偏差增幅最大的样本",
    }[name]
    text(draw, (345, 51), title, 29, BLUE)
    facts = (
        f"半径  {1000 * sample.radius:.2f} mm      "
        f"球重  {1000 * case['dynamic'][0]:.0f} g      "
        f"驱动延迟  {case['lag'] * 2} ms"
    )
    text(draw, (1220, 52), facts, 24, SOFT, anchor="mm")
    text(draw, (1690, 51), rate, 25, PALE, anchor="rm")
    text(draw, (1882, 50), f"{2 * k:03d} ms", 32, PALE, "mono", "rm")
    camera = sample.camera(stage, k, close)
    for left, index, tint in ((LEFT[0], 0, AMBER), (LEFT[1], stage, MINT)):
        value = sample.gaps[index, k]
        text(draw, (left, 124), NAMES[index], 31, tint)
        text(draw, (left + 626, 127), "球心偏差", 24, SOFT)
        text(draw, (left + 903, 126), f"{value:.2f} mm", 30, tint, "mono", "rm")
        draw.rectangle((left, Y - 5, left + VIDEO[0] - 1, Y - 1), fill=tint)
        image.paste(
            Image.fromarray(view.frame(sample.record, k, [index], camera=camera)),
            (left, Y),
        )
        # Loads are measured at the beginning of each simulated step.
        if k < sample.end:
            left_n, right_n = sample.loads[index, k]
            line = f"左手  {left_n:.1f} N      右手  {right_n:.1f} N"
        else:
            line = f"末端速度偏差  {sample.speed[index, k]:.1f} mm/s"
        draw.rounded_rectangle(
            (left + 16, Y + VIDEO[1] - 64, left + 391, Y + VIDEO[1] - 16),
            7,
            fill=(5, 18, 30, 210),
        )
        text(draw, (left + 32, Y + VIDEO[1] - 40), line, 23)
    chart(draw, sample, stage, k)
    draw.line((1086, 795, 1086, 1039), fill=SLATE, width=2)
    if k < grip.EARLY_READOUT:
        state = "采集关节角    /    两边动作相同"
    else:
        estimate = sample.estimate + 1000 * BALL_RADIUS
        state = f"由关节角估计半径    {estimate:.2f} mm"
    text(draw, (1128, 792), state, 27, BLUE)
    text(
        draw,
        (1128, 843),
        f"留出测试    {stats['pairs']:,} 次    /    半径变化超过 1 mm",
        24,
        SOFT,
    )
    for idx, (p, label, metric, unit) in enumerate(
        (
            (0, "末端偏差中位数", "mm_p50_p95_p99_max", "mm"),
            (1, "末端偏差第 95 百分位", "mm_p50_p95_p99_max", "mm"),
            (0, "速度偏差中位数", "mm_s_p50_p95_p99_max", "mm/s"),
        )
    ):
        line = 903 + idx * 58
        before, after = [stats[metric][j][p] for j in (0, stage)]
        text(draw, (1128, line), label, 25)
        text(draw, (1615, line), f"{before:.2f}", 30, AMBER, "mono", "rm")
        text(draw, (1660, line), "→", 26, SOFT)
        text(draw, (1882, line), f"{after:.2f} {unit}", 30, MINT, "mono", "rm")
    return image


def checked_audit(source, trained, audit):
    """Bind a measured split to this sequence of actuator updates."""
    info, snapshots = stages(trained, source)
    report = json.loads((audit / "run.json").read_bytes())
    if (
        info["lift_sha256"] != report["lift_sha256"]
        or info["pairs_sha256"] != report["pairs_sha256"]
        or file_sha256(trained / "run.json") != report["fit_sha256"]
        or file_sha256(audit / "validation.npy") != report["scores_sha256"]
        or "over_1_mm" not in report["groups"]
    ):
        raise ValueError(
            "Expected verified held-out pickup trials with radius changes over 1 mm"
        )
    return info, snapshots, report


def combined_history(source, trained, audit, pickup):
    info, snapshots, report = checked_audit(source, trained, audit)
    stats = report["groups"]["over_1_mm"]
    if not pickup:
        if info.get("kind") == "g1-pickup-release":
            raise ValueError("Include the initial pickup fit and audit with --pickup")
        return info, snapshots, report, stats
    old, first, before = checked_audit(source, *pickup)
    if (
        old["lift_sha256"] != info.get("initial_sha256")
        or old["pairs_sha256"] != info["pairs_sha256"]
        or old.get("kind") == "g1-pickup-release"
        or [s["stage"] for s in info["stages"]] != [3, 4, 5]
    ):
        raise ValueError("The continuation does not match the initial pickup fit")
    split, remainder = divmod(info["training_pairs"], SHOTS)
    a, b = (
        np.load(p / "validation.npy", allow_pickle=False) for p in (pickup[1], audit)
    )
    if remainder or a.shape != b.shape or a.shape[1:] != (SHOTS, 4, 2):
        raise ValueError("Unexpected pickup validation array")
    np.testing.assert_array_equal(a[:, :, 0], b[:, :, 0])
    for case in report["cases"].values():
        i, j = case["profile"] - split, case["shot"]
        if not (0 <= i < len(a) and 0 <= j < SHOTS):
            raise ValueError("Case outside the held-out pickup profiles")
        np.testing.assert_array_equal(case["errors"], b[i, j])
        case["errors"] = a[i, j].tolist() + case["errors"][1:]
    initial = before["groups"]["over_1_mm"]
    if initial["pairs"] != stats["pairs"]:
        raise ValueError("Inconsistent size split")
    for key in ("mm_p50_p95_p99_max", "mm_s_p50_p95_p99_max"):
        stats[key] = initial[key] + stats[key][1:]
    return info, first + snapshots, report, stats


def render(source, trained, audit, output, *, g1=None, preview=False, pickup=None):
    info, snapshots, report, stats = combined_history(source, trained, audit, pickup)
    final = len(snapshots)
    output.mkdir(exist_ok=False, parents=True)
    chapters, evidence = [], {}

    def frames():
        cursor = 0
        for name, case in report["cases"].items():
            sample = Sample(source, case, snapshots)
            evidence[name] = sample.report()
            print(name, evidence[name]["terminal_mm"], flush=True)
            with closing(
                View(
                    g1,
                    *VIDEO,
                    form="adaptive",
                    broadcast=True,
                    inscribed=True,
                    ball_radius=sample.radius,
                )
            ) as view:
                for stage in range(1, final + 1) if name == "smaller" else (final,):
                    chapters.append(dict(name=name, stage=stage, first_frame=cursor))
                    for k, count, close, rate in episode(
                        sample, stage, name, cursor == 0
                    ):
                        if preview and k not in (10, 132, 169, sample.end):
                            continue
                        shot = frame(view, sample, name, stage, k, close, rate, stats)
                        if preview:
                            shot.save(output / f"{name}-{stage}-{k}.jpg", quality=95)
                            continue
                        if name == "smaller" and stage == final and k == sample.end:
                            shot.save(output / "poster.jpg", quality=96)
                        cursor += count
                        for _ in range(count):
                            yield shot
                    chapters[-1]["end_frame_exclusive"] = cursor

    if preview:
        list(frames())
    else:
        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), SIZE)
    write_json(
        output / "run.json",
        dict(
            kind="g1-lift-response",
            fps=FPS,
            stats=stats,
            trials=evidence,
            chapters=chapters if not preview else [],
            lift_sha256=info["lift_sha256"],
            previous_audit_sha256=file_sha256(pickup[1] / "run.json")
            if pickup
            else None,
            frames=0 if preview else chapters[-1]["end_frame_exclusive"],
            audit_sha256=file_sha256(audit / "run.json"),
            video_sha256=None if preview else file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "trained", "audit", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--pickup", type=Path, nargs=2, metavar=("FIRST_FIT", "FIRST_AUDIT")
    )
    render(**vars(parser.parse_args()))
