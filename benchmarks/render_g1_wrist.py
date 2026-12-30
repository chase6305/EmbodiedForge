"""Compare reduced-torque throws, with either saved policies or APG checkpoints.

The first pass uses the two exported policies. The close-ups replay each saved
APG checkpoint, including steps that were not selected for deployment. Torque
demand precedes the actuator clamp. Replay verifies that clipping it reproduces
the forces MuJoCo measured, independently of the plotted scale.
"""

import argparse
import json
import shutil
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import numpy as np
from evaluate_g1_ball_transfer import rollout
from evaluate_g1_drive_transfer import verified_pairs
from PIL import Image, ImageDraw
from render_g1_progress import AMBER, FPS, INK, MINT, PALE, RED, SLATE, SOFT, text
from render_g1_support import HEIGHT, LEFT, WIDTH, H, W, recording

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import _drive_trials
from embodiedforge.basketball.motion import STEPS, Spot
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import actuator_demand, replay
from embodiedforge.basketball.scene import DT, ArmDynamics
from embodiedforge.basketball.snapshots import checkpoints
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

JOINT = "right_wrist_yaw"
JOINTS = {
    JOINT: "右腕偏航",
    "right_shoulder_roll": "右肩横滚",
    "right_shoulder_pitch": "右肩俯仰",
    "right_wrist_pitch": "右腕俯仰",
}
START, END = 198, 288


def trial(root, index):
    """Verify a drive test and take the same row from both actors."""
    report = root / "drives"
    info = json.loads((report / "run.json").read_bytes())
    actor = Deployment(root / "deploy")
    path = report / "shots.jsonl"
    case = next(t for t in _drive_trials() if t.name == "arm_limit")
    actual = info["summaries"][case.name]
    if (
        info["status"] != "complete"
        or info["shots_sha256"] != file_sha256(path)
        or info["policy_sha256"] != actor.manifest["policy_sha256"]
        or info["court_sha256"] != actor.manifest["court_sha256"]
        or any(actual[k] != v for k, v in asdict(case).items())
    ):
        raise ValueError("The reduced-torque test must match the exported controller")
    with path.open() as f:
        rows = [r for line in f if (r := json.loads(line))["scenario"] == case.name]
    if index is None:
        index = max(
            (i for i, r in enumerate(rows) if r["peak_demand_joint"] == JOINT),
            key=lambda i: rows[i]["peak_demand_fraction"],
        )
    if index < 0 or index >= len(rows) or len(rows) != actual["shots"]:
        raise ValueError("Invalid reduced-torque sample")
    row = rows[index]
    spot = Spot(*(row[k] for k in ("name", "distance", "angle", "aim_error")))
    options = dict(
        offset=np.asarray(row["offset_m"]),
        mass=case.mass,
        friction=case.friction,
        delay=case.delay,
        dynamics=case.dynamics,
    )
    model = actor.model(court="arena", mass=case.mass, friction=case.friction)
    case.dynamics.apply(model)
    shot, error = rollout(actor, spot, court="arena", **options)
    # The arena includes the flexible net, unlike the stress-test court.
    # Check pre-net quantities against the original evaluation.
    for name in (
        "peak_demand_joint",
        "longest_saturation_ms",
        "peak_demand_s",
        "swish",
        "motion_valid",
    ):
        if row[name] != shot.metrics[name]:
            raise ValueError(f"Replay mismatch for {name}")
    for name in ("peak_demand_fraction", "radial_cm", "release_s"):
        np.testing.assert_allclose(row[name], shot.metrics[name], rtol=0, atol=1e-6)
    audit = dict(
        policy=info["policy_sha256"], source=info["shots_sha256"], stream_error=error
    )
    return index, spot, options["offset"], actor, Trace(model, shot), audit, model


class Trace:
    def __init__(self, model, shot, name=JOINT):
        self.joint = name
        self.title = JOINTS[name]
        self.record = recording(shot)
        joint = model.actuator(name).id
        self.limit = float(model.actuator_forcerange[joint, 1])
        signed = actuator_demand(model, shot.states, shot.commands)[:, joint]
        self.values = np.abs(signed)
        self.peak = int(self.values.argmax())
        if not START < self.peak < END:
            raise ValueError(f"{name} peak outside the shooting window")
        self.max_nm = float(self.values[self.peak])
        self.metrics = dict(
            tick=self.peak,
            peak_nm=self.max_nm,
            limit_nm=self.limit,
            clipped_ms=float(
                np.count_nonzero(self.values >= self.limit - 1e-9) * DT * 1000
            ),
            release_s=shot.metrics["release_s"],
            swish=shot.metrics["swish"],
            radial_cm=shot.metrics["radial_cm"],
            peak_demand_joint=shot.metrics["peak_demand_joint"],
            peak_demand_fraction=shot.metrics["peak_demand_fraction"],
        )


def compare(root, previous, index=None):
    import torch

    from embodiedforge.basketball.policy import read_policy

    torch.set_num_threads(1)
    index, spot, off, old, left, a, _ = trial(previous, index)
    _, target, offset, new, right, b, model = trial(root, index)
    if spot != target or old.manifest["court_sha256"] != new.manifest["court_sha256"]:
        raise ValueError("Use identical shot conditions")
    np.testing.assert_array_equal(off, offset)
    snapshots = checkpoints(root / "train")
    source = json.loads((root / "train/run.json").read_bytes())
    if (
        source["initial_sha256"] != old.manifest["checkpoint_sha256"]
        or snapshots[-1].digest != new.manifest["checkpoint_sha256"]
        or any(c.stage != "drive-wrist" for c in snapshots[1:])
    ):
        raise ValueError("Expected the wrist training run between these two actors")
    tracks = []
    for cp in snapshots:
        policy = read_policy(new.model(), cp.file)
        shot = replay(model, spot, policy.act, offset=off, record_net=True)
        tracks.append(Trace(model, shot))
    for exported, trained in ((left, tracks[0]), (right, tracks[-1])):
        np.testing.assert_allclose(
            exported.record.commands, trained.record.commands, rtol=0, atol=1e-5
        )
    return index, spot, (left, right), snapshots, tracks, [a, b]


def timeline(event, peaks):
    """Use every solver step in the close-ups and repeat actual frames to pause."""
    if not START <= event <= END or any(not START <= p <= END for p in peaks):
        raise ValueError("Invalid peak tick")
    yield "approach", None, range(0, START, 5), 0
    yield "demand", None, range(START, event + 1), 74
    yield "release", None, range(event + 1, END + 1), 12
    yield "flight", None, range(END + 1, STEPS, 5), 25
    for i, peak in enumerate(peaks):
        yield "wrist", i, range(START, peak + 1), 42
        yield "follow", i, range(peak + 1, END + 1), 4


def camera(spot, track, tick, close):
    if close and track.joint.startswith("right_shoulder"):
        ball_z = track.record.states[0, tick, 38]
        return (
            spot.angle + 70,
            -6,
            1.45,
            [*(spot.origin * 0.942), 0.536 + ball_z * 0.50],
        )
    if close:
        k = min(tick, round(track.metrics["release_s"] / DT))
        pos = track.record.states[0, k, 36:39].copy()
        pos[2] -= 0.091
        return spot.angle + 41, -6, 0.84, pos
    if tick < START:
        return spot.angle + 110, -8, 3.46, [*(spot.origin * 0.956), 1.02]
    return spot.angle + 85, -8, 6.78, [*(spot.origin * 0.45), 1.81]


def graph(draw, x, track, k, color):
    x0, x1 = x + 70, x + WIDTH - 20

    def px(i):
        return round(x0 + (x1 - x0) * (i - START) / (END - START))

    def py(nm):
        return round(956 - 151 * nm / track.limit)

    clipped = track.metrics["clipped_ms"]
    tone = RED if clipped else MINT
    text(draw, (x, 749), f"{track.title[:2]}需求峰值  {track.max_nm:.3f} N·m", 28)
    text(
        draw,
        (x + WIDTH, 749),
        f"触及上限  {clipped:.0f} ms" if clipped else "未触及上限",
        26,
        tone,
        anchor="rm",
    )
    for v in (0, track.limit / 2, track.limit):
        y = py(v)
        line = RED if v == track.limit else SLATE
        draw.line((x0, y, x1, y), fill=line, width=2)
        text(
            draw,
            (x0 - 13, y),
            f"{v:.2f}",
            19,
            RED if v == track.limit else SOFT,
            "mono",
            "rm",
        )
    line = [(px(i), py(track.values[i])) for i in range(START, END + 1)]
    draw.line(line, fill=SLATE, width=4)
    if k > START:
        draw.line(line[: k - START + 1], fill=color, width=4)
    if START <= k <= END:
        cx, cy = line[k - START]
        draw.line((cx, 782, cx, 956), fill=PALE, width=2)
        draw.ellipse(
            (cx - 8, cy - 8, cx + 8, cy + 8),
            fill=RED if track.values[k] >= track.limit else color,
            outline=INK,
            width=2,
        )
    for i in range(START, END + 1, 15):
        text(draw, (px(i), 980), f"{round(i * DT * 1000)}", 20, SOFT, "mono", "mm")


def frame(view, index, spot, tracks, k, step=None, *, response=None):
    canvas = Image.new("RGB", (W, H), INK)
    draw = ImageDraw.Draw(canvas, "RGBA")
    close = START <= k <= END
    speed = "0.1" if close else "0.5"
    joint = tracks[0].title
    heading = joint + "  ·  " + response if response else "出手时的右腕"
    text(draw, (38, 52), heading, 38 if response else 44)
    text(
        draw,
        (430, 56),
        f"手臂力矩上限降至 90%    /    距离 {spot.distance:.2f} m    /    样本 {index:04}",
        26,
        SOFT,
    )
    text(
        draw,
        (1882, 53),
        f"{round(k * DT * 1000):04} ms    {speed}×",
        32,
        MINT,
        "mono",
        "rm",
    )
    for j, track in enumerate(tracks):
        x, color = LEFT[j], (AMBER, MINT)[j]
        title = (
            "训练前  ·  ONNX"
            if j == 0
            else (
                "训练后  ·  ONNX"
                if step is None
                else f"APG  ·  第 {step} 次更新"
                if step
                else "APG  ·  初始权重"
            )
        )
        if response:
            title = ("优化右腕", "优化双臂")[j] + "  ·  ONNX"
        text(draw, (x, 111), title, 28, color)
        value = track.values[k]
        if close:
            label = f"需求 {value:.3f}    输出 {min(value, track.limit):.3f} N·m"
            tone = RED if value >= track.limit else PALE
        elif k < START:
            label = f"{joint}上限  {track.limit:.3f} N·m"
            tone = PALE
        else:
            score = "空心" if track.metrics["swish"] else "非空心"
            label = f"{score}    过圈偏差 {track.metrics['radial_cm'] * 10:.2f} mm"
            tone = PALE
        text(draw, (x + WIDTH, 111), label, 25, tone, anchor="rm")
        rgb = view.frame(track.record, k, [0], camera=camera(spot, track, k, close))
        canvas.paste(Image.fromarray(rgb), (x, 148))
        draw.rectangle((x, 144, x + WIDTH - 1, 147), fill=color)
        if close:
            a, b = view.project(view.data.joint(track.joint + "_joint").xanchor)
            if 19 < a < WIDTH - 19 and 19 < b < HEIGHT - 19:
                a += x
                b += 148
                draw.ellipse((a - 16, b - 16, a + 16, b + 16), outline=color, width=3)
                draw.ellipse((a - 4, b - 4, a + 4, b + 4), fill=color)
        graph(draw, x, track, k, color)
    text(
        draw,
        (38, 1036),
        f"圆心标记{joint}轴    /    力矩取绝对值    /    红线为输出上限",
        24,
        SOFT,
    )
    text(
        draw,
        (1882, 1036),
        "横轴   ms     /     纵轴   N·m     /     500 Hz 仿真",
        24,
        SOFT,
        anchor="rm",
    )
    return canvas


def compare_drives(root, previous, mode):
    """Replay the baseline's highest-demand throw within each drive group."""
    if mode not in ("fast", "slow"):
        raise ValueError("Expected a fast or slow response group")
    folder = "reduced-" + mode
    with (root / folder / "pairs.jsonl").open(encoding="utf-8") as stream:
        index = max(
            enumerate(stream),
            key=lambda row: json.loads(row[1])["previous"]["peak_demand_fraction"],
        )[0]
    report, [(_, spec, shots)] = verified_pairs(
        root, [index], previous=previous / "deploy", report_name=folder
    )
    if (
        report["response"] != mode
        or report["torque_scale"] != 0.9
        or spec["dynamics"]["torque_scale"] != 0.9
    ):
        raise ValueError("Expected matching 90% torque groups")
    model = Deployment(root / "deploy").model(
        mass=spec["mass"], friction=spec["friction"], court="arena"
    )
    ArmDynamics(**spec["dynamics"]).apply(model)
    joint = shots[0].metrics["peak_demand_joint"]
    tracks = [Trace(model, shot, joint) for shot in shots]
    base = tracks[0]
    np.testing.assert_allclose(
        base.max_nm / base.limit,
        base.metrics["peak_demand_fraction"],
        rtol=0,
        atol=1e-9,
    )
    audit = dict(
        index=index,
        response=mode,
        joint=joint,
        source=report["pairs_sha256"],
        actors=[report[key]["policy_sha256"] for key in ("previous", "current")],
        exported=[t.metrics for t in tracks],
        trial=spec,
    )
    return audit, Spot(**spec["spot"]), tracks


def render_pairs(root, previous, output, *, g1=None, preview=False):
    groups = [compare_drives(root, previous, mode) for mode in ("fast", "slow")]
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    frames = 0
    with closing(
        View(g1, WIDTH, HEIGHT, form="adaptive", broadcast=True, inscribed=True)
    ) as view:

        def images():
            nonlocal frames
            for case, spot, tracks in groups:
                mode = case["response"]
                response = "快响应" if mode == "fast" else "慢响应"
                peak = tracks[0].peak
                for name, _, ticks, hold in timeline(peak, []):
                    chapters.append(
                        dict(
                            name=name,
                            response=mode,
                            start_frame=frames,
                            first=ticks.start,
                            last=ticks[-1],
                            step=ticks.step,
                            hold=hold,
                        )
                    )
                    for k in ticks:
                        if preview and k not in (65, START, peak, 265, END, 714):
                            continue
                        image = frame(
                            view, case["index"], spot, tracks, k, response=response
                        )
                        if preview:
                            image.save(output / f"{mode}-{k}.jpg", quality=96)
                            continue
                        if mode == "fast" and k == peak:
                            image.save(output / "poster.jpg", quality=96)
                        yield image
                    if not preview:
                        for _ in range(hold):
                            yield image
                    frames += len(ticks) + hold

        if preview:
            list(images())
            return
        encode_frames(output, FPS, shutil.which("ffmpeg"), images(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-arm-effort",
            fps=FPS,
            dt=DT,
            frames=frames,
            chapters=chapters,
            cases=[case for case, _, _ in groups],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


def render(root, previous, output, *, index=None, g1=None, preview=False, paired=False):
    if paired:
        if index is not None:
            raise ValueError(
                "Paired films choose a case from each recorded drive group"
            )
        return render_pairs(root, previous, output, g1=g1, preview=preview)
    index, spot, actors, weights, tracks, audits = compare(root, previous, index)
    peaks = [t.peak for t in tracks]
    event = actors[0].peak
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    frames = 0
    with closing(
        View(g1, WIDTH, HEIGHT, form="adaptive", broadcast=True, inscribed=True)
    ) as view:
        if preview:
            for k in (65, START, event, 251, 265, END, 713):
                frame(view, index, spot, actors, k).save(
                    output / f"{k}.jpg", quality=96
                )
            frame(
                view,
                index,
                spot,
                (actors[0], tracks[-1]),
                peaks[-1],
                weights[-1].updates,
            ).save(output / "last.jpg", quality=96)
            return

        def images():
            nonlocal frames
            for name, i, ticks, hold in timeline(event, peaks):
                pair = actors if i is None else (actors[0], tracks[i])
                cp = weights[i] if i is not None else None
                chapters.append(
                    dict(
                        name=name,
                        start_frame=frames,
                        first=ticks.start,
                        last=ticks[-1],
                        step=ticks.step,
                        hold=hold,
                        snapshot=i,
                        checkpoint_sha256=cp.digest if cp else None,
                    )
                )
                for k in ticks:
                    image = frame(
                        view, index, spot, pair, k, cp.updates if cp else None
                    )
                    if name == "demand" and k == event:
                        image.save(output / "poster.jpg", quality=96)
                    yield image
                for _ in range(hold):
                    yield image
                frames += len(ticks) + hold

        encode_frames(output, FPS, shutil.which("ffmpeg"), images(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-wrist-training",
            fps=FPS,
            dt=DT,
            frames=frames,
            chapters=chapters,
            index=index,
            spot=asdict(spot),
            joint=JOINT,
            actors=audits,
            exported=[t.metrics for t in actors],
            training=[
                dict(t.metrics, updates=cp.updates, sha256=cp.digest)
                for t, cp in zip(tracks, weights, strict=True)
            ],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--paired",
        action="store_true",
        help="Compare the highest demand case from each reduced torque group",
    )
    render(**vars(parser.parse_args()))
