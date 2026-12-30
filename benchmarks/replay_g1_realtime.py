"""Render paired, real-time views from a verified G1 policy recording."""

import argparse
import subprocess
from contextlib import closing
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from embodiedforge.basketball.film import _font
from embodiedforge.basketball.motion import SPOTS, STEPS, rotation
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.recovery import FOLLOW
from embodiedforge.basketball.scene import DT, PADS
from embodiedforge.basketball.steering import LOAD_STEP
from embodiedforge.basketball.view import View, shot_net
from embodiedforge.basketball.wrist import FIRST
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FPS = 50
STRIDE = round(1 / (FPS * DT))
ORDER = (5, 0, 11, 4, 15, 6)
# Spot, camera azimuth relative to the hoop, simulation steps per frame.
PAIRS = ((5, 124, STRIDE), (11, 92, STRIDE // 2), (4, 156, STRIDE // 2))
GUIDE_PAIRS = ((5, 155, STRIDE), (11, 117, STRIDE // 2), (4, 85, STRIDE // 2))
WRIST_PAIRS = ((5, 125, STRIDE), (5, 90, 1), (11, 140, 1), (4, 110, STRIDE // 2))
W, H = 800, 900
MINT, WHITE, INK = "#63edcd", "#f4fcff", "#061322"


def _hand_angles(view, recording, index, release):
    """Measure the rigid right finger axis (+X) in the world at 500 Hz."""
    import mujoco as mj

    model, data = view.model, view.data
    pad = model.geom(PADS[1]).id
    wrist = model.geom_bodyid[pad]
    heights = []
    for state in recording.states[index, release - 20 : release + 161]:
        data.qpos[:] = state[: model.nq]
        mj.mj_kinematics(model, data)
        heights.append(data.xmat[wrist, 6])
    values = np.rad2deg(np.arcsin(np.clip(heights, -1, 1)))
    below = np.flatnonzero(values[20:146] < 0)
    return values, int(below[0]) * 2 if len(below) else None


def _curve(draw, values, active, left, color, *, drop=False):
    """Show all samples as context, highlighting only the elapsed trajectory."""
    x = np.linspace(left + 274, left + W - 45, len(values))
    zero, scale = (H - 94, 3.1) if drop else (H - 57, 1.08)
    y = zero - values * scale
    draw.line((x[0], zero, x[-1], zero), fill="#52687c", width=2)
    draw.line((x[20], H - 154, x[20], H - 33), fill="#52687c", width=2)
    points = list(zip(x.tolist(), y.tolist(), strict=True))
    draw.line(points, fill="#506477", width=3)
    if active:
        draw.line(points[: active + 1], fill=color, width=4)
    a, b = points[active]
    draw.line((a, H - 154, a, H - 30), fill=WHITE, width=1)
    draw.ellipse((a - 7, b - 7, a + 7, b + 7), fill=color, outline=WHITE, width=2)
    font = _font(18, "mono")
    for i, label in ((20, "0"), (70, "100"), (120, "200"), (170, "300 ms")):
        draw.text((x[i], H - 17), label, font=font, fill="#c4d9e2", anchor="mm")


def wrist_frames(view, prior, current, directory, *, gentle=False):
    """A matched camera comparison with one recorded step per close-up frame."""
    cn = _font(25, "cn")
    mono = _font(22, "mono")
    labels = ("本轮　提前压腕", "上一版") if cn else ("Earlier flexion", "Previous")
    if gentle:
        labels = ("减速试验", "本轮发布版") if cn else ("Gentler wrist", "Release")
    records = (current, prior)
    for part, (idx, azimuth, stride) in enumerate(WRIST_PAIRS, 1):
        spot = SPOTS[idx]
        release = round(current.shots[idx]["release_s"] / DT)
        if prior.shots[idx]["release_s"] != current.shots[idx]["release_s"]:
            raise ValueError("Use the same physical release for a wrist comparison")
        close = stride == 1
        turns = [_hand_angles(view, r, idx, release) for r in records]
        if gentle and close:
            # Start the trailing window before the first displayed frame.
            # Keep the crossing times from the actual elevation measurement.
            width = round(0.020 / DT)
            turns = [
                (
                    _hand_angles(view, r, idx, release - width)[0] - elevation,
                    crossing,
                )
                for r, (elevation, crossing) in zip(records, turns, strict=True)
            ]
        target = spot.origin + rotation(spot.yaw) @ (
            [0.275, -0.08] if close else [0.18, 0]
        )
        camera = (
            spot.angle + azimuth,
            -4,
            1.18 if close else 2.44,
            [*target, 1.31 if close else 1.16],
        )
        ticks = range(release - 20, release + 161) if close else range(0, STEPS, stride)
        print(spot.name, stride, [t for _, t in turns], flush=True)
        for tick in ticks:
            images = [view.frame(r, tick, [idx], camera=camera) for r in records]
            frame = Image.fromarray(np.concatenate(images, axis=1))
            draw = ImageDraw.Draw(frame, "RGBA")
            draw.rectangle((0, 0, 2 * W, 76), fill=(6, 19, 34, 235))
            draw.rectangle(
                (0, H - (172 if close else 72), 2 * W, H), fill=(6, 19, 34, 238)
            )
            draw.line((W, 0, W, H), fill=INK, width=4)
            for side, (series, crossing) in enumerate(turns):
                left = side * W
                color = (MINT, "#ffc173")[side]
                draw.text(
                    (left + 30, 37),
                    labels[side],
                    font=cn or mono,
                    anchor="lm",
                    fill=color,
                )
                draw.text(
                    (left + W - 30, 38),
                    f"{spot.name}    {spot.distance:.2f} m    {stride / STRIDE:g}x",
                    font=mono,
                    anchor="rm",
                    fill=WHITE,
                )
                if close:
                    step = tick - release
                    index = step + 20
                    _curve(draw, series, index, left, color, drop=gentle)
                    label = "右手指轴仰角" if cn else "Finger axis"
                    if gentle:
                        label = "近 20 ms 指轴下转" if cn else "20 ms drop"
                    draw.text(
                        (left + 30, H - 137),
                        label,
                        font=cn or mono,
                        anchor="lm",
                        fill=WHITE,
                    )
                    draw.text(
                        (left + 28, H - 87),
                        f"{series[index]:+.1f}°",
                        font=_font(45, "mono"),
                        anchor="lm",
                        fill=color,
                    )
                    label = ("离手 " if cn else "Release ") + f"{2 * step:+d} ms"
                else:
                    label = f"G1    /    {tick * DT:.3f} s"
                    if crossing is None:
                        note = (
                            "250 ms 内指轴仍朝上"
                            if cn
                            else "Axis above level for 250 ms"
                        )
                    else:
                        note = (
                            f"指轴转至水平以下　+{crossing} ms"
                            if cn
                            else f"Axis below level   +{crossing} ms"
                        )
                    draw.text(
                        (left + W - 30, H - 36),
                        note,
                        font=cn or mono,
                        anchor="rm",
                        fill=color,
                    )
                draw.text(
                    (left + 30, H - 36), label, font=cn or mono, anchor="lm", fill=WHITE
                )
            if part == 2 and tick == release + (31 if gentle else 60):
                frame.save(directory / "poster.jpg", quality=96)
            yield frame.tobytes()


def compare_frames(view, prior, current, directory):
    """Identical cameras and clocks, including the post-release motion."""
    cn = _font(26, "cn")
    mono = _font(22, "mono")
    guide = prior.run.get("recovery_sha256") is not None
    wrist = view.model.body(
        "left_wrist_yaw_link" if guide else "right_wrist_yaw_link"
    ).id
    labels = (
        ("上一版　保持随挥" if cn else "Previous   /   Hold", "#ffc173"),
        ("本轮　随挥后收臂" if cn else "Current   /   Return", MINT),
    )
    if guide:
        labels = (
            ("原动作　左臂高举" if cn else "Original   /   Guide up", "#ffc173"),
            ("新动作　左手先收" if cn else "Revised   /   Guide down", MINT),
        )
    pairs = GUIDE_PAIRS if guide else PAIRS
    for count, (idx, azimuth, stride) in enumerate(pairs, start=1):
        spot = SPOTS[idx]
        target = spot.origin + rotation(spot.yaw) @ [0.18, 0]
        camera = (
            spot.angle + azimuth,
            -5,
            2.35 if guide else 2.84,
            [*target, 1.21 if guide else 1.17],
        )
        print(spot.name, flush=True)
        nets = [shot_net(r, idx) for r in (prior, current)]
        for tick in range(0, STEPS, stride):
            images, heights = [], []
            for record, net in zip((prior, current), nets, strict=True):
                images.append(view.frame(record, tick, [idx], camera=camera, net=net))
                heights.append(float(view.data.xpos[wrist, 2]))
            frame = Image.fromarray(np.concatenate(images, axis=1))
            draw = ImageDraw.Draw(frame, "RGBA")
            draw.rectangle((0, 0, 2 * W, 75), fill=(6, 19, 34, 228))
            draw.rectangle((0, H - 70, 2 * W, H), fill=(6, 19, 34, 228))
            draw.line((W, 0, W, H), fill=INK, width=4)
            for i, (label, color) in enumerate(labels):
                x = i * W
                draw.text((x + 30, 37), label, font=cn or mono, anchor="lm", fill=color)
                draw.text(
                    (x + W - 30, 37),
                    f"{spot.name}   /   {spot.distance:.2f} m",
                    font=mono,
                    anchor="rm",
                    fill=WHITE,
                )
                wrist_label = "右腕高度" if cn else "R wrist"
                if guide:
                    wrist_label = "左腕高度" if cn else "L wrist"
                draw.text(
                    (x + 30, H - 36),
                    f"{wrist_label}   {heights[i]:.2f} m",
                    font=cn or mono,
                    anchor="lm",
                    fill=color,
                )
                draw.text(
                    (x + W - 30, H - 36),
                    f"{stride / STRIDE:g}x    /    {tick * DT:.3f} s",
                    font=mono,
                    anchor="rm",
                    fill=WHITE,
                )
                draw.rectangle(
                    (x, H - 5, x + round(W * (tick + stride) / STEPS), H), fill=color
                )
            if count == 1 and tick == (330 if guide else 570):
                frame.save(directory / "poster.jpg", quality=95)
            yield frame.tobytes()


def video_frames(view, record, directory, *, recovery=False):
    cn = _font(26, "cn")
    for count, idx in enumerate(ORDER, start=1):
        spot = SPOTS[idx]
        net = shot_net(record, idx)
        wide = (spot.angle + 65, -10, 8.68, [*(spot.origin * 0.46), 1.72])
        target = spot.origin + rotation(spot.yaw) @ [0.21, 0]
        # A stationary camera on the shooting side. Alternate front and side
        # between throws, with the same simulation time on both sides.
        close = (spot.angle + (132 if count % 2 else 91), -6, 2.32, [*target, 1.26])
        print(spot.name, flush=True)
        for tick in range(0, STEPS, STRIDE):
            parts = [
                view.frame(record, tick, [idx], camera=c, net=net)
                for c in (wide, close)
            ]
            frame = Image.fromarray(np.concatenate(parts, axis=1))
            draw = ImageDraw.Draw(frame, "RGBA")
            draw.line((W, 0, W, H), fill=INK, width=4)
            draw.rectangle((0, 0, 2 * W, 66), fill=(6, 19, 34, 219))
            draw.rectangle((0, H - 58, 2 * W, H), fill=(6, 19, 34, 220))
            for x, label in (
                (26, "全身与球路" if cn else "Full shot"),
                (
                    W + 26,
                    ("随挥与收臂" if recovery else "手腕与随挥")
                    if cn
                    else "Follow-through",
                ),
            ):
                draw.text(
                    (x, 32),
                    label,
                    font=cn or _font(25, "bold"),
                    anchor="lm",
                    fill=WHITE,
                )
            mono = _font(22, "mono")
            draw.text(
                (W - 26, 33),
                f"G1   /   {count:02d}   OF   {len(ORDER):02d}",
                anchor="rm",
                font=mono,
                fill=MINT,
            )
            draw.text(
                (2 * W - 26, 33), "1x   /   50 FPS", anchor="rm", font=mono, fill=MINT
            )
            draw.text(
                (26, H - 30),
                f"{spot.name}    /    {spot.distance:.2f} m    /    {spot.angle:+.0f}°",
                font=mono,
                anchor="lm",
                fill=WHITE,
            )
            release = record.shots[idx]["release_s"]
            draw.text(
                (W + 26, H - 30),
                f"RELEASE   {release:.3f} s",
                font=mono,
                anchor="lm",
                fill=MINT,
            )
            draw.text(
                (2 * W - 26, H - 30),
                f"{tick * DT:.2f} s   /   {STEPS * DT:.2f} s",
                font=mono,
                anchor="rm",
                fill=WHITE,
            )
            draw.rectangle(
                (0, H - 5, round(2 * W * (tick + STRIDE) / STEPS), H), fill=MINT
            )
            if count == 1 and tick == 170:
                frame.save(directory / "poster.jpg", quality=93)
            yield frame.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    closeups = parser.add_mutually_exclusive_group()
    closeups.add_argument(
        "--wrist",
        action="store_true",
        help="compare hand angles from two matched overhead launches",
    )
    closeups.add_argument(
        "--soft-wrist",
        action="store_true",
        help="compare the trailing 20 ms finger-axis drop against the base controller",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--previous", type=Path, help="compare with an earlier overhead evaluation"
    )
    mode.add_argument(
        "--recover",
        action="store_true",
        help="Simulate and check a separate gyro-assisted return after release",
    )
    args = parser.parse_args()
    record = load_recording(args.recording)
    if STRIDE * FPS * DT != 1 or STEPS % STRIDE:
        raise ValueError(
            "Recording must be sampled at an integer multiple of the video rate"
        )
    embedded = record.run.get("recovery_sha256") is not None
    previous = load_recording(args.previous) if args.previous else None
    guide = previous is not None and previous.run.get("recovery_sha256") is not None
    pairs = GUIDE_PAIRS if guide else PAIRS
    wrist = args.wrist or args.soft_wrist
    if wrist:
        if not guide:
            parser.error("Wrist comparison requires --previous with an arm return")
        pairs = WRIST_PAIRS
    common = FOLLOW if guide else LOAD_STEP
    if args.soft_wrist:
        common = FIRST + 1
    if (
        previous is not None
        and (
            not embedded
            or previous.run.get("recovery_sha256") == record.run.get("recovery_sha256")
            or previous.run.get("court", "original")
            != record.run.get("court", "original")
            or record.run.get("form") != "overhead"
            or any(
                previous.run.get(key) != record.run.get(key)
                for key in ("form", "court_sha256", "encoders_sha256")
            )
            # Different exports can contain different ONNX metadata. Verify the
            # actual initial motion until the new adjustments begin instead.
            or not np.array_equal(
                previous.states[:, : common + 1], record.states[:, : common + 1]
            )
            or not np.array_equal(
                previous.commands[:, :common], record.commands[:, :common]
            )
        )
    ):
        parser.error("Expected paired overhead recordings with matching initial motion")
    if args.recover and (embedded or record.run.get("court", "original") != "original"):
        parser.error(
            "Separate recovery requires the original court and no deployed recovery"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    if args.recover:
        from g1_recovery import recover

        record = recover(record, args.source, args.output)
    video = args.output / "replay.mp4"
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W * 2}x{H}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-threads",
        "2",
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(video),
    ]
    form = record.run.get("form", "two-hand")
    with (
        closing(View(args.source, W, H, form=form)) as view,
        subprocess.Popen(command, stdin=subprocess.PIPE) as writer,
    ):
        compare = (
            partial(wrist_frames, gentle=args.soft_wrist) if wrist else compare_frames
        )
        frames = (
            compare(view, previous, record, args.output)
            if previous is not None
            else video_frames(
                view, record, args.output, recovery=embedded or args.recover
            )
        )
        with writer.stdin as pipe:
            for frame in frames:
                pipe.write(frame)
        if writer.wait():
            raise RuntimeError("ffmpeg failed to encode the replay")
    write_json(
        args.output / "run.json",
        dict(
            form=form,
            court=record.run.get("court", "original"),
            shared_command_steps=common if previous is not None else None,
            recovery=embedded or args.recover,
            recovery_sha256=record.run.get("recovery_sha256"),
            fps=FPS,
            wrist_closeups=wrist,
            **({"trailing_drop_ms": 20} if args.soft_wrist else {}),
            **(
                dict(
                    panels=["current", "previous"],
                    angle="right_wrist_yaw_link local +X above world horizontal",
                    frames=sum(181 if s == 1 else STEPS // s for _, _, s in pairs),
                    poster_sha256=file_sha256(args.output / "poster.jpg"),
                )
                if wrist
                else {}
            ),
            steps_per_frame=STRIDE if previous is None else [p[2] for p in pairs],
            shots=[
                SPOTS[i].name
                for i in (ORDER if previous is None else [p[0] for p in pairs])
            ],
            previous_sha256=previous.run["recordings"]["policy"]["sha256"]
            if previous
            else None,
            recording_sha256=file_sha256(args.recording / "replays.npz"),
            video_sha256=file_sha256(video),
        ),
    )


if __name__ == "__main__":
    main()
