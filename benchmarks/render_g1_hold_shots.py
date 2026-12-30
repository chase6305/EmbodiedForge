"""Film a measured G1 throw at full speed and from both sides of the hands.

Every view uses the same recorded world state and physical net. The arm
actuators do not receive contact information. Replay the commands separately
for the finger pads, then verify recorded states and regional loads. Each
force belongs to the incoming pose of the corresponding MuJoCo step.
"""

import argparse
import shutil
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from render_g1_progress import INK, MINT, PALE, SLATE, SOFT, text

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N, hold_signals
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIZE = (1920, 1080)
PANE = (898, 610)
COLUMNS = (50, 972)
FPS = 50
FOCUS = 11
STOP = 287
OPENING = (4, 15, FOCUS)


@dataclass(frozen=True)
class Take:
    index: int
    phase: str
    times: range
    repeat: int = 1


def schedule(all_spots=False):
    stride = round(1.0 / (DT * FPS))
    if all_spots:
        return tuple(
            Take(i, "court", range(0, STEPS, stride)) for i in range(len(SPOTS))
        )
    return (
        *(Take(i, "court", range(0, STEPS, stride)) for i in OPENING),
        Take(FOCUS, "fingers", range(0, STOP), 2),
        Take(FOCUS, "follow", range(168, 328, 2)),
        Take(FOCUS, "arc", range(328, 645, 4)),
        Take(FOCUS, "basket", range(645, 901, 2)),
    )


def verify(actor, data, index):
    spot = SPOTS[index]
    shot = replay(
        actor.model(court="arena"), spot, applied_controls=data.commands[index]
    )
    np.testing.assert_allclose(data.states[index], shot.states, atol=1.0e-10, rtol=0.0)
    np.testing.assert_allclose(
        data.hand_region_loads_n[index], shot.hand_region_loads_n, atol=1.0e-7, rtol=0.0
    )
    tips = shot.hand_patch_loads_n[..., [list(PATCHES).index(k) for k in SUPPORT]]
    return tips


def measured(directory, bundle, indices):
    data = load_recording(directory)
    actor = Deployment(bundle)
    if (
        data.run.get("court") != "arena"
        or data.net is None
        or data.hand_region_loads_n is None
    ):
        raise ValueError(
            "A recorded physical arena with regional hand forces is required"
        )
    if (
        data.run["policy_sha256"] != actor.manifest["policy_sha256"]
        or data.run["court_sha256"] != actor.manifest["court_sha256"]
        or data.run.get("recovery_sha256") != actor.recovery_sha256
    ):
        raise ValueError("The evaluation must use this policy and court")
    measurements = []
    indices = set(indices) | {FOCUS}
    for i in sorted(indices):
        loads = verify(actor, data, i)
        row = data.shots[i]
        measurements.append(
            dict(
                index=i,
                spot=SPOTS[i].name,
                range_m=SPOTS[i].distance,
                release_s=row["release_s"],
                valid_swish=bool(row["motion_valid"] and row["swish"]),
                radial_mm=10 * row["radial_cm"],
                **{k: float(v) for k, v in hold_signals(loads).items()},
            )
        )
        if i == FOCUS:
            tips = loads
    return data, tips, measurements


def court_camera(take, k):
    s = SPOTS[take.index]
    if take.phase == "follow":
        z = 1.07 + 0.32 * np.clip((k - 184) / 74.0, 0.0, 1.0)
        return (
            s.angle + 216,
            -6,
            2.42,
            [*(s.origin * 0.93), z + 0.22 * np.clip((k - 250) / 75.0, 0.0, 1.0)],
        )
    if take.phase == "basket":
        return (36, -18, 2.83, [0.0, 0.0, 2.96])
    return (s.angle + 81, -9, 7.21, [*(s.origin * 0.49), 1.80])


def local_camera(data, side, k):
    az, el = ((226, -9), (37, 8))[side]
    point = data.states[FOCUS, k, 36:39].copy()
    if k > 266:
        point = 0.48 * point + 0.52 * data.states[FOCUS, 266, 36:39]
    point[2] -= 0.032
    pull_back = np.clip((k - 250) / 37.0, 0.0, 1.0)
    return (SPOTS[FOCUS].angle + az, el, 0.70 + 0.24 * pull_back**2, point)


def meters(draw, left, loads, k):
    for j, label in enumerate(("食指", "中指", "无名指")):
        y = 842 + j * 62
        val = loads[k, j]
        color = MINT if val > THRESHOLD_N else SOFT
        text(draw, (left + 12, y), label, 27, PALE)
        text(draw, (left + 228, y), f"{val:>5.2f}", 28, color, "mono", "rm")
        x = left + 269
        right = left + PANE[0] - 14
        draw.rounded_rectangle((x, y - 6, right, y + 6), 4, fill=SLATE)
        if val > 0.001:
            w = max(1, round((right - x) * val / max(30.0, loads[:STOP].max())))
            draw.rounded_rectangle((x, y - 6, x + w, y + 6), min(w / 2, 4), fill=color)


def detail(view, data, tips, k):
    im = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(im)
    text(draw, (50, 61), "同一球的指尖接触", 39, PALE)
    text(draw, (453, 61), "G1   /   3.20 m   /   0.05×", 26, SOFT, "mono")
    text(draw, (1870, 61), f"{k * DT * 1000:03.0f} ms", 40, MINT, "mono", "rm")
    for j, x in enumerate(COLUMNS):
        frame = view.frame(data, k, [FOCUS], camera=local_camera(data, j, k))
        im.paste(Image.fromarray(frame), (x, 107))
        text(draw, (x + 10, 765), ["左手   ·   辅助", "右手   ·   推球"][j], 30, PALE)
        text(draw, (x + PANE[0] - 15, 765), "指尖法向力   /   N", 24, SOFT, "cn", "rm")
        meters(draw, x, tips[:, j], k)
    text(
        draw,
        (60, 1037),
        f"绿色表示该指尖超过 {THRESHOLD_N:.1f} N   ·   手指关节固定，受力来自仿真接触",
        23,
        SOFT,
    )
    text(draw, (1854, 1037), "MuJoCo    /    500 Hz", 23, SOFT, "mono", "rm")
    return im


def wide(view, data, take, k):
    photo = view.frame(data, k, [take.index], camera=court_camera(take, k))
    im = Image.fromarray(photo)
    draw = ImageDraw.Draw(im, "RGBA")
    i = take.index
    s = SPOTS[i]
    if take.phase == "court":
        label = f"{s.name}   /   {s.distance:.2f} m"
        key = f"{i + 1:02d}/16   1×"
    else:
        key = {"follow": "出手", "arc": "飞行", "basket": "入网区"}[take.phase]
        label = f"{s.distance:.2f} m   /   {take.times.step * DT * FPS:.1f}×"
    width = 640 if take.phase == "court" else 398
    draw.rounded_rectangle((38, 34, 38 + width, 104), radius=14, fill=(7, 19, 31, 209))
    text(draw, (60, 68), key, 26, MINT, "mono" if take.phase == "court" else "cn")
    text(draw, (249 if take.phase == "court" else 174, 68), label, 24, PALE, "mono")
    return im


def camera(g1, size, data):
    return View(g1, *size, form=data.run["form"], distal_capsules=data.distal_capsules)


def sequence(data, tips, takes, g1):
    for take in takes:
        closeup = take.phase == "fingers"
        with closing(camera(g1, PANE if closeup else SIZE, data)) as view:
            print(take.phase, SPOTS[take.index].name, flush=True)
            for k in take.times:
                im = (
                    detail(view, data, tips, k)
                    if closeup
                    else wide(view, data, take, k)
                )
                for _ in range(take.repeat):
                    yield im


def render(entry, output, *, g1=None, all_spots=False):
    takes = schedule(all_spots)
    data, tips, metrics = measured(
        entry / "arena", entry / "deploy", [r.index for r in takes]
    )
    output.mkdir(parents=True, exist_ok=False)
    plan = []
    count = 0
    for take in takes:
        length = take.repeat * len(take.times)
        plan.append(
            dict(
                phase=take.phase,
                index=take.index,
                first=count,
                count=length,
                start_tick=take.times.start,
                stop_tick=take.times.stop,
                stride=take.times.step,
                repeat=take.repeat,
            )
        )
        count += length
    encode_frames(
        output,
        FPS,
        shutil.which("ffmpeg") or "ffmpeg",
        sequence(data, tips, takes, g1),
        SIZE,
    )
    np.savez_compressed(output / "forces.npz", tips_n=tips, index=FOCUS)
    meta = dict(
        fps=FPS,
        frames=count,
        dt=DT,
        plan=plan,
        policy_sha256=data.run["policy_sha256"],
        recordings=data.run["recordings"],
        recovery_sha256=data.run.get("recovery_sha256"),
        force_index=FOCUS,
        tips=list(SUPPORT),
        sides=["left", "right"],
        threshold_n=THRESHOLD_N,
        metrics=metrics,
        forces_sha256=file_sha256(output / "forces.npz"),
        sha256=file_sha256(output / "replay.mp4"),
    )
    write_json(output / "report.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--all-spots", action="store_true")
    args = parser.parse_args()
    print(
        render(args.entry, args.output, g1=args.g1, all_spots=args.all_spots)["sha256"]
    )
