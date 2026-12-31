"""Render saved pickup fits at 500 Hz, including a matched off-centre catch."""

import argparse
import json
import shutil
from contextlib import closing
from importlib.resources import files
from pathlib import Path

import numpy as np
from fit_g1_cradle import CORNERS
from g1_contact_trials import spec
from render_g1_cradle import (
    DIGITS,
    END,
    FPS,
    SHOT,
    THRESHOLD,
    VIDEO,
    WINDOW,
    Lift,
    camera,
    contact_panels,
)

from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import SPOTS, reference
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import DT, SIDES, build_scene
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

NAMES = ("起始动作", "三指承力", "外壳避让", "多球径训练", "接球缓冲")
STRESS = "偏心接球"
RESET_M = (-0.003, -0.002, 0.002)
PROFILE = 15


def motions(source, trained):
    info = json.loads((trained / "run.json").read_bytes())
    motion = trained / "cradle_lift.json"
    if (
        info["court_sha256"] != file_sha256(source)
        or info["motion_sha256"] != file_sha256(motion)
        or file_sha256(motion)
        != file_sha256(files("embodiedforge.basketball").joinpath("cradle_lift.json"))
    ):
        raise ValueError("Expected the fitted and published three-finger motion")
    initial = reference(build_scene(source, form="adaptive"))[1]
    final = reference(build_scene(source, form="adaptive", cradle=True))[1]
    stages = []
    hashes = []
    for i in range(3):
        path = trained / f"stage-{i}.npz"
        hashes.append(file_sha256(path))
        with np.load(path, allow_pickle=False) as data:
            step = data["delta_rad"]
        if (
            step.shape != (END, 17)
            or not np.isfinite(step).all()
            or step[[0, -1]].any()
        ):
            raise ValueError("Invalid saved pickup stage")
        stages.append(step)
    # Only the last profile is rounded to the shipped microradian grid.
    t = np.clip((np.arange(END) - 15) / 20, 0.0, 1.0)
    mixed = stages[1] + (t * t * (3 - 2 * t))[:, None] * (stages[2] - stages[1])
    np.testing.assert_array_equal(
        np.rint(mixed * 1e6), json.loads(motion.read_bytes())["upper_delta_urad"]
    )
    commands = [initial]
    for delta in stages:
        current = initial.copy()
        current[:END, 12:] += delta
        commands.append(current)
    commands.append(final)
    return commands, info, hashes


def simulate(view, model, commands, offset=(0.0, 0.0, 0.0)):
    shot = replay(model, SPOTS[SHOT], applied_controls=commands, offset=offset)
    regions = shot.hand_region_loads_n[:END]
    clip = Recording(
        dict(form="adaptive", court="original"),
        [shot.metrics],
        shot.states[None, : END + 1],
        shot.commands[None, :END],
        hand_region_loads_n=regions[None],
    )
    loads = regions[:, :, [REGIONS.index(p) for p in DIGITS]]
    return Lift(view, clip, 0, loads)


def stage_data(view, source, commands):
    model = build_scene(source, form="adaptive")
    stages = [simulate(view, model, ctrl) for ctrl in commands]
    offset_model = build_scene(source, form="adaptive", **spec(CORNERS[PROFILE]))
    test = [simulate(view, offset_model, ctrl, RESET_M) for ctrl in commands[-2:]]
    for items in (stages, test):
        for x in items[1:]:
            np.testing.assert_array_equal(
                x.clip.states[0, 0], items[0].clip.states[0, 0]
            )
            np.testing.assert_array_equal(
                x.clip.commands[0, :, :12], items[0].clip.commands[0, :, :12]
            )
    return stages, test


def score(lift):
    record = lift.report()
    return {k: v for k, v in record.items() if v is not None}


def render(source, trained, output, *, g1=None, preview=False):
    commands, info, hashes = motions(source, trained)
    output.mkdir(exist_ok=False, parents=True)
    chapters = []
    total = 0
    with closing(
        View(g1, *VIDEO, form="adaptive", broadcast=True, inscribed=True)
    ) as view:
        stages, stress = stage_data(view, source, commands)
        standard = [score(x) for x in stages]
        test = [score(x) for x in stress]

        def frame(i, tick, hold):
            panels = []
            if i < len(stages):
                for side, label in enumerate(("左手", "右手")):
                    cam = camera(stages, side, tick)
                    panels.append((stages[i], side, cam, label, None))
                name = f"{i:02d}   {NAMES[i]}"
                note = "双手同步    /    统计 60–330 ms 内三指共同承力的时长"
            else:
                for x, s, label in zip(stress, test, ("缓冲前", "缓冲后"), strict=True):
                    peak = s["peak_hand_n"][0]
                    panels.append(
                        (x, 0, camera(stress, 0, tick), label, f"左手峰值 {peak:.2f} N")
                    )
                name = STRESS
                note = "同一起手偏移    /    峰值按 0–438 ms 整只左手统计"
            return contact_panels(view, panels, tick, hold, "举球训练", name, note)

        if preview:
            for i in (0, 4, 5):
                frame(i, 107 if i < 5 else 18, True).save(
                    output / f"s{i}.jpg", quality=96
                )
            print(
                [r["three_tips_ms"] for r in standard], [r["peak_hand_n"] for r in test]
            )
            return

        def frames():
            nonlocal total
            for i, name in enumerate((*NAMES, STRESS)):
                # Motion advances by exactly one physics step per video frame.
                # Time does not advance during a labelled freeze-frame.
                end, hold_tick, hold_frames = (END, 107, 54) if i < 5 else (END, 18, 95)
                chapters.append(
                    dict(
                        start_frame=total,
                        title=name,
                        focus_tick=hold_tick,
                        focus_frame=total + hold_tick + 1,
                        hold_frames=hold_frames,
                        last_tick=end - 1,
                    )
                )
                for k in range(end):
                    yield frame(i, k, False)
                    total += 1
                    if k == hold_tick:
                        still = frame(i, k, True)
                        if i == 4:
                            still.save(output / "poster.jpg", quality=96)
                        yield from (still for _ in range(hold_frames))
                        total += hold_frames

        encode_frames(
            output, FPS, shutil.which("ffmpeg") or "ffmpeg", frames(), (1920, 1080)
        )
    write_json(
        output / "run.json",
        dict(
            kind="g1-pickup-training",
            shot=SPOTS[SHOT].name,
            motion_sha256=info["motion_sha256"],
            source_sha256=info["court_sha256"],
            stage_sha256=hashes,
            updates=info["updates"],
            hands=list(SIDES),
            digits=list(DIGITS),
            standard=standard,
            offset_test=dict(
                offset_m=RESET_M, profile=CORNERS[PROFILE], measurements=test
            ),
            threshold_n=THRESHOLD,
            window_ticks=[WINDOW.start, WINDOW.stop],
            dt_s=DT,
            fps=FPS,
            frames=total,
            chapters=chapters,
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trained", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--preview", action="store_true")
    render(**vars(parser.parse_args()))
