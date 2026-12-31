"""Replay the post-release leg fit on one verified, perturbed G1 shot.

Use the same held-out initial condition for every step. Recreate the
original inverse before applying each saved set of pitch pulses. Compare
the two exported ONNX policies at the end, including the complete flight.
"""

import argparse
import json
import shutil
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from evaluate_g1_drive_transfer import verified_pairs
from g1_foot_loss import apply
from record_g1_pad_training import Snapshot, shoot
from record_g1_response import inverse_policy
from render_g1_support import FPS, HEIGHT, WIDTH, Detail, H, W

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.render import encode_frames
from embodiedforge.basketball.scene import DT, FITTED_COURTS
from embodiedforge.basketball.view import View
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def select(rows):
    """Prefer a real unload, breaking ties by first occurrence."""
    return min(range(len(rows)), key=lambda i: rows[i]["previous"]["foot_min_n"])


def steps(root, previous, group="stance"):
    if group not in ("stance", "stance_extreme"):
        raise ValueError("Expected a paired post-release stance group")
    folder = root / group
    with (folder / "pairs.jsonl").open() as stream:
        rows = [json.loads(s) for s in stream]
    report, cases = verified_pairs(
        root, [select(rows)], previous=previous, report_name=group
    )
    i, trial, pair = cases[0]
    final = Detail(cases[0], False)
    actor = Deployment(root / "deploy")
    folder = root / "train"
    info = json.loads((folder / "run.json").read_bytes())
    fit = info["foot_load"]
    if (
        len(rows) != report["stance"]["verified"]
        or actor.manifest["checkpoint_sha256"] != info["checkpoint_sha256"]
        or Deployment(previous).manifest["checkpoint_sha256"] != fit["initial_sha256"]
    ):
        raise ValueError("Expected both verified deployments of the post-release fit")
    base = inverse_policy(
        actor.model(), folder, read_policy(actor.model(), folder), info
    )
    with np.load(folder / "foot-load.npz", allow_pickle=False) as fp:
        waves = fp["weights"]
    original = shoot(Snapshot(actor, base), trial)
    clips = []
    for k, w in enumerate(waves):
        policy = deepcopy(base)
        apply(policy, w)
        shot = shoot(Snapshot(actor, policy), trial)
        if k in (0, len(waves) - 1):
            live = pair[0 if k == 0 else 1]
            np.testing.assert_allclose(shot.commands, live.commands, rtol=0, atol=1e-5)
            np.testing.assert_allclose(
                shot.foot_loads_n, live.foot_loads_n, rtol=0, atol=0.05
            )
        if k:
            clip = Detail((i, trial, [original, shot]), False)
            if clip.event != final.event:
                raise ValueError("Unloaded foot event differs from the exported policy")
            clip.step = k
            clips.append(clip)
    clips.append(final)
    scale = max(c.scale for c in clips)
    for clip in clips:
        clip.scale = scale
        clip.training = True
    return clips, report, trial


@torch.no_grad()
def render(root, previous, output, *, g1=None, preview=False, group="stance"):
    torch.set_num_threads(1)
    clips, report, trial = steps(root, previous, group)
    output.mkdir(parents=True, exist_ok=False)
    chapters = []
    inscribed = report["current"]["court_sha256"] in FITTED_COURTS
    with closing(
        View(
            g1,
            WIDTH,
            HEIGHT,
            form="adaptive",
            broadcast=True,
            inscribed=inscribed,
            ball_radius=trial["radius"],
        )
    ) as view:
        if preview:
            for i, clip in enumerate(clips):
                clip.frame(view, clip.event, True).save(
                    output / f"stage-{i}.jpg", quality=96
                )
            return

        def frames():
            cursor = 0
            for clip in clips:
                print("stance", clip.step, flush=True)
                first, last = clip.values
                record = dict(
                    step=clip.step,
                    index=clip.index,
                    event=clip.event,
                    start_frame=cursor,
                    before_n=first[clip.event].tolist(),
                    after_n=last[clip.event].tolist(),
                    min_n=float(last.min()),
                    audit=clip.audit,
                )
                for close, ticks, hold in clip.scenes():
                    for k in ticks:
                        photo = clip.frame(view, k, close)
                        if k == clip.event:
                            record["focus_frame"] = cursor
                            if clip.step is None:
                                photo.save(output / "poster.jpg", quality=96)
                        yield photo
                        cursor += 1
                    yield from [photo] * hold
                    cursor += hold
                chapters.append(dict(**record, end_frame=cursor))

        encode_frames(output, FPS, shutil.which("ffmpeg"), frames(), (W, H))
    write_json(
        output / "run.json",
        dict(
            kind="g1-foot-load-film",
            fps=FPS,
            dt=DT,
            frames=chapters[-1]["end_frame"],
            trial=trial,
            chapters=chapters,
            training_sha256=file_sha256(root / "train/run.json"),
            report=group,
            summary_sha256=file_sha256(root / group / "summary.json"),
            pairs_sha256=report["pairs_sha256"],
            policy_sha256=report["current"]["policy_sha256"],
            previous_sha256=report["previous"]["policy_sha256"],
            video_sha256=file_sha256(output / "replay.mp4"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "previous", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--group", choices=("stance", "stance_extreme"), default="stance"
    )
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--g1", type=Path)
    render(**vars(parser.parse_args()))
