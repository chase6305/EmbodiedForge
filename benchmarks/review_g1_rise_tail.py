"""Inspect the same native fingertip poses as the rise training movie.

Render all accepted updates and every physical step in the transfer window.
The pre-step pose, patch load and slip all come from one measured rollout.
No frame interpolation, guessed contacts or browser-side physics are used.
"""

import argparse
from pathlib import Path

import numpy as np
from audit_g1_hands import Surface
from g1_tip_track import PARTS, hand_track
from render_g1_rise_tail import TRANSFERS, load
from review_g1_3d import asset_notices, geometry, write_viewer

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.finger_loads import (
    LIFT,
    RISE,
    THRESHOLD_N,
)
from embodiedforge.basketball.scene import DT, G1_SHA256, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def describe(clips):
    """Metadata shared by the offline player and the movie link validator."""
    groups = {}
    for name in TRANSFERS:
        if name not in clips:
            continue
        c = clips[name]
        poses = c.poses.shape
        if (
            len(poses) != 3
            or poses[0] < 3
            or c.factor not in (1, 2, 4)
            or poses[1] != (RISE.stop - LIFT.stop) * c.factor
            or poses[2] != 43
            or c.start != (LIFT.stop + c.delay) * c.factor
            or not 0 <= c.focus < poses[1]
            or c.side != int(name != "sharing")
        ):
            raise ValueError("Incorrect native transfer clock or wrist side")
        groups[name] = dict(
            label=c.label,
            side=int(c.side),
            start=int(c.start),
            delay=int(c.delay),
            factor=int(c.factor),
            focus=int(c.focus),
            digit=PARTS.index(c.digit),
            frames=poses[1],
            updates=poses[0] - 2,
            radius=c.radius,
        )
    if not groups:
        raise ValueError("Expected at least one measured transfer")
    return groups


def measure(model, clip, hand, j):
    """Check the movie cut against the same fingertip in the offline player."""
    track = hand_track(
        model,
        hand,
        clip.side,
        clip.poses[j],
        loads=clip.tips[j, :, clip.side],
        gaps=clip.gaps[j],
        speed=clip.speed[j],
        regions=clip.regions[j],
        radius=clip.radius,
        label="初值" if j == 1 else f"第 {j - 1} 轮",
    )
    digit = PARTS.index(clip.digit)
    np.testing.assert_allclose(
        track["tips"][digit]["mesh"][clip.focus],
        clip.profiles[j].gap,
        rtol=0,
        atol=1e-5,
    )
    return track


def export(initial, tail, measured, output, *, notices, g1=None):
    if output.exists():
        raise FileExistsError(output)
    content = asset_notices(notices)
    report, clips = load(initial, tail, measured, g1=g1)
    groups = describe(clips)
    model = visual_model(g1, 80, 60, form="adaptive", middle_capsule=True)
    cases = {}
    for key, info in groups.items():
        clip = clips[key]
        hand = Surface(model, SIDES[clip.side])
        # Index 0 is the old teacher before the prepared pickup. Index 1
        # is the actual initial condition for this optimization and movie.
        tracks = [measure(model, clip, hand, j) for j in range(1, len(clip.poses))]
        cases[key] = dict(**info, tracks=tracks)
    evidence = dict(
        kind="g1-rise-tail-viewer",
        dt=DT,
        threshold_n=THRESHOLD_N,
        cases=groups,
        teacher_policy_sha256=report["teacher_policy_sha256"],
        update_sha256=file_sha256(tail / "run.json"),
        progress_sha256=file_sha256(measured / "run.json"),
    )
    page = dict(
        **geometry(model, full_hands=True),
        g1=G1_SHA256,
        assets=content,
        dt=DT,
        threshold=THRESHOLD_N,
        cases=cases,
    )
    viewer = write_viewer(output, page, template_name="g1_rise_player")
    evidence.update(viewer_sha256=file_sha256(viewer), bytes=viewer.stat().st_size)
    write_json(output / "run.json", evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "tail", "measured", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--notices", type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    print(export(**vars(parser.parse_args())))
