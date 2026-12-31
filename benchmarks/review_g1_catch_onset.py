"""Compare consecutive pre-impulse poses around the first measured finger load.

Embed both hands and every recorded physics step through the first command
delay. No synthesized hand motion, force interpolation or online assets.
"""

import argparse
from pathlib import Path

import numpy as np
from audit_g1_catch_onset import events
from audit_g1_hands import Surface
from g1_prepared_support import WINDOW
from g1_tip_track import PARTS, hand_track
from render_g1_catch_onset import load, movie_info
from review_g1_3d import asset_notices, geometry, write_viewer

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import DT, G1_SHA256, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def describe(clips):
    groups = {}
    for sample, c in clips.items():
        first, pair, _ = events(c.hand)
        steps = len(c.hand)
        if (
            c.factor not in (1, 2, 4)
            or steps % c.factor
            or steps < WINDOW.start * c.factor
            or c.poses.shape != (1, steps, 43)
            or c.side != first.argmin()
            or c.touch != first.min()
            or c.pair != pair
            or c.digit not in PARTS
            or c.tips[0, c.touch, c.side, c.digit] <= 0
        ):
            raise ValueError("Incorrect first contact, finger or native clock")
        groups[f"shot-{sample}"] = dict(
            label=c.label,
            side=c.side,
            start=0,
            delay=steps // c.factor - WINDOW.start,
            factor=c.factor,
            focus=c.touch,
            pair=c.pair,
            digit=PARTS.index(c.digit),
            frames=steps,
            radius=c.radius,
        )
    if not groups:
        raise ValueError("Expected a first contact replay")
    return groups


def track(model, surface, c, side):
    readings = hand_track(
        model,
        surface,
        side,
        c.poses[0],
        loads=c.tips[0, :, side],
        gaps=c.gaps[:, side],
        speed=c.speed[:, side],
        regions=c.regions[:, side],
        radius=c.radius,
        label="右手" if side else "左手",
    )
    np.testing.assert_allclose(
        c.hand[:, side], readings["hand"], rtol=1e-12, atol=1e-12
    )
    if side == c.side:
        finger = readings["tips"][PARTS.index(c.digit)]
        for name, expected in (
            ("mesh", [cut.gap for cut in c.cuts]),
            ("collider", [cut.collider_gap for cut in c.cuts]),
        ):
            np.testing.assert_allclose(finger[name], expected, rtol=0, atol=1e-5)
    return readings


def export(initial, study, output, *, notices, g1=None):
    if output.exists():
        raise FileExistsError(output)
    content = asset_notices(notices)
    report, clips = load(initial, study, g1=g1)
    movie = movie_info(study, report, clips)
    groups = describe(clips)
    model = visual_model(g1, 80, 60, form="adaptive", middle_capsule=True)
    hands = [Surface(model, side) for side in SIDES]
    cases = {}
    for (key, info), c in zip(groups.items(), clips.values(), strict=True):
        tracks = [track(model, hand, c, j) for j, hand in enumerate(hands)]
        cases[key] = dict(**info, tracks=tracks)
    evidence = dict(
        kind="g1-catch-onset-viewer",
        dt=DT,
        threshold_n=THRESHOLD_N,
        cases=groups,
        audit_sha256=movie["audit_sha256"],
        support_run_sha256=movie["support_run_sha256"],
        court_sha256=movie["court_sha256"],
    )
    page = dict(
        **geometry(model, full_hands=True),
        g1=G1_SHA256,
        assets=content,
        dt=DT,
        threshold=THRESHOLD_N,
        onset=True,
        cases=cases,
    )
    viewer = write_viewer(output, page, template_name="g1_rise_player")
    evidence.update(viewer_sha256=file_sha256(viewer), bytes=viewer.stat().st_size)
    write_json(output / "run.json", evidence)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "study", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--notices", type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    print(export(**vars(parser.parse_args())))
