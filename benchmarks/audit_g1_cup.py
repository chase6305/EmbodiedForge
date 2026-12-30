"""Validate simulated palm contact and isolate the post-release finger gesture."""

import argparse
from pathlib import Path

import audit_g1_wrist_surface as surface
import fit_g1_cup as fit
import numpy as np


def patches(g1):
    model = surface.visual_model(
        g1,
        80,
        60,
        form="adaptive",
        middle_capsule=True,
        distal_capsules=surface.HandFit.RUBBER,
    )
    return {
        (s, name): surface.Region(model, s, name)
        for s in surface.SIDES
        for name in (*surface.DIGITS, "palm")
    }


def measure(case, shot, surfaces):
    r, tr, hand = shot
    _, _, t, f = case
    _, cfg = fit.wrist.court.parameters(t)
    entry = surface.measure(hand, tr, cfg, f, surfaces)
    steps = surface.TIMES * f // 2
    entry.update(
        pad_n=tr.pad_n[steps, 1],
        pad_overlap_mm=1000 * tr.pad_overlap_m[steps, 1],
        states_sha256=r["states_sha256"],
    )
    return entry


def ablate(exp, policy, case, shot):
    """Disable only the late reference and replay the same arena and delay."""
    r, tr, hand = shot
    _, _, t, f = case
    actor, still = fit.cup.prepare(
        exp, policy.parent, case, fit.wrist.inputs(case) @ policy.load, policy.correct
    )
    # The unaugmented target is exactly zero in the follow-through window.
    start = np.flatnonzero(fit.cup.follow().any(axis=1))[0]
    still.targets[start:] = 0
    other, replay = fit.wrist.court.shoot(
        actor, t, f, court="arena", record=True, fingers=still
    )
    if replay.release != tr.release or other["made"] != r["made"]:
        raise ArithmeticError("Different release or score without follow-through")
    end = (start + t["delay"]) * f
    np.testing.assert_array_equal(tr.states[: end + 1], replay.states[: end + 1])
    np.testing.assert_array_equal(hand.angle[:end], still.angle[:end])
    np.testing.assert_array_equal(tr.distal_n[:end], replay.distal_n[:end])
    return dict(
        still_sha256=other["states_sha256"],
        still_deg=np.degrees(abs(still.angle).max(0)),
        follow_deg=np.degrees(abs(hand.angle).max(0)),
        ball_delta_m=float(
            np.linalg.norm(tr.states[:, 36:39] - replay.states[:, 36:39], axis=1).max()
        ),
    )


def write(output, rows, paired):
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            time_ms=surface.TIMES,
            digits=surface.DIGITS,
            **{
                key: np.stack([r[key] for r in group])
                for group in (rows, paired)
                for key in group[0]
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "policy", "g1", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    exp = fit.wrist.Experiment(args.bundle, args.models, args.queue)
    policy = fit.load_policy(exp, args.wrist, args.policy)
    surfaces = patches(args.g1)
    rows, paired = [], []
    for i, case in enumerate(fit.trials("new")):
        shot = fit.evaluate(exp, policy.parent, policy, case, "cup")
        rows.append(measure(case, shot, surfaces))
        if i % 8 == 0:
            paired.append(ablate(exp, policy, case, shot))
        if i % 32 == 31:
            print(f"Checked {i + 1} shots", flush=True)
    write(args.output, rows, paired)
