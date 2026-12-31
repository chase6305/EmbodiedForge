"""Measure the moving palm surface against the actual incoming ball poses."""

import argparse
import copy
from pathlib import Path

import audit_g1_cup as cup
import audit_g1_wrist_surface as surface
import fit_g1_flex as flex
import mujoco as mj
import numpy as np


def measure(case, shot, surfaces):
    result, tr, hand = shot
    _, _, t, f = case
    _, cfg = flex.fit.wrist.court.parameters(t)
    row = cup.measure(case, shot, surfaces)
    steps = surface.TIMES * f // 2
    other = copy.copy(hand)
    m = other.build(other.actor.model(), cfg, "original", 1)
    d = mj.MjData(m)
    pad = m.geom(other.side + "_palm_pad").id
    gaps = np.empty(len(steps))
    for i, k in enumerate(steps):
        d.qpos[other.qids] = tr.states[k, :43]
        d.qpos[other.q] = hand.angle[k - 1] if k else 0
        d.qpos[other.slider] = hand.travel[k]
        mj.mj_fwdPosition(m, d)
        center = d.qpos[other.qids[36:39]]
        gaps[i] = surface.capsule_gap(m, d, pad, center, cfg["radius"])
    # Unlike a static contact proxy, a loaded slider has two distinct distances.
    np.testing.assert_allclose(
        np.maximum(-gaps, 0), row["pad_overlap_mm"], atol=1e-7, rtol=0
    )
    row.update(
        compression_mm=1000 * hand.travel[steps],
        gap_mm=gaps,
        commands_sha256=result["commands_sha256"],
    )
    return row


def write(output, rows):
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            time_ms=surface.TIMES,
            digits=surface.DIGITS,
            **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "cup", "policy", "g1", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    exp = flex.fit.wrist.Experiment(args.bundle, args.models, args.queue)
    base = flex.fit.load_policy(exp, args.wrist, args.cup)
    model = flex.load(base, args.cup, args.policy)
    patches = cup.patches(args.g1)
    rows = []
    for case in flex.trials("fresh"):
        rows.append(measure(case, flex.evaluate(exp, model, case), patches))
    write(args.output, rows)
