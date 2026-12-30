"""Fit and replay independent simulated shooting fingers with frozen D21 arms."""

import argparse
import json
from pathlib import Path

import audit_g1_substeps as court
import numpy as np
from audit_g1_digits import simulate
from audit_g1_palm_pad import replay

from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot
from embodiedforge.runtime.hashing import file_sha256

STYLES = ("base", "direct", "high", "spin")
SPOTS = list(court.sample(0, 0, False))
ANCHOR = list(court.sample(16, 120754, True))[6]


def training_cases():
    yield from [
        ("base", "right", SPOTS[0], 2),
        ("base", "left", SPOTS[11], 4),
        ("direct", "right", SPOTS[8], 2),
        ("direct", "right", ANCHOR, 4),
        ("base", "left", SPOTS[4], 4),
        ("high", "right", SPOTS[7], 2),
        ("spin", "right", SPOTS[12], 2),
    ]
    styles = ("direct", "base", "spin", "high", "direct", "base")
    for i, t in enumerate(court.sample(6, 482637, True)):
        yield styles[i], "right" if i % 2 else "left", t, 2 if i % 3 else 4


def features(actor, trial, f, weights):
    r, _, _ = simulate(actor, trial, f, weights, net=False)
    return [
        r["free_forward_mm"],
        r["free_lateral_mm"],
        r["peak_digit_n"],
        r["six_floor_150ms_n"],
        r["pad_ms"],
        max(r["finger_peak_nm"]),
        r["peak_demand_fraction"],
        r["min_foot_load_n"],
        r["free_entry_deg"],
        r["backspin_rad_s"],
        r["slip"]["through_release_mm"],
    ]


def update(rows, *, slope):
    """Ridge step in mrad. Keep other contact, torque and flight metrics near baseline."""
    b = rows[:, 0]
    jac = (rows[:, 1:15] - rows[:, 15:]) / (0.3 if slope else 0.8)
    delta = np.zeros_like(b)
    delta[:, :2] = -b[:, :2]
    delta[:, 2] = -0.1
    delta[:, 10] = -0.22 if slope else -0.35
    if slope:
        scale = np.array([11, 8, 2, 0.25, 24, 0.15, 0.008, 4, 0.65, 0.5, 0.27])
        reg = 0.01 * np.diag([1] * 14 + [2] * 14)
    else:
        scale = np.array([10, 6, 2, 0.4, 25, 0.12, 0.008, 5, 1, 0.5, 0.3])
        reg = 0.004 * np.eye(14)
    design = (jac / scale).transpose(0, 2, 1)
    if slope:
        x = np.array(
            [(t["spot"]["distance"] - 2.6) / 0.6 for _, _, t, _ in training_cases()]
        )
        design = np.concatenate([design, design * x[:, None, None]], axis=2)
    design = design.reshape(-1, len(reg))
    return np.linalg.solve(
        design.T @ design / len(rows) + reg,
        design.T @ (delta / scale).ravel() / len(rows),
    ).reshape(-1, 14)


def fit(actors):
    weights = np.zeros((2, 14))
    for slope in (False, True):
        rows = []
        step = 0.15 if slope else 0.4
        offsets = np.vstack([np.zeros(14), step * np.eye(14), -step * np.eye(14)])
        for style, side, trial, f in list(training_cases())[: 13 if slope else 7]:
            actor = actors[style, side]
            rows.append(
                [
                    features(actor, trial, f, weights + [offset, np.zeros(14)])
                    for offset in offsets
                ]
            )
        change = update(np.array(rows), slope=slope)
        weights[: len(change)] += change
        weights = weights.round(5)
    return weights


def samples(suite):
    if suite == "anchor":
        for i in range(16):
            for f in (2, 4):
                yield (
                    i,
                    dict(
                        ANCHOR,
                        noise_seed=ANCHOR["noise_seed"] if i == 0 else 871990 + i,
                    ),
                    f,
                )
    elif suite == "spots":
        for i in (4, 2, 8, 11):
            for f in (2, 4):
                yield i, SPOTS[i], f
    else:
        for i, t in enumerate(court.sample(8, 765141, True)):
            yield i, t, 2 + 2 * (i % 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--suite", choices=("spots", "stress", "anchor"))
    parser.add_argument(
        "--mode", choices=("active", "fixed", "neutral"), default="active"
    )
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    base = court.Deployment(args.bundle)
    actors = {}
    hashes = {}
    for style in STYLES:
        path = args.models / f"{style}.npz"
        grid = None
        if style != "base":
            grid = ReleaseTable.load(path, args.bundle)
            hashes[style] = file_sha256(path)
        for side in ("left", "right"):
            actors[style, side] = StyledShot(base, grid, left=side == "left")
    if not args.suite:
        if args.weights or args.mode != "active":
            parser.error("Use --suite to replay")
        if args.output.exists():
            parser.error("Training output already exists")
        fitted = fit(actors)
        with args.output.open("xb") as file:
            np.savez_compressed(file, coefficients=fitted, **hashes)
        return
    weights = np.zeros((2, 14))
    if args.mode == "active":
        if not args.weights:
            parser.error("Active replay requires --weights")
        with np.load(args.weights, allow_pickle=False) as data:
            if any(data[k].item() != v for k, v in hashes.items()):
                raise ValueError("Release tables differ from training")
            weights = data["coefficients"]
    elif args.weights:
        parser.error("Only active replay accepts --weights")
    with args.output.open("x") as file:
        for (style, side), actor in actors.items():
            if args.suite == "anchor" and (style, side) != ("direct", "right"):
                continue
            for i, t, f in samples(args.suite):
                if args.mode == "fixed":
                    r, _ = replay(actor, t, f, 32)
                else:
                    r, _, _ = simulate(actor, t, f, weights)
                print(
                    json.dumps(
                        dict(style=style, side=side, i=i, f=f, trial=t, r=r),
                        allow_nan=False,
                    ),
                    file=file,
                    flush=True,
                )


if __name__ == "__main__":
    main()
