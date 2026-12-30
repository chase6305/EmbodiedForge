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


def delay_basis(distance, ticks):
    """Known command queue length at 500 Hz. The correction vanishes at zero."""
    if type(ticks) is not int or not 0 <= ticks <= 10 or not 2 <= distance <= 3.2:
        raise ValueError("Expected 0–10 queue ticks and a distance in [2, 3.2] m")
    x = (distance - 2.6) / 0.6
    d = ticks / 10
    return d * np.array([1, x, 2 * d - 1, x * (2 * d - 1)])


def compensated(weights, correction, distance, ticks):
    if correction.shape != (4, 14) or not np.isfinite(correction).all():
        raise ValueError("Expected four rows of finite delay coefficients")
    adjusted = weights.copy()
    adjusted[0] += delay_basis(distance, ticks) @ correction
    return adjusted


def delay_cases():
    for i, t in enumerate(court.sample(48, 859231, True)):
        side = "left" if (i // 2 + i // 4) % 2 else "right"
        delay = (2, 4, 6, 8, 10, 10, 7)[i % 7]
        yield STYLES[i % 4], side, dict(t, delay=delay), (2, 4)[(i // 8) % 2]


def fit_delay(actors, weights):
    offsets = np.vstack([np.zeros(14), 0.18 * np.eye(14), -0.18 * np.eye(14)])
    rows = []
    basis = []
    for style, side, t, f in delay_cases():
        basis.append(delay_basis(t["spot"]["distance"], t["delay"]))
        rows.append(
            [
                features(actors[style, side], t, f, weights + [u, np.zeros(14)])
                for u in offsets
            ]
        )
    return solve_delay(np.array(rows), np.array(basis))


def solve_delay(rows, basis):
    """Use the feature ordering above and penalize distance/queue interactions more."""
    jac = (rows[:, 1:15] - rows[:, 15:]) / 0.36
    scale = np.array([12, 9, 2, 0.4, 24, 0.15, 0.009, 5, 0.75, 0.5, 0.35])
    delta = np.zeros_like(rows[:, 0])
    delta[:, :2] = -rows[:, 0, :2]
    delta[:, 10] = -0.2
    delta[:, 2] = -0.3
    design = np.einsum("nif,nb->nfbi", jac / scale, basis).reshape(-1, 56)
    reg = 0.005 * np.diag(np.repeat([1, 1.5, 2, 3], 14))
    return (
        np.linalg.solve(
            design.T @ design / len(rows) + reg,
            design.T @ (delta / scale).ravel() / len(rows),
        )
        .reshape(4, 14)
        .round(5)
    )


def samples(suite):
    if suite == "delay":
        trial = list(court.sample(8, 765141, True))[1]
        for k in range(0, 11, 2):
            yield k, dict(trial, delay=k), 4
        return
    if suite == "fresh":
        for i, t in enumerate(court.sample(24, 961720, True)):
            yield i, t, 2 + 2 * (i % 2)
        return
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
    parser.add_argument(
        "--suite", choices=("spots", "stress", "anchor", "fresh", "delay")
    )
    parser.add_argument(
        "--mode", choices=("active", "fixed", "neutral"), default="active"
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--fit-delay",
        action="store_true",
        help="Fit a queue correction on top of --weights",
    )
    args = parser.parse_args()
    if args.fit_delay and (args.suite or args.mode != "active" or not args.weights):
        parser.error("--fit-delay requires active --weights without --suite")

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
    if not args.suite and not args.fit_delay:
        if args.weights or args.mode != "active":
            parser.error("Use --suite to replay")
        if args.output.exists():
            parser.error("Training output already exists")
        fitted = fit(actors)
        with args.output.open("xb") as file:
            np.savez_compressed(file, coefficients=fitted, **hashes)
        return
    correction = None
    weights = np.zeros((2, 14))
    if args.mode == "active":
        if not args.weights:
            parser.error("Active replay requires --weights")
        with np.load(args.weights, allow_pickle=False) as data:
            if any(data[k].item() != v for k, v in hashes.items()):
                raise ValueError("Release tables differ from training")
            weights = data["coefficients"]
            if "delay_coefficients" in data:
                correction = data["delay_coefficients"]
        if args.fit_delay:
            if correction is not None or args.output.exists():
                parser.error("Expected uncorrected weights and a new output file")
            fitted = fit_delay(actors, weights)
            with args.output.open("xb") as file:
                np.savez_compressed(
                    file, coefficients=weights, delay_coefficients=fitted, **hashes
                )
            return
    elif args.weights:
        parser.error("Only active replay accepts --weights")
    net = args.suite != "delay"
    with args.output.open("x") as file:
        for (style, side), actor in actors.items():
            if args.suite == "anchor" and (style, side) != ("direct", "right"):
                continue
            for i, t, f in samples(args.suite):
                if args.mode == "fixed":
                    r, _ = replay(actor, t, f, 32, net=net)
                else:
                    adjusted = (
                        weights
                        if correction is None
                        else compensated(
                            weights, correction, t["spot"]["distance"], t["delay"]
                        )
                    )
                    r, _, _ = simulate(actor, t, f, adjusted, net=net)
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
