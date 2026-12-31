"""Check between-shot range calibration in fixed low-arc simulation blocks."""

import argparse
import json
from pathlib import Path

import fit_g1_cup as fit
import numpy as np

from embodiedforge.basketball.scene import GRAVITY, RIM_HEIGHT

WARMUP = 8


def predict_crossing(centers, angle):
    """Fit the descending rim crossing from 21 ball centers in rim-centered court coordinates."""
    xyz = np.asarray(centers, dtype=float)
    if xyz.shape != (21, 3) or not np.isfinite(xyz).all() or not np.isfinite(angle):
        raise ValueError("Invalid ball tracking data")
    t = np.arange(-10, 11) * 0.020
    # With known gravity, all three coordinates are linear after detrending.
    linear = xyz.copy()
    linear[:, 2] += 0.5 * GRAVITY * t**2
    pos = linear.mean(axis=0)
    vel = t @ linear / (t @ t)
    disc = vel[2] ** 2 + 2 * GRAVITY * (pos[2] - RIM_HEIGHT)
    if disc < 0:
        raise ValueError("Ball does not reach the rim plane")
    eta = (vel[2] + np.sqrt(disc)) / GRAVITY
    if eta <= t[-1]:
        raise ValueError("Tracking window extends beyond the estimated crossing")
    heading = np.deg2rad(angle)
    return float(1000 * (pos[:2] + eta * vel[:2]) @ [np.cos(heading), np.sin(heading)])


def range_trim(errors):
    """Aim a little deeper for repeated short shots and vice versa, in mm."""
    values = np.asarray(errors, dtype=float)
    if values.shape != (WARMUP,) or not np.isfinite(values).all():
        raise ValueError("Expected eight completed flight measurements")
    bias = float(np.median(values))
    return float(-np.sign(bias) * np.clip(abs(bias) - 10, 0, 24))


def correction(policy, trim):
    def adjust(settings, left, history, pose):
        weights = policy.correct(settings, left, history, pose)
        fraction = settings[1]
        table = policy.parent.mapping[:, 0]
        edge = table[0 if fraction < 0 else 2]
        delta = trim * (table[1] + abs(fraction) * (edge - table[1]))
        weights[: len(delta)] += delta / max(1.0, abs(delta).max() / 4.0)
        return weights

    return adjust


def blocks(suite):
    if suite == "repeat":
        cases = list(fit.trials("repeat"))
        for start in (0, 128):
            for step in (0, 1):
                yield cases[start + step : start + 128 : 2]
    elif suite == "transfer":
        for i, (_, left, trial, f) in enumerate(fit.wrist.sequence(831972, 32)):
            yield [
                ("direct", left, dict(trial, noise_seed=901000 + 24 * i + j), f)
                for j in range(24)
            ]
    else:
        raise ValueError("Unknown set of stations")


def simulate(exp, policy, case, trim):
    base = fit.wrist.inputs(case) @ policy.load
    result, trace, _ = fit.run(
        exp, policy.parent, case, base, correction=correction(policy, trim), net=True
    )
    return result, trace


def block(exp, policy, cases, noise, tracking=None, *, passive=False):
    """Each call starts a station from scratch, with no earlier shot history."""

    def run(case, trim):
        if passive:
            from fit_g1_flex import evaluate

            return evaluate(exp, policy, case, correction=correction(policy, trim))[:2]
        return simulate(exp, policy, case, trim)

    readings = []
    trim = 0.0
    for j, case in enumerate(cases):
        if j == WARMUP:
            trim = range_trim(readings)
        before, trace = run(case, 0.0)
        after = run(case, trim)[0] if trim else before
        if j < WARMUP:
            if tracking is None:
                reading = before["free_forward_mm"]
            else:
                _, _, trial, substeps = case
                # Sample at 50 Hz from 680 to 1080 ms, regardless of release.
                centers = trace.states[np.arange(340, 541, 10) * substeps, 36:39]
                reading = predict_crossing(
                    centers + tracking[j], trial["spot"]["angle"]
                )
            readings.append(float(reading + noise[j]))
        yield dict(
            shot=j,
            measurement_mm=readings[-1] if j < WARMUP else None,
            trim_mm=trim,
            before=before,
            after=after,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "policy", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--suite", choices=("repeat", "transfer"), default="repeat")
    p.add_argument("--noise-mm", type=float, default=0.0)
    p.add_argument(
        "--tracking-mm",
        type=float,
        help="Estimate range from 50 Hz simulated ball centers with this per-axis noise sigma in mm",
    )
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument(
        "--flex", type=Path, help="Passive slide weights matching the cup policy"
    )
    args = p.parse_args()
    if not 0 <= args.shard < args.shards or not 0 <= args.noise_mm <= 100:
        p.error("Invalid shard or measurement noise")
    if args.tracking_mm is not None and not 0 <= args.tracking_mm <= 100:
        p.error("Invalid tracking noise")
    exp = fit.wrist.Experiment(args.bundle, args.models, args.queue)
    policy = fit.load_policy(exp, args.wrist, args.policy)
    if args.flex is not None:
        from fit_g1_flex import load

        policy = load(policy, args.policy, args.flex)
    with args.output.open("x") as file:
        for i, cases in enumerate(blocks(args.suite)):
            if i % args.shards != args.shard:
                continue
            noise = np.random.default_rng(702400 + i).normal(0, args.noise_mm, WARMUP)
            tracking = None
            if args.tracking_mm is not None:
                tracking = np.random.default_rng(824700 + i).normal(
                    0, args.tracking_mm / 1000, (WARMUP, 21, 3)
                )
            for row in block(
                exp, policy, cases, noise, tracking, passive=args.flex is not None
            ):
                print(json.dumps(dict(station=i, **row)), file=file, flush=True)


if __name__ == "__main__":
    main()
