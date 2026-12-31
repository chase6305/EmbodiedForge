"""Stress the 400 ms tactile prefix with noise and a flagged 20 ms outage."""

import argparse
import json
from pathlib import Path

import fit_g1_cup as fit
import numpy as np

WINDOWS = 20
LENGTH = 10
CHANNELS = 3
BLOCK = LENGTH * CHANNELS


def fit_repair(sensors):
    """Block ridge regression from the other 19 windows of the same prefix."""
    if (
        sensors.shape != (4096, 200, 3)
        or sensors.dtype != np.uint16
        or (sensors > [400, 400, 50]).any()
    ):
        raise ValueError("Expected quantized training traces")
    x = sensors.reshape(len(sensors), -1) / 10
    mean = x.mean(0)
    x -= mean
    gram = x.T @ x / len(x)
    # One regularized covariance inversion gives all block regressions.
    gram.flat[:: len(gram) + 1] += 0.05**2
    precision = np.linalg.inv(gram)
    coefficients = []
    for i in range(WINDOWS):
        block = slice(i * BLOCK, (i + 1) * BLOCK)
        weights = -np.linalg.solve(precision[block, block], precision[block])
        weights[:, block] = 0
        coefficients.append(weights)
    return dict(mean=mean, coefficients=np.stack(coefficients))


def recover(model, observed, index):
    """Read only valid channels. Reject additional missing or unmarked samples."""
    if observed.shape != (200, 3) or not 0 <= index < WINDOWS:
        raise ValueError("Expected a complete prefix with one flagged window")
    rows = slice(index * LENGTH, (index + 1) * LENGTH)
    missing = np.zeros_like(observed, dtype=bool)
    missing[rows] = True
    if not np.array_equal(np.isnan(observed), missing):
        raise ValueError("Outage must match exactly one flagged window")
    x = observed.copy()
    x[rows] = 0
    q = fit.cup.readings(x).ravel() / 10
    start = index * BLOCK
    mean = model["mean"]
    guess = mean[start : start + BLOCK] + model["coefficients"][index] @ (q - mean)
    x[rows] = np.clip(guess.reshape(LENGTH, CHANNELS), 0, [40, 40, 5])
    return x


def perturb(history, index, mode, repair, stats):
    if mode == "clean":
        return history
    rng = np.random.default_rng([818105, index])
    gain = rng.uniform(0.97, 1.03, 3)
    bias = rng.uniform(-0.15, 0.15, 3)
    packet = np.clip(
        history * gain + bias + rng.normal(0, 0.05, history.shape), 0, [40, 40, 5]
    )
    if mode == "noise":
        return packet
    j = int(rng.integers(1, WINDOWS))
    rows = slice(j * LENGTH, (j + 1) * LENGTH)
    packet[rows] = np.nan
    if mode == "hold":
        packet[rows] = packet[rows.start - 1]
    elif mode == "repair":
        packet = recover(repair, packet, j)
    else:
        raise ValueError("Unknown sensor condition")
    stats.update(window=j, mae_n=np.abs(packet[rows] - history[rows]).mean(0).tolist())
    return packet


def replay(exp, policy, repair, case, index, mode, *, passive=False):
    stats = {}

    def packet(history):
        return perturb(history, index, mode, repair, stats)

    if passive:
        from fit_g1_flex import evaluate

        r, _, _ = evaluate(exp, policy, case, packet=packet)
    else:
        offsets = fit.wrist.inputs(case) @ policy.load
        r, _, _ = fit.run(
            exp,
            policy.parent,
            case,
            offsets,
            correction=policy.correct,
            net=True,
            packet=packet,
        )
    return dict(**fit.record(case, index, r), sensor=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "policy", "output"):
        parser.add_argument(name, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", type=Path, metavar="CALIBRATION")
    group.add_argument("--evaluate", type=Path, metavar="REPAIR")
    parser.add_argument(
        "--mode", choices=("clean", "noise", "hold", "repair"), default="repair"
    )
    parser.add_argument("--index", type=int, choices=range(384), metavar="0..383")
    parser.add_argument(
        "--flex", type=Path, help="Use slide-specific feedback and repair weights"
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    exp = fit.wrist.Experiment(args.bundle, args.models, args.queue)
    policy = fit.load_policy(exp, args.wrist, args.policy)
    if args.flex is not None:
        import fit_g1_flex as flex

        policy = flex.load(policy, args.policy, args.flex)
        if args.fit:
            data = flex.read(args.fit, args.policy)
            flex.save(args.output, args.flex, **fit_repair(data["sensors"]))
            return
        repair = flex.read(args.evaluate, args.flex)
    elif args.fit:
        model = fit_repair(fit.checked(args.fit, args.wrist)["sensors"])
        with args.output.open("xb") as file:
            np.savez_compressed(file, **model, wrist=fit.file_sha256(args.wrist))
    else:
        repair = fit.checked(args.evaluate, args.wrist)
    if args.evaluate:
        with args.output.open("x") as file:
            for i, c in enumerate(fit.wrist.trials("sensors")):
                if args.index is None or i == args.index:
                    row = replay(
                        exp,
                        policy,
                        repair,
                        c,
                        i,
                        args.mode,
                        passive=args.flex is not None,
                    )
                    print(json.dumps(row, allow_nan=False), file=file, flush=True)


if __name__ == "__main__":
    main()
