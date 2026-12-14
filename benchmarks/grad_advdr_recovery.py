"""Paired wall-slide benchmarks. Run from the checkout with python -m benchmarks.grad_advdr_recovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

from examples.grad_advdr import evaluate, evaluate_pulse, fit_policy, parameter_grid


def benchmark_policy(env, policy):
    """Evaluate early, midpoint and late disturbances over equal recovery windows."""
    clean = evaluate(env, policy, 32)
    grid = parameter_grid(env)
    cases = []
    for step in (8, 16, 24):
        for force in (8, 14, 18):
            metrics = evaluate_pulse(env, policy, grid, step, 16, force)
            cases.append({"step": step, "newtons": force, **metrics})
    return {
        "clean": clean,
        "cases": cases,
        "mean_recovery": mean(c["pulse_recovery_rate"] for c in cases),
        "mean_terminal": mean(c["pulse_terminal_rate"] for c in cases),
        "worst_terminal": min(c["pulse_terminal_rate"] for c in cases),
    }


def recipe(seed, updates):
    return argparse.Namespace(
        task="slide",
        observation="error",
        residual=True,
        normal_speed=True,
        force_integral=True,
        train_pulses=True,
        recovery_damping=35.0,
        pulse_weight=0.25,
        rms=True,
        corners=True,
        worlds=64,
        horizon=32,
        updates=updates,
        seed=seed,
        adv_frac=0.5,
        alpha=0.05,
        interval=2,
    )


def run_pair(seed, updates):
    cfg = recipe(seed, updates)
    results = {}
    reseed_seed = seed + 2
    for mode in ("uniform", "adv"):
        env, policy, steps = fit_policy(
            mode, cfg, reseed_generator=torch.Generator().manual_seed(reseed_seed)
        )
        results[mode] = {"adv_steps": steps, **benchmark_policy(env, policy)}
    return {
        "config": {**vars(cfg), "reseed_seed": reseed_seed},
        "torch": torch.__version__,
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    args = parser.parse_args()
    if args.first_seed < 0 or min(args.seeds, args.updates) < 1:
        parser.error("Use nonnegative seeds and positive counts")
    if args.output.exists():
        parser.error("Choose a new output path")
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            row = run_pair(seed, args.updates)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(
                f"seed={seed} uniform={row['uniform']['mean_terminal']:.3%} adv={row['adv']['mean_terminal']:.3%}",
                flush=True,
            )


if __name__ == "__main__":
    main()
