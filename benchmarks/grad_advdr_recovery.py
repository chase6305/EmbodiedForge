"""Paired wall-slide benchmarks. Run from the checkout with python -m benchmarks.grad_advdr_recovery."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch

from examples.grad_advdr import (
    add_pulse_ranges,
    evaluate,
    evaluate_pulse,
    fit_policy,
    parameter_grid,
    pulse_ranges,
)


def benchmark_policy(env, policy, *, check_interior=False):
    """Evaluate early, midpoint and late disturbances over equal recovery windows."""
    clean = evaluate(env, policy, 32)
    grid = parameter_grid(env)
    result = {
        "clean": clean,
        **pulse_suite(env, policy, grid, (8, 16, 24), (8, 14, 18)),
    }
    if check_interior:
        # Centers of four cells per axis exclude every standard grid coordinate.
        fractions = (torch.arange(4) + 0.5) / 4
        interior = torch.cartesian_prod(
            *(
                torch.lerp(lo, hi, fractions)
                for lo, hi in env.physics_param_bounds().values()
            )
        )
        result["interior"] = pulse_suite(
            env, policy, interior, (12, 20, 28), (10, 16, 20)
        )
    return result


def pulse_suite(env, policy, grid, steps, forces):
    cases = []
    for step in steps:
        for force in forces:
            metrics = evaluate_pulse(env, policy, grid, step, 16, force)
            cases.append({"step": step, "newtons": force, **metrics})
    return {
        "cases": cases,
        "mean_recovery": mean(c["pulse_recovery_rate"] for c in cases),
        "mean_terminal": mean(c["pulse_terminal_rate"] for c in cases),
        "worst_terminal": min(c["pulse_terminal_rate"] for c in cases),
    }


def recipe(
    seed,
    updates,
    *,
    clean_tail_weight=0.0,
    average_last=0,
    adv_frac=0.5,
    small_residual_init=False,
    recontact_force=0.0,
    fast_recovery=False,
    substeps=1,
    pulse_range=None,
    pulse_steps=None,
    recovery_weight=0.0,
):
    return argparse.Namespace(
        task="slide",
        lr=0.015,
        observation="error",
        residual=True,
        small_residual_init=small_residual_init,
        recontact_force=recontact_force,
        fast_recovery=fast_recovery,
        substeps=substeps,
        pulse_range=pulse_range,
        pulse_steps=pulse_steps,
        recovery_weight=recovery_weight,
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
        adv_frac=adv_frac,
        clean_tail_weight=clean_tail_weight,
        average_last=average_last,
        alpha=0.05,
        interval=2,
    )


def run_pair(seed, updates, *, check_interior=False, **options):
    cfg = recipe(seed, updates, **options)
    results = {}
    reseed_seed = seed + 2
    for mode in ("uniform", "adv"):
        env, policy, steps = fit_policy(
            mode, cfg, reseed_generator=torch.Generator().manual_seed(reseed_seed)
        )
        results[mode] = {
            "adv_steps": steps,
            **benchmark_policy(env, policy, check_interior=check_interior),
        }
    return {
        "config": {
            **vars(cfg),
            "reseed_seed": reseed_seed,
            "check_interior": check_interior,
        },
        "torch": torch.__version__,
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file")
    parser.add_argument("--adv-frac", type=float, default=0.5)
    parser.add_argument("--clean-tail-weight", type=float, default=0.0)
    parser.add_argument("--average-last", type=int, default=0)
    parser.add_argument(
        "--check-interior",
        action="store_true",
        help="Also test shifted disturbances on 256 off-grid physics combinations.",
    )
    parser.add_argument("--small-residual-init", action="store_true")
    parser.add_argument("--recontact-force", type=float, default=0.0)
    parser.add_argument("--substeps", type=int, default=1)
    parser.add_argument("--fast-recovery", action="store_true")
    add_pulse_ranges(parser)
    args = parser.parse_args()
    try:
        pulse_ranges(32, args.pulse_range, args.pulse_steps)
    except ValueError as exc:
        parser.error(str(exc))
    if not math.isfinite(args.recovery_weight) or args.recovery_weight < 0:
        parser.error("--recovery-weight must be finite and nonnegative")
    if args.fast_recovery and (not args.recontact_force or args.substeps < 2):
        parser.error(
            "--fast-recovery requires --recontact-force and at least two substeps"
        )
    if args.substeps < 1:
        parser.error("--substeps must be a positive integer")
    if not math.isfinite(args.recontact_force) or args.recontact_force < 0:
        parser.error("--recontact-force must be finite and nonnegative")
    if not 0 <= args.average_last <= args.updates:
        parser.error("--average-last must be between zero and the number of updates")
    if not math.isfinite(args.clean_tail_weight) or args.clean_tail_weight < 0:
        parser.error("--clean-tail-weight must be finite and nonnegative")
    if not 0 < args.adv_frac <= 1 or not 1 <= int(args.adv_frac * 64) <= 48:
        parser.error(
            "--adv-frac must select 1 to 48 worlds to leave room for 16 corners"
        )
    if args.first_seed < 0 or min(args.seeds, args.updates) < 1:
        parser.error("Use nonnegative seeds and positive counts")
    if args.output.exists():
        parser.error("Choose a new output path")
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            row = run_pair(
                seed,
                args.updates,
                adv_frac=args.adv_frac,
                clean_tail_weight=args.clean_tail_weight,
                average_last=args.average_last,
                check_interior=args.check_interior,
                small_residual_init=args.small_residual_init,
                recontact_force=args.recontact_force,
                fast_recovery=args.fast_recovery,
                substeps=args.substeps,
                pulse_range=args.pulse_range,
                pulse_steps=args.pulse_steps,
                recovery_weight=args.recovery_weight,
            )
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(
                f"seed={seed} uniform={row['uniform']['mean_terminal']:.3%} adv={row['adv']['mean_terminal']:.3%}",
                flush=True,
            )


if __name__ == "__main__":
    main()
