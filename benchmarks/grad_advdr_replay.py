"""Compare wall-slide checkpoints with the same pulse timing and recovery window."""

import argparse
import json
from pathlib import Path

import torch

from examples.grad_advdr import WallSlide, evaluate_pulse, load_policy, parameter_grid


@torch.no_grad()
def replay(path, steps, window, newtons, horizon, *, breakdown=False):
    env, policy, cfg, completed = load_policy(path)
    if not isinstance(env, WallSlide):
        raise ValueError(f"{path} is not a wall-slide checkpoint")
    grid = parameter_grid(env)
    env.set_physics_params(dict(zip(env.physics_param_bounds(), grid.T, strict=True)))
    clean = env.losses(policy, len(grid), horizon)
    return {
        "checkpoint": path.name,
        "seed": cfg.seed,
        "completed": completed,
        "substeps": env.substeps,
        "fast_recovery": cfg.fast_recovery,
        "recontact_force": cfg.recontact_force,
        "trigger_speed": cfg.trigger_speed,
        "recovery_from": Path(cfg.recovery_from).name if cfg.recovery_from else None,
        "worlds": len(grid),
        "clean_horizon": horizon,
        "clean_mean_loss": clean.mean().item(),
        "clean_max_loss": clean.max().item(),
        "window": window,
        "newtons": newtons,
        "pulses": [
            {
                "step": step,
                **evaluate_pulse(
                    env, policy, grid, step, window, newtons, breakdown=breakdown
                ),
            }
            for step in steps
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, nargs="+", default=[16, 48])
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--newtons", type=float, default=18.0)
    parser.add_argument("--horizon", type=int, default=96, help="Clean rollout length")
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Group the same trajectories by each individual physical parameter.",
    )
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    torch.set_num_threads(1)
    for path in args.checkpoints:
        result = replay(
            path,
            args.steps,
            args.window,
            args.newtons,
            args.horizon,
            breakdown=args.breakdown,
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
