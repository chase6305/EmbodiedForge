"""Compare wall-slide checkpoints with the same pulse timing and recovery window."""

import argparse
import json
import math
from pathlib import Path

import torch

from examples.grad_advdr import (
    WallSlide,
    add_tangent_feedback,
    build_environment,
    evaluate_pulse,
    interior_grid,
    load_policy,
    parameter_grid,
)


def export_policy(path, policy, cfg, completed):
    """Store the evaluated float32 network, including any frozen base, for replay."""
    config = vars(cfg).copy()
    if config.get("recovery_from"):
        config["recovery_from"] = Path(config["recovery_from"]).name
    state = {
        "format": "grad-advdr-policy",
        "version": 1,
        "config": config,
        "completed": completed,
        "policy": {key: value.tolist() for key, value in policy.state_dict().items()},
    }
    encoded = json.dumps(state, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def load_replay(
    path,
    *,
    unload_boost=None,
    tangent_feedback=None,
    tangent_limit=None,
    tangent_delay=0,
    tangent_inverse_mass=0.0,
):
    """Restore evaluation controls. Delay is a replay condition, never a weight setting."""
    env, policy, cfg, completed = load_policy(path)
    if not isinstance(env, WallSlide):
        raise ValueError(f"{path} is not a wall-slide checkpoint")
    overrides = {
        "unload_boost": unload_boost,
        "tangent_feedback": list(tangent_feedback)
        if tangent_feedback is not None
        else None,
        "tangent_limit": tangent_limit,
    }
    # Keep the original training values even across repeated JSON exports.
    for name, value in overrides.items():
        if value is not None:
            trained = f"trained_{name}"
            if not hasattr(cfg, trained):
                setattr(cfg, trained, getattr(cfg, name))
            setattr(cfg, name, value)
    if any(value is not None for value in overrides.values()):
        env = build_environment(cfg, substeps=cfg.substeps)
    if type(tangent_delay) is not int or tangent_delay < 0:
        raise ValueError("Expected a nonnegative tangent delay in physics steps")
    if tangent_delay and not env.tangent_feedback:
        raise ValueError("A tangent delay requires active tangent feedback")
    if not math.isfinite(tangent_inverse_mass) or tangent_inverse_mass < 0:
        raise ValueError("Expected a finite nonnegative tangential inverse mass")
    if tangent_inverse_mass and not env.tangent_feedback:
        raise ValueError("Prediction requires active tangent feedback")
    env.tangent_inverse_mass = tangent_inverse_mass
    env.tangent_delay = tangent_delay
    return env, policy, cfg, completed


@torch.no_grad()
def replay(
    path,
    steps,
    window,
    newtons,
    horizon,
    *,
    breakdown=False,
    export_dir=None,
    deadline=None,
    unload_boost=None,
    tangent_feedback=None,
    tangent_limit=None,
    tangent_delay=0,
    tangent_inverse_mass=0.0,
    grid_name="standard",
):
    grids = {"standard": parameter_grid, "interior": interior_grid}
    if grid_name not in grids:
        raise ValueError(f"Unknown replay grid {grid_name}")
    env, policy, cfg, completed = load_replay(
        path,
        unload_boost=unload_boost,
        tangent_feedback=tangent_feedback,
        tangent_limit=tangent_limit,
        tangent_delay=tangent_delay,
        tangent_inverse_mass=tangent_inverse_mass,
    )
    if export_dir is not None:
        export_policy(export_dir / (path.stem + ".json"), policy, cfg, completed)
    grid = grids[grid_name](env)
    env.set_physics_params(dict(zip(env.physics_param_bounds(), grid.T, strict=True)))
    clean = env.losses(policy, len(grid), horizon)
    mode = getattr(cfg, "training_mode", None)
    return {
        "checkpoint": path.name,
        "seed": cfg.seed,
        "training_mode": mode,
        "adv_frac": (cfg.adv_frac if mode == "adv" else 0.0) if mode else None,
        "independent_reseed": cfg.independent_reseed,
        "completed": completed,
        "substeps": env.substeps,
        "train_substeps": cfg.train_substeps or env.substeps,
        "refine_last": cfg.refine_last,
        "fast_recovery": cfg.fast_recovery,
        "unload_boost": cfg.unload_boost,
        "tangent_delay": env.tangent_delay,
        "tangent_inverse_mass": env.tangent_inverse_mass,
        "tangent_limit": cfg.tangent_limit,
        "trained_tangent_limit": getattr(
            cfg, "trained_tangent_limit", cfg.tangent_limit
        ),
        "tangent_feedback": cfg.tangent_feedback,
        "trained_tangent_feedback": getattr(
            cfg, "trained_tangent_feedback", cfg.tangent_feedback
        ),
        "trained_unload_boost": getattr(cfg, "trained_unload_boost", cfg.unload_boost),
        "recontact_force": cfg.recontact_force,
        "trigger_speed": cfg.trigger_speed,
        "recovery_decay": cfg.recovery_decay if cfg.recovery_from else None,
        "recovery_feedback": cfg.recovery_feedback,
        "recovery_context": cfg.recovery_context,
        "context_alpha": cfg.context_alpha if cfg.recovery_context else None,
        "recovery_from": Path(cfg.recovery_from).name if cfg.recovery_from else None,
        "grid": grid_name,
        "worlds": len(grid),
        "clean_horizon": horizon,
        "clean_mean_loss": clean.mean().item(),
        "clean_max_loss": clean.max().item(),
        "window": window,
        "deadline": deadline,
        "newtons": newtons,
        "pulses": [
            {
                "step": step,
                **evaluate_pulse(
                    env,
                    policy,
                    grid,
                    step,
                    window,
                    newtons,
                    breakdown=breakdown,
                    deadline=deadline,
                ),
            }
            for step in steps
        ],
    }


def add_predictor(parser):
    parser.add_argument(
        "--tangent-inverse-mass",
        type=float,
        default=0.0,
        help="Replay-only speed prediction from pending commands in 1/kg (0 disables).",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, nargs="+", default=[16, 48])
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument(
        "--deadline",
        type=int,
        help="Check tracking at this response count and continuously thereafter.",
    )
    add_tangent_feedback(parser, limit_default=None)
    add_predictor(parser)
    parser.add_argument(
        "--tangent-delay",
        type=int,
        default=0,
        help="Delay only the extra tangential correction by this many physics steps.",
    )
    parser.add_argument(
        "--unload-boost",
        type=float,
        help="Override the unloading boost in newtons for this replay.",
    )
    parser.add_argument(
        "--grid",
        choices=("standard", "interior"),
        default="standard",
        help="Use five inclusive points or eight bin midpoints per physical axis.",
    )
    parser.add_argument("--newtons", type=float, default=18.0)
    parser.add_argument("--horizon", type=int, default=96, help="Clean rollout length")
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Group the same trajectories by each individual physical parameter.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        help="Write standalone JSON policies for replay without optimizer state.",
    )
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")
    if args.deadline is not None and not 3 <= args.deadline <= args.window:
        parser.error("Expected 3 <= deadline <= window")
    torch.set_num_threads(1)
    for path in args.checkpoints:
        result = replay(
            path,
            args.steps,
            args.window,
            args.newtons,
            args.horizon,
            breakdown=args.breakdown,
            export_dir=args.export_dir,
            deadline=args.deadline,
            unload_boost=args.unload_boost,
            tangent_feedback=args.tangent_feedback,
            tangent_limit=args.tangent_limit,
            tangent_delay=args.tangent_delay,
            tangent_inverse_mass=args.tangent_inverse_mass,
            grid_name=args.grid,
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
