"""Replay one pulse per world at a fixed wall-slide point, varying the onset tick."""

import argparse
import json
import math
from pathlib import Path

import torch

from benchmarks.grad_advdr_replay import add_predictor, load_replay
from examples.grad_advdr import recovery_in_band

CORNER = (0.0, 320.0, 1.3, 0.1)


@torch.no_grad()
def timing_sweep(
    path,
    *,
    steps=range(8, 57),
    point=CORNER,
    newtons=18.0,
    tangent_limit=None,
    tangent_delay=0,
    tangent_feedback=None,
    tangent_inverse_mass=0.0,
):
    """Check ticks 14 through 48 after onset, including the intervening physics steps."""
    if (
        not steps
        or any(type(t) is not int or t < 0 for t in steps)
        or len(set(steps)) != len(steps)
    ):
        raise ValueError("Expected distinct nonnegative onset ticks")
    if not math.isfinite(newtons) or newtons <= 0:
        raise ValueError("Expected a finite positive pulse")
    env, policy, cfg, _ = load_replay(
        path,
        tangent_limit=tangent_limit,
        tangent_delay=tangent_delay,
        tangent_feedback=tangent_feedback,
        tangent_inverse_mass=tangent_inverse_mass,
    )
    params = dict(zip(("payload", "stiffness", "gain", "friction"), point, strict=True))
    n = len(steps)
    for key, (lo, hi) in env.physics_param_bounds().items():
        if not lo <= params[key] <= hi:
            raise ValueError(f"{key} outside physics bounds")
    env.set_physics_params({k: torch.full((n,), float(v)) for k, v in params.items()})
    onset = torch.tensor(list(steps))
    world = torch.arange(n)
    horizon = max(steps) + 48
    pulses = torch.zeros(horizon, n)
    pulses[onset, world] = newtons
    forces, speeds = [], []
    env.losses(
        policy, n, horizon, pulses=pulses, substep_forces=forces, substep_speeds=speeds
    )
    stride = env.substeps
    # Index zero is the first integrated state, not the initial state.
    idx = (onset + 14) * stride - 1 + torch.arange(34 * stride + 1)[:, None]
    force = torch.stack(forces)[idx, world]
    speed = torch.stack(speeds)[idx, world]
    good = recovery_in_band(force, speed, env)
    return dict(
        checkpoint=path.name,
        seed=cfg.seed,
        point=params,
        newtons=newtons,
        tangent_feedback=env.tangent_feedback,
        tangent_limit=env.tangent_limit,
        tangent_delay=tangent_delay,
        tangent_inverse_mass=tangent_inverse_mass,
        substeps=stride,
        steps=list(steps),
        tick_misses=(~good[::stride]).sum(0).tolist(),
        substep_misses=(~good).sum(0).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, nargs="+", default=range(8, 57))
    parser.add_argument(
        "--point",
        type=float,
        nargs=4,
        default=CORNER,
        metavar=("PAYLOAD", "STIFFNESS", "GAIN", "FRICTION"),
    )
    parser.add_argument("--newtons", type=float, default=18.0)
    parser.add_argument("--limits", type=float, nargs="+", default=[None])
    parser.add_argument(
        "--delays",
        type=int,
        nargs="+",
        default=[0],
        help="Tangential command delay in physics steps",
    )
    add_predictor(parser)
    parser.add_argument(
        "--tangent-feedback", type=float, nargs=2, metavar=("DAMPING", "TRACKING")
    )
    args = parser.parse_args()
    for delay in args.delays:
        for limit in args.limits:
            for path in args.paths:
                row = timing_sweep(
                    path,
                    steps=args.steps,
                    point=args.point,
                    newtons=args.newtons,
                    tangent_limit=limit,
                    tangent_delay=delay,
                    tangent_inverse_mass=args.tangent_inverse_mass,
                    tangent_feedback=args.tangent_feedback,
                )
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
