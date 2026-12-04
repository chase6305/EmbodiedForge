"""Measure batch-one FP32 inference for native G1 MLP checkpoints on one CPU thread."""

import argparse
import json
import statistics
import time
from pathlib import Path


def main():
    import torch
    from unisupermimic import ALGORITHM, CHECKPOINT_FORMAT
    from unisupermimic.models.networks import Policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    models = []
    for path in args.checkpoints:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        cfg, task = ckpt["config"], ckpt["task"]
        if (ckpt["algorithm"], ckpt["format"], cfg.get("policy_type", "mlp")) != (
            ALGORITHM,
            CHECKPOINT_FORMAT,
            "mlp",
        ):
            parser.error(f"Expected an SDK MLP checkpoint: {path}")
        actor = Policy(
            task["obs_dim"],
            task["goal_dim"],
            task["num_joints"],
            hist=task["history_length"],
            z_dim=cfg["z_dim"],
            hidden=cfg["policy_hidden"],
        )
        actor.load_state_dict(ckpt["models"]["policy"])
        generator = torch.Generator().manual_seed(0)
        obs = torch.randn(
            (1, task["history_length"], task["obs_dim"]), generator=generator
        )
        goal = torch.randn((1, task["goal_dim"]), generator=generator)
        models.append((actor.eval(), obs, goal))
        del ckpt

    samples = [[] for _ in models]
    with torch.inference_mode():
        for actor, obs, goal in models:
            for _ in range(20):
                action = actor(obs, goal)
            if not torch.isfinite(action).all():
                raise ValueError("Nonfinite action on the benchmark input")
        for block in range(6):
            # Alternate model order between blocks to balance warm-cache effects.
            indices = (
                range(len(models)) if block % 2 == 0 else reversed(range(len(models)))
            )
            for i in indices:
                actor, obs, goal = models[i]
                for _ in range(100):
                    start = time.perf_counter_ns()
                    actor(obs, goal)
                    samples[i].append((time.perf_counter_ns() - start) / 1e6)
    records = []
    for path, (actor, _, _), times in zip(
        args.checkpoints, models, samples, strict=True
    ):
        records.append(
            {
                "checkpoint": str(path),
                "parameters": sum(p.numel() for p in actor.parameters()),
                "samples": len(times),
                "p50_ms": statistics.median(times),
                "p95_ms": statistics.quantiles(times, n=100, method="inclusive")[94],
            }
        )
    print(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
