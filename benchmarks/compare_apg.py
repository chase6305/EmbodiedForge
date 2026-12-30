"""Compare APG and SHAC under a fixed transition budget on the core tasks.

Run from the repository root with the training and selected engine extras.
Training and evaluation seeds are disjoint. Each NumPy test row freezes on
its first termination so faster policies never receive extra test episodes.
"""

import argparse
import json
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from embodiedforge import Config, VectorEnv
from embodiedforge.apg import APGConfig, train_apg
from embodiedforge.backends import physics_gradient
from embodiedforge.training import ActorCritic, load_checkpoint


def evaluate(config, policy):
    success = np.zeros(config.num_envs, dtype=bool)
    returns = np.zeros(config.num_envs)
    with VectorEnv(config) as env:
        obs = env.observe()
        for _ in range(config.max_steps):
            step = env.step(policy.act(obs)[:, 0])
            obs = step.observation
            success |= step.info["success"]
            returns += step.reward
    return {"successes": int(success.sum()), "mean_return": float(returns.mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physics", nargs="+", default=["torch"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--export",
        action="store_true",
        help="export each final actor and repeat the same episodes with ONNX Runtime",
    )
    parser.add_argument(
        "--tasks", nargs="+", choices=["reach", "hold"], default=["reach", "hold"]
    )
    args = parser.parse_args()
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct nonnegative seeds")
    if any(not physics_gradient(Config(physics=p)) for p in args.physics):
        parser.error("Expected a differentiable core backend")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "comparison.jsonl").open("x") as results:
        for task in args.tasks:
            for seed in args.seeds:
                test = Config(
                    task=task, physics="numpy", num_envs=512, seed=761493 + seed
                )
                torch.manual_seed(seed)
                initial = evaluate(
                    test, ActorCritic(proprio_dim=6 if task == "reach" else 4)
                )
                for physics in args.physics:
                    env = Config(
                        task=task, physics=physics, num_envs=32, seed=42 + seed
                    )
                    for alg, horizon in (("apg", 100), ("shac", 64), ("shac", 32)):
                        cfg = APGConfig(
                            algorithm=alg,
                            horizon=horizon,
                            seed=seed,
                            updates=6400 // horizon,
                        )
                        root = args.output / f"{task}-{physics}-{seed}-{alg}-{horizon}"
                        with (
                            root.with_suffix(".log").open("x") as log,
                            redirect_stdout(log),
                        ):
                            train_apg(env, cfg, root)
                        saved = load_checkpoint(root / "checkpoint.pt")
                        row = {
                            "task": task,
                            "physics": physics,
                            "gradient": physics_gradient(env),
                            "learner": asdict(cfg),
                            "batch": env.num_envs,
                            "transitions": cfg.updates * cfg.horizon * env.num_envs,
                            "env_seed": env.seed,
                            "test_seed": test.seed,
                            "test_episodes": test.num_envs,
                            "initial": initial,
                            "final": evaluate(test, saved.policy),
                            "sha256": saved.sha256,
                        }
                        if args.export:
                            from embodiedforge.core_onnx import ActorBundle, export
                            from embodiedforge.rollout import run_episode_batch

                            target = root / "onnx"
                            info = export(root, target)
                            actor = ActorBundle(target)
                            with VectorEnv(test) as evaluator:
                                actor.validate_environment(evaluator.spec)
                                repeat = run_episode_batch(evaluator, actor.policy)
                            row.update(
                                actor_sha256=info["actor_sha256"],
                                max_action_error=info["max_action_error"],
                                onnx={
                                    "successes": int(repeat.success.sum()),
                                    "mean_return": float(repeat.returns.mean()),
                                    "initial_observation_sha256": repeat.initial_observation_sha256,
                                },
                            )
                        line = json.dumps(row, allow_nan=False)
                        print(line, file=results, flush=True)
                        print(line, flush=True)


if __name__ == "__main__":
    main()
