"""Command-line composition root; core runtime never imports this module."""

import argparse
import json
import sys
from contextlib import nullcontext
from dataclasses import asdict, replace
from importlib import import_module
from pathlib import Path

from .logging import auto_configure_debug_logging, get_logger, setup_logging

_WORKFLOWS = {
    "runs": "runtime.records",
    "basketball": "basketball.cli",
    "export": "core_onnx",
    "microduck": "microduck",
    "gmr": "gmr",
    "sonic": "sonic",
    "supermimic": "supermimic",
    "uni-supermimic": "uni_supermimic",
    "morphmimic": "morphmimic",
    "rlinf": "rlinf",
    "weave": "weave",
    "motion": "motion",
    "act": "act",
    "h1-native": "native_h1",
    "live": "go1_live",
    "replay": "robot_replay",
    "recipes": "recipes",
    "h1": "h1",
}
_CORE_COMMANDS = ("plan", "doctor", "rollout", "train", "evaluate", "inspect")


def main(argv=None) -> None:
    """Parse configuration, select a workflow and own its process-level resources."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in _WORKFLOWS:
        module = import_module(f".{_WORKFLOWS[arguments[0]]}", __package__)
        module.main(arguments[1:])
        return
    # Dispatch metadata and SDK workflows before loading the core NumPy runtime.
    from .backends import PHYSICS, RENDER, execution_plan
    from .core import Config

    parser = argparse.ArgumentParser(
        description="EmbodiedForge CPU reference training platform"
    )
    parser.add_argument(
        "command",
        choices=[*_CORE_COMMANDS, *_WORKFLOWS],
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--task", help="Registered task name, e.g. reach or hold")
    parser.add_argument("--physics", choices=sorted(PHYSICS))
    parser.add_argument("--render", choices=sorted(RENDER))
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--algorithm", choices=("ppo", "apg", "shac"))
    parser.add_argument(
        "--horizon", type=int, help="APG/SHAC gradient window in control steps"
    )
    parser.add_argument("--updates", type=int, default=30)
    parser.add_argument(
        "--resume", type=Path, help="train only: core run directory or checkpoint"
    )
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument(
        "--chunk-horizon",
        type=int,
        default=1,
        help="Maximum policy chunk length for rollout/evaluate",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--record-buffer-mib",
        type=int,
        default=256,
        help="Retained recording array budget in MiB; excludes compression scratch",
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--record-format",
        choices=("transitions", "compact"),
        default="transitions",
        help="compact stores T+1 observations once; readers return the same transitions",
    )
    parser.add_argument(
        "--record-workers",
        type=int,
        default=0,
        help="Background episode writers for recording; 0 writes synchronously",
    )
    parser.add_argument("--dataset", type=Path)
    parser.add_argument(
        "--graphics",
        choices=("egl",),
        help="doctor only: render a test frame and report the actual EGL device",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    parser.add_argument(
        "--log-json", action="store_true", help="Structured logs on stderr"
    )
    args = parser.parse_args(arguments)
    if args.command in _WORKFLOWS:
        parser.error(
            f"{args.command} must be the first argument; "
            f"use 'embodiedforge {args.command} --help'"
        )
    if args.graphics and args.command != "doctor":
        parser.error("--graphics is only supported by doctor")
    if args.resume and args.command != "train":
        parser.error("--resume is only supported by train")
    if args.record_workers < 0:
        parser.error("--record-workers must be nonnegative")
    if args.record_workers and (
        args.command not in ("rollout", "evaluate") or args.output is None
    ):
        parser.error("--record-workers requires rollout/evaluate with --output")
    auto_configure_debug_logging()
    if args.log_level is not None or args.log_json:
        setup_logging(args.log_level or "INFO", with_json_format=args.log_json)
    logger = get_logger(__name__)
    if args.command in ("rollout", "evaluate"):
        if args.steps <= 0 or args.chunk_horizon <= 0:
            parser.error("--steps and --chunk-horizon must be positive")
        if args.record_buffer_mib <= 0:
            parser.error("--record-buffer-mib must be positive")
    if args.command != "train" and (args.algorithm or args.horizon is not None):
        parser.error("--algorithm and --horizon require train")
    analytic = args.algorithm in ("apg", "shac")
    if args.horizon is not None and not analytic:
        parser.error("--horizon requires --algorithm apg or shac")
    checkpoint = None
    resume = None
    if args.command == "evaluate":
        if args.checkpoint is None:
            parser.error("evaluate requires --checkpoint")
        if args.checkpoint.is_dir():
            from .core_onnx import ActorBundle

            checkpoint = ActorBundle(args.checkpoint)
        else:
            from .training import load_checkpoint

            checkpoint = load_checkpoint(args.checkpoint)
    elif args.command == "train" and args.resume is not None:
        if analytic:
            from .apg import load_apg_checkpoint

            resume = load_apg_checkpoint(args.resume, args.algorithm)
        else:
            from .training import load_training_checkpoint

            resume = load_training_checkpoint(args.resume)
    if args.config:
        config = Config.load(args.config)
    elif checkpoint:
        config = checkpoint.env_config
    elif resume:
        config = resume.bundle.env_config
    else:
        config = Config()
    overrides = {
        key: getattr(args, key)
        for key in ("task", "physics", "render", "num_envs")
        if getattr(args, key) is not None
    }
    if args.render == "null":
        overrides["channels"] = ()
    elif args.render == "raster" and not config.channels:
        overrides["channels"] = ("rgb", "depth", "instance_id")
    config = replace(config, **overrides)
    logger.info(
        "Starting %s: task=%s physics=%s render=%s",
        args.command,
        config.task,
        config.physics,
        config.render,
    )
    if args.command == "doctor":
        from .diagnostics import installation_report

        report = installation_report(config)
        if args.graphics:
            from .graphics import egl_render_report

            report["graphics"] = egl_render_report()
            report["check_scope"] = "installation_metadata_and_egl_framebuffer"
        print(json.dumps(report, indent=2))
        valid = report["metadata_ok"] and report.get("graphics", {}).get("ok", True)
        raise SystemExit(0 if valid else 1)
    if args.command == "plan":
        print(json.dumps(execution_plan(config), indent=2))
        return
    if args.command == "inspect":
        if args.dataset is None:
            parser.error("inspect requires --dataset")
        from .data import read_episodes

        lengths = [len(e["action"]) for e in read_episodes(args.dataset)]
        print(json.dumps({"episodes": len(lengths), "transitions": sum(lengths)}))
        return
    if args.command == "train":
        if args.output is None:
            parser.error("train requires a new --output directory")
        import torch

        from .training import PPOConfig, train_ppo

        torch.set_num_threads(1)
        if analytic:
            from .apg import APGConfig, train_apg

            base = (
                resume.config
                if resume
                else APGConfig(
                    algorithm=args.algorithm,
                    horizon=min(64, config.max_steps)
                    if args.algorithm == "shac"
                    else config.max_steps,
                )
            )
            train_apg(
                config,
                replace(
                    base,
                    updates=args.updates,
                    horizon=base.horizon if args.horizon is None else args.horizon,
                ),
                args.output,
                resume=resume,
                checkpoint_interval=args.checkpoint_interval,
            )
            return
        ppo_config = (
            replace(resume.ppo_config, updates=args.updates)
            if resume
            else PPOConfig(updates=args.updates)
        )
        train_ppo(
            config,
            ppo_config,
            args.output,
            resume=resume,
            checkpoint_interval=args.checkpoint_interval,
        )
        return
    # Only rollout/evaluate compose simulation and recording. Metadata commands
    # and training select their own dependencies above.
    from .data import EpisodeRecorder
    from .env import VectorEnv
    from .rollout import DemonstrationPolicy, run_rollout

    policy = checkpoint.policy if checkpoint else None
    with VectorEnv(config) as env:
        if checkpoint:
            checkpoint.validate_environment(env.spec)
        if policy is None and not callable(getattr(env.task, "expert_action", None)):
            raise ValueError(
                "rollout requires a task-provided expert_action demonstrator"
            )
        if policy is None:
            policy = DemonstrationPolicy(env.task.expert_action)
        recorder = (
            EpisodeRecorder(
                args.output,
                env,
                max_buffer_bytes=args.record_buffer_mib * 1024 * 1024,
                episode_format=args.record_format,
                write_workers=args.record_workers,
            )
            if args.output
            else nullcontext()
        )
        with recorder as writer:
            summary = run_rollout(
                env,
                policy,
                steps=args.steps,
                chunk_horizon=args.chunk_horizon,
                writer=writer,
            )
    print(json.dumps(asdict(summary)))
