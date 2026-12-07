"""Worker invoked with the pinned Uni-SuperMimic interpreter and checkout as cwd."""

import json
import sys
import time
from collections import deque
from pathlib import Path


def checkpoint_config(checkpoint, robot_hash):
    snapshot = json.loads((Path(checkpoint).parent / "run_config.json").read_text())
    expected = snapshot["run"].get("robot_xml_sha256")
    if expected is not None and expected != robot_hash:
        raise ValueError(
            "The local G1 model differs from the checkpoint's recorded MJCF"
        )
    return snapshot


def training_config(options):
    import unisupermimic_g1
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    if options["resume"]:
        snapshot = checkpoint_config(options["resume"], options["robot_xml_sha256"])
        cfg = OmegaConf.create(snapshot["config"])
        if (
            options.get("practice_from_eval")
            or options.get("practice_fraction") is not None
        ):
            from embodiedforge.workflows.uni_supermimic_practice import (
                configure_failure_practice,
            )

            configure_failure_practice(cfg, snapshot, options)
    else:
        config_dir = Path(unisupermimic_g1.__file__).parent / "conf/supermimic"
        smoke = options["profile"] == "smoke"
        backend = options["backend"] or ("mujoco" if smoke else "mjwarp")
        with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
            cfg = compose(
                config_name="config", overrides=[f"task=g1_super_mimic/{backend}"]
            )
        if smoke:
            cfg.algo.merge_with(
                {
                    "num_envs": 8,
                    "iterations": 4,
                    "buffer_steps": 64,
                    "wm_hidden": [64, 64],
                    "policy_hidden": [64, 64],
                    "critic_hidden": [32, 32],
                    "horizon": 3,
                    "wm_batch": 16,
                    "pi_batch": 16,
                    "wm_batches": 1,
                    "critic_epochs": 1,
                    "critic_minibatches": 1,
                    "amp": "none",
                    "compile": False,
                    "wm_graph": False,
                    "policy_graph": False,
                    "collect_graph": False,
                    "optimizer_graph": False,
                    "critic_update": "eager",
                    "log_every": 1,
                    "ckpt_every": 2,
                }
            )
            cfg.env.commands.motion.compile = False
        if options["num_envs"] is not None:
            cfg.algo.num_envs = options["num_envs"]
        if options["seed"] is not None:
            cfg.algo.seed = options["seed"]
        # UniLab seeds its independent environment generator from OS entropy when unset.
        cfg.env.seed = cfg.algo.seed
        if options["library"]:
            path = Path(options["library"])
            if path.suffix != ".pt" or not path.is_file():
                raise ValueError(
                    f"Expected an existing compact .pt motion library: {path}"
                )
            cfg.env.commands.motion.motion_files = [options["library"]]
        if options.get("lr_decay_iters") is not None:
            cfg.algo.lr_decay_iters = options["lr_decay_iters"]
        if options["actor"] == "mlp-compact":
            # Both halves of the upstream goal-conditioned MLP use these widths.
            cfg.algo.policy_hidden = [32, 32] if smoke else [1024, 512, 256, 128]
        elif options["actor"] == "joint":
            # Keep the same motions, optimizer and learning rate as the MLP control.
            # The upstream joint_attention Hydra recipe also changes the dataset and LR.
            for key, value in {
                "policy_type": "joint",
                "joint_dim": 32 if smoke else 192,
                "joint_heads": 4,
                "joint_ff_dim": 64 if smoke else 384,
            }.items():
                OmegaConf.update(cfg.algo, key, value, force_add=True)
        if options["curriculum"] in ("coverage-frontier", "exam-rewind"):
            from unisupermimic_g1.scripts.train_supermimic import _motion_count

            from embodiedforge.workflows.uni_supermimic_curriculum import (
                configure_curriculum,
            )

            configure_curriculum(
                cfg, _motion_count(cfg), options["curriculum"], smoke=smoke
            )
    if options["hours"] and options["iterations"] is None:
        # The clock is the requested stop condition, including on resume.
        cfg.algo.iterations = sys.maxsize
    elif options["iterations"] is not None:
        cfg.algo.iterations = options["iterations"]
    elif cfg.algo.iterations == sys.maxsize:
        raise ValueError("Set --hours or --iterations when resuming a time-only run")
    if options["checkpoint_every"] is not None:
        cfg.algo.ckpt_every = options["checkpoint_every"]
    elif options["hours"]:
        cfg.algo.ckpt_every = min(250, cfg.algo.ckpt_every)
    cfg.training.log_dir = options["output"]
    return cfg


def train(options):
    import torch
    from unilab.base.config_adapter import create_env
    from unilab.base.process_device import configure_backend_process_device
    from unilab.training import ensure_registries
    from unilab.training.experiment import write_run_config_snapshot
    from unilab.training.seed import apply_configured_training_seed
    from unilab.training.tensor_runtime import resolve_recorded_collector_tensor_device
    from unilab.utils.device import get_default_device
    from unisupermimic import SuperMimicLearner, SuperMimicLogger
    from unisupermimic_g1.scripts.train_supermimic import (
        build_env_override,
        build_learner_config,
        build_run_config,
    )
    from unisupermimic_g1.sim2sim import extract_contract_snapshot

    cfg = training_config(options)
    output = Path(options["output"])
    ensure_registries()
    seed = apply_configured_training_seed(cfg, torch_runtime=True, cuda=True)
    backend = cfg.training.sim_backend
    device = get_default_device()
    device = configure_backend_process_device(backend, device) or device
    override = build_env_override(cfg, learner_device=str(device))
    config, run = build_learner_config(cfg), build_run_config(cfg)
    if config.gamma != cfg.env.commands.motion.gamma:
        raise ValueError("The learner and motion command must use the same gamma")
    write_run_config_snapshot(
        output,
        run_metadata={
            "algo": "supermimic",
            "robot_xml_sha256": options["robot_xml_sha256"],
            "task": cfg.training.task_name,
            "sim_backend": backend,
            "device": str(device),
            "seed": seed.to_dict(),
            "collector_tensor_device": resolve_recorded_collector_tensor_device(
                backend, override
            ),
        },
        full_cfg=cfg,
        contract_snapshot=extract_contract_snapshot(cfg),
    )

    keep = options["keep_checkpoints"] or (3 if options["hours"] else None)
    numbered = deque()

    class BudgetReached(Exception):
        pass

    class Logger(SuperMimicLogger):
        def on_checkpoint(self, path):
            super().on_checkpoint(path)
            if keep is not None:
                numbered.append(path)
                if len(numbered) > keep:
                    numbered.popleft().unlink()
            if (
                deadline is not None
                and time.monotonic() >= deadline
                and learner.iteration < run.iterations
            ):
                raise BudgetReached

    env = create_env(cfg, num_envs=cfg.algo.num_envs, env_cfg_override=override)
    try:
        torch.backends.cuda.matmul.allow_tf32 = config.amp == "none"
        torch.backends.cudnn.allow_tf32 = True
        learner = SuperMimicLearner(
            env, config, output, device=str(device), seed=cfg.algo.seed
        )
        try:
            if options["resume"]:
                learner.load(options["resume"])
            start = learner.iteration
            if start >= run.iterations:
                raise ValueError(
                    f"Iteration target must exceed checkpoint iteration {start}"
                )
            sink = Logger(
                env_name=type(env).__name__,
                backend=backend,
                num_envs=env.num_envs,
                log_dir=output,
                tensorboard=False,
            )
            deadline = (
                None
                if options["hours"] is None
                else time.monotonic() + options["hours"] * 3600
            )
            try:
                learner.train(run=run, sink=sink)
                reason = "iterations"
            except BudgetReached:
                reason = "hours"
            return {
                "stop_reason": reason,
                "start_iteration": start,
                "iteration": learner.iteration,
                "sim_steps": learner.sim_steps,
                "device": str(device),
                "checkpoint": "last.pt",
            }
        finally:
            learner.close()
    finally:
        try:
            env.close()
        finally:
            env.backend.close()


def evaluate_checkpoint(options):
    import torch
    from unisupermimic_g1.sim2sim import policy_load_dim_guard
    from unisupermimic_g1.tasks.g1_super_mimic.evaluate import (
        deployed_policy_state,
        evaluate,
        make_eval_env,
    )

    from embodiedforge.workflows.uni_supermimic_comparison import (
        evaluation_protocol,
        tracking_progress,
    )
    from embodiedforge.workflows.uni_supermimic_policy import (
        actor_state_sha256,
        evaluation_directory,
        load_checkpoint,
    )

    checkpoint = Path(options["checkpoint"])
    config = checkpoint_config(checkpoint, options["robot_xml_sha256"])
    backend = options["backend"] or config["run"]["sim_backend"]
    directory = evaluation_directory(
        checkpoint, config, options.get("library"), Path(options["output"])
    )
    eval_seed = options.get("seed", 0)
    torch.manual_seed(eval_seed)
    env = make_eval_env(directory, backend=backend, num_envs=options["num_envs"])
    try:
        # Evaluation disables startup domain randomization. Explicitly seed the
        # environment generator before the first rollout reset as well.
        env.seed(eval_seed)
        motion = env.command_manager.get_term("motion")
        protocol = evaluation_protocol(
            config, motion.cfg.motion_files, backend, options["robot_xml_sha256"]
        ) | {"eval_seed": eval_seed, "num_envs": env.num_envs}
        state = load_checkpoint(checkpoint)
        actor_digest = actor_state_sha256(deployed_policy_state(state))
        with policy_load_dim_guard(
            env_obs_dim=env.supermimic_mdp.obs_dim,
            env_action_dim=env.action_manager.total_action_dim,
            algo_name="supermimic",
        ):
            if options.get("failure_details") or options.get("failure_history"):
                from unisupermimic.contracts import TRANSITION_KEY

                from embodiedforge.workflows.uni_supermimic_diagnostics import (
                    FailureRecorder,
                )

                recorder = FailureRecorder(
                    env, TRANSITION_KEY, history=options.get("failure_history")
                )
                evaluated = evaluate(recorder, state)
                evaluated["failure_details"] = recorder.result()
            else:
                evaluated = evaluate(env, state)
            reference_steps = dict(
                zip(
                    motion.motion.names,
                    (motion.motion.clip_len - 1).tolist(),
                    strict=True,
                )
            )
            return evaluated | {
                "backend": backend,
                "evaluation_protocol": protocol,
                "num_envs": env.num_envs,
                "iteration": state["iteration"],
                "actor_state_sha256": actor_digest,
                "reference_steps": reference_steps,
                "tracking": tracking_progress(evaluated["per_clip"], reference_steps),
            }
    finally:
        with torch.inference_mode():
            try:
                env.close()
            finally:
                env.backend.close()


def main(config):
    import torch
    import unisupermimic
    import unisupermimic_g1

    options = json.loads(config.read_text())
    root = Path(options["root"])
    for module, directory in (
        (unisupermimic, root / "src"),
        (unisupermimic_g1, root / "tasks/g1_super_mimic/src"),
    ):
        if not Path(module.__file__).resolve().is_relative_to(directory):
            raise ValueError(
                f"Install {module.__name__} editable from {root} with uv sync --locked"
            )
    output = Path(options["output"])
    sys.path.insert(0, str(output / "python"))
    from embodiedforge.runtime.artifacts import write_json

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if options["action"] == "pack":
        from unisupermimic_g1.tasks.g1_super_mimic.robot import G1_JOINT_NAMES

        from embodiedforge.workflows.uni_supermimic_pack import pack_library

        result = pack_library(
            Path(options["motions"]),
            output,
            G1_JOINT_NAMES,
            recovery_windows=options.get("recovery_windows", False),
            mirror=options.get("mirror", False),
            include=options.get("include", ()),
            exclude=options.get("exclude", ()),
        )
    elif options["action"] == "train":
        result = train(options)
    elif options["action"] == "export":
        from embodiedforge.workflows.uni_supermimic_policy import export_policy

        checkpoint = Path(options["checkpoint"])
        result = export_policy(
            checkpoint,
            checkpoint_config(checkpoint, options["robot_xml_sha256"]),
            output,
            average_from=options.get("average_from"),
        )
    else:
        result = evaluate_checkpoint(options)
    write_json(output / "result.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
