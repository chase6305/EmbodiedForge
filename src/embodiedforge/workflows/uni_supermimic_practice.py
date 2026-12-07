"""Prepare training-only restart windows from a matched full-clip evaluation."""

from pathlib import Path

from .uni_supermimic_comparison import (
    evaluation_protocol,
    read_evaluation,
    tracking_progress,
)
from .uni_supermimic_policy import actor_state_sha256, load_checkpoint


def configure_failure_practice(cfg, snapshot, options):
    from omegaconf import OmegaConf
    from unisupermimic_g1.tasks.g1_super_mimic.evaluate import deployed_policy_state

    motion = cfg.env.commands.motion
    fraction = options.get("practice_fraction")
    if not options.get("practice_from_eval"):
        if "failure_frames" in motion:
            motion.practice_fraction = fraction
        elif fraction:
            raise ValueError(
                "Provide --practice-from-eval to establish the first failure windows"
            )
        return
    if cfg.algo.exam_frac:
        raise ValueError("Failure practice requires a training run without exam worlds")
    revision, result = read_evaluation(Path(options["practice_from_eval"]))
    protocol = evaluation_protocol(
        snapshot,
        cfg.env.commands.motion.motion_files,
        cfg.training.sim_backend,
        options["robot_xml_sha256"],
    )
    if revision != options["sdk_revision"]:
        raise ValueError(
            "Failure practice needs an evaluation from the same SDK revision"
        )
    state = load_checkpoint(Path(options["resume"]))
    failures = matched_failure_frames(
        result,
        protocol,
        actor_state_sha256(deployed_policy_state(state)),
        state["iteration"],
    )
    motion._target_ = (
        "embodiedforge.workflows.uni_supermimic_command.FailurePracticeCommandCfg"
    )
    OmegaConf.update(motion, "failure_frames", failures, merge=False, force_add=True)
    OmegaConf.update(
        motion,
        "practice_fraction",
        0.125 if fraction is None else fraction,
        force_add=True,
    )


def matched_failure_frames(result, training_protocol, actor_digest, iteration):
    # A CPU evaluation of a CUDA-trained policy can supply stop frames in the
    # identical reference motion. The backend affects which failures are observed.
    for field in ("motions_sha256", "task_sha256", "robot_xml_sha256"):
        if result["evaluation_protocol"].get(field) != training_protocol[field]:
            raise ValueError(
                f"Failure practice evaluation differs from training in {field}"
            )
    if (
        actor_digest != result.get("actor_state_sha256")
        or iteration != result["iteration"]
    ):
        raise ValueError(
            "Failure practice needs an evaluation of the resumed actor and iteration"
        )
    clips = result["per_clip"]
    tracking_progress(clips, result["reference_steps"])
    failures = {
        name: data["steps"] for name, data in sorted(clips.items()) if data["failed"]
    }
    if not failures or any(
        type(step) is not int or step < 1 for step in failures.values()
    ):
        raise ValueError(
            "Expected at least one failed clip with a positive integer stop frame"
        )
    return failures


def practice_bounds(failure_frames, names, starts, ends):
    """Inclusive start bounds 12–100 frames before the stop, clipped at clip start."""
    import torch

    indices = {name: index for index, name in enumerate(names)}
    if not failure_frames or not failure_frames.keys() <= indices.keys():
        raise ValueError("Failure frames must belong to the training library")
    ids = [indices[name] for name in failure_frames]
    start = starts[ids]
    stop = start + torch.tensor(list(failure_frames.values()), device=start.device)
    if not ((stop > start) & (stop <= ends[ids])).all().item():
        raise ValueError("Failure frame outside its training clip")
    return torch.maximum(start, stop - 100), torch.maximum(start, stop - 12)
