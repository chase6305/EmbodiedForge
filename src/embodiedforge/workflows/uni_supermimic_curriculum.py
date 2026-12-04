"""G1 training command for rotating coverage mixed with failure-prioritized exams."""

import torch


def configure_curriculum(cfg, clips, *, smoke):
    envs = cfg.algo.num_envs
    if envs < 2:
        raise ValueError(
            "coverage-frontier needs at least one exam and one practice environment"
        )
    rows = min(max(1, envs // 8), (clips + 1) // 2)
    cfg.env.commands.motion._target_ = (
        "embodiedforge.workflows.uni_supermimic_command.CoverageCommandCfg"
    )
    cfg.algo.merge_with(
        {
            # Activating exams changes the actor used by a subset of rows.
            # Keep collection eager across that transition on the pinned CUDA SDK.
            "collect_graph": False,
            "exam_frac": rows / envs,
            "exam_margin": True,
            "exam_start_iter": 1 if smoke else 500,
            "exam_clip_window": 1 if smoke else 125,
            "exam_share_ramp": 0.25,
            "exam_ramp_iters": 2 if smoke else 1000,
            "frontier_frac": 0.5,
        }
    )


def select_exam_clips(failure_rate, rows, refresh):
    """Keep a rotating slice of distinct clip IDs, then fill by observed difficulty."""
    clips = failure_rate.numel()
    if not 0 < rows <= clips:
        raise ValueError("Exam rows must fit the motion library")
    if rows == 1:
        # Alternate systematic coverage with the hardest clip when only one row fits.
        if refresh % 2:
            return failure_rate.argmax().reshape(1)
        return torch.tensor([(refresh // 2) % clips], device=failure_rate.device)
    coverage = max(1, rows // 3)
    rotation = (
        torch.arange(coverage, device=failure_rate.device) + refresh * coverage
    ) % clips
    remaining = failure_rate.index_fill(0, rotation, -torch.inf)
    hard = torch.argsort(remaining, descending=True, stable=True)[: rows - coverage]
    return torch.cat((rotation, hard))
