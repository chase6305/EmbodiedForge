"""UniLab command binding for the coverage-frontier curriculum."""

import torch
from unisupermimic_g1.tasks.g1_super_mimic.manager_terms import (
    SuperMimicCommand,
    SuperMimicCommandCfg,
    sample_frontier_frames,
)

from .uni_supermimic_curriculum import (
    rewind_window_end,
    select_exam_clips,
    update_exam_failures,
)


class CoverageCommand(SuperMimicCommand):
    """Update assignments at refresh boundaries while preserving CUDA graph storage."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._coverage_refresh = 0

    def _write_exam_clip_table(self, num_rows):
        selected = select_exam_clips(
            self._clip_fail_ema, num_rows, self._coverage_refresh
        )
        self._coverage_refresh += 1
        self._exam_clip_table[-num_rows:].copy_(selected)
        return self._clip_fail_ema[selected].mean()


class CoverageCommandCfg(SuperMimicCommandCfg):
    def build(self, env):
        return CoverageCommand(self, env)


class RewindCommand(CoverageCommand):
    """Rehearse the lead-in to a failure observed during a full-clip exam."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._exam_failures = torch.full_like(self._clip_fail_frame, -1)

    def _update_command(self):
        super()._update_command()
        if self._exam_margin and not self.eval_mode:
            update_exam_failures(
                self._exam_failures,
                self.motion.clip_id[self.f],
                self.f,
                self._env.reset_buf & self.exam_mask,
                self._env.termination_manager.terminated,
                self.motion.clip_id.numel(),
            )

    def _frontier_override(self, frames, bins, exam_selected):
        # Preserve the upstream RNG draw order for the mask, clip and start frame.
        shape = (frames.shape[0],)
        draw = self._rng.random(shape)
        end = rewind_window_end(
            self._exam_failures, self.motion.clip_start, self.motion.clip_end
        )
        # 89 eligible starts from 100 to 12 frames before failure (50 Hz).
        rewind = sample_frontier_frames(
            self._exam_failures,
            self.motion.clip_start,
            end,
            89,
            self._rng.random(shape),
            self._rng.random(shape),
        )
        selected = (
            (draw < self._frontier_frac)
            & ~exam_selected
            & (self._exam_failures >= 0).any()
        )
        return torch.where(selected, rewind, frames), torch.where(
            selected, self.motion.frame_bin[rewind], bins
        )


class RewindCommandCfg(SuperMimicCommandCfg):
    def build(self, env):
        return RewindCommand(self, env)
