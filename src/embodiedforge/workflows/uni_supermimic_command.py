"""UniLab command binding for the coverage-frontier curriculum."""

from unisupermimic_g1.tasks.g1_super_mimic.manager_terms import (
    SuperMimicCommand,
    SuperMimicCommandCfg,
)

from .uni_supermimic_curriculum import select_exam_clips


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
