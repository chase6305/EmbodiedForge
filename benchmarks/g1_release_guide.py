"""Linearize the unrounded launch network to propose finite APG updates.

A microradian-quantized ONNX policy is locally constant almost everywhere.
For a step that spans several encoder codes, the original continuous
checkpoint gives a useful *search direction*. Use it only in the local
least squares model, never in scoring, backtracking, or native gradient
checks. The actual release always runs the quantized ONNX network.
"""

from threading import Lock

import mujoco as mj
import numpy as np
from g1_rise_exchange import CONTINUATION

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.motion import CUP_END


def means_jacobian(states, prefix, factor):
    """Differentiate the last five 16-sample means, with the original delay."""
    start = grip.EARLY_WINDOWS * grip.SAMPLES
    end = grip.WINDOWS * grip.SAMPLES
    if (
        factor not in (1, 2, 4)
        or not start <= prefix < end
        or len(states) < (end - prefix) * factor + 1
    ):
        raise ValueError("Expected the full delayed release trace")
    n = states.shape[-1]
    tail = np.zeros((end - start, grip.CHANNELS, n))
    tail[prefix - start :] = states[factor::factor, 7:36][: end - prefix, grip.JOINTS]
    return tail.reshape(-1, grip.SAMPLES, grip.CHANNELS, n).mean(1).reshape(-1, n)


class LaunchGuide:
    """Linearize at the current measured readout, only when proposing a step."""

    def __init__(self, initial, manifest, *, horizon=CONTINUATION):
        import torch

        from embodiedforge.basketball.policy import read_checkpoint

        torch.set_num_threads(1)
        model = mj.MjModel.from_xml_path(str(initial / "deploy/court.xml"))
        actor, _ = read_checkpoint(model, initial / "train")
        if actor.source_sha256 != manifest["checkpoint_sha256"]:
            raise ValueError("Different continuous launch checkpoint")
        if type(horizon) is not int or not 1 <= horizon <= CUP_END - grip.START:
            raise ValueError("Invalid launch horizon")
        self.horizon = horizon
        self.actor = actor.eval().requires_grad_(False).double()
        # Match the origin baked into the exported network.
        origin = self.actor.center
        origin.copy_((origin / grip.RESOLUTION_RAD).round() * grip.RESOLUTION_RAD)
        self.max_command_error = 0.0
        self.checks = []
        self.linearizations = 0
        # Worker threads share the smooth actor. Forward AD uses a shared
        # dual level. Keep it local to one worker at a time.
        self._lock = Lock()

    def jacobian(self, target, angles, command, factor):
        with self._lock:
            result = self._local(target, angles, command, factor)
            self.linearizations += 1
            return result

    def _local(self, target, angles, before, factor):
        import torch

        base = torch.as_tensor(
            np.r_[target, angles[: grip.EARLY_WIDTH]], dtype=torch.double
        )
        late = torch.as_tensor(angles[grip.EARLY_WIDTH :], dtype=torch.double)

        def launch(x):
            return self.actor(torch.cat((base, x))[None])[0, : self.horizon]

        with torch.no_grad():
            command = launch(late).numpy()
            if len(command) != self.horizon:
                raise ValueError("Incomplete continuous launch")
            np.testing.assert_allclose(command, before, atol=3e-5, rtol=1e-6)
            self.max_command_error = max(
                self.max_command_error, float(np.abs(command - before).max())
            )
            jac = torch.func.jacfwd(launch)(late).numpy()
            if not np.isfinite(jac).all():
                raise ArithmeticError("Non-finite release guide")
            if not any(sample["substeps"] == factor for sample in self.checks):
                direction = np.random.default_rng(81111).normal(size=len(late))
                direction /= np.linalg.norm(direction)
                reference = jac @ direction
                h = 2e-7
                delta = torch.from_numpy(h * direction)
                diff = (launch(late + delta) - launch(late - delta)).numpy() / (2 * h)
                error = float(
                    np.linalg.norm(reference - diff) / max(1.0, np.linalg.norm(diff))
                )
                if not np.isfinite(error) or error > 2e-4:
                    raise ArithmeticError(
                        f"Continuous launch derivative mismatch {error:.5g}"
                    )
                self.checks.append(dict(substeps=factor, step=h, relative_error=error))
            return np.ascontiguousarray(jac)

    def report(self):
        return dict(
            teacher_checkpoint_sha256=self.actor.source_sha256,
            checks=sorted(self.checks, key=lambda item: item["substeps"]),
            linearizations=self.linearizations,
            max_command_error_rad=self.max_command_error,
        )
