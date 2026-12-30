"""Predict and redistribute arm effort before the last two commands.

Training labels are unclamped PD demands from native rollouts. At runtime
only the two ONNX graphs remain. They receive measured angles, estimates
and previously issued requests, never simulated torque or drive settings.
"""

import numpy as np
import torch
from torch import nn

from .steering import END, GUARDED, LOAD_INPUT, TRACK_WIDTHS
from .tracking_graph import _past, _placement, factors

ARM_START = 15
ARMS = 29 - ARM_START
# The first correction may continue under the final one. A short decaying
# tail compensates the rebound of the position drives without a hard stop.
TAIL = (1.0, 0.20, 0.18, 0.16, 0.13, 0.08, 0.042, 0.018)


def effort_steps(stage):
    if stage in (0, 2):
        return GUARDED.steps[stage + 1] - GUARDED.steps[stage]
    if stage == 3:
        return END - GUARDED.steps[3] - len(TAIL) + 1
    raise ValueError("Effort prediction is defined at ticks 130, 166 and 178")


def effort_inputs(history, request, stage):
    """Express the known arm plan and the received response in one row."""
    d, s, g = _placement(history)
    terms = [
        torch.ones_like(d),
        d,
        s,
        g,
        d * g,
        s * g,
        d * s,
        g * g,
        d * d,
        s * s,
        g * g * g,
        d * d * g,
        d * d * d,
        history[:, LOAD_INPUT : TRACK_WIDTHS[0]],
    ]
    for i in range(stage):
        terms.append(factors(history, _past(history, i), i))
    terms.extend((factors(history, request, stage), history))
    return torch.cat(terms, 1)


class EffortGuard(nn.Module):
    """A soft, per-joint correction in radians for a queued arm trajectory.

    This reduces predicted overloads. The separate hard range checks on
    targets and the physical torque limits are still needed.
    """

    def __init__(self, stage, weights, effort_per_gain):
        super().__init__()
        self.stage = stage
        self.count = effort_steps(stage)
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float64))
        scale = np.asarray(effort_per_gain, dtype=np.float64)[ARM_START:]
        self.register_buffer("scale", torch.from_numpy(scale.copy()))
        length = END - GUARDED.steps[stage]
        kernel = np.zeros((length, self.count))
        for i in range(self.count):
            kernel[i : i + len(TAIL), i] = TAIL
        self.register_buffer("kernel", torch.from_numpy(kernel))
        # Predicted demand fractions for a conservative drive. Gate each
        # joint independently so a wrist peak cannot disturb the guide arm.
        bound, gain, low, high = {
            0: (0.906, 0.99, 0.936, 0.960),
            2: (0.883, 1.04, 0.905, 0.940),
            3: (0.865, 1.02, 0.880, 0.935),
        }[stage]
        # Keep non-binary thresholds in double precision through ONNX export.
        for name, value in (
            ("bound", bound),
            ("gain", gain),
            ("low", low),
            ("high", high),
        ):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float64))

    def correction(self, history, request):
        values = effort_inputs(history, request, self.stage)
        predicted = (values @ self.weights).reshape(-1, self.count, ARMS)
        peak = predicted.abs().amax(1, keepdim=True)
        blend = ((peak - self.low) / (self.high - self.low)).clamp(0, 1)
        excess = predicted.clamp(-self.bound, self.bound) - predicted
        delta = self.kernel @ (excess * blend * self.scale * self.gain)
        return torch.nn.functional.pad(delta, (ARM_START, 0))

    def forward(self, values):
        return (self.correction(values[:, :-2], values[:, -2:]),)


class GuardedCorrection(nn.Module):
    """Combine the last APG update and its calibrated guard in one ONNX call."""

    def __init__(self, policy, guard):
        super().__init__()
        self.policy = policy
        self.guard = guard

    def forward(self, history):
        adjustment, request = self.policy(history)
        return adjustment + self.guard.correction(history, request), request
