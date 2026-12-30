"""Multi-finger G1 shot on the fixed rubber hands.

Learn a smooth change of waist and arm targets, then a residual driven by
the measured ball position. Every shot shares the same coefficients. No
shot names, court positions or future release measurements enter the actor.
"""

import numpy as np
import torch
from torch import nn

from .lead_in import prefix
from .motion import CUP_END, CUP_START, reference
from .overhead import Stage
from .scene import EFFORT

_NODES = 9
_FIRST = 213
_END = 290
_UPPER = 12  # legs retain the reference trajectory


def _pulses(first, start):
    """Overlapping normalized pulses with a smooth ramp at both boundaries."""
    t = (np.arange(first, _END) + 0.5 - first) / (_END - first)
    centers = np.linspace(1 / (_NODES + 1), 1 - 1 / (_NODES + 1), _NODES)
    width = 0.78 / (_NODES + 1)
    y = np.exp(-0.5 * ((t[:, None] - centers) / width) ** 2)
    ramp = np.clip((_NODES + 0.5) * np.minimum(t, 1 - t), 0, 1)
    y = y / y.sum(1, keepdims=True) * np.sin(0.5 * np.pi * ramp)[:, None] ** 2
    return np.pad(y, ((first - start, CUP_END - _END), (0, 0)))


class PulsePolicy(nn.Module):
    """Shared smooth waist and arm target parameterization for rigid hands."""

    extension = reserve = source_sha256 = None

    def __init__(self, model, start, first):
        super().__init__()
        _, base = reference(model)
        _, center = prefix(model, np.zeros((1, 3)))
        self.register_buffer("center", center)
        self.register_buffer("base", torch.tensor(base[start:CUP_END]))
        self.register_buffer("pulses", torch.tensor(_pulses(first, start)))
        # Express pulses in radians at a fraction of the blocked motor load.
        arm = np.sqrt(0.145 * EFFORT / model.actuator_gainprm[:, 0])
        arm[:22] *= 0.3
        self.register_buffer("scale", torch.tensor(arm[_UPPER:]))
        width = _NODES * (model.nu - _UPPER)
        self.direction = nn.Parameter(torch.zeros(9, width, dtype=torch.float64))

    def weights(self, d, y):
        d2 = d * d
        aim = torch.cat(
            (
                d,
                d2,
                d2 * d,
                d2 * d2,
                d2 * d2 * d,
                torch.ones_like(d) * 0.24,
                y,
                y * d,
                y * d2,
            ),
            dim=1,
        )
        return aim @ self.direction

    def commands(self, weights):
        delta = (
            self.pulses @ weights.reshape(len(weights), self.pulses.shape[1], -1)
        ) * self.scale
        legs = self.base[None, :, :_UPPER].expand(len(weights), -1, -1)
        return torch.cat((legs, self.base[:, _UPPER:] + delta), dim=2)

    @torch.no_grad()
    def act(self, observation):
        return self(torch.as_tensor(observation, dtype=self.base.dtype)[None])[
            0
        ].numpy()


class CuppedPolicy(PulsePolicy):
    form = "cupped"

    def __init__(self, model):
        super().__init__(model, CUP_START, _FIRST)
        self.register_buffer(
            "units", torch.tensor([[0.00065, 0.0018]], dtype=torch.float64)
        )
        self.feedback = nn.Parameter(
            torch.zeros(8, self.direction.shape[1], dtype=torch.float64)
        )

    def forward(self, observation):
        d = ((observation[:, :1] - 2.6) / 0.6).clamp(-1.0, 1.0)
        y = (observation[:, 1:2] / 0.35).clamp(-0.24, 0.24)
        d2 = d * d
        g = ((observation[:, 2:] - self.center) / self.units).clamp(-1.7, 1.7)
        a, b = g[:, :1], g[:, 1:]
        # Zero adjustment at the calibrated hold, even after feedback training.
        grip = torch.cat((g, d * g, 0.5 * d2 * g, 0.55 * a * b, 0.55 * b * b), dim=1)
        return self.commands(self.weights(d, y) + grip @ self.feedback)


def stages(schedule):
    if schedule.aim:
        x = np.linspace(2.0, 3.2, 9)
        rows = [(r, 0.0, 0.0) for r in x]
        rows += [(r, y, 0.0) for y in (0.075, -0.075) for r in x[::2]]
        yield (
            Stage(
                "cupped-aim",
                "direction",
                0.008,
                0.00015,
                0.88,
                0.34,
                19,
                0.001,
                0,
                0,
                0.60,
                max_step=0.27,
            ),
            rows,
            schedule.aim,
        )
    for i, steps in enumerate((schedule.feedback, schedule.robust)):
        if not steps:
            continue
        rng = np.random.default_rng(9883 + i)
        count = 20 if i == 0 else 32
        offsets = rng.uniform(-1, 1, (count, 3)) * [0.003, 0.002, 0.002]
        # Stratify the range independently of the reset perturbation.
        x = rng.permutation(np.linspace(2.0, 3.2, count))
        y = rng.uniform(-0.07, 0.07, count)
        rows = np.column_stack((x, y, offsets))
        yield (
            Stage(
                ("cupped-grip", "cupped-support")[i],
                "feedback",
                (0.08, 0.18)[i],
                0.01,
                0.91,
                0.35,
                19,
                0.00045,
                0.20,
                0.35,
                0.24,
                support=bool(i),
                max_step=0.08,
            ),
            rows,
            steps,
        )
