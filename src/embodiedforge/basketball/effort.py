"""Optional fine-tuning for actuator headroom during the throw and follow-through."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch import nn

from .motion import DECISION, WINDOW, reference
from .scene import SPEED

FOLLOW = 24  # Check another 48 ms of unmodified controls after the policy window.
FIRST = 14  # waist pitch, then seven joints of each arm


class EffortAdjustment(nn.Module):
    """Spread effort over time with smooth, target-conditioned PD adjustments."""

    def __init__(self, model, knot):
        super().__init__()
        self.knot = knot
        # Shorter pulses than the first fit can resolve a brief wrist clamp.
        centers = np.arange(WINDOW - 2, 27, -5)[::-1]
        phase = (np.arange(WINDOW)[:, None] - centers) / 8.0
        pulses = np.cos(np.clip(phase, -1, 1) * np.pi / 2) ** 2
        pulses[-4:] *= np.linspace(1, 0, 4)[:, None]
        self.register_buffer("pulses", torch.tensor(pulses))
        self.register_buffer("kp", torch.tensor(model.actuator_gainprm[:, 0]))
        self.register_buffer("kv", -torch.tensor(model.actuator_biasprm[:, 2]))
        self.register_buffer("limit", torch.tensor(model.actuator_forcerange[:, 1]))
        _, controls = reference(model)
        end = DECISION + WINDOW
        self.register_buffer("follow", torch.tensor(controls[end : end + FOLLOW]))
        width = len(centers) * (model.nu - FIRST)
        self.aim = nn.Parameter(self.pulses.new_zeros(8, width))
        self.grip = nn.Parameter(self.pulses.new_zeros(10, width))
        self.edge = nn.Parameter(self.pulses.new_zeros(14, width))

    def forward(self, commands, obs, signal):
        x = (obs[:, 0] - 2.6) / 0.6
        y = obs[:, 1] / 0.08
        t = 2 * x.square() - 1
        aim = torch.stack(
            [
                torch.ones_like(x),
                x,
                t,
                4 * x**3 - 3 * x,
                y,
                x * y,
                t * y,
                2 * y * y - 1,
            ],
            dim=1,
        )
        e = (signal / self.knot).clamp(-1, 1)
        grip = torch.stack(
            [
                e,
                e * x,
                e * t,
                e * y,
                e * x * y,
                e * e,
                e * e * x,
                e**3,
                e**2 * t,
                e**2 * y,
            ],
            dim=1,
        )
        near = (-signal - self.knot).clamp(0, 1)
        far = (signal - self.knot).clamp(0, 1)
        edge = torch.stack(
            [
                term
                for h in (near, far)
                for term in (h, h * x, h * t, h * y, h * x * y, h * h, h * h * x)
            ],
            dim=1,
        )
        weights = aim @ self.aim + grip @ self.grip + edge @ self.edge
        # Scale changes by each motor's equivalent static PD deflection.
        relative = self.pulses @ weights.reshape(-1, self.pulses.shape[1], 15)
        delta = relative * (self.limit / self.kp)[FIRST:]
        original = commands[:, :, :FIRST]
        return torch.cat((original, commands[:, :, FIRST:] + delta), dim=2)

    def demand(self, states, commands):
        """Normalized, *unclipped* torque at the beginning of each step."""
        q = states[:, :-1, 7:36]
        v = states[:, :-1, 49:78]
        return (self.kp * (commands - q) - self.kv * v) / self.limit


@dataclass(frozen=True)
class EffortStage:
    name: str
    parameter: str
    ranges: int
    lateral: tuple[float, ...]
    offsets_mm: tuple[float, ...]
    weight: float
    limit: float
    updates: int

    def samples(self):
        return [
            (x, y, d * 0.001)
            for x, y, d in product(
                np.linspace(2.0, 3.2, self.ranges), self.lateral, self.offsets_mm
            )
        ]


def curriculum(wide):
    """Fit the nominal throw, then its sensitivity to placement."""
    aim = (0.0, -0.07, 0.07)
    yield EffortStage("effort-aim", "aim", 5, aim, (0.0,), 0.001, 0.87, 90)
    yield EffortStage("effort-refine", "aim", 7, aim, (0.0,), 0.008, 0.87, 120)
    yield EffortStage(
        "effort-grip", "grip", 5, (-0.07, 0.07), (-3, -1.6, 1.6, 3), 0.002, 0.89, 100
    )
    yield EffortStage(
        "effort-center",
        "grip",
        5,
        (-0.07, 0.0, 0.07),
        (-3, -1.5, 1.5, 3),
        0.006,
        0.885,
        65,
    )
    if wide:
        yield EffortStage(
            "effort-edge",
            "edge",
            4,
            (-0.067, 0.067),
            (-4.3, -3.75, 3.75, 4.3),
            0.002,
            0.90,
            75,
        )
        yield EffortStage(
            "effort-wide",
            "edge",
            5,
            (-0.067, 0.067),
            (-5.3, -4.45, -3.65, 3.65, 4.45, 5.3),
            0.003,
            0.905,
            110,
        )


def stabilization(wide):
    """Refit the effort residual when slip first appears *after* observation."""
    outer = (-0.07, 0.07)
    yield EffortStage(
        "robust-aim", "aim", 5, (-0.07, 0.0, 0.07), (0.0,), 0.003, 0.875, 90
    )
    yield EffortStage(
        "robust-grip", "grip", 4, outer, (-3.0, -1.55, 1.55, 3.0), 0.004, 0.89, 95
    )
    if wide:
        yield EffortStage(
            "robust-edge",
            "edge",
            4,
            outer,
            (-5.25, -4.3, -3.55, 3.55, 4.3, 5.25),
            0.003,
            0.90,
            105,
        )


def derating(wide):
    """Leave room for weaker arm motors without changing any actuator limits.

    First fit the common trajectory across grip errors. Then refine it and
    the placement-dependent changes on the three friction variants.
    """
    side = (-0.067, 0.067)
    yield (
        EffortStage("derate-base", "aim", 6, side, (-2.8, 0, 2.8), 0.004, 0.848, 80),
        False,
    )
    yield (
        EffortStage(
            "derate-grip",
            "grip",
            6,
            side,
            (-3, -2.25, -1.2, 1.2, 2.25, 3),
            0.006,
            0.855,
            105,
        ),
        False,
    )
    yield (
        EffortStage("derate-aim", "aim", 5, (-0.065, 0, 0.065), (0,), 0.006, 0.841, 90),
        True,
    )
    yield (
        EffortStage(
            "derate-hold", "grip", 4, side, (-3, -1.6, 1.6, 3), 0.0075, 0.853, 115
        ),
        True,
    )
    if wide:
        yield (
            EffortStage(
                "derate-outer",
                "edge",
                4,
                side,
                (-5.25, -4.3, -3.55, 3.55, 4.3, 5.25),
                0.003,
                0.887,
                100,
            ),
            True,
        )


def penalty(stage, demand, states, base, commands, bounds, gaps):
    """Penalize every sample of a burst, including demands hidden by clamping."""
    extra = (demand.abs() - stage.limit).clamp_min(0).square().sum((1, 2))
    q = states[:, :-1, 7:36]
    v = states[:, :-1, 49:78]
    speed = v.abs() / torch.as_tensor(SPEED)
    overspeed = (speed - 0.93).clamp_min(0).square().sum((1, 2))
    qmargin = torch.minimum(q - bounds[:, 0], bounds[:, 1] - q)
    margin = (0.04 - qmargin).clamp_min(0).square().sum((1, 2))
    upper = (commands - bounds[:, 1] + 0.002).clamp_min(0)
    lower = (bounds[:, 0] + 0.002 - commands).clamp_min(0)
    clip = (upper.square() + lower.square()).sum((1, 2))
    proximity = 100 * (0.0035 - gaps.amin(1)).clamp_min(0).square()
    proximity = proximity + 150 * (0.007 - gaps[:, 35:74].amin(1)).clamp_min(0).square()
    deviation = commands - base
    smooth = 0.00004 * deviation.square().sum((1, 2))
    smooth = smooth + 0.0006 * deviation.diff(dim=1).square().sum((1, 2))
    return (
        stage.weight * extra
        + 0.1 * overspeed
        + 0.5 * margin
        + clip
        + proximity
        + smooth
    )
