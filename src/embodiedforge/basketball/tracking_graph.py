"""Trainable high-jitter feedback graphs for the overhead throw.

Each graph predicts the free crossing with the current plan, then asks
for a bounded change in metres. APG learns the joint-space response. Only
the exported graphs and their causal histories are needed for inference.
"""

import numpy as np
import torch
from torch import nn

from .arm_sensors import KNEES
from .grip import CENTER
from .steering import LOAD_INPUT, TRACK_WIDTHS
from .steering_graph import _constant

# Forward/lateral displacement limits in metres and feedback gain. There
# is progressively less time to redirect the ball as the wrist unloads.
LIMITS = (
    (0.360, 0.120, 0.94),
    (0.254, 0.100, 0.94),
    (0.163, 0.074, 0.96),
    (0.081, 0.046, 0.96),
)


def _placement(x):
    distance = (x[:, 0:1] - _constant(2.6)) / _constant(0.6)
    side = x[:, 1:2] / _constant(0.075)
    dz = x[:, 3:4] - _constant(CENTER[1])
    grip = (x[:, 2:3] - _constant(CENTER[0]) + _constant(0.64) * dz) / _constant(
        0.00423
    )
    return distance, side, grip


def phase(x):
    """Detect motion phase from the second bilateral leg window."""
    knee = (x[:, 127:128] + x[:, 130:131]) * 0.5
    index = (knee - _constant(KNEES)).abs().argmin(dim=1, keepdim=True)
    return (index.to(x.dtype) - 5) / 5


def response_modulators(x):
    """Factors that change the effect of an angle error just before release."""
    lag = phase(x)
    return torch.cat((lag, 2 * lag.square() - 1, *_placement(x)), 1)


def _past(x, stage):
    end = TRACK_WIDTHS[stage + 1]
    return x[:, end - 2 : end]


def request(prediction, stage):
    forward, lateral, gain = LIMITS[stage]
    bound = _constant([forward, lateral])
    return (-prediction * _constant(gain)).clamp(-bound, bound)


def factors(x, shift, stage):
    """Allow APG to trade off shoulder effort and wrist effort under load."""
    d, side, grip = _placement(x)
    target = torch.cat((torch.ones_like(d), d, d * d - _constant(1 / 3), side), 1)
    linear = (shift[:, :, None] * target[:, None]).flatten(1)
    v = shift / _constant(LIMITS[stage][:2])
    terms = [
        linear,
        shift.abs(),
        shift.abs() * d,
        shift * v,
        shift[:, :1] * v[:, 1:],
    ]
    if stage:
        previous = _past(x, stage - 1) / _constant(LIMITS[stage - 1][:2])
        terms.extend((previous * shift, previous.flip(1) * shift))
    wrist = x[:, LOAD_INPUT + 14 : LOAD_INPUT + 17]
    gate = (wrist[:, :1] + wrist[:, 1:2]) / _constant(0.16)
    terms.extend((grip * shift, gate * shift))
    if stage < 2:
        # An independent load correction can be useful even on a well-aimed shot.
        support = (torch.ones_like(d), d, side, grip, grip * d, gate, wrist[:, 2:] * 6)
        terms.append(torch.cat(support, 1) * _constant(0.085 if stage == 0 else 0.05))
    else:
        earlier = _past(x, stage - 2) / _constant(LIMITS[stage - 2][:2])
        terms.extend((earlier * shift, earlier.flip(1) * shift))
    return torch.cat(terms, 1)


def response_features(x, stage):
    """Condition the predicted response to earlier pulses on measured phase.

    A given pulse has moved the arm by different amounts at the same
    wall-clock time. Use only earlier, bounded requests in the interaction
    terms. This function is shared by regression and ONNX export.
    """
    d, s, g = _placement(x)
    terms = [
        d,
        s,
        g,
        d * g,
        s * g,
        d * s,
        g * g,
        d * d,
        s * s,
        d * g * g,
        s * d * d,
        g * s * s,
        d * d * d,
        d * g * s,
        g * g * g,
        s * s * s,
        g * d * d,
    ]
    for i in range(stage):
        terms.append(factors(x, _past(x, i), i))
    base = torch.cat(terms, 1)
    parts = [torch.ones_like(d), base]
    if stage:
        parts.append(x[:, LOAD_INPUT : TRACK_WIDTHS[0]])
    commands = torch.cat(parts, 1)
    z = phase(x)
    return torch.cat((base, commands * z, commands * (2 * z * z - 1)), 1)


def network_inputs(x, z, linear, stage):
    """A compact nonlinear correction to the measured linear response."""
    loads = x[:, LOAD_INPUT : TRACK_WIDTHS[0]]
    parts = [
        linear,
        *_placement(x),
        phase(x),
        loads.amax(1, keepdim=True) * 10,
        loads[:, 2:3] * 10,
        loads[:, 8:9] * 10,
        loads[:, 9:14].amax(1, keepdim=True) * 10,
    ]
    for i in range(stage):
        parts.append(_past(x, i) / _constant(0.09))
    return torch.cat((*parts, z), 1)


class _SiLU(nn.Module):
    """Algebraic SiLU that also runs in double precision on ONNX Runtime CPU.

    Writing x * sigmoid(x) directly can trigger a QuickGelu fusion without
    a double-precision kernel. This expression uses only portable operators.
    """

    def forward(self, x):
        half = x * 0.5
        return half + half * torch.tanh(half)


def residual_model(width, dropout):
    return nn.Sequential(
        nn.Linear(width, 96),
        _SiLU(),
        nn.Dropout(dropout),
        nn.Linear(96, 96),
        _SiLU(),
        nn.Linear(96, 2),
    )


class Forecast(nn.Module):
    def __init__(self, stage, models, *, interaction_rank=0, **weights):
        super().__init__()
        self.stage = stage
        self.interaction_rank = interaction_rank
        self.models = nn.ModuleList(models)
        for name, array in weights.items():
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float64))

    def forward(self, x):
        z = ((x - self.center) @ self.rotation).clamp(-6, 6)
        extra = response_features(x, self.stage)
        extra = (extra - self.offset) / self.spread
        one = torch.ones_like(z[:, :1])
        columns = [one, z, extra]
        if self.interaction_rank:
            terms = (
                response_modulators(x)[:, :, None] * z[:, None, : self.interaction_rank]
            )
            columns.append(terms.flatten(1))
        linear = torch.cat(columns, 1) @ self.coef
        values = network_inputs(x, z, linear / self.scale, self.stage)
        corrections = [
            model(values[:, : model[0].in_features]) for model in self.models
        ]
        return linear + torch.stack(corrections).mean(0) * self.scale


class TrackingCorrection(nn.Module):
    def __init__(self, predictor, directions):
        super().__init__()
        self.predictor = predictor
        self.stage = predictor.stage
        self.register_buffer(
            "directions", torch.from_numpy(np.ascontiguousarray(directions))
        )

    def forward(self, history):
        shift = request(self.predictor(history), self.stage)
        pulses = factors(history, shift, self.stage)
        delta = pulses @ self.directions.flatten(1)
        return delta.reshape(-1, self.directions.shape[1], 29), shift
