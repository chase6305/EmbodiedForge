"""Neural and centered aim corrections for pickup controllers."""

from itertools import pairwise

import torch
from torch import nn

from . import grip_history as grip


def launch_head(width, *, full):
    hidden = (192, 160, 64) if full else (128, 96, 48)
    layers = []
    for a, b in pairwise((width, *hidden, 2)):
        layers.append(nn.Linear(a, b))
        if b != 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class CenteredAim(nn.Module):
    """Smooth millimetre correction around the measured clean pickup.

    Interpolate in target coordinates. Fade out with the RMS discrepancy of
    the encoder history so a noisy or displaced reset follows the general
    launch controller. This input never includes a reset flag.
    """

    KNOTS = 92
    ORDER = 5
    WIDTH_M = 0.018
    SPREAD_MRAD = 0.45
    LIMIT_MM = 4.0

    def __init__(self, like):
        super().__init__()
        self.origin = nn.Parameter(like.new_zeros(1, grip.WIDTH))
        self.weights = nn.Parameter(like.new_zeros(self.KNOTS * self.ORDER, 2))
        nodes = torch.linspace(
            1.966, 3.234, self.KNOTS, dtype=like.dtype, device=like.device
        )
        self.register_buffer("nodes", nodes, persistent=False)

    def features(self, target):
        x = target[:, :1].clamp(1.966, 3.234)
        u = (x - self.nodes) / self.WIDTH_M
        values = torch.exp(-u.square())
        values = values / values.sum(dim=1, keepdim=True)
        y = (target[:, 1:2] / 0.087).clamp(-1, 1)
        terms = [torch.ones_like(y), y]
        for _ in range(self.ORDER - 2):
            terms.append(2 * y * terms[-1] - terms[-2])
        return (values[:, :, None] * torch.cat(terms, dim=1)[:, None, :]).flatten(1)

    def forward(self, raw, target):
        normalized = (raw - self.origin) * (1000.0 / self.SPREAD_MRAD)
        amount = (1 - normalized.square().mean(dim=1, keepdim=True)).clamp(0, 1)
        mm = (self.features(target) @ self.weights).clamp(-self.LIMIT_MM, self.LIMIT_MM)
        return amount.square() * (0.001 * mm)
