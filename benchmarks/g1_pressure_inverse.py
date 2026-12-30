"""Fit the nominal and all-material launch heads after contact optimization.

One head learns the nominal partner of each matched pair. The other sees
both partners and the optional supplementary worlds. Fit the nominal head
first, then freeze it so each saved inverse can be replayed exactly. The
material classifier and agreement bound are part of the deployed graph.
"""

from copy import deepcopy

import numpy as np
import torch

from embodiedforge.basketball.ball_response import (
    AGREEMENT_CM,
    AUX,
    MODES,
    pressure_inverse,
)

SEED = 176481
ORDER = 18975
NOMINAL_SEED = 62538297
NOMINAL_ORDER = 12458915
NOMINAL_EPOCHS = 365


def report(error):
    mm = error.detach().norm(dim=1).numpy() * 10
    return {
        "mean_mm": float(mm.mean()),
        "p95_mm": float(np.quantile(mm, 0.95)),
        "max_mm": float(mm.max()),
    }


def _scale(x, start, nominal):
    """Weight size, pressure and auxiliary features before training only."""
    stop = start + 6 + MODES
    if x.shape[-1] != stop + AUX:
        raise ValueError("Expected the pressure-conditioned inverse inputs")
    scale = x.new_ones(x.shape[-1])
    # Nominal calibration does not benefit from fitting the jitter in the
    # six derived radius channels. The pressure and measured modes remain.
    scale[start : start + 6] = 0.0 if nominal else 1.1
    scale[start + 6 : stop] = 3.0 if nominal else 4.0
    scale[stop : stop + 16] = 0.38 if nominal else 0.9
    scale[stop + 16 :] = 0.38 if nominal else 0.65
    return scale


@torch.no_grad()
def _fold(model, scale, center):
    """Fold input normalization into the first layer, without new ONNX ops."""
    net = deepcopy(model).requires_grad_(False)
    net[0].weight.mul_(scale)
    net[0].bias.sub_(net[0].weight @ center)
    return net


def _fit(rows, start, epochs, seed, order, *, nominal):
    if not len(rows) or epochs < 1 or not torch.isfinite(rows).all():
        raise ValueError("Expected finite training examples and positive epochs")
    rows = rows.contiguous()
    raw, y = rows[:, :-2], rows[:, -2:].contiguous()
    scale = _scale(raw, start, nominal)
    center = raw.mean(0)
    x = ((raw - center) * scale).contiguous()
    batch, rate, strength = (512, 0.0036, 10.0) if nominal else (1024, 0.0034, 1.35)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = pressure_inverse(x.shape[1]).float()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.016, fused=True
    )
    shuffle = torch.Generator().manual_seed(order)
    for epoch in range(1, epochs + 1):
        optimizer.param_groups[0]["lr"] = (
            rate * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / epochs)) + 0.000105
        )
        for i in torch.randperm(len(x), generator=shuffle).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x[i]) - y[i]).square()
            # Robust radial regression. Weight both coordinates together,
            # using the pseudo-Huber gradient in centimetres.
            weight = (1 + loss.detach().sum(-1, keepdim=True) * strength).rsqrt()
            (loss * weight).mean().backward()
            optimizer.step()
        if epoch in (1, 4, 10, epochs) or epoch % 20 == 0:
            yield epoch, _fold(model, scale, center)


def train(
    actor, data, split, epochs, *, supplement=None, nominal_epochs=NOMINAL_EPOCHS
):
    """Yield the same replay records as the single-head fit, including the blend."""
    if not 0 < split < len(data) or data.ndim != 4 or data.shape[1] != 2:
        raise ValueError("Expected paired training and held-out lifts")
    response = actor.ball_response
    response.enable_pressure_inverse()
    start = actor.residual[0].in_features
    width = data.shape[-1]
    nominal = data[:split, 1].reshape(-1, width)
    validation = data[split:].transpose(0, 1).reshape(2, -1, width)
    history = []
    for epoch, net in _fit(
        nominal, start, nominal_epochs, NOMINAL_SEED, NOMINAL_ORDER, nominal=True
    ):
        block = validation[1]
        entry = report(net(block[:, :-2]) - block[:, -2:])
        history.append(dict(epoch=epoch, **entry))
        print("nominal", epoch, entry, flush=True)
    response.nominal.load_state_dict(net.state_dict())
    # Pre-compute everything that stays fixed for the final stage.
    frozen = deepcopy(response).float().requires_grad_(False)
    factors = []
    for block in validation:
        x = block[:, :-2]
        factors.append((frozen.blend(x[:, start + 1 : start + 2], x), net(x)))
    training = data[:split].transpose(0, 1).reshape(-1, width)
    if supplement is not None:
        if supplement.shape[1:] != (1, data.shape[2], width) or not len(supplement):
            raise ValueError("Expected unpaired supplementary launches")
        training = torch.cat((training, supplement.reshape(-1, width)))
    for epoch, net in _fit(training, start, epochs, SEED, ORDER, nominal=False):
        response.inverse.load_state_dict(net.state_dict())
        metrics = dict(
            epoch=epoch,
            training=report(net(training[:8192, :-2]) - training[:8192, -2:]),
        )
        if epoch == 1:
            metrics["nominal_fit"] = dict(
                model_seed=NOMINAL_SEED,
                shuffle_seed=NOMINAL_ORDER,
                examples=len(nominal),
                history=history,
                agreement_cm=AGREEMENT_CM,
            )
        for name, block, (amount, base) in zip(
            ("varied", "nominal"), validation, factors, strict=True
        ):
            extra = net(block[:, :-2])
            blended = frozen.combine(base, extra, amount)
            metrics[name] = report(extra - block[:, -2:])
            metrics[name + "_blended"] = report(blended - block[:, -2:])
        yield metrics
