"""Fit the crossing forecasts used by the causal APG steering updates."""

import numpy as np
import torch

from .steering_fit import _rows, _whiten
from .tracking_graph import (
    Forecast,
    network_inputs,
    residual_model,
    response_features,
    response_modulators,
)


def _slices(n, block=2048):
    for start in range(0, n, block):
        yield slice(start, min(n, start + block))


def _linear(z, features, desired, modulators=None, rank=0):
    """Solve a regularized regression using blocks of measured histories."""
    n = len(z)
    offset = features.mean(0)
    spread = features.std(0) + 1e-4
    weights = np.ones(n)
    penalty = np.full(1 + z.shape[1] + features.shape[1], 2e-5)
    penalty[: 1 + z.shape[1]] = 5e-4
    if rank:
        penalty = np.r_[penalty, np.full(rank * modulators.shape[1], 1e-3)]

    def design(sl):
        w = (features[sl] - offset) / spread
        columns = [np.ones(len(w)), z[sl], w]
        if rank:
            product = modulators[sl, :, None] * z[sl, None, :rank]
            columns.append(product.reshape(len(w), -1))
        return np.column_stack(columns)

    # Retain the rare large corrections at the last decision. Earlier
    # stages still down-weight the worst extrapolations on a second pass.
    for _ in range(1 if rank else 2):
        gram = np.diag(penalty) * weights.sum()
        rhs = np.zeros((len(gram), 2))
        for sl in _slices(n):
            a = design(sl)
            left = a.T * weights[sl]
            gram += left @ a
            rhs += left @ desired[sl]
        coef = np.linalg.solve(gram, rhs)
        prediction = np.concatenate([design(sl) @ coef for sl in _slices(n)])
        miss = np.linalg.norm(prediction - desired, axis=1)
        weights = np.minimum(1.0, np.percentile(miss, 93) / np.maximum(1e-6, miss))
    return prediction, dict(offset=offset, spread=spread, coef=coef)


def _train_model(inputs, labels, seed, dropout, epochs):
    """Estimate the residual on the CPU, independently of the APG adjoint."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = residual_model(inputs.shape[1], dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.07)
        for epoch in range(epochs):
            if epoch >= 0.7 * epochs:
                for params in opt.param_groups:
                    params["lr"] = 0.0007
            for rows in torch.randperm(len(inputs)).split(512):
                difference = model(inputs[rows]) - labels[rows]
                loss = torch.sqrt(2.0 + difference.square()).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    return model.eval().requires_grad_(False).double()


def fit_forecast(batches, stage, seed, *, interaction_rank=0):
    x = _rows(batches, "x")
    target = _rows(batches, "error")
    center, rotation = _whiten(x, floor=3e-5)
    z = np.empty_like(x)
    features = []
    for sl in _slices(len(x)):
        z[sl] = ((x[sl] - center) @ rotation).clip(-6, 6)
        features.append(response_features(torch.from_numpy(x[sl]), stage).numpy())
    modulators = (
        response_modulators(torch.from_numpy(x)).numpy() if interaction_rank else None
    )
    base, weights = _linear(
        z, np.concatenate(features), target, modulators, interaction_rank
    )
    del features
    residual = target - base
    scale = np.maximum(1e-5, 1.4 * np.median(np.abs(residual), axis=0))
    labels = torch.from_numpy((residual / scale).astype(np.float32))
    values = torch.cat(
        [
            network_inputs(
                torch.from_numpy(x[sl]),
                torch.from_numpy(z[sl, :126]),
                torch.from_numpy(base[sl] / scale),
                stage,
            ).float()
            for sl in _slices(len(x))
        ]
    )
    del x, z
    context = values.shape[1] - 126
    models = [
        _train_model(values[:, : context + rank], labels, seed + i, dropout, epochs)
        for i, (rank, dropout, epochs) in enumerate(
            ((78, 0.01, 24), (36, 0.03, 24), (126, 0.0, 16))
        )
    ]
    return Forecast(
        stage,
        models,
        center=center,
        rotation=rotation,
        scale=scale,
        interaction_rank=interaction_rank,
        **weights,
    ).eval()
