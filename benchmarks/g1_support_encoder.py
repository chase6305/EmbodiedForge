"""Estimate nine support signals from the first 72 ms of encoder data.

A linear estimator resolves most of the dynamics. A residual network
learns the nonlinearity of fingertip contact onset. Fit both estimators,
including the whitening transform, on the training pairs only.
"""

import numpy as np
from g1_lift_readout import (
    SUPPORT_CENTER,
    SUPPORT_MODES,
    SUPPORT_SCALE,
    _batches,
    support_signals,
)

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.lift_feedback import SUPPORT_HIDDEN

WINDOW = grip.QUICK_SUPPORT
EPOCHS = 75
MODEL_SEED = 6518821
ORDER_SEED = 8462
COLUMNS = ("x_mm", "y_mm", "z_mm", "radius_mm", "delay", "kp", "kv", "mass", "friction")


def dataset(rows):
    x, y = [], []
    for angles, labels in _batches(rows, WINDOW):
        x.append(angles)
        y.append((labels - SUPPORT_CENTER) / SUPPORT_SCALE)
    return np.concatenate(x), np.concatenate(y)


def fit(train, valid, epochs=EPOCHS):
    import torch
    from torch import nn

    if not train.size or not valid.size or epochs < 1:
        raise ValueError(
            "Expected training and validation pairs and a positive epoch count"
        )
    q, y = dataset(train)
    test, target = dataset(valid)
    center = q.mean(axis=0)
    raw = q - center
    # Sensor uncertainty has a common bias across the two readings.
    covariance = raw.T @ raw / len(raw)
    covariance += np.kron(np.eye(WINDOW.windows) + 1, np.eye(grip.CHANNELS)) * 2.1e-5**2
    mean = y.mean(0)
    projection = np.vstack((mean, np.linalg.solve(covariance, raw.T @ y / len(raw))))
    white = np.linalg.inv(np.linalg.cholesky(covariance)).T
    x = torch.from_numpy(raw @ white).float()
    label = torch.from_numpy(y - (raw @ projection[1:] + mean)).float()
    valid_x = torch.from_numpy((test - center) @ white).float()
    baseline = (test - center) @ projection[1:] + mean
    width = SUPPORT_HIDDEN
    rng = torch.Generator().manual_seed(ORDER_SEED)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(MODEL_SEED)
        net = nn.Sequential(
            nn.Linear(WINDOW.width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, SUPPORT_MODES - 1),
        ).float()
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0022, weight_decay=0.001, foreach=False
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00011
    )
    scale = torch.tensor([0.17, 0.20, 0.31, 0.062, 0.025, 0.105, 0.19, 0.67, 0.7])
    weights = dict(support_center=center, support_projection=projection)

    def errors(values):
        # Report RMSE of the bounded signal in physical units.
        diff = (values.clip(-1, 1) - target.clip(-1, 1)) * SUPPORT_SCALE
        return dict(
            zip(COLUMNS, np.sqrt(np.mean(diff**2, axis=0)).tolist(), strict=True)
        )

    initial = errors(baseline)
    history = []
    for epoch in range(1, epochs + 1):
        for indices in torch.randperm(len(x), generator=rng).split(2048):
            optimizer.zero_grad(set_to_none=True)
            loss = ((net(x[indices]) - label[indices]) / scale).square().mean()
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch in (1, epochs) or epoch % 20 == 0:
            with torch.no_grad():
                estimate = baseline + net(valid_x).numpy()
            history.append(dict(epoch=epoch, rmse=errors(estimate)))
            print("support encoder", history[-1], flush=True)
    # Fold whitening into the first affine layer for inference.
    for i, layer in enumerate(net[::2]):
        axis = layer.weight.detach().numpy().astype(float).T
        if i == 0:
            axis = white @ axis
        weights[f"support_residual_{i}"] = np.vstack(
            (layer.bias.detach().numpy(), axis)
        )
    deployed = support_signals(test, weights)[:, 1:]
    parity = float(np.max(abs(deployed - estimate.clip(-1, 1))))
    if not np.isfinite(parity) or parity > 2e-5:
        raise ArithmeticError(
            "Support estimator differs after folding the whitening transform"
        )
    return weights, dict(
        epochs=epochs,
        model_seed=MODEL_SEED,
        order_seed=ORDER_SEED,
        training_pairs=train.size,
        validation_pairs=valid.size,
        affine_rmse=initial,
        history=history,
        folded_rmse=errors(deployed),
        max_signal_error=parity,
    )
