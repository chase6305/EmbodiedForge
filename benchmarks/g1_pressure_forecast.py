"""Forecast transition loads on the reference G1 arm from causal observations.

The target and the 195 encoder means are fixed at the second decision.
Additional sensors supply supervision only. Use the same profile split for
the two linear projections and the nonlinear estimate. The downstream APG
fit differentiates the real arm motion given these frozen predictions.
"""

import numpy as np
import torch

from embodiedforge.basketball.ball_response import FORECAST_CHANNELS, forecast_model

SEED = 4627123
ORDER = 961243
BATCH = 768
NAMES = (
    "index_onset_gap_mm",
    "middle_gap_mm",
    "transfer_difference_n",
    "transfer_total_n",
    "handoff_difference_n",
    "push_difference_n",
    "late_difference_n",
    "late_total_n",
    "early_peak_n",
    "guide_clearance_mm",
    "index_gap_change_mm",
)


def measurements(trace):
    """Match pre-step signed gaps with simultaneous forces, including open tips."""
    if trace.ndim != 3 or trace.shape[1:] != (52, 5):
        raise ValueError("Expected 52 ticks of force and clearance samples")
    middle, index, pointer_gap, middle_gap, guide_gap = trace.transpose(2, 0, 1)
    difference, total = middle - index, middle + index
    return np.column_stack(
        (
            pointer_gap[:, 11],
            middle_gap[:, 14],
            difference[:, 13:16].mean(1),
            total[:, 14:20].mean(1),
            difference[:, 18:21].mean(1),
            difference[:, 26:31].mean(1),
            difference[:, 37:40].mean(1),
            total[:, 37:40].mean(1),
            middle[:, 3:7].max(1),
            guide_gap[:, 36:52].min(1),
            pointer_gap[:, 11] - pointer_gap[:, 10],
        )
    )


@torch.no_grad()
def observations(actor, rows):
    features = []
    r = actor.ball_response
    for start in range(0, len(rows), 128):
        part = rows[start : start + 128].reshape(-1)
        target = torch.from_numpy(part["target"].copy())
        offsets = torch.from_numpy(part["angles"].copy()) - actor.center
        _, mm, _ = r.observe(offsets)
        features.append(r.forecast_inputs(target, offsets, mm).float())
    return torch.cat(features)


def train(x, y, split, epochs):
    """Train in float32 and return a model with the input normalization folded in."""
    if (
        not 0 < split < len(x)
        or y.shape != (len(x), FORECAST_CHANNELS)
        or epochs < 1
        or not torch.isfinite(x).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError(
            "Use finite features and labels with whole training and validation profiles"
        )
    xm, xs = x[:split].mean(0), x[:split].std(0).clamp_min(0.07)
    ym, ys = y[:split].mean(0), y[:split].std(0)
    if not torch.all(ys > 0):
        raise ValueError("Expected variable pressure and clearance measurements")
    features = (x[:split] - xm) / xs
    labels = (y[:split] - ym) / ys
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        model = forecast_model()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.014, fused=True
    )
    order = torch.Generator().manual_seed(ORDER)
    for epoch in range(epochs):
        optimizer.param_groups[0]["lr"] = (
            0.0017 * (1 + np.cos(np.pi * epoch / epochs)) + 0.00011
        )
        for block in torch.randperm(split, generator=order).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            reference = labels[block]
            error = model(features[block]) - reference
            error.square().mean().backward()
            optimizer.step()
        if epoch == 0 or not (epoch + 1) % 20:
            with torch.no_grad():
                pred = model((x[split:] - xm) / xs) * ys + ym
                rmse = (pred - y[split:]).square().mean(0).sqrt()
                print(
                    f"forecast {epoch + 1}/{epochs}",
                    rmse.numpy().round(4).tolist(),
                    flush=True,
                )
    with torch.no_grad():
        model[0].weight.div_(xs)
        model[0].bias.sub_(model[0].weight @ xm)
        pred = model(x[split:]) * ys + ym
        rmse = (pred - y[split:]).square().mean(0).sqrt()
        if not torch.isfinite(rmse).all():
            raise ArithmeticError("Nonfinite held-out forecast")
    info = dict(
        seed=SEED,
        shuffle_seed=ORDER,
        epochs=epochs,
        training_examples=split,
        validation_examples=len(x) - split,
        channels=list(NAMES),
        mean=ym.tolist(),
        std=ys.tolist(),
        validation_rmse=rmse.tolist(),
    )
    return model.state_dict(), info


def fit(actor, rows, trace, projection, split, epochs):
    if trace.shape[:2] != rows.shape or not 0 < split < len(rows):
        raise ValueError(
            "A reference trace is required for each training and validation shot"
        )
    r = actor.ball_response
    r.enable_pressure()
    with torch.no_grad():
        r.pressure.copy_(torch.from_numpy(projection))
    x = observations(actor, rows)
    y = torch.from_numpy(measurements(trace.reshape(-1, 52, 5))).float()
    params, report = train(x, y, split * rows.shape[1], epochs)
    return {k: v.numpy() for k, v in params.items()}, report
