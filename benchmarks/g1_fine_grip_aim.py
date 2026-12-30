"""Calibrate the G1 shot after changing pickup and wrist support.

Crossings and swept clearances supervise the fit. The exported graph only
consumes the target and the same thirteen 15-channel encoder windows.
"""

import numpy as np
import torch
from fit_g1_fine_contact import apply_head
from g1_substep_trials import SHOTS

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.wrist_clearance import AIM_WIDTH, aim_head


@torch.no_grad()
def inputs(actor, rows):
    palm = actor.palm_feedback
    gate = palm.avoidance
    origin = (actor.center.flatten() * 1.0e6).round()
    X = np.empty((len(rows), AIM_WIDTH))
    for start in range(0, len(rows), 1024):
        src = rows[start : start + 1024]
        angles = torch.tensor(src["angles"].copy()).float()
        raw = ((angles * 1.0e6).round().double() - origin) * 1.0e-6
        target = torch.tensor(src["target"].copy()).float().double()
        X[start : start + len(src)] = gate.aim_inputs(palm, raw, target).numpy()
    return X


def normalize(x, keep, ridge):
    q = x[keep]
    center = q.mean(0)
    n = AIM_WIDTH - grip_history.WIDTH
    transform = np.eye(x.shape[1])
    transform[:n, :n] = np.diag(1.0 / np.maximum(0.04, q[:, :n].std(0)))
    v, u = np.linalg.eigh(np.cov(q[:, n:].T))
    transform[n:, n:] = (u / np.sqrt(v + ridge**2)) @ u.T
    return center, transform


def learn(
    x,
    y,
    mask,
    margin,
    *,
    epochs=96,
    seed=202612296,
    importance=1.0,
    ridge=0.275,
    rate=1.0,
):
    """Exclude held profiles from whitening, priorities, labels and optimizer steps."""
    if (
        mask.dtype != np.bool_
        or mask.shape != (len(x),)
        or mask.sum() < 2
        or x.shape != (len(mask), AIM_WIDTH)
        or y.shape != (len(mask), 2)
        or margin.shape != mask.shape
        or type(epochs) is not int
        or epochs <= 0
        or not np.isfinite([ridge, importance, rate]).all()
        or ridge <= 0.0
        or importance < 0.0
        or rate <= 0.0
        or any(not np.isfinite(v[mask]).all() for v in (x, y, margin))
    ):
        raise ValueError("Invalid aim calibration")
    x = np.where(mask[:, None], x, 0.0)
    y = np.where(mask[:, None], y, 0.0)
    margin = np.where(mask, margin, 0.0)
    mean, scale = normalize(x, mask, ridge)
    z = torch.tensor((x - mean) @ scale, dtype=torch.float32)
    target = torch.tensor(y, dtype=torch.float32)
    priority = torch.tensor(
        np.clip((33.0 - margin) / 25.0, 0.0, 1.8), dtype=torch.float32
    )
    extreme = target.norm(dim=1).clamp(0.0, 5.0)
    weight = 1.0 + importance * (priority**2 * 3.0 + 0.195 * extreme**2)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = aim_head()
    opt = torch.optim.AdamW(
        head.parameters(), lr=0.0023, weight_decay=0.028, fused=True
    )
    gen = torch.Generator().manual_seed(seed + 474)
    idx = torch.where(torch.as_tensor(mask))[0]
    for e in range(epochs):
        opt.param_groups[0]["lr"] = rate * (
            0.000045 + 0.001325 * (1.0 + np.cos(np.pi * e / epochs))
        )
        for group in torch.randperm(len(idx), generator=gen).split(480):
            j = idx[group]
            opt.zero_grad(set_to_none=True)
            diff = head(z[j]) - target[j]
            loss = (diff.square().sum(1) * weight[j]).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        head.double()
        head[0].weight.copy_(head[0].weight @ torch.tensor(scale.T))
        head[0].bias.sub_(head[0].weight @ torch.tensor(mean))
    return {k: v.detach().numpy() for k, v in head.state_dict().items()}


def install(actor, params):
    gate = actor.palm_feedback.avoidance
    gate.enable_aim()
    apply_head(gate.aim, params)
    gate.validate()


def fit(actor, keys, rows, scores, **options):
    if (
        not keys
        or rows.shape != (len(keys), SHOTS)
        or rows.shape != scores.shape
        or any(
            k[2] not in ("train", "development") or k[-1] not in (2, 4) for k in keys
        )
        or len({(k[3], k[4], k[-1]) for k in keys}) != len(keys)
    ):
        raise ValueError("Invalid aim study")
    mask = np.repeat([k[2] == "train" for k in keys], SHOTS)
    shots = rows.ravel()
    data = scores.ravel()
    # Keep the recorded layout, even when a final partial batch is present.
    x = inputs(actor, shots)
    y = 100.0 * (shots["target"] - shots["crossing"])
    np.testing.assert_allclose(
        data["error_mm"][mask], np.linalg.norm(y[mask], axis=1) * 10.0
    )
    return learn(x, y, mask, data["swept_mm"], **options)


@torch.no_grad()
def retreat_limit(actor, rows, mask):
    """Fit a support bound from training predictions without held-out labels."""
    palm = actor.palm_feedback
    if (
        mask.shape != rows.shape
        or mask.dtype != np.bool_
        or not mask.any()
        or palm.avoidance.aim is None
    ):
        raise ValueError("Expected training histories and fitted aim")
    origin = (actor.center.flatten() * 1.0e6).round()
    saved = actor.center.clone()
    indices = np.flatnonzero(mask)
    maximum = -np.inf
    try:
        # Match the integer reference subtraction used by the ONNX exporter.
        actor.center.zero_()
        for j in range(0, len(indices), 384):
            src = rows[indices[j : j + 384]]
            angles = torch.tensor(src["angles"].copy()).float()
            x = ((angles * 1.0e6).round().double() - origin) * 1.0e-6
            target = torch.tensor(src["target"].copy()).float().double()
            _, _, _, _, prior, _, desired = palm.aim_context(
                actor, torch.cat((target, x), 1)
            )
            value = palm.avoidance.retreat(target, prior, desired)
            if not torch.isfinite(value).all():
                raise ValueError("Invalid training prediction")
            maximum = max(maximum, value.max().item())
    finally:
        actor.center.copy_(saved)
    # Round up to the next 0.1 mm so the boundary never clips training shots.
    return np.array([np.ceil(maximum * 100.0) / 100.0])


@torch.no_grad()
def install_limit(actor, limit):
    gate = actor.palm_feedback.avoidance
    if np.shape(limit) != (1,):
        raise ValueError("Expected a single retreat limit")
    gate.enable_retreat_limit()
    gate.retreat_cm.copy_(torch.as_tensor(limit))
    gate.validate()


@torch.no_grad()
def predict(actor, x):
    gate = actor.palm_feedback.avoidance
    values = np.concatenate(
        [gate.aim(t).cpu().numpy() for t in torch.tensor(x).split(512)]
    )
    return values.clip([-6.9, -2.8], [6.9, 2.8])


def update(actor, keys, rows, swept, extra):
    """Refit after release APG with new training profiles and measured crossings.

    The previous correction is already in the outgoing trajectory. Fit the
    remaining miss plus that baseline to replace the old regressor in place.
    """
    from g1_hold_replay import free_gap

    if (
        not keys
        or any(k[2] not in ("train", "development") for k in keys)
        or rows.shape != (len(keys), SHOTS)
        or swept.shape != rows.shape
        or extra.ndim != 2
        or extra.shape[1] != SHOTS
        or not len(extra)
        or extra.dtype != rows.dtype
    ):
        raise ValueError("Invalid calibration cohorts")
    data = np.concatenate([rows.ravel(), extra.ravel()])
    keep = np.repeat([k[2] == "train" for k in keys], SHOTS)
    mask = np.r_[keep, np.ones(extra.size, bool)]
    margin = np.r_[swept.ravel(), np.array([free_gap(e) for e in extra.ravel()])]
    x = inputs(actor, data)
    previous = predict(actor, x)
    y = previous + 100.0 * (data["target"] - data["crossing"])
    params = learn(
        x, y, mask, margin, epochs=105, seed=202612297, ridge=0.38, importance=1.25
    )
    install(actor, params)
    limit = retreat_limit(actor, data, mask)
    install_limit(actor, limit)
    return params, limit
