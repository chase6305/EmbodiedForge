"""Fit the G1 wrist clearance forecasts from measured pickup prefixes only.

The split is assigned per physical profile. Deployment uses encoder means,
not the shell labels, solver settings, queue length or ball parameters.
"""

import numpy as np
import torch
from fit_g1_fine_contact import apply_head

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.wrist_clearance import forecast

INITIAL = grip.PREPARED_SUPPORT.width
REFINED = grip.WRIST.width
SEED = 71918


def signals(actor, angles):
    center = np.rint(actor.center.detach().numpy().ravel()[:REFINED] * 1e6)
    prefix = angles[..., :REFINED]
    if prefix.shape[-1] != REFINED or not np.isfinite(prefix).all():
        raise ValueError("Missing pickup angles")
    return (np.rint(prefix.astype("f4") * 1e6) - center) * 0.001


def fit_queue(inputs, delay, mask):
    x = np.column_stack((np.ones(mask.sum()), inputs[mask, :INITIAL]))
    return np.linalg.solve(x.T @ x + 0.04 * np.eye(INITIAL + 1), x.T @ delay[mask])


def reserve_targets(scores):
    """Minimum six-finger load and early right wrist demand, plus a shell task."""
    fingers = np.clip((0.5 - scores["six_n"]) / 0.38, -0.65, 1.2)
    peak = (scores["demand_tick"] >= 95) & (scores["demand_tick"] <= 109)
    demand = np.where(peak & (scores["motor"] == 28), scores["demand"], 0.81)
    wrist = np.clip((demand - 0.85) / 0.13, -0.6, 1.3)
    return np.column_stack((fingers, wrist, np.minimum(scores["shell_mm"], 3.1) * 0.3))


def train_head(x, scores, mask, width, *, epochs, seed=SEED, reserve=False):
    if width not in (INITIAL, REFINED) or type(epochs) is not int or epochs < 1:
        raise ValueError("Invalid clearance fit")
    if (
        mask.dtype != np.bool_
        or mask.shape != (len(x),)
        or not mask.any()
        or len(scores) != len(x)
    ):
        raise ValueError("Invalid training partition")
    x = x[:, :width]
    mean = x[mask].mean(0)
    val, u = np.linalg.eigh(np.cov(x[mask].T))
    scale = (u / np.sqrt(val + 0.0034)) @ u.T
    z = torch.tensor((x - mean) @ scale, dtype=torch.float32)
    if reserve:
        if width != INITIAL:
            raise ValueError("Finger reserve requires the first two windows")
        labels = reserve_targets(scores)
    else:
        labels = np.column_stack(
            [scores[k] for k in ("shell_mm", "left_shell_mm", "right_shell_mm")]
        ).clip(-0.7, 3.1)
    y = torch.tensor(labels, dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed + 546)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = forecast(width)
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.015, fused=True)
    idx = torch.where(torch.tensor(mask))[0]
    if reserve:
        w = 1.0 + y[:, :2].clamp(0, 1) ** 3 * 26
        floor, rate = 0.00006, 0.00175
    else:
        # Emphasize uncertain gaps close to the shell.
        w = 1.0 + (1.45 - y[:, 0]).clamp(0, 2.0) ** 2 * 3.5
        floor, rate = 0.000055, 0.00145
    for e in range(epochs):
        opt.param_groups[0]["lr"] = floor + rate * (1 + np.cos(np.pi * e / epochs))
        for group in torch.randperm(len(idx), generator=gen).split(448):
            j = idx[group]
            opt.zero_grad(set_to_none=True)
            diff = (head(z[j]) - y[j]).square()
            if reserve:
                loss = ((diff[:, :2] * w[j]).sum(1) + 0.18 * diff[:, 2]).mean()
            else:
                loss = ((diff[:, 0] + 0.28 * diff[:, 1:].sum(1)) * w[j]).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        head.double()
        first = head[0]
        first.weight.copy_(first.weight @ torch.tensor(scale.T))
        first.bias.sub_(first.weight @ torch.tensor(mean))
    return {k: v.detach().numpy() for k, v in head.state_dict().items()}


def fit(folder, actor, keys, launch, scores, *, epochs=91, reserve_epochs=83):
    if (
        launch.shape != scores.shape
        or launch.ndim != 2
        or len(launch) != len(keys)
        or not all(s[2] in ("train", "development") for s in keys)
    ):
        raise ValueError("Incomplete or held-out clearance profiles")
    mask = np.repeat([s[2] == "train" for s in keys], launch.shape[1])
    x = signals(actor, launch["angles"]).reshape(-1, REFINED)
    v = scores.ravel()
    if not np.array_equal(v["queue"], launch["lag"].ravel()):
        raise ValueError("Labels are not aligned with the measured delay")
    folder.mkdir(parents=True, exist_ok=False)
    w = fit_queue(x, v["queue"], mask)
    np.save(folder / "queue.npy", w)
    for width in (INITIAL, REFINED):
        print("clearance", width, mask.sum(), "training samples", flush=True)
        params = train_head(x, v, mask, width, epochs=epochs)
        np.savez(folder / f"net{width}.npz", **params)
    print("finger reserve", mask.sum(), "training samples", flush=True)
    params = train_head(
        x, v, mask, INITIAL, epochs=reserve_epochs, seed=17612, reserve=True
    )
    np.savez(folder / "carry.npz", **params)


@torch.no_grad()
def install(actor, folder):
    palm = actor.palm_feedback
    palm.enable_avoidance(actor)
    model = palm.avoidance
    for width, head in [(INITIAL, model.initial), (REFINED, model.refined)]:
        with np.load(folder / f"net{width}.npz", allow_pickle=False) as data:
            apply_head(head, dict(data))
    with np.load(folder / "carry.npz", allow_pickle=False) as data:
        apply_head(model.reserve, dict(data))
    w = np.load(folder / "queue.npy", allow_pickle=False)
    if w.shape != (INITIAL + 1,) or w.dtype != np.float64 or not np.isfinite(w).all():
        raise ValueError("Invalid queue forecast")
    model.queue.copy_(torch.tensor(w[:, None]))
    return model


@torch.no_grad()
def align(actor, previous, current, mask, *, ridge=0.05):
    """Fit an encoder-only launch correction. The two pickup readings must match."""
    if (
        mask.dtype != np.bool_
        or not mask.any()
        or mask.shape != (len(current),)
        or previous.shape != current.shape
        or not np.isfinite(ridge)
        or ridge <= 0
    ):
        raise ValueError("Invalid alignment set")
    for k in ("lag", "target", "dynamic", "shift", "offset"):
        np.testing.assert_array_equal(previous[k], current[k])
    np.testing.assert_array_equal(
        previous["angles"][:, :REFINED], current["angles"][:, :REFINED]
    )
    gate = actor.palm_feedback.avoidance
    codes = (torch.tensor(current["angles"].copy()).float() * 1.0e6).round().double()
    raw = (codes - (actor.center * 1.0e6).round()) * 1.0e-6
    x = gate.features(raw).numpy()[mask]
    y = 1000 * (current["angles"][:, REFINED:] - previous["angles"][:, REFINED:])[mask]
    fit = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ y)
    if not np.isfinite(fit).all():
        raise ArithmeticError("Nonfinite encoder correction")
    return fit
