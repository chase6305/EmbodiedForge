"""Correct free-flight aim from encoder windows alone.

The simulator supplies crossing labels for the teacher at two solver
resolutions. Statistics, gradients and importance weights use only the
training partition. Fold the transform into the first layer for export.
"""

import json

import numpy as np
import torch
from g1_lift_storage import check_readings, verify_samples
from g1_pressure_loss import centered_clearance
from g1_substep_trials import LAUNCH_FORMAT, SHOTS

from embodiedforge.basketball.hold_feedback import launch_head
from embodiedforge.basketball.palm_feedback import bounded_cm


def data(folder, teacher):
    info = json.loads((folder / "run.json").read_bytes())
    if info["source"] != teacher:
        raise ValueError("Inconsistent launch teacher")
    verify_samples(folder / "launch.npy", info["sha"])
    a = np.load(folder / "launch.npy", allow_pickle=False)
    keys = info["cases"]
    check_readings(a)
    mask = np.array([s == "train" for s, *_ in keys], dtype=bool)
    if (
        a.dtype != LAUNCH_FORMAT
        or a.shape != (len(keys), SHOTS)
        or not mask.any()
        or mask.all()
        or len({(g, j, f) for s, g, j, f in keys}) != len(keys)
        or not all(s in ("train", "development") and f in (2, 4) for s, g, j, f in keys)
    ):
        raise ValueError("Invalid launch profiles or splits")
    return a.ravel(), torch.from_numpy(np.repeat(mask, SHOTS))


@torch.no_grad()
def actual(net, rows):
    palm = net.palm_feedback
    if palm is None or palm.direct is None:
        raise ValueError("Missing direct aim head")
    pieces = []
    pred = []

    def record(head, args, output):
        pieces.append(args[0].detach())
        pred.append(output.detach())

    hook = palm.direct.register_forward_hook(record)
    obs = torch.tensor(np.column_stack((rows["target"], rows["angles"])).astype("f4"))
    prev = net.center.clone()
    try:
        net.center.zero_()
        for part in obs.split(256):
            codes = (part[:, 2:] * 1e6).round()
            offsets = (codes - (prev * 1e6).round()).double() * 1e-6
            net(torch.cat((part[:, :2].double(), offsets), 1))
    finally:
        hook.remove()
        net.center.copy_(prev)
    x = torch.cat(pieces)
    y = bounded_cm(torch.cat(pred), 45.0)
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ArithmeticError("Nonfinite aim inputs")
    return x, y


def transform(x, train):
    center = x[train].mean(0)
    y = x[train] - center
    dim = x.shape[1] - 195
    a, b, c = y[:, :16], y[:, 16:dim], y[:, dim:]
    cov = (c.T @ c) / len(c)
    e, u = torch.linalg.eigh(cov)
    w = (u / torch.sqrt(e.clamp_min(0) + 0.00036**2)) @ u.T
    parts = [
        torch.diag(t.square().mean(0).sqrt().clamp_min(eps).reciprocal())
        for t, eps in ((a, 0.003), (b, 0.02))
    ]
    return center, torch.block_diag(*parts, w)


def score(y, target, split, name):
    err = (target - y) * 3.75

    def stats(mask):
        d = err[mask].norm(dim=1)
        return (
            np.r_[
                float(d.mean()),
                np.percentile(d.numpy(), [50, 95, 99, 100]),
                (d > 34.0).sum().item(),
            ]
            .round(2)
            .tolist()
        )

    print("expected mm", name, "train", stats(split), "dev", stats(~split))


def fit(inputs, original, objective, train, margin, seed, epochs):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Expected a positive training length")
    center, scale = transform(inputs, train)
    x = ((inputs - center) @ scale).float()
    y = objective.float()
    torch.manual_seed(seed)
    head = launch_head(x.shape[1], full=True).float()
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=0.002, weight_decay=0.012, fused=True
    )
    ids = torch.where(train)[0]
    priority = (1 + 0.7 * ((30.0 - margin) / 17.0).clamp(0, 2.5)).float()
    rng = torch.Generator().manual_seed(seed + 97)

    def run(v):
        return bounded_cm(head(v), 45.0)

    score(original, objective, train, "initial")
    print("size", x.shape, "direct, desired max", original.abs().max(), y.abs().max())

    for k in range(epochs):
        optimizer.param_groups[0]["lr"] = 0.000038 + 0.00184 * (
            1 + np.cos(k * np.pi / epochs)
        )
        for p in torch.randperm(len(ids), generator=rng).split(384):
            j = ids[p]
            optimizer.zero_grad(set_to_none=True)
            pred = run(x[j])
            sq = (pred - y[j]).square().sum(1)
            loss = ((sq * (1 + sq.detach() / 32.0) ** (-0.26)) * priority[j]).mean()
            loss.backward()
            optimizer.step()
        if (k + 1) % 24 == 0 or k == epochs - 1:
            with torch.no_grad():
                score(run(x), y, train, k + 1)
    with torch.no_grad():
        head.double()
        first = head[0]
        first.weight.copy_(first.weight @ scale.T)
        first.bias.sub_(first.weight @ center)
        score(bounded_cm(head(inputs), 45.0), objective, train, "final")
    return head


def calibrate(actor, folder, teacher, *, epochs, seed, gain):
    arrays = [data(folder / k, teacher) for k in ("profiles", "additional")]
    rows = np.concatenate([a for a, _ in arrays])
    train = torch.cat([mask for _, mask in arrays])
    net = actor.eval().requires_grad_(False)
    x, y = actual(net, rows)
    margin = torch.from_numpy(
        centered_clearance(rows["apex_m"], rows["horizontal_velocity"])[0] * 1e3
        - rows["shift"][:, 0]
    )
    err = torch.tensor((rows["target"] - rows["crossing"]) * 100 / 0.375)
    target = y + gain * err
    if not torch.isfinite(target).all() or not torch.isfinite(margin).all():
        raise ValueError("Invalid target or clearance")
    head = fit(x, y, target, train, margin, seed, epochs)

    return {k: v.numpy() for k, v in head.state_dict().items()}
