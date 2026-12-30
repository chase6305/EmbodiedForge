"""Fit a small post-pickup correction from training-only G1 style replays."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from embodiedforge.basketball.shot_styles import AimCorrection
from embodiedforge.runtime.hashing import file_sha256


def samples(profiles, labels, grid, blocks):
    key = file_sha256(grid)
    with np.load(grid) as z:
        parent = z["parent"].item()
    for block in range(blocks):
        name = f"{block:04}.npz"
        with np.load(profiles / name) as p, np.load(labels / name) as y:
            if (
                y["grid"].item() != key
                or y["source"].item() != file_sha256(profiles / name)
                or p["block"].item() != block
                or p["parent"].item() != parent
            ):
                raise ValueError("Incorrect profile, controller or label")
            rows = p["rows"].reshape(-1)
            obs = np.column_stack((rows["target"], rows["angles"]))
            base = 1000 * (rows["crossing"] - rows["target"])
            error = y["scores"].reshape(-1, 5)[:, :2]
            # Downweight errors already present in the original policy.
            yield np.column_stack((obs, 0.65 * base - error, error))


def normalize(obs):
    center = obs.mean(0)
    u = obs[:, 2:] - center[2:]
    v, p = np.linalg.eigh(u.T @ u / len(u))
    transform = np.zeros((obs.shape[1], 50))
    transform[0, 0] = 2.7
    transform[1, 1] = 26.0
    transform[2:, 2:] = p[:, -48:] / np.sqrt(v[-48:] + 0.00006**2)
    return center, transform


def fit(samples, train, epochs, seed):
    # Complete physics profiles stay together. Never fit even the transform
    # on the diagnostics at the end of the file.
    n = sum(map(len, samples[:train]))
    x = np.concatenate(samples)
    obs = x[:, :197]
    center, transform = normalize(obs[:n])
    features = torch.tensor((obs - center) @ transform, dtype=torch.float32)
    y = torch.tensor(x[:, 197:199] / 20, dtype=torch.float32)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(50, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    for _ in range(epochs):
        for rows in torch.randperm(n).split(256):
            loss = nn.functional.smooth_l1_loss(net(features[rows]), y[rows], beta=0.7)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        decay.step()
    values = dict(center=center, transform=transform)
    for i, layer in enumerate(net[::2]):
        values[f"w{i}"] = layer.weight.detach().numpy().T.astype(float)
        values[f"b{i}"] = layer.bias.detach().numpy().astype(float)
    predicted = AimCorrection(values)(obs) * 1000
    np.testing.assert_allclose(
        predicted, 20 * net(features).detach().numpy(), rtol=1e-4, atol=0.0005
    )
    for sl in (slice(n), slice(n, None)):
        e = x[sl, -2:]
        print(
            "linearized errors (mm)",
            len(e),
            np.linalg.norm(e, axis=1).mean(),
            np.linalg.norm(e + predicted[sl], axis=1).mean(),
        )
    return values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("profiles", "labels", "grid", "axes", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--train", type=int, default=48)
    p.add_argument("--blocks", type=int, default=56)
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--seed", type=int, default=93418)
    a = p.parse_args()
    if not 0 < a.train < a.blocks or a.epochs < 1:
        p.error("Require training and diagnostic profiles")
    torch.set_num_threads(1)
    data = list(samples(a.profiles, a.labels, a.grid, a.blocks))
    weights = fit(data, a.train, a.epochs, a.seed)
    with np.load(a.grid) as z, np.load(a.axes) as axes:
        if axes["grid"].item() != file_sha256(a.grid):
            raise ValueError("Mismatched launch directions")
        with a.output.open("xb") as out:
            np.savez_compressed(out, **dict(z), axes=axes["axes"], **weights)
