"""Fit an optional encoder-only fallback to the standard release."""

import argparse
from pathlib import Path

import numpy as np
import torch
from fit_g1_style_aim import normalize
from torch import nn

from embodiedforge.basketball.shot_styles import DemandGate
from embodiedforge.runtime.hashing import file_sha256


def samples(profiles, labels, grid, model):
    with np.load(model) as m, np.load(grid) as g:
        for key in ("style", "parent", "distances", "waves"):
            np.testing.assert_array_equal(m[key], g[key])
        parent = m["parent"].item()
    for i in range(56):
        name = f"{i:04}.npz"
        with np.load(profiles / name) as p, np.load(labels / name) as y:
            if (
                p["parent"].item() != parent
                or p["block"].item() != i
                or y["grid"].item() != file_sha256(grid)
                or y["source"].item() != file_sha256(profiles / name)
            ):
                raise ValueError("Incorrect launch labels")
            rows = p["rows"].reshape(-1)
            yield np.column_stack(
                (rows["target"], rows["angles"], y["scores"].reshape(-1, 5)[:, 3])
            )


def fit(profiles, labels, grid, model, output):
    torch.set_num_threads(1)
    torch.manual_seed(12180)
    blocks = list(samples(profiles, labels, grid, model))
    n = sum(map(len, blocks[:48]))
    data = np.concatenate(blocks)
    obs = data[:, :197]
    center, transform = normalize(obs[:n])
    x = torch.tensor((obs - center) @ transform, dtype=torch.float32)
    y = torch.tensor(data[:n, 197], dtype=torch.float32)
    net = nn.Sequential(
        nn.Linear(50, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 46, eta_min=0.00012)
    for _ in range(46):
        for ix in torch.randperm(n).split(256):
            demand, logit = net(x[ix]).unbind(-1)
            target = y[ix]
            loss = nn.functional.smooth_l1_loss(demand, (target - 0.92) / 0.025)
            tail = nn.functional.binary_cross_entropy_with_logits(
                logit, (target > 0.975).float(), pos_weight=x.new_tensor(12.0)
            )
            opt.zero_grad(set_to_none=True)
            (loss + tail).backward()
            opt.step()
        decay.step()
    values = dict(center=center, transform=transform, grid=file_sha256(model))
    for i, layer in enumerate(net[::2]):
        values[f"w{i}"] = layer.weight.detach().numpy().T.astype(float)
        values[f"b{i}"] = layer.bias.detach().numpy().astype(float)
    # Reserve the 8 diagnostic blocks for setting the switching budget only.
    score = DemandGate(dict(values, threshold=0.0)).score(obs[n:])
    check = net(x[n:]).detach().numpy()
    np.testing.assert_allclose(score, check[:, 0] + 0.25 * check[:, 1], atol=2e-5)
    threshold = float(np.quantile(score, 0.975))
    selected = score >= threshold
    high = data[n:, 197] > 1
    print(
        "diagnostic profiles",
        len(score),
        "fallback",
        selected.sum(),
        "covered",
        sum(high & selected),
        "of",
        high.sum(),
    )
    with output.open("xb") as f:
        np.savez_compressed(f, **values, threshold=threshold)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("profiles", "labels", "grid", "model", "output"):
        p.add_argument(name, type=Path)
    fit(**vars(p.parse_args()))
