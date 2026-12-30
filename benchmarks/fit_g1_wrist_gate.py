"""Learn a wrist-clearance estimate from the first three G1 encoder windows.

The nine bounded support signals are functions of the first two windows.
Neither ball state nor reset parameters are present in the policy input.
Fold the blockwise whitening transform into the input layer before export.
"""

import argparse
import json
from pathlib import Path

import g1_wrist_trials as trials
import numpy as np
import torch
from torch import nn

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.wrist_feedback import OFF_MM
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

KIND = "g1-wrist-clearance-predictor"
GROUPS = ("extra", "normal", "stress", "regular")
EPOCHS = 57


def actor_for(initial, teacher):
    actor = read_policy(teacher.model(), initial / "train")
    actor.enable_wrist_feedback()
    return actor.eval().requires_grad_(False)


def features(actor, angles):
    x = torch.from_numpy(angles) - actor.center[:, : grip.WRIST.width]
    x = (x / grip.RESOLUTION_RAD).round() * grip.RESOLUTION_RAD
    short = x[:, : actor.support_window.width]
    return torch.cat((x, actor.support_feedback.signals(short)), 1).numpy()


def normalize(x):
    pivot = grip.WRIST.width
    mean = x.mean(0)
    cov = np.cov(x, rowvar=False)
    blocks = []
    for first, last, std in ((0, pivot, 0.000048), (pivot, len(mean), 0.09)):
        values, basis = np.linalg.eigh(cov[first:last, first:last])
        # Use the largest component as the sign convention.
        basis *= np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(last - first)])
        part = np.zeros((len(mean), last - first))
        part[first:last] = basis / np.sqrt(np.maximum(0, values) + std**2)
        blocks.append(part)
    return mean, np.concatenate(blocks, axis=1)


def train(inputs, labels, *, epochs=EPOCHS):
    if epochs < 1:
        raise ValueError("Expected positive predictor epochs")
    mean, basis = normalize(inputs)
    x = torch.tensor((inputs - mean) @ basis, dtype=torch.float32)
    y = torch.from_numpy(labels.copy()).float()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72777)
        network = nn.Sequential(
            nn.Linear(x.shape[1], 80),
            nn.SiLU(),
            nn.Linear(80, 80),
            nn.SiLU(),
            nn.Linear(80, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
    rng = torch.Generator().manual_seed(67182)
    opt = torch.optim.AdamW(
        network.parameters(), lr=0.002, weight_decay=0.032, fused=True
    )
    weight = (
        1
        + 2.1 * torch.clamp(1.0 - y, min=0, max=1.0)
        + 32 * torch.clamp(0.43 - y, min=0, max=0.63)
    )
    history = []
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = 0.00009 + 0.00092 * (
            1 + np.cos(np.pi * epoch / epochs)
        )
        total = 0.0
        for ix in torch.randperm(len(x), generator=rng).split(1024):
            opt.zero_grad(set_to_none=True)
            diff = network(x[ix]).flatten() - y[ix].clamp(-0.20, 3.7)
            # Overestimating clearance can miss a contact.
            miss = (diff - 0.18).clamp(min=0.0)
            loss = (
                diff.square() * (0.4 + weight[ix] * 0.60)
                + 1.9 * weight[ix] * miss.square()
                + 1.4 * weight[ix] * miss.pow(4)
            ).mean()
            loss.backward()
            opt.step()
            total += len(ix) * float(loss.detach())
        history.append(total / len(x))
        if epoch + 1 in (1, 3, 8, 16, 32, epochs):
            print(epoch + 1, history[-1], flush=True)
    network.double().eval().requires_grad_(False)
    w = network[0].weight @ torch.from_numpy(basis).T
    network[0].weight.copy_(w)
    network[0].bias.sub_(w @ torch.from_numpy(mean))
    return [
        torch.vstack((layer.bias, layer.weight.T)).numpy()
        for layer in network
        if isinstance(layer, nn.Linear)
    ], history


def install(actor, layers):
    for layer, values in zip(actor.wrist_feedback.predictor, layers, strict=True):
        if (
            values.shape != tuple(layer.shape)
            or values.dtype != np.dtype(float)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid wrist predictor")
        layer.copy_(torch.from_numpy(values))


def prediction(actor, angles):
    offsets = torch.from_numpy(angles) - actor.center[:, : grip.WRIST.width]
    offsets = (offsets / grip.RESOLUTION_RAD).round() * grip.RESOLUTION_RAD
    return (
        actor.wrist_feedback.clearance(offsets, actor.support_feedback).numpy().ravel()
    )


def stats(gap, score):
    hits = gap <= 0
    active = score < OFF_MM
    return dict(
        shots=len(gap),
        contacts=int(hits.sum()),
        active=int(active.sum()),
        missed=int((hits & ~active).sum()),
        mean_error_mm=float(np.mean(abs(score - gap))),
    )


def load(folder, teacher, actor):
    info = json.loads((folder / "run.json").read_bytes())
    path = folder / "predictor.npz"
    if (
        info["kind"] != KIND
        or info["policy_sha256"] != teacher.manifest["policy_sha256"]
        or file_sha256(path) != info["predictor_sha256"]
        or set(info["data"]) != set(GROUPS)
    ):
        raise ValueError("Incompatible wrist predictor")
    with np.load(path, allow_pickle=False) as z:
        install(actor, [z[str(i)] for i in range(len(z.files))])
    return info


def fit(initial, data, output):
    teacher = trials.parent(initial)
    actor = actor_for(initial, teacher)
    digests = {}
    labels = []
    samples = []
    for kind in GROUPS:
        rows, digests[kind] = trials.load(data, teacher, kind)
        samples.append(rows["angles"].reshape(-1, grip.WRIST.width))
        labels.append(rows["gap"].ravel())
    angles = np.vstack(samples) * grip.RESOLUTION_RAD
    x = np.vstack([features(actor, a) for a in np.array_split(angles, 20)])
    layers, history = train(x, np.concatenate(labels))
    install(actor, layers)
    checks = {}
    for name, rows, target in zip(GROUPS, samples, labels, strict=True):
        scores = np.concatenate(
            [
                prediction(actor, part * grip.RESOLUTION_RAD)
                for part in np.array_split(rows, 16)
            ]
        )
        checks[name] = stats(target, scores)
        print(name, checks[name], flush=True)
        trials.verify_samples(data / (name + ".npy"), digests[name])
    if any(v["missed"] for v in checks.values()):
        raise ArithmeticError("Predictor missed a training contact")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "predictor.npz"
    np.savez(path, **{str(i): v for i, v in enumerate(layers)})
    write_json(
        output / "run.json",
        dict(
            kind=KIND,
            policy_sha256=teacher.manifest["policy_sha256"],
            data=digests,
            predictor_sha256=file_sha256(path),
            history=history,
            checks=checks,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "data", "output"):
        parser.add_argument(name, type=Path)
    fit(**vars(parser.parse_args()))
