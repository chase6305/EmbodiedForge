"""Fit an optional aim residual to the unused information in a measured G1 lift.

The pressure-conditioned inverse is frozen, including its material gate. Only
the varied member and supplementary training lifts enter this regression.
Physical labels supervise an auxiliary output, discarded before deployment.
Inference uses the same 195 joint means and target as the existing inverse.
"""

import argparse
import json
import math
from copy import deepcopy
from pathlib import Path
from shutil import copyfile

import mujoco as mj
import numpy as np
import torch
from fit_g1_ball_inverse import save_inverse
from g1_ball_readout import batches, whitening
from g1_ball_trials import SHOTS, load_trials, verify_samples
from g1_pad_trials import load as load_extra
from g1_pressure_inverse import report

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.ball_response import TRIM_CM, TRIM_GAIN, trim_model
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SEED = 185382
ORDER = 845634
COMPONENTS = 128
FLOOR_RAD = 0.000055
CM_SCALE = 1.5
AUX_WEIGHT = 0.46
EPOCHS = 40


def projection(groups):
    """Noise-whitened PCA. Neither held-out rows nor nominal twins enter it."""
    basis = whitening()
    origin = groups[0][0, 0]["angles"] @ basis
    gram = np.zeros_like(basis)
    total = np.zeros_like(origin)
    count = 0
    for rows in groups:
        for block in batches(rows):
            a = block["angles"] @ basis - origin
            gram += a.T @ a
            total += a.sum(axis=0)
            count += len(a)
    center = total / count
    values, vectors = np.linalg.eigh(gram / count - np.outer(center, center))
    vectors = vectors[:, ::-1][:, :COMPONENTS]
    # Fix eigenvector signs so the seeded fit is reproducible.
    pivot = np.argmax(abs(vectors), axis=0)
    vectors *= np.sign(vectors[pivot, np.arange(COMPONENTS)])
    vectors /= np.sqrt(np.maximum(0, values[::-1][:COMPONENTS]) + FLOOR_RAD**2)
    return basis @ vectors, -(origin + center) @ vectors


@torch.no_grad()
def prepare(response, pairs):
    """Stream the large structured lifts into compact training matrices."""
    groups = [rows for rows, _ in pairs]
    proj, bias = projection(groups)
    n = sum(rows.size for rows in groups)
    width = response.inverse[0].in_features
    x = np.empty((n, width + COMPONENTS), dtype=np.float32)
    targets = np.empty((n, 18), dtype=np.float32)
    inverse = deepcopy(response.inverse).float().eval()
    pos = 0
    for rows, examples in pairs:
        if examples.shape != (*rows.shape, width + 2):
            raise ValueError("Inconsistent training lifts and inverse labels")
        examples = examples.reshape(-1, width + 2)
        start = 0
        for block in batches(rows):
            end = pos + len(block)
            labels = examples[start : start + len(block)]
            x[pos:end, :width] = labels[:, :-2]
            x[pos:end, width:] = block["angles"] @ proj + bias
            pred = inverse(torch.from_numpy(x[pos:end, :width])).numpy()
            targets[pos:end, :2] = CM_SCALE * (labels[:, -2:] - pred)
            targets[pos:end, 2:] = np.column_stack(
                (block["dynamic"], block["lag"], block["offset"], block["shift"])
            )
            start += len(block)
            pos = end
    physical = targets[:, 2:]
    physical -= physical.mean(0, dtype=np.float64)
    physical /= np.maximum(physical.std(0, dtype=np.float64), 1e-5)
    offset = x.mean(0, dtype=np.float64).astype(np.float32)
    x -= offset
    scale = 1 / np.sqrt(np.einsum("ij,ij->j", x, x, dtype=np.float64) / n + 0.065**2)
    scale[:width] *= 0.72
    x *= scale
    if not (np.isfinite(x).all() and np.isfinite(targets).all()):
        raise ValueError("Nonfinite encoder calibration examples")
    transform = tuple(torch.from_numpy(a).double() for a in (proj, bias, offset, scale))
    return torch.from_numpy(x), torch.from_numpy(targets), transform


@torch.no_grad()
def install(actor, model, transform):
    """Fold centring, whitening and normalisation into the exported dense layers."""
    response = actor.ball_response
    response.enable_encoder_trim()
    trim = response.trim
    width = response.inverse[0].in_features
    proj, bias, offset, scale = transform
    w = model[0].weight.double() * scale
    b = model[0].bias.double() - w @ offset
    # Deployed offsets are relative to the fixed reference pose, while
    # the training projection accepts absolute encoder measurements.
    center = actor.center.flatten()
    trim[0].weight.copy_(torch.cat((w[:, :width], w[:, width:] @ proj.T), 1))
    trim[0].bias.copy_(b + w[:, width:] @ (center @ proj + bias))
    trim[1:-1].load_state_dict(model[1:-1].state_dict())
    trim[-1].weight.copy_(model[-1].weight[:2].double() / CM_SCALE)
    trim[-1].bias.copy_(model[-1].bias[:2].double() / CM_SCALE)


def train(x, y, epochs):
    torch.manual_seed(SEED)
    order = torch.Generator().manual_seed(ORDER)
    model = trim_model(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, weight_decay=0.027, fused=True
    )
    for epoch in range(1, epochs + 1):
        # Stop early in the cosine schedule to preserve the regularisation
        # from minibatch noise on the fine-scale encoder components.
        phase = math.pi * (epoch - 1) / 116
        opt.param_groups[0]["lr"] = 0.00165 * (1 + math.cos(phase)) + 0.00014
        for i in torch.randperm(len(x), generator=order).split(2048):
            opt.zero_grad(set_to_none=True)
            error = (model(x[i]) - y[i]).square()
            aim = error[:, :2]
            robust = (1 + 0.22 * aim.detach().sum(-1, keepdim=True)).rsqrt()
            aux = 0.18 * error[:, 2:13].mean() + error[:, 13:].mean()
            loss = (aim * robust).mean() + AUX_WEIGHT * aux
            loss.backward()
            opt.step()
        if epoch in (1, 4, 10, 20, epochs):
            yield epoch, model


@torch.no_grad()
def assess(actor, examples, angles):
    response = actor.ball_response
    start = actor.residual[0].in_features
    width = response.inverse[0].in_features
    results = []
    labels = examples.reshape(-1, width + 2)
    measured = angles.reshape(-1, grip.WIDTH)
    if len(labels) != len(measured):
        raise ValueError("Expected one measured lift per label")
    for i in range(0, len(labels), 4096):
        batch = torch.from_numpy(labels[i : i + 4096].copy()).double()
        x, y = batch[:, :-2], batch[:, -2:]
        delta = torch.from_numpy(measured[i : i + 4096].copy()) - actor.center
        amount = response.blend(x[:, start + 1 : start + 2], x)
        varied = response.inverse(x)
        combined = response.combine(response.nominal(x), varied, amount)
        extra = response.trim_cm(x, delta, amount)
        results.append(torch.stack((varied - y, combined + extra - y, extra)))
    return tuple(report(error) for error in torch.cat(results, dim=1))


def load_examples(path, digest, shape):
    if not digest or digest != file_sha256(path):
        raise ValueError("Expected the saved examples of this launch calibration")
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.dtype != np.float32 or data.shape != shape:
        raise ValueError("Malformed launch calibration examples")
    return data


def fit(source, initial, trials, supplement, examples, extra_examples, output):
    torch.set_num_threads(1)
    model = build_scene(source, form="adaptive")
    actor = read_policy(model, initial).eval().requires_grad_(False)
    info = json.loads((initial / "run.json").read_bytes())
    rows, meta = load_trials(trials, source)
    more, extra_info = load_extra(source, info, supplement)
    response = actor.ball_response
    if (
        info.get("kind") != "g1-ball-response-inverse"
        or info["court_sha256"] != file_sha256(source)
        or info["checkpoint_sha256"] != actor.source_sha256
        or info["versions"]["mujoco"] != mj.__version__
        or info["pairs_sha256"] != meta["pairs_sha256"]
        or info["lift_sha256"] != meta.get("lift_sha256")
        or info["supplementary"] != extra_info
        or not info["specialized_inverse"]
        or response is None
        or response.nominal is None
        or response.trim is not None
        or "foot_load" in info
        or info["history"][-1]["epoch"] != info["epochs"]
    ):
        raise ValueError("Expected the paired calibration before stance refinement")
    width = response.inverse[0].in_features + 2
    paired = load_examples(
        examples, info["examples_sha256"], (len(rows), 2, SHOTS, width)
    )
    extra = load_examples(
        extra_examples,
        info["supplementary_examples_sha256"],
        (len(more), 1, SHOTS, width),
    )
    output.mkdir(parents=True, exist_ok=False)
    for row in info["history"]:
        name = f"inverse-{row['epoch']:04d}.npz"
        copyfile(initial / name, output / name)
        if file_sha256(output / name) != row["inverse_sha256"]:
            raise ValueError("Changed inverse snapshot")
    split = meta["training_profiles"]
    x, y, transform = prepare(
        response, [(rows[:split], paired[:split, 0]), (more, extra[:, 0])]
    )
    print("encoder trim", len(x), "training examples", flush=True)
    for epoch, head in train(x, y, EPOCHS):
        install(actor, head, transform)
        step = info["epochs"] + epoch
        training = assess(actor, paired[:256, 0], rows["angles"][:256])[1]
        item = dict(epoch=step, trim_epoch=epoch, training=training)
        for j, (label, key) in enumerate(
            [("varied", "angles"), ("nominal", "nominal_angles")]
        ):
            raw, final, trim = assess(actor, paired[split:, j], rows[key][split:])
            item[label] = raw
            item[label + "_blended"] = final
            item[label + "_trim"] = trim
        item["inverse_sha256"] = save_inverse(actor, output, step)
        print(json.dumps(item, allow_nan=False), flush=True)
        info["history"].append(item)
    for data, digest in (
        (rows, meta["pairs_sha256"]),
        (more, extra_info["lift_data_sha256"]),
        (paired, info["examples_sha256"]),
        (extra, info["supplementary_examples_sha256"]),
    ):
        verify_samples(data.filename, digest)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    info["encoder_trim"] = dict(
        initial_sha256=actor.source_sha256,
        first_stage_epochs=info["epochs"],
        model_seed=SEED,
        shuffle_seed=ORDER,
        training_examples=len(x),
        epochs=EPOCHS,
        components=COMPONENTS,
        floor_rad=FLOOR_RAD,
        auxiliary_weight=AUX_WEIGHT,
        gain=TRIM_GAIN,
        max_mm=10 * TRIM_GAIN * TRIM_CM,
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    info["epochs"] += EPOCHS
    info["checkpoint_sha256"] = file_sha256(path)
    write_json(output / "run.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "source",
        "initial",
        "trials",
        "supplement",
        "examples",
        "extra_examples",
        "output",
    ):
        p.add_argument(key, type=Path)
    fit(**vars(p.parse_args()))
