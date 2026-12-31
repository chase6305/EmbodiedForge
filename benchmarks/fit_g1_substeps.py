"""Distil refined MuJoCo rollouts into a joint-history aim correction.

The applied aim and realised free-flight crossing form an inverse example.
The solver setting is used for grouping the training rows only. At runtime
the actor still gets a requested target and 195 pre-launch joint means.
All 28 throws from a physical profile stay on one side of the split.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from g1_lift_storage import verify_samples
from g1_pressure_loss import centered_clearance
from g1_substep_trials import CYCLE, NOISE_RAD, SHOTS, basis, load

from embodiedforge.basketball.ball_response import (
    CLEARANCE_MM,
    LEAD_GAIN,
    MAX_LEAD_MM,
    SUBSTEP_GATE,
    SUBSTEP_LIMIT_M,
    trim_model,
)
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SEED = 528452
ORDER = 658417
LABEL_SCALE_M = 0.025
BATCH = 384
BLOCK = 2048


def forward_lead(rows):
    margin = centered_clearance(rows["apex_m"], rows["horizontal_velocity"])[0]
    available = 1000 * margin - rows["shift"][:, 0]
    return np.clip((CLEARANCE_MM - available) * LEAD_GAIN, 0, MAX_LEAD_MM) / 1000


@torch.no_grad()
def example(actor, rows, lead):
    """Invert each measured shot at its own crossing, before any contact with the rim."""
    theta = torch.from_numpy(rows["angles"].copy())
    requested = torch.from_numpy(rows["target"].copy())
    target = torch.from_numpy(rows["crossing"].copy())
    if lead:
        target[:, 0] -= torch.from_numpy(forward_lead(rows))
    chosen = actor.corrected_aim(torch.cat((requested, theta), dim=1))
    y = actor.applied_aim(chosen) - actor.corrected_aim(
        torch.cat((target, theta), dim=1)
    )
    offsets = theta - actor.center
    response = actor.ball_response
    raw, mm, shift = response.observe(offsets)
    args = (actor, target, offsets, theta - shift, raw, mm)
    inputs = response.inverse_features(*args)[0]
    correction = response.correction(*args)
    return torch.cat((inputs, correction, target), dim=1).numpy(), y.numpy()


def design(actor, rows, train, factors, components, lead, *, updated=None):
    angles = rows["angles"]
    transform = basis(angles[:train], factors[:train], components)
    center, sensor, projection = transform
    groups = np.column_stack((projection, sensor))
    labels = np.empty((len(rows), 2))
    for start in range(0, len(rows), BLOCK):
        part = slice(start, start + BLOCK)
        block = rows[part]
        if updated is not None:
            block = block.copy()
            for key in ("crossing", "apex_m", "horizontal_velocity"):
                block[key] = updated[key][part]
        features, labels[part] = example(actor, block, lead)
        if start == 0:
            width = features.shape[1]
            x = np.empty((len(rows), width + components + 1))
        x[part, :width] = features
        x[part, width:] = (angles[part] - center) @ groups
    if not np.isfinite(x).all() or not np.isfinite(labels).all():
        raise ValueError("Non-finite inverse calibration")
    return x, labels, transform


def normalized(x, rows, mask, components):
    training = x[mask]
    mean = training.mean(axis=0)
    gain = 1 / np.sqrt(training.var(axis=0) + 0.004**2)
    gain[-components - 1 : -1] *= 0.64
    gain[-components - 5 : -components - 1] *= 2.3
    gain[-1] *= 2.3
    keys = ("dynamic", "lag", "offset", "shift")
    values = np.column_stack([rows[k].reshape(len(x), -1) for k in keys])
    extra = torch.from_numpy(values).float()
    extra = (extra - extra[mask].mean(0)) / extra[mask].std(0).clamp_min(1e-5)
    inputs = torch.from_numpy((x - mean) * gain).float()
    return inputs, extra, mean, gain


@torch.no_grad()
def predict(net, inputs, indicator):
    raw = np.vstack([net(part).double().numpy()[:, :2] for part in inputs.split(BLOCK)])
    delta = raw * LABEL_SCALE_M
    low, high = SUBSTEP_GATE
    t = np.clip((indicator - low) / (high - low), 0, 1)
    norm = np.linalg.norm(delta, axis=1)
    return delta * (t**2 * (3 - 2 * t) / np.maximum(1, norm / SUBSTEP_LIMIT_M))[:, None]


def error_mm(labels):
    distances = np.linalg.norm(labels, axis=1) * 1000
    return dict(
        count=len(distances),
        mean=float(distances.mean()),
        p95=float(np.percentile(distances, 95)),
        p99=float(np.percentile(distances, 99)),
        peak=float(distances.max()),
    )


def learn(inputs, labels, extra, mask, epochs, evaluate):
    target = torch.from_numpy(labels / LABEL_SCALE_M).float()
    torch.manual_seed(SEED)
    net = trim_model(inputs.shape[1], 2 + extra.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0027, weight_decay=0.02, fused=True)
    rng = torch.Generator().manual_seed(ORDER)
    indices = torch.from_numpy(np.flatnonzero(mask))
    for epoch in range(epochs):
        opt.param_groups[0]["lr"] = (
            0.0033 * 0.5 * (1 + np.cos(np.pi * epoch / epochs)) + 0.000094
        )
        for j in indices[torch.randperm(len(indices), generator=rng)].split(BATCH):
            opt.zero_grad(set_to_none=True)
            p = net(inputs[j])
            cost = (p[:, :2] - target[j]).square().sum(1)
            loss = (cost * (1 + cost.detach() * 1.43).rsqrt()).mean()
            loss = loss + 0.12 * (p[:, 2:] - extra[j]).square().mean()
            loss.backward()
            opt.step()
        if epoch in (0, 4, 9, epochs - 1) or (epoch + 1) % 20 == 0:
            evaluate(epoch + 1, net)
    return net


@torch.no_grad()
def install(actor, net, transform, mean, gain):
    """Fold the fitted sensor basis and normalization into the first layer."""
    center, sensor, matrix = map(torch.as_tensor, transform)
    response = actor.ball_response
    if response.substep_head is not None:
        raise ValueError("Expected the original pressure-calibrated teacher")
    response.enable_substep_correction()
    detector, head = response.substep_gate, response.substep_head
    offset = actor.center.reshape(-1) - center
    detector.weight.copy_(sensor[None])
    detector.bias.copy_((offset @ sensor).reshape(1))
    # The first columns are the existing inverse features, unbounded
    # correction and target. The remaining channels project centred angles.
    projection = torch.column_stack((matrix, sensor))
    first = net[0].weight.detach().double() * torch.as_tensor(gain)
    split = first.shape[1] - projection.shape[1]
    angular = first[:, split:] @ projection.T
    head[0].weight.copy_(torch.cat((first[:, :split], angular), dim=1))
    head[0].bias.copy_(
        net[0].bias.double() - first @ torch.as_tensor(mean) + angular @ offset
    )
    for layer, fitted in zip(head[1:-1], net[1:-1], strict=True):
        layer.load_state_dict(fitted.state_dict())
    # Physical labels are an auxiliary loss only. Discard those neurons.
    head[-1].weight.copy_(net[-1].weight[:2].double() * LABEL_SCALE_M)
    head[-1].bias.copy_(net[-1].bias[:2].double() * LABEL_SCALE_M)


@torch.no_grad()
def compare_fold(actor, x, rows, expected, components, *, atol=1e-7):
    """Check only the change of coordinates, using the same inference precision."""
    response = actor.ball_response
    width = x.shape[1] - components - 5
    peak = 0.0
    for start in range(0, len(rows), BLOCK):
        part = slice(start, start + BLOCK)
        features = torch.from_numpy(x[part])
        angles = torch.from_numpy(rows["angles"][part].copy())
        fitted = response.substep_delta(
            features[:, :width],
            features[:, width : width + 2],
            features[:, width + 2 : width + 4],
            angles - actor.center,
        ).numpy()
        np.testing.assert_allclose(fitted, expected[part], atol=atol, rtol=0)
        peak = max(peak, float(abs(fitted - expected[part]).max()))
    return peak


def fit(initial, trials, output, components=54, epochs=60, lead=True, release=None):
    if epochs < 1:
        raise ValueError("Expected positive epochs")
    torch.set_num_threads(1)
    world = Deployment(initial / "deploy")
    model = world.model()
    actor = read_policy(model, initial / "train").requires_grad_(False).eval()
    response = actor.ball_response
    if (
        actor.source_sha256 != world.manifest["checkpoint_sha256"]
        or response is None
        or response.nominal is None
        or response.substep_head is not None
    ):
        raise ValueError(
            "Expected the original specialized ONNX teacher and its checkpoint"
        )
    profiles, meta = load(world, trials)
    rows = profiles.reshape(-1)
    train = meta["training_profiles"] * SHOTS
    factors = np.repeat(np.resize(CYCLE, len(profiles)), SHOTS)
    updated = None
    lineage = {}
    if release is not None:
        from fit_g1_substep_release import attach, load_release

        updated, pulse, report = load_release(release, meta, profiles)
        lineage["release_sha256"] = file_sha256(release / "run.json")
    x, labels, transform = design(
        actor, rows, train, factors, components, lead, updated=updated
    )
    indicator = x[:, -1]
    ranges = {
        k: [float(indicator[factors == k].min()), float(indicator[factors == k].max())]
        for k in sorted(set(CYCLE))
    }
    print("Grip indicator", ranges, flush=True)
    if ranges[1][1] > SUBSTEP_GATE[0]:
        raise ValueError("The fitted gate would also alter original-clock trials")
    mask = (np.arange(len(x)) < train) & (factors != 1)
    inputs, extra, mean, gain = normalized(x, rows, mask, components)
    history = []

    def evaluate(epoch, net):
        error = labels[train:].copy()
        if net is not None:
            error -= predict(net, inputs[train:], indicator[train:])
        score = {k: error_mm(error[factors[train:] == k]) for k in ranges}
        print(epoch, "inverse mm", score, flush=True)
        history.append(dict(epoch=epoch, held_out_inverse_mm=score))

    evaluate(0, None)
    net = learn(inputs, labels, extra, mask, epochs, evaluate)
    training_delta = predict(net, inputs, indicator)
    # Training uses float32. The final policy uses float64, including the
    # standardized inputs. Test folding in that precision and record the
    # training precision effect independently for every sample.
    net.double()
    change = np.empty_like(training_delta)
    for start in range(0, len(x), BLOCK):
        part = slice(start, start + BLOCK)
        batch = torch.from_numpy((x[part] - mean) * gain)
        change[part] = predict(net, batch, indicator[part])
    drift = float(np.abs(training_delta - change).max())
    if not np.isfinite(drift) or drift > 1e-6:
        raise ArithmeticError("Unexpected numerical change in the learned correction")
    install(actor, net, transform, mean, gain)
    peak = compare_fold(actor, x, rows, change, components, atol=2e-11)
    print("Maximum precision drift and fold error (m)", drift, peak, flush=True)
    if release is not None:
        attach(actor, pulse)
        verify_samples(release / "labels.npy", report["labels_sha256"])
        verify_samples(release / "waves.npy", report["waves_sha256"])
        verify_samples(release / "run.json", lineage["release_sha256"])
    bounds = actor.command_margin(model)
    if bounds["min_margin_rad"] <= 0:
        raise ArithmeticError("Updated launch exceeds actuator command bounds")
    verify_samples(trials / "launches.npy", meta["data_sha256"])
    before = history[0]["held_out_inverse_mm"]
    error = labels[train:] - change[train:]
    after = {k: error_mm(error[factors[train:] == k]) for k in ranges}
    if (
        np.any(change[factors == 1] != 0)
        or np.linalg.norm(change, axis=1).max() > SUBSTEP_LIMIT_M + 1e-12
        or any(after[k]["mean"] >= before[k]["mean"] for k in (2, 4))
    ):
        raise ValueError("No acceptable refinement on the held-out profiles")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    write_json(
        output / "run.json",
        dict(
            kind="g1-substep-correction",
            command_bounds=bounds,
            **lineage,
            checkpoint_sha256=file_sha256(path),
            teacher=meta,
            components=components,
            epochs=epochs,
            torch=torch.__version__,
            model_seed=SEED,
            shuffle_seed=ORDER,
            lead=lead,
            noise_floor_rad=NOISE_RAD,
            indicator_ranges=ranges,
            gate=SUBSTEP_GATE,
            limit_m=SUBSTEP_LIMIT_M,
            training_examples=int(mask.sum()),
            held_out_examples=len(x) - train,
            peak_training_precision_change_m=drift,
            peak_fold_difference_m=peak,
            installed_inverse_mm=after,
            history=history,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--components", type=int, default=54)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lead", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--release",
        type=Path,
        help="Calibrated right-arm pulse and refreshed flight labels",
    )
    fit(**vars(parser.parse_args()))
