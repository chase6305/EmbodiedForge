"""Train size and grip readouts from matched measured G1 lifts.

True physical values supervise linear projections only. At inference the
controller receives the same 13 windows of 15 joint means as before.
All moments are reduced in blocks to bound peak RAM. Each profile and its
nominal twin belong to exactly one of the training or validation sets.
"""

import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch
from g1_ball_trials import load_trials, verify_samples

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.ball_response import MAX_MM
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

BLOCK = 128


@torch.no_grad()
def install_lift(actor, directory, digest):
    """Align the early projection with the shared encoder origin before export."""
    from g1_lift_readout import load_weights, support_window

    path = directory / "lift.npz"
    if file_sha256(path) != digest:
        raise ValueError("Mismatched early pickup calibration")
    weights = load_weights(path)
    actor.enable_lift_feedback()
    projection = weights["projection"].copy()
    origin = actor.center.detach().cpu().numpy()[0, : grip.EARLY_WIDTH]
    projection[0] += (origin - weights["center"]) @ projection[1:]
    actor.lift_feedback.projection.copy_(torch.from_numpy(projection))
    actor.lift_feedback.waves.copy_(torch.from_numpy(weights["waves"]))
    if "support_waves" in weights:
        window = support_window(weights)
        actor.enable_support_feedback(window)
        change = origin[: window.width] - weights["support_center"]
        projection = weights["support_projection"].copy()
        projection[0] += change @ projection[1:]
        actor.support_feedback.projection.copy_(torch.from_numpy(projection))
        for i, layer in enumerate(actor.support_feedback.correction):
            values = weights[f"support_residual_{i}"].copy()
            if i == 0:
                values[0] += change @ values[1:]
            layer.copy_(torch.from_numpy(values))
        actor.support_feedback.waves.copy_(torch.from_numpy(weights["support_waves"]))


def whitening():
    """The encoder noise includes a common bias across all windows."""
    cov = np.eye(grip.WINDOWS) + np.ones((grip.WINDOWS, grip.WINDOWS))
    return np.kron(np.linalg.inv(np.linalg.cholesky(cov)).T, np.eye(grip.CHANNELS))


def batches(rows):
    for i in range(0, len(rows), BLOCK):
        yield rows[i : i + BLOCK].reshape(-1)


def _labels(batch, nominal):
    change = np.zeros_like(batch["shift"]) if nominal else batch["shift"]
    return np.column_stack((batch["dynamic"], batch["lag"], batch["offset"], change))


def _ridge(gram, cross, count, reg):
    reg_gram = gram.copy()
    reg_gram.flat[:: len(gram) + 1] += count * reg**2
    return np.linalg.solve(reg_gram, cross)


def readouts(train):
    """Fit three regularized regressions, sharing the same covariance."""
    n = train.size * 2
    nominal = train["nominal_angles"].mean(axis=(0, 1))
    center = (nominal + train["angles"].mean(axis=(0, 1))) * 0.5
    basis = whitening()
    gram = np.zeros((grip.WIDTH, grip.WIDTH))
    cross = np.zeros((grip.WIDTH, 16))
    mean = np.zeros(16)
    energy = np.zeros(16)
    for batch in batches(train):
        for base in (False, True):
            x = batch["nominal_angles" if base else "angles"]
            a = (x - center) @ basis
            y = _labels(batch, base)
            gram += a.T @ a
            cross += a.T @ y
            mean += y.sum(axis=0)
            energy += (y * y).sum(axis=0)
    mean /= n

    def linear(indices, reg, origin, scale):
        raw = _ridge(gram, cross[:, indices], n, reg)
        return np.vstack(((mean[indices] - origin) / scale, basis @ raw / scale))

    # The 4 sensors estimate mass, friction, lag and lateral offset.
    radius = linear([11], 0.000021, 0.0, 1.0)
    sensors = linear(
        [0, 1, 7, 9], 0.000027, [0.605, 0.925, 5, 0], [0.025, 0.175, 5, 0.002]
    )
    sigma = np.sqrt(np.maximum(energy / n - mean**2, 0.0)) + 1e-9
    projection = _ridge(gram, cross / sigma, n, 0.000024)
    gain = np.sqrt(np.maximum(np.diag(projection.T @ gram @ projection) / n, 0.0))
    aux = (basis @ projection) / (0.14 + gain)
    # Add 32 high-variance components of the encoder history. Each receives
    # a fixed sign convention so refits on the same input remain comparable.
    floor = 4e-5
    eigenvalues, axes = np.linalg.eigh(gram / (n * floor**2))
    axes = axes[:, -32:]
    axes *= np.sign(axes[np.argmax(abs(axes), axis=0), np.arange(axes.shape[1])])
    modes = basis @ axes / (np.sqrt(eigenvalues[-32:] + 1) * floor)
    auxiliary = np.vstack((np.zeros(48), np.column_stack((aux, 0.76 * modes))))
    return dict(
        center=center,
        nominal=nominal,
        radius=radius,
        sensors=sensors,
        auxiliary=auxiliary,
    )


def _size(x, weights):
    raw = (x - weights["center"]) @ weights["radius"][1:] + weights["radius"][:1]
    t = np.clip((abs(raw) - 0.045) / 0.10, 0.0, 1.0)
    return raw, np.clip(raw, -MAX_MM, MAX_MM) * t * t * (3 - 2 * t)


def alignment(train, weights):
    """Regress the change in each sensor window onto signed and absolute size."""
    basis = whitening()
    width = grip.WIDTH + 1
    gram = np.zeros((2 * width, 2 * width))
    cross = np.zeros((2 * width, width - 1))
    for batch in batches(train):
        x = batch["angles"]
        _, size = _size(x, weights)
        design = np.column_stack((np.ones(len(x)), (x - weights["nominal"]) @ basis))
        a = np.column_stack((size * design, abs(size) * design))
        gram += a.T @ a
        cross += a.T @ (x - batch["nominal_angles"])
    coef = _ridge(gram, cross, train.size, 9.0e-6).reshape(2, width, width - 1)
    coef[:, 1:] = basis @ coef[:, 1:]
    return coef


def validate(valid, weights):
    errors = []
    energy = np.zeros(2)
    for batch in batches(valid):
        x = batch["angles"]
        raw, mm = _size(x, weights)
        base, _ = _size(batch["nominal_angles"], weights)
        errors.append(np.column_stack((raw[:, 0] - batch["shift"][:, 0], base)))
        design = np.column_stack((np.ones(len(x)), x - weights["nominal"]))
        a, b = weights["shift"]
        before = x - batch["nominal_angles"]
        after = before - mm * (design @ a) - abs(mm) * (design @ b)
        energy += [(v * v).sum() for v in (before, after)]
    err = np.abs(np.concatenate(errors))
    rms = np.sqrt(energy / (valid.size * grip.WIDTH)) * 1e6
    return dict(
        validation_pairs=valid.size,
        size_abs_mm_p50_p95_p99_max=np.percentile(
            err[:, 0], [50, 95, 99, 100]
        ).tolist(),
        nominal_abs_mm_p50_p95_p99_max=np.percentile(
            err[:, 1], [50, 95, 99, 100]
        ).tolist(),
        encoder_rms_urad_before=float(rms[0]),
        encoder_rms_urad_after=float(rms[1]),
    )


@torch.no_grad()
def install(actor, weights):
    """Centre the projections in float64 before the float32 ONNX conversion."""
    actor.enable_ball_response()
    center = actor.center.detach().cpu().numpy().ravel()

    def recenter(x, origin):
        data = x.copy()
        data[0] += (center - origin) @ x[1:]
        return torch.from_numpy(data)

    response = actor.ball_response
    for name in ("radius", "sensors", "auxiliary"):
        getattr(response, name).copy_(recenter(weights[name], weights["center"]))
    response.shift.copy_(
        torch.stack([recenter(w, weights["nominal"]) for w in weights["shift"]])
    )


def fit(source, trials, output):
    rows, info = load_trials(trials, source)
    cut = info["training_profiles"]
    weights = readouts(rows[:cut])
    weights["shift"] = alignment(rows[:cut], weights)
    report = validate(rows[cut:], weights)
    verify_samples(trials / "pairs.npy", info["pairs_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    path = output / "readout.npz"
    np.savez(path, **weights)
    if "lift_sha256" in info:
        copyfile(trials / "lift.npz", output / "lift.npz")
        report["lift_sha256"] = info["lift_sha256"]
    write_json(
        output / "run.json",
        dict(
            readout_sha256=file_sha256(path),
            pairs_sha256=info["pairs_sha256"],
            court_sha256=info["court_sha256"],
            training_pairs=rows[:cut].size,
            **report,
        ),
    )
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("trials", type=Path)
    parser.add_argument("output", type=Path)
    fit(**vars(parser.parse_args()))
