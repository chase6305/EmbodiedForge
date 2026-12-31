"""Fit the measured early support and eight-window pickup responses.

Each estimate uses only its closed prefix. The supervised physical parameters
are neither bundled with a deployment nor passed into the inference graph.
"""

import numpy as np
from scipy.interpolate import CubicSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.lift_feedback import (
    CHANNELS,
    FEATURE_LIMITS,
    SUPPORT_HIDDEN,
    features,
)

WIDTH = grip.EARLY_WIDTH
NODES = 10
UPPER = 17
MODES = len(FEATURE_LIMITS)
STEPS = grip.EARLY_STEPS


SUPPORT_NODES = 13
SUPPORT_MODES = 10
SUPPORT_CENTER = (0, 0, 0, 0, 5, 1, 1, 0.605, 0.925)
SUPPORT_SCALE = (3, 2, 2, 1.5, 5, 0.03, 0.03, 0.025, 0.175)


def basis(steps=STEPS, nodes=NODES):
    """Turn clamped cubic splines into pulses ending at exactly zero."""
    clock = np.arange(steps)
    grid = np.linspace(0, steps - 1, nodes)
    curve = CubicSpline(grid, np.eye(nodes), bc_type="clamped")(clock)

    def ramp(x):
        x = x.clip(0.0, 1.0)
        return x * x * (3 - 2 * x)

    return curve * (ramp((clock + 1) / 8) * ramp((steps - clock - 1) / 8))[:, None]


def _batches(rows, window=grip.LIFT):
    for i in range(0, len(rows), 128):
        batch = rows[i : i + 128].reshape(-1)
        mass, mu, kp, kv = batch["dynamic"][:, :4].T
        radius = batch["shift"][:, 0]
        for nominal in (False, True):
            obs = batch["nominal_angles" if nominal else "angles"][
                :, : window.width
            ].copy()
            size = np.zeros_like(radius) if nominal else radius
            offsets = batch["offset"] * 1000
            if window in grip.SUPPORT_WINDOWS:
                yield (
                    obs,
                    np.column_stack((offsets, size, batch["lag"], kp, kv, mass, mu)),
                )
            else:
                yield (
                    obs,
                    np.column_stack(
                        (size, mass, mu, batch["lag"], offsets[:, 1], kp, kv)
                    ),
                )


def fit_readout(train, window=grip.LIFT):
    if window not in (*grip.SUPPORT_WINDOWS, grip.LIFT) or not train.size:
        raise ValueError("Expected a nonempty causal pickup fit")
    n, width = window.windows, window.width
    columns = SUPPORT_MODES - 1 if window in grip.SUPPORT_WINDOWS else len(CHANNELS)
    # Whiten the common encoder bias and independent per-sample noise.
    cov = np.eye(n) + np.ones((n, n))
    white = np.kron(np.linalg.inv(np.linalg.cholesky(cov)).T, np.eye(grip.CHANNELS))
    count = 2 * train.size
    center = sum(x.sum(0) for x, _ in _batches(train, window)) / count
    gram = np.zeros((width, width))
    cross = np.zeros((width, columns))
    offset = np.zeros(columns)
    for x, y in _batches(train, window):
        a = (x - center) @ white
        gram += a.T @ a
        cross += a.T @ y
        offset += y.sum(0)
    coef = white @ np.linalg.solve(gram + np.eye(width) * count * 2.1e-5**2, cross)
    projection = np.vstack((offset / count, coef))
    if window in grip.SUPPORT_WINDOWS:
        # Fold units into the affine map. Inference sees only a bounded
        # response to the first encoder windows, with no world state.
        projection[0] -= SUPPORT_CENTER
        projection /= SUPPORT_SCALE
        return dict(support_center=center, support_projection=projection)
    return dict(center=center, projection=projection)


def support_window(weights):
    center = weights["support_center"]
    if "support_waves" in weights:
        waves = weights["support_waves"]
        if waves.ndim != 3:
            raise ValueError("Invalid lift calibration")
        window = grip.support_from_steps(waves.shape[1])
        if center.shape != (window.width,) or (
            window.preset and np.any(waves[1:, : window.preset])
        ):
            raise ValueError("Invalid lift calibration for prequeued support")
        return window
    for window in grip.SUPPORT_WINDOWS:
        if center.shape == (window.width,):
            return window
    raise ValueError("Invalid support encoder width")


def support_signals(angles, weights):
    window = support_window(weights)
    if angles.shape[-1] != window.width:
        label = "two" if window.windows == grip.QUICK_SUPPORT.windows else "three"
        raise ValueError(f"Expected the first {label} closed encoder windows only")
    w = weights["support_projection"]
    centered = angles - weights["support_center"]
    x = centered @ w[1:] + w[0]
    if window.windows == grip.QUICK_SUPPORT.windows:
        hidden = centered
        for layer in range(2):
            a = weights[f"support_residual_{layer}"]
            y = hidden @ a[1:] + a[0]
            hidden = y / (1.0 + np.exp(np.minimum(-y, 700.0)))
        a = weights["support_residual_2"]
        x += hidden @ a[1:] + a[0]
    return np.concatenate((np.ones_like(x[..., :1]), x.clip(-1, 1)), axis=-1)


def support_delta(angles, weights):
    signals = support_signals(angles, weights)
    waves = weights["support_waves"].reshape(SUPPORT_MODES, -1)
    return (signals @ waves).reshape(
        *angles.shape[:-1], support_window(weights).steps, UPPER
    )


def support_waves(nodes, window=grip.SUPPORT):
    curve = basis(window.steps - window.preset, SUPPORT_NODES)
    waves = curve @ nodes.reshape(SUPPORT_MODES, SUPPORT_NODES, UPPER)
    if window.preset:
        waves = np.pad(waves, ((0, 0), (window.preset, 0), (0, 0)))
    return waves


def predict(angles, weights):
    if angles.shape[-1] != WIDTH:
        raise ValueError("Expected the first eight closed encoder windows only")
    w = weights["projection"]
    return (angles - weights["center"]) @ w[1:] + w[0]


def validate_readout(valid, weights):
    changed, nominal = [], []
    for x, labels in _batches(valid):
        d = np.abs(predict(x, weights)[:, 0] - labels[:, 0])
        changed.append(d[labels[:, 0] != 0])
        nominal.append(d[labels[:, 0] == 0])

    def summary(values):
        a = np.concatenate(values)
        return np.percentile(a, [50, 95, 99, 100]).tolist() if len(a) else []

    return dict(
        validation_pairs=valid.size,
        changed_radius_abs_mm_p50_p95_p99_max=summary(changed),
        zero_radius_abs_mm_p50_p95_p99_max=summary(nominal),
    )


def encode(angles, weights):
    values = predict(angles, weights)
    return np.stack(features(*np.moveaxis(values, -1, 0)), axis=-1)


def expand(nodes, weights):
    waves = basis() @ nodes.reshape(-1, NODES, UPPER)
    return dict(
        **weights, waves=np.pad(waves, ((0, MODES - len(waves)), (0, 0), (0, 0)))
    )


def load_weights(path):
    shapes = dict(
        center=(WIDTH,),
        projection=(WIDTH + 1, len(CHANNELS)),
        waves=(MODES, STEPS, UPPER),
    )
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    if "support_waves" in result:
        if "support_center" not in result:
            raise ValueError("Invalid lift calibration")
        window = support_window(result)
        shapes.update(
            support_center=(window.width,),
            support_projection=(window.width + 1, SUPPORT_MODES - 1),
            support_waves=(SUPPORT_MODES, window.steps, UPPER),
        )
        if window.windows == grip.QUICK_SUPPORT.windows:
            shapes.update(
                support_residual_0=(window.width + 1, SUPPORT_HIDDEN),
                support_residual_1=(SUPPORT_HIDDEN + 1, SUPPORT_HIDDEN),
                support_residual_2=(SUPPORT_HIDDEN + 1, SUPPORT_MODES - 1),
            )
    if (
        set(result) != set(shapes)
        or any(
            x.shape != shapes[k] or x.dtype.kind != "f" or not np.isfinite(x).all()
            for k, x in result.items()
        )
        or any(np.any(x[:, -1]) for k, x in result.items() if k.endswith("waves"))
    ):
        raise ValueError("Invalid lift calibration")
    return result
