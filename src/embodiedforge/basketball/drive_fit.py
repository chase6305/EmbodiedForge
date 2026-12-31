"""Fit the adaptive G1 shot with uncertain arm dynamics.

Only the forward simulator sees the sampled drive and ball parameters.
Keep the nominal reference and motor scaling on the actor. Each row pairs
the measured joint history with the error at the achieved crossing.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from . import grip_history as grip
from .adaptive import DRIVE_MODES
from .adaptive_fit import _grid, _initial, _inverse_batch, _projection
from .scene import ArmDynamics, build_scene

PROFILES = 288
THROWS = 32
SEED = 871253
SIGMA = 0.00031
SENSOR_PROFILES = 128
SENSOR_SHOTS = 16
SENSOR_SEED = 984711


def profiles(seed, count=PROFILES):
    """Balance changes to the ball, one drive quantity and combined changes."""
    rng = np.random.default_rng(seed)
    keys = ("kp_scale", "kv_scale", "mass_scale", "armature_scale", "damping")
    for i in range(count):
        friction, mass = rng.uniform([0.75, 0.58], [1.1, 0.63])
        p, v, m, a, d = rng.uniform(-1, 1, 5) * [0.04, 0.04, 0.015, 0.035, 0.03]
        group = i % 8
        if group in (2, 4) or i % 32 == 0:
            friction, mass = 0.90, 0.605
        change = dict(zip(keys, (1 + p, 1 + v, 1 + m, 1 + a, abs(d)), strict=True))
        if group < 2:
            change = {}
        elif group < 4:
            key = keys[(i // 8) % len(keys)]
            change = {key: change[key]}
        elif group < 6:
            change = {
                k: value
                for k, value in change.items()
                if k in keys[:2] or rng.random() > 0.5
            }
        yield {
            "friction": float(friction),
            "mass": float(mass),
            "dynamics": ArmDynamics(**change),
        }


def _sensor_examples(source, index, spec):
    """Independent loaded lifts, stopping at the last encoder sample."""
    import mujoco as mj
    from mujoco import rollout

    rng = np.random.default_rng([923, index])
    model = build_scene(source, form="adaptive", **spec)
    n = SENSOR_SHOTS
    offsets = rng.uniform(-1, 1, (n, 3)) * [0.003, 0.002, 0.002]
    offsets[n // 2] = 0
    lag = rng.integers(0, 11, n)
    lag[::4] = 0
    state, base = _initial(model, offsets)
    ticks = np.maximum(0, np.arange(grip.READOUT) - lag[:, None])
    trace = rollout.rollout(model, mj.MjData(model), state, base[ticks])[0]
    angles = grip.measure(trace[..., 8:37], first_step=1, sigma=0.00026, seed=rng)
    dynamics = spec["dynamics"]
    # Supervise a scalar drive-response indicator. The actor receives only
    # joint observations, never these world parameters or the actual delay.
    signal = (dynamics.kp_scale - dynamics.kv_scale) / 0.06
    return angles, np.full((n, 1), signal)


@torch.no_grad()
def fit_stance_sensor(policy, source, threads):
    """Fit a bounded linear readout in encoder space, independent of aim."""

    def gather(task):
        return _sensor_examples(source, *task)

    tasks = enumerate(profiles(SENSOR_SEED, SENSOR_PROFILES))
    with ThreadPoolExecutor(max_workers=min(SENSOR_PROFILES, threads)) as pool:
        angles, signals = zip(*pool.map(gather, tasks), strict=True)
    x = torch.from_numpy(np.vstack(angles)) - policy.center
    y = torch.from_numpy(np.vstack(signals))
    mean_x, mean_y = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    centered = x - mean_x
    gram = centered.T @ centered
    gram.diagonal().add_(len(x) * 0.00008**2)
    slope = torch.linalg.solve(gram, centered.T @ (y - mean_y))
    bias = mean_y - mean_x @ slope
    weights = torch.cat((bias, slope))
    if not torch.isfinite(weights).all():
        raise ArithmeticError("Non-finite stance sensor")
    policy.stance_sensor.copy_(1.12 * weights)
    return (x @ slope + bias - y).square().mean().sqrt().item()


def examples(policy, source, seed, threads, *, count=PROFILES):
    """Consume the same independent rollout streams for any worker count."""

    def simulate(task):
        index, spec = task
        model = build_scene(source, form=policy.form, **spec)
        rng = np.random.default_rng([seed + 4812, index])
        target, offsets, delay = _grid(rng, THROWS, extended=True, wider=index % 3 == 1)
        delay[::5] = 0
        return _inverse_batch(policy, model, target, offsets, delay)

    jobs = enumerate(profiles(seed, count))
    with ThreadPoolExecutor(max_workers=min(count, threads)) as pool:
        return torch.cat(list(pool.map(simulate, jobs)))


@torch.no_grad()
def _fit(policy, data):
    """Accumulate normal equations in chunks instead of storing all the features."""
    angles, target, delta = data.split((grip.WIDTH, 2, 2), dim=1)
    _projection(policy, angles)
    rng = np.random.default_rng(4822)
    bias = rng.normal(size=(len(data), 1, grip.CHANNELS))
    jitter = rng.normal(size=(len(data), grip.WINDOWS, grip.CHANNELS))
    # Averaging 16 independent readings divides the standard deviation by 4.
    error = torch.from_numpy((jitter + bias).reshape(angles.shape)) * (SIGMA / 4)
    n = policy.feedback.shape[0]
    gram = angles.new_zeros(n, n)
    right = torch.zeros_like(policy.feedback)
    chunk = 1536
    for start in range(0, len(data), chunk):
        s = slice(start, start + chunk)
        for sign in (0, 1, -1):
            f = policy.features(target[s], angles[s] + sign * error[s])
            gram.addmm_(f.T, f)
            right.addmm_(f.T, delta[s])
    gram.diagonal().add_(5.0)
    weights = torch.linalg.solve(gram, right)
    if not torch.isfinite(weights).all():
        raise ArithmeticError("Non-finite drive feedback fit")
    policy.feedback.copy_(weights)
    return torch.cat(
        [
            policy.features(t, a) @ weights - y
            for t, a, y in zip(
                target.split(chunk),
                angles.split(chunk),
                delta.split(chunk),
                strict=True,
            )
        ]
    )


def fit_feedback(policy, source, threads, updates):
    if not torch.any(policy.direction):
        raise ValueError("Fit adaptive aim before calibrating drive feedback")
    policy.reset_feedback(DRIVE_MODES)
    batches = deque(maxlen=3)
    for i in range(updates):
        new = examples(policy, source, SEED + i, threads)
        if len(new) < PROFILES * THROWS // 2:
            raise ValueError("Too few usable launches for drive feedback")
        batches.append(new)
        data = torch.cat(list(batches))
        error = _fit(policy, data)
        yield {
            "stage": "drive-feedback",
            "updates": i + 1,
            "batch": len(data),
            "seed": SEED + i,
            "profiles": PROFILES,
            "simulated": PROFILES * THROWS,
            "retained": len(new),
            "encoder_sigma_rad": SIGMA,
            "inverse_mean_cm": 100 * error.norm(dim=1).mean().item(),
            "loss": error.square().sum(1).mean().item(),
            "max_delay_ticks": 10,
        }
