"""Fit a shared, noise-aware arm observer on actual delayed launch prefixes."""

import numpy as np
import torch

from .adjoint import LaunchAdjoint
from .arm_sensors import FIRST, LAST, RANK, ArmCalibration, bins
from .lift_training import _cases, _ready, _variants
from .motion import AVERAGE, DECISION, LIFT_SAMPLES, measure_late
from .observer import ENDS


@torch.no_grad()
def fit_arms(
    policy,
    source,
    *,
    batch,
    seed,
    physics,
    threads,
    widen_grip=False,
    derate=False,
    long_delays=False,
):
    """Sample only up to the second observation. The APG controller stays frozen."""
    previous = None
    rng = np.random.default_rng(seed)
    rows = []
    for i, (mass, mu, drive, delay, centered, _) in enumerate(
        _variants(derate, long_delays)
    ):
        if previous != (mass, mu, drive):
            sim = LaunchAdjoint.build(
                source,
                physics=physics,
                threads=threads,
                form="overhead",
                mass=mass,
                friction=mu,
                dynamics=drive,
            )
            previous = mass, mu, drive
        targets, offsets = _cases(batch, seed + i + 1, 0 if centered else 1.09)
        if widen_grip:
            offsets[::3, 0] *= 1.6
        lead = _ready(sim.model, offsets, delay)
        end = ENDS[-1]
        measured = lead[:, end - AVERAGE : end, [36, 38]].mean(1)
        ideal = lead[:, end + delay - AVERAGE : end + delay, [36, 38]].mean(1)
        # Include imperfect first estimates so the second readout learns
        # the response to the commands actually sent to the motors.
        noise = 0 if centered or i % 4 == 0 else (0.000065 if i % 3 else 0.00022)
        early = np.column_stack((targets, ideal + rng.normal(0, noise, (batch, 2))))
        commands = policy(torch.as_tensor(early)).numpy()
        prefix = commands[:, : LAST - DECISION - delay]
        middle = sim.forward_batch(lead[:, -1], prefix).states[:, 1:]
        x = np.concatenate((lead, middle), axis=1)
        late = measure_late(x, first_step=1, ends=LIFT_SAMPLES)
        late[:, :, :2] += (ideal - measured)[:, None]
        ball = x[:, :, [36, 38]].reshape(batch, -1)
        arms = bins(x[:, :, 7 + FIRST : 36]).reshape(batch, -1)
        rows.append(
            np.column_stack((ball, arms, early, ideal, late.reshape(batch, -1)))
        )

    data = np.concatenate(rows)
    values, vectors = np.linalg.eigh(np.cov(data, rowvar=False))
    factor = vectors[:, -RANK:] * np.sqrt(values[-RANK:].clip(min=0))
    return ArmCalibration(data.mean(0), factor), {
        "samples": len(data),
        "rank": RANK,
        "observation_steps": [ENDS[-1], LAST],
        "actor_frozen": True,
        "ball_packets_required": 0,
    }


@torch.no_grad()
def fit_delayed(policy, record, source, *, batch, seed):
    """Calibrate residual landing error using noisy arm-only sensor histories.

    Timing, left/right dynamics and grip offsets affect the hidden state in
    similar ways across short windows. Execute both decisions in the same
    order as at inference, with the existing actor and lift basis frozen.
    Simulation labels are the errors at the descending rim crossing.
    """
    from .arm_sensors import BIN, CHANNELS, ArmFilter
    from .correction import _native
    from .launch import crossing, release_state
    from .lift import LiftCorrection
    from .motion import LATE_INPUTS, LIFT_STEP
    from .scene import build_scene

    calibration = ArmCalibration.load(record["encoders"])
    correction = LiftCorrection.load(record)
    arm = ArmFilter(calibration, correction)
    rng = np.random.default_rng(seed)
    previous = None
    data = []
    before = LIFT_STEP - DECISION

    def input_at(states, end, noise):
        angle = bins(states[:, :end, 7 + FIRST : 36]) + noise[:, : end // BIN]
        return angle.reshape(batch, -1)

    for i, (mass, mu, drive, delay, centered, _) in enumerate(_variants(True, True)):
        if delay < 3:
            continue
        if previous != (mass, mu, drive):
            model = build_scene(
                source, form="overhead", mass=mass, friction=mu, dynamics=drive
            )
            previous = mass, mu, drive
        targets, offsets = _cases(batch, seed + i + 47, 0 if centered else 1.06)
        hold = _ready(model, offsets, delay)
        # Each joint has independent jitter plus a bias shared across bins.
        noise = rng.normal(size=(batch, LAST // BIN, CHANNELS)) / np.sqrt(BIN)
        noise += 0.25 * rng.normal(size=(batch, 1, CHANNELS))
        sigma = rng.choice([0, 0.1, 0.1, 0.1, 0.14, 0.16, 0.2, 0.26], batch)
        noise *= sigma[:, None, None] * 0.001

        x = input_at(hold, ENDS[-1], noise)
        obs = np.column_stack((targets, x @ arm.first.weight + arm.first.bias))
        actions = policy(torch.as_tensor(obs)).numpy()
        lift = _native(model, hold[:, -1], actions[:, :before])
        x = input_at(np.concatenate((hold, lift), axis=1), LAST, noise)
        late = np.column_stack((x, obs)) @ arm.late.weight + arm.late.bias
        sensors = np.column_stack((obs, late))
        commands = actions[:, before:] + correction(torch.as_tensor(sensors)).numpy()
        follow = _native(model, lift[:, -1], commands)
        xy, _ = crossing(release_state(torch.as_tensor(follow)))
        data.append((sensors, xy.numpy() - targets, sigma))
    inputs, error, sigma = (np.concatenate(rows) for rows in zip(*data, strict=True))

    # Use the same quadratic features as the APG lift but learn a new
    # whitening transform for the much more correlated estimated signals.
    mean = inputs.mean(0)
    variance = np.r_[0, 0, np.full(LATE_INPUTS - 2, 0.000018**2)]
    covariance = np.cov(inputs, rowvar=False) + np.diag(variance)
    transform = np.linalg.inv(np.linalg.cholesky(covariance).T)
    z = np.clip((inputs - mean) @ transform, -5.0, 5.0)
    i, j = np.triu_indices(LATE_INPUTS)
    features = np.column_stack((np.ones(len(z)), z, z[:, i] * z[:, j]))
    penalty = np.ones(features.shape[1])
    penalty[: 1 + LATE_INPUTS] = 0.01
    prior = np.where(sigma > 0.25, 0.45, np.where(sigma == 0, 2.0, 1.0))
    weights = prior
    for _ in range(3):
        matrix = features.T @ (weights[:, None] * features)
        rhs = features.T @ (weights[:, None] * -error)
        coeff = np.linalg.solve(matrix + np.diag(penalty) * (len(z) * 0.08), rhs)
        residual = np.linalg.norm(error + features @ coeff, axis=1)
        weights = prior * np.minimum(1.0, 0.04 / np.maximum(residual, 0.001))
    return {
        "mean": mean.tolist(),
        "transform": transform.tolist(),
        "weights": coeff.tolist(),
    }, {
        "samples": len(z),
        "actor_frozen": True,
        "basis_frozen": True,
        "mean_before_cm": float(np.linalg.norm(error, axis=1).mean() * 100),
        "linearized_mean_cm": float(residual.mean() * 100),
    }
