"""Calibrate the remaining inverse error on complete, delayed G1 launches.

A profile stays wholly in training or validation. The head is supervised
in centimetres at the *achieved* crossing. Its input uses the same history
available at tick 212 as the exported actor. The true physics parameters
and future poses never enter the observation.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import mujoco as mj
import numpy as np
import torch
from mujoco import rollout

from . import grip_history as grip
from .adaptive import (
    CALIBRATED_CORRECTION_M,
    CALIBRATED_Y_LIMIT,
    CONTACT_ALLOWANCE_M,
    CONTACT_WIDTH,
    DRIVE_MODES,
    RESIDUAL_GAIN,
    RESIDUAL_WIDTH,
    RIM_ALLOWANCE_M,
)
from .adaptive_fit import _initial
from .launch import crossing, release_state
from .scene import RIM_HEIGHT, ArmDynamics, build_scene

PROFILES = 512
SHOTS = 28
SEED = 785936
MODEL_SEED = 1234
NOISE_SEED = 88712
SIGMA = 0.000052
BATCH = 320
CONTACT_BATCH = 512
CONTACT_SEED = SEED + 902
RESET_SEED = SEED + 7894
ENCODER_SIGMAS = (0.0, 0.00008, 0.00020, 0.00021, 0.00023, 0.00026)


# Structured corner coverage supplements the continuous drive distribution.
# The ordering and noise streams are local to each simulated profile.
CORNER_GROUPS = (5, 6, 7, 9)
CORNER_SIGMAS = (0.00006, 0.00019, 0.00020, 0.00021, 0.000225)
CORNER_SEED = 61


def settings(profiles=None, *, transition=False, smooth=False):
    profiles = PROFILES if profiles is None else profiles
    if type(profiles) is not int or profiles < 2:
        raise ValueError("Use at least two independent profiles for residual fitting")
    settings = {
        "profiles": profiles,
        "training_profiles": profiles * 13 // 16,
        "shots_per_profile": SHOTS,
        "model_seed": MODEL_SEED,
    }
    if transition:
        if smooth:
            settings.update(
                max_inverse_correction_m=CALIBRATED_CORRECTION_M,
                lateral_pulse_limit=CALIBRATED_Y_LIMIT,
                corner_groups_per_ten=CORNER_GROUPS,
                corner_seed=CORNER_SEED,
                corner_sigma_rad=CORNER_SIGMAS,
                corner_shots_per_profile=18,
            )
        return {
            **settings,
            "profiles_seed": CONTACT_SEED,
            "reset_seed": RESET_SEED,
            "encoder_sigma_rad": ENCODER_SIGMAS,
            "noise_applied": "before both aim and finger feedback",
            "hidden_width": CONTACT_WIDTH,
            "minibatch": CONTACT_BATCH,
            "gain": 1.0,
            "max_forward_bias_m": 0.0 if smooth else CONTACT_ALLOWANCE_M,
        }
    return {
        **settings,
        "profiles_seed": SEED,
        "noise_seed": NOISE_SEED,
        "window_sigma_rad": SIGMA,
        "bias_sigma_rad": SIGMA,
        "hidden_width": RESIDUAL_WIDTH,
        "minibatch": BATCH,
        "gain": RESIDUAL_GAIN,
        "max_forward_bias_m": RIM_ALLOWANCE_M,
    }


def _profile(rng, index):
    mass, mu = rng.uniform([0.58, 0.75], [0.63, 1.1])
    kp, kv, scale, armature, drag = rng.uniform(-1, 1, 5) * [
        0.033,
        0.033,
        0.011,
        0.027,
        0.02,
    ]
    if index % 8 in (2, 3):
        sign = 1 if index % 8 == 2 else -1
        kp = sign * rng.uniform(0.017, 0.032)
        kv = -sign * rng.uniform(0.017, 0.032)
    if index % 9 == 1:
        mass, mu = 0.605, 0.90
    dynamics = ArmDynamics(
        kp_scale=1 + kp,
        kv_scale=1 + kv,
        mass_scale=1 + scale,
        armature_scale=1 + armature,
        damping=abs(drag),
    )
    return dict(
        mass=mass, friction=mu, dynamics=dynamics if index % 8 else ArmDynamics()
    )


def _corners(index, group):
    rng = np.random.default_rng([CONTACT_SEED, index, CORNER_SEED])
    if group in (5, 6):
        # An odd stride modulo 128 visits every sign combination once
        # before repeating. Magnitudes are redrawn for each profile.
        row = index // 10 * 2 + group - 5
        bits = np.unpackbits(np.uint8((85 * row + 39) % 128))[1:].astype(float)
        return (2 * bits - 1) * rng.uniform(0.979, 1.004, 7)
    # Include both light and heavy balls near the low-friction extreme.
    z = rng.uniform(-1, 1, 7)
    z[:2] = [1 if group == 7 else -1, -1] * rng.uniform(0.83, 1.0, 2)
    z[2:] = np.sign(z[2:]) * rng.uniform(0.76, 1.008, 5)
    return z


def _contact_profile(index, *, smooth=False):
    """Include nearly simultaneous extremes, sampled continuously per world."""
    rng = np.random.default_rng([CONTACT_SEED, index])
    group = index % 10
    if index % 40 == 0:
        # Include the neighbourhood of the clean, central reset, in
        # addition to the much noisier distribution of delayed launches.
        mass, mu = rng.uniform([0.6049, 0.8995], [0.6051, 0.9005])
        return dict(mass=mass, friction=mu, dynamics=ArmDynamics())
    if group < 5:
        profile = _profile(rng, index)
        # Avoid repeating the one completely nominal profile across splits.
        if index % 8 == 0 and index % 9 == 1:
            profile["mass"], profile["friction"] = rng.uniform(
                [0.58, 0.75], [0.63, 1.10]
            )
        return profile
    z = rng.uniform(-1, 1, 7)
    if smooth and group in CORNER_GROUPS:
        z = _corners(index, group)
    elif group in (5, 6):
        z = np.sign(z) * rng.uniform(0.90, 1.01, 7)
    elif group == 7:
        z[:2] = rng.uniform([0.60, -1.0], [1.0, -0.70])
        z[2:] = np.sign(z[2:]) * rng.uniform(0.66, 1.0, 5)
    elif group == 8:
        z = np.sign(z) * rng.uniform(0.40, 1.02, 7)
    mass, mu, kp, kv, inertia, armature, drag = z
    return dict(
        mass=0.605 + mass * 0.025,
        friction=0.925 + mu * 0.175,
        dynamics=ArmDynamics(
            kp_scale=1 + kp * 0.03,
            kv_scale=1 + kv * 0.03,
            mass_scale=1 + inertia * 0.01,
            armature_scale=1 + armature * 0.025,
            damping=0.010 * (1 + np.clip(drag, -1, 1)),
        ),
    )


def _contact_reset(index, *, smooth=False):
    """Pair a difficult grip and queue length with both ends of the range."""
    rng = np.random.default_rng([RESET_SEED, index])
    lag = rng.integers(0, 11, SHOTS)
    lag[:3] = 0
    lag[3:6] = 10
    offsets = rng.uniform(-1, 1, (SHOTS, 3))
    offsets[:3] = 0
    offsets[3:12] = np.sign(offsets[3:12]) * rng.uniform(0.88, 1.0, (9, 3))
    offsets *= [0.003, 0.002, 0.002]
    if index % 9 == 0:
        offsets[12:, 0] *= 1.45
    targets = rng.uniform([1.95, -0.078], [3.25, 0.078], (SHOTS, 2))
    targets[:3] = [[2.0, 0], [2.6, 0], [3.2, 0]]
    targets[3:9, 0] = [2.0, 3.2, 2.04, 3.16, 2.0, 3.2]
    targets[3:12, 1] = np.sign(targets[3:12, 1]) * rng.uniform(0.05, 0.067, 9)
    sigma = rng.choice(ENCODER_SIGMAS)
    if index % 40 == 0:
        offsets[:14] = 0
        lag[:14] = 0
        targets[:14, 1] = 0
        sigma = 0.0
    elif smooth and index % 10 in CORNER_GROUPS:
        # Perturb near, middle and far bearings. Keep shots 0..2 clean
        # and retain the last seven continuously sampled requests.
        k = slice(3, 21)
        phase = rng.permutation(18)
        distance = np.repeat([2.0, 2.6, 3.2], 2)[phase % 6]
        sign = 1 - 2 * (phase % 2)
        targets[k, 0] = distance + rng.uniform(-0.022, 0.022, 18)
        targets[k, 1] = sign * distance * rng.uniform(0.0209, 0.0244, 18)
        lag[k] = rng.choice([0, 4, 7, 10], 18)
        offsets[k] = (
            np.sign(offsets[k])
            * rng.uniform(0.96, 1.004, (18, 3))
            * [0.003, 0.002, 0.002]
        )
        sigma = rng.choice(CORNER_SIGMAS)
    return offsets, lag, targets, sigma, rng


def _standard_reset(rng, index):
    lag = rng.integers(0, 11, SHOTS)
    lag[::6] = 0
    offsets = rng.uniform(-1, 1, (SHOTS, 3)) * [0.003, 0.002, 0.002]
    if index % 6 == 0:
        offsets[:, 0] *= 1.5
    offsets[:3] = 0
    xy = rng.uniform([1.98, -0.085], [3.22, 0.085], (SHOTS, 2))
    xy[:3] = [[2.0, 0], [2.6, 0], [3.2, 0]]
    xy[::9, 1] = 0
    if index % 8 in (2, 3):
        xy[3 : SHOTS // 3 + 3, 0] = rng.uniform(2.935, 3.21, SHOTS // 3)
    return offsets, lag, xy, 0.0, rng


@torch.no_grad()
def _example(policy, source, index):
    if policy.transition:
        profile = _contact_profile(index, smooth=policy.smooth)
        offsets, lag, xy, sigma, rng = _contact_reset(index, smooth=policy.smooth)
    else:
        rng = np.random.default_rng([SEED, index])
        profile = _profile(rng, index)
        offsets, lag, xy, sigma, rng = _standard_reset(rng, index)
    model = build_scene(source, form=policy.form, **profile)
    initial, base = _initial(model, offsets)
    ticks = np.maximum(0, np.arange(grip.START + 10) - lag[:, None])
    trace = rollout.rollout(model, mj.MjData(model), initial, base[ticks])[0]
    # Trace includes time in column zero. The launch starts when the queued
    # command first reaches the actuators. Measurement always ends earlier.
    start = trace[np.arange(SHOTS), grip.START + lag - 1]
    angles = torch.from_numpy(
        grip.measure(trace[..., 8:37], first_step=1, sigma=sigma, seed=rng)
    )
    return launch_examples(policy, model, start, angles, xy)


@torch.no_grad()
def launch_examples(policy, model, start, angles, xy):
    """Fork each delayed pre-release state and simulate the new arm pulses."""
    aim = policy.corrected_aim(torch.cat((torch.from_numpy(xy), angles), dim=1))
    commands = policy.aimed(aim, angles)
    path = rollout.rollout(model, mj.MjData(model), start, commands.numpy())[0]
    actual, height = crossing(release_state(torch.from_numpy(path[:, :, 1:])))
    if not (height > RIM_HEIGHT).all() or not torch.isfinite(actual).all():
        raise ValueError("Fit a full arc before calibrating the remaining aim error")
    # At a clip boundary multiple requests issue identical pulses. Use
    # the actual command here so inverse labels remain single-valued.
    applied = policy.applied_aim(aim) if policy.transition else aim
    return torch.cat((angles, actual, applied - actual), dim=1)


def _examples(policy, source, threads, profiles):
    with ThreadPoolExecutor(max_workers=min(threads, profiles)) as pool:
        rows = pool.map(lambda i: _example(policy, source, i), range(profiles))
        data = torch.cat(list(rows))
        return data if policy.transition else data.float()


def _pack(actor, data, rng):
    angles, target, delta = data.split((grip.WIDTH, 2, 2), 1)
    noise = torch.randn(
        len(data), grip.WINDOWS, grip.CHANNELS, generator=rng, dtype=data.dtype
    )
    bias = torch.randn(len(data), 1, grip.CHANNELS, generator=rng, dtype=data.dtype)
    angles = angles + (noise + bias).flatten(1) * SIGMA
    estimate = actor.features(target, angles) @ actor.feedback
    return actor.residual_features(target, angles), (delta - estimate) * 100


@torch.no_grad()
def _contact_features(actor, data):
    # Each measured history already includes readout error and actually
    # drove the simulated launch. Adding noise again would change the finger
    # response while retaining the old ball trajectory. Project in chunks
    # so the large quadratic matrix never spans all shots at once.
    inputs, labels = [], []
    for rows in data.split(1536):
        angles, target, delta = rows.split((grip.WIDTH, 2, 2), 1)
        estimate = actor.features(target, angles) @ actor.feedback
        inputs.append(actor.residual_features(target, angles, estimate).float())
        labels.append(((delta - estimate) * 100).float())
    return torch.cat(inputs), torch.cat(labels)


def fit(policy, source, threads, profiles, epochs, *, examples=None):
    """Freeze the APG motion, stance and quadratic encoder map during fitting."""
    if (
        policy.stance_sensor is None
        or not torch.any(policy.stance_sensor)
        or policy.origin.shape[1] != DRIVE_MODES
        or not torch.any(policy.projection)
    ):
        raise ValueError(
            "Fit the drive feedback and stance sensor before residual calibration"
        )
    policy.requires_grad_(False)
    config = settings(profiles, transition=policy.transition, smooth=policy.smooth)
    collect = _examples if examples is None else examples
    data = collect(policy, source, threads, config["profiles"])
    if examples is not None and (
        data.shape != (config["profiles"] * SHOTS, grip.WIDTH + 4)
        or data.dtype != (torch.float64 if policy.transition else torch.float32)
        or not all(torch.isfinite(x).all() for x in data.split(2048))
    ):
        raise ValueError("Expected finite launch examples in reset order")
    split = config["training_profiles"] * SHOTS
    # Keep both streams local. Loader calls and unrelated experiments must
    # not change the permutations or the sensor perturbations.
    order = torch.Generator()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(MODEL_SEED)
        model = policy.new_residual()
        order.set_state(torch.get_rng_state())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.005, weight_decay=0.02, fused=policy.transition
    )
    noise = torch.Generator().manual_seed(NOISE_SEED)
    if policy.transition:
        projected, labels = _contact_features(policy, data)
        features, target = projected[:split], labels[:split]
        validation, expected = projected[split:], labels[split:]
        del data
    else:
        actor = deepcopy(policy).float()
        validation, expected = _pack(actor, data[split:], noise)
    baseline = expected.norm(dim=1).mean().item()
    for epoch in range(epochs):
        scale, floor = (0.0038, 0.00014) if policy.transition else (0.0035, 0.00018)
        rate = scale * (0.5 + 0.5 * np.cos(np.pi * epoch / epochs)) + floor
        optimizer.param_groups[0]["lr"] = rate
        if not policy.transition:
            features, target = _pack(actor, data[:split], noise)
        for batch in torch.randperm(split, generator=order).split(config["minibatch"]):
            optimizer.zero_grad(set_to_none=True)
            error = target[batch] - model(features[batch])
            error.square().mean().backward()
            optimizer.step()
        step = epoch + 1
        if step not in (1, 5, epochs) and step % 20:
            continue
        with torch.no_grad():
            train = (target - model(features)).norm(dim=1)
            valid = (expected - model(validation)).norm(dim=1)
            if not torch.isfinite(valid).all() or not torch.isfinite(train).all():
                raise ArithmeticError("Non-finite residual fit")
            policy.enable_residual()
            policy.residual.load_state_dict(model.state_dict())
            policy.residual.requires_grad_(False)
            metrics = {
                "stage": "drive-residual",
                "updates": step,
                "batch": split,
                "validation": len(valid),
                "train_inverse_mean_cm": train.mean().item(),
                "validation_baseline_cm": baseline,
                "validation_inverse_mean_cm": valid.mean().item(),
                "validation_inverse_p95_cm": torch.quantile(valid, 0.95).item(),
                "validation_inverse_max_cm": valid.max().item(),
            }
        yield metrics
