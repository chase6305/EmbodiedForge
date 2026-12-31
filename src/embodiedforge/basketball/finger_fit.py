"""Predict load sharing from the delayed joint history preceding the throw.

The native rollout supplies labels only during training. The deployed
readout is a bounded linear function of the existing 195 encoder means.
Its four coordinates stay independent of subsequent aim recalibration.
"""

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
import torch
from mujoco import rollout

from . import grip_history as grip
from .adaptive import FINGER_MODES, LATERAL, RANGE
from .adaptive_fit import _initial
from .drive_fit import profiles
from .hand_geometry import PATCHES, contact_name, region
from .scene import scene_xml

SEED = 59123
WORLDS = 320
SHOTS = 20
PUSH = slice(231 - grip.START, 260 - grip.START)


def _instrument(source, spec):
    """Measure every patch belonging to the two pushing fingers."""
    root = scene_xml(
        source, form="adaptive", mass=spec["mass"], friction=spec["friction"]
    )
    sensors = ET.SubElement(root, "sensor")
    signs = []
    for part in PATCHES:
        digit = region(part)
        if digit not in (0, 1):
            continue
        ET.SubElement(
            sensors,
            "contact",
            data="force",
            geom1=contact_name("right", part),
            geom2="ball",
        )
        signs.append(1.0 if digit == 0 else -1.0)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    spec["dynamics"].apply(model)
    return model, np.array(signs)


@torch.no_grad()
def _sample(policy, source, index, spec):
    rng = np.random.default_rng([SEED, index])
    model, signs = _instrument(source, spec)
    delay = rng.integers(0, 11, SHOTS)
    offsets = rng.uniform(-1, 1, (SHOTS, 3)) * [0.003, 0.002, 0.002]
    targets = rng.uniform([2.0, -0.062], [3.2, 0.062], (SHOTS, 2))
    targets[:3] = [[2.0, 0.0], [2.6, 0.0], [3.2, 0.0]]
    offsets[:3] = 0
    delay[:3] = 0
    targets[3:6, 0] = rng.uniform(2.99, 3.2, 3)
    delay[3:5] = rng.integers(7, 11, 2)
    initial, nominal = _initial(model, offsets)
    ticks = np.maximum(0, np.arange(grip.START + 10) - delay[:, None])
    data = mj.MjData(model)
    trace = rollout.rollout(model, data, initial, nominal[ticks])[0]
    first = trace[np.arange(SHOTS), grip.START + delay - 1]
    angles = grip.measure(trace[:, :, 8:37], first_step=1, sigma=0.00022, seed=rng)
    obs = torch.from_numpy(np.column_stack((targets, angles)))
    commands = policy(obs)[:, : PUSH.stop].contiguous().numpy()
    values = rollout.rollout(model, data, first, commands)[1]
    normal = values.reshape(SHOTS, PUSH.stop, len(signs), 3)[:, PUSH, :, 0]
    return np.column_stack(
        (
            angles - policy.center.numpy(),
            policy.corrected_aim(obs).numpy(),
            normal @ signs,
        )
    )


def _projection(data, split):
    """Fit range-dependent ridge regression, then compress its encoder columns.

    Remove predictable variation with aim first. Both the fixed and
    range-linear components must use the same encoder coordinates at runtime.
    Compute the SVD in sample space so scarcely excited directions do not
    dominate just because their raw coefficients are large.
    """
    x = data[:, : grip.WIDTH]
    aim = data[:, grip.WIDTH : grip.WIDTH + 2]
    target = data[:, grip.WIDTH + 2 :]
    d = (aim[:, :1] - 2.6) / RANGE
    y = aim[:, 1:] / LATERAL
    base = np.hstack((np.ones_like(d), d, y, d * d, d * y, d**3, y * d * d))
    features = np.hstack((base, x, x * d))
    train = features[:split]
    gram = train.T @ train
    k = base.shape[1]
    gram[k:, k:] += np.eye(2 * grip.WIDTH) * split * 0.000096**2
    w = np.linalg.solve(gram, train.T @ target[:split])
    combined = np.hstack(np.split(w[k:], 2, axis=0))
    affine = np.vstack((-x[:split].mean(0) @ combined, combined))
    lifted = np.column_stack((np.ones(len(x)), x))
    _, scale, axes = np.linalg.svd(lifted[:split] @ affine, full_matrices=False)
    if not scale[FINGER_MODES - 1] > 1e-10:
        raise ValueError("Insufficient variation for finger feedback")
    readout = affine @ axes[:FINGER_MODES].T
    # A mode clips only after 2.7 standard deviations of the training set.
    readout /= 2.7 * scale[:FINGER_MODES] / np.sqrt(split)
    h = np.clip(lifted @ readout, -1, 1)

    def held_out_rms(design):
        fit = np.linalg.lstsq(design[:split], target[:split], rcond=None)[0]
        error = design[split:] @ fit - target[split:]
        return float(np.sqrt(np.mean(error**2)))

    return readout, {
        "aim_only_rms_n": held_out_rms(base),
        "encoder_rms_n": held_out_rms(np.hstack((base, h, h * d))),
        "clipped_fraction": float(np.mean(np.abs(h[split:]) == 1.0)),
    }


@torch.no_grad()
def fit_sensor(policy, source, threads, *, worlds=WORLDS):
    """Split by entire drive profiles and preserve the entering commands."""
    if policy.finger_sensor is not None:
        raise ValueError("Finger feedback is already fitted")
    if (
        type(worlds) is not int
        or worlds < 32
        or type(threads) is not int
        or threads < 1
    ):
        raise ValueError("Use at least 32 worlds and a positive thread count")

    def sample(args):
        return _sample(policy, source, *args)

    with ThreadPoolExecutor(max_workers=min(worlds, threads)) as pool:
        data = np.vstack(list(pool.map(sample, enumerate(profiles(SEED, worlds)))))
    split = worlds * 3 // 4
    readout, stats = _projection(data, split * SHOTS)
    if not np.isfinite(readout).all():
        raise ArithmeticError("Nonfinite finger projection")
    policy.enable_finger_feedback()
    policy.finger_sensor.copy_(torch.from_numpy(readout))
    policy.requires_grad_(False)
    return dict(
        seed=SEED,
        train_worlds=split,
        validation_worlds=worlds - split,
        shots_per_world=SHOTS,
        **stats,
    )


@torch.no_grad()
def transfer_sensor(policy, old_center, original, source, threads, *, worlds=160):
    """Recover the existing four launch inputs from a different lift.

    Simulate the two upper-body command sequences from identical free starts.
    Only joint angles through the readout time enter the linear regression.
    Keep the intercept so the centred shot retains the same finger response.
    """
    from . import adaptive_residual as residual
    from . import relaxed_lift
    from .motion import reference
    from .scene import build_scene

    if (
        not relaxed_lift.smooth(original)
        or relaxed_lift.cradle(original)
        or policy.finger_sensor is None
        or not policy.transition
        or policy.residual is not None
        or threads < 1
        or worlds < 4
    ):
        raise ValueError("Expected a progressive policy before residual calibration")
    before, controls = reference(original)

    def paired(index):
        spec = residual._contact_profile(index, smooth=True)
        offsets, lag, *_ = residual._contact_reset(index, smooth=True)
        model = build_scene(source, form="adaptive", **spec)
        state, after = _initial(model, offsets)
        if not relaxed_lift.cradle(model) or not np.array_equal(
            before, reference(model)[0]
        ):
            raise ValueError("The three-finger lift must preserve the ready pose")
        data = mj.MjData(model)
        ticks = np.maximum(0, np.arange(grip.READOUT) - lag[:, None])

        def encoders(targets):
            path = rollout.rollout(model, data, state, targets[ticks])[0]
            return grip.measure(path[..., 8:37], first_step=1)

        return encoders(controls), encoders(after)

    split = 3 * worlds // 4
    with ThreadPoolExecutor(max_workers=min(threads, worlds)) as pool:
        first, second = zip(*pool.map(paired, range(worlds)), strict=True)
    old = np.vstack(first) - old_center.numpy()
    new = np.vstack(second) - policy.center.detach().numpy()
    sensor = policy.finger_sensor.detach().numpy()
    y = old @ sensor[1:]
    n = split * residual.SHOTS
    x = new[:n]
    # Model a per-shot bias and white noise in the averaged observations.
    # The mean of sixteen samples has the same standard deviation as the bias.
    variance = (0.00026**2) / grip.SAMPLES
    covariance = np.kron(np.eye(grip.WINDOWS) + 1, np.eye(grip.CHANNELS))
    gram = x.T @ x + n * variance * covariance
    weights = np.linalg.solve(gram, x.T @ y[:n])
    if not np.isfinite(weights).all():
        raise ArithmeticError("Nonfinite transferred finger projection")
    a = np.clip(new[n:] @ weights + sensor[:1], -1, 1)
    b = np.clip(y[n:] + sensor[:1], -1, 1)
    policy.finger_sensor[1:].copy_(torch.from_numpy(weights))
    return {
        "training_worlds": split,
        "validation_worlds": worlds - split,
        "shots_per_world": residual.SHOTS,
        "validation_rmse": np.sqrt(np.mean((a - b) ** 2, axis=0)).tolist(),
    }
