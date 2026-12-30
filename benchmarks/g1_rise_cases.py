"""Measured G1 pickup histories shared by rise training and native audits."""

import json
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
from g1_ball_trials import delayed_lift, load_trials, measured_lift
from g1_contact_trials import spec, trial_model
from g1_lift_readout import load_weights, support_delta, support_window
from g1_rise import WINDOW, observe
from g1_support_cases import (
    CORNERS,
    RADII,
    STRESS_LAG,
    STRESS_NOISE,
    STRESS_OFFSET,
    STRESS_SEED,
    perturb,
)
from g1_support_sensors import instrumented_profile
from record_g1_support import commands

from embodiedforge.basketball import adaptive_residual as domain
from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.scene import BALL_MASS, DT, MIDDLE_CAPSULE_SHA256
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Trial:
    positions: np.ndarray
    delay: np.ndarray
    targets: np.ndarray
    sigma: float
    seed: object
    dynamics: np.ndarray
    shift: np.ndarray
    previous: np.ndarray | None = None


def training(source, directory):
    """Expose only the training partition of the paired pickup."""
    import mujoco as mj

    pairs, info = load_trials(directory, source)
    if (
        info["court_sha256"] != MIDDLE_CAPSULE_SHA256
        or info["mujoco"] != mj.__version__
        or not info.get("transfer_run_sha256")
        or not info.get("lift_sha256")
        or "rise_run_sha256" in info
        or info.get("support_timing") != WINDOW.contract()
    ):
        raise ValueError("Expected original capsule pickup trials")
    weights = load_weights(directory / "lift.npz")
    if support_window(weights) != WINDOW:
        raise ValueError("Expected the prequeued two-window support")
    return pairs[: info["training_profiles"]], weights, info


def teacher_info(initial, info):
    manifest = json.loads((initial / "deploy/manifest.json").read_bytes())
    train = json.loads((initial / "train/run.json").read_bytes())
    if (
        manifest["policy_sha256"] != file_sha256(initial / "deploy/policy.onnx")
        or manifest["court_sha256"] != info["court_sha256"]
        or train["checkpoint_sha256"] != manifest["checkpoint_sha256"]
        or train["checkpoint_sha256"] != file_sha256(initial / "train/checkpoint.json")
        or any(
            train.get(key) != info[key]
            for key in ("court_sha256", "pairs_sha256", "lift_sha256")
        )
    ):
        raise ValueError("Different teacher, court or preceding lift")
    return manifest


def paired(rows, i, *, nominal=False):
    """Repeat both the motor draw and the noise sequence of a training row."""
    if not 0 <= i < len(rows):
        raise ValueError("Rise cases must come from training")
    return paired_group(rows[i], i, nominal=nominal)


def paired_group(group, i, *, nominal=False):
    """Reconstruct one known batch, including a fresh replay for the viewer."""
    offsets, delay, targets, sigma, seed = domain._contact_reset(i, smooth=True)
    if not all(
        np.array_equal(group[k], a)
        for k, a in (("lag", delay), ("target", targets), ("offset", offsets))
    ):
        raise ValueError("Reset differs from recorded training case")
    return Trial(
        offsets,
        delay,
        targets,
        sigma,
        seed,
        group["dynamic"][0],
        np.zeros(5) if nominal else group["shift"][0],
        group["nominal_angles" if nominal else "angles"],
    )


def corner(profile, radius, *, seed=STRESS_SEED):
    """Pick a mixed-range release independently of the two support decisions."""
    if not 0 <= profile < len(CORNERS) or radius not in RADII:
        raise ValueError("Expected an in-range rise corner")
    j = np.arange(len(STRESS_LAG))
    x = np.array([2.0, 2.60, 3.199])[(profile + j // 4) % 3]
    targets = np.column_stack((x, x * 0.0234 * np.where((profile + j) % 2, 1, -1)))
    return Trial(
        STRESS_OFFSET,
        STRESS_LAG,
        targets,
        STRESS_NOISE,
        seed + int(profile),
        np.asarray(CORNERS[profile]),
        perturb(profile, radius, stress=True),
    )


def supplementary(i, *, boundary):
    """Rebuild an independent training reset, including motor delay and noise."""
    from g1_pad_trials import sample

    if type(i) is not int or i < 0 or type(boundary) is not bool:
        raise ValueError("Invalid supplementary support profile")
    group, sigma, seed = sample(i, boundary=boundary)
    return Trial(
        group["offset"],
        group["lag"].astype(int),
        group["target"],
        sigma,
        seed,
        group["dynamic"][0],
        group["shift"][0],
    )


def centered(profile):
    """Anchor the clean throw and perturb one reset variable at a time.

    The ordinary paired resets contain noise and actuator lag. Recreate
    the default ball and motors directly, without reading a recording or
    using observations from the evaluation set. The shooter's command is
    still computed from the same measured encoder windows.
    """
    if type(profile) is not int or not 0 <= profile <= 20:
        raise ValueError("Invalid centered pickup profile")
    targets = np.array([[2.0, 0.02], [2.6, 0.0], [3.19, -0.03]])
    positions = np.zeros((len(targets), 3))
    lag = np.zeros(len(targets), dtype=int)
    sigma = 0.0
    dynamics = np.array([BALL_MASS, 0.9, 1, 1, 1, 1, 0])
    shift = np.zeros(5)
    if profile:
        axis, level = divmod(profile - 1, 2)
        sign = (-1, 1)[level]
        if axis < 3:
            positions[:, axis] = 0.0011 * sign
        elif axis == 3:
            lag[:] = level + 1
        elif axis == 4:
            dynamics[0] += 0.008 * sign
        elif axis == 5:
            dynamics[1] += 0.08 * sign
        elif axis == 6:
            shift[0] = 0.35 * sign
        elif axis in (7, 8):
            dynamics[axis - 5] += 0.012 * sign
        else:
            sigma = 0.00022 * (level + 1)
    return Trial(positions, lag, targets, sigma, 452967 + profile, dynamics, shift)


def centered_cases():
    """Include every target at reset, then rotate the perturbed targets."""
    return [
        dict(
            kind="center",
            profile=i,
            slots=[0, 1, 2] if i == 0 else [i % 3],
            substeps=factor,
        )
        for i in range(21)
        for factor in (1, 2, 4)
    ]


def training_trial(rows, case):
    """Restore the original encoder batch before selecting its training slots."""
    if case["kind"] == "center":
        return centered(case["profile"])
    if case["kind"] == "supplement":
        return supplementary(case["profile"], boundary=case["boundary"])
    if case["kind"] == "corner":
        return corner(case["profile"], case["radius_mm"])
    if case["kind"] == "paired" and type(case["nominal"]) is bool:
        return paired(rows, case["profile"], nominal=case["nominal"])
    raise ValueError("Unknown rise training case")


def setup(source, trial, weights, factor, *, sensors=False):
    """Get the preceding policy's joint histories at the native control clock."""
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError("Expected 1, 2 or 4 substeps")
    if sensors:
        model = instrumented_profile(
            source, trial.dynamics, trial.shift[0], trial.shift[1:], motion=True
        )
    else:
        model = trial_model(source, spec(trial.dynamics), trial.shift)
    init, base = _initial(model, trial.positions)
    model.opt.timestep = DT / factor
    if trial.previous is not None and factor == 1:
        angles = trial.previous
    else:
        angles, _ = measured_lift(
            model,
            init,
            base,
            trial.delay,
            weights,
            trial.sigma,
            deepcopy(trial.seed),
            substeps=factor,
        )
    return model, init, base, angles


def run(model, init, base, trial, angles, weights, factor):
    """Replay from reset through the last delayed pickup sample."""
    early = angles[:, : grip.EARLY_WIDTH]
    ctrl = commands(base, early, weights, lag=trial.delay)
    x, sensors = observe(model, init, ctrl, substeps=factor)
    measured = grip.measure(
        x[:, factor - 1 :: factor, 8:37],
        first_step=1,
        sigma=trial.sigma,
        seed=deepcopy(trial.seed),
    )
    if not np.array_equal(measured[:, : grip.EARLY_WIDTH], early):
        raise ArithmeticError("An update changed its own decision inputs")
    return ctrl, x, sensors, measured


def measure_prefix(path, noise, windows, factor):
    """Read the selected rows from their original batch of noise draws."""
    i = grip.FIRST - 1
    n = windows * grip.SAMPLES
    q = path[:, factor - 1 :: factor, 8:37][:, i : i + n, grip.JOINTS]
    return grip.means(q + noise[:, :n], windows=windows)


def replay_prepared(source, trial, slots, weights, *, factor):
    """Yield the current states after checking both input windows and queue."""
    for m, lag, u, x, raw, _ in _measured_batch(
        source, trial, slots, weights, factor=factor, sensors=True
    ):
        yield m, lag, u, x, raw


def tail_inputs(source, trial, slots, weights, *, factor):
    """Recompute both later decisions after modifying the early support."""
    model, _, u, x, _, history = next(
        _measured_batch(source, trial, slots, [weights], factor=factor, sensors=False)
    )
    return model, u, x, history


def _measured_batch(source, trial, slots, weights, *, factor, sensors):
    if (
        not slots
        or len(set(slots)) != len(slots)
        or not all(type(j) is int and 0 <= j < len(trial.delay) for j in slots)
    ):
        raise ValueError("Invalid prepared support slots")
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError("Use 1, 2 or 4 physics steps per tick")
    if sensors:
        model = instrumented_profile(
            source, trial.dynamics, trial.shift[0], trial.shift[1:], motion=True
        )
    else:
        model = trial_model(source, spec(trial.dynamics), trial.shift)
    init, base = _initial(model, trial.positions[slots])
    model.opt.timestep = DT / factor
    lag = trial.delay[slots].astype(int)
    # Preserve the full noise draw, including slots not simulated here.
    noise = (
        trial.sigma
        * grip.encoder_noise((len(trial.delay),), deepcopy(trial.seed))[slots]
    )
    clock = np.maximum(0, np.arange(WINDOW.readout) - lag[:, None])
    preset, _ = observe(model, init, base[clock], substeps=factor)
    first = measure_prefix(preset, noise, WINDOW.windows, factor)
    unchanged = np.arange(grip.START + 10) < WINDOW.feedback_start + lag[:, None]
    for j, w in enumerate(weights):
        support = support_delta(first, w)
        before = delayed_lift(base, lag, None, support=support)[:, : grip.LIFT.readout]
        prefix, _ = observe(model, init, before, substeps=factor)
        angles = measure_prefix(prefix, noise, grip.LIFT.windows, factor)
        np.testing.assert_array_equal(angles[:, : WINDOW.width], first)
        u = commands(base, angles, w, lag=lag)
        x, raw = observe(model, init, u, substeps=factor)
        np.testing.assert_array_equal(prefix, x[:, : grip.LIFT.readout * factor])
        measured = measure_prefix(x, noise, grip.WINDOWS, factor)
        np.testing.assert_array_equal(measured[:, : WINDOW.width], first)
        np.testing.assert_array_equal(measured[:, : grip.LIFT.width], angles)
        if not j:
            old_u = u[unchanged].copy()
            old_x = x[unchanged.repeat(factor, axis=1)].copy()
            if trial.previous is not None and factor == 1:
                # An audit always starts with the original lift. The tail
                # fitter can only reuse checks before the first support act.
                width = grip.WIDTH if sensors else WINDOW.width
                np.testing.assert_array_equal(
                    measured[:, :width], trial.previous[slots, :width]
                )
        else:
            np.testing.assert_array_equal(u[unchanged], old_u)
            np.testing.assert_array_equal(x[unchanged.repeat(factor, axis=1)], old_x)
        yield model, lag, u, x, raw, measured
