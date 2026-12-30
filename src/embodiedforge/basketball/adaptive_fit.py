"""Train the encoder-dependent G1 throw with a single set of weights.

The nominal arm and waist policy is fitted through the launch adjoint.
A forward pass over perturbed balls then supplies inverse examples. If the
arm policy aimed at A and crossed at B, the correction for B is A - B.
Only encoder readings preceding the action are used as input. Finally
differentiate new launches at the requested targets to refine that fit.
"""

from itertools import product

import mujoco as mj
import numpy as np
import torch
from mujoco import rollout

from . import grip_history
from .adaptive import LATERAL, RANGE
from .adjoint import LaunchAdjoint, UnsupportedContact
from .launch import crossing, launch, release_state
from .motion import CUP_END, reference
from .overhead import Stage
from .scene import ArmDynamics, build_scene

_MASSES = (0.58, 0.59, 0.605, 0.616, 0.63)
_FRICTIONS = (0.75, 0.78, 0.82, 0.86, 0.90, 1.0, 1.10)


def aim(*, vary_drives=False):
    stage = Stage(
        "drive-aim" if vary_drives else "adaptive-aim",
        "direction",
        0.008,
        0.00015,
        0.85,
        0.44,
        19,
        0.0006,
        0,
        0,
        0.48,
        max_step=0.27,
        deep_lift=0.12 if vary_drives else 0.0,
    )
    x = np.linspace(2.6 - RANGE, 2.6 + RANGE, 9)
    rows = [(r, 0.0, 0.0) for r in x]
    rows += [(r, y, 0.0) for y in (LATERAL, -LATERAL) for r in x[::2]]
    return stage, rows


def _grid(rng, count, *, extended=False, wider=False):
    target = rng.uniform([1.81, -0.138], [3.39, 0.138], (count, 2))
    offsets = rng.uniform(-1, 1, (count, 3)) * [0.003, 0.002, 0.002]
    target[:3] = [[2.0, 0.0], [2.6, 0.0], [3.2, 0.0]]
    target[3:11, 0] = np.repeat([2.0, 2.15, 3.05, 3.2], 2)
    if wider:
        offsets[:, 0] *= rng.uniform(1.25, 1.85, count)
        target[:, 1] *= 1.18
    if extended:
        # Include up to 20 ms of queueing without giving the delay to the actor.
        offsets[: count // 7] = 0
        delay = rng.integers(0, 11, count)
    else:
        offsets[: count // 3] = 0
        delay = rng.choice([0, 1, 2], count, p=[0.43, 0.37, 0.20])
        delay[:3] = 0
    return target, offsets, delay


def _initial(model, offsets):
    q, base = reference(model)
    x = np.tile(np.r_[0.0, q, np.zeros(model.nv)], (len(offsets), 1))
    x[:, 37:40] += offsets
    return x, base


@torch.no_grad()
def _inverse_batch(policy, model, aim_xy, offsets, delay):
    """Fit A - B at the achieved crossing B, using only pre-command angles."""
    count = len(aim_xy)
    initial, base = _initial(model, offsets)
    aim = torch.from_numpy(aim_xy)
    data = mj.MjData(model)
    if policy.finger_sensor is not None:
        # Observe through READOUT in wall-clock ticks. Each commanded throw
        # starts at its own queue boundary, after START + delay physics steps.
        start = grip_history.START + delay
        ticks = np.maximum(0, np.arange(start.max()) - delay[:, None])
        prefix = rollout.rollout(model, data, initial, base[ticks])[0]
        observed = grip_history.measure(prefix[..., 8:37], first_step=1)
        state = prefix[np.arange(count), start - 1]
        controls = policy.aimed(aim, torch.from_numpy(observed)).numpy()
        trace = rollout.rollout(model, data, state, controls)[0][:, :, 1:]
    else:
        actions = np.tile(base[:CUP_END], (count, 1, 1))
        actions[:, grip_history.START :] = policy.aimed(aim).numpy()
        ticks = np.maximum(0, np.arange(CUP_END) - delay[:, None])
        controls = actions[np.arange(count)[:, None], ticks]
        trace = rollout.rollout(model, data, initial, controls)[0][:, :, 1:]
        observed = grip_history.measure(trace[..., 7:36], first_step=1)
    final = release_state(torch.from_numpy(trace))
    actual, height = crossing(final)
    delta = torch.from_numpy(aim_xy) - actual
    valid = (delta.norm(dim=1) < 0.42) & (height > 3.05)
    return torch.cat((torch.from_numpy(observed), actual, delta), dim=1)[valid]


@torch.no_grad()
def _examples(policy, source, seed, count=60, *, extended=False, wider=False):
    rng = np.random.default_rng(seed)
    rows = []
    for friction, mass in product(_FRICTIONS, _MASSES):
        model = build_scene(source, form=policy.form, friction=friction, mass=mass)
        aim_xy, offsets, delay = _grid(rng, count, extended=extended, wider=wider)
        rows.append(_inverse_batch(policy, model, aim_xy, offsets, delay))
    return torch.cat(rows)


def _projection(policy, readings):
    policy.residual = None
    # At 16 samples per window, the standard deviation of white encoder
    # noise in each mean equals the per-shot bias standard deviation (1/4).
    # Whiten the covariance I + 11' along time before extracting modes.
    n = grip_history.WINDOWS
    eye = torch.eye(n, dtype=readings.dtype)
    cov = eye + torch.ones_like(eye)
    root = torch.linalg.cholesky(cov)
    channels = torch.eye(grip_history.CHANNELS, dtype=readings.dtype)
    whiten = torch.kron(
        torch.linalg.solve_triangular(root, eye, upper=False).T.contiguous(), channels
    )
    whiten *= np.sqrt(grip_history.SAMPLES) / 0.00012
    mean = readings.mean(0, keepdim=True)
    x = (readings - mean) @ whiten
    values, modes = torch.linalg.eigh(x.T @ x / len(x))
    count = policy.projection.shape[1]
    matrix = (whiten @ modes[:, -count:]) / (values[-count:] + 1).sqrt()
    policy.projection.copy_(matrix)
    policy.origin.copy_((mean - policy.center) @ matrix)


def _ridge(features, target, damping):
    gram = features.T @ features
    gram.diagonal().add_(damping)
    return torch.linalg.solve(gram, features.T @ target)


def fit_feedback(policy, source, updates):
    # Keep the short-delay base and the two most recent extended batches
    # so that increasing the update count cannot exhaust host memory.
    if not torch.any(policy.direction):
        raise ValueError("Fit adaptive aim before calibrating grip feedback")
    examples = []
    for iteration in range(updates):
        if len(examples) == 3:
            examples.pop(1)
        examples.append(
            _examples(
                policy,
                source,
                80153 + iteration,
                extended=iteration > 0,
                wider=iteration > 1,
            )
        )
        data = torch.cat(examples)
        if len(data) < 1000:
            raise ValueError("Fit the adaptive aim before calibrating grip feedback")
        with torch.no_grad():
            angles, target, delta = data.split((grip_history.WIDTH, 2, 2), dim=1)
            _projection(policy, angles)
            features = policy.features(target, angles)
            if iteration:
                # Pair positive and negative samples of per-tick jitter and
                # per-shot zero offset. Their means have equal variance.
                rng = np.random.default_rng(127)
                bias = rng.normal(size=(len(data), 1, grip_history.CHANNELS))
                noise = rng.normal(
                    size=(len(data), grip_history.WINDOWS, grip_history.CHANNELS)
                )
                err = torch.from_numpy((noise + bias).reshape(angles.shape)) * 0.00005
                train = torch.cat(
                    (
                        features,
                        policy.features(target, angles + err),
                        policy.features(target, angles - err),
                    )
                )
                weights = _ridge(train, delta.repeat(3, 1), 0.8)
            else:
                weights = _ridge(features, delta, 0.35)
            policy.feedback.copy_(weights)
            residual = features @ weights - delta
            record = {
                "stage": "adaptive-feedback",
                "updates": iteration + 1,
                "batch": len(data),
                "inverse_mean_cm": 100 * residual.norm(dim=1).mean().item(),
                "loss": residual.square().sum(1).mean().item(),
                "max_delay_ticks": 10 if iteration else 2,
            }
        yield record


def _perturbed_prefix(sim, policy, rng, count, *, nominal=False):
    # For a delayed motor queue, the differentiable suffix starts at the
    # arrival of the first adaptive command. Sensors still stop at READOUT.
    target = rng.uniform([2.0, -0.071], [3.2, 0.071], (count, 2))
    target[:, 0] = rng.permutation(np.linspace(2, 3.2, count))
    offsets = rng.uniform(-1, 1, (count, 3)) * [0.003, 0.002, 0.002]
    lag = rng.integers(0, 11, count)
    lag[: count // 2] %= 3
    if nominal:
        offsets[: count // 2] = 0
        lag[: count // 2] = 0
        target[: count // 2, 1] = 0
    initial, base = _initial(sim.model, offsets)
    ticks = np.maximum(0, np.arange(grip_history.START + lag.max()) - lag[:, None])
    trace = rollout.rollout(sim.model, mj.MjData(sim.model), initial, base[ticks])[0][
        :, :, 1:
    ]
    x = trace[np.arange(count), grip_history.START + lag - 1]
    observed = grip_history.measure(
        trace[..., 7:36], first_step=1, sigma=0 if nominal else 0.0001, seed=rng
    )
    target = torch.from_numpy(target)
    encoders = torch.from_numpy(observed)
    features = policy.features(target, encoders).detach()
    # The transition network consumes the trial estimate itself. Recompute
    # its response for each line-search trial and differentiate through it.
    fixed = (
        None
        if policy.transition and policy.residual is not None
        else policy.aim_residual(target, encoders).detach()
    )
    return sim, torch.from_numpy(x), target, features, fixed, encoders


def _refined_aim(policy, target, delta, fixed, encoders):
    if fixed is None:
        fixed = policy.aim_residual(target, encoders[0], delta)
    return policy.apply_correction(target, delta + fixed)


def _linearize(policy, batches):
    """Two reverse sweeps per batch give all derivatives of the rim residual."""
    rows, errors = [], []
    for sim, initial, target, features, fixed, *encoders in batches:
        delta = (features @ policy.feedback).detach().requires_grad_(True)
        aim = _refined_aim(policy, target, delta, fixed, encoders)
        actions = policy.aimed(aim, *encoders)
        end = release_state(launch(sim, initial, actions))
        xy, _ = crossing(end)
        # Each trajectory is independent. Only the final readout is shared.
        dx = torch.autograd.grad(xy[:, 0].sum(), delta, retain_graph=True)[0]
        dy = torch.autograd.grad(xy[:, 1].sum(), delta)[0]
        local = torch.stack((dx, dy), dim=1)
        rows.append(
            (features[:, None, :, None] * local[:, :, None, :]).flatten(0, 1).flatten(1)
        )
        errors.append(xy.detach() - target)
    return torch.cat(rows), torch.cat(errors)


@torch.no_grad()
def _errors(policy, batches, weights):
    errors = []
    for sim, initial, target, features, fixed, *encoders in batches:
        aim = _refined_aim(policy, target, features @ weights, fixed, encoders)
        actions = policy.aimed(aim, *encoders)
        final = release_state(launch(sim, initial, actions))
        errors.append(crossing(final)[0] - target)
    return torch.cat(errors)


def _ball_profiles():
    for mu, mass in (
        (0.75, 0.63),
        (0.78, 0.605),
        (0.90, 0.58),
        (0.90, 0.63),
        (1.10, 0.58),
        (1.10, 0.605),
    ):
        yield {"friction": mu, "mass": mass}


def refine(policy, sim, source, physics, updates, *, vary_drives=False):
    """Adjust the inverse fit on new throws using the true contact derivatives."""
    if not torch.any(policy.projection) or not torch.any(policy.direction):
        raise ValueError("Fit adaptive aim and encoder feedback before refinement")
    policy.requires_grad_(False)
    sims = [sim]
    if vary_drives:
        profiles = refinement_profiles()
    else:
        profiles = _ball_profiles()
    for spec in profiles:
        sims.append(
            LaunchAdjoint.build(
                source,
                physics=physics,
                threads=sim.threads,
                form=policy.form,
                **spec,
            )
        )
    rng = np.random.default_rng(571073)
    for i in range(updates):
        batches = [
            _perturbed_prefix(sub, policy, rng, 16, nominal=sub is sim) for sub in sims
        ]
        jac, err = _linearize(policy, batches)
        # Damping penalizes moving away from the much larger inverse data set.
        gram = jac @ jac.T
        gram.diagonal().add_(640.0 if vary_drives else 64.0)
        step = -(jac.T @ torch.linalg.solve(gram, err.flatten())).reshape_as(
            policy.feedback
        )
        if not torch.isfinite(step).all():
            raise ArithmeticError("Non-finite adaptive policy update")
        baseline = err.square().sum()
        change = 0.0
        for rate in (0.75, 0.35, 0.1):
            weights = policy.feedback + rate * step
            try:
                trial = _errors(policy, batches, weights)
            except UnsupportedContact:
                continue
            if trial.square().sum() < baseline:
                policy.feedback.copy_(weights)
                err = trial
                change = rate * step.abs().max().item()
                break
        yield {
            "stage": "drive-robust" if vary_drives else "adaptive-robust",
            "updates": i + int(change > 0),
            "batch": len(err),
            "loss": err.square().sum(1).mean().item(),
            "predicted_mean_cm": 100 * err.norm(dim=1).mean().item(),
            "predicted_worst_cm": 100 * err.norm(dim=1).max().item(),
            "max_weight_change": change,
        }
        if change == 0:
            break


def refinement_profiles():
    """New contact problems, including passive damping outside the servo clamp."""
    for mu, mass, p, v, arm, inertia, damping in (
        (0.75, 0.63, 1, 1, 1, 1, 0),
        (1.10, 0.58, 1, 1, 1, 1, 0),
        (0.90, 0.605, 0.97, 1.03, 1, 1, 0),
        (0.90, 0.605, 1.03, 0.97, 1, 1, 0),
        (0.84, 0.618, 1.015, 0.975, 1.011, 0.973, 0.018),
        (0.97, 0.591, 0.982, 1.023, 0.991, 1.025, 0.024),
        (0.78, 0.609, 0.978, 0.984, 1.008, 1.018, 0.012),
    ):
        yield {
            "friction": mu,
            "mass": mass,
            "dynamics": ArmDynamics(
                kp_scale=p,
                kv_scale=v,
                mass_scale=arm,
                armature_scale=inertia,
                damping=damping,
            ),
        }
