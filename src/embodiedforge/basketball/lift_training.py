"""Calibrate the overhead controller before guide-hand release.

The first observation is aligned to a common phase in the loaded hold.
Two later windows identify motion during the lift. Only calibration sees
true displacements, time delays and launch derivatives. The exported
policy sees the target, measured ball coordinates and measured angles.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from .adjoint import LaunchAdjoint, UnsupportedContact
from .calibration_rollout import _drive_settings, _native, _ready
from .camera import Calibration, calibration_features
from .launch import crossing, launch, release_state
from .lift import STEPS, LiftCorrection
from .motion import (
    AVERAGE,
    DECISION,
    LATE_INPUTS,
    LIFT_SAMPLES,
    LIFT_STEP,
    measure_late,
)
from .observer import ENDS, SIZE, WIDTH, BiasEstimator, history, window_means
from .scene import SPEED, ArmDynamics, build_scene

# Only the first 50 ms are used to seed the feedback directions. Full
# 136 ms controls, including the follow-through, are optimized below.
PULSE_STEPS = 25


def _align(source, count, seed, drives, long_delays=False):
    rng = np.random.default_rng(seed)
    base = build_scene(source, form="overhead")
    first = _ready(base, np.zeros((1, 3)), 0)[:, : ENDS[-1]]
    center = window_means(history(first))[0]
    variants = [
        (0.605, 0.90, None),
        (0.58, 0.90, None),
        (0.63, 0.90, None),
        (0.605, 0.75, None),
        (0.605, 1.1, None),
        (0.63, 0.78, None),
    ]
    if drives:
        variants.extend((0.605, 0.90, item) for item in _drive_settings())
    rows, target = [], []
    for mass, mu, drive in variants:
        m = build_scene(source, form="overhead", mass=mass, friction=mu, dynamics=drive)
        delays = (0, 0, 1, 2, 4, 6)
        for delay in (*delays, 8, 10) if long_delays else delays:
            offset = rng.uniform(-1, 1, (count, 3)) * [0.0032, 0.002, 0.002]
            states = _ready(m, offset, delay)
            observed = window_means(history(states[:, : ENDS[-1]]))
            end = ENDS[-1] + delay
            aligned = states[:, end - AVERAGE : end, [36, 38]].mean(1)
            rows.append(observed - center)
            target.append(observed[:, -WIDTH : 2 - WIDTH] - aligned)

    # Account for jitter (averaged within a window) and per-shot bias
    # (shared across windows). Fit in millimetres and milliradians.
    x, y = 1000 * np.concatenate(rows), 1000 * np.concatenate(target)
    repeat = np.tile(np.eye(WIDTH), (len(ENDS), 1))
    var = [0.13**2] * 2 + [0.072**2] * (WIDTH - 2)
    cov = np.diag(np.tile(var, len(ENDS))) / AVERAGE
    cov += (0.25 * 0.072) ** 2 * (repeat[:, 2:] @ repeat[:, 2:].T)
    cov += 0.40**2 * (repeat[:, :2] @ repeat[:, :2].T)
    last = np.eye(SIZE)[:, SIZE - WIDTH : SIZE - WIDTH + 2]
    weights = np.linalg.solve(
        x.T @ x + len(x) * (cov + 1e-9 * np.eye(SIZE)),
        x.T @ y + len(x) * cov @ last,
    )
    return BiasEstimator(center, weights, align_lift=True)


def _cases(count, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    targets = rng.uniform([2.0, -0.073], [3.2, 0.073], size=(count, 2))
    offsets = rng.uniform(-1, 1, (count, 3)) * [0.003, 0.002, 0.002] * scale
    return targets, offsets


@dataclass
class _Sample:
    state: np.ndarray
    commands: np.ndarray
    target: np.ndarray
    inputs: np.ndarray
    tracks: np.ndarray


@torch.no_grad()
def _sample(
    model,
    policy,
    observer,
    targets,
    offsets,
    rng,
    delay,
    noise,
    *,
    bias=0.28,
    drift=0.08,
):
    n = len(targets)
    lead = _ready(model, offsets, delay)
    clean = history(lead[:, : ENDS[-1]])
    raw = clean.copy()
    ball_bias = rng.uniform(-1, 1, (n, 1, 2)) * (bias * noise * 0.001)
    raw[:, :, :2] += ball_bias + rng.normal(0, 0.0002 * noise, (n, ENDS[-1], 2))
    joint_bias = rng.normal(0, 0.000025 * noise, (n, 1, WIDTH - 2))
    raw[:, :, 2:] += (
        rng.normal(0, 0.0001 * noise, (n, ENDS[-1], WIDTH - 2)) + joint_bias
    )
    slope = rng.uniform(-1, 1, (n, 1, 2)) * (drift * noise * 0.001 / LIFT_SAMPLES[-1])
    raw[:, :, :2] += slope * np.arange(1, ENDS[-1] + 1)[None, :, None]
    offset = np.stack([observer(row) for row in raw])
    early = np.column_stack((targets, raw[:, -AVERAGE:, :2].mean(1) - offset))
    commands = policy(torch.as_tensor(early)).numpy()
    middle = _native(model, lead[:, -1], commands)
    motion = np.concatenate((lead, middle), axis=1)
    actual = measure_late(motion, first_step=1, ends=LIFT_SAMPLES)
    late = actual.copy()
    late[:, :, :2] += ball_bias - offset[:, None]
    late[:, :, :2] += (
        slope * (np.array(LIFT_SAMPLES) - (AVERAGE - 1) / 2)[None, :, None]
    )
    late[:, :, :2] += rng.normal(
        0, 0.0002 * noise / np.sqrt(AVERAGE), late[:, :, :2].shape
    )
    late[:, :, 2:] += (
        rng.normal(0, 0.0001 * noise / np.sqrt(AVERAGE), late[:, :, 2:].shape)
        + joint_bias
    )
    # Observations stop at tick 130 on the controller clock. The physical
    # command begins at 138 + delay. No delayed ground truth enters inputs.
    return _Sample(
        motion[:, LIFT_STEP + delay - 1].copy(),
        commands[:, LIFT_STEP - DECISION :],
        targets,
        np.column_stack((early, late.reshape(n, -1))),
        calibration_features(lead, middle, window_means(clean), actual, early),
    )


def _linearize(sim, sample):
    control = torch.tensor(sample.commands, requires_grad=True)
    final = release_state(launch(sim, torch.as_tensor(sample.state), control))
    xy, apex = crossing(final)
    derivatives = []
    for term in (xy[:, 0], xy[:, 1], apex):
        grad = torch.autograd.grad(term.sum(), control, retain_graph=True)[0]
        derivatives.append(grad[:, :PULSE_STEPS, 14:].numpy())
    return xy.detach().numpy() - sample.target, np.stack(derivatives, axis=1)


def _variants(drives, long_delays=False):
    for mass, mu in product((0.605, 0.58, 0.63), (0.90, 0.75, 0.78, 0.825, 1.075)):
        for delay in (0, 1, 2):
            yield mass, mu, None, delay, False, delay == 0
            if mu in (0.90, 0.75, 0.78):
                yield mass, mu, None, delay, False, False
        if mu == 1.075:
            for delay in (0, 1, 2):
                yield mass, 0.90, None, delay, True, True
    if drives:
        for drive in _drive_settings():
            for delay in (0, 1):
                yield 0.605, 0.9, drive, delay, False, delay == 0

    if long_delays:
        for mass, mu in ((0.605, 0.90), (0.63, 0.78), (0.58, 0.75), (0.605, 1.075)):
            for delay in (3, 4, 5, 6, 7, 8, 9, 10):
                yield mass, mu, None, delay, False, delay % 3 == 1
                if mu == 0.90:
                    yield mass, mu, None, delay, False, False

        if drives:
            # A displaced arm with changed gains can look like a delayed
            # arm in a single observation. Identify both effects jointly.
            for kp, kv in product((0.978, 1.022), repeat=2):
                drive = ArmDynamics(kp_scale=kp, kv_scale=kv)
                for mass, mu in ((0.605, 0.90), (0.625, 0.765), (0.585, 0.80)):
                    for delay in (3, 5, 7, 9, 10):
                        yield mass, mu, drive, delay, False, False


def _basis(jac, model):
    """Two smooth, effort-scaled directions that steer x/y with little apex change."""
    phase = (np.arange(PULSE_STEPS) + 0.5) * 2 / PULSE_STEPS - 1
    centers = np.linspace(-0.55, 0.55, 3)
    pulses = np.cos(np.clip((phase[:, None] - centers) / 0.61, -1, 1) * np.pi / 2) ** 2
    pulses[:4] *= np.linspace(0, 1, 4)[:, None]
    pulses[-4:] *= np.linspace(1, 0, 4)[:, None]
    scales = model.actuator_forcerange[14:, 1] / model.actuator_gainprm[14:, 0]
    scales *= np.r_[0.08, np.tile([0.8, 0.88, 1, 1, 0.94, 0.86, 0.86], 2)]
    a = np.einsum("bztj,tk->bzkj", jac, pulses).reshape(len(jac), 3, -1) * np.tile(
        scales, 3
    )
    a[:, 2] *= 0.21
    mat = a.reshape(-1, a.shape[-1])
    coeff = np.linalg.solve(
        mat.T @ mat + 0.011 * len(jac) * np.eye(mat.shape[1]),
        a.sum(0).T[:, :2],
    )
    return np.einsum("tq,kqj->ktj", pulses, coeff.T.reshape(2, -1, 15)) * scales


def _fit_feedback(inputs, jac, basis, error, weight, robust):
    # Imperceptible fluctuations in near-redundant sensor channels must
    # not blow up during whitening. Give these a 31 µm / µrad noise floor.
    mean = inputs.mean(0)
    jitter = np.r_[0, 0, np.full(LATE_INPUTS - 2, 0.000031)] + 1e-10
    cov = np.cov(inputs, rowvar=False) + np.diag(jitter**2)
    transform = np.linalg.inv(np.linalg.cholesky(cov).T)
    z = np.clip((inputs - mean) @ transform, -6, 6)
    i, j = np.triu_indices(LATE_INPUTS)
    features = np.column_stack((np.ones(len(z)), z, z[:, i] * z[:, j]))
    # Normal equations for two coupled output directions per shot. The
    # target is the predicted landing error, not the unknown impulse.
    response = np.einsum("bctj,dtj->bcd", jac[:, :2], basis)
    gram = response.transpose(0, 2, 1) @ response + 0.07**2 * np.eye(2)
    rhs = np.einsum("bkd,bk->bd", response, -error)
    damping = np.ones(features.shape[1])
    damping[: 1 + LATE_INPUTS] = 0.03
    penalty = np.diag(np.tile(damping, 2)) * 0.026 * len(z)
    w = weight
    for _ in range(3 if robust else 1):
        normal = np.block(
            [
                [
                    features.T @ ((w * gram[:, k, m])[:, None] * features)
                    for m in range(2)
                ]
                for k in range(2)
            ]
        )
        target = (features.T @ (w[:, None] * rhs)).T.ravel()
        weights = np.linalg.solve(normal + penalty, target).reshape(2, -1).T
        linearized = error + np.einsum("bij,bj->bi", response, features @ weights)
        residual = np.linalg.norm(linearized, axis=1)
        w = weight * np.minimum(1.0, 0.032 / np.maximum(residual, 0.0001))
    return mean, transform, weights, residual


def _refinement_sets(
    policy, observer, module, source, batch, seed, physics, threads, *, coupled=False
):
    rng = np.random.default_rng(seed)
    settings = [
        (0.605, 0.75, 0),
        (0.63, 0.78, 2),
        (0.605, 0.78, 1),
        (0.58, 0.75, 0),
        (0.605, 0.9, 0),
        (0.605, 0.87, 1),
        (0.63, 0.825, 1),
    ]
    cases = [(mass, mu, delay, None) for mass, mu, delay in settings]
    if coupled:
        cases.extend(
            [
                (0.605, 0.9, 10, None),
                (
                    0.62,
                    0.775,
                    9,
                    ArmDynamics(kp_scale=1.02, kv_scale=0.98, torque_scale=0.95),
                ),
                (0.59, 0.76, 6, ArmDynamics(kp_scale=0.98, kv_scale=1.02)),
            ]
        )
    for i, (mass, mu, delay, drive) in enumerate(cases):
        sim = LaunchAdjoint.build(
            source,
            form="overhead",
            mass=mass,
            friction=mu,
            dynamics=drive,
            physics=physics,
            threads=threads,
        )
        targets, offsets = _cases(batch, seed + i)
        if i in (0, 1, 3):
            targets[:3, 0] = [2.02, 2.58, 3.18][:batch]
            offsets[:3] = 0
        data = _sample(
            sim.model,
            policy,
            observer,
            targets,
            offsets,
            rng,
            delay,
            i % 2,
            bias=0.32,
            drift=0,
        )
        coeff = module.coefficients(torch.as_tensor(data.inputs))
        yield (
            sim,
            torch.as_tensor(data.state),
            torch.as_tensor(data.commands),
            torch.as_tensor(targets),
            coeff,
        )


def _refine(module, groups, steps):
    """Refit the pulse basis through the nonlinear contact dynamics."""
    m = groups[0][0].model
    kp = torch.tensor(m.actuator_gainprm[:, 0])
    kv = -torch.tensor(m.actuator_biasprm[:, 2])
    motor = torch.tensor(m.actuator_forcerange[:, 1])
    speed = torch.as_tensor(SPEED)
    joint = torch.tensor(m.jnt_range[1:30])
    t = np.arange(STEPS)
    centers = np.arange(5, 61, 5)
    pulses = np.cos(np.clip((t[:, None] - centers) / 7.4, -1, 1) * np.pi / 2) ** 2
    pulses[:3] *= np.linspace(0, 1, 3)[:, None]
    pulses[-7:] *= np.linspace(1, 0, 7)[:, None]
    pulses = torch.as_tensor(pulses)
    w = module.basis.new_zeros(
        (len(module.basis), len(centers), 15), requires_grad=True
    )

    def basis():
        delta = (pulses @ w) * (motor / kp)[14:]
        return module.basis + torch.nn.functional.pad(delta, (14, 0))

    def objective():
        directions = basis().flatten(1)
        terms = []
        for sim, state, commands, targets, coeff in groups:
            u = commands + (coeff @ directions).reshape_as(commands)
            states = launch(sim, state, u)
            xy, apex = crossing(release_state(states))
            error = (xy - targets).square().sum(1)
            demand = (
                ((u - states[:, :-1, 7:36]) * kp - states[:, :-1, 49:78] * kv) / motor
            ).abs()
            vel = (states[:, :, 49:78] / speed).abs()
            gap = torch.minimum(u - joint[:, 0], joint[:, 1] - u)
            cost = (
                0.092 * (demand - 0.886).clamp_min(0).square().sum((1, 2))
                + 0.25 * (vel - 0.915).clamp_min(0).square().sum((1, 2))
                + 4 * (0.07 - gap).clamp_min(0).square().sum((1, 2))
                + 0.1 * (3.36 - apex).clamp_min(0).square()
            )
            terms.append((error + cost).mean())
        prior = w.square().mean() + 0.7 * w.diff(dim=1).square().mean()
        return torch.stack(terms).mean() + 0.006 * prior

    optimizer = torch.optim.LBFGS(
        [w],
        lr=0.85,
        max_iter=8,
        history_size=30,
        line_search_fn="strong_wolfe",
        tolerance_grad=3e-10,
        tolerance_change=1e-12,
    )

    def closure():
        optimizer.zero_grad()
        loss = objective()
        if not torch.isfinite(loss):
            raise ArithmeticError("Non-finite overhead feedback objective")
        loss.backward()
        return loss

    with torch.no_grad():
        initial = best = objective().item()
        accepted = module.basis.clone()
    rounds = 0
    for _ in range(steps // 8):
        try:
            optimizer.step(closure)
            with torch.no_grad():
                loss = objective().item()
        except UnsupportedContact:
            # A line-search trial may change the contact set. Keep the last
            # accepted physical solution and discard the trial completely.
            break
        if not loss < best:
            break
        delta, best = best - loss, loss
        accepted = basis().detach()
        rounds += 1
        if delta < 1e-10:
            break
    module.basis.copy_(accepted)
    return {
        "refinement_before": initial,
        "refinement_after": best,
        "accepted_blocks": rounds,
    }


def calibrate_lift(
    policy,
    source,
    *,
    batch,
    seed,
    physics,
    threads,
    drives,
    curvature,
    long_delays=False,
):
    """Learn the sensor alignment, the readout and the actuator directions."""
    observer = _align(source, min(36, batch), seed + 1, drives, long_delays)
    rng = np.random.default_rng(seed)
    samples = []
    previous = None
    drive_samples = 0
    for i, (mass, mu, drive, delay, centered, clean) in enumerate(
        _variants(drives, long_delays)
    ):
        if previous != (mass, mu, drive):
            sim = LaunchAdjoint.build(
                source,
                form="overhead",
                mass=mass,
                friction=mu,
                dynamics=drive,
                physics=physics,
                threads=threads,
            )
            previous = (mass, mu, drive)
        targets, offsets = _cases(batch, seed + i + 2, 0 if centered else 1.06)
        noise = 0 if clean else (1.75 if i % 5 == 2 else 1)
        data = _sample(sim.model, policy, observer, targets, offsets, rng, delay, noise)
        error, jac = _linearize(sim, data)
        weight = (3 if clean else 1) * (1.5 if mu == 0.9 else 1)
        samples.append((data.inputs, data.tracks, error, jac, np.full(batch, weight)))
        if drive is not None:
            drive_samples += batch

    inputs, tracks, error, jac, weights = (
        np.concatenate(part) for part in zip(*samples, strict=True)
    )
    del samples
    model = build_scene(source, form="overhead")
    basis = _basis(jac, model)
    mean, transform, coeff, residual = _fit_feedback(
        inputs, jac, basis, error, weights, drives
    )
    initial = np.pad(
        basis, ((0, 4 if curvature else 2), (0, STEPS - PULSE_STEPS), (14, 0))
    )
    module = LiftCorrection(mean, transform, coeff, initial, curvature=curvature)
    report = {
        "samples": len(inputs),
        "drive_samples": drive_samples,
        "feature_count": len(coeff),
        "horizon_steps": STEPS,
        "regression": "quadratic-huber-irls" if drives else "quadratic-ridge",
        "mean_before_cm": float(100 * np.linalg.norm(error, axis=1).mean()),
        "linearized_mean_cm": float(100 * residual.mean()),
    }
    groups = list(
        _refinement_sets(
            policy,
            observer,
            module,
            source,
            min(12, batch),
            seed + 1000,
            physics,
            threads,
            coupled=drives and long_delays,
        )
    )
    report.update(_refine(module, groups, 32))
    return module, observer, Calibration.fit(tracks), report
