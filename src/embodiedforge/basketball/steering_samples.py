"""Collect causal training pairs on the frozen overhead controller.

The simulation frame follows the robot's initial stance. The time indices of
the observations do not move with the motor queue. The simulation state used
to start each adjoint does move with that queue, and is never an input to an
ONNX predictor.
"""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
import torch
from mujoco import rollout

from .arm_sensors import FIRST, ArmFilter
from .camera import CameraProfile
from .launch import crossing
from .motion import (
    AVERAGE,
    DECISION,
    LIFT_SAMPLES,
    LIFT_STEP,
    SENSE,
    measure_late,
    reference,
)
from .observer import history
from .scene import SPEED, ArmDynamics
from .steering import (
    AIM_INPUT,
    AIM_STEP,
    AIM_TICK,
    FINAL_STEP,
    FINAL_TICK,
    LOAD_STEP,
    LOAD_TICK,
    aim_history,
    aim_inputs,
    final_inputs,
    load_inputs,
)

HOLD = SENSE.stop - 1
PREFIX = LOAD_STEP - DECISION
NOMINAL = (0.605, 0.90, 1.0, 1.0, 1.0)
DERATED = (0.630, 0.78, 1.015, 0.985, 0.95)
# Motor index, direction and half-open command interval. Different signs
# and intervals of the same motor call for different pulses.
PEAKS = (
    (20, 1, 134, 140),
    (20, 1, 140, 158),
    (21, -1, 134, 145),
    (21, -1, 145, 154),
    (22, -1, 156, 170),
    (22, -1, 170, 180),
    (22, 1, 184, 191),
    (25, -1, 184, 192),
    (27, 1, 174, 182),
    (28, 1, 134, 148),
    (28, 1, 148, 157),
    (28, 1, 157, 166),
    (28, 1, 166, 174),
    (28, 1, 174, 185),
)


def drives(params):
    # The extra arm parameters are varied in native forward rollouts only.
    # In particular, passive damping is not part of the launch adjoint.
    mass, inertia, damping = params[5:] or (1.0, 1.0, 0.0)
    return ArmDynamics(
        kp_scale=params[2],
        kv_scale=params[3],
        torque_scale=params[4],
        mass_scale=mass,
        armature_scale=inertia,
        damping=damping,
    )


def _settings(rng, anchor):
    # Keep two fixed sets of physical parameters for batched contact adjoints.
    # The larger set randomizes gains, delay, ball mass and dry friction.
    delays = (0, 2, 5, 8, 10, 1, 6, 9, 3, 7, 4)
    for i in range(66 if anchor else 132):
        delay = int(rng.integers(0, 11))
        if anchor:
            yield (DERATED if i % 3 else NOMINAL), delays[i % 11], 1.18, 96
            continue
        variant = i % 12
        if variant < 3:
            params = NOMINAL
            if variant == 0:
                delay = 0
        elif variant < 5:
            params = DERATED
        elif variant < 7:
            params = (
                rng.choice([0.58, 0.605, 0.63]),
                rng.choice([0.75, 0.78, 0.9, 1.05]),
                1,
                1,
                1,
            )
        elif variant < 10:
            params = (
                rng.uniform(0.62, 0.635),
                rng.uniform(0.75, 0.82),
                rng.uniform(1, 1.023),
                rng.uniform(0.977, 1),
                rng.uniform(0.935, 0.985),
            )
        else:
            params = (
                rng.uniform(0.58, 0.635),
                rng.uniform(0.75, 1.05),
                rng.uniform(0.974, 1.026),
                rng.uniform(0.974, 1.026),
                rng.uniform(0.925, 1),
            )
        yield params, delay, rng.uniform(0.95, 1.28), 112


def _filters(parent, *, coarse=False, grip=None):
    filters = [parent.encoders]
    for hz in (60, 30, 100):
        for phase in range(int(np.ceil(500 / hz))):
            profile = CameraProfile.from_hz(hz, latency=6, phase=phase, bias_mm=0.3)
            filters.append(parent.camera_filter(profile))
    if coarse:
        filters.append(
            parent.camera_filter(
                CameraProfile.from_hz(
                    500,
                    latency=0,
                    camera_sigma_mm=1.95,
                    encoder_sigma_mrad=0.78,
                )
            )
        )
        filters = [
            ArmFilter(
                f.calibration,
                f.correction,
                None if f.encoder_only else f.profile,
                delayed=f.delayed,
                threshold=f.threshold,
                adaptive=True,
                grip=grip,
            )
            for f in filters
        ]
    return filters


@dataclass
class Rollouts:
    """A single batch shares a court, motor gains and a control delay."""

    params: tuple
    delay: int
    sigma: np.ndarray
    offset: np.ndarray
    x: np.ndarray
    state: np.ndarray
    commands: np.ndarray
    error: np.ndarray
    peak: np.ndarray
    speed: np.ndarray
    loads: np.ndarray | None = None
    recent: np.ndarray | None = None
    adjustment: np.ndarray | None = None


def _simulate(model, pool, initial, commands):
    full = np.column_stack((np.zeros(len(initial)), initial))
    path, _ = rollout.rollout(model, pool, full, np.ascontiguousarray(commands))
    if not np.isfinite(path).all() or (np.diff(path[:, :, 0], axis=1) <= 0).any():
        raise ArithmeticError("Invalid steering sample in native MuJoCo rollout")
    return path[:, :, 1:]


def _demand(model, before, commands):
    """Compute signed, unclamped PD demand relative to this motor's limit."""
    kp = model.actuator_gainprm[:, 0]
    kv = -model.actuator_biasprm[:, 2]
    effort = kp * (commands - before[:, :, 7:36]) - kv * before[:, :, 49:78]
    return effort / model.actuator_forcerange[:, 1]


def _measure(model, state, commands, path, target):
    before = np.concatenate((state[:, None], path[:, :-1]), axis=1)
    demand = _demand(model, before, commands)
    speed = np.maximum(
        np.abs(before[:, :, 49:78] / SPEED).max((1, 2)),
        np.abs(path[:, -1, 49:78] / SPEED).max(1),
    )
    xy, _ = crossing(torch.from_numpy(path[:, -1]))
    return xy.numpy() - target, np.abs(demand).max((1, 2)), speed, demand


def _observe(
    parent,
    filters,
    params,
    delay,
    width,
    n,
    rng,
    threads,
    *,
    ticks,
    coarse=False,
    edges=False,
    jitter_levels=None,
    targets=None,
):
    """Collect the measured history up to the load decision and the queued plan.

    The last array holds *noise only* for subsequent readings unless those
    samples are already determined by the motor commands in flight.
    """
    from .control import add_residual

    model = parent.model(mass=params[0], friction=params[1])
    drives(params).apply(model)
    pool = [mj.MjData(model) for _ in range(min(n, threads))]
    q, ref = reference(model)
    off = rng.uniform(-1, 1, (n, 3)) * [0.003 * width, 0.002, 0.002]
    distance = rng.uniform(2.0, 3.2, n)
    target = np.column_stack((distance, rng.uniform(-0.030, 0.030, n) * distance))
    off[::12] = 0
    target[::17, 1] = 0
    if edges:
        # Add coverage where small grip errors and off-axis targets drive
        # the large wrist commands. Keep interior examples in every batch.
        distance = rng.uniform(1.98, 3.22, n)
        distance[::4] = rng.uniform(3.02, 3.22, len(distance[::4]))
        side = rng.uniform(-0.033, 0.033, n)
        side[1::5] = rng.choice([-1, 1], len(side[1::5])) * rng.uniform(
            0.025, 0.033, len(side[1::5])
        )
        target = np.column_stack((distance, distance * side))
        off[2::7, 0] = rng.choice([-1, 1], len(off[2::7])) * rng.uniform(
            0.0025, 0.0033, len(off[2::7])
        )
    if targets is not None:
        if targets.shape != (n, 2) or not np.isfinite(targets).all():
            raise ValueError("Expected one finite hoop vector per trajectory")
        target = targets
    start = np.tile(np.r_[q, np.zeros(model.nv)], (n, 1))
    start[:, 36:39] += off
    hold = np.pad(ref[:DECISION], ((delay, 0), (0, 0)), mode="edge")
    lead = _simulate(model, pool, start, np.tile(hold, (n, 1, 1)))

    # 0 = joints only, 1 = 60 Hz, 2 = dense observations, 3 = 30 or 100 Hz.
    mix = [0.46, 0.34, 0.10, 0.10] if edges else [0.38, 0.31, 0.20, 0.11]
    mode = rng.choice(4, n, p=mix)
    draw = rng.integers(1, 10, size=n)
    draw[mode == 0] = 0
    draw[mode == 3] = rng.integers(
        10, len(filters) - int(coarse), size=(mode == 3).sum()
    )
    sigma = rng.choice([0, 0.08, 0.1, 0.1, 0.1, 0.15, 0.2, 0.3], n)
    sigma[::12] = 0.0
    if coarse:
        if jitter_levels is None:
            jitter_levels = (0.35, 0.4, 0.45, 0.5, 0.65, 0.7, 0.8, 0.8, 0.8, 0.9, 1.0)
        sigma = rng.choice(jitter_levels, n)
        draw[mode == 2] = len(filters) - 1
    scale = sigma[:, None, None] * 0.001
    noise = rng.normal(size=(n, ticks, 29)) + 0.25 * rng.normal(size=(n, 1, 29))
    noise *= scale
    packets = rng.normal(size=(n, AIM_TICK, 2)) * (2.5 if coarse else 2) * scale
    packets += rng.uniform(-0.0003, 0.0003, (n, 1, 2)) * (scale > 0)

    held = lead[:, :HOLD].copy()
    held[:, :, 7:36] += noise[:, :HOLD]
    held[:, :, [36, 38]] += packets[:, :HOLD]
    early = np.empty((n, 2))
    bias = np.zeros_like(early)
    for i in range(n):
        if mode[i] == 2 and not coarse:
            bias[i] = parent.bias_estimator(history(held[i]))
            early[i] = held[i, -AVERAGE:][:, [36, 38]].mean(0) - bias[i]
        else:
            proj = filters[draw[i]].first
            early[i] = proj(
                held[i, proj.ticks - 1][:, [36, 38]], held[i, :, 7 + FIRST : 36]
            )
    obs = np.column_stack((target, early))
    plan = np.stack([parent(row) for row in obs]).astype(np.float64)
    lift = _simulate(model, pool, lead[:, -1], plan[:, :PREFIX])
    prefix = np.concatenate((lead, lift), axis=1)
    received = prefix[:, :LOAD_TICK].copy()
    received[:, :, 7:36] += noise[:, :LOAD_TICK]
    received[:, :, [36, 38]] += packets[:, :LOAD_TICK] - bias[:, None, :]
    late = np.empty((n, 26))
    for i in range(n):
        if mode[i] == 2 and not coarse:
            late[i] = measure_late(received[i], first_step=1, ends=LIFT_SAMPLES).ravel()
        else:
            proj = filters[draw[i]].late
            late[i] = proj(
                received[i, proj.ticks - 1][:, [36, 38]],
                received[i, :, 7 + FIRST : 36],
                obs[i],
            )
    full = np.column_stack((obs, late))
    for i, item in enumerate(full):
        policy = parent.encoders.correction if mode[i] == 0 else parent.correction
        window = plan[i, LIFT_STEP - DECISION :]
        if coarse and filters[0].grip is not None:
            add_residual(model, window, policy(item))
        else:
            window += policy(item)
    x = load_inputs(full, received[:, :, 7:36], plan)
    initial = lift[:, -1]
    u = plan[:, PREFIX:].copy()
    recent = noise[:, LOAD_TICK:].copy()
    available = prefix[:, LOAD_TICK:ticks, 7:36]
    recent[:, : available.shape[1]] += available
    return model, pool, sigma, off, x, initial, u, recent


def _sample(
    parent,
    filters,
    params,
    delay,
    width,
    n,
    rng,
    threads,
    *,
    refine=False,
    coarse=False,
):
    model, pool, sigma, off, x, initial, u, recent = _observe(
        parent,
        filters,
        params,
        delay,
        width,
        n,
        rng,
        threads,
        ticks=FINAL_TICK if refine else AIM_TICK,
        coarse=coarse,
    )
    if refine:
        return _aim_sample(
            parent.steering,
            model,
            pool,
            params,
            delay,
            sigma,
            off,
            x,
            initial,
            u,
            recent,
        )
    path = _simulate(model, pool, initial, u)
    error, peak, speed, demand = _measure(model, initial, u, path, x[:, :2])
    loads = (
        np.column_stack(
            [
                (sign * demand[:, start - LOAD_STEP : end - LOAD_STEP, joint]).max(1)
                for joint, sign, start, end in PEAKS
            ]
        )
        * params[4]
    )
    return Rollouts(
        params,
        delay,
        sigma,
        off[:, 0],
        x,
        initial,
        u,
        error,
        peak,
        speed,
        loads,
        recent,
    )


def collect(parent, threads, seed):
    filters = _filters(parent)
    for anchor in (False, True):
        rng = np.random.default_rng(seed + (375132 if anchor else 0))
        for settings in _settings(rng, anchor):
            yield anchor, _sample(parent, filters, *settings, rng, threads)


def apply_load(parent, batch, policy, threads):
    """Re-simulate the load adjustment before creating the aim training pairs."""
    model = parent.model(mass=batch.params[0], friction=batch.params[1])
    drives(batch.params).apply(model)
    pool = [mj.MjData(model) for _ in range(min(threads, len(batch.x)))]
    delta, factors = policy(torch.as_tensor(batch.x))
    commands = batch.commands + delta.numpy()
    path = _simulate(model, pool, batch.state, commands)
    error, peak, speed, _ = _measure(model, batch.state, commands, path, batch.x[:, :2])
    recent = batch.recent.copy()
    changed = max(0, AIM_TICK - LOAD_STEP - batch.delay)
    if changed:
        recent[:, -changed:] += path[:, :changed, 7:36]
    x = aim_inputs(batch.x, recent, factors.numpy())
    start = AIM_STEP - LOAD_STEP
    return Rollouts(
        batch.params,
        batch.delay,
        batch.sigma,
        batch.offset,
        x,
        path[:, start - 1].copy(),
        commands[:, start:].copy(),
        error,
        peak,
        speed,
    )


def _apply(model, u, changes):
    """Match the deployed whole-window bound, including for noisy samples."""
    from .control import add_residual

    scales = np.empty(len(u))
    for i, (action, delta) in enumerate(zip(u, changes, strict=True)):
        scale = add_residual(model, action, delta)
        delta *= scale
        scales[i] = scale
    return scales


def _aim_sample(policy, model, pool, params, delay, sigma, off, x, state, u, recent):
    # Roll only to the point at which the second set of commands takes effect.
    load, factors = zip(*(policy.load(row) for row in x), strict=True)
    _apply(model, u, np.stack(load))
    start = AIM_STEP - LOAD_STEP
    path = _simulate(model, pool, state, u[:, :start])
    first = LOAD_STEP + delay - LOAD_TICK
    recent[:, first : first + start] += path[:, :, 7:36]
    values = aim_inputs(x, recent, np.stack(factors))
    delta = np.stack([policy.aim(row)[0] for row in values])
    commands = u[:, start:].copy()
    _apply(model, commands, delta)
    x = aim_history(values, delta)
    initial = path[:, -1].copy()
    after = _simulate(model, pool, initial, commands)
    error, peak, speed, _ = _measure(model, initial, commands, after, x[:, :2])
    return Rollouts(
        params,
        delay,
        sigma,
        off[:, 0],
        x,
        initial,
        commands,
        error,
        peak,
        speed,
        recent=recent,
        adjustment=delta,
    )


def release_samples(parent, threads, seed, *, coarse):
    """Generate an independent population for each jitter range."""
    filters = _filters(parent, coarse=coarse)
    rng = np.random.default_rng(seed + (599522 if coarse else 146895))
    for i, (params, delay, width, _) in enumerate(_settings(rng, False)):
        if coarse and i % 3 == 0:
            params, delay = NOMINAL, 0
        yield _sample(
            parent,
            filters,
            params,
            delay,
            width,
            128,
            rng,
            threads,
            refine=True,
            coarse=coarse,
        )


def _release_challenges(rng, coarse):
    """Decouple arm identification from noisy measurements in a motor queue."""
    for i in range(180 if coarse else 108):
        k = i % 12
        u = rng.uniform
        params, delay = NOMINAL, 0
        if coarse:
            # Over-sample large hidden delays, where the second decision
            # has barely affected the received joint angles at tick 166.
            if 3 <= k < 9:
                params = DERATED
            elif k == 9:
                params = (u(0.58, 0.63), u(0.75, 1.05), 1.0, 1.0, 1.0)
            elif k == 10:
                params = (
                    u(0.62, 0.635),
                    u(0.75, 0.82),
                    u(1, 1.023),
                    u(0.977, 1),
                    u(0.935, 0.985),
                )
            elif k == 11:
                params = (
                    u(0.58, 0.635),
                    u(0.75, 1.05),
                    u(0.974, 1.026),
                    u(0.974, 1.026),
                    u(0.925, 1),
                )
            delay = int(rng.choice([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10]))
            if k == 0:
                delay = 0
            elif k in (3, 4, 5):
                delay = 10 if k != 4 else int(rng.integers(6, 11))
        else:
            # Vary one unobserved property at a time and then mix them.
            if k < 3:
                arm = (1.0, 1.0, u(0.005, 0.025))
            elif k < 6:
                arm = (1 + u(-0.014, 0.014), 1.0, 0.0)
            elif k < 8:
                arm = (1.0, 1 + u(-0.035, 0.035), 0.0)
            else:
                arm = (1 + u(-0.011, 0.011), 1 + u(-0.029, 0.029), u(0, 0.021))
                if k > 8:
                    delay = int(rng.integers(0, 11))
                    if k == 9:
                        params = DERATED
                    if k == 10:
                        params = (
                            u(0.58, 0.635),
                            u(0.75, 1.05),
                            u(0.977, 1.023),
                            u(0.977, 1.023),
                            u(0.935, 1),
                        )
            params += arm
        yield params, delay, u(0.96, 1.28)


def challenge_samples(parent, threads, seed, *, coarse):
    filters = _filters(parent, coarse=coarse)
    rng = np.random.default_rng(seed + (561166 if coarse else 157337))
    for params, delay, width in _release_challenges(rng, coarse):
        yield _sample(
            parent,
            filters,
            params,
            delay,
            width,
            128,
            rng,
            threads,
            refine=True,
            coarse=coarse,
        )


def apply_aim(parent, batch, policy, threads):
    model = parent.model(mass=batch.params[0], friction=batch.params[1])
    drives(batch.params).apply(model)
    pool = [mj.MjData(model) for _ in range(min(threads, len(batch.x)))]
    x, commands = batch.x, batch.commands
    if policy is not None:
        # Re-evaluate the complete bounded aim correction as in the runtime.
        delta = batch.adjustment + policy(torch.as_tensor(x))[0].numpy()
        commands = commands - batch.adjustment
        _apply(model, commands, delta)
        x = aim_history(x[:, :AIM_INPUT], delta)
    path = _simulate(model, pool, batch.state, commands)
    error, peak, speed, _ = _measure(model, batch.state, commands, path, x[:, :2])
    recent = batch.recent.copy()
    changed = FINAL_TICK - AIM_STEP - batch.delay
    recent[:, -changed:] += path[:, :changed, 7:36]
    start = FINAL_STEP - AIM_STEP
    return Rollouts(
        batch.params,
        batch.delay,
        batch.sigma,
        batch.offset,
        final_inputs(x, recent),
        path[:, start - 1].copy(),
        commands[:, start:].copy(),
        error,
        peak,
        speed,
    )
