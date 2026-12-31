"""Optimize the return to standing through the original robot and sole contacts.

The shot weights stay frozen. Start at tick 290 of three real throws and
backpropagate through each 580-step continuation. All are still in free
flight or through the rim without impact at the end of this window. Full
court replay, including impact with the floor, is checked separately.
"""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .adjoint import LaunchAdjoint
from .launch import launch
from .motion import Spot, reference
from .policy import read_policy
from .recovery import LENGTH, START, Recovery, leg_pitch, recovery_contract
from .replay import replay

HORIZON = 580
MODES = 13
RANGES = (2.0, 2.6, 3.2)


def _smooth(tick, start, end):
    x = np.clip((tick - start) / (end - start), 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def _template(model):
    """Relax the shooting wrist, fold each elbow, then let the arms settle."""
    u = reference(model)[1][START : START + HORIZON].copy()
    tick = START + np.arange(HORIZON)
    for begin, end, joint, sign, depth in (
        (START, 666, 15, 1, 0.60),
        (356, 758, 22, -1, 0.92),
    ):
        arm = u[:, joint : joint + 7]
        relaxed = np.array([-0.04, sign * 0.14, 0, 1.05, 0, 0, 0])
        start = np.full(7, begin)
        stop = np.full(7, end)
        stop[3] += 26
        if sign < 0:
            # Release axial roll and wrist flexion before dropping the elbow.
            start[[4, 6]] -= [46, 40]
            stop[[4, 6]] -= [86, 105]
        arm += _smooth(tick[:, None], start, stop) * (relaxed - arm)
        middle = begin + 183
        fold = depth * (_smooth(tick, begin, middle) - _smooth(tick, middle, end + 35))
        arm[:, 3] -= 0.92 * fold
        arm[:, 0] += 0.69 * fold
        arm[:, 1] += sign * 0.08 * fold
        arm[:, 2] += sign * 0.015 * fold
        if sign < 0:
            arm[:, 1] += 0.115 * fold
    x = np.clip((tick - 299) / 369, 0, 1)
    settle = _smooth(tick, 599, 811)
    u[:, [4, 10]] += (0.028 * x * x * (3 - 2 * x) - 0.011 * settle)[:, None]
    u[:, 14] += 0.043 * settle
    return torch.from_numpy(u)


def _basis():
    """Local smooth offsets with zero value and slope at both boundaries."""
    phase = np.minimum(1, np.arange(HORIZON) / 525)
    distance = phase[:, None] * (MODES + 1) - np.arange(1, MODES + 1)
    pulses = np.cos(np.clip(distance, -1, 1) * (np.pi / 2)) ** 2
    pulses[np.abs(distance) >= 1] = 0
    axes = ((0, 6), (3, 9), (4, 10), (14,), (1, 7), (5, 11), (12,), (13,), (2, 8))
    scales = (0.018, 0.018, 0.010, 0.035, 0.010, 0.008, 0.015, 0.016, 0.012)
    mapping = np.zeros((len(axes), 29))
    for i, (axis, scale) in enumerate(zip(axes, scales, strict=True)):
        mapping[i, list(axis)] = scale
    return torch.from_numpy(pulses), torch.from_numpy(mapping)


def _initial(model, actor):
    # On-axis throws keep the pitch axis and the sagittal translation aligned.
    rows = []
    for distance in RANGES:
        shot = replay(model, Spot("recovery", distance, 0), actor.act)
        if (
            shot.metrics["release_s"] >= START * model.opt.timestep
            or not shot.metrics["swish"]
        ):
            raise ValueError(
                "Recovery fitting requires a trained overhead shot with a clean release"
            )
        rows.append(shot.states[START])
    return torch.from_numpy(np.stack(rows))


def _cost(states, parameters):
    # For the upright training poses, quaternion Y measures sagittal rotation.
    # The residual of the hip-knee-ankle sum penalizes rocking either sole.
    velocity = states[:, :, 43:49]
    joints = states[:, :, 7:36]
    pitch = 2 * torch.asin(states[:, :, 5])
    soles = (
        pitch[:, :, None]
        + joints[:, :, [0, 6]]
        + joints[:, :, [3, 9]]
        + joints[:, :, [4, 10]]
    )
    torso = pitch + joints[:, :, 14]
    roll = 2 * states[:, :, 4] + joints[:, :, 13]
    displacement = states[:, :, 0] - states[:, :1, 0]
    tick = np.arange(HORIZON + 1)
    progress = torch.from_numpy(_smooth(tick, 5, 485))
    tail = torch.from_numpy((tick > 552).astype(float))
    path = ((pitch - (0.179 - 0.061 * progress)) / 0.035).square()
    path += ((displacement + 0.003 + 0.037 * progress) / 0.018).square()
    path += ((torso - 0.05 * (1 - progress)) / 0.032).square() + (roll / 0.02).square()
    path += ((soles - 0.002 * (1 - progress[:, None])) / 0.004).square().mean(2)
    scales = velocity.new_tensor([0.095, 0.045, 0.04, 0.14, 0.17, 0.18])
    path += (velocity / scales).square().sum(2)
    tail_rates = (velocity[:, :, :3] / 0.009).square().sum(2) + (
        velocity[:, :, 3:] / 0.018
    ).square().sum(2)
    # Static pitch for the relaxed PD targets is about 0.109 radians.
    terminal = ((pitch[:, -1].mean() - 0.109) / 0.002).square()
    terminal += (velocity[:, -1, 0].mean() / 0.003).square() + (
        velocity[:, -1, 4].mean() / 0.004
    ).square()
    penalty = parameters.square().mean() + 0.5 * parameters.diff(dim=0).square().mean()
    return (
        ((1 + 5 * tail) * (path + tail * tail_rates)).mean() + terminal + 0.08 * penalty
    )


def _check(objective, weights):
    """Check a deterministic direction using native perturbations on both sides."""
    p = weights.detach().requires_grad_()
    direction = torch.randn(
        p.shape, generator=torch.Generator().manual_seed(7123), dtype=p.dtype
    )
    direction /= direction.norm()
    derivative = torch.autograd.grad(objective(p)[0], p)[0]
    actual = (derivative * direction).sum().item()
    with torch.no_grad():
        step = 1e-5
        hi = objective(p + step * direction)[0].item()
        lo = objective(p - step * direction)[0].item()
    numeric = (hi - lo) / (2 * step)
    relative = abs(numeric - actual) / max(1e-5, abs(numeric), abs(actual))
    if not np.isfinite(relative) or relative > 1e-3:
        raise ArithmeticError(
            f"Recovery directional derivative differs by {relative:g}"
        )
    return {
        "analytic": actual,
        "central": numeric,
        "step": step,
        "relative_error": relative,
    }


def fit_recovery(
    checkpoint, output, source=None, *, physics="mujoco", threads=1, updates=100
):
    """Fit an optional controller component and bind it to the frozen checkpoint."""
    if type(updates) is not int or updates < 1:
        raise ValueError("Recovery needs at least one optimizer step")
    torch.set_num_threads(1)
    sim = LaunchAdjoint.build(source, form="overhead", physics=physics, threads=threads)
    model = sim.model
    actor = read_policy(model, checkpoint).eval()
    initial = _initial(model, actor)
    base = _template(model)
    pulses, mapping = _basis()
    p = torch.zeros((MODES, len(mapping)), dtype=torch.float64, requires_grad=True)

    def objective(params):
        controls = base + pulses @ (params @ mapping)
        states = launch(sim, initial, controls[None].expand(len(initial), -1, -1))
        return _cost(states, params), controls, states

    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    info = {
        "kind": "basketball-recovery-apg",
        "algorithm": "apg",
        "optimizer": "LBFGS",
        "checkpoint_sha256": actor.source_sha256,
        "contract": recovery_contract(),
        "ranges_m": list(RANGES),
        "horizon": HORIZON,
        "physics": physics,
        "threads": threads,
        "updates": updates,
        "versions": {k: version(k) for k in ("mujoco", "numpy", "torch", "casadi")},
    }
    if physics == "mjbatch":
        info["versions"]["mjbatch"] = version("mjbatch")
    opt = torch.optim.LBFGS(
        [p],
        lr=0.85,
        max_iter=updates,
        history_size=60,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-10,
        tolerance_grad=1e-8,
    )
    identity = run_identity("basketball", "fit-recovery", "g1-basketball")
    with managed_run(root, identity, metadata=info) as run:
        probe = _check(objective, p)
        best = float("inf")
        evaluations = 0
        best_p = None
        with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:

            def closure():
                nonlocal best, best_p, evaluations
                opt.zero_grad()
                loss = objective(p)[0]
                loss.backward()
                value = loss.item()
                if value < best:
                    best, best_p = value, p.detach().clone()
                evaluations += 1
                print(
                    json.dumps(
                        {"evaluation": evaluations, "loss": value, "best": best},
                        allow_nan=False,
                    ),
                    file=log,
                    flush=True,
                )
                return loss

            first = float(opt.step(closure).detach())
        with torch.no_grad():
            _, u, states = objective(best_p)
        pitch = leg_pitch(states[:, :-1, 7:36].mean(0).numpy())
        padding = LENGTH - HORIZON
        policy = Recovery(
            np.pad(u.numpy(), ((0, padding), (0, 0)), mode="edge"),
            np.pad(pitch, (0, padding), mode="edge"),
        )
        policy.check(model)
        archive = root / "recovery.npz"
        archive.write_bytes(policy.payload(actor.source_sha256))
        result = {
            "initial_loss": first,
            "loss": best,
            "evaluations": evaluations,
            "gradient": probe,
            "recovery_sha256": file_sha256(archive),
        }
        run.update(result)
    return result
