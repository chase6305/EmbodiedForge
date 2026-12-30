"""Post-release APG for the adaptive shot.

Freeze the throw and sample independent loaded lifts, including motor queues.
Only six pitch actuators can change, starting after both hands have released.
Each world differentiates the subsequent 62 contact steps and tracks the
unmodified motion as the policy hands control back to the reference.
"""

from copy import deepcopy

import numpy as np
import torch

from . import grip_history
from .adjoint import LaunchAdjoint
from .contacts import ContactMeasurements, SoleGaps
from .launch import launch, launch_with_acceleration, release_state
from .motion import CUP_END, Spot
from .replay import replay
from .scene import DT, SPEED, ArmDynamics

START = grip_history.STANCE
END = 330
SEED = 87191
SHOTS = 6
MIN_LOAD = 25.0
MARGIN_MM = 0.14

# Ball friction and mass, arm kp/kv, mass/inertia, armature and damping.
# Include both faster and slower responses to avoid overcorrecting one side.
PROFILES = (
    (0.90, 0.605, 1.000, 1.000, 1.000, 1.000, 0.000),
    (0.78, 0.630, 1.033, 0.969, 1.011, 0.979, 0.016),
    (0.81, 0.610, 0.968, 1.030, 1.012, 0.980, 0.014),
    (1.07, 0.618, 1.026, 0.981, 0.992, 1.020, 0.018),
    (0.91, 0.580, 1.035, 0.966, 1.012, 1.017, 0.010),
    (0.93, 0.583, 0.972, 1.018, 0.990, 1.019, 0.030),
)


RESPONSE_PROFILES = (
    PROFILES[0],
    PROFILES[2],
    PROFILES[4],
    PROFILES[1],
    PROFILES[3],
    PROFILES[5],
    (0.79, 0.629, 1.031, 0.969, 1.009, 0.977, 0.016),
    (1.09, 0.581, 1.031, 0.969, 1.009, 1.022, 0.011),
    (1.09, 0.580, 0.969, 1.032, 0.991, 0.977, 0.008),
    (0.755, 0.628, 0.969, 1.030, 1.009, 1.022, 0.009),
)
RESPONSE_SHOTS = 4
NEAR_SEED = 481364
NEAR_BINS = 8
# Slow-response light balls can briefly unload the left foot at long range.
# Include the opposite response to avoid trading one failure mode for another.
REFINE_SEED = 602531
REFINE_SHOTS = 6
REFINE_PROFILES = (
    (0.760, 0.581, 0.970, 1.030, 1.010, 0.976, 0.012),
    (1.020, 0.583, 0.976, 1.024, 1.008, 1.021, 0.020),
    (0.914, 0.589, 0.972, 1.031, 1.011, 0.979, 0.018),
    (1.080, 0.620, 1.030, 0.970, 0.989, 1.024, 0.015),
)


def settings(*, responsive=False, near=False, refine=False):
    options = {
        "seed": SEED,
        "profiles": RESPONSE_PROFILES if responsive else PROFILES,
        "shots_per_profile": RESPONSE_SHOTS if responsive else SHOTS,
        "window": [START, CUP_END],
        "rollout_end": END,
        "load_target_n": MIN_LOAD,
        "margin_mm": MARGIN_MM,
    }
    if near:
        options.update(
            seed=NEAR_SEED,
            profiles=RESPONSE_PROFILES,
            shots_per_profile=NEAR_BINS,
            stratified_range_m=[2.0, 3.0],
        )
    elif refine:
        options.update(
            seed=REFINE_SEED,
            profiles=RESPONSE_PROFILES + REFINE_PROFILES,
            shots_per_profile=REFINE_SHOTS,
            encoder_response="frozen",
            relative_to_checkpoint=True,
        )
    elif responsive:
        from .drive_fit import SENSOR_PROFILES, SENSOR_SEED, SENSOR_SHOTS

        options["encoder_response"] = {
            "seed": SENSOR_SEED,
            "profiles": SENSOR_PROFILES,
            "lifts": SENSOR_SHOTS,
            "last_encoder_tick": grip_history.READOUT,
        }
    return options


def _shots(model, actor, rng, count, *, near=False):
    states, plans, targets = [], [], []
    observations = []
    for i in range(count):
        if near:
            distance = rng.uniform(2 + i / NEAR_BINS, 2 + (i + 1) / NEAR_BINS)
        else:
            distance = (
                rng.uniform(2.72, 3.24) if i % 4 == 0 else rng.uniform(3.06, 3.21)
            )
        angle = rng.uniform(-1.5, 1.5)
        spot = Spot("stance", distance, angle, angle)
        lag = int(rng.integers(11))
        shot = replay(
            model,
            spot,
            actor.act,
            delay=lag,
            offset=rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002],
            encoder_sigma=0.00022,
            noise_seed=int(rng.integers(2**31)),
        )
        first = START + lag
        release = shot.metrics["release_s"]
        if release is None or release >= first * DT or shot.hand_loads_n[first:].any():
            raise ValueError(
                "Stance updates require a completed release before the leg pulse"
            )
        states.append(shot.states[first])
        plans.append(shot.commands[first : END + lag])
        targets.append(spot.target[0])
        observations.append(shot.observation)
    if actor.stance_rate is not None:
        inputs = torch.tensor(np.stack(observations), dtype=actor.center.dtype)
        factors = actor.stance_factors(inputs)
        gain = (factors[:, 2:] if near else factors[:, :2]).double()[:, :, None, None]
    else:
        gain = actor.stance_gain(torch.tensor(targets, dtype=torch.float64))[
            :, None, None
        ]
    return (
        torch.from_numpy(np.stack(states)),
        torch.from_numpy(np.stack(plans)),
        gain,
    )


class _Batch:
    def __init__(self, simulator, actor, rng, count, *, near=False):
        self.sim = simulator
        m = simulator.model
        self.soles = SoleGaps(m)
        self.measure = ContactMeasurements(m)
        self.initial, self.commands, self.gain = _shots(m, actor, rng, count, near=near)
        self.prior = launch(simulator, self.initial, self.commands)
        self.kp = torch.from_numpy(m.actuator_gainprm[:, 0])
        self.kv = -torch.from_numpy(m.actuator_biasprm[:, 2])
        self.limit = torch.from_numpy(m.actuator_forcerange[:, 1])
        self.reserve = self._effort(self.prior, self.commands).clamp_min(0.82)

    def _effort(self, path, commands):
        q = path[:, :-1, 7:36]
        v = path[:, :-1, 49:78]
        return (self.kp * (commands - q) - self.kv * v).abs() / self.limit

    def loss(self, adjustment):
        delta = self.gain * adjustment
        responsive = delta.ndim == 4
        commands = self.commands + (delta.sum(dim=1) if responsive else delta)
        path, qacc = launch_with_acceleration(self.sim, self.initial, commands)
        release_state(path)
        loads = self.measure(path, qacc)[..., 0]
        gaps = self.soles(path).amin(dim=-1) * 1000
        # A separated sole has no force gradient. Its geometric distance
        # still guides it towards contact. Skip the beginning of the ramp.
        begin = 3 if responsive else 4
        gap = gaps[:, begin:-1] if responsive else gaps[:, begin:]
        loss = ((gap + MARGIN_MM).relu() / 0.095).square().sum()
        loss += 0.65 * ((MIN_LOAD - loads[:, begin:]).relu() / 12).square().sum()
        loss += 0.2 * ((loads[:, begin:] - 235).relu() / 40).square().sum()
        excess = (self._effort(path, commands) - self.reserve).relu()
        loss += 0.5 * (excess / 0.04).square().sum()
        speed = path[:, :, 49:78].abs() / torch.from_numpy(SPEED)
        loss += 0.5 * ((speed - 0.9).relu() / 0.03).square().sum()
        loss = loss / len(path)
        delta = path - self.prior
        loss += 0.018 * (delta[:, :, 7:36] / 0.002).square().mean()
        loss += 0.020 * (delta[:, :, 49:78] / 0.14).square().mean()
        loss += 0.025 * (delta[:, :, :3] / 0.0007).square().mean()
        loss += 0.040 * (delta[:, -10:, 3:7] / 0.0005).square().mean()
        loss += 0.040 * (delta[:, -10:, 43:49] / 0.015).square().mean()
        return loss, loads.min().item(), gaps.max().item()


def _batches(policy, source, physics, threads, *, near=False, refine=False):
    options = settings(
        responsive=policy.stance_rate is not None, near=near, refine=refine
    )
    rng = np.random.default_rng(options["seed"])
    # A first fit replaces the selected waves. Refinement instead keeps
    # the full prior in the rollout and optimizes only a smooth increment.
    anchor = deepcopy(policy).float()
    if near:
        anchor.stance_near.zero_()
    elif not refine:
        anchor.stance.zero_()
        if anchor.stance_rate is not None:
            anchor.stance_rate.zero_()
    for mu, mass, kp, kv, scale, armature, damping in options["profiles"]:
        dynamics = ArmDynamics(
            kp_scale=kp,
            kv_scale=kv,
            mass_scale=scale,
            armature_scale=armature,
            damping=damping,
        )
        sim = LaunchAdjoint.build(
            source,
            physics=physics,
            threads=threads,
            form="adaptive",
            friction=mu,
            mass=mass,
            dynamics=dynamics,
        )
        yield _Batch(sim, anchor, rng, options["shots_per_profile"], near=near)


def _objective(policy, batches, *, near=False):
    responsive = policy.stance_rate is not None
    if responsive:
        waves = policy.stance_waves()
        change = (waves[2:] if near else waves[:2])[:, START - grip_history.START :]
    else:
        change = policy.stance_change()[START - grip_history.START :]
    adjustment = torch.nn.functional.pad(
        change @ policy.stance_joints, (0, 0, 0, END - CUP_END)
    )
    results = [batch.loss(adjustment) for batch in batches]
    loss = sum(row[0] for row in results) / len(results)
    if responsive:
        regular = 0.35 * (change / 0.003).square().mean()
        regular += 0.18 * (change.diff(dim=1) / 0.0008).square().mean()
        regular += 0.22 * (change.diff(n=2, dim=1) / 0.00018).square().mean()
        weights = (
            policy.stance_near
            if near
            else torch.stack((policy.stance, policy.stance_rate))
        )
        loss += 0.36 * (regular + 0.018 * weights.square().mean())
        peak = change.abs().sum(0).max()
    else:
        loss += 0.35 * (change / 0.003).square().mean()
        loss += 0.18 * (change.diff(dim=0) / 0.0008).square().mean()
        loss += 0.22 * (change.diff(n=2, dim=0) / 0.00018).square().mean()
        loss += 0.018 * policy.stance.square().mean()
        peak = change.abs().max()
    return loss, {
        "min_load_n": min(row[1] for row in results),
        "max_nearest_gap_mm": max(row[2] for row in results),
        "peak_change_rad": peak.item(),
    }


def fit_response(policy, source, physics, threads, updates, *, near=False):
    """Fit two waves after release, preserving the best scored pair for export."""
    from .drive_fit import fit_stance_sensor

    if near:
        policy.enable_near_stance()
    else:
        policy.enable_stance_feedback()
    policy.requires_grad_(False)
    sensor = {}
    # The residual aim network uses the very same response projection.
    # Regressing a new sensor here would change the throw before release.
    refine = not near and policy.residual is not None
    if not near and not refine:
        sensor["sensor_training_rmse"] = fit_stance_sensor(policy, source, threads)
    batches = list(_batches(policy, source, physics, threads, near=near, refine=refine))
    size = sum(len(batch.initial) for batch in batches)
    # Keep the optimizer's current iterate separate from the best actor.
    # A generator consumer can snapshot or stop after any accepted policy.
    candidate = deepcopy(policy)
    fields = ("stance_near",) if near else ("stance", "stance_rate")
    parameters = [getattr(candidate, field) for field in fields]
    saved = [getattr(policy, field) for field in fields]
    origin = [p.detach().clone() for p in saved] if refine else None
    for parameter in parameters:
        if refine:
            parameter.zero_()
        parameter.requires_grad_(True)
    # Take short steps across contact switches. A strong-Wolfe line search
    # often stops at a sole touchdown even if the next branch is better.
    opt = torch.optim.LBFGS(
        parameters, max_iter=1, history_size=16, tolerance_change=1e-11
    )

    def closure():
        opt.zero_grad(set_to_none=True)
        loss, metrics = _objective(candidate, batches, near=near)
        loss.backward()
        if not torch.isfinite(loss) or not all(
            torch.isfinite(p.grad).all() for p in parameters
        ):
            raise ArithmeticError("Nonfinite stance response objective or gradient")
        return loss.detach(), metrics

    current, stats = closure()
    best = initial = current.item()
    for step in range(1, updates + 1):
        opt.param_groups[0]["lr"] = 1.12 * max(0.12, 1 - (step - 1) / updates)
        # This single iteration has no line search. Reuse both the objective
        # and the gradients from the preceding evaluation of this iterate.
        opt.step(lambda value=current: value)
        current, trial = closure()
        change = 0.0
        if current.item() < best:
            best, stats = current.item(), trial
            with torch.no_grad():
                for i, (p, q) in enumerate(zip(parameters, saved, strict=True)):
                    value = p if origin is None else origin[i] + p
                    change = max(change, (value - q).abs().max().item())
                    q.copy_(value)
        yield {
            "stage": "drive-near-stance" if near else "drive-stance",
            "updates": step,
            "batch": size,
            **sensor,
            "initial_loss": initial,
            "loss": best,
            "trial_loss": current.item(),
            "closure_calls": step + 1,
            "max_weight_change": change,
            **stats,
        }


def fit(policy, source, physics, threads, updates):
    policy.enable_stance()
    policy.requires_grad_(False)
    weights = policy.stance.requires_grad_(True)
    batches = list(_batches(policy, source, physics, threads))
    opt = torch.optim.LBFGS(
        [weights],
        lr=0.94,
        max_iter=1,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
    )
    calls = 0
    cached = None

    def closure():
        nonlocal calls, cached
        opt.zero_grad(set_to_none=True)
        if cached is not None and torch.equal(weights.detach(), cached[0]):
            weights.grad = cached[1].clone()
            return cached[2]
        loss, stats = _objective(policy, batches)
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(weights.grad).all():
            raise ArithmeticError("Nonfinite stance objective or gradient")
        calls += 1
        cached = (weights.detach().clone(), weights.grad.clone(), loss.detach(), stats)
        return loss.detach()

    initial = closure().item()
    for step in range(1, updates + 1):
        previous = weights.detach().clone()
        opt.step(closure)
        value = closure().item()
        delta = (weights.detach() - previous).abs().max().item()
        yield {
            "stage": "adaptive-stance",
            "updates": step,
            "batch": len(batches) * SHOTS,
            "initial_loss": initial,
            "loss": value,
            "closure_calls": calls,
            "max_weight_change": delta,
            "converged": delta < 1e-8,
            **cached[3],
        }
        if delta < 1e-8:
            break
