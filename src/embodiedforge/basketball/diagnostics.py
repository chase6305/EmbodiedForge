"""Numerical oracles for the G1-specific launch adjoint."""

import mujoco as mj
import numpy as np
import torch
from mujoco import rollout

from .adjoint import LaunchAdjoint
from .launch import backspin, crossing, launch, separation
from .policy import checkpoint_form, make_policy, prefix, read_policy
from .scene import BODY_CLEARANCE, MULTI_FINGER


def _probe(states, target):
    end = states[:, -1]
    xy, height = crossing(end)
    spin = backspin(end, target)
    # Include a running loss to exercise accumulation through intermediate states.
    return (
        (xy - target).square().sum()
        + 0.3 * height.sum()
        + 0.01 * spin.sum()
        + 0.1 * states[:, :, 38].mean()
    )


def _branches(model, trace, actions):
    q, v = trace.states[:, :-1, 7:36], trace.states[:, :-1, 49:78]
    effort = (
        model.actuator_gainprm[:, 0] * (actions - q) + model.actuator_biasprm[:, 2] * v
    )
    clamped = np.sign(effort) * (np.abs(effort) > model.actuator_forcerange[:, 1])
    # Do not promote a 62-bit contact mask and a signed clamp to float64.
    # Such a conversion can silently drop the lowest contact bit.
    return np.column_stack(
        (
            trace.contacts.astype(np.uint64),
            (clamped.reshape(len(actions), -1) + 1).astype(np.uint64),
        )
    )


def _check_shot(sim, policy, target_xy, offset):
    model = sim.model
    lift = (
        policy.lift_delta
        if getattr(policy, "lift_feedback", None) is not None
        else None
    )
    support = (
        policy.support_delta
        if getattr(policy, "support_feedback", None) is not None
        else None
    )
    wrist = (
        policy.wrist_delta
        if getattr(policy, "wrist_feedback", None) is not None
        else None
    )
    initial, obs = prefix(
        model, np.array([offset]), lift=lift, support=support, wrist=wrist
    )
    initial.requires_grad_(True)
    target = torch.tensor([target_xy], dtype=torch.float64)
    inputs = torch.cat((target, obs), dim=1)
    # This check starts at release preparation, holding the measured prefix
    # fixed. Pickup parameters affect that prefix only. A pressure readout
    # replaces the four original sensors and paired heads replace residual.
    # Keep strict autograd checking for every other parameter.
    response = getattr(policy, "ball_response", None)
    excluded = ("lift_feedback.", "support_feedback.", "wrist_feedback.")
    if wrist is not None:
        # The bounded support signals also feed the release correction.
        excluded = (
            "lift_feedback.",
            "support_feedback.waves",
            "wrist_feedback.wave",
            "wrist_feedback.early",
        )
    if response is not None and response.pressure is not None:
        excluded += ("ball_response.sensors",)
        if response.nominal is not None:
            excluded += ("residual.",)
    parameters = {
        k: p for k, p in policy.named_parameters() if not k.startswith(excluded)
    }
    controls = policy(inputs)
    states = launch(sim, initial, controls)
    loss = _probe(states, target)
    analytic, dx, *dw = torch.autograd.grad(
        loss, (controls, initial, *parameters.values())
    )
    norm = sum(float(g.square().sum()) for g in dw) ** 0.5
    if not np.isfinite(norm) or norm < 1e-8:
        raise ArithmeticError("No finite nonzero policy gradient reached the actor")
    gaps = separation(sim, states.detach())[0].numpy()
    d = mj.MjData(model)
    body_ids = [model.geom(n).id for n in BODY_CLEARANCE]
    ball = model.geom("ball").id
    errors = []
    for x, gap in zip(states[0].detach().numpy(), gaps, strict=True):
        d.qpos[:] = x[: model.nq]
        mj.mj_forward(model, d)
        native = min(mj.mj_geomDistance(model, d, i, ball, 2.0, None) for i in body_ids)
        errors.append(abs(native - gap))
    start = initial.detach().numpy()
    rng = np.random.default_rng(312)
    delta = rng.normal(size=(3, *controls.shape[1:]))
    base = controls.detach().numpy()
    reference = _branches(model, sim.forward_batch(start, base), base)
    # Independently perturb the launch state while holding the earlier
    # observation fixed. Leave quaternion coordinates exactly normalized.
    direction = np.zeros((3, model.nq + model.nv))
    direction[0, 7:36] = rng.normal(size=29) * 0.1
    direction[1, 36:39] = [0.1, -0.05, 0.02]
    direction[2, model.nq :] = rng.normal(size=model.nv)
    directions = {
        name: torch.tensor(rng.normal(size=p.shape)) * 0.05
        for name, p in parameters.items()
    }
    expected = np.r_[
        (delta * analytic.numpy()).sum(axis=(1, 2)),
        direction @ dx[0].numpy(),
        sum(float((g * d).sum()) for g, d in zip(dw, directions.values(), strict=True)),
    ]

    @torch.no_grad()
    def native_loss(step):
        perturbed = {k: p + step * directions[k] for k, p in parameters.items()}
        actions = np.concatenate(
            (
                base + step * delta,
                np.repeat(base, 3, axis=0),
                torch.func.functional_call(policy, perturbed, (inputs,)).numpy(),
            )
        )
        starts = np.repeat(start, len(actions), axis=0)
        starts[3:6] += step * direction
        trace = sim.forward_batch(starts, actions)
        same = (_branches(model, trace, actions) == reference).all(1)
        initial_states = np.column_stack((np.zeros(len(starts)), starts))
        result = rollout.rollout(model, mj.MjData(model), initial_states, actions)[0]
        difference = float(abs(trace.states[:, 1:] - result[:, :, 1:]).max())
        batch = np.concatenate((starts[:, None], result[:, :, 1:]), axis=1)
        losses = [_probe(x[None], target).item() for x in torch.from_numpy(batch)]
        return np.array(losses), same, difference

    checks = []
    verified = np.zeros(len(expected), dtype=bool)
    passed = max(errors) < 1e-9
    # The rolling ball has much smaller contact features than the single
    # pad. Use two sub-microradian probes and refine only directions that
    # cross contact boundaries. Every direction must be verified.
    steps = (1e-7, 1e-8, 1e-9, 1e-10) if policy.form in MULTI_FINGER else (1e-6, 1e-7)
    for i, eps in enumerate(steps):
        if i >= 2 and verified.all():
            break
        plus, smooth_plus, dp = native_loss(eps)
        minus, smooth_minus, dm = native_loss(-eps)
        same = smooth_plus & smooth_minus
        numerical = (plus - minus) / (2 * eps)
        mismatch = np.abs(numerical - expected) / np.maximum(1.0, abs(expected))
        # Only shrink the step for directions still crossing a boundary.
        # Smaller differences on smooth directions lose precision by cancellation.
        assess = same if i < 2 else same & ~verified
        verified |= same
        passed &= bool((mismatch[assess] < 2e-4).all() and max(dp, dm) < 1e-9)
        checks.append(
            {
                "step": eps,
                "native": numerical.tolist(),
                "changed_contact_or_clamp": np.flatnonzero(~same).tolist(),
                "checked_directions": np.flatnonzero(assess).tolist(),
                "max_rollout_delta": max(dp, dm),
                "max_scaled_error": float(mismatch[assess].max())
                if assess.any()
                else None,
            }
        )
    return {
        "passed": bool(passed and verified.all()),
        "target_xy_m": list(target_xy),
        "offset_m": list(offset),
        "mass_kg": float(model.body_mass[model.geom("ball").bodyid[0]]),
        "friction": float(model.geom("ball").friction[0]),
        "horizon": controls.shape[1],
        "directions": [
            "control_1",
            "control_2",
            "control_3",
            "joints",
            "ball",
            "velocity",
            "actor",
        ],
        "analytic": expected.tolist(),
        "actor_gradient_norm": norm,
        "fixed_parameters": [
            k for k, _ in policy.named_parameters() if k not in parameters
        ],
        "max_gap_error_m": float(max(errors)),
        "central_differences": checks,
    }


def gradient_check(
    source=None, *, physics="mujoco", threads=1, checkpoint=None, sweep=False, form=None
):
    """Compare command, initial state and actor VJPs against native rollouts."""
    torch.set_num_threads(1)
    form = checkpoint_form(checkpoint, form)
    sim = LaunchAdjoint.build(source, physics=physics, threads=threads, form=form)
    policy = (
        read_policy(sim.model, checkpoint) if checkpoint else make_policy(sim.model)
    )
    report = _check_shot(sim, policy, (2.81, 0.06), (0.0, 0.0, 0.0))
    report.update(
        launch_physics=physics, threads=threads, checkpoint_sha256=policy.source_sha256
    )
    if sweep:
        extra = []
        outer = 0.0042 if policy.extension is not None else 0.0023
        for mass, friction, target, offset in (
            (0.63, 0.78, (2.04, -0.046), (-0.0019, 0.0006, -0.0005)),
            (0.58, 1.075, (3.17, 0.07), (outer, -0.0008, 0.001)),
        ):
            variant = LaunchAdjoint.build(
                source,
                physics=physics,
                threads=threads,
                mass=mass,
                friction=friction,
                form=form,
            )
            extra.append(_check_shot(variant, policy, target, offset))
        report["additional_shots"] = extra
        report["passed"] &= all(shot["passed"] for shot in extra)
    return report
