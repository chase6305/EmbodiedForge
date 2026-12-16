"""Compare equal-budget differentiable control of a cart or planar arm on CPU."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from pathlib import Path

import torch

from embodiedforge.learning.adversarial_dr import AdversarialDRCfg, GradAdvDRController
from embodiedforge.learning.checkpoints import (
    atomic_save,
    finite_tensors,
    validate_adam_checkpoint,
)


class PhysicsBatch:
    def corner_params(self, available):
        bounds = self.physics_param_bounds()
        if available < 2 ** len(bounds):
            count = 2 ** len(bounds)
            raise ValueError(f"Corner coverage requires {count} non-adversarial worlds")
        grid = torch.cartesian_prod(*(torch.stack(pair) for pair in bounds.values()))
        return dict(zip(bounds, grid.T, strict=True))

    def set_physics_params(self, params):
        self.params = (
            params
            if params is not None
            else {
                k: (lo + hi) / 2 for k, (lo, hi) in self.physics_param_bounds().items()
            }
        )


class Cart(PhysicsBatch):
    """Track unit speed from rest with bounded motor force and viscous drag."""

    output_size = 1

    def __init__(self, observation="error"):
        self.input_size = {"error": 1, "delta": 2, "history": 3}[observation]
        self.set_physics_params(None)

    def physics_param_bounds(self):
        return {
            "mass": (torch.tensor(0.5), torch.tensor(1.8)),
            "drag": (torch.tensor(0.1), torch.tensor(1.0)),
            "gain": (torch.tensor(0.65), torch.tensor(1.35)),
        }

    def losses(self, policy, worlds, horizon):
        p = self.params
        velocity = p["mass"].new_zeros(worlds)
        delta = action = velocity
        total = 0
        for _ in range(horizon):
            error = 1 - velocity
            obs = error[:, None]
            if self.input_size == 2:
                obs = torch.stack((error, delta), dim=-1)
            elif self.input_size == 3:
                obs = torch.stack((error, delta, action / 4), dim=-1)
            action = 4 * policy(obs).squeeze(-1).tanh()
            acceleration = (p["gain"] * action - p["drag"] * velocity) / p["mass"]
            delta = 0.1 * acceleration
            velocity = velocity + delta
            total = total + (1 - velocity).square() + 0.002 * action.square()
        return total / horizon


class PlanarArm(PhysicsBatch):
    """Two horizontal 0.5 m, 1 kg uniform links with a point payload at the tip."""

    output_size = 2

    def __init__(self, observation):
        self.observation = observation
        self.input_size = {"error": 4, "delta": 6, "history": 8}[observation]
        self.set_physics_params(None)

    def physics_param_bounds(self):
        return {
            "payload": (torch.tensor(0.0), torch.tensor(0.8)),
            "damping": (torch.tensor(0.1), torch.tensor(0.8)),
            "gain": (torch.tensor(0.7), torch.tensor(1.3)),
        }

    def joint_damping(self):
        return self.params["damping"]

    def dynamics_coefficients(self):
        """Constant inertia and actuator terms for one batch of physical parameters."""
        m = self.params["payload"]
        gain = self.params["gain"]
        coupling = 0.25 * (0.5 + m)
        distal = 0.25 * (1 / 3 + m)
        return (
            coupling,
            distal,
            0.25 * (4 / 3 + m) + distal,
            distal + 0.04,
            4 * gain,
            2 * gain,
        )

    def rollout_coefficients(self):
        # Keep the original backward accumulation order for the physics adjoint.
        if torch.is_grad_enabled() and (
            self.params["payload"].requires_grad or self.params["gain"].requires_grad
        ):
            return None
        return self.dynamics_coefficients()

    def acceleration(self, q, v, command, *, external=None, coefficients=None):
        # M(q) qdd = torque - viscous drag - Coriolis/centrifugal terms.
        damping = self.joint_damping()
        coupling, distal, proximal, d, gain1, gain2 = (
            coefficients if coefficients is not None else self.dynamics_coefficients()
        )
        elbow = q[:, 1]
        shoulder_rate, elbow_rate = v.unbind(-1)
        cross = coupling * elbow.cos()
        h = coupling * elbow.sin()
        # Reflected rotor inertia contributes to the diagonal only.
        a = proximal + 2 * cross + 0.04
        b = distal + cross
        r1 = (
            gain1 * command[:, 0]
            - damping * shoulder_rate
            + h * elbow_rate * (2 * shoulder_rate + elbow_rate)
        )
        r2 = gain2 * command[:, 1] - damping * elbow_rate - h * shoulder_rate.square()
        if external is not None:
            r1 = r1 + external[:, 0]
            r2 = r2 + external[:, 1]
        return (
            torch.stack((d * r1 - b * r2, a * r2 - b * r1), dim=-1)
            / (a * d - b.square())[:, None]
        )

    def losses(self, policy, worlds, horizon):
        coefficients = self.rollout_coefficients()
        q = self.params["payload"].new_zeros(worlds, 2)
        target = q.new_tensor([0.6, -0.9])
        v = delta = command = q
        total = 0
        for _ in range(horizon):
            features = [target - q, v / 4]
            if self.observation in ("delta", "history"):
                features.append(delta)
            if self.observation == "history":
                features.append(command)
            command = policy(torch.cat(features, dim=-1)).tanh()
            delta = 0.04 * self.acceleration(q, v, command, coefficients=coefficients)
            v = v + delta
            q = q + 0.04 * v
            total = total + (
                (target - q).square() + 0.01 * v.square() + 0.002 * command.square()
            ).mean(-1)
        return total / horizon


class WallPress(PlanarArm):
    """Press a frictionless, unilateral spring wall with the arm tip."""

    def __init__(self, observation, *, integral=False, substeps=1):
        if type(substeps) is not int or substeps < 1:
            raise ValueError("Contact substeps must be a positive integer")
        self.substeps = substeps
        super().__init__(observation)
        self.integral = integral
        self.input_size += int(integral)

    observe_normal_speed = False
    recontact_force = 0.0
    fast_recovery = False
    tangent_feedback = None
    tangent_delay = 0
    tangent_inverse_mass = 0.0
    initial_angles = (0.0, 0.0)
    output_scale = 1.0
    wall_y = 0.015
    target_force = 2.0
    dt = 0.02
    motor_bias = math.atanh(0.5)

    def physics_param_bounds(self):
        return {
            "payload": (torch.tensor(0.0), torch.tensor(0.8)),
            "stiffness": (torch.tensor(120.0), torch.tensor(320.0)),
            "gain": (torch.tensor(0.7), torch.tensor(1.3)),
        }

    def joint_damping(self):
        return 0.45

    @staticmethod
    def normal_jacobian(q):
        distal_cos = q.sum(-1).cos()
        return 0.5 * torch.stack((q[:, 0].cos() + distal_cos, distal_cos), dim=-1)

    def contact(self, q, v, *, jy=None, control=True):
        shoulder = q[:, 0]
        distal = q.sum(-1)
        s1, s2 = shoulder.sin(), distal.sin()
        gap = self.wall_y - 0.5 * (s1 + s2)
        force = self.params["stiffness"] * (-gap).relu()
        if jy is None:
            jy = self.normal_jacobian(q)
        torque = -force[:, None] * jy
        return self.surface_response(v, gap, force, torque, jy, s1, s2, control=control)

    def surface_response(self, v, gap, force, torque, jy, s1, s2, *, control=True):
        return gap, force, torque, None, self.motor_bias

    def integrate_error(self, accumulated, force):
        """Reset on separation and bound the per-world integral to prevent windup."""
        updated = accumulated + self.dt * (1 - force / self.target_force)
        return torch.where(force > 0, updated, 0.0).clamp(-0.1, 0.1)

    def losses(
        self,
        policy,
        worlds,
        horizon,
        *,
        force_trace=None,
        speed_trace=None,
        pulses=None,
        clean_tail_weight=0.0,
        substep_forces=None,
        substep_speeds=None,
        recovery_weight=0.0,
    ):
        # The simulated transport queue belongs to this trajectory only.
        pending = deque() if self.tangent_delay else None
        impulses = (
            deque(maxlen=self.tangent_delay)
            if self.tangent_inverse_mass and pending is not None
            else None
        )
        coefficients = self.rollout_coefficients()
        q = self.params["payload"].new_zeros(worlds, 2)
        v = delta = command = q
        q = q + q.new_tensor(self.initial_angles)
        jy = self.normal_jacobian(q)
        gap, force, torque, speed, bias = self.contact(q, v, jy=jy)
        accumulated = torch.zeros_like(force)
        touched = False
        adapting = isinstance(policy, RecoveryPolicy)
        gate = torch.zeros_like(force) if adapting else None
        remember = adapting and policy.context
        context = q.new_zeros(worlds, 4) if remember else None
        dt = self.dt / self.substeps
        if (clean_tail_weight or recovery_weight) and (speed is None or pulses is None):
            raise ValueError("Extra tracking costs require sliding pulse labels")
        if recovery_weight:
            gap_weights, tracking_weights = recovery_weights(pulses)
            recovery = 0
        tail_error = 0
        total = 0
        for step in range(horizon):
            features = [
                gap[:, None] / 0.02,
                1 - force[:, None] / self.target_force,
                v / 4,
            ]
            if self.observation in ("delta", "history"):
                features.append(delta)
            if self.observation == "history":
                features.append(command)
            if self.integral:
                accumulated = self.integrate_error(accumulated, force)
                features.append(accumulated[:, None] / 0.1)
            if speed is not None:
                features.append((speed / self.target_speed - 1)[:, None])
            if self.observe_normal_speed:
                normal_speed = (jy * v).sum(-1)
                features.append(normal_speed[:, None] / 0.2)
            if adapting:
                # Never anticipate a pulse or accelerate the initial approach.
                touched = touched | (force > 0)
            obs = torch.cat(features, dim=-1)
            if adapting:
                gate = policy.next_gate(
                    gate,
                    touched,
                    force,
                    normal_speed if self.observe_normal_speed else None,
                )
                output = policy(obs, gate, context)
                if policy.feedback:
                    bias = bias + policy.feedback * self.tracking_bias(
                        q, jy, v, force, speed, gate
                    )
            else:
                output = policy(obs)
            # Hold the policy output and pulse for the full control tick. Only
            # the optional low-level correction can use measurements in between.
            base_bias = bias
            residual = self.output_scale * output
            pulse = None if pulses is None else pulses[step, :, None]
            previous_v = v
            tick_speed = speed
            for index in range(self.substeps):
                if index == 0 or self.fast_recovery:
                    bias = base_bias
                    if self.recontact_force:
                        touched = touched | (force > 0)
                        correction = self.recontact_bias(gap, jy, v, touched)
                        if self.tangent_feedback:
                            tangent = self.tangent_bias(
                                q, force, speed, tick_speed, impulses
                            )
                            if pending is not None:
                                pending.append(tangent)
                                tangent = (
                                    pending.popleft()
                                    if len(pending) > self.tangent_delay
                                    else 0
                                )
                            correction = correction + tangent
                        bias = bias + correction
                    command = (bias + residual).tanh()
                if remember and index == 0 and policy.context_alpha:
                    # Store only policy-rate commands, before the first physics substep.
                    context = policy.update_context(
                        context,
                        gate,
                        command,
                        force / self.target_force,
                        speed / self.target_speed,
                        alpha=policy.context_alpha,
                    )
                external = torque if pulse is None else torque - pulse * jy
                delta = dt * self.acceleration(
                    q, v, command, external=external, coefficients=coefficients
                )
                v = v + delta
                q = q + dt * v
                jy = self.normal_jacobian(q)
                gap, force, torque, speed, bias = self.contact(
                    q, v, jy=jy, control=index + 1 == self.substeps
                )
                if substep_forces is not None:
                    substep_forces.append(force)
                if substep_speeds is not None:
                    substep_speeds.append(speed)
            if self.substeps > 1:
                delta = v - previous_v
            if speed is not None:
                speed_error = 0.25 * (speed / self.target_speed - 1).square()
                total = total + speed_error
                if speed_trace is not None:
                    speed_trace.append(speed)
            if force_trace is not None:
                force_trace.append(force)
            force_error = (1 - force / self.target_force).square()
            if clean_tail_weight and step >= horizon // 2:
                tail_error = tail_error + speed_error + force_error
            distance = gap.relu() / 0.02
            if recovery_weight:
                recovery = (
                    recovery
                    + gap_weights[step] * distance
                    + tracking_weights[step] * (force_error + speed_error)
                )
            total = total + force_error + distance.square() + 0.01 * v.square().sum(-1)
        if clean_tail_weight:
            total = total + clean_tail_weight * tail_error * ~pulses.any(dim=0)
        if recovery_weight:
            return total / horizon + recovery_weight * recovery
        return total / horizon


def recovery_weights(pulses):
    """Per-world means over the first 16 responses and their final three samples."""
    # sample_pulses produces at most one nonzero entry per column.
    ticks = torch.arange(len(pulses), device=pulses.device)[:, None]
    start = pulses.abs().argmax(dim=0)
    stop = (start + 16).clamp_max(len(pulses))
    window = pulses.any(dim=0) & (ticks >= start) & (ticks < stop)
    tail = window & (ticks >= stop - 3)
    return tuple(
        mask.to(pulses.dtype) / mask.sum(dim=0).clamp_min(1) for mask in (window, tail)
    )


class WallSlide(WallPress):
    """Slide toward decreasing x while regulating the wall-normal force."""

    initial_angles = (-0.6, 1.2)
    target_speed = -0.12

    def __init__(
        self,
        observation,
        *,
        integral=False,
        residual=False,
        recovery_damping=0.0,
        normal_speed=False,
        recontact_force=0.0,
        fast_recovery=False,
        unload_boost=0.0,
        tangent_feedback=None,
        tangent_limit=2.0,
        substeps=1,
    ):
        super().__init__(observation, integral=integral, substeps=substeps)
        if (
            not math.isfinite(recontact_force)
            or recontact_force < 0
            or (recontact_force and not residual)
        ):
            raise ValueError(
                "Recontact requires residual control and a finite nonnegative force"
            )
        if fast_recovery and (not recontact_force or substeps < 2):
            raise ValueError(
                "Fast recovery requires multiple substeps and a positive recontact force"
            )
        if (
            not math.isfinite(unload_boost)
            or unload_boost < 0
            or (unload_boost and not fast_recovery)
        ):
            raise ValueError(
                "Unloading boost requires fast recovery and a finite nonnegative force"
            )
        if not math.isfinite(tangent_limit) or tangent_limit <= 0:
            raise ValueError("--tangent-limit must be finite and positive")
        self.tangent_limit = tangent_limit
        if tangent_feedback is not None:
            validate_tangent_feedback(tangent_feedback, fast_recovery)
            self.tangent_feedback = (
                tuple(tangent_feedback) if any(tangent_feedback) else None
            )
        self.unload_boost = unload_boost
        self.fast_recovery = fast_recovery
        self.recontact_force = recontact_force
        self.observe_normal_speed = normal_speed
        self.input_size += 1 + int(normal_speed)
        self.residual = residual
        self.recovery_damping = recovery_damping
        self.output_scale = 0.35 if residual else 1.0

    @staticmethod
    def tangent_jacobian(s1, s2):
        return -0.5 * torch.stack((s1 + s2, s2), dim=-1)

    def tangent_bias(self, q, force, speed, tick_speed, impulses=None):
        """Predict the effect of previously issued commands before computing feedback."""
        if impulses:
            # Approximate the speed change without reading the world's true inertia.
            speed = speed + self.tangent_inverse_mass * sum(impulses)
        damping, tracking = self.tangent_feedback
        fx = damping * (tick_speed - speed) + tracking * (self.target_speed - speed)
        # Limit effort before ramping it down during unloading.
        fx = fx.clamp(-self.tangent_limit, self.tangent_limit) * (
            force / self.target_force
        ).clamp(0, 1)
        if impulses is not None:
            impulses.append((self.dt / self.substeps) * fx)
        jx = self.tangent_jacobian(q[:, 0].sin(), q.sum(-1).sin())
        return jx * fx[:, None] / q.new_tensor([4.0, 2.0])

    def tracking_bias(self, q, jy, v, force, speed, gate):
        """Fade in task-space tracking as normal contact builds back up."""
        s2 = q.sum(-1).sin()
        jx = self.tangent_jacobian(q[:, 0].sin(), s2)
        active = gate * (force / self.target_force).clamp(0, 1)
        fx = 12 * (self.target_speed - speed)
        fy = self.target_force - force - 6 * (jy * v).sum(-1)
        torque = jx * fx[:, None] + jy * fy[:, None]
        return active[:, None] * torque / v.new_tensor([4.0, 2.0])

    def recontact_bias(self, gap, jy, v, touched):
        """Bound the normal correction using only measurements up to this instant."""
        normal_speed = (jy * v).sum(-1)
        remaining = gap - 0.25 * self.dt * normal_speed.relu()
        activation = remaining / 0.001
        if self.fast_recovery:
            # React to rapid unloading before the spring fully decompresses.
            unloading = (-normal_speed - 0.05) / 0.1
            activation = torch.maximum(activation, unloading)
        limit = self.recontact_force
        if self.unload_boost:
            # Increase the limit only during rapid outward motion, not on the return.
            limit = limit + self.unload_boost * ((-normal_speed - 0.1) / 0.1).clamp(
                0, 1
            )
        correction = limit * (touched * activation.clamp(0, 1))
        return jy * correction[:, None] / v.new_tensor([4.0, 2.0])

    def physics_param_bounds(self):
        return {
            **super().physics_param_bounds(),
            "friction": (torch.tensor(0.1), torch.tensor(0.9)),
        }

    def surface_response(self, v, gap, force, torque, jy, s1, s2, *, control=True):
        jx = self.tangent_jacobian(s1, s2)
        speed = (jx * v).sum(-1)
        friction = -self.params["friction"] * force * torch.tanh(speed / 0.04)
        torque = torque + friction[:, None] * jx
        bias = self.motor_bias
        if control and self.residual:
            # Use only measured state and nominal friction in the controller.
            fx = 6 * (self.target_speed - speed) - 0.5 * force
            normal_speed = (jy * v).sum(-1)
            fy = self.target_force - 9 * normal_speed
            if self.recovery_damping:
                fy = fy + self.recovery_damping * (-normal_speed - 0.05).relu()
            bias = (jx * fx[:, None] + jy * fy[:, None]) / v.new_tensor([4.0, 2.0])
        return gap, force, torque, speed, bias


def validate_tangent_feedback(gains, fast_recovery):
    if len(gains) != 2 or any(not math.isfinite(x) or x < 0 for x in gains):
        raise ValueError("--tangent-feedback expects two finite nonnegative gains")
    if any(gains) and not fast_recovery:
        raise ValueError("--tangent-feedback requires --fast-recovery")


def add_tangent_feedback(parser, *, limit_default=2.0):
    parser.add_argument(
        "--tangent-limit",
        type=float,
        default=limit_default,
        help="Force cap in N for the extra tangential feedback, before contact scaling.",
    )
    parser.add_argument(
        "--tangent-feedback",
        type=float,
        nargs=2,
        metavar=("DAMPING", "TRACKING"),
        help="Fast within-tick damping and target speed feedback in N s/m. Use 0 0 to disable.",
    )


def add_pulse_ranges(parser):
    parser.add_argument(
        "--recovery-weight",
        type=float,
        default=0.0,
        help="Extra loss for separation and late tracking error over the first 16 responses.",
    )
    parser.add_argument(
        "--pulse-range",
        nargs=2,
        type=float,
        metavar=("MIN", "MAX"),
        help="Training pulse magnitude range in newtons (default 6 to 12).",
    )
    parser.add_argument(
        "--pulse-steps",
        nargs=2,
        type=int,
        metavar=("START", "STOP"),
        help="Training pulse steps, stop excluded (default middle third).",
    )


def pulse_ranges(horizon, magnitude=None, steps=None):
    low, high = magnitude if magnitude is not None else (6.0, 12.0)
    start, stop = steps if steps is not None else (horizon // 3, 2 * horizon // 3)
    if not (0 < low <= high and math.isfinite(high)):
        raise ValueError("Expected positive finite pulse magnitudes with MIN <= MAX")
    if not 0 <= start < stop <= horizon:
        raise ValueError("Pulse steps must satisfy 0 <= START < STOP <= horizon")
    return (low, high), (start, stop)


def sample_pulses(worlds, horizon, generator, *, magnitude=None, steps=None):
    """One outward force pulse on half the worlds in expectation."""
    (low, high), (start, stop) = pulse_ranges(horizon, magnitude, steps)
    step = torch.randint(start, stop, (worlds,), generator=generator)
    magnitude = low + (high - low) * torch.rand(worlds, generator=generator)
    enabled = torch.rand(worlds, generator=generator) < 0.5
    return torch.zeros(horizon, worlds).scatter_(
        0, step[None], (enabled * magnitude)[None]
    )


class ContactWindow:
    """Accumulate post-pulse zero counts and peaks without retaining dense traces."""

    def __init__(self, grid, skip):
        self.skip = skip
        self.zeros = grid.new_zeros(len(grid), dtype=torch.long)
        self.peak = grid.new_full((len(grid),), -torch.inf)

    def append(self, force):
        if self.skip:
            self.skip -= 1
            return
        self.zeros.add_(force <= 0)
        torch.maximum(self.peak, force, out=self.peak)

    def summary(self, mask=slice(None)):
        return self.zeros[mask], self.peak[mask]


def recovery_in_band(force, speed, env):
    return ((force - env.target_force).abs() <= 0.4) & (
        (speed - env.target_speed).abs() <= 0.04
    )


def recovery_metrics(
    force, speed, env, *, substep_forces=None, deadline=None, contact_summary=None
):
    """Post-pulse traces include the first sample affected by the disturbance."""
    good = recovery_in_band(force, speed, env)
    windows = good.unfold(0, 3, 1).all(-1)
    recovered = windows.any(dim=0)
    first = windows.int().argmax(dim=0) + 3
    elapsed = torch.where(recovered, first, len(force))
    dense = contact_summary is not None or substep_forces is not None
    sample_dt = env.dt / env.substeps if dense else env.dt
    if contact_summary is None:
        if substep_forces is None:
            substep_forces = force
        zeros = (substep_forces <= 0).sum(dim=0)
        peak = substep_forces.amax(dim=0)
    else:
        zeros, peak = contact_summary
    metrics = {
        "pulse_recovery_rate": recovered.float().mean().item(),
        "pulse_terminal_rate": windows[-1].float().mean().item(),
        "pulse_capped_time_s": elapsed.float().mean().item() * env.dt,
        "pulse_separation_rate": (zeros > 0).float().mean().item(),
        "pulse_zero_force_s": zeros.float().mean().item() * sample_dt,
        "pulse_peak_force": peak.max().item(),
        "pulse_force_mae": (force - env.target_force).abs().mean().item(),
        "pulse_speed_mae": (speed - env.target_speed).abs().mean().item(),
    }

    if deadline is not None:
        if not 3 <= deadline <= len(force):
            raise ValueError("Expected 3 <= deadline <= window")
        # Both rates use all worlds as denominator, even if none meet the deadline.
        met = windows[deadline - 3]
        held = met & good[deadline:].all(dim=0)
        metrics.update(
            pulse_deadline_rate=met.float().mean().item(),
            pulse_sustained_rate=held.float().mean().item(),
            pulse_relapse_rate=(met & ~held).float().mean().item(),
        )
    return metrics


def parameter_grid(env):
    return torch.cartesian_prod(
        *(torch.linspace(lo, hi, 5) for lo, hi in env.physics_param_bounds().values())
    )


def interior_grid(env, bins=8):
    """Cartesian product of bin midpoints, excluding the parameter bounds."""
    fractions = (torch.arange(bins) + 0.5) / bins
    return torch.cartesian_prod(
        *(
            torch.lerp(lo, hi, fractions)
            for lo, hi in env.physics_param_bounds().values()
        )
    )


@torch.no_grad()
def evaluate_pulse(
    env, policy, grid, start, window, magnitude, *, breakdown=False, deadline=None
):
    """Evaluate a pulse at a zero-based step with a fixed observation window."""
    if start < 0 or window < 3 or not math.isfinite(magnitude) or magnitude <= 0:
        raise ValueError("Expected start >= 0, window >= 3 and positive finite force")
    if deadline is not None and not 3 <= deadline <= window:
        raise ValueError("Expected 3 <= deadline <= window")
    horizon = start + window
    pulses = grid.new_zeros(horizon, len(grid))
    pulses[start] = magnitude
    trace, speeds = [], []
    contact = ContactWindow(grid, start * env.substeps) if env.substeps > 1 else None
    previous = env.params
    try:
        env.set_physics_params(
            dict(zip(env.physics_param_bounds(), grid.T, strict=True))
        )
        losses = env.losses(
            policy,
            len(grid),
            horizon,
            force_trace=trace,
            speed_trace=speeds,
            pulses=pulses,
            **({"substep_forces": contact} if contact is not None else {}),
        )
    finally:
        env.set_physics_params(previous)
    force = torch.stack(trace[start:])
    speed = torch.stack(speeds[start:])
    metrics = recovery_metrics(
        force,
        speed,
        env,
        contact_summary=contact.summary() if contact else None,
        deadline=deadline,
    )
    metrics["pulse_grid_max_loss"] = losses.max().item()
    if breakdown:
        # Reuse the same trajectory for every marginal slice of the grid.
        groups = {}
        for name, column in zip(env.physics_param_bounds(), grid.T, strict=True):
            groups[name] = []
            for value in column.unique(sorted=True):
                mask = column == value
                subset = recovery_metrics(
                    force[:, mask],
                    speed[:, mask],
                    env,
                    contact_summary=contact.summary(mask) if contact else None,
                    deadline=deadline,
                )
                groups[name].append(
                    {"value": value.item(), "worlds": int(mask.sum()), **subset}
                )
        metrics["by_parameter"] = groups
    return metrics


@torch.no_grad()
def evaluate(env, policy, horizon, *, eval_pulse=0):
    env.set_physics_params(None)
    nominal = env.losses(policy, 1, horizon).item()
    bounds = env.physics_param_bounds()
    grid = parameter_grid(env)
    env.set_physics_params(dict(zip(bounds, grid.T, strict=True)))
    extra = {}
    if isinstance(env, WallPress):
        trace = []
        speeds = []
        losses = env.losses(
            policy, len(grid), horizon, force_trace=trace, speed_trace=speeds
        )
        forces = torch.stack(trace)
        tail = forces[-max(1, horizon // 4) :]
        extra = {
            "grid_peak_force": forces.max().item(),
            "grid_tail_force_mae": (tail - env.target_force).abs().mean().item(),
            "grid_tail_contact": (tail > 0).float().mean().item(),
        }
        if speeds:
            speed = torch.stack(speeds)[-len(tail) :]
            extra["grid_tail_speed_mae"] = (
                (speed - env.target_speed).abs().mean().item()
            )
            extra["grid_contact_loss"] = (
                ((forces[:-1] > 0) & (forces[1:] <= 0)).any(dim=0).float().mean().item()
            )
    else:
        losses = env.losses(policy, len(grid), horizon)

    if eval_pulse:
        start = horizon // 2
        extra.update(
            evaluate_pulse(env, policy, grid, start, horizon - start, eval_pulse)
        )

    interior = interior_grid(env)
    env.set_physics_params(dict(zip(bounds, interior.T, strict=True)))
    interior_losses = env.losses(policy, len(interior), horizon)
    return {
        **extra,
        "interior_mean_loss": interior_losses.mean().item(),
        "interior_max_loss": interior_losses.max().item(),
        "worst_params": dict(zip(bounds, grid[losses.argmax()].tolist(), strict=True)),
        "nominal_loss": nominal,
        "grid_mean_loss": losses.mean().item(),
        "grid_max_loss": losses.max().item(),
    }


def aggregate_loss(losses, *, rms):
    """Reduce nonnegative per-world costs while keeping every world in backward."""
    if rms:
        return torch.linalg.vector_norm(losses) / losses.numel() ** 0.5
    return losses.mean()


def grouped_loss(losses, pulsed, *, rms, pulse_weight):
    """Assign total weight to each group independent of its sampled size."""
    disturbed = losses[pulsed]
    clean = losses[~pulsed]
    if not disturbed.numel() or not clean.numel():
        return aggregate_loss(losses, rms=rms)
    return pulse_weight * aggregate_loss(disturbed, rms=rms) + (
        1 - pulse_weight
    ) * aggregate_loss(clean, rms=rms)


class RecoveryPolicy(torch.nn.Module):
    """A frozen slide policy plus a bounded residual following measured contact loss."""

    def __init__(
        self,
        base,
        trigger_speed=None,
        decay=16,
        feedback=0.0,
        context=False,
        context_alpha=0.25,
    ):
        super().__init__()
        self.base = base.requires_grad_(False)
        if type(decay) is not int or decay < 1:
            raise ValueError("Recovery decay must be a positive number of ticks")
        if not math.isfinite(feedback) or feedback < 0:
            raise ValueError("Recovery feedback must be nonnegative and finite")
        if not 0 <= context_alpha <= 1:
            raise ValueError("Context alpha must be in [0, 1]")
        self.context_alpha = context_alpha
        self.context = context
        self.feedback = feedback
        self.decay = decay
        self.trigger_speed = trigger_speed
        self.correction = torch.nn.Sequential(
            torch.nn.Linear(base[0].in_features + (5 if context else 1), 16),
            torch.nn.Tanh(),
            torch.nn.Linear(16, base[-1].out_features),
            torch.nn.Tanh(),
        )
        torch.nn.init.zeros_(self.correction[-2].weight)
        torch.nn.init.zeros_(self.correction[-2].bias)

    def next_gate(self, previous, touched, force, normal_speed=None):
        trigger = force <= 0
        if self.trigger_speed is not None:
            trigger = trigger | (normal_speed <= -self.trigger_speed)
        # Recover integer ticks so a non-binary fraction cannot leave a residual gate.
        ticks = (previous * self.decay).round()
        return torch.where(touched & trigger, 1.0, (ticks - 1).relu() / self.decay)

    @staticmethod
    def update_context(
        previous, gate, command, force_ratio, speed_ratio, *, alpha=0.25
    ):
        sample = torch.cat(
            (command, force_ratio[:, None], speed_ratio[:, None]), dim=-1
        )
        update = (gate == 0) & (force_ratio > 0)
        return torch.where(
            update[:, None], torch.lerp(previous, sample, alpha), previous
        )

    def forward(self, obs, gate, context=None):
        level = gate[:, None]
        features = (obs, level, context) if self.context else (obs, level)
        return self.base(obs) + level * self.correction(torch.cat(features, dim=-1))


def load_slide_base(policy, path, args):
    state = read_policy_state(path)
    cfg = checkpoint_config(state["config"])
    current = checkpoint_config(vars(args))
    keys = (
        "task",
        "observation",
        "force_integral",
        "residual",
        "normal_speed",
        "recontact_force",
        "fast_recovery",
        "recovery_damping",
        "substeps",
    )
    if (
        cfg.get("recovery_from")
        or cfg["task"] != "slide"
        or any(cfg[k] != current[k] for k in keys)
    ):
        raise ValueError(
            "Expected a compatible sliding checkpoint without a recovery policy"
        )
    return restore_weights(policy, state)


def restore_weights(policy, state):
    """Use the same weights as evaluation, including partial tail averages."""
    if state["averaged"] is not None:
        averaged = torch.optim.swa_utils.AveragedModel(policy)
        averaged.load_state_dict(state["averaged"])
        return averaged.module
    policy.load_state_dict(state["policy"])
    return policy


def save_checkpoint(path, state):
    """Keep the previous checkpoint intact if serialization is interrupted."""
    finite_tensors(state, check_scalars=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(lambda temp, payload: torch.save(payload, temp), path, state)


def checkpoint_config(config):
    # Optional pulse shaping was added after the first version of the snapshots.
    return {
        "pulse_range": None,
        "pulse_steps": None,
        "recovery_weight": 0.0,
        "recovery_from": None,
        "fast_recovery": False,
        "trigger_speed": None,
        "recovery_decay": 16,
        "recovery_feedback": 0.0,
        "recovery_context": False,
        "context_alpha": 0.25,
        "train_substeps": None,
        "refine_last": 0,
        "independent_reseed": False,
        "stats_every": 0,
        "unload_boost": 0.0,
        "tangent_feedback": None,
        "tangent_limit": 2.0,
        **config,
    }


def build_environment(args, *, substeps):
    if args.task == "slide":
        return WallSlide(
            args.observation,
            integral=args.force_integral,
            residual=args.residual,
            recovery_damping=args.recovery_damping,
            normal_speed=args.normal_speed,
            recontact_force=args.recontact_force,
            fast_recovery=getattr(args, "fast_recovery", False),
            unload_boost=getattr(args, "unload_boost", 0.0),
            tangent_feedback=getattr(args, "tangent_feedback", None),
            tangent_limit=getattr(args, "tangent_limit", 2.0),
            substeps=substeps,
        )
    if args.task == "press":
        return WallPress(
            args.observation, integral=args.force_integral, substeps=substeps
        )
    return (PlanarArm if args.task == "arm" else Cart)(args.observation)


def build_policy(args, *, restoring=False):
    env = build_environment(args, substeps=getattr(args, "substeps", 1))
    policy = torch.nn.Sequential(
        torch.nn.Linear(env.input_size, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, env.output_size),
    )
    if args.small_residual_init:
        # Start near the feedback controller while preserving hidden-layer gradients.
        with torch.no_grad():
            policy[-1].weight.mul_(0.1)
            policy[-1].bias.zero_()
    if getattr(args, "recovery_from", None):
        if not restoring:
            policy = load_slide_base(policy, args.recovery_from, args)
        policy = RecoveryPolicy(
            policy,
            getattr(args, "trigger_speed", None),
            getattr(args, "recovery_decay", 16),
            getattr(args, "recovery_feedback", 0.0),
            getattr(args, "recovery_context", False),
            getattr(args, "context_alpha", 0.25),
        )
    return env, policy


def read_policy_state(path):
    """Read evaluation weights from a checkpoint or a portable JSON export."""
    if Path(path).suffix == ".json":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state.get("format") != "grad-advdr-policy":
            raise ValueError("Expected an exported Grad-AdvDR policy")
        state["policy"] = {
            key: torch.tensor(value, dtype=torch.float32)
            for key, value in state["policy"].items()
        }
        state["averaged"] = None
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    finite_tensors(state, check_scalars=True)
    return state


def load_policy(path):
    """Restore a self-contained snapshot without creating the trainer or reading its base."""
    state = read_policy_state(path)
    args = argparse.Namespace(**checkpoint_config(state["config"]))
    if "mode" in state:
        args.training_mode = state["mode"]
    with torch.random.fork_rng(devices=[]):
        env, policy = build_policy(args, restoring=True)
        policy = restore_weights(policy, state)
    return env, policy.eval(), args, state["completed"]


def fit_policy(
    mode, args, *, reseed_generator=None, checkpoint=None, save_every=20, resume=False
):
    """Train once so different test conditions can use exactly the same policy."""
    if checkpoint is not None and checkpoint.exists() and not resume:
        raise FileExistsError(f"Choose a new checkpoint or resume {checkpoint}")
    if save_every < 1 or (resume and checkpoint is None):
        raise ValueError("Expected a positive save interval and a path for resume")
    torch.manual_seed(args.seed)
    eval_env, policy = build_policy(args, restoring=resume)
    train_substeps = getattr(args, "train_substeps", None)
    refine_last = getattr(args, "refine_last", 0)
    if not 0 <= refine_last <= args.updates or (refine_last and train_substeps is None):
        raise ValueError("Expected a valid refinement interval with training substeps")
    env = eval_env
    if train_substeps is not None:
        if args.task not in ("press", "slide"):
            raise ValueError("Training substeps require a contact task")
        env = build_environment(args, substeps=train_substeps)
    optimizer = torch.optim.Adam(
        (p for p in policy.parameters() if p.requires_grad), lr=args.lr
    )
    controller = None
    if getattr(args, "independent_reseed", False) and mode == "adv":
        if reseed_generator is not None:
            raise ValueError(
                "Choose either an explicit reseed generator or independent_reseed"
            )
        reseed_generator = torch.Generator().manual_seed(args.seed + 2)
    if mode != "nominal":
        cfg = AdversarialDRCfg(
            adv_frac=args.adv_frac if mode == "adv" else 0,
            alpha=args.alpha,
            warmup_updates=args.updates // 5,
            interval=args.interval,
            stats_every=getattr(args, "stats_every", 0),
        )
        controller = GradAdvDRController(
            env,
            args.worlds,
            cfg,
            generator=torch.Generator().manual_seed(args.seed),
            reseed_generator=reseed_generator,
        )

    corners = None
    if controller and args.corners:
        corners = env.corner_params(args.worlds - controller.n_adv)

    pulse_rng = (
        torch.Generator().manual_seed(args.seed + 1) if args.train_pulses else None
    )

    def update():
        optimizer.zero_grad(set_to_none=True)
        if corners is not None:
            # Replace only the uniform suffix. Preserve the adversarial gradient path.
            env.set_physics_params(
                {
                    key: torch.cat((env.params[key][: -len(column)], column))
                    for key, column in corners.items()
                }
            )
        if pulse_rng is None:
            pulses = None
            losses = env.losses(policy, args.worlds, args.horizon)
        else:
            pulses = sample_pulses(
                args.worlds,
                args.horizon,
                pulse_rng,
                magnitude=getattr(args, "pulse_range", None),
                steps=getattr(args, "pulse_steps", None),
            )
            losses = env.losses(
                policy,
                args.worlds,
                args.horizon,
                pulses=pulses,
                clean_tail_weight=args.clean_tail_weight,
                recovery_weight=getattr(args, "recovery_weight", 0.0),
            )
        if pulses is None or args.pulse_weight is None:
            loss = aggregate_loss(losses, rms=args.rms)
        else:
            loss = grouped_loss(
                losses, pulses.any(dim=0), rms=args.rms, pulse_weight=args.pulse_weight
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        return {"loss": loss.item()}

    averaged = None
    completed = 0
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            state["version"] != 1
            or state["mode"] != mode
            or checkpoint_config(state["config"]) != checkpoint_config(vars(args))
        ):
            raise ValueError("Checkpoint training mode or configuration differs")
        completed = state["completed"]
        if type(completed) is not int or not 0 <= completed <= args.updates:
            raise ValueError("Invalid completed update count")
        finite_tensors(state, check_scalars=True)
        validate_adam_checkpoint(optimizer, state["optimizer"])
        if any(
            slot["step"].item() != completed
            for slot in state["optimizer"]["state"].values()
        ):
            raise ValueError("Inconsistent optimizer step count")
        policy.load_state_dict(state["policy"])
        optimizer.load_state_dict(state["optimizer"])
        if controller is not None:
            controller.load_state_dict(state["controller"])
            if controller.updates != completed:
                raise ValueError("Inconsistent controller update count")
        if pulse_rng is not None:
            pulse_rng.set_state(state["pulse_rng"])
        if state["averaged"] is not None:
            averaged = torch.optim.swa_utils.AveragedModel(policy)
            averaged.load_state_dict(state["averaged"])
        count = max(0, completed - (args.updates - args.average_last))
        if count != (int(averaged.n_averaged) if averaged is not None else 0):
            raise ValueError("Inconsistent policy averaging count")

    for index in range(completed, args.updates):
        # Use the absolute update index so resumes inside the fine phase are exact.
        if refine_last and index >= args.updates - refine_last:
            env.substeps = eval_env.substeps
        metrics = controller.run_update(update) if controller else update()
        if "adv_corner_frac" in metrics:
            print(json.dumps({"update": index + 1, **metrics}), file=sys.stderr)
        if args.average_last and index >= args.updates - args.average_last:
            if averaged is None:
                averaged = torch.optim.swa_utils.AveragedModel(policy)
            averaged.update_parameters(policy)
        completed = index + 1
        if checkpoint is not None and (
            completed % save_every == 0 or completed == args.updates
        ):
            save_checkpoint(
                checkpoint,
                {
                    "version": 1,
                    "mode": mode,
                    "config": vars(args),
                    "completed": completed,
                    "policy": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "controller": controller.state_dict()
                    if controller is not None
                    else None,
                    "pulse_rng": pulse_rng.get_state()
                    if pulse_rng is not None
                    else None,
                    "averaged": averaged.state_dict() if averaged is not None else None,
                },
            )
            print(
                f"Saved {checkpoint} at {completed}/{args.updates}, loss={metrics['loss']:.6f}",
                file=sys.stderr,
            )
    if averaged is not None:
        policy = averaged.module
    return eval_env, policy, controller.steps if controller is not None else 0


def train(mode, args, **options):
    env, policy, steps = fit_policy(mode, args, **options)
    return {
        **evaluate(env, policy, args.horizon, eval_pulse=args.eval_pulse),
        "adv_steps": steps,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", choices=("cart", "arm", "press", "slide"), default="cart"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--stats-every",
        type=int,
        default=0,
        help="Emit physics statistics to stderr every N adversarial opportunities (0 disables).",
    )
    parser.add_argument(
        "--independent-reseed",
        action="store_true",
        help="Keep uniform draws aligned by reseeding adversarial worlds on seed + 2.",
    )
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--adv-frac", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--interval", type=int, default=2)
    parser.add_argument(
        "--rms",
        action="store_true",
        help="Use root mean square loss across worlds for every method.",
    )
    parser.add_argument(
        "--corners",
        action="store_true",
        help="Reserve uniform slots for the parameter corners in both randomized methods.",
    )
    parser.add_argument(
        "--observation",
        choices=("error", "delta", "history"),
        default="error",
        help="Use base feedback, add previous velocity change, or also add previous normalized action.",
    )
    parser.add_argument(
        "--force-integral",
        action="store_true",
        help="Include the bounded force error integral during wall contact.",
    )
    parser.add_argument(
        "--residual",
        action="store_true",
        help="Learn corrections to velocity and force feedback for sliding.",
    )
    parser.add_argument(
        "--train-pulses",
        action="store_true",
        help="Randomly disturb sliding rollouts with one-step outward forces.",
    )
    parser.add_argument(
        "--eval-pulse",
        type=float,
        default=0,
        help="Also test a midpoint outward force (N) on the sliding grid.",
    )
    parser.add_argument(
        "--recovery-damping",
        type=float,
        default=0.0,
        help="Additional damping in N s/m when separating faster than 0.05 m/s.",
    )
    parser.add_argument(
        "--normal-speed",
        action="store_true",
        help="Include the signed tip velocity toward the wall in sliding observations.",
    )
    parser.add_argument(
        "--pulse-weight",
        type=float,
        help="Reduce pulsed and clean training losses separately and assign this fraction to pulsed worlds.",
    )
    parser.add_argument(
        "--clean-tail-weight",
        type=float,
        default=0.0,
        help="Extra force and speed tracking weight in the second half of clean sliding rollouts.",
    )
    parser.add_argument(
        "--average-last",
        type=int,
        default=0,
        help="Evaluate the mean policy weights over the last N optimizer updates.",
    )
    parser.add_argument(
        "--small-residual-init",
        action="store_true",
        help="Start with 0.1 times the output weights and zero output bias.",
    )
    parser.add_argument(
        "--recontact-force",
        type=float,
        default=0.0,
        help="Maximum additional normal force command (N) after losing contact.",
    )
    parser.add_argument(
        "--refine-last",
        type=int,
        default=0,
        help="Switch back to evaluation substeps during the last N training updates.",
    )
    parser.add_argument(
        "--train-substeps",
        type=int,
        help="Override contact integration steps during training only. Evaluation uses --substeps.",
    )
    parser.add_argument(
        "--substeps",
        type=int,
        default=1,
        help="Physics steps per 20 ms control interval for press and slide.",
    )
    parser.add_argument("--lr", type=float, default=0.015, help="Adam learning rate.")
    parser.add_argument(
        "--mode", choices=("all", "nominal", "uniform", "adv"), default="all"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Save a single training mode to this file."
    )
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the checkpoint using the same training options.",
    )
    parser.add_argument(
        "--recovery-context",
        action="store_true",
        help="Remember pre-trigger contact and motor effort for the recovery policy.",
    )
    parser.add_argument(
        "--context-alpha",
        type=float,
        default=0.25,
        help="Weight of each new contact sample. Use 0 for zero inputs or 1 for the latest sample.",
    )
    parser.add_argument(
        "--recovery-feedback",
        type=float,
        default=0.0,
        help="Scale additional force and speed feedback during contact recovery.",
    )
    parser.add_argument(
        "--recovery-decay",
        type=int,
        default=16,
        help="Control ticks to fade the correction after the last trigger.",
    )
    parser.add_argument(
        "--trigger-speed",
        type=float,
        help="Also activate recovery after touch at this outward normal speed (m/s).",
    )
    parser.add_argument(
        "--recovery-from",
        metavar="PATH",
        help="Freeze a slide checkpoint or JSON export and train a recovery correction.",
    )
    add_tangent_feedback(parser)
    parser.add_argument(
        "--unload-boost",
        type=float,
        default=0.0,
        help="Additional normal correction limit in newtons during rapid unloading.",
    )
    parser.add_argument(
        "--fast-recovery",
        action="store_true",
        help="Update the normal correction at physics frequency using measured unloading speed.",
    )
    add_pulse_ranges(parser)
    args = parser.parse_args()
    if args.pulse_range is not None or args.pulse_steps is not None:
        if not args.train_pulses:
            parser.error("Training pulse ranges require --train-pulses")
        try:
            pulse_ranges(args.horizon, args.pulse_range, args.pulse_steps)
        except ValueError as exc:
            parser.error(str(exc))
    if (
        not math.isfinite(args.recovery_weight)
        or args.recovery_weight < 0
        or (args.recovery_weight and not args.train_pulses)
    ):
        parser.error(
            "--recovery-weight requires --train-pulses and a finite nonnegative weight"
        )
    if args.stats_every < 0:
        parser.error("--stats-every must be nonnegative")
    if args.context_alpha != 0.25 and not args.recovery_context:
        parser.error("--context-alpha requires --recovery-context")
    if args.recovery_context and not args.recovery_from:
        parser.error("--recovery-context requires --recovery-from")
    if (
        not math.isfinite(args.recovery_feedback)
        or args.recovery_feedback < 0
        or (args.recovery_feedback and not args.recovery_from)
    ):
        parser.error(
            "--recovery-feedback requires a nonnegative finite scale and --recovery-from"
        )
    if args.recovery_decay < 1 or (
        args.recovery_decay != 16 and not args.recovery_from
    ):
        parser.error("--recovery-decay requires a positive count and --recovery-from")
    if args.trigger_speed is not None and (
        not args.recovery_from
        or not args.normal_speed
        or not math.isfinite(args.trigger_speed)
        or args.trigger_speed <= 0
    ):
        parser.error(
            "--trigger-speed requires a positive finite speed, --normal-speed and --recovery-from"
        )
    if args.recovery_from is not None:
        if not args.train_pulses or not args.residual or args.mode == "all":
            parser.error(
                "--recovery-from requires --residual, --train-pulses and a single --mode"
            )
        if not args.resume and not Path(args.recovery_from).is_file():
            parser.error("--recovery-from must refer to a saved baseline policy")
    if (
        not math.isfinite(args.unload_boost)
        or args.unload_boost < 0
        or (args.unload_boost and not args.fast_recovery)
    ):
        parser.error(
            "--unload-boost requires --fast-recovery and a nonnegative finite force"
        )
    if not math.isfinite(args.tangent_limit) or args.tangent_limit <= 0:
        parser.error("--tangent-limit must be finite and positive")
    if args.tangent_feedback is not None:
        try:
            validate_tangent_feedback(args.tangent_feedback, args.fast_recovery)
        except ValueError as error:
            parser.error(str(error))
    if args.fast_recovery and (not args.recontact_force or args.substeps < 2):
        parser.error(
            "--fast-recovery requires --recontact-force and at least two substeps"
        )
    mode = args.mode
    options = dict(
        checkpoint=args.checkpoint, save_every=args.save_every, resume=args.resume
    )
    if args.checkpoint is not None and (mode == "all" or args.save_every < 1):
        parser.error("--checkpoint requires a single --mode and positive --save-every")
    if args.resume and (args.checkpoint is None or not args.checkpoint.is_file()):
        parser.error("--resume requires an existing --checkpoint")
    if args.checkpoint is not None and args.checkpoint.exists() and not args.resume:
        parser.error("Choose a new --checkpoint or use --resume")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite and positive")
    del args.mode, args.checkpoint, args.save_every, args.resume
    if not 0 <= args.refine_last <= args.updates or (
        args.refine_last and args.train_substeps is None
    ):
        parser.error(
            "--refine-last requires --train-substeps and a count between 0 and --updates"
        )
    if args.train_substeps is not None and (
        args.task not in ("press", "slide")
        or args.train_substeps < (2 if args.fast_recovery else 1)
    ):
        parser.error(
            "--train-substeps requires a contact task and a positive count (at least two with fast recovery)"
        )
    if args.substeps < 1 or (
        args.substeps != 1 and args.task not in ("press", "slide")
    ):
        parser.error("--substeps requires a positive count and a contact task")
    if (
        not math.isfinite(args.recontact_force)
        or args.recontact_force < 0
        or (args.recontact_force and not args.residual)
    ):
        parser.error(
            "--recontact-force requires --residual and a finite nonnegative force"
        )
    if args.small_residual_init and not args.residual:
        parser.error("--small-residual-init requires --residual")
    if not 0 <= args.average_last <= args.updates:
        parser.error("--average-last must be between zero and the number of updates")
    if (
        not math.isfinite(args.clean_tail_weight)
        or args.clean_tail_weight < 0
        or (args.clean_tail_weight and not args.train_pulses)
    ):
        parser.error(
            "--clean-tail-weight requires --train-pulses and a finite nonnegative weight"
        )
    if args.normal_speed and args.task != "slide":
        parser.error("--normal-speed requires --task slide")
    if args.pulse_weight is not None and (
        not args.train_pulses or not 0 < args.pulse_weight < 1
    ):
        parser.error(
            "--pulse-weight requires --train-pulses and a weight strictly between 0 and 1"
        )
    if (
        not math.isfinite(args.recovery_damping)
        or args.recovery_damping < 0
        or (args.recovery_damping and not args.residual)
    ):
        parser.error(
            "--recovery-damping requires --residual and a finite nonnegative gain"
        )
    if not math.isfinite(args.eval_pulse) or args.eval_pulse < 0:
        parser.error("--eval-pulse must be finite and nonnegative")
    if (args.train_pulses or args.eval_pulse) and (
        args.task != "slide" or args.horizon < 6
    ):
        parser.error("Pulse experiments require --task slide and --horizon >= 6")
    if args.residual and args.task != "slide":
        parser.error("--residual requires --task slide")
    if args.force_integral and args.task not in ("press", "slide"):
        parser.error("--force-integral requires --task press or slide")
    if min(args.worlds, args.updates, args.horizon) < 1:
        parser.error("worlds, updates and horizon must be positive")
    torch.set_num_threads(1)
    modes = ("nominal", "uniform", "adv") if mode == "all" else (mode,)
    print(
        json.dumps(
            {
                "config": vars(args),
                **{name: train(name, args, **options) for name in modes},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
