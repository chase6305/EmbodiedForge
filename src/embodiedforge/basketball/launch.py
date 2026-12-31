"""A PyTorch path through the physical launch and the free-flight reward."""

import torch
from torch.autograd.function import once_differentiable

from .scene import DT, GRAVITY, RIM_HEIGHT


class _Launch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, simulator, states, commands, with_acceleration):
        if (
            states.ndim != 2
            or commands.ndim != 3
            or not len(states)
            or len(states) != len(commands)
            or any(
                t.device.type != "cpu" or t.dtype != torch.float64
                for t in (states, commands)
            )
        ):
            raise ValueError(
                "Launch requires a CPU float64 batch of initial states and trajectories"
            )
        ctx.simulator = simulator
        ctx.trace = simulator.forward_batch(
            states.detach().numpy(), commands.detach().numpy()
        )
        path = torch.from_numpy(ctx.trace.states)
        if with_acceleration:
            ctx.set_materialize_grads(False)
            return path, torch.from_numpy(ctx.trace.steps[:, :, -simulator.model.nv :])
        return path

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient, acceleration_gradient=None):
        if gradient is None:
            gradient = torch.zeros_like(torch.from_numpy(ctx.trace.states))
        direct = (
            None
            if acceleration_gradient is None
            else acceleration_gradient.detach().numpy()
        )
        dx, du = ctx.simulator.backward_batch(
            ctx.trace, gradient.detach().numpy(), direct
        )
        return None, torch.from_numpy(dx), torch.from_numpy(du), None


def launch(simulator, states, commands):
    """Return B × (T+1) × 84 states. Each row is qpos followed by qvel."""
    return _Launch.apply(simulator, states, commands, False)


def launch_with_acceleration(simulator, states, commands):
    """Also expose differentiable qacc at each step, before implicit damping."""
    return _Launch.apply(simulator, states, commands, True)


def release_state(states):
    """Reject training paths that still carry contact load at the endpoint."""
    from .adjoint import UnsupportedContact

    if states.shape[1] < 3:
        raise ValueError("Expected two gravity steps at the end of the launch")
    dv = states.detach()[:, -3:, -6:-3].diff(dim=1)
    gravity_step = dv.new_tensor([0.0, 0.0, -GRAVITY * DT])
    if not (dv - gravity_step).abs().max() <= 1e-7:
        raise UnsupportedContact("Ball has not separated at the end of the launch")
    return states[:, -1]


def crossing(state):
    """Predict a descending intersection from a detached ball in free flight.

    Symplectic Euler under constant gravity is a parabola at the sample
    instants, with an effective vertical velocity shifted by half a step.
    Final scores come from the physical hoop in an independent rollout.
    """
    position = state[:, 36:39]
    velocity = state[:, -6:-3]
    vz = velocity[:, 2] - 0.5 * GRAVITY * DT
    apex = position[:, 2] + vz.clamp_min(0).square() / (2 * GRAVITY)
    time = vz / GRAVITY + (2 * (apex - RIM_HEIGHT).clamp_min(1e-8) / GRAVITY).sqrt()
    return position[:, :2] + velocity[:, :2] * time[:, None], apex


class _Separation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, simulator, q):
        gap, derivative = simulator.clearance(
            q.detach().reshape(-1, q.shape[-1]).numpy().T
        )
        jac = torch.from_numpy(derivative.full().T).reshape_as(q)
        ctx.save_for_backward(jac)
        return torch.from_numpy(gap.full()).reshape(q.shape[:-1])

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        (jac,) = ctx.saved_tensors
        return None, gradient.unsqueeze(-1) * jac


def separation(simulator, states):
    """Signed distance to unintended torso, wrist and head contacts, in metres."""
    return _Separation.apply(simulator, states[:, :, : simulator.model.nq])


def backspin(state, target):
    """Convert free-joint body angular rates to backspin along the shot."""
    omega = state[:, -3:]
    quat = state[:, 39:43]
    vector = quat[:, 1:]
    twice = 2 * torch.linalg.cross(vector, omega)
    world = omega + quat[:, :1] * twice + torch.linalg.cross(vector, twice)
    direction = torch.nn.functional.normalize(target, dim=1)
    return world[:, 0] * direction[:, 1] - world[:, 1] * direction[:, 0]
