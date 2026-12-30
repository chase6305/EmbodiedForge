"""Differentiable CPU rollouts for the built-in, contact-free point mass."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .backends import physics_gradient
from .backends.genesis import GenesisPhysics
from .backends.mjx import MjxPhysics
from .backends.newton import NewtonPhysics
from .backends.torch_physics import TorchPhysics
from .core import Config
from .env import VectorEnv
from .tasks import planar_reward


class _EngineStep(torch.autograd.Function):
    """Pass PyTorch cotangents to an engine-native reverse-mode trace."""

    @staticmethod
    def forward(ctx, state, force, trace, measured):
        ctx.trace = trace
        return measured

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        state, force = ctx.trace.backward(grad.detach().numpy())
        return torch.from_numpy(state), torch.from_numpy(force), None, None


class _PlanarStep(torch.autograd.Function):
    """Adjoint of n semi-implicit Euler substeps with constant force.

    v' = v + dt F/m, x' = x + dt v + dt² (n+1)/(2n) F/m.
    Forward values come from the selected engine, including its rounding.
    """

    @staticmethod
    def forward(ctx, state, force, active, measured, dt, n, mass):
        ctx.save_for_backward(active)
        ctx.dt = dt
        ctx.dv = dt / mass
        ctx.dx = dt * ctx.dv * (n + 1) / (2 * n)
        return measured

    @staticmethod
    def backward(ctx, grad):
        (active,) = ctx.saved_tensors
        x, v = grad.chunk(2, dim=1)
        state = torch.cat((x, v + active * (ctx.dt * x)), dim=1)
        force = active * (ctx.dx * x + ctx.dv * v)
        return state, force, None, None, None, None, None


@dataclass(frozen=True)
class TensorStep:
    observation: Tensor
    reward: Tensor
    terminated: Tensor
    truncated: Tensor
    success: Tensor


class DifferentiableEnv:
    """Tensor view of VectorEnv. Reset cuts only the selected rows' history."""

    def __init__(self, config: Config):
        if not physics_gradient(config):
            raise ValueError(
                "Analytic gradients require a supported planar task and backend"
            )
        self.env = VectorEnv(config)
        self.state = self._read_state()

    def _read_state(self):
        snapshot = self.env.physics.snapshot()
        return torch.from_numpy(
            np.concatenate((snapshot.position, snapshot.velocity), axis=1)
        )

    def observe(self):
        if self.env.config.task == "hold":
            return self.state.clone()
        delta = torch.tensor(self.env.task.target) - self.state[:, :2]
        return torch.cat((self.state, delta), dim=1)

    def reset(self, ids=None, *, seed=None):
        self.env.reset(ids, seed=seed)
        fresh = self._read_state()
        if ids is None:
            self.state = fresh
            return self.observe()
        rows = torch.tensor(np.asarray(ids, dtype=np.int64))
        self.state = self.state.index_copy(0, rows, fresh[rows])
        return self.observe()[rows]

    def detach(self):
        """Start a fresh gradient window without changing the physical state."""
        self.state = self.state.detach()

    def step(self, actions: Tensor) -> TensorStep:
        if actions.device.type != "cpu" or not actions.is_floating_point():
            raise ValueError("Expected floating point CPU actions")
        force = actions.double()
        host = force.detach().numpy()
        spec = self.env.task.spec
        force = force.clamp(spec.action_low, spec.action_high)
        previous = self.state
        cfg = self.env.config
        if isinstance(self.env.physics, TorchPhysics):
            with self.env.physics.track(previous, force) as transition:
                result = self.env.step(host)
            self.state = transition.result
        elif isinstance(self.env.physics, (NewtonPhysics, MjxPhysics, GenesisPhysics)):
            if torch.is_grad_enabled() and (
                previous.requires_grad or force.requires_grad
            ):
                with self.env.physics.track() as trace:
                    result = self.env.step(host)
                self.state = _EngineStep.apply(
                    previous, force, trace, self._read_state()
                )
            else:
                result = self.env.step(host)
                self.state = self._read_state()
        else:
            result = self.env.step(host)
            self.state = _PlanarStep.apply(
                previous,
                force,
                torch.from_numpy(result.info["active"])[:, None],
                self._read_state(),
                1 / cfg.control_hz,
                cfg.physics_hz // cfg.control_hz,
                self.env.task.scene.mass,
            )
        active = torch.from_numpy(result.info["active"])
        reward, _, _ = planar_reward(
            self.state[:, :2],
            self.state[:, 2:],
            previous[:, :2],
            torch.tensor(self.env.task.target),
            force,
            torch.linalg.vector_norm,
        )
        return TensorStep(
            self.observe(),
            torch.where(active, reward, 0.0),
            torch.from_numpy(result.terminated),
            torch.from_numpy(result.truncated),
            torch.from_numpy(result.info["success"]),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.env.__exit__(*exc)
