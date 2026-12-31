"""Native PyTorch integration for the planar scene, with CPU snapshot support."""

from contextlib import contextmanager
from dataclasses import dataclass

import torch

from .physics import NumpyPhysics


def integrate(state, force, active, dt, substeps, mass):
    """Pure batched transition. All continuous inputs may carry gradients."""
    position, velocity = state.chunk(2, dim=-1)
    h = dt / substeps
    delta = force * h / mass
    for _ in range(substeps):
        velocity = velocity + delta
        position = position + h * velocity
    return torch.where(active[:, None], torch.cat((position, velocity), dim=-1), state)


@dataclass
class TensorTransition:
    state: torch.Tensor
    force: torch.Tensor
    result: torch.Tensor | None = None


class TorchPhysics(NumpyPhysics):
    """Use the same integrator for tensor training and ordinary snapshot calls."""

    transition = None

    @contextmanager
    def track(self, state, force):
        """Preserve live tensors across VectorEnv's host control boundary."""
        if self.transition is not None:
            raise RuntimeError("A tensor transition is already active")
        self.transition = TensorTransition(state, force)
        try:
            yield self.transition
        finally:
            self.transition = None

    def step(self, dt, substeps, active):
        if self.transition is None:
            state = torch.cat(
                (torch.from_numpy(self.position), torch.from_numpy(self.velocity)),
                dim=1,
            )
            force = torch.from_numpy(self.control)
        else:
            state, force = self.transition.state, self.transition.force
        result = integrate(
            state, force, torch.from_numpy(active), dt, substeps, self.scene.mass
        )
        if self.transition is not None:
            self.transition.result = result
        values = result.detach().numpy()
        self.position[:] = values[:, :2]
        self.velocity[:] = values[:, 2:]
        self.time[active] += dt
        self.version[active] += 1
