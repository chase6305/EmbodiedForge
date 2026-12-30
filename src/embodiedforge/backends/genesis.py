"""Optional Genesis World rigid-body steps on CPU, including native reverse mode."""

import threading
import weakref
from contextlib import contextmanager

import numpy as np

from .physics import NumpyPhysics

_LOCK = threading.RLock()


class _World:
    """A free rigid body, with no external force except the applied XY control.

    Genesis invalidates its autograd graph at scene reset. Each reverse call
    therefore rematerializes one interval from its own saved inputs. The
    portable environment keeps its state in separate host arrays.
    """

    def __init__(self, count, mass, dt, substeps):
        import torch

        try:
            import genesis as gs
        except ImportError as exc:
            raise ImportError("Install embodiedforge[genesis] on Python 3.12+") from exc
        with _LOCK:
            if not gs._initialized:
                gs.init(backend=gs.cpu, precision="64", logging_level="error")
            if gs.device.type != "cpu" or gs.tc_float != torch.float64:
                raise RuntimeError("Genesis needs a CPU process with precision='64'")
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(
                    dt=dt,
                    substeps=substeps,
                    gravity=(0.0, 0.0, 0.0),
                    requires_grad=True,
                ),
                rigid_options=gs.options.RigidOptions(
                    enable_collision=False,
                    enable_joint_limit=False,
                    disable_constraint=True,
                ),
                show_viewer=False,
                show_FPS=False,
            )
            # An outstanding trace can outlive the host environment. Release
            # this scene on last use, leaving unrelated Genesis scenes intact.
            weakref.finalize(self, self.scene.destroy)
            self.body = self.scene.add_entity(
                gs.morphs.Box(size=(1.0, 1.0, 1.0), visualization=False),
                material=gs.materials.Rigid(rho=mass),
            )
            self.scene.build(n_envs=count)
            self.xy = torch.tensor([0, 1], dtype=torch.int64, device="cpu")

    def integrate(self, state, force, active):
        import torch

        self.scene.reset()
        self.body.set_dofs_position(state[:, :2].contiguous(), self.xy)
        self.body.set_dofs_velocity(state[:, 2:].contiguous(), self.xy)
        self.body.control_dofs_force(force, self.xy)
        self.scene.step(update_visualizer=False)
        q = self.body.get_dofs_position(self.xy)
        v = self.body.get_dofs_velocity(self.xy)
        return torch.where(
            torch.from_numpy(active[:, None]), torch.cat((q, v), 1), state
        )


class _Trace:
    def __init__(self, world):
        self.world = world

    def backward(self, gradient):
        import torch

        state, force, active = self.inputs
        with _LOCK, torch.enable_grad():
            x = torch.from_numpy(state.copy()).requires_grad_()
            u = torch.from_numpy(force.copy()).requires_grad_()
            out = self.world.integrate(x, u, active)
            dx, du = torch.autograd.grad(out, (x, u), torch.from_numpy(gradient.copy()))
            return dx.numpy().copy(), du.numpy().copy()


class GenesisPhysics(NumpyPhysics):
    """Use the same rigid-body solver for environment steps and gradient replay."""

    def build(self, scene, config):
        super().build(scene, config)
        self._trace = None
        self.interval = (1 / config.control_hz, config.physics_hz // config.control_hz)
        self._world = _World(config.num_envs, scene.mass, *self.interval)

    @contextmanager
    def track(self):
        if self._trace is not None:
            raise RuntimeError("A Genesis transition is already active")
        self._trace = _Trace(self._world)
        try:
            yield self._trace
        finally:
            self._trace = None

    def step(self, dt, substeps, active):
        import torch

        if (dt, substeps) != self.interval:
            raise ValueError("Genesis timestep must match the compiled model")
        state = np.column_stack((self.position, self.velocity))
        if self._trace is not None:
            self._trace.inputs = (state, self.control.copy(), active.copy())
        with _LOCK, torch.no_grad():
            result = self._world.integrate(
                torch.from_numpy(state), torch.from_numpy(self.control), active
            ).numpy()
            self.position[:] = result[:, :2]
            self.velocity[:] = result[:, 2:]
        self.time[active] += dt
        self.version[active] += 1

    def close(self):
        self._trace = self._world = None
