"""Native MJX-JAX CPU stepping and reverse mode on the planar MuJoCo model."""

from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from .physics import NumpyPhysics, planar_model


@contextmanager
def _cpu_double():
    import jax
    from jax.experimental import enable_x64

    # Keep device selection and precision local to this adapter.
    with jax.default_device(jax.devices("cpu")[0]), enable_x64():
        yield


@lru_cache(maxsize=4)
def _kernels(scene, config):
    import jax
    import jax.numpy as jnp
    import mujoco
    from mujoco import mjx

    native = planar_model(mujoco, scene, config)
    # One freely translating particle per world, no collision pairs.
    native.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    device = jax.devices("cpu")[0]
    model = mjx.put_model(native, device=device, impl="jax")
    initial = mjx.make_data(model, device=device)
    n = config.physics_hz // config.control_hz

    def integrate(x, u):
        state = initial.replace(qpos=x[:2], qvel=x[2:], ctrl=u)
        end = jax.lax.fori_loop(0, n, lambda _, d: mjx.step(model, d), state)
        return jnp.concatenate((end.qpos, end.qvel))

    def advance(state, control, active):
        result = jax.vmap(integrate)(state, control)
        return jnp.where(active[:, None], result, state)

    def reverse(state, control, active, gradient):
        # Rematerialize from this interval's inputs, avoiding an MJX Data
        # object per substep on the PyTorch tape.
        _, pullback = jax.vjp(advance, state, control, active)
        return pullback(gradient)[:2]

    return jax.jit(advance), jax.jit(reverse)


class _Trace:
    def __init__(self, reverse):
        self.reverse = reverse

    def backward(self, gradient):
        with _cpu_double():
            dx, du = self.reverse(*self.inputs, gradient)
            return np.array(dx), np.array(du)


class MjxPhysics(NumpyPhysics):
    """Host-facing snapshots, with differentiable vmapped MJX steps."""

    def build(self, scene, config):
        super().build(scene, config)
        self.interval = (1 / config.control_hz, config.physics_hz // config.control_hz)
        self._trace = None
        try:
            with _cpu_double():
                self._forward, self._reverse = _kernels(scene, config)
        except ImportError as exc:
            raise ImportError("Install embodiedforge[mjx] to use MJX-JAX") from exc

    @contextmanager
    def track(self):
        if self._trace is not None:
            raise RuntimeError("An MJX transition is already active")
        self._trace = _Trace(self._reverse)
        try:
            yield self._trace
        finally:
            self._trace = None

    def step(self, dt, substeps, active):
        if (dt, substeps) != self.interval:
            raise ValueError("MJX timestep must match the compiled model")
        state = np.column_stack((self.position, self.velocity))
        if self._trace is not None:
            self._trace.inputs = (state, self.control.copy(), active.copy())
        with _cpu_double():
            result = np.asarray(self._forward(state, self.control, active))
        self.position[:] = result[:, :2]
        self.velocity[:] = result[:, 2:]
        self.time[active] += dt
        self.version[active] += 1

    def close(self):
        self._trace = self._forward = self._reverse = None
