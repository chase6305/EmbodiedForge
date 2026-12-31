"""Native simulations shared by lift and launch calibration."""

from itertools import product

import mujoco as mj
import numpy as np
from mujoco import rollout

from .motion import DECISION, reference
from .scene import ArmDynamics


def _native(model, starts, commands):
    initial = np.column_stack((np.zeros(len(starts)), starts))
    if commands.ndim == 2:
        commands = np.tile(commands, (len(starts), 1, 1))
    return rollout.rollout(model, mj.MjData(model), initial, commands)[0][:, :, 1:]


def _drive_settings():
    # Actuated derivative feedback is differentiable in this launch model.
    # Truly passive damping is held out and replayed in native MuJoCo.
    for scale in (0.96, 1.04):
        yield ArmDynamics(kp_scale=scale)
    for scale in (0.96, 1.04):
        yield ArmDynamics(kv_scale=scale)
    for extra in (0.012, 0.024):
        yield ArmDynamics(kv_add=extra)
    for kp, kv in product((0.976, 1.024), repeat=2):
        yield ArmDynamics(kp_scale=kp, kv_scale=kv)


def _ready(model, offsets, delay):
    q, u = reference(model)
    states = np.tile(np.r_[q, np.zeros(model.nv)], (len(offsets), 1))
    states[:, 36:39] += offsets
    delayed = np.pad(u[:DECISION], ((delay, 0), (0, 0)), mode="edge")
    return _native(model, states, delayed)
