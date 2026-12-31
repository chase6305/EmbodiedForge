"""Signed torso-to-arm capsule gaps and their forward sensitivities."""

import casadi as ca
import mujoco as mj
import numpy as np

from .adjoint import _links, _rotation
from .scene import ARM_CAPSULES, SIDES


def _capsule(model, origin, frames, name):
    geom = model.geom(name)
    if model.geom_type[geom.id] != mj.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError(f"Expected a capsule for {name}")
    link = model.geom_bodyid[geom.id]
    center = origin[link] + frames[link] @ ca.DM(geom.pos)
    axis = frames[link] @ _rotation(ca.DM(geom.quat))[:, 2]
    radius, half, _ = geom.size
    return center, axis, half, radius


def _capsule_gap(a, b):
    """Signed gap between two finite capsules on the current closest pair."""
    p, u, ha, ra = a
    q, v, hb, rb = b
    uv, up, vp = ca.dot(u, v), ca.dot(u, p - q), ca.dot(v, p - q)

    def project(t, half):
        return ca.fmin(half, ca.fmax(-half, t))

    # Start at the closest points on the infinite lines. If a projection
    # hits an end cap, also reproject the other point onto its segment.
    s = project((uv * vp - up) / ca.fmax(1 - uv**2, 1e-14), ha)
    t = project(vp + s * uv, hb)
    s = project(t * uv - up, ha)
    return ca.norm_2(p + s * u - q - t * v) - ra - rb


def torso_distances(model, origin, frames, names=ARM_CAPSULES):
    """Use the same centreline projection for PyTorch and forward-mode fits."""
    torso = _capsule(model, origin, frames, "torso_collision")
    return ca.vertcat(
        *(_capsule_gap(torso, _capsule(model, origin, frames, name)) for name in names)
    )


class ArmClearance:
    """Signed clearances from both upper arms to the torso, in metres.

    These kinematic measurements remain differentiable before first contact.
    They give an optimizer a way to stay in the supported contact regime.
    They never change the native forward model or ignore actual contacts.
    """

    names = tuple(f"{side}_shoulder_yaw_collision" for side in SIDES)

    def __init__(self, model):
        self.nq = model.nq
        q = ca.SX.sym("q", self.nq)
        zeros = ca.DM.zeros(model.nv)
        origin, frames, *_ = _links(model, q, zeros, zeros)
        gap = torso_distances(model, origin, frames, self.names)
        self._evaluate = ca.Function(
            "clearance", [q], [gap, ca.densify(ca.jacobian(gap, q))], {"cse": True}
        )

    def __call__(self, states, directions=None):
        if states.ndim != 2 or states.shape[1] < self.nq or not len(states):
            raise ValueError("Expected a nonempty series of G1 poses")
        gap, rows = self._evaluate(states[:, : self.nq].T)
        distance = gap.full().T
        if not np.isfinite(distance).all():
            raise ArithmeticError("Non-finite upper-arm clearance")
        if directions is None:
            return distance
        if directions.ndim != 3 or directions.shape[:2] != states.shape:
            raise ValueError("Expected directions for each element of the pose series")
        jac = (
            rows.full()
            .reshape(len(self.names), len(states), self.nq)
            .transpose(1, 0, 2)
        )
        return distance, jac @ directions[:, : self.nq]
