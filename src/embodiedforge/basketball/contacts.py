"""Differentiate normal load, gap and palm orientation during the launch."""

from dataclasses import dataclass

import casadi as ca
import torch
from torch.autograd.function import once_differentiable

from .adjoint import _contacts, _links
from .arm_clearance import torso_distances
from .hand_geometry import HOUSING, REGIONS, TIPS, contact_name, region_loads
from .scene import MULTI_FINGER, PADS, SIDES, SOLES, shot_form


class _Measurements(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, functions):
        evaluate, ctx.pullback = functions
        ctx.save_for_backward(values)
        x = values.detach().flatten(0, 1).numpy().T
        table = torch.from_numpy(evaluate(x).full().T)
        return table.reshape(*values.shape[:2], 2, -1)

    @staticmethod
    @once_differentiable
    def backward(ctx, seed):
        (values,) = ctx.saved_tensors
        x = values.detach().flatten(0, 1).numpy().T
        cotangent = seed.detach().flatten(0, 1).flatten(1).numpy().T
        derivative = ctx.pullback(x, cotangent).full()
        return torch.from_numpy(derivative.T).reshape_as(values), None


def _functions(x, y):
    seed = ca.SX.sym("seed", y.numel())
    pull = ca.densify(ca.jtimes(y, x, seed, True))
    return (
        ca.Function("measure", [x], [y], {"cse": True}),
        ca.Function("pull", [x, seed], [pull], {"cse": True}),
    )


class ArmPoses:
    """Elbow, wrist, pad, palm normal and optionally the rigid finger axis."""

    def __init__(self, model, *, finger_axis=False):
        q = ca.SX.sym("q", model.nq)
        zeros = ca.DM.zeros(model.nv)
        origin, frames, *_ = _links(model, q, zeros, zeros)
        values = []
        for side, pad, sign in zip(SIDES, PADS, (-1.0, 1.0), strict=True):
            tip = model.geom(pad).id
            link = model.geom_bodyid[tip]
            elbow = origin[model.body(f"{side}_elbow_link").id]
            wrist = origin[link]
            finger = wrist + frames[link] @ ca.DM(model.geom_pos[tip])
            values.extend((elbow, wrist, finger, sign * frames[link][:, 1]))
            if finger_axis:
                values.append(frames[link][:, 0])
        self._functions = _functions(q, ca.vertcat(*values))
        self._gaps = _functions(q, torso_distances(model, origin, frames))
        self._nq = model.nq

    def __call__(self, states):
        return _Measurements.apply(states[:, :, : self._nq], self._functions)

    def clearance(self, states):
        """Torso gaps in metres for each upper arm, forearm and wrist."""
        return _Measurements.apply(states[:, :, : self._nq], self._gaps)


class FingerAxes:
    """The world vertical components of both rigid hands' local +X axes."""

    def __init__(self, model):
        q = ca.SX.sym("q", model.nq)
        zero = ca.DM.zeros(model.nv)
        _, frames, *_ = _links(model, q, zero, zero)
        up = [frames[model.geom(name).bodyid[0]][2, 0] for name in PADS]
        self._functions = _functions(q, ca.vertcat(*up))
        self._nq = model.nq

    def __call__(self, states):
        return _Measurements.apply(states[:, :, : self._nq], self._functions)[..., 0]


class SoleGaps:
    """Signed sphere-to-floor gaps in metres, including unloaded sole pads.

    A separated pad has zero normal force and no useful force gradient.
    Its geometric distance still differentiates on either side of contact.
    """

    def __init__(self, model):
        q = ca.SX.sym("q", model.nq)
        zeros = ca.DM.zeros(model.nv)
        origin, frames, *_ = _links(model, q, zeros, zeros)
        gaps = []
        for name in SOLES:
            geom = model.geom(name)
            link = model.geom_bodyid[geom.id]
            center = origin[link] + frames[link] @ ca.DM(geom.pos)
            gaps.append(center[2] - geom.size[0])
        self._functions = _functions(q, ca.vertcat(*gaps))
        positions = [origin[model.body(f"{s}_ankle_roll_link").id][:2] for s in SIDES]
        self._ankles = _functions(q, ca.vertcat(*positions))
        self._nq = model.nq

    def __call__(self, states):
        return _Measurements.apply(states[:, :, : self._nq], self._functions)

    def ankle_xy(self, states):
        """Horizontal ankle origins used by the native replay slip metric."""
        return _Measurements.apply(states[:, :, : self._nq], self._ankles)


@dataclass(frozen=True)
class HandContacts:
    """Per-step loads and signed distances. The last hand axis is left, right."""

    foot_n: torch.Tensor
    hand_n: torch.Tensor
    region_n: torch.Tensor  # REGIONS order, summed over each digit's patches
    tips_m: torch.Tensor  # TIPS order, including fully separated fingers
    housing_m: torch.Tensor


class ContactMeasurements:
    """Use the same constraint branch as the implicit step derivative.

    Without passive damping, Euler velocity increments recover qacc. With
    implicit damping, use the solver accelerations from launch_with_acceleration.
    Each row holds left and right sole load (N), hand load (N), gap (m)
    and palm cosine.
    """

    def __init__(self, model, *, fingers=False):
        m = model
        if fingers and shot_form(m) not in MULTI_FINGER:
            raise ValueError("Individual finger loads require a multi-finger shot")
        self._fingers = fingers
        q = ca.SX.sym("q", m.nq)
        v = ca.SX.sym("v", m.nv)
        a = ca.SX.sym("a", m.nv)
        origin, frames, _, vel, omega, force, torque = _links(m, q, v, a)
        pairs = _contacts(m, v, a, origin, frames, vel, omega, force, torque)
        values = []
        for side, pad, sign in zip(SIDES, PADS, (-1.0, 1.0), strict=True):
            rotation = frames[m.geom_bodyid[m.geom(pad).id]]
            # A ball may strike the wrist in a perturbed rollout. This
            # affects dynamics but it must never be credited as finger load.
            housing = {contact_name(side, part) for part in HOUSING}
            patches = [
                p
                for (first, second), p in pairs.items()
                if first.startswith(side) and second == "ball" and first not in housing
            ]
            load = sum(p[0] for p in patches)
            gap = ca.mmin(ca.vertcat(*(p[1] for p in patches)))
            foot = sum(pairs["floor", s][0] for s in SOLES if s.startswith(side))
            alignment = sign * ca.dot(rotation[:, 1], patches[0][2])
            if len(patches) > 1:
                # Use the least aligned loaded point. In free flight use the
                # nearest surface so the orientation remains differentiable.
                alignment = ca.mmin(
                    ca.vertcat(
                        *(
                            ca.if_else(
                                ca.if_else(load > 1e-6, f > 1e-6, g <= gap),
                                sign * ca.dot(rotation[:, 1], normal),
                                1.0,
                            )
                            for f, g, normal in patches
                        )
                    )
                )
            values.extend((foot, load, gap, alignment))
            if fingers:
                values.extend(region_loads(pairs, side))
                values.extend(pairs[contact_name(side, p), "ball"][1] for p in TIPS)
                values.append(
                    ca.mmin(
                        ca.vertcat(
                            *(pairs[contact_name(side, p), "ball"][1] for p in HOUSING)
                        )
                    )
                )
        y = ca.vertcat(*values)
        x = ca.vertcat(q, v, a)
        self._functions = _functions(x, y)
        self._nq = m.nq
        self._dt = m.opt.timestep
        self._damped = bool(m.dof_damping.any())

    def __call__(self, states, acceleration=None):
        if acceleration is None:
            if self._damped:
                raise ValueError("Passive damping requires solver accelerations")
            acceleration = states[:, :, self._nq :].diff(dim=1) / self._dt
        if acceleration.shape != states[:, :-1, self._nq :].shape:
            raise ValueError("Expected one solver acceleration per step")
        steps = torch.cat((states[:, :-1], acceleration), dim=2)
        data = _Measurements.apply(steps, self._functions)
        if self._fingers:
            end = 4 + len(REGIONS)
            return HandContacts(
                data[..., 0],
                data[..., 1],
                data[..., 4:end],
                data[..., end:-1],
                data[..., -1],
            )
        return data
