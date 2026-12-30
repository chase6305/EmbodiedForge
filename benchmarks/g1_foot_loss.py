"""Differentiate the G1 recovery through native, loaded sole contacts."""

import numpy as np
import torch
from fit_g1_contact import _accumulate
from g1_contact_check import native_derivative
from g1_contact_loss import NormalEquations
from g1_foot_load import END, START, WINDOW, domains, measure, prepare

from embodiedforge.basketball.adaptive import HELD_STANCE_PULSES
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.recovery import PITCH
from embodiedforge.basketball.scene import DT, SPEED

# Preserve the first two pulses, which can still overlap the last hand contact.
FROZEN = HELD_STANCE_PULSES


def controls(actor):
    """Map the five remaining waves to the six pitch actuators only."""
    a = actor.stance_pulses[WINDOW:, FROZEN:].numpy() * 0.002
    a = np.pad(a, ((0, END - CUP_END), (0, 0)))
    b = actor.stance_joints.numpy()
    u = (a[:, None, :, None] * b.T[None, :, None, :]).reshape(
        len(a), -1, a.shape[1] * b.shape[0]
    )
    if (
        u.shape[0] != END - START
        or not np.array_equal(np.flatnonzero(u.any(axis=(0, 2))), PITCH)
        or actor.stance_pulses[:WINDOW, FROZEN:].abs().max().item() > 1e-30
    ):
        raise ValueError("Unexpected adaptive stance basis")
    return u


@torch.no_grad()
def apply(actor, weights):
    """The actor already implements the near/far and signed drive mixture."""
    banks = (actor.stance, actor.stance_rate, *actor.stance_near)
    shape = banks[0][FROZEN:].shape
    if weights.shape != (len(banks), np.prod(shape)) or not np.isfinite(weights).all():
        raise ValueError("Invalid pitch pulse adjustment")
    for bank, change in zip(banks, weights, strict=True):
        bank[FROZEN:].add_(torch.from_numpy(change.reshape(shape)))


def objective(
    trace, contact, dx, dc, actions, du, reference, model, *, reinforce=False
):
    cost = NormalEquations(du.shape[-1])
    if np.any(contact.hand_n > 1e-6):
        raise ArithmeticError("Recovery would overlap a hand contact")
    x = trace.states
    # React to loss of load *and* an opening sole. Beyond separation the
    # geometric residual still has a derivative when contact force is zero.
    f, g = contact.foot_n, contact.sole_m * 1000
    df, dg = dc.foot_n, dc.sole_m * 1000
    z = slice(3, None)
    cost.add(20.0 - f[z], 2.5, -df[z], positive=True)
    cost.add(6.0 - f[z], 1.35, -df[z], positive=True)
    cost.add(f[z] - 261.0, 10.0, df[z], positive=True)
    cost.add(g[z] + 0.092, 0.009, dg[z], positive=True)
    slope, ds = np.diff(g, axis=0), np.diff(dg, axis=0)
    cost.add(
        g[z] + 1.2 * slope[2:] + 0.043,
        0.011,
        dg[z] + 1.2 * ds[2:],
        positive=True,
    )
    if reinforce:
        factor = round(DT / model.opt.timestep)
        late = slice(3 * factor, None)
        cost.add(13.0 - f[late], 0.46, -df[late], positive=True)
        cost.add(5.0 - f[late], 0.21, -df[late], positive=True)
        cost.add(g[late] + 0.064, 0.0012, dg[late], positive=True)
        cost.add(slope * factor, 0.022, ds * factor)
    velocity, dv = x[:-1, 49:78], dx[:-1, 49:78]
    kp = model.actuator_gainprm[:, 0] / model.actuator_forcerange[:, 1]
    kv = model.actuator_biasprm[:, 2] / model.actuator_forcerange[:, 1]
    effort = kp * (actions - x[:-1, 7:36]) + kv * velocity
    de = kp[:, None] * (du - dx[:-1, 7:36]) + kv[:, None] * dv
    cost.cap(effort, 0.895, 0.012, de)
    cost.cap(velocity / SPEED, 0.9, 0.015, dv / SPEED[:, None])
    # Keep the trunk, leg pose and final return to the reference close
    # to the original recovery. The ball is already in free flight.
    diff = x - reference
    cost.add(diff[:, :3], 0.0019, dx[:, :3])
    cost.add(diff[:, 7:19], 0.015, dx[:, 7:19])
    cost.add(diff[:, 49:61], 1.0, dx[:, 49:61])
    cost.add(diff[-8:, 3:7], 0.0016, dx[-8:, 3:7])
    cost.add(diff[-8:, 43:49], 0.045, dx[-8:, 43:49])
    return cost, dict(
        min_force_n=float(f.min()),
        min_left_n=float(f[:, 0].min()),
        min_right_n=float(f[:, 1].min()),
        peak_force_n=float(f.max()),
        max_gap_mm=float(g.max()),
        max_demand=float(np.abs(effort).max()),
        max_speed=float(np.abs(velocity / SPEED).max()),
        max_position_mm=float(abs(diff[:, :3]).max() * 1000),
    )


class Recovery:
    """Linearize only the suffix, starting at its exact pre-command state."""

    def __init__(self, model, initial, commands, gains, directions, programs):
        self.sim = LaunchAdjoint(model)
        self.tangent = ContactTangent(self.sim, compact=True, programs=programs)
        self.initial = initial
        self.commands = commands
        self.gains = gains
        self.reference = [
            self.sim.forward(x, u).states
            for x, u in zip(initial, commands, strict=True)
        ]
        self.directions = directions
        self.reinforce = False

    def evaluate(self, weights, linearize, masks):
        scale = self.gains @ weights
        actions = self.commands + np.einsum(
            "tud,nd->ntu", self.directions, scale, optimize=True
        )
        for x, u, ref in zip(self.initial, actions, self.reference, strict=True):
            trace = self.sim.forward(x, u)
            if masks is not None:
                masks.append(trace.contacts.copy())
            c = self.tangent.measure(trace)
            if linearize:
                du = self.directions
                dx, dc = self.tangent.push(trace, du)
            else:
                du = self.directions[:, :, :0]
                dx = trace.states[..., None][:, :, :0]
                dc = type(c)(*(a[..., None][..., :0] for a in vars(c).values()))
            yield objective(
                trace, c, dx, dc, u, du, ref, self.sim.model, reinforce=self.reinforce
            )


def batches(
    source, actor, selection, readings, *, substeps=1, pickup=None, programs=None
):
    if programs is None:
        programs = ContactPrograms()
    profiles = domains()
    basis = controls(actor).repeat(substeps, axis=0)
    start = substeps * WINDOW
    groups = []
    for i, slots in selection.items():
        m, x, u, features = prepare(
            source, actor, profiles[i], substeps=substeps, pickup=pickup
        )
        path, score = measure(m, x[slots], u[slots], substeps=substeps)
        np.testing.assert_allclose(score, readings[i, slots], rtol=1e-6, atol=1e-8)
        if score[:, 12].max() >= START - 1:
            raise ValueError("Still in contact before the first pitch adjustment")
        groups.append(
            Recovery(
                m,
                path[:, start - 1, 1:],
                u[slots, start:],
                features[slots],
                basis,
                programs,
            )
        )
    return groups


def equations(groups, weights, linearize=True, masks=None, *, pool=None):
    features = np.vstack([g.gains for g in groups])
    if pool is None:
        rows = [row for g in groups for row in g.evaluate(weights, linearize, masks)]
    else:
        if masks is not None:
            raise ValueError("Directional contact checks must keep serial order")

        def evaluate(group):
            return list(group.evaluate(weights, linearize, None))

        rows = [row for batch in pool.map(evaluate, groups) for row in batch]
    system = NormalEquations(weights.size if linearize else 0)
    metrics = _accumulate(rows, features, system)
    penalty = len(features) * 0.5
    system.loss += penalty * np.sum(weights * weights)
    if linearize:
        system.gradient += penalty * weights.ravel()
        system.gram.flat[:: system.gram.shape[0] + 1] += penalty
    return system, metrics


def audit(group, weights, seed):
    masks = []
    system, _ = equations([group], weights, True, masks)
    direction = np.random.default_rng(seed).normal(size=weights.shape)
    direction /= np.linalg.norm(direction)
    analytic = float(2 * (system.gradient @ direction.ravel()))

    def native(h):
        ids = []
        loss, _ = equations([group], weights + h * direction, False, ids)
        return loss.loss, np.stack(ids)

    # A unit weight is only 0.002 radians. On refined clocks, use the
    # same physical increment as a directional check of the target itself.
    scale = 500 if group.sim.model.opt.timestep < DT else 1
    record = native_derivative(native, np.stack(masks), scale=scale)
    measured = record["native"]
    error = abs(analytic - measured) / max(1, abs(analytic), abs(measured))
    if not error < 0.001:
        raise ArithmeticError("Incorrect recovery derivative")
    return dict(seed=seed, error=error, analytic=analytic, **record)
