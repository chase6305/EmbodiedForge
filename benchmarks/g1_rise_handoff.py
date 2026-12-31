"""Recompute the teacher's shooting prefix on a changed lift trajectory.

The third decision observes a capped history ending at pose 212, before
the first release command at tick 220 plus the actuator delay. Keep the
real encoder rounding for every rollout, and propagate state tangents only
inside the same quantization cell. The teacher is replaced by a new
release fit in the later pressure and inverse calibration stages.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from g1_contact_loss import NormalEquations
from g1_rise_design import START, STEPS
from g1_rise_exchange import CONTINUATION
from g1_rise_loss import drive_demand

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import SIDES

if TYPE_CHECKING:
    from g1_release_guide import LaunchGuide


@dataclass(frozen=True)
class Readout:
    teacher: object
    target: np.ndarray
    prefix: np.ndarray
    noise: np.ndarray
    guide: "LaunchGuide | None" = None

    def commands(self, states, factor, *, horizon=CONTINUATION):
        length = grip.WINDOWS * grip.SAMPLES
        n = length - len(self.prefix)
        # State zero already belongs to prefix. After it, use only the
        # final native pose of each held motor command.
        late = states[factor::factor, 7:36][:n, grip.JOINTS]
        if (
            not 0 < n <= STEPS
            or len(late) != n
            or self.noise.shape != (length, grip.CHANNELS)
        ):
            raise ValueError("Incomplete release encoder history")
        angles = grip.means(np.concatenate((self.prefix, late)) + self.noise)
        u = self.teacher(np.r_[self.target, angles])
        if type(horizon) is not int or not 1 <= horizon <= len(u):
            raise ValueError("Invalid teacher horizon")
        return angles, u[:horizon].copy()


def readouts(teacher, trial, slots, path, history, factor, *, guide=None):
    noise = (
        trial.sigma
        * grip.encoder_noise((len(trial.delay),), deepcopy(trial.seed))[slots]
    )
    result = []
    for i, j in enumerate(slots):
        tick = START + int(trial.delay[j])
        prefix = path[i, factor - 1 :: factor, 8:37][
            grip.FIRST - 1 : tick, grip.JOINTS
        ].copy()
        item = Readout(teacher, trial.targets[j], prefix, noise[i], guide)
        a, u = item.commands(path[i, tick * factor - 1 :, 1:], factor)
        np.testing.assert_array_equal(a, history[i])
        np.testing.assert_array_equal(
            u, teacher(np.r_[trial.targets[j], history[i]])[:CONTINUATION]
        )
        result.append(item)
    return result


def penalty(loss, demand, dd, contact, tangent):
    for cap, width in (
        (0.910, 0.00026),
        (0.949, 0.000048),
        (0.970, 0.0000115),
        (0.984, 0.0000038),
        (0.995, 0.00000145),
    ):
        loss.cap(demand, cap, width, dd)
    side = SIDES.index("right")
    # Avoid replacing one isolated pad by another at the very end of
    # the teacher prefix. At open tips the distance has a useful slope.
    for name in ("middle", "index"):
        index = (slice(None), side, REGIONS.index(name))
        force = contact.region_n[index]
        df = tangent.region_n[index]
        for limit, width in ((25.5, 0.027), (30, 0.0086)):
            loss.add(force - limit, width, df, positive=True)
        gap = contact.tips_m[index]
        dg = tangent.tips_m[index]
        lead = np.linspace(0.08, 0.88, len(gap))
        if name == "middle":
            lead = lead[::-1].copy() + 0.25
        loss.add((gap + 0.00012) * lead, 2.65e-6, dg * lead[:, None], positive=True)
        loss.add((0.91 - force) * lead, 0.0035, -df * lead[:, None], positive=True)


def reserve(loss, demand, jac):
    """Keep headroom on rare high-torque commands in a large mixed batch.

    A smooth linear tail prevents an initially saturated drive from
    dominating the fit. The second threshold stays quadratic near 100%.
    Both signs of each actual pre-clipping PD request are protected.
    """
    for cap, scale, width in ((0.978, 1.38e-6, 0.022), (0.991, 4.8e-7, 0.009)):
        excess = np.maximum(np.abs(demand) - cap, 0.0)
        root = np.hypot(1, excess / width)
        weight = np.sqrt(2 / (1 + root))
        slope = np.sign(demand) * weight * (0.5 + 0.5 / root)
        loss.add(excess * weight, scale, jac * slope[..., None], positive=True)


def extend(
    sim,
    tangent,
    reading,
    trace,
    dx,
    factor,
    loss,
    report,
    contacts,
    *,
    proposal=False,
    guard_release=False,
):
    steps = STEPS * factor
    angles, ctrl = reading.commands(trace.states, factor)
    u = ctrl.astype(float).repeat(factor, axis=0)
    current = sim.forward(trace.states[steps], u)
    if contacts is not None:
        bins = np.rint(angles / grip.RESOLUTION_RAD).astype(np.int64)
        contacts.append(
            np.concatenate((trace.contacts.astype(object), current.contacts, bins))
        )
    count = dx.shape[-1]
    c = tangent.measure(current)
    du = np.zeros((*u.shape, count))
    if count:
        if proposal and reading.guide is not None:
            from g1_release_guide import means_jacobian

            dmean = means_jacobian(dx, len(reading.prefix), factor)
            jac = reading.guide.jacobian(reading.target, angles, ctrl, factor)
            du = (jac @ dmean).repeat(factor, axis=0)
        state, dc = tangent.push(current, du, initial=dx[steps])
    else:
        state = np.empty((*current.states.shape, 0))
        dc = type(c)(*(np.empty((*a.shape, 0)) for a in vars(c).values()))
    demand, jac = drive_demand(sim.model, current.states, state, u, du)
    extra = NormalEquations(count)
    penalty(extra, demand, jac, c, dc)
    if guard_release:
        reserve(extra, demand, jac)
    loss.loss += extra.loss / factor
    loss.gradient += extra.gradient / factor
    loss.gram += extra.gram / factor
    report["max_refreshed_demand"] = float(np.abs(demand).max())
    report["max_refreshed_digit_n"] = float(c.region_n[:, 1, :3].max())
