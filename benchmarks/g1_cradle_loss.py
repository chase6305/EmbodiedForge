"""Differentiate the 440 ms pickup on the original, freely moving ball.

Lengths in the contact terms are millimetres unless the field ends in _m.
The first 12 motors are never optimized. Two identical lifts, before and
after the fitted pulses, initialize the terminal tracking objective.
"""

import numpy as np
from g1_contact_loss import NormalEquations
from scipy.interpolate import CubicSpline

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.contact_tangent import ContactSeries, ContactTangent
from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.scene import SPEED

TICKS = grip_history.START
UPPER = 17
# Track the free base, the joints and the ball centre, followed by the three
# sets of velocities. Omit the sphere quaternion, whose phase is immaterial.
TRACK = np.r_[0:39, 43:84]


def pulse_map(stage):
    """Clamped splines with zero corrections at rest and before hand-off."""
    knots, start, fade = (
        (23, 15, 13) if stage == 0 else (24, 10, 14) if stage == 1 else (25, 10, 14)
    )
    tick = np.arange(TICKS)
    spline = CubicSpline(
        np.linspace(start, 217, knots), np.eye(knots), bc_type="clamped"
    )

    def fade_in(t):
        z = t.clip(0.0, 1.0)
        return (z * z * (3 - 2 * z))[:, None]

    onset = 15 if stage == 0 else 11
    basis = spline(tick) * fade_in((tick - onset) / fade) * fade_in((218 - tick) / 14)
    jac = np.zeros((TICKS, 29, knots * UPPER))
    jac[:, 12:] = np.einsum("tk,ij->tikj", basis, np.eye(UPPER)).reshape(
        TICKS, UPPER, -1
    )
    return jac


def wrist_angle(states, tangent):
    """Bend of the wrist axis relative to the forearm, in degrees."""
    a = np.array([27, 34])
    b = a + 1
    c = np.cos(states[:, a]) * np.cos(states[:, b])
    angle = np.arccos(np.clip(c, -1, 1))
    da = np.sin(states[:, a]) * np.cos(states[:, b])
    db = np.cos(states[:, a]) * np.sin(states[:, b])
    jac = (da[:, :, None] * tangent[:, a] + db[:, :, None] * tangent[:, b]) / np.sin(
        angle
    )[:, :, None]
    return angle * (180 / np.pi), jac * (180 / np.pi)


class Terms(NormalEquations):
    """Name each group and retain only its normal equations and total cost."""

    def __init__(self, width):
        super().__init__(width)
        self.groups = {}

    def add(self, name, value, scale, jac, *, positive=False):
        if positive:
            active = value > 0
            if not np.any(active):
                return
            value = value[active]
            if self.gradient.size:
                jac = jac[active]
        residual = (value / scale).ravel()
        self.groups[name] = self.groups.get(name, 0.0) + residual @ residual
        if self.gradient.size:
            rows = (jac / np.asarray(scale)[..., None]).reshape(-1, self.gradient.size)
            self.gram += rows.T @ rows
            self.gradient += rows.T @ residual

    def above(self, name, value, scale, jac):
        self.add(name, value, scale, jac, positive=True)

    def limit(self, name, value, threshold, scale, jac):
        self.above(name, abs(value) - threshold, scale, np.sign(value)[..., None] * jac)

    def combine(self, other):
        self.gram += other.gram
        self.gradient += other.gradient
        for key, value in other.groups.items():
            self.groups[key] = self.groups.get(key, 0.0) + value
        self.loss = sum(self.groups.values())


class Pickup:
    """One physical profile with a fixed list of queue delays and reset offsets."""

    def __init__(self, stage, model, resets, primary, varied, seed):
        self.stage = stage
        self.primary, self.varied = primary, varied
        self.sim = LaunchAdjoint(model)
        self.contacts = ContactTangent(self.sim)
        q, commands = reference(model)
        self.reference = commands[:TICKS].copy()
        self.seed = self.reference.copy()
        self.seed[:, 12:] += seed
        self.samples = []
        for delay, x, y, z in resets:
            state = np.r_[q, np.zeros(model.nv)]
            state[36:39] += np.array([x, y, z]) * 0.001
            if delay:
                state = self.sim.forward(
                    state, np.tile(commands[:1], (delay, 1))
                ).states[-1]
            old = self.sim.forward(state, self.reference)
            self.samples.append((state, old.states, self.contacts.measure(old)))
        self.limits = model.jnt_range[1:30]
        self.jac = pulse_map(stage)
        self.width = self.jac.shape[-1]
        self.kp = model.actuator_gainprm[:, 0] / model.actuator_forcerange[:, 1]
        self.kv = -model.actuator_biasprm[:, 2] / model.actuator_forcerange[:, 1]

    def _track(self, cost, state, baseline, commands, tangent, control_jac):
        k = self.stage
        dx = state - baseline
        mm = (0.00042, 0.00042, 0.00034)[k]
        tolerance = np.repeat(
            [
                0.00045,
                0.0006,
                0.0015,
                0.0035,
                mm,
                0.006,
                0.017,
                0.037,
                0.075,
                0.010,
                0.24,
            ],
            [3, 4, 15, 14, 3, 3, 3, 15, 14, 3, 3],
        )
        spread = (
            (0.255, 0.226, 0.22)
            if self.primary
            else (1.07, 0.82, 1.38 if self.varied else 0.95)
        )[k]
        cost.add("state", dx[-1, TRACK], tolerance * spread, tangent[-1, TRACK])
        cost.add("terminal", dx[-9::2, 22:36], 0.0055 * spread, tangent[-9::2, 22:36])
        cost.add("waist", dx[:, 7:22], 0.014, tangent[:, 7:22])
        cost.add("pose", dx[:, 22:36], 0.146, tangent[:, 22:36])
        cost.add("ball", dx[:, 36:39], 0.010, tangent[:, 36:39])
        angle, d_angle = wrist_angle(state, tangent)
        cost.above("angle", angle - (61.6 if k == 0 else 62), 0.82, d_angle)
        cost.above("hard", angle - 65, 0.19, d_angle)
        cost.above("ctrl", self.limits[:, 0] + 0.042 - commands, 0.012, -control_jac)
        cost.above("ctrl", commands - self.limits[:, 1] + 0.042, 0.012, control_jac)
        cost.above(
            "joints",
            self.limits[:, 0] + 0.038 - state[:, 7:36],
            0.014,
            -tangent[:, 7:36],
        )
        cost.above(
            "joints",
            state[:, 7:36] - self.limits[:, 1] + 0.038,
            0.014,
            tangent[:, 7:36],
        )
        return angle, d_angle

    def _support(self, cost, gap, d_gap, load, d_load, angle, d_angle):
        # TIPS order starts with the middle, index and ring fingers.
        k = self.stage
        edge = (0.285, 0.241, 0.296)[k]
        target = [0.42 if k == 2 else 0.37, edge, edge]
        pressure = ((1.85, 1.15, 2.08) if self.primary else (1.85, 1.15, 1.65))[k]
        for side in range(2):
            stop = (160 if k == 1 else 161) + (6 if side == 0 else 0)
            part = slice(43, stop)
            g, dg = gap[part, side, :3], d_gap[part, side, :3]
            force, df = load[part, side, :3], d_load[part, side, :3]
            cost.above("midgap", -0.72 - g[:, 0], 0.052, -dg[:, 0])
            distance = (
                (0.061, 0.082, 0.050) if self.primary else (0.136, 0.168, 0.15)
            )[k]
            cost.above("cradle", g + target, distance, dg)
            spread = ((0.066, 0.066, 0.052) if self.primary else (0.236, 0.236, 0.184))[
                k
            ]
            cost.add("spread", g[:, 1] - g[:, 2], spread, dg[:, 1] - dg[:, 2])
            weak = ((1.4, 0.94, 0.388) if self.primary else (1.8, 1.4, 1.35))[k]
            cost.above("tripod", pressure - force, weak, -df)
            shape = (g[:, 1:] - g[:, :1]).mean(1)
            allowance = (
                (0.034, 0.047, 0.028) if self.primary else (0.081, 0.102, 0.079)
            )[k]
            cost.above(
                "cup",
                shape - (0.329, 0.376, 0.338)[k],
                allowance,
                (dg[:, 1:] - dg[:, :1]).mean(1),
            )
            cost.above("mid", force[:, 0] - 9.0, 1.99, df[:, 0])
            cost.above("thumb", gap[part, side, 4] - 8.5, 4.6, d_gap[part, side, 4])
            cost.above("pinky", gap[part, side, 3] - 2.4, 1.95, d_gap[part, side, 3])
            cost.add(
                "rate",
                np.diff(angle[part, side]),
                0.52,
                np.diff(d_angle[part, side], axis=0),
            )

    def _loads(self, cost, base, c, dc, angle, d_angle):
        k = self.stage
        force, df = c.hand_n, dc.hand_n
        load, dl = c.region_n[:, :, :5], dc.region_n[:, :, :5]
        gap, dg = c.tips_m * 1000, dc.tips_m * 1000
        cost.above("foot", 38 - c.foot_n, 5.0, -dc.foot_n)
        if k == 1:
            cost.above("impact", force[:24] - 18.0, 0.44, df[:24])
        if k == 2:
            cost.above(
                "impact", force[:24] - (20.0 if self.varied else 17.95), 0.283, df[:24]
            )
        cost.above(
            "guard",
            np.minimum(base.housing_m, 0.00445) - c.housing_m,
            0.00051 if k == 0 else 0.00046,
            -dc.housing_m,
        )
        clearance = (0.00305, 0.00363, 0.00332)[k]
        cost.above(
            "hard guard",
            clearance - c.housing_m,
            (0.00019, 0.000179, 0.000122)[k],
            -dc.housing_m,
        )
        cost.above("load", force - (17.4, 17.7, 17.45)[k], 0.98 if k == 0 else 0.87, df)
        cost.above("minload", 5.5 - force[21:], 0.52, -df[21:])
        cost.above("floor", 3.6 - force[22:], 0.225, -df[22:])
        cost.above("hardload", force - 20.0, 0.41 if k == 0 else 0.31, df)
        cost.above("peak", load - 14.0, 1.25, dl)
        near = np.argmin(gap, axis=2)
        time, side = np.indices(near.shape)
        cost.above("together", gap.min(2)[22:] + 0.28, 0.043, dg[time, side, near][22:])
        cost.above("depth", -0.81 - gap, 0.128, -dg)
        self._support(cost, gap, dg, load, dl, angle, d_angle)

    def _handoff(self, cost, base, c, dc, dx, tangent):
        # Keep the rolling transfer to the shooting hand close to the trained
        # launch both in the last support point and in relative surface speed.
        weight = 1.0 if self.primary else 2.3 if self.varied else 1.65
        gap, dg = c.tips_m * 1000, dc.tips_m * 1000
        delta = gap - base.tips_m * 1000
        cost.add("approach", delta[194:], 0.355 * weight, dg[194:])
        cost.add("aim", delta[208:, :, :3], 0.093 * weight, dg[208:, :, :3])
        cost.add("grasp", delta[216:, :, :3], 0.036 * weight, dg[216:, :, :3])
        cost.add(
            "roll", delta[-2:], (0.047, 0.040, 0.033)[self.stage] * weight, dg[-2:]
        )
        cost.add(
            "speed",
            np.diff(delta[210:, :, :3], axis=0),
            0.029 * weight,
            np.diff(dg[210:, :, :3], axis=0),
        )
        ramp = np.linspace(0.15, 3.0, 22)[:, None, None]
        cost.above("roll_out", gap[157:179, :, :3] - ramp, 0.29, dg[157:179, :, :3])
        cost.above("middle support", gap[157:182, :, 0] - 0.1, 0.28, dg[157:182, :, 0])
        for start, scale in ((206, 1.25), (-4, 0.49)):
            change = c.region_n[start:, :, :4] - base.region_n[start:, :, :4]
            cost.add("pressure", change, scale * weight, dc.region_n[start:, :, :4])
        cost.add("wrist", dx[-2:, 22:36], 0.0017 * weight, tangent[-2:, 22:36])
        cost.add("late", c.hand_n[201:] - base.hand_n[201:], 1.78, dc.hand_n[201:])

    def _actuation(self, cost, commands, state, control_jac, tangent):
        effort = (commands - state[:-1, 7:36]) * self.kp - state[:-1, 49:78] * self.kv
        grad = (control_jac - tangent[:-1, 7:36]) * self.kp[:, None] - tangent[
            :-1, 49:78
        ] * self.kv[:, None]
        start = self.stage == 0
        limit = 0.77 if self.primary else 0.80 if start else 0.795
        cost.limit("effort", effort, limit, 0.008 if start else 0.006, grad)
        cost.limit(
            "speed",
            state[:, 49:78] / SPEED,
            0.82,
            0.027,
            tangent[:, 49:78] / SPEED[:, None],
        )
        change = commands - self.reference
        cost.add("u", change, 0.193, control_jac)
        cost.add(
            "diff",
            np.diff(change, axis=0),
            0.016 if start else 0.017,
            np.diff(control_jac, axis=0),
        )
        cost.add(
            "smooth",
            np.diff(change, n=2, axis=0),
            0.00245 if start else 0.00262,
            np.diff(control_jac, n=2, axis=0),
        )
        cost.add("waist", change[:, 12:15], 0.022, control_jac[:, 12:15])

    def evaluate(self, weights, linearize):
        width = self.width if linearize else 0
        batch = Terms(width)
        commands = self.seed + self.jac @ weights
        for initial, reference_states, baseline in self.samples:
            trace = self.sim.forward(initial, commands)
            states = trace.states
            loads = self.contacts.measure(trace)
            if linearize:
                tangent, derivative = self.contacts.push(trace, self.jac)
                control_jac = self.jac
            else:
                tangent = np.empty((*states.shape, 0))
                control_jac = np.empty((*commands.shape, 0))
                derivative = ContactSeries(
                    *(np.empty((*v.shape, 0)) for v in vars(loads).values())
                )
            cost = Terms(width)
            angle, d_angle = self._track(
                cost, states, reference_states, commands, tangent, control_jac
            )
            self._loads(cost, baseline, loads, derivative, angle, d_angle)
            self._handoff(
                cost, baseline, loads, derivative, states - reference_states, tangent
            )
            self._actuation(cost, commands, states, control_jac, tangent)
            batch.combine(cost)
        return batch
