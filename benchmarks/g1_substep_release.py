"""Differentiate held G1 motor targets through every MuJoCo substep.

Each optimisation variable controls a smooth right-arm pulse, issued at
500 Hz. Multiple force, clearance, and demand samples share that same
control derivative within an interval. Simulation clocks and physical
labels are used only for training and validation.
"""

from functools import cached_property

import numpy as np
from g1_ball_trials import unpack
from g1_contact_check import native_derivative
from g1_contact_loss import NormalEquations
from g1_contact_trials import trial_model
from g1_pressure_loss import centered_clearance
from scipy.interpolate import CubicSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.arm_clearance import ArmClearance
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.finger_loads import PAIR, PUSH
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT, SPEED

WINDOW = CUP_END - grip.START
MAX_PULSE_RAD = 0.105
MAX_GRADIENT_ERROR = 5e-4
# The base wrist roll has less position reserve. Leave it unchanged.
JOINTS = (22, 23, 24, 25, 27, 28)
KNOTS = (
    0,
    2,
    3,
    4,
    5,
    7,
    9,
    12,
    15,
    19,
    22,
    25,
    28,
    31,
    34,
    36,
    37,
    40,
    44,
    49,
    55,
    62,
    67,
)


def validate_pulse(wave):
    """Accept only bounded arm changes that vanish by the follow-through."""
    if (
        wave.shape != (WINDOW, 29)
        or not np.isfinite(wave).all()
        or np.any(wave[:, :22])
        or np.any(wave[:, 26])
        or np.any(wave[KNOTS[-1] :])
        or np.max(np.abs(wave)) > MAX_PULSE_RAD
    ):
        raise ValueError("Expected a bounded right-arm release only")


def pulse_basis(*, knots=KNOTS):
    """Clamped endpoint velocities and zero change before the follow-through."""
    if (
        len(knots) < 2
        or knots[0] != 0
        or knots[-1] > KNOTS[-1]
        or any(type(t) is not int for t in knots)
        or np.any(np.diff(knots) <= 0)
    ):
        raise ValueError("Expected increasing release knots within the active window")
    y = np.eye(len(knots))[:, :-1]
    basis = CubicSpline(knots, y, axis=0, bc_type="clamped")(np.arange(knots[-1]))
    result = np.zeros((WINDOW, 29, len(JOINTS), basis.shape[1]))
    for i, j in enumerate(JOINTS):
        result[: len(basis), j, i, :] = basis
    return result.reshape(WINDOW, 29, -1)


def free_flight(state, jac, dt):
    """Pre-impact crossing, apex and their derivatives on the native clock."""
    v = state[78:81].copy()
    v[2] -= GRAVITY * dt / 2
    apex = state[38] + v[2] ** 2 / (2 * GRAVITY)
    if apex <= RIM_HEIGHT or v[2] <= 0:
        raise UnsupportedContact("No rising launch through the ring plane")
    da = jac[38] + jac[80] * (v[2] / GRAVITY)
    fall = np.sqrt(2 * GRAVITY * (apex - RIM_HEIGHT))
    time = (v[2] + fall) / GRAVITY
    derivative = jac[80] / GRAVITY + da / fall
    xy = state[36:38] + time * v[:2]
    dxy = jac[36:38] + v[:2, None] * derivative + time * jac[78:80]
    return xy, dxy, apex, da


def objective(loss, model, row, trace, dx, du, contact, tangent, factor, *, arm=None):
    """Penalize peak PD requests, shallow entries and loss of shared contact."""
    states = trace.states
    if (
        np.max(abs(np.diff(states[-3:, 78:81], axis=0) + [0, 0, GRAVITY * DT / factor]))
        > 1e-7
    ):
        raise UnsupportedContact("Late touch at the end of the adaptive release")
    limit = model.actuator_forcerange[:, 1]
    kp = model.actuator_gainprm[:, 0] / limit
    kv = model.actuator_biasprm[:, 2] / limit
    commands = trace.steps[:, 84:113]
    demand = (commands - states[:-1, 7:36]) * kp + states[:-1, 49:78] * kv
    de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kv[:, None]
    loss.cap(demand, 0.919, 0.00082, de)
    loss.cap(demand, 0.963, 0.00061, de)
    loss.cap(states[:, 49:78] / SPEED, 0.906, 0.0016, dx[:, 49:78] / SPEED[:, None])

    xy, dxy, apex, da = free_flight(states[-1], dx[-1], DT / factor)
    speed = states[-1, 78:80]
    gap, dh, dv = centered_clearance(apex, speed)
    dclearance = dh * da + dv @ dx[-1, 78:80]
    gap -= row["shift"][0] / 1000
    loss.add(np.array([0.032 - gap]), 0.00028, -dclearance[None], positive=True)
    loss.add(xy - row["crossing"], 0.0012, dxy)
    # Penalize changes to the teacher’s horizontal velocity and apex.
    ref_speed = row["horizontal_velocity"]
    loss.add(speed - ref_speed, 0.16, dx[-1, 78:80])
    loss.add(np.array([apex - row["apex_m"]]), 0.10, da[None])

    window = slice(*(factor * (tick - grip.START) for tick in PUSH))
    f = contact.region_n[window, 1][:, PAIR]
    df = tangent.region_n[window, 1][:, PAIR]
    g = contact.tips_m[window, 1][:, PAIR]
    dg = tangent.tips_m[window, 1][:, PAIR]
    loss.add(1.4 - f, 0.23, -df, positive=True)
    loss.add(g + 0.14e-3, 0.000041, dg, positive=True)
    loss.add(f - 28, 0.67, df, positive=True)
    loss.add(-g - 0.00118, 0.000051, -dg, positive=True)
    loss.add(contact.region_n - 31, 0.51, tangent.region_n, positive=True)
    loss.add(0.00085 - contact.housing_m, 0.00006, -tangent.housing_m, positive=True)
    metrics = (
        1000 * np.linalg.norm(xy - row["crossing"]),
        abs(demand).max(),
        1000 * gap,
        f.min(),
        f.max(),
        -1000 * g.min(),
    )

    if arm is None:
        return metrics

    # On the continuous arm handoff a pulse can transfer the limiting
    # request to the wrist, or recover clearance by lifting a foot. Keep
    # the native arm and sole data in the line search at both clocks.
    distance, dd = arm(states, dx)
    for level, width in (
        (0.00190, 1.8e-5),
        (0.00150, 1.5e-6),
        (0.00130, 4.5e-7),
        (0.00116, 1.7e-7),
    ):
        loss.add(level - distance, width, -dd, positive=True)
    for level, width in ((0.915, 0.00083), (0.954, 0.000153), (0.974, 0.000043)):
        loss.cap(demand, level, width, de)
    # A lightly touching sole may still carry a large foot force a single
    # substep before it opens. Retain a gradient on the separated branch.
    for level, width in ((0.000120, 1.4e-6), (0.000069, 3.2e-7), (0.000039, 7.0e-8)):
        loss.add(contact.sole_m + level, width, tangent.sole_m, positive=True)
    loss.add(22 - contact.foot_n, 0.105, -tangent.foot_n, positive=True)
    loss.add(15 - contact.foot_n, 0.047, -tangent.foot_n, positive=True)
    loss.add(0.00087 - contact.housing_m, 2.4e-5, -tangent.housing_m, positive=True)
    loss.add(xy - row["crossing"], 0.00075, dxy)
    loss.add(np.array([apex - row["apex_m"]]), 0.031, da[None])
    for level, width in ((0.039, 0.000128), (0.017, 0.000031), (0.007, 0.000013)):
        loss.add(np.array([level - gap]), width, -dclearance[None], positive=True)

    # The two windows overlap over three motor commands to carry both
    # right fingers from pickup into propulsion on the refined grid.
    early = slice(0, 14 * factor)
    late = slice(11 * factor, 40 * factor)
    loads = contact.region_n[:, 1][:, PAIR]
    slopes = tangent.region_n[:, 1][:, PAIR]
    gaps = contact.tips_m[:, 1][:, PAIR]
    dgaps = tangent.tips_m[:, 1][:, PAIR]
    loss.add(gaps[early] + 0.000145, 2.1e-5, dgaps[early], positive=True)
    loss.add(2.45 - loads[early], 0.043, -slopes[early], positive=True)
    for level, width in ((2.45, 0.033), (1.80, 0.008), (1.25, 0.00215)):
        loss.add(level - loads[late], width, -slopes[late], positive=True)
    loss.add(gaps[late] + 0.00023, 9e-6, dgaps[late], positive=True)
    loss.add(loads[late] - 35, 0.028, slopes[late], positive=True)
    loss.add(loads[late] - 32, 0.19, slopes[late], positive=True)
    return (
        *metrics,
        1000 * distance.min(),
        contact.foot_n.min(),
        loads[early].min(),
        1000 * gaps[early].max(),
        1000 * contact.sole_m.max(),
    )


def summary(values):
    if values.ndim != 2 or values.shape[1] not in (6, 11):
        raise ValueError("Invalid release metrics")
    change, effort, margin, floor, peak, depth = values[:, :6].T
    report = dict(
        shots=len(change),
        saturated=int((effort >= 1 - 1e-9).sum()),
        max_demand=float(effort.max()),
        min_centered_clearance_mm=float(margin.min()),
        mean_centered_clearance_mm=float(margin.mean()),
        min_push_n=float(floor.min()),
        peak_push_n=float(peak.max()),
        peak_overlap_mm=float(depth.max()),
        mean_change_mm=float(change.mean()),
        max_change_mm=float(change.max()),
    )

    if values.shape[1] == 11:
        arm, sole, force, gap, toe = values[:, 6:].T
        report.update(
            min_arm_mm=float(arm.min()),
            min_sole_n=float(sole.min()),
            max_sole_gap_mm=float(toe.max()),
            min_transition_n=float(force.min()),
            max_transition_gap_mm=float(gap.max()),
        )
    return report


def native_model(source, rows, factor):
    if factor not in (2, 4) or not len(rows):
        raise ValueError("Expected a refined release profile")
    if any(np.any(rows[key] != rows[key][0]) for key in ("dynamic", "shift")):
        raise ValueError("A release must use a single physical profile")
    model = trial_model(source, unpack(rows["dynamic"][0]), rows["shift"][0])
    model.opt.timestep = DT / factor
    return model


def commands(teacher, rows):
    """The unmodified ONNX graph only sees the target and joint history."""
    obs = np.column_stack((rows["target"], rows["angles"]))
    return np.stack([teacher(x) for x in obs])


class Release:
    """Push motor pulses through the same native contact dynamics as the rollout."""

    make_model = staticmethod(native_model)
    equations = NormalEquations
    score = staticmethod(objective)

    def __init__(self, source, actor, rows, gate, factor, programs):
        self.factor = factor
        self.rows = rows
        self.gate = gate
        self.commands = commands(actor, rows)
        self.sim = LaunchAdjoint(self.make_model(source, rows, factor))
        self.tangent = ContactTangent(self.sim, compact=True, programs=programs)

    def evaluate(self, wave, basis, *, linearize, contacts=None):
        count = basis.shape[-1] if linearize else 0
        du = basis[..., :count].repeat(self.factor, axis=0)
        loss = self.equations(count)
        values = []
        for i, row in enumerate(self.rows):
            amp = self.gate[i]
            control = (self.commands[i] + amp * wave).repeat(self.factor, axis=0)
            trace = self.sim.forward(row["state"][1:], control)
            if contacts is not None:
                contacts.append(trace.contacts)
            contact = self.tangent.measure(trace)
            local = du * amp
            if linearize:
                dx, dc = self.tangent.push(trace, local)
            else:
                dx = np.empty((*trace.states.shape, 0))
                dc = type(contact)(
                    *(np.empty((*a.shape, 0)) for a in vars(contact).values())
                )
            values.append(
                self.score(
                    loss,
                    self.sim.model,
                    row,
                    trace,
                    dx,
                    local,
                    contact,
                    dc,
                    self.factor,
                )
            )
        return loss, np.array(values)


class HandoffRelease(Release):
    """Fit an arm pulse after the two-hand pickup and release were joined."""

    @cached_property
    def clearance(self):
        return ArmClearance(self.sim.model)

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        return objective(
            loss,
            model,
            row,
            trace,
            dx,
            du,
            contact,
            tangent,
            factor,
            arm=self.clearance,
        )


def check_gradient(world, wave, direction):
    """Check a directional derivative with unchanged native contact sets."""
    direction = direction / np.linalg.norm(direction)
    contacts = []
    loss, _ = world.evaluate(
        wave, direction[..., None], linearize=True, contacts=contacts
    )
    analytic = float(loss.derivative()[0])
    center = np.stack(contacts)

    def at(h):
        current = []
        trial, _ = world.evaluate(
            wave + h * direction,
            direction[..., None],
            linearize=False,
            contacts=current,
        )
        return trial.loss, np.stack(current)

    result = native_derivative(at, center)
    native = result["native"]
    error = abs(native - analytic) / max(1, abs(native), abs(analytic))
    if not np.isfinite(error) or error > MAX_GRADIENT_ERROR:
        raise ArithmeticError(
            f"Unverified substep release derivative, relative error {error}"
        )
    return dict(analytic=analytic, relative_error=error, **result)
