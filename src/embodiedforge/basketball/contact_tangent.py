"""Forward sensitivities for simultaneous G1 contact and flight residuals.

A single scalar loss can use the reverse sweep in adjoint. The pressure fit
needs the Jacobian of many gap/load samples with respect to relatively few
pulse coefficients. Propagate those columns together along one native trace.
"""

from dataclasses import dataclass
from functools import cached_property
from threading import local

import casadi as ca
import numpy as np

from .adjoint import Trace, _implicit_step, _pair_law
from .hand_geometry import (
    HOUSING,
    PALM,
    PHALANGES,
    REGIONS,
    TIPS,
    contact_name,
    region_loads,
)
from .scene import MULTI_FINGER, SIDES, SOLES, launch_pairs, shot_form

_CHUNK = 16


class ContactEquilibriumError(ArithmeticError):
    """The active contact equations do not explain the native solver step."""


@dataclass(frozen=True)
class ContactSeries:
    """Rows are aligned with pre-step states. Axis 1 is left, right.

    Directions, if present, occupy the last axis. A negative tip or sole
    gap means overlap, including when a soft constraint exerts no load.
    """

    foot_n: np.ndarray
    sole_m: np.ndarray
    housing_m: np.ndarray
    region_n: np.ndarray
    tips_m: np.ndarray

    @property
    def hand_n(self):
        return self.region_n.sum(axis=2)

    @classmethod
    def unpack(cls, array):
        rows = array.reshape(len(array), len(SIDES), -1, *array.shape[2:])
        split = 3 + len(REGIONS)
        return cls(
            rows[:, :, 0],
            rows[:, :, 1],
            rows[:, :, 2],
            rows[:, :, 3:split],
            rows[:, :, split:],
        )


GRIP_TIPS = ("index", "middle", "ring")


@dataclass(frozen=True)
class SlidingSeries(ContactSeries):
    """Velocity of ball material relative to each fingertip in world axes.

    Axis 2 of slip_m_s is index, middle, ring. Axis 3 is xyz. For a
    separated pair this is the projected velocity at closest approach.
    Count sliding distance only while the corresponding pad is loaded.
    """

    slip_m_s: np.ndarray

    @classmethod
    def unpack(cls, array):
        split = array.shape[1] - len(SIDES) * len(GRIP_TIPS) * 3
        base = ContactSeries.unpack(array[:, :split])
        slip = array[:, split:].reshape(
            len(array), len(SIDES), len(GRIP_TIPS), 3, *array.shape[2:]
        )
        return cls(**vars(base), slip_m_s=slip)


@dataclass(frozen=True)
class FrictionSeries(SlidingSeries):
    """Trial sticking forces before projection onto the friction cone.

    Each field follows GRIP_TIPS order. tip_normal_n is the actual normal
    force on that tip alone. stick_normal_n is the unconstrained normal
    force. stick_required_n is the unconstrained shear divided by friction.
    When loaded, a positive excess of required over unconstrained normal
    force means the elliptic projection is limiting the shear.
    """

    tip_normal_n: np.ndarray
    stick_normal_n: np.ndarray
    stick_required_n: np.ndarray

    @classmethod
    def unpack(cls, array):
        split = array.shape[1] - len(SIDES) * len(GRIP_TIPS) * 3
        base = SlidingSeries.unpack(array[:, :split])
        columns = array[:, split:].reshape(
            len(array), len(SIDES), len(GRIP_TIPS), 3, *array.shape[2:]
        )
        return cls(
            **vars(base),
            tip_normal_n=columns[:, :, :, 0],
            stick_normal_n=columns[:, :, :, 1],
            stick_required_n=columns[:, :, :, 2],
        )


def _readout(contacts, velocities=None, friction=None):
    values = []
    for side in SIDES:
        feet = [contacts["floor", name] for name in SOLES if name.startswith(side)]
        housing = [contacts[contact_name(side, g), "ball"][1] for g in HOUSING]
        values.append(sum(f[0] for f in feet))
        values.append(ca.mmin(ca.vertcat(*(f[1] for f in feet))))
        values.append(ca.mmin(ca.vertcat(*housing)))
        values.extend(region_loads(contacts, side))
        values.extend(contacts[contact_name(side, g), "ball"][1] for g in TIPS)
    if velocities is not None:
        for side in SIDES:
            for tip in GRIP_TIPS:
                pair = contact_name(side, tip), "ball"
                n = contacts[pair][2]
                rel = velocities[pair]
                values.append(rel - n * ca.dot(rel, n))
    if friction is not None:
        for side in SIDES:
            for tip in GRIP_TIPS:
                values.append(friction[contact_name(side, tip), "ball"])
    return ca.vertcat(*values)


class _StepMap:
    """Evaluate a sparse Jacobian with CasADi-owned inputs and outputs.

    Function.buffer() exposes a raw callback borrowing external memory. On
    long multi-process fits that path has failed inside the native evaluator.
    A regular mapped call owns the results until the copy below completes.
    Only nonzeros cross the Python boundary. The dense blocks are per thread
    and are consumed by the implicit solve before the next call.
    """

    def __init__(self, jacobian, shape, widths):
        n, width = shape
        self.shape = shape
        self.widths = widths
        self.mapped = jacobian.map(n, "serial")
        if self.mapped.size_in(0) != (width, n):
            raise ArithmeticError("Unexpected contact input shape")
        self.blocks = []
        self.indices = []
        for i, k in enumerate(widths):
            layout = jacobian.sparsity_out(i)
            if layout.shape != (k, width):
                raise ArithmeticError("Unexpected contact derivative shape")
            # Structural zeros remain zero on every reuse. Every stored entry
            # is overwritten, including numerical zeros after separation.
            self.indices.append(np.asarray(layout.find(), dtype=np.intp))
            self.blocks.append(np.zeros((n, k * width)))

    def linearize(self, inputs, *params):
        *outputs, residual = self.mapped(inputs.T, *params)
        if not np.max(np.abs(residual.full())) < 1e-4:
            raise ContactEquilibriumError(
                "Launch equilibrium mismatch in forward sensitivity"
            )
        n, width = self.shape
        for value, block, columns in zip(
            outputs, self.blocks, self.indices, strict=True
        ):
            block[:, columns] = value.nz[:].full().reshape(n, len(columns))
        # CasADi packs each per-step derivative in column-major order.
        return tuple(
            block.reshape(n, width, k).transpose(0, 2, 1)
            for block, k in zip(self.blocks, self.widths, strict=True)
        )


@dataclass(frozen=True)
class _Coefficients:
    """Bind one physical domain without learning its parameters.

    The dense vector is a second argument of the CasADi function. The
    Jacobian still differentiates only the state, controls and accelerations.
    """

    mass: np.ndarray | ca.SX
    inertia: np.ndarray | ca.SX
    armature: np.ndarray | ca.SX
    damping: np.ndarray | ca.SX
    kp: np.ndarray | ca.SX
    kv: np.ndarray | ca.SX
    limit: np.ndarray | ca.SX
    law: np.ndarray | ca.SX

    @classmethod
    def from_model(cls, m, ids):
        return cls(
            m.body_mass[:, None],
            m.body_inertia.T,
            m.dof_armature[:, None],
            m.dof_damping[:, None],
            m.actuator_gainprm[:, :1],
            -m.actuator_biasprm[:, 2:3],
            m.actuator_forcerange[:, 1:2],
            np.array([_pair_law(m, a, b) for a, b in ids]).T,
        )

    def packed(self):
        values = np.concatenate([v.ravel(order="F") for v in vars(self).values()])
        if not np.isfinite(values).all():
            raise ValueError("Invalid contact parameters")
        return ca.DM(values)

    def symbols(self):
        parts = [ca.SX.sym(k, *v.shape) for k, v in vars(self).items()]
        return _Coefficients(*parts), ca.vertcat(*(ca.vec(part) for part in parts))


def _structure(m, pairs, ids, sliding, compact):
    # Include all fixed inputs to the link recursion, balance, contact
    # geometry and update. Ball and pad radii belong to the contact law.
    geom = np.unique(ids)
    fixed = (
        m.body_parentid,
        m.body_jntadr,
        m.body_dofadr,
        m.jnt_qposadr,
        m.jnt_dofadr,
        m.jnt_type,
        m.jnt_axis,
        m.body_pos,
        m.body_quat,
        m.body_ipos,
        m.body_iquat,
        m.opt.gravity,
        m.geom_bodyid[geom],
        m.geom_pos[geom],
        m.geom_quat[geom],
        m.geom_type[geom],
        m.geom_size[geom, 1:],
    )
    return (
        m.nq,
        m.nv,
        m.nu,
        m.nbody,
        m.opt.timestep,
        bool(np.any(m.dof_damping)),
        sliding,
        compact,
        tuple(pairs),
        tuple(ids),
        tuple((v.shape, v.tobytes()) for v in fixed),
    )


class ContactPrograms:
    """Share symbolic graphs and thread-local scratch space in one fit.

    Pass a common instance to contact tangents within a worker. Each
    simulator retains its own dynamics values and native MuJoCo data.
    The pool is released with the worker's last tangent.
    """

    def __init__(self):
        self._compiled = {}

    def bind(self, model, pairs, omitted, velocities, *, friction=False):
        ids = [(model.geom(a).id, model.geom(b).id) for a, b in pairs]
        key = (
            _structure(model, pairs, ids, velocities is not None, bool(omitted)),
            friction,
        )
        coeff = _Coefficients.from_model(model, ids)
        argument = coeff.packed()
        if key not in self._compiled:
            params, theta = coeff.symbols()
            self._compiled[key] = ContactTangent._compile(
                model, pairs, omitted, velocities, params, theta, friction=friction
            )
        return self._compiled[key], argument


@dataclass
class _Program:
    value: ca.Function
    jacobian: ca.Function
    widths: tuple
    buffers: local


class ContactTangent:
    """Differentiate native traces from a validated LaunchAdjoint.

    With compact=True, use a smaller derivative graph only when the native
    contact mask excludes the palm and phalanges throughout the trace. All
    contact pairs remain enabled in the simulation. The graph still evaluates
    all tip gaps, housing clearances, and requested relative velocities.
    """

    def __init__(
        self, simulator, *, sliding=False, compact=False, programs=None, friction=False
    ):
        m = simulator.model
        form = shot_form(m)
        if form not in MULTI_FINGER:
            raise ValueError("Contact sensitivities require a multi-finger court")
        velocities = {} if sliding or friction else None
        self._series = (
            FrictionSeries if friction else SlidingSeries if sliding else ContactSeries
        )
        pairs = launch_pairs(form)
        self._skipped = 0
        skip = set()
        if compact:
            self._simulator = simulator
            skip = {
                (contact_name(side, part), "ball")
                for side in SIDES
                for part in (*PALM, *PHALANGES)
            }
            self._skipped = sum(1 << i for i, pair in enumerate(pairs) if pair in skip)
            pairs = [p for p in pairs if p not in skip]
        self._programs = programs
        self._nx, self._nu, self._nv = m.nq + m.nv, m.nu, m.nv
        self._dt = m.opt.timestep
        if programs is None:
            self._args = ()
            program = self._compile(m, pairs, skip, velocities, None, friction=friction)
        else:
            program, coefficients = programs.bind(
                m, pairs, skip, velocities, friction=friction
            )
            self._args = (coefficients,)
        self._value = program.value
        self._jacobian = program.jacobian
        self._widths = program.widths
        self._buffers = program.buffers

    @staticmethod
    def _compile(m, pairs, skip, velocities, params, *extra, friction=False):
        trial = {} if friction else None
        x, u, a, residual, step, _, contacts = _implicit_step(
            m, pairs, velocities=velocities, params=params, friction=trial
        )
        if skip:
            # Only the normal loads of palm and phalanx patches enter the
            # readout. Absent contacts have zero force and zero derivative.
            contacts.update({p: (0,) for p in skip})
        measurements = _readout(contacts, velocities, trial)
        inputs = ca.vertcat(x, u, a)
        # Eliminate common subexpressions on the small step graph, before
        # expanding its million-operation Jacobian. Doing this after expansion
        # can fail inside CasADi 3.7.2 during compilation or later evaluation.
        outputs = ca.cse([residual, step, measurements])
        widths = tuple(y.numel() for y in outputs)
        args = [inputs, *extra]
        value = ca.Function("contact_series", args, [ca.densify(outputs[-1])])
        jacobians = [ca.jacobian(y, inputs) for y in outputs]
        jacobians.append(ca.densify(outputs[0]))
        jacobian = ca.Function("contact_linearization", args, jacobians)
        return _Program(value, jacobian, widths, local())

    def _inputs(self, trace):
        n = len(trace.steps)
        if (
            n == 0
            or trace.states.shape != (n + 1, self._nx)
            or trace.steps.shape != (n, self._nx + self._nu + self._nv)
        ):
            raise ValueError("Expected a single launch trace")
        if self._widths[0] == self._nv:
            return trace.steps
        # Solver acceleration determines contact loads. Euler also solves
        # for the effective acceleration in the presence of passive damping.
        effective = np.diff(trace.states[:, -self._nv :], axis=0) / self._dt
        return np.concatenate((trace.steps, effective), axis=1)

    def _needs_full(self, trace):
        if not self._skipped:
            return False
        if trace.contacts.shape != (len(trace.steps),):
            raise ValueError("Expected one contact mask per native timestep")
        active = int(np.bitwise_or.reduce(trace.contacts, initial=0))
        return bool(self._skipped & active)

    @cached_property
    def _full(self):
        return ContactTangent(
            self._simulator,
            sliding=self._series is SlidingSeries,
            friction=self._series is FrictionSeries,
            programs=self._programs,
        )

    def measure(self, trace: Trace):
        if self._needs_full(trace):
            return self._full.measure(trace)
        return self._series.unpack(
            self._value(self._inputs(trace).T, *self._args).full().T
        )

    def clear_workspace(self):
        """Discard this thread's mapped functions while the graph is live.

        In a worker sharing a program, another tangent may already have
        released these maps. Subsequent calls lazily rebuild them.
        """
        for slot in ("full", "tail"):
            if hasattr(self._buffers, slot):
                delattr(self._buffers, slot)

    def _operators(self, inputs):
        # Cache one full workspace and at most one shorter tail per thread.
        slot = "full" if len(inputs) == _CHUNK else "tail"
        work = getattr(self._buffers, slot, None)
        if work is None or work.shape != inputs.shape:
            work = _StepMap(self._jacobian, inputs.shape, self._widths)
            setattr(self._buffers, slot, work)
        balance, step, contact = work.linearize(inputs, *self._args)
        # F(x,u,a) = 0 implies da/d(x,u) = -F_a^{-1} F_(x,u).
        split = self._nx + self._nu
        acceleration = np.linalg.solve(balance[:, :, split:], -balance[:, :, :split])

        def substitute(y):
            return y[:, :, :split] + y[:, :, split:] @ acceleration

        return substitute(step), substitute(contact)

    def push(self, trace: Trace, controls, *, initial=None):
        """Return derivatives of all states and pre-step measurements.

        controls[t, j, k] perturbs target j at tick t in direction k.
        Optional initial[:, k] perturbs the initial state in that direction.
        The active set is the one reached by the native simulation.
        """
        if self._needs_full(trace):
            return self._full.push(trace, controls, initial=initial)
        log = self._inputs(trace)
        controls = np.asarray(controls, dtype=np.float64)
        if (
            controls.ndim != 3
            or controls.shape[:2] != (len(log), self._nu)
            or not controls.shape[2]
            or not np.isfinite(controls).all()
        ):
            raise ValueError("Expected finite per-step control directions")
        count = controls.shape[2]
        state = np.empty((len(log) + 1, self._nx, count))
        readings = np.empty((len(log), self._widths[-1], count))
        if initial is not None and (
            np.shape(initial) != state[0].shape or not np.isfinite(initial).all()
        ):
            raise ValueError("Invalid initial-state directions")
        state[0] = 0 if initial is None else initial
        xu = np.empty((self._nx + self._nu, count))
        # Bound temporary memory even when many calibration worlds run at once.
        for offset in range(0, len(log), _CHUNK):
            steps, observations = self._operators(log[offset : offset + _CHUNK])
            for t, (step, observe) in enumerate(
                zip(steps, observations, strict=True), offset
            ):
                xu[: self._nx] = state[t]
                xu[self._nx :] = controls[t]
                np.matmul(observe, xu, out=readings[t])
                np.matmul(step, xu, out=state[t + 1])
        return state, self._series.unpack(readings)
