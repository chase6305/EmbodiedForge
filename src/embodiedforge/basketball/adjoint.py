"""Analytic, piecewise-smooth step adjoints for the G1 launch.

MuJoCo advances the state. We differentiate the converged acceleration
equations on the observed contact branch using implicit differentiation.
The only admissible contacts here are sole/plane and pad/ball. The separate
basket evaluation runs the full native model without this restriction.
"""

from dataclasses import dataclass
from functools import cached_property

import casadi as ca
import mujoco as mj
import numpy as np
from casadi import DM, SX, cross, dot
from casadi import vertcat as cat

from .scene import BODY_CLEARANCE, build_scene, launch_pairs, shot_form


def _rotation(q):
    q = q / ca.norm_2(q)
    v = ca.skew(q[1:])
    return DM.eye(3) + 2 * (q[0] * v + v @ v)


def _free_step(q, v, dt):
    w = v[3:]
    theta = ca.sqrt(dot(w, w) + 1.0e-30)
    t = 0.5 * dt * theta
    b = ca.sin(t) / theta * w
    R = q[3:7]
    qn = ca.cos(t) * R + cat(-dot(R[1:], b), R[0] * b + cross(R[1:], b))
    return cat(q[:3] + dt * v[:3], qn / ca.norm_2(qn))


def _links(m, q, v, a, *, params=None):
    """World-frame twists, accelerations and wrenches with body-local origins."""
    null = DM.zeros(3)
    origin = [null]
    frames = [DM.eye(3)]
    omega = [null]
    vel = [null]
    acc = [null]
    alpha = [null]
    force = [null]
    torque = [null]
    axes = [null]
    for i in range(1, m.nbody):
        j = m.body_jntadr[i]
        p = m.body_parentid[i]
        h = m.jnt_qposadr[j]
        k = m.jnt_dofadr[j]
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            position = q[h : h + 3]
            R = _rotation(q[h + 3 : h + 7])
            V = v[k : k + 3]
            W = R @ v[k + 3 : k + 6]
            A = a[k : k + 3]
            T = R @ a[k + 3 : k + 6]
            axis = null
        else:
            offset = frames[p] @ DM(m.body_pos[i])
            position = origin[p] + offset
            S = ca.skew(DM(m.jnt_axis[j]))
            U = frames[p] @ _rotation(DM(m.body_quat[i]))
            axis = U @ DM(m.jnt_axis[j])
            R = U @ (DM.eye(3) + ca.sin(q[h]) * S + (1 - ca.cos(q[h])) * (S @ S))
            V = vel[p] + cross(omega[p], offset)
            A = (
                acc[p]
                + cross(alpha[p], offset)
                + cross(omega[p], cross(omega[p], offset))
            )
            W = omega[p] + axis * v[k]
            T = alpha[p] + axis * a[k] + cross(omega[p], axis * v[k])
        c = R @ DM(m.body_ipos[i])
        inertia = _rotation(DM(m.body_iquat[i]))
        moments = DM(m.body_inertia[i]) if params is None else params.inertia[:, i]
        mass = m.body_mass[i] if params is None else params.mass[i]
        inertia = R @ (inertia @ ca.diag(moments) @ inertia.T) @ R.T
        F = mass * (A + cross(T, c) + cross(W, cross(W, c)) - DM(m.opt.gravity))
        L = inertia @ T + cross(W, inertia @ W) + cross(c, F)
        origin.append(position)
        frames.append(R)
        axes.append(axis)
        omega.append(W)
        vel.append(V)
        alpha.append(T)
        acc.append(A)
        force.append(F)
        torque.append(L)
    return origin, frames, axes, vel, omega, force, torque


def _pair_law(m, g1, g2):
    """Effective constants of the native contact, before pose dependence."""
    b1, b2 = m.geom_bodyid[[g1, g2]]
    r1, r2 = m.geom_size[[g1, g2], 0]
    mu = max(m.geom_friction[g1, 0], m.geom_friction[g2, 0])
    mix = m.geom_solmix[[g1, g2]]
    if min(mix) <= 0 or m.geom_priority[g1] != m.geom_priority[g2]:
        raise ValueError(
            "Expected positive mixing weights and equal contact priorities"
        )
    tc, ratio = np.average(m.geom_solref[[g1, g2]], weights=mix, axis=0)
    d0, dmax, width, mid, power = np.average(
        m.geom_solimp[[g1, g2]], weights=mix, axis=0
    )
    if not 0 < mid < 1 or power != 2 or tc < 2 * m.opt.timestep or ratio <= 0:
        raise ValueError("Unsupported soft-constraint parameters")
    K = 1 / (dmax * tc * ratio) ** 2
    B = 2 / (dmax * tc)
    diag = m.body_invweight0[b1, 0] + m.body_invweight0[b2, 0]
    return r1, r2, mu, d0, dmax, width, mid, K, B, diag


def _contacts(
    m,
    v,
    a,
    origin,
    frames,
    vel,
    omega,
    force,
    torque,
    pairs=None,
    *,
    velocities=None,
    params=None,
    friction=None,
):
    """Project each relative acceleration onto its isotropic elliptic cone."""
    null = DM.zeros(3)
    contacts = {}
    if pairs is None:
        pairs = launch_pairs(shot_form(m))
    for slot, (a1, a2) in enumerate(pairs):
        g1, g2 = m.geom(a1).id, m.geom(a2).id
        b1, b2 = m.geom_bodyid[[g1, g2]]
        r1, r2, mu, d0, dmax, width, mid, K, B, diag = (
            _pair_law(m, g1, g2)
            if params is None
            else ca.vertsplit(params.law[:, slot])
        )
        C2 = origin[b2] + frames[b2] @ DM(m.geom_pos[g2])
        if a1 == "floor":
            n = DM([0.0, 0.0, 1.0])
            gap = C2[2] - r2
        else:
            C1 = origin[b1] + frames[b1] @ DM(m.geom_pos[g1])
            if m.geom_type[g1] == mj.mjtGeom.mjGEOM_CAPSULE:
                axis = frames[b1] @ _rotation(DM(m.geom_quat[g1]))[:, 2]
                half = m.geom_size[g1, 1]
                C1 += ca.fmin(half, ca.fmax(-half, dot(C2 - C1, axis))) * axis
            elif m.geom_type[g1] != mj.mjtGeom.mjGEOM_SPHERE:
                raise ValueError(f"Unsupported hand contact geometry {a1}")
            dr = C2 - C1
            n = dr / ca.norm_2(dr)
            gap = ca.norm_2(dr) - r1 - r2
        point = C2 - (r2 + 0.5 * gap) * n
        v1 = vel[b1] + cross(omega[b1], point - origin[b1])
        v2 = vel[b2] + cross(omega[b2], point - origin[b2])
        rel = v2 - v1
        if velocities is not None:
            # Material velocities at the very same solver point. A centre
            # difference alone would also count no-slip rolling as sliding.
            velocities[a1, a2] = rel
        # For a quadratic impedance ramp the pieces meet at (mid, mid)
        # with the same slope. A lower midpoint lets the fingertip soften
        # near separation while keeping the loaded part of the curve stiff.
        x = ca.fmin(1, -gap / width)
        up = (1 / mid) * x * x
        down = 1 - (1 / (1 - mid)) * (1 - x) ** 2
        imp = d0 + (dmax - d0) * ca.if_else(x < mid, up, down)
        D = imp / (1 - imp) / diag
        # J a - a_ref in world coordinates. Contact Jacobians are evaluated
        # at the current positions, so only v is varied to compute J a.
        z = ca.jtimes(rel, v, a) + B * rel + K * imp * gap * n
        zn = dot(n, z)
        t = z - n * zn
        norm = ca.sqrt(dot(t, t) + 1.0e-28)
        scale = (mu * norm - zn) / (1 + mu**2)
        value = ca.if_else(
            zn >= mu * norm,
            null,
            ca.if_else(mu * zn + norm <= 0, -z, scale * (n - mu * t / norm)),
        )
        f = ca.if_else(gap < 0, D * value, null)
        contacts[a1, a2] = (dot(n, f), gap, n)
        if friction is not None:
            # The unconstrained soft force would be -D*z. Stick when
            # -D*zn >= D*||t||/mu. Their difference still has a slope on
            # the sliding branch, where ||Ft||/(mu*Fn) is identically one.
            friction[a1, a2] = ca.if_else(
                gap < 0, cat(dot(n, f), -D * zn, D * norm / mu), null
            )
        force[b1] += f
        torque[b1] += cross(point - origin[b1], f)
        force[b2] -= f
        torque[b2] -= cross(point - origin[b2], f)
    return contacts


def _clearance(m, q, origin, frames):
    """Distance to the nearest wrist or torso capsule, or the head sphere."""
    gaps = []
    for name in BODY_CLEARANCE:
        geom = m.geom(name)
        body = int(m.geom_bodyid[geom.id])
        center = origin[body] + frames[body] @ DM(geom.pos)
        offset = q[36:39] - center
        if m.geom_type[geom.id] == mj.mjtGeom.mjGEOM_CAPSULE:
            axis = frames[body] @ _rotation(DM(geom.quat))[:, 2]
            along = ca.fmin(geom.size[1], ca.fmax(-geom.size[1], dot(axis, offset)))
            offset -= along * axis
        elif m.geom_type[geom.id] != mj.mjtGeom.mjGEOM_SPHERE:
            raise ValueError(f"Unsupported clearance geometry {name}")
        gaps.append(ca.norm_2(offset) - geom.size[0] - m.geom("ball").size[0])
    distance = ca.mmin(cat(*gaps))
    return ca.Function(
        "gap", [q], [distance, ca.densify(ca.gradient(distance, q))], {"cse": True}
    )


def _balance(m, a, origin, frames, axes, force, torque, *, params=None):
    """Reduce body wrenches to generalized forces, accumulating into the lists."""
    out = (DM(m.dof_armature) if params is None else params.armature) * a
    for i in range(m.nbody - 1, 0, -1):
        p = m.body_parentid[i]
        k = m.body_dofadr[i]
        if p == 0:
            out[k : k + 6] += cat(force[i], frames[i].T @ torque[i])
        else:
            out[k] += dot(torque[i], axes[i])
            force[p] += force[i]
            torque[p] += torque[i] + cross(origin[i] - origin[p], force[i])
    return out


def _equilibrium(
    m, q, v, u, a, pairs, effective=None, *, velocities=None, params=None, friction=None
):
    """Recursive Newton-Euler balance F(q,v,u,a)=0 including contact loads."""
    origin, frames, axes, vel, omega, force, torque = _links(m, q, v, a, params=params)
    if effective is not None:
        # MuJoCo solves contacts with qacc = a, then integrates with z
        # satisfying (M + dt D) z = M a. The *unloaded* inverse dynamics
        # gives M(q) times a vector without forming a dense symbolic M.
        unloaded = _balance(
            m, a, origin, frames, axes, force.copy(), torque.copy(), params=params
        )
        damping = DM(m.dof_damping) if params is None else params.damping
        implicit = (
            ca.jtimes(unloaded, a, effective - a) + m.opt.timestep * damping * effective
        )
    contacts = _contacts(
        m,
        v,
        a,
        origin,
        frames,
        vel,
        omega,
        force,
        torque,
        pairs,
        velocities=velocities,
        params=params,
        friction=friction,
    )
    out = _balance(m, a, origin, frames, axes, force, torque, params=params)
    kp = DM(m.actuator_gainprm[:, 0]) if params is None else params.kp
    kv = -DM(m.actuator_biasprm[:, 2]) if params is None else params.kv
    lim = DM(m.actuator_forcerange[:, 1]) if params is None else params.limit
    servo = kp * (u - q[7:36]) - kv * v[6:35]
    bias = ca.fmin(lim, ca.fmax(-lim, servo))
    residual = out - cat(DM.zeros(6), bias, DM.zeros(6))
    if effective is not None:
        residual = cat(residual + damping * v, implicit)
    return residual, _clearance(m, q, origin, frames), contacts


def _implicit_step(m, pairs, *, velocities=None, params=None, friction=None):
    """Share one contact law and integration rule across both derivative modes."""
    q = SX.sym("q", m.nq)
    v = SX.sym("v", m.nv)
    u = SX.sym("u", m.nu)
    a = SX.sym("a", m.nv)
    effective = SX.sym("effective", m.nv) if np.any(m.dof_damping) else None
    f, clearance, contacts = _equilibrium(
        m,
        q,
        v,
        u,
        a,
        pairs,
        effective,
        velocities=velocities,
        params=params,
        friction=friction,
    )
    dt = m.opt.timestep
    vn = v + dt * (a if effective is None else effective)
    if effective is not None:
        a = cat(a, effective)
    qn = cat(
        _free_step(q[:7], vn[:6], dt),
        q[7:36] + dt * vn[6:35],
        _free_step(q[36:], vn[35:], dt),
    )
    g = cat(qn, vn)
    x = cat(q, v)
    return x, u, a, f, g, clearance, contacts


def _compile(m, pairs):
    """Build a pair of reusable double-precision vector-Jacobian products."""
    x, u, a, f, g, clearance, _ = _implicit_step(m, pairs)
    seed = SX.sym("seed", x.numel())
    lam = SX.sym("lambda", a.numel())
    b = ca.jtimes(g, cat(x, a), seed, True)
    c = ca.jtimes(f, cat(x, u), lam, True)
    log = cat(x, u, a)
    # FunctionBuffer uses column-major storage. Reading the matrix into a
    # row-major NumPy array directly yields the transpose for the solve.
    lin = ca.Function(
        "linearize",
        [log, seed],
        [ca.densify(ca.jacobian(f, a)), ca.densify(b), ca.densify(f)],
        {"cse": True},
    )
    pull = ca.Function("pullback", [log, lam], [ca.densify(c)], {"cse": True})
    return lin, pull, clearance


class UnsupportedContact(ValueError):
    """A candidate trajectory left the supported contact modes."""


@dataclass(frozen=True)
class Trace:
    states: np.ndarray  # Includes the initial state
    steps: np.ndarray  # (q, v, u, acceleration) before each integration
    contacts: np.ndarray  # Active pair mask, used to audit finite differences


class LaunchAdjoint:
    """A native forward engine and batched analytic reverse-mode operations."""

    @classmethod
    def build(cls, source=None, *, physics="mujoco", threads=1, **scene):
        if physics not in ("mujoco", "mjbatch"):
            raise ValueError("Use mujoco or mjbatch for the G1 launch")
        model = build_scene(source, contact_counts=physics == "mjbatch", **scene)
        return cls(model, threads=threads, batched=physics == "mjbatch")

    def __init__(self, model, *, threads=1, batched=False):
        if type(threads) is not int or threads < 1:
            raise ValueError("Expected a positive worker count")
        m = self.model = model
        if (
            (m.nq, m.nv, m.nu, m.nbody) != (43, 41, 29, 32)
            or m.opt.integrator != mj.mjtIntegrator.mjINT_EULER
            or m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
            or m.opt.impratio != 1
            or m.opt.gravity[2] >= 0
            or np.any(m.jnt_pos)
            or np.any(m.dof_frictionloss)
            or np.any(m.dof_damping < 0)
            or (
                np.any(m.dof_damping)
                and m.opt.disableflags
                & (mj.mjtDisableBit.mjDSBL_EULERDAMP | mj.mjtDisableBit.mjDSBL_DAMPER)
            )
            or m.neq
            or np.any(m.jnt_margin)
        ):
            raise ValueError("The launch adjoint requires the G1 basketball scene")
        self.data = mj.MjData(m)
        pairs = launch_pairs(shot_form(m))
        self._pair_count = len(pairs)
        if self._pair_count > 64:
            raise ValueError("Launch contact mask exceeds 64 bits")
        dtype = np.uint64 if self._pair_count > 16 else np.uint16
        self._pairs = np.zeros((m.ngeom, m.ngeom), dtype=dtype)
        for i, (first, second) in enumerate(pairs):
            g1, g2 = m.geom(first).id, m.geom(second).id
            self._pairs[g1, g2] = self._pairs[g2, g1] = 1 << i
        self._pair_names = pairs
        self._implicit_damping = bool(np.any(m.dof_damping))
        self.threads = threads
        self._mapped = None
        self._batch_type = None
        self._batch = None
        if batched:
            from mjbatch import Batch

            if m.nsensordata != 1 + self._pair_count:
                raise ValueError("Missing launch contact sensors for mjbatch")
            self._batch_type = Batch

    def forward_batch(self, initial, commands):
        """Keep one tape per launch, independent of the reusable native buffers."""
        m = self.model
        n = m.nq + m.nv
        if (
            commands.ndim != 3
            or not commands.shape[0]
            or not commands.shape[1]
            or commands.shape[2] != m.nu
            or initial.shape != (len(commands), n)
            or not np.isfinite(initial).all()
            or not np.isfinite(commands).all()
        ):
            raise ValueError(
                "Expected finite batches of initial states and joint commands"
            )
        if self._batch_type is None:
            traces = [
                self.forward(x, u) for x, u in zip(initial, commands, strict=True)
            ]
            return Trace(
                *(
                    np.stack([getattr(t, name) for t in traces])
                    for name in ("states", "steps", "contacts")
                )
            )
        count, horizon, _ = commands.shape
        if self._batch is None or self._batch.num_sims != count:
            self._batch = self._batch_type(
                m, count, num_threads=min(self.threads, count)
            )
            self._fields = tuple(
                self._batch.bind(k)
                for k in ("qpos", "qvel", "ctrl", "qacc", "sensordata", "warning")
            )
        batch = self._batch
        q, v, u, a, sensors, warnings = self._fields
        batch.reset()
        q[:], v[:] = initial[:, : m.nq], initial[:, m.nq :]
        states = np.empty((count, horizon + 1, n))
        steps = np.empty((count, horizon, n + m.nu + m.nv))
        found = np.empty((count, horizon, m.nsensordata))
        states[:, 0] = initial
        for k in range(horizon):
            u[:] = commands[:, k]
            batch.step()
            # With forward=False, derived fields still refer to the input
            # pose of this substep, exactly as after a native mj_step.
            states[:, k + 1, : m.nq] = q
            states[:, k + 1, m.nq :] = v
            steps[:, k, -m.nv :] = a
            found[:, k] = sensors
        if warnings.any() or not np.isfinite(states).all():
            raise ArithmeticError("mjbatch reported an invalid launch state")
        steps[:, :, :n] = states[:, :-1]
        steps[:, :, n : n + m.nu] = commands
        joints = states[:, :-1, 7:36]
        bounds = m.jnt_range[1:30]
        limits = ((joints < bounds[:, 0]) | (joints > bounds[:, 1])).any(axis=2)
        pairs = found[:, :, 1:]
        unexpected = (pairs.sum(2) != found[:, :, 0]) | (pairs > 1).any(2)
        if (limits | unexpected).any():
            row, k = np.argwhere(limits | unexpected)[0]
            raise UnsupportedContact(
                f"Unsupported contact or joint limit in mjbatch row {row} at step {k}"
            )
        # Double precision loses low bits when the high finger bits are set.
        bits = np.left_shift(1, np.arange(self._pair_count, dtype=self._pairs.dtype))
        mask = pairs.astype(self._pairs.dtype) @ bits
        return Trace(states, steps, mask)

    def forward(self, state, commands) -> Trace:
        m, d = self.model, self.data
        n = m.nq + m.nv
        if (
            state.shape != (n,)
            or commands.ndim != 2
            or commands.shape[1] != m.nu
            or len(commands) == 0
            or not np.isfinite(commands).all()
            or not np.isfinite(state).all()
        ):
            raise ValueError(
                "Expected a finite initial state and a non-empty sequence of 29 PD targets"
            )
        mj.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = state[: m.nq], state[m.nq :]
        states = np.empty((len(commands) + 1, n))
        steps = np.empty((len(commands), n + m.nu + m.nv))
        contacts = np.empty(len(commands), dtype=self._pairs.dtype)
        states[0] = state
        steps[:, n : n + m.nu] = commands
        for k, cmd in enumerate(commands):
            d.ctrl[:] = cmd
            mj.mj_step(m, d)
            geoms = d.contact.geom
            mask = self._pairs[geoms[:, 0], geoms[:, 1]]
            if d.nefc != 3 * d.ncon or (mask == 0).any():
                extra = [
                    (
                        m.geom(a).name or m.body(m.geom_bodyid[a]).name,
                        m.geom(b).name or m.body(m.geom_bodyid[b]).name,
                    )
                    for a, b in geoms[mask == 0]
                ]
                raise UnsupportedContact(
                    f"Unsupported contact or joint limit at launch step {k}, "
                    f"pairs {extra}, extra constraint rows {d.nefc - 3 * d.ncon}"
                )
            contacts[k] = mask.sum()
            steps[k, -m.nv :] = d.qacc
            states[k + 1, : m.nq] = d.qpos
            states[k + 1, m.nq :] = d.qvel
        steps[:, :n] = states[:-1]
        return Trace(states, steps, contacts)

    @cached_property
    def _reverse(self):
        # The pressure optimizer propagates forward directions only. Avoid
        # constructing a second set of large CasADi graphs for every world
        # in those workers. Keep the VJP pair together for reverse sweeps.
        return _compile(self.model, self._pair_names)

    @property
    def clearance(self):
        return self._reverse[2]

    def _functions(self, count):
        linearize, pullback, _ = self._reverse
        if count == 1:
            return linearize, pullback
        if self._mapped is None or self._mapped[0] != count:
            workers = min(count, self.threads)
            mode = ("thread", workers) if workers > 1 else ("serial",)
            self._mapped = (
                count,
                linearize.map(count, *mode),
                pullback.map(count, *mode),
            )
        return self._mapped[1:]

    def backward_batch(self, trace, gradient, acceleration_gradient=None):
        """Sweep backwards in time, solving all independent worlds at each tick."""
        m = self.model
        n = m.nq + m.nv
        if gradient.shape != trace.states.shape or not np.isfinite(gradient).all():
            raise ValueError("Expected a finite gradient for each state")
        count, horizon, width = trace.steps.shape
        if acceleration_gradient is not None and (
            acceleration_gradient.shape != (count, horizon, m.nv)
            or not np.isfinite(acceleration_gradient).all()
        ):
            raise ValueError("Expected a finite gradient for each solver acceleration")
        du = np.empty((count, horizon, m.nu))
        f_lin, f_pull = self._functions(count)
        lin, linearize = f_lin.buffer()
        pull, pullback = f_pull.buffer()
        extra = m.nv if self._implicit_damping else 0
        unknowns = m.nv + extra
        log = np.empty((count, width + extra))
        adj = np.array(gradient[:, -1], dtype=np.float64, copy=True, order="C")
        transposed = np.empty((count, unknowns, unknowns))
        b = np.empty((count, n + unknowns))
        c = np.empty((count, n + m.nu))
        f = np.empty((count, unknowns))
        lam = np.empty_like(f)
        lin.set_arg(0, memoryview(log))
        lin.set_arg(1, memoryview(adj))
        lin.set_res(0, memoryview(transposed))
        lin.set_res(1, memoryview(b))
        lin.set_res(2, memoryview(f))
        pull.set_arg(0, memoryview(log))
        pull.set_arg(1, memoryview(lam))
        pull.set_res(0, memoryview(c))
        for k in range(horizon - 1, -1, -1):
            log[:, :width] = trace.steps[:, k]
            if self._implicit_damping:
                log[:, width:] = (
                    trace.states[:, k + 1, m.nq :] - trace.states[:, k, m.nq :]
                ) / m.opt.timestep
            linearize()
            if not np.max(np.abs(f)) < 1e-4:
                raise ArithmeticError(f"Launch equilibrium mismatch at step {k}")
            if acceleration_gradient is not None:
                # Direct loss on the constraint solve, before implicit damping.
                # The integrated acceleration, when present, follows qacc.
                b[:, n : n + m.nv] += acceleration_gradient[:, k]
            # Explicit trailing axis keeps batched vector solves consistent
            # across NumPy 1.x and 2.x.
            lam[:] = np.linalg.solve(transposed, b[:, n:, None])[:, :, 0]
            pullback()
            adj[:] = gradient[:, k] + b[:, :n] - c[:, :n]
            du[:, k] = -c[:, n:]
        return adj, du
