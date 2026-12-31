"""Differentiate a late pickup adjustment on the G1's two arms.

Reuse the full noisy prefix. At tick 60 its gain is fixed. The second
readout at pose 132 is requantized on every proposed trajectory. Its
derivative is zero inside a sensor cell. Check directions only while
both the encoder cells and the contact sequence stay unchanged.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import cache
from types import SimpleNamespace

import numpy as np
import torch
from fit_g1_early_support import bounded_direction, start
from g1_contact_loss import NormalEquations, contact_results
from g1_early_loss import best_floor, support_span
from g1_prepared_support import SPAN
from g1_rise_loss import drive_demand
from g1_wrist_trials import reset
from scipy.interpolate import BSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.scene import SPEED
from embodiedforge.basketball.wrist_feedback import LIMIT_RAD

# Selected once from the training split by close approaches, low fingertip
# load and late plate contacts. Always regenerate the entire noise batch.
PROFILES = {
    "stress": (
        (31, 4),
        (74, 0),
        (398, 15),
        (763, 10),
        (933, 10),
        (1025, 10),
        (1941, 5),
    ),
    "regular": (
        (3085, 18),
        (3998, 25),
        (4498, 26),
        (4995, 23),
        (5195, 24),
        (6765, 26),
    ),
    "normal": (
        (213, 1),
        (346, 12),
        (525, 3),
        (574, 19),
        (618, 2),
        (618, 25),
        (634, 5),
        (653, 17),
        (834, 5),
        (859, 4),
        (894, 19),
        (909, 15),
        (974, 19),
        (1074, 24),
        (1102, 6),
        (1102, 25),
        (1230, 15),
        (1257, 18),
        (1289, 13),
        (1291, 22),
        (1346, 1),
        (1346, 2),
        (1469, 16),
        (1665, 17),
        (1689, 1),
        (1689, 27),
        (1697, 14),
        (1774, 15),
        (2642, 11),
        (2789, 17),
        (2790, 21),
        (2965, 19),
        (2981, 5),
        (3250, 13),
        (3517, 25),
        (3622, 26),
        (3662, 17),
        (3829, 7),
        (3966, 23),
        (4026, 15),
        (4029, 3),
        (4174, 16),
        (4262, 21),
        (4385, 21),
        (4453, 23),
        (4571, 22),
        (4709, 19),
        (4834, 22),
        (4870, 25),
        (5297, 21),
        (5437, 14),
        (5590, 13),
        (5818, 11),
        (5899, 7),
        (5974, 1),
        (5974, 27),
        (6509, 9),
        (6854, 19),
        (6873, 1),
        (6882, 25),
        (6938, 5),
        (7137, 3),
        (7205, 25),
        (7229, 18),
        (7249, 22),
        (7269, 12),
        (7286, 9),
        (7505, 19),
        (7718, 17),
        (7730, 17),
        (8054, 13),
        (8129, 3),
        (8458, 23),
        (8502, 13),
        (8566, 17),
        (8674, 15),
        (8857, 17),
    ),
    "extra": (
        (8, 23),
        (21, 3),
        (22, 27),
        (23, 5),
        (38, 13),
        (97, 25),
        (116, 5),
        (184, 13),
        (258, 25),
        (282, 5),
        (426, 1),
        (439, 26),
        (460, 18),
        (475, 23),
        (490, 24),
        (552, 1),
        (630, 1),
        (650, 1),
        (657, 5),
        (750, 13),
        (780, 25),
        (828, 25),
        (854, 9),
        (862, 1),
        (898, 14),
        (966, 13),
        (1099, 13),
        (1126, 3),
        (1131, 17),
        (1187, 13),
        (1242, 13),
        (1244, 21),
        (1277, 18),
        (1417, 2),
        (1421, 19),
        (1436, 21),
        (1468, 23),
        (1472, 21),
        (1534, 5),
    ),
    "hard": (
        (23, 4),
        (81, 25),
        (178, 13),
        (194, 2),
        (194, 15),
        (194, 27),
        (288, 9),
        (302, 9),
        (302, 14),
        (302, 17),
        (302, 23),
        (302, 27),
        (351, 11),
        (375, 7),
        (386, 5),
        (418, 12),
        (430, 11),
        (466, 4),
        (563, 6),
        (571, 21),
        (607, 3),
        (607, 27),
        (626, 17),
        (691, 8),
        (691, 24),
        (705, 14),
        (775, 21),
        (787, 3),
        (790, 13),
        (862, 4),
        (862, 25),
        (887, 27),
        (895, 27),
        (904, 2),
        (929, 3),
        (946, 2),
        (946, 5),
        (962, 11),
        (974, 1),
    ),
    "tight": (
        (36, 1),
        (36, 16),
        (44, 8),
        (47, 14),
        (79, 8),
        (83, 16),
        (99, 13),
        (99, 17),
        (143, 15),
        (147, 8),
        (242, 23),
        (319, 25),
        (375, 12),
        (375, 19),
        (375, 23),
        (402, 25),
        (415, 1),
        (415, 3),
        (567, 13),
        (715, 23),
    ),
}
CASES = tuple((k, i, j) for k, slots in PROFILES.items() for i, j in slots)

FOLLOW = 25
# Increase the arm envelope as the clearance and support losses sharpen.
# Each stage starts at the last accepted parameters of the preceding stage.
STAGES = ((15, 0.018, 0.00061), (13, 0.026, 0.00016), (17, LIMIT_RAD, 0.000079))


@cache
def design():
    begin = grip.WRIST.start - grip.PREPARED_SUPPORT.start
    n = SPAN - begin
    ticks = np.arange(n)
    knots = [-1.0] * 4 + [2, 5, 9, 15, 22, 30, 40, 51, 61, 71] + [n] * 4
    spline = BSpline(knots, np.eye(len(knots) - 4), 3)(ticks)[:, 1:-1]
    w = np.minimum((ticks + 1) / 2.8, (n - ticks) / 12).clip(0, 1)
    spline *= (w * w * (3 - 2 * w))[:, None]
    basis = np.zeros((SPAN + FOLLOW, 29, 14 * spline.shape[1]))
    basis[begin:SPAN, 15:] = np.einsum("tk,ij->tikj", spline, np.eye(14)).reshape(
        n, 14, -1
    )
    return basis


class Shot:
    def __init__(self, programs, entry, source, teacher, actor):
        self.entry = entry
        self.teacher = teacher
        self.projection = actor.lift_feedback.projection[1:].detach().numpy().T
        factor = 1
        tag, i, j = entry
        trial = reset(tag, i)
        self.factor = factor
        m, x, u, angles, reading = start(source, trial, factor, guard_lift=True)
        self.sim = LaunchAdjoint(m)
        self.pad = ContactTangent(
            self.sim, compact=True, sliding=True, friction=True, programs=programs
        )
        self.initial = x[j]
        self.obs = angles[j]
        self.support = teacher.support_action(self.obs)
        self.reading = reading(j, self.support[:, 12:])
        self.u = u + self.support[:SPAN]
        pre = self.sim.forward(self.initial, self.u.repeat(factor, axis=0))
        self.readback = self.means(pre.states)[: grip.WRIST.width]
        observed = (
            torch.as_tensor(self.readback[None]) - actor.center[:, : grip.WRIST.width]
        )
        scaled = (observed / grip.RESOLUTION_RAD).round() * grip.RESOLUTION_RAD
        self.amount = float(
            actor.wrist_feedback.gain(scaled, actor.support_feedback).item()
        )
        if not 0 < self.amount <= 1:
            raise ValueError(f"Expected an active training sample at {entry}")
        self.u = np.vstack(
            [
                self.u,
                self.reading.targets
                + teacher.early_action(self.means(pre.states))[:FOLLOW],
            ]
        )
        tr = self.sim.forward(self.initial, self.u.repeat(factor, axis=0))
        np.testing.assert_array_equal(tr.states[: len(pre.states)], pre.states)
        c = self.pad.measure(tr)
        span = support_span(c.tip_normal_n, factor, continuous=True)
        self.old = SimpleNamespace(
            state=tr.states,
            span=span,
            force=c.tip_normal_n,
            clearance_mm=1000 * c.housing_m,
            slip=c.slip_m_s[span],
            floor=best_floor(c.tip_normal_n, factor),
            cmd=self.u,
            observation=reading,
        )
        self.old.projection = self.projection
        self.old.means = self.means(tr.states)
        self.old.offset = len(self.reading.prefix)

    def means(self, state):
        read = self.reading
        need = grip.LIFT.windows * grip.SAMPLES - len(read.prefix)
        observed = state[self.factor :: self.factor, 7:36][:need, grip.JOINTS]
        return grip.means(
            np.concatenate((read.prefix, observed)) + read.noise,
            windows=grip.LIFT.windows,
        )

    def run(self, z, linear, stage, *, basis=None, surface=None):
        f = self.factor
        basis = design() if basis is None else basis
        ctrl = (self.u + self.amount * (basis @ z)).repeat(f, axis=0)
        incoming = self.sim.forward(self.initial, ctrl[: f * SPAN])
        obs = self.means(incoming.states)
        np.testing.assert_array_equal(obs[: grip.WRIST.width], self.readback)
        ctrl[f * SPAN :] = (
            self.reading.targets + self.teacher.early_action(obs)[:FOLLOW]
        ).repeat(f, axis=0)
        u = self.sim.forward(self.initial, ctrl)
        r = u.states
        c = self.pad.measure(u)
        if linear:
            du = (self.amount * basis).repeat(f, axis=0)
            dx, dc = self.pad.push(u, du)
        else:
            du = np.empty((*ctrl.shape, 0))
            dx = np.empty((*r.shape, 0))
            dc = type(c)(*(np.empty((*v.shape, 0)) for v in vars(c).values()))
        loss, stats = score(
            self.sim.model, self.old, r, ctrl, c, dx, du, dc, obs, f, stage
        )
        if surface is not None:
            gap = surface(loss, model=self.sim.model, states=r, directions=dx, factor=f)
            stats = np.append(stats, gap)
        return (loss, stats), np.r_[
            u.contacts.astype(object), np.rint(obs * 1e6).astype(int)
        ]


def score(model, old, r, u, c, dx, du, dc, observed, f, stage):
    n = du.shape[-1]
    loss = NormalEquations(n)
    g, dg = c.housing_m * 1e3, dc.housing_m * 1e3
    if stage == 0:
        for level, w in (
            (0.73, 0.18),
            (0.42, 0.059),
            (0.24, 0.013),
            (0.162, 0.003),
            (0.08, 0.0013),
            (0.018, 0.00043),
        ):
            loss.add(level - g, w, -dg, positive=True)
    elif stage == 1:
        for level, w in (
            (0.73, 0.18),
            (0.42, 0.059),
            (0.28, 0.012),
            (0.21, 0.003),
            (0.146, 0.00135),
            (0.105, 0.00059),
            (0.047, 0.000086),
        ):
            loss.add(level - g, w, -dg, positive=True)
    else:
        for level, w in (
            (0.73, 0.18),
            (0.42, 0.059),
            (0.28, 0.012),
            (0.21, 0.003),
            (0.185, 0.00104),
            (0.146, 0.00045),
            (0.127, 0.000235),
            (0.102, 0.000119),
            (0.051, 0.000051),
        ):
            loss.add(level - g, w, -dg, positive=True)
        # Hold a larger shell margin after the catch before the lift.
        late = slice(
            (89 - grip.PREPARED_SUPPORT.start) * f,
            (142 - grip.PREPARED_SUPPORT.start) * f,
        )
        for level, w in (
            (0.5, 0.0034),
            (0.395, 0.00112),
            (0.346, 0.00048),
            (0.31, 0.000187),
            (0.264, 0.000084),
        ):
            loss.add(level - g[late, 0], w, -dg[late, 0], positive=True)
        loss.add(0.201 - g[late, 1], 0.00041, -dg[late, 1], positive=True)
        for level, w in (
            (0.4, 0.00124),
            (0.323, 0.00044),
            (0.284, 0.00015),
            (0.211, 0.000075),
        ):
            loss.add(level - g[:, 0], w, -dg[:, 0], positive=True)
    forces, df = c.tip_normal_n, dc.tip_normal_n
    span = old.span
    tips, dt = c.tips_m[span, :, :3] * 1000, dc.tips_m[span, :, :3] * 1000
    if stage == 0:
        for level, w in (
            (0.48, 0.19),
            (0.32, 0.055),
            (0.236, 0.022),
            (0.185, 0.0085),
            (0.14, 0.0022),
            (0.112, 0.00041),
        ):
            loss.add(level - forces[span], w, -df[span], positive=True)
    elif stage == 1:
        for level, w in (
            (0.48, 0.19),
            (0.32, 0.055),
            (0.236, 0.022),
            (0.203, 0.0068),
            (0.17, 0.0021),
            (0.16, 0.00086),
            (0.131, 0.000156),
        ):
            loss.add(level - forces[span], w, -df[span], positive=True)
    else:
        for level, w in (
            (0.48, 0.19),
            (0.32, 0.055),
            (0.236, 0.022),
            (0.203, 0.0068),
            (0.17, 0.0021),
            (0.16, 0.00086),
            (0.157, 0.000117),
            (0.131, 0.000040),
        ):
            loss.add(level - forces[span], w, -df[span], positive=True)
    loss.add(tips + 0.057, 0.016, dt, positive=True)
    loss.add(tips + 0.019, 0.003, dt, positive=True)
    loss.add(tips - 0.005, 0.00053, dt, positive=True)
    loss.add(-tips - 0.95, 0.035, -dt, positive=True)
    loss.add(np.minimum(old.force * 0.93, 1.15) - forces, 0.22, -df, positive=True)
    loss.add(forces - 21, 0.46, df, positive=True)
    loss.add(forces - 23.3, 0.105, df, positive=True)
    loss.add(3.0 - c.hand_n, 0.35, -dc.hand_n, positive=True)
    loss.add(21.0 - c.foot_n, 0.9, -dc.foot_n, positive=True)
    rate, slope = drive_demand(model, r, dx, u, du)
    loss.cap(rate, 0.902, 0.01, slope)
    loss.cap(rate, 0.946, 0.002, slope)
    loss.cap(r[:, 49:78] / SPEED, 0.84, 0.014, dx[:, 49:78] / SPEED[:, None])
    speed, dv = c.slip_m_s[span], dc.slip_m_s[span]
    magnitude = np.sqrt((speed * speed).sum(-1) + 0.002**2)
    ds = np.einsum("...i,...ij->...j", speed / magnitude[..., None], dv)
    path = magnitude.sum(0) * 2 / f
    before = np.sqrt((old.slip**2).sum(-1) + 0.002**2).sum(0) * 2 / f
    loss.add(path - before - 0.16, 0.062, ds.sum(0) * 2 / f, positive=True)
    loss.add(magnitude - 0.092, 0.009, ds, positive=True)
    delta = r - old.state
    for k, a, b in [
        (slice(36, 39), 0.0018, 0.000034),
        (slice(78, 81), 0.071, 0.0018),
        (slice(81, 84), 0.63, 0.018),
        (slice(7, 36), 0.00285, 0.00022),
        (slice(49, 78), 0.272, 0.016),
    ]:
        loss.add(delta[:, k], a, dx[:, k])
        loss.add(delta[SPAN * f, k], b * 1.25, dx[SPAN * f, k])
        loss.add(delta[-1, k], b * 1.5, dx[-1, k])
    size = grip.LIFT.windows * grip.SAMPLES
    e = np.zeros((size, grip.CHANNELS))
    de = np.zeros((*e.shape, n))
    e[old.offset :] = delta[f::f, 21:36][: size - old.offset]
    de[old.offset :] = dx[f::f, 21:36][: size - old.offset]
    q = e.reshape(grip.LIFT.windows, grip.SAMPLES, grip.CHANNELS).mean(1).ravel()
    dq = (
        de.reshape(grip.LIFT.windows, grip.SAMPLES, grip.CHANNELS, n)
        .mean(1)
        .reshape(len(q), n)
    )
    loss.add(q, 0.00024, dq)
    proj = old.projection
    proj = proj / np.linalg.norm(proj, axis=1)[:, None]
    loss.add(proj @ q, 0.00014, proj @ dq)
    for k, w in enumerate((0.0024, 0.0009, 0.000285)):
        loss.add(
            np.diff(u[::f][:SPAN] - old.cmd[:SPAN], n=k, axis=0),
            w,
            np.diff(du[::f][:SPAN], n=k, axis=0),
        )
    loss.loss /= f
    loss.gram /= f
    loss.gradient /= f
    return loss, np.array(
        [
            g.min(),
            best_floor(forces, f),
            forces[span].min(),
            abs(rate).max(),
            forces.max(),
            path.max(),
            np.linalg.norm(delta[-1, 36:39]) * 1000,
            np.sqrt(np.mean((observed - old.means) ** 2)) * 1e6,
            np.max(abs(observed - old.means)) * 1e6,
            np.max(abs(u[::f] - old.cmd)) * 1e3,
        ]
    )


def evaluate(pool, shots, z, linear, stage):
    result = NormalEquations(len(z) if linear else 0)
    stats = []
    contacts = []
    for (part, r), trace in contact_results(
        pool, lambda s: s.run(z, linear, stage), shots
    ):
        result.loss += part.loss
        result.gradient += part.gradient
        result.gram += part.gram
        stats.append(r)
        contacts.append(trace)
    return result, np.stack(stats), np.stack(contacts)


def summary(s):
    return dict(
        shots=len(s),
        contacts=int((s[:, 0] <= 0).sum()),
        weak=int((s[:, 1] <= 0.1).sum()),
        min_gap_mm=float(s[:, 0].min()),
        min_six_n=float(s[:, 1].min()),
        max_demand=float(s[:, 3].max()),
        peak_tip_n=float(s[:, 4].max()),
        max_slip_mm=float(s[:, 5].max()),
        max_shift_mm=float(s[:, 6].max()),
        max_delta_rad=float(s[:, 9].max() * 0.001),
    )


def check(pool, shots, z, stage):
    checks = []
    rng = np.random.default_rng(71105)
    ref, _, mask = evaluate(pool, shots, z, True, stage)
    for _ in range(6):
        p = rng.normal(size=len(z))
        p /= np.linalg.norm(p)
        for h in (3.0e-8, 6.0e-9, 1.0e-9, 2.0e-10):
            a, _, i = evaluate(pool, shots, z - p * h, False, stage)
            b, _, j = evaluate(pool, shots, z + p * h, False, stage)
            if np.array_equal(i, mask) and np.array_equal(j, mask):
                break
        else:
            continue
        diff = (b.loss - a.loss) / (2 * h)
        d = 2 * ref.gradient @ p
        error = abs(d - diff) / max(abs(d), abs(diff), 1)
        checks.append(
            dict(
                step=h,
                analytic=float(d),
                native=float(diff),
                relative_error=float(error),
            )
        )
        if len(checks) == 2:
            break
    if len(checks) != 2 or max(v["relative_error"] for v in checks) > 3.0e-4:
        raise ArithmeticError(f"Wrist derivative check failed {checks}")
    return checks


def pulse(params, *, basis=None):
    raw = (design() if basis is None else basis) @ params
    begin = grip.WRIST.start - grip.PREPARED_SUPPORT.start
    if (
        not np.isfinite(raw).all()
        or np.any(raw[:begin])
        or np.any(raw[SPAN:])
        or np.any(raw[:, : grip.WRIST.first_motor])
        or abs(raw).max() > LIMIT_RAD + 1e-12
    ):
        raise ArithmeticError("Invalid arm update")
    return np.clip(raw[begin:SPAN, grip.WRIST.first_motor :], -LIMIT_RAD, LIMIT_RAD)


def optimize(shots, probes, z, stages, *, workers, verify, summarize):
    """Use the same bounded line search for plate and visible-surface losses."""
    history = []

    def record(stage, step, loss, states, scale=0.0):
        row = dict(
            stage=stage,
            step=step,
            loss=float(loss.loss),
            scale=scale,
            **summarize(states),
        )
        print(row, flush=True)
        history.append(dict(**row, parameters=z.tolist()))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        before = verify(pool, probes, z, 0)
        for stage, (count, limit, damping) in enumerate(stages):
            best, s, _ = evaluate(pool, shots, z, False, stage)
            record(stage, 0, best, s)
            for k in range(count):
                base, _, _ = evaluate(pool, shots, z, True, stage)
                if not np.isclose(base.loss, best.loss, rtol=1.0e-8):
                    raise ArithmeticError("Inconsistent linearized cost")
                for _ in range(4):
                    h = base.gram + np.diag(damping * (np.diag(base.gram) + 1e6))
                    step = bounded_direction(h, base.gradient, z, limit=limit)
                    for gain in [1.0, 0.6, 0.36, 0.18, 0.09, 0.03, 0.009]:
                        cand = np.clip(z + gain * step, -limit, limit)
                        try:
                            val, r, _ = evaluate(pool, shots, cand, False, stage)
                        except UnsupportedContact:
                            continue
                        if val.loss < best.loss * (1 - 1.0e-8):
                            break
                    else:
                        damping *= 11
                        continue
                    z = cand
                    best = val
                    s = r
                    record(stage, k + 1, best, s, gain)
                    damping = np.clip(
                        damping * (0.45 if gain >= 0.59 else 1.65), 2.0e-7, 3.0
                    )
                    break
                else:
                    break
        after = verify(pool, probes, z, len(stages) - 1)
    return z, dict(
        cases=tuple(s.entry for s in shots),
        stages=stages,
        history=history,
        checks=dict(before=before, after=after),
    )


@torch.no_grad()
def fit(source, teacher, actor, *, workers):
    programs = ContactPrograms()
    shots = [Shot(programs, e, source, teacher, actor) for e in CASES]
    probes = [next(s for s in shots if s.entry[0] == tag) for tag in PROFILES]
    z, report = optimize(
        shots,
        probes,
        np.zeros(design().shape[-1]),
        STAGES,
        workers=workers,
        verify=check,
        summarize=summary,
    )
    return pulse(z), report
