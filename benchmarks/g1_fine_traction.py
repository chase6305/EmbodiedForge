"""Join the end of the lift to a low-slip release on the physical motor clock.

The seven commands after the final sensor window are already queued before
launch inference. They are shared constants in the lift graph. A second
constant pulse in the launch graph continues them. There is no late input,
new actuator or change to the simulated contacts.
"""

import g1_substep_release as rs
import numpy as np
import torch
from fit_g1_substep_release import audit
from g1_contact_loss import contact_results
from g1_fine_flight import clearance as rim_clearance
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand
from scipy.interpolate import BSpline
from scipy.linalg import null_space

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive import HANDOFF_LIMIT_RAD, HANDOFF_STEPS
from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.finger_loads import PUSH, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SPEED

FIRST = grip.READOUT + 1
PREFIX = grip.START - FIRST
STEPS = PREFIX + rs.WINDOW
STOP = PREFIX + HANDOFF_STEPS
PUSH_END = PUSH[1] - FIRST
JOINTS = (15, 18, 20, 21, 22, 23, 24, 25, 27, 28)
FIELDS = (
    "drift",
    "effort",
    "foot",
    "pair",
    "load",
    "gap",
    "arm",
    "again",
    "rebound",
    "path",
    "mean",
    "speed",
    "peak",
    "margin",
    "reference",
)


def initial_weights(actor):
    return np.vstack(
        (
            actor.palm_feedback.lift.detach().cpu().numpy()[-PREFIX:],
            actor.handoff_wave.detach().cpu().numpy(),
        )
    )


def validate(wave, initial):
    """Check shape, actuator support and both output envelopes before export."""
    if (
        wave.shape != (STEPS, 29)
        or initial.shape != (STOP, 14)
        or not np.isfinite(wave).all()
        or not np.isfinite(initial).all()
        or wave[STOP - 1 :].any()
        or wave[:, np.setdiff1d(np.arange(29), JOINTS)].any()
        or wave[:PREFIX, 24].any()
        or np.max(abs(wave)) > 0.04
    ):
        raise ValueError("Invalid release window or actuator")
    values = initial + wave[:STOP, 15:]
    if (
        np.max(abs(values[:PREFIX])) > 0.05
        or np.max(abs(values[PREFIX:])) > HANDOFF_LIMIT_RAD
    ):
        raise ValueError("Invalid lift or handoff envelope")


@torch.no_grad()
def install(actor, wave):
    validate(wave, initial_weights(actor))
    actor.palm_feedback.lift[-PREFIX:] += torch.from_numpy(wave[:PREFIX, 15:])
    actor.install_handoff_wave(
        actor.handoff_wave.detach().cpu().numpy() + wave[PREFIX:STOP, 15:]
    )
    actor.palm_feedback.validate()


def make_basis(initial):
    """Use denser wrist knots during the burst of tangential acceleration."""
    validate(np.zeros((STEPS, 29)), initial)
    family = []
    for j in JOINTS:
        if j < 22:
            inner = [0, 6, 10, 13, 16, 19, 21, 23, 25, 29, 36, 45]
        elif j in (27, 28):
            inner = [
                -6,
                -4,
                -2,
                0,
                2,
                4,
                7,
                10,
                13,
                15,
                17,
                19,
                21,
                23,
                25,
                27,
                29,
                31,
                33,
                35,
                37,
                39,
                41,
                43,
                46,
                49,
                53,
            ]
        else:
            inner = [
                -5,
                -3,
                0,
                3,
                7,
                11,
                14,
                17,
                20,
                23,
                26,
                29,
                32,
                35,
                38,
                41,
                44,
                48,
                53,
            ]
        start = -PREFIX - 1 if j != 24 else -1
        knots = [start] * 4 + [t for t in inner if t > start] + [HANDOFF_STEPS - 1] * 4
        b = BSpline(knots, np.eye(len(knots) - 4), 3)(
            np.arange(start + 1, HANDOFF_STEPS)
        )[:, 1:-1]
        a = np.zeros((STEPS, 29, b.shape[1]))
        a[start + 1 + PREFIX : STOP, j] = (
            b
            * np.clip(
                (0.103 - abs(initial[start + 1 + PREFIX :, j - 15])) / 0.008, 0, 1
            )[:, None]
        )
        family.append(a[:, :, np.any(a != 0, axis=(0, 1))])
    return np.concatenate(family, axis=-1)


def symmetric(c, w, bound, s, J):
    """Keep the slopes on both sides, including at an initially zero pulse."""
    c.hinge(w - bound, s, J, bound + 0.0001)
    c.hinge(-w - bound, s, -J, bound + 0.0001)


def add_sliding(cost, c, dc, f, slice_, scale, goals):
    """Use relative material velocity on both fingers, in each native substep.

    Keep the full push in the objective even when an individual load is low.
    The force-weighted mean includes the derivative of total impulse.
    """
    section = (slice_, 1, slice(2))
    p = c.tip_normal_n[section]
    dp = dc.tip_normal_n[section]
    vel = c.slip_m_s[section]
    dv = dc.slip_m_s[section]
    v = np.sqrt(np.sum(vel**2, axis=-1) + 0.0003**2)
    derivative = np.einsum("...i,...ij->...j", vel / v[..., None], dv)
    total = p.sum() + 1e-8
    weighted = (v * p).sum() / total
    dw = ((v - weighted)[..., None] * dp + derivative * p[..., None]).sum(
        (0, 1)
    ) / total
    ms = 1000 * DT / f
    distance = ms * v.sum(0)
    dd = ms * derivative.sum(0)
    cost.add(distance - goals[0], 0.0038 / scale, dd, positive=True)
    cost.add(np.array([weighted - goals[1]]), 0.000079 / scale, dw[None], positive=True)
    cost.add(v - goals[2], 0.00175 * np.sqrt(f) / scale, derivative, positive=True)
    return np.linalg.norm(vel, axis=-1).sum(0) * ms, weighted


def unload_penalty(cost, force, dforce, gaps, dgaps, *, scale=0.000026):
    """Keep the next contact clear when the guide hand becomes unloaded.

    Force can vanish while a compliant fingertip still overlaps the ball.
    Require a small load on the preceding sample or an open gap on the
    next one. The signed residual a + b - hypot(a,b) has the sign of a
    conjunction of positive deficits. It can move a separated finger
    even when the contact solver's force derivative is zero.
    """
    a = 0.115 - force[:-1, None]
    b = 2.2 * (0.044 - gaps[1:] * 1000.0)
    length = np.sqrt(a * a + b * b + 1e-12)
    jac = -(1.0 - a / length)[..., None] * dforce[:-1, None]
    jac -= 2200.0 * (1.0 - b / length)[..., None] * dgaps[1:]
    cost.hinge(a + b - length, scale, jac, 0.21)


class Release(rs.HandoffRelease):
    """One perturbed native world starting at the incoming pose at FIRST."""

    equations = Local
    gain = 0.94
    drift = 0.76

    def __init__(self, source, record, factor, programs, *, finish=False):
        rows = record["launch"].copy().reshape(1)
        rows["state"][0] = record["state"]
        self.factor = factor
        self.rows = rows
        self.gate = np.ones(len(rows))
        self.commands = record["ctrl"][None]
        self.sim = LaunchAdjoint(rs.native_model(source, rows, factor))
        self.tangent = ContactTangent(
            self.sim, compact=True, programs=programs, friction=True
        )
        # Bind symbolic programs before starting worker threads.
        self.clearance = rs.ArmClearance(self.sim.model)
        # A new phalanx contact may require the unabridged derivative graph.
        _ = self.tangent._full
        q = self.sim.forward(
            rows[0]["state"][1:], self.commands[0].repeat(factor, axis=0)
        )
        m = self.sim.model
        self.old = q.states
        self.radius = BALL_RADIUS + rows["shift"][0, 0] * 0.001
        self.start_margin, _ = rim_clearance(
            rows["crossing"][0] - rows["target"][0],
            rows["horizontal_velocity"][0],
            rows["apex_m"][0],
            self.radius,
        )
        np.testing.assert_allclose(
            self.old[PREFIX * factor],
            record["launch"]["state"][1:],
            rtol=1e-7,
            atol=3e-8,
        )
        kp = m.actuator_gainprm[:, 0] / m.actuator_forcerange[:, 1]
        kv = m.actuator_biasprm[:, 2] / m.actuator_forcerange[:, 1]
        self.nominal = (q.steps[:, 84:113] - q.states[:-1, 7:36]) * kp + q.states[
            :-1, 49:78
        ] * kv
        self.oldforce = self.tangent.measure(q).tip_normal_n
        self.finish = finish
        if finish:
            # Leave room to move a poor arc. Keep an already central
            # crossing close to the incoming throw after pickup training.
            self.drift = 0.46 + 6.0 * np.clip((0.009 - self.start_margin) / 0.011, 0, 1)
            self.gain = 1.21

    def score(self, cost, model, row, trace, dx, du, c, dc, f):
        x = trace.states
        a, da = drive_demand(model, x, dx, trace.steps[:, 84:113], du)
        # The release state determines the free trajectory on the solver clock.
        xy, dxy, apex, dapex = rs.free_flight(x[-1], dx[-1], DT / f)
        gap, dgap = rim_clearance(xy - row["target"], x[-1, 78:80], apex, self.radius)
        jac = dgap[:2] @ dxy + dgap[2:4] @ dx[-1, 78:80] + dgap[4] * dapex
        bound = min(0.0038, self.start_margin + 0.00095)
        for border, slope in (
            (0.004, 0.0000025),
            (bound, 0.00000065),
            (min(0.00095, bound), 1.25e-7),
        ):
            cost.hinge(np.atleast_1d(border - gap), slope, -jac[None], 0.004)
        if self.finish:
            cost.hinge(np.atleast_1d(0.00245 - gap), 1.45e-7, -jac[None], 0.006)
            cost.add(xy - row["target"], 0.000019, dxy)
        cost.add(xy - row["crossing"], 0.0000045 * self.drift, dxy)
        cost.limit(xy - row["crossing"], 0.0011, 2e-6 * self.drift, dxy, 0.0018)
        cost.add(np.array([apex - row["apex_m"]]), 0.000067 * self.drift, dapex[None])
        cost.add(
            x[-1, 78:80] - row["horizontal_velocity"],
            0.00031 * self.drift,
            dx[-1, 78:80],
        )
        for z, width, margin in (
            (0.96, 0.00035, 0.043),
            (0.979, 0.000045, 0.036),
            (0.989, 0.0000036, 0.026),
            (0.993, 0.00000081, 0.021),
        ):
            cost.limit(a, z, width, da, margin)
        if self.finish:
            # Keep yaw effort close to each incoming trajectory as the
            # wrist turns. The neighbouring samples share the same limit.
            t = FIRST + np.arange(len(a)) / f
            focus = np.clip((12.0 - abs(t - 246.0)) / 7.0, 0.0, 1.0)
            nominal = abs(self.nominal[:, 28])
            for floor, extra, scale in (
                (0.922, 0.005, 2.35e-6),
                (0.943, 0.010, 6.87e-7),
            ):
                bound = np.maximum(floor, nominal + extra)
                ceiling = np.minimum(0.987, bound + 0.054 * (1.0 - focus))
                cost.limit(a[:, 28], ceiling, scale, da[:, 28], 0.074)
        # Penalize excursions on individual joints, even below the global peak.
        limit = np.maximum(0.91, abs(self.nominal) + 0.0075)
        cost.limit(a, limit, 0.00023, da, 0.044)
        cost.limit(a, np.maximum(0.951, limit + 0.003), 0.000026, da, 0.037)
        cost.limit(a, np.maximum(0.972, limit + 0.004), 0.0000039, da, 0.022)
        # Keep load on the old terminal samples. A premature release must not
        # remove expensive sliding samples from the loss.
        tail = slice(PUSH_END * f, (PUSH_END + 9) * f)
        mask = self.oldforce[tail, 1, :2] > THRESHOLD_N
        v = c.slip_m_s[tail, 1, :2]
        dv = dc.slip_m_s[tail, 1, :2]
        cost.add(v[mask], 0.0028 * np.sqrt(f), dv[mask])
        cost.add(
            c.tip_normal_n[tail, 1, :2] - self.oldforce[tail, 1, :2],
            0.074,
            dc.tip_normal_n[tail, 1, :2],
        )
        cost.add(
            c.tip_normal_n[: PUSH_END * f, 1, :2]
            - self.oldforce[: PUSH_END * f, 1, :2],
            0.112,
            dc.tip_normal_n[: PUSH_END * f, 1, :2],
        )
        cost.add(x[-1, 81:84] - self.old[-1, 81:84], 0.016, dx[-1, 81:84])
        arm, darm = self.clearance(x, dx)
        cost.hinge(0.00131 - arm, 0.0000025, -darm, 0.00043)
        cost.hinge(15 - c.foot_n, 0.095, -dc.foot_n, 8.0)
        cost.hinge(c.sole_m + 0.000016, 0.0000009, dc.sole_m, 0.00004)
        cost.hinge(0.00071 - c.housing_m, 0.0000065, -dc.housing_m, 0.00078)
        cost.limit(
            x[:, 49:78] / SPEED, 0.944, 0.00019, dx[:, 49:78] / SPEED[:, None], 0.055
        )
        sl = slice(0, PUSH_END * f)
        travel, speed = add_sliding(cost, c, dc, f, sl, self.gain, (4.8, 0.08, 0.14))
        p = c.tip_normal_n[sl, 1, :2]
        dp = dc.tip_normal_n[sl, 1, :2]
        for z, scale, tol in (
            (1.1, 0.018, 1.0),
            (0.56, 0.0032, 0.63),
            (0.313, 0.00032, 0.46),
            (0.166, 0.000087, 0.17),
            (0.154, 0.0000064, 0.107),
            (0.130, 0.0000019, 0.086),
        ):
            cost.hinge(z - p, scale, -dp, tol)
        if self.finish:
            # Maintain index-finger pressure through the end of the lift.
            # This interval ends before the launch graph can issue a command.
            prefix = slice(0, PREFIX * f)
            index = p[prefix, 0]
            jac = dp[prefix, 0]
            for floor, width in (
                (0.276, 1.83e-6),
                (0.244, 4.15e-7),
                (0.222, 1.14e-7),
                (0.206, 5.2e-8),
            ):
                cost.hinge(floor - index, width, -jac, 0.096)
            cost.hinge(0.145 - p, 1.57e-6, -dp, 0.116)
            cost.hinge(0.122 - p, 4.9e-7, -dp, 0.105)
            cost.hinge(c.tip_normal_n[:, 1] - 36.0, 0.00175, dc.tip_normal_n[:, 1], 3.0)
            stop = (PUSH_END + 8) * f
            cost.hinge(
                -c.tips_m[:stop, 1, :2] - 0.00108,
                1.18e-7,
                -dc.tips_m[:stop, 1, :2],
                0.00010,
            )
        g = c.tips_m[sl, 1, :2]
        dg = dc.tips_m[sl, 1, :2]
        cost.hinge(g + 0.000095, 0.00000044, dg, 0.00013)
        cost.hinge(c.tip_normal_n[:, 1] - 30.8, 0.061, dc.tip_normal_n[:, 1], 4.0)
        cost.hinge(c.tip_normal_n[:, 1] - 34.4, 0.0068, dc.tip_normal_n[:, 1], 2.5)
        cost.hinge(
            5.4 - p[(17 + PREFIX) * f : (34 + PREFIX) * f],
            0.12,
            -dp[(17 + PREFIX) * f : (34 + PREFIX) * f],
            6.0,
        )
        cost.hinge(9.0 - p[(34 + PREFIX) * f :], 0.084, -dp[(34 + PREFIX) * f :], 6.0)
        # Limit soft overlap through the last loaded samples too.
        end = (PUSH_END + 9) * f
        gap_tip = c.tips_m[:end, 1, :2]
        dg_tip = dc.tips_m[:end, 1, :2]
        cost.hinge(-gap_tip - 0.001065, 0.00000028, -dg_tip, 0.00017)
        cost.hinge(-gap_tip - 0.00118, 0.00000011, -dg_tip, 0.00019)
        # The guide hand must unload once, without a second push.
        guide = c.hand_n[PREFIX * f :, 0]
        dguide = dc.hand_n[PREFIX * f :, 0]
        transfer = slice(18 * f, 25 * f)
        sample = slice((PREFIX + 18) * f, (PREFIX + 25) * f)
        fingers = [REGIONS.index(name) for name in ("ring", "little")]
        unload_penalty(
            cost,
            guide[transfer],
            dguide[transfer],
            c.tips_m[sample, 0][:, fingers],
            dc.tips_m[sample, 0][:, fingers],
            scale=0.000009 if self.finish and f == 4 else 0.000026,
        )
        seg = np.arange(round(18.25 * f), 25 * f)
        cost.hinge(
            guide[seg] - guide[seg - 1] - 0.045,
            0.0026,
            dguide[seg] - dguide[seg - 1],
            0.52,
        )
        late = round((20.5 if f == 2 else 21.5) * f)
        cost.hinge(guide[late : 25 * f] - 0.06, 0.0012, dguide[late : 25 * f], 0.36)
        cost.hinge(0.15 - guide[: 18 * f], 0.0025, -dguide[: 18 * f], 0.81)
        active = guide > 1e-6
        again = active & (np.cumsum(active & np.r_[True, ~active[:-1]]) > 1)
        if again.any():
            if self.finish:
                # Aim just beyond zero on the current active contact branch.
                # Actual force and release are recomputed by the solver.
                cost.add(guide[again] + 0.006, 4.1e-6, dguide[again])
            else:
                cost.add(guide[again], 0.00026, dguide[again])
        return (
            1000 * np.linalg.norm(xy - row["crossing"]),
            abs(a).max(),
            c.foot_n.min(),
            p.min(),
            p.max(),
            g.max() * 1000,
            arm.min() * 1000,
            again.any(),
            guide[again].max(initial=0),
            travel.max(),
            travel.mean(),
            speed * 1000,
            c.tip_normal_n[:, 1].max(),
            1e3 * gap,
            1e3 * self.start_margin,
        )


def objective(pool, worlds, w, B, initial, linear):
    if not linear:
        B = B[..., :0]
    cost = Local(B.shape[-1])
    values = []
    for loss, stats in contact_results(
        pool, lambda world: world.evaluate(w, B, linearize=linear), worlds
    ):
        cost.add_world(loss)
        values.append(stats)
    a = np.concatenate(values)
    n = len(a)
    a = dict(zip(FIELDS, a.T, strict=True))
    symmetric(cost, initial[:PREFIX] + w[:PREFIX, 15:], 0.04983, 5e-7, B[:PREFIX, 15:])
    cost.limit(
        initial[PREFIX:] + w[PREFIX:STOP, 15:],
        0.104965,
        8e-7,
        B[PREFIX:STOP, 15:],
        0.01,
    )
    symmetric(cost, w[:STOP, 15:], 0.025, 0.000026 / np.sqrt(n), B[:STOP, 15:])
    v = np.pad(w[:STOP, 15:], ((1, 1), (0, 0)))
    t = np.pad(B[:STOP, 15:], ((1, 1), (0, 0), (0, 0)))
    symmetric(cost, np.diff(v, axis=0), 0.014, 2.6e-5 / np.sqrt(n), np.diff(t, axis=0))
    for i, s in enumerate((0.00092, 0.00064, 0.00034)):
        cost.add(np.diff(w, n=i, axis=0), s / np.sqrt(n), np.diff(B, n=i, axis=0))
    return cost, dict(
        loss=cost.loss / n,
        shots=n,
        path=a["path"].mean(),
        mean=a["mean"].mean(),
        speed=a["speed"].mean(),
        max_travel=a["path"].max(),
        min_pair=a["pair"].min(),
        peak=a["peak"].max(),
        gap=a["gap"].max(),
        risk=int((a["margin"] <= 0).sum()),
        new=int(((a["margin"] <= 0) & (a["reference"] > 0)).sum()),
        worst_mm=a["margin"].min(),
        max_mm=a["drift"].max(),
        avg_mm=a["drift"].mean(),
        max_effort=a["effort"].max(),
        min_foot=a["foot"].min(),
        min_arm=a["arm"].min(),
        weak=int((a["pair"] <= 0.1).sum()),
        again=int(a["again"].sum()),
        sat=int((a["effort"] >= 1).sum()),
        max_wave=abs(w).max(),
    )


def crossing_step_allowed(before, after, *, finish):
    """Bound movement of the intersection with the hoop plane, in mm.

    An incoming rim deficit may already exceed the normal first-step bound.
    In that case allow the clearance correction and a millimetre of margin.
    Require progress on the worst crossing to use this extra range. Keep a
    separate mean bound so a bad throw cannot pull the whole batch along.
    """
    upper = max(3.7, before["max_mm"] * 1.25)
    if finish:
        # "new" is measured against the original throw. A marginal shot
        # rescued in an earlier iteration can still regress without changing
        # that counter, so compare the number at risk to the last accepted step.
        if after["avg_mm"] > 2.35 or after["risk"] > before["risk"]:
            return False
        if after["worst_mm"] > before["worst_mm"]:
            upper = max(upper, 1.0 - before["worst_mm"])
        upper = min(6.5, upper)
    return after["max_mm"] <= upper


def free_directions(initial, wave, basis):
    """Hold nearly full motor samples fixed while retaining smooth splines."""
    values = initial + wave[:STOP, 15:]
    bound = np.full_like(values, 0.10492)
    bound[:PREFIX] = 0.04992
    rows = basis[:STOP, 15:][np.abs(values) >= bound]
    rows = rows[np.any(rows != 0, axis=1)]
    if not len(rows):
        return None
    return null_space(rows)


def fit(pool, worlds, initial, B, steps, *, verbose=False):
    """Damped Gauss–Newton steps followed by native line searches."""
    if type(steps) is not int or steps <= 0 or {v.factor for v in worlds} != {2, 4}:
        raise ValueError("Expected a positive update count and both integration clocks")
    z = np.zeros(B.shape[-1])
    waves = [B @ z]
    hist = []
    for i in range(steps):
        directions = (
            free_directions(initial, waves[-1], B) if worlds[0].finish else None
        )
        if directions is not None and not directions.shape[1]:
            break
        tangent = B if directions is None else B @ directions
        cost, b = objective(pool, worlds, waves[-1], tangent, initial, True)
        if not hist:
            hist.append(b)
        if verbose:
            print("baseline", i, b, flush=True)
        dz, _ = cost.solve(b["shots"] * max(9.0e5, 9.0e6 * 0.67**i))
        del cost
        if directions is not None:
            dz = directions @ dz
        for frac in (1.0, 0.75, 0.5, 0.3, 0.15, 0.075, 0.0375, 0.01875, 0.009375):
            y = z + frac * dz
            w = B @ y
            if (
                abs(w[:PREFIX, 15:] + initial[:PREFIX]).max() > 0.049998
                or abs(w[PREFIX:STOP, 15:] + initial[PREFIX:]).max() > 0.104997
                or abs(w).max() > 0.04
            ):
                continue
            try:
                _, s = objective(pool, worlds, w, B, initial, False)
            except UnsupportedContact:
                continue
            if verbose:
                print(
                    "try",
                    i,
                    frac,
                    {k: round(float(v), 5) for k, v in s.items()},
                    flush=True,
                )
            if s["loss"] >= b["loss"] * (1.0 - 0.0004) or any(
                s[k] > b[k] for k in ("sat", "again", "weak", "new")
            ):
                continue
            if (
                s["min_foot"] <= 0
                or s["min_arm"] < 0.7
                or not crossing_step_allowed(b, s, finish=worlds[0].finish)
            ):
                continue
            z = y
            waves.append(w)
            hist.append(dict(fraction=frac, **s))
            break
        else:
            break
    if len(waves) == 1:
        raise ArithmeticError("No accepted release update")
    validate(waves[-1], initial)
    return hist, np.stack(waves), audit(worlds, waves, design=B)
