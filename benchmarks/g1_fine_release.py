"""Fit right-arm commands using the native active contacts at two solver rates."""

import fit_g1_substep_release as fit
import g1_substep_release as rs
import numpy as np
from g1_contact_loss import contact_results
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand

KNOTS = (*range(0, 42, 2), 44, 46, 49, 53, 58)


class Refine(rs.HandoffRelease):
    """Add motor reserve while keeping the calibrated crossing and push."""

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        base = rs.objective(loss, model, row, trace, dx, du, contact, tangent, factor)
        states = trace.states
        xy, dxy, apex, da = rs.free_flight(states[-1], dx[-1], rs.DT / factor)
        e, de = drive_demand(model, states, dx, trace.steps[:, 84:113], du)
        for threshold, scale in (
            (0.941, 0.0008),
            (0.958, 0.00019),
            (0.971, 0.000025),
            (0.989, 0.000009),
        ):
            loss.cap(e, threshold, scale, de)
        loss.add(xy - row["crossing"], 0.000056, dxy)
        loss.add(np.array([apex - row["apex_m"]]), 0.001, da[None])
        loss.add(states[-1, 78:80] - row["horizontal_velocity"], 0.006, dx[-1, 78:80])
        dist, dd = self.clearance(states, dx)
        loss.add(0.00129 - dist, 0.000006, -dd, positive=True)
        loss.add(17.0 - contact.foot_n, 0.071, -tangent.foot_n, positive=True)
        window = slice(0, 40 * factor)
        f = contact.region_n[window, 1][:, rs.PAIR]
        df = tangent.region_n[window, 1][:, rs.PAIR]
        g = contact.tips_m[window, 1][:, rs.PAIR]
        loss.add(1.0 - f, 0.013, -df, positive=True)
        loss.add(f - 34.0, 0.08, df, positive=True)
        return (
            *base,
            1000 * dist.min(),
            contact.foot_n.min(),
            f.min(),
            1000 * g.max(),
            1000 * contact.sole_m.max(),
        )


class Wrist(Refine):
    """Consider near-active motor and sole limits on both sides of a step."""

    equations = Local

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        result = super().score(
            loss, model, row, trace, dx, du, contact, tangent, factor
        )
        effort, de = drive_demand(model, trace.states, dx, trace.steps[:, 84:113], du)
        for threshold, scale in ((0.911, 0.00073), (0.944, 0.00012), (0.965, 0.000029)):
            loss.limit(effort[:, 27], threshold, scale, de[:, 27], 0.086)
        loss.limit(effort[:, 22:], 0.97, 0.000021, de[:, 22:], 0.062)
        dist, dd = self.clearance(trace.states, dx)
        loss.hinge(0.00132 - dist, 0.0000019, -dd, 0.00062)
        loss.hinge(contact.sole_m + 0.000014, 0.00000019, tangent.sole_m, 0.000032)
        xy, dxy, _, _ = rs.free_flight(trace.states[-1], dx[-1], rs.DT / factor)
        loss.add(xy - row["crossing"], 0.000024, dxy)
        return result


def wrist_loss(pool, worlds, wave, basis, initial, linear):
    B = basis if linear else basis[..., :0]
    cost = Local(B.shape[-1])

    def run(world):
        return world.evaluate(wave, B, linearize=linear)

    scores = []
    for obj, rows in contact_results(pool, run, worlds):
        cost.add_world(obj)
        scores.append(rows)
    summary = rs.summary(np.vstack(scores))
    cost.limit(initial + wave[:58, 15:], 0.10496, 0.00000025, B[:58, 15:], 0.032)
    for order, width in enumerate((0.0016, 0.0011, 0.00056)):
        cost.add(
            np.diff(wave, n=order, axis=0),
            width / np.sqrt(summary["shots"]),
            np.diff(B, n=order, axis=0),
        )
    return cost, dict(loss=cost.loss / summary["shots"], **summary)


def optimize_wrist(pool, worlds, steps, initial):
    knots = (*range(0, 14, 2), *range(14, 33), 34, 36, 38, 40, 44, 46, 49, 53, 58)
    B = rs.pulse_basis(knots=knots)
    z = np.zeros(B.shape[-1])
    w = B @ z
    hist = []
    snap = [w]
    for i in range(steps):
        a, prev = wrist_loss(pool, worlds, w, B, initial, True)
        if i == 0:
            hist.append(prev)
            print(0, prev)
        step, _ = a.solve(prev["shots"] * max(3e6, 1.6e7 * 0.7**i))
        for frac in [1.0, 0.6, 0.3, 0.15, 0.075, 0.035, 0.018]:
            v = z + frac * step
            change = B @ v
            if (
                abs(change).max() > 0.08
                or abs(initial + change[:58, 15:]).max() > 0.105
            ):
                continue
            try:
                b, next_score = wrist_loss(pool, worlds, change, B, initial, False)
            except fit.UnsupportedContact:
                continue

            if b.loss < a.loss and fit.keeps_handoff(prev, next_score):
                z, w = v, change
                hist.append(dict(update=i + 1, fraction=frac, **next_score))
                snap.append(w)
                print(i + 1, hist[-1])
                break
        else:
            break
    if len(snap) < 2:
        raise ArithmeticError("No wrist correction reduced loss")
    snapshots = np.stack(snap)
    return hist, snapshots, fit.audit(worlds, snapshots, design=B)


def direction(gram, gradient, base, design, ridge):
    """Solve the damped quadratic subject to the deployed pulse bounds."""
    from scipy.linalg import cho_factor, cho_solve

    mat = cho_factor(gram + ridge * np.eye(len(gradient)))
    raw = -cho_solve(mat, gradient)
    active = []
    A = design[:58, 22:].reshape(-1, len(raw))
    A = np.concatenate((A, -A))
    b = 0.10496 - np.r_[base.ravel(), -base.ravel()]
    if np.min(b) < -1e-9:
        raise ValueError("infeasible")
    point = np.zeros_like(raw)
    for _ in range(150):
        candidate = raw
        if active:
            c = A[active]
            block = cho_solve(mat, c.T)
            mult = np.linalg.solve(c @ block, c @ raw - b[active])
            candidate = raw - block @ mult
        gap = A @ candidate - b
        best = gap.argmax()
        if gap[best] < 1e-10:
            if not active or mult.min() > -1e-6:
                return candidate
            active.pop(mult.argmin())
        else:
            step = A @ (candidate - point)
            frac = np.ones_like(b)
            use = gap > 1e-10
            if (step[use] <= 0).any():
                raise ArithmeticError("not feasible")
            frac[use] = 1 - gap[use] / step[use]
            index = int(frac.argmin())
            if index in active:
                raise ArithmeticError("repeated")
            point += max(frac[index], 0.0) * (candidate - point)
            active.append(index)
    raise ArithmeticError("active constraints")


def optimize(pool, worlds, steps, initial, *, warm=None):
    design = rs.pulse_basis(knots=KNOTS)
    params = np.zeros(design.shape[-1])
    if warm is not None:
        rs.validate_pulse(warm)
        params = np.linalg.lstsq(
            design.reshape(-1, design.shape[-1]), warm.ravel(), rcond=None
        )[0]
    wave = design @ params
    history = []
    snap = []
    for i in range(steps):
        prev, base = fit.evaluate(pool, worlds, wave, design, linearize=True)
        if i == 0:
            history.append(base)
            snap.append(wave)
            print(i, base)
        ridge = base["shots"] * max(
            1.6e6, 1.3e7 * 0.78**i if warm is None else 4.8e6 * 0.8**i
        )
        step = direction(
            prev.gram, prev.gradient, initial[:, 7:] + wave[:58, 22:], design, ridge
        )
        for frac in (1.0, 0.6, 0.3, 0.15, 0.075, 0.035, 0.018, 0.009):
            candidate = params + frac * step
            pulse = design @ candidate
            if abs(pulse).max() > 0.095:
                continue
            try:
                after, report = fit.evaluate(
                    pool, worlds, pulse, design, linearize=False
                )
            except fit.UnsupportedContact:
                continue
            if after.loss < prev.loss and fit.keeps_handoff(base, report):
                params, wave = candidate, pulse
                snap.append(pulse)
                history.append(dict(update=i + 1, fraction=frac, **report))
                print(i + 1, history[-1])
                break
        else:
            break
    snapshots = np.stack(snap)
    return history, snapshots, fit.audit(worlds, snapshots, design=design)
