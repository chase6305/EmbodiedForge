"""Fit the shooting arm after balancing both legs on the refined G1 clocks.

The first pass covers the original high requests. The second includes the
new peaks from an ONNX sweep of the first pass. Neither the solver rate nor
a measured motor load is an observation of the deployed actor.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import g1_fine_release as rel
import g1_substep_release as rs
import g1_substep_trials as tr
import numpy as np
from fit_g1_substep_release import UnsupportedContact, audit
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.runtime.artifacts import write_json


def ranked(cases, peaks, threshold):
    """Use stable sample order to break ties and never rank development cases."""
    if (
        peaks.shape != (len(cases), tr.SHOTS, 3)
        or not np.isfinite(peaks).all()
        or not 0 < threshold <= 1
    ):
        raise ValueError("Unexpected per-profile peaks")
    rows = []
    for i, (key, group) in enumerate(zip(cases, peaks, strict=True)):
        if key[2] != "train":
            continue
        for j in np.flatnonzero(abs(group[:, 0]) >= threshold):
            request, _, joint = group[j]
            if (
                key[-1] not in (2, 4)
                or type(key[-1]) is not int
                or joint != int(joint)
                or not 0 <= joint < 29
            ):
                raise ValueError("Invalid integration factor or actuator")
            rows.append((i, int(j), key[-1], int(joint), abs(float(request))))
    return sorted(rows, key=lambda row: -row[4])


def select(cases, base, additional=None):
    """Preserve the first pass when adding hard examples from the second."""
    by = defaultdict(list)
    first = ranked(cases, base, 0.962)

    def include(order, quotas):
        for f, motor, count in quotas:
            used = 0
            for i, j, factor, joint, peak in order:
                if factor != f or (motor is not None and joint != motor) or j in by[i]:
                    continue
                if len(by[i]) >= 2 and peak < 1:
                    continue
                by[i].append(j)
                used += 1
                if used == count:
                    break

    include(first, ((2, None, 5), (4, 22, 6), (4, 28, 10), (4, 24, 2), (4, 27, 36)))
    if additional is not None:
        second = ranked(cases, additional, 0.977)
        for i, j, _factor, _joint, peak in second:
            if peak >= 1 and j not in by[i]:
                by[i].append(j)
        include(second, ((4, 22, 6), (4, 27, 10), (4, 28, 2), (2, 27, 5)))
    return dict(by)


class Reserve(rel.Refine):
    """Constrain shoulder and wrist requests at the actual integration step."""

    equations = Local
    effort_band = (0.98, 0.0000075)

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        base = rs.objective(loss, model, row, trace, dx, du, contact, tangent, factor)
        states = trace.states
        xy, dxy, apex, da = rs.free_flight(states[-1], dx[-1], rs.DT / factor)
        effort, de = drive_demand(model, states, dx, trace.steps[:, 84:113], du)
        for level, width in [
            (0.945, 0.00048),
            (0.967, 0.000068),
            self.effort_band,
            (0.988, 0.0000018),
        ]:
            loss.limit(effort[:, 22:], level, width, de[:, 22:], 0.08)
        loss.add(xy - row["crossing"], 0.000012, dxy)
        loss.add(np.array([apex - row["apex_m"]]), 0.00014, da[None])
        loss.add(states[-1, 78:80] - row["horizontal_velocity"], 0.002, dx[-1, 78:80])
        dist, dd = self.clearance(states, dx)
        loss.hinge(0.00130 - dist, 0.000002, -dd, 0.00055)
        loss.hinge(11.0 - contact.foot_n, 0.026, -tangent.foot_n, 10.0)
        loss.hinge(contact.sole_m + 0.000009, 0.00000020, tangent.sole_m, 0.00005)
        z = slice(0, 40 * factor)
        f = contact.region_n[z, 1][:, rs.PAIR]
        g = contact.tips_m[z, 1][:, rs.PAIR]
        df = tangent.region_n[z, 1][:, rs.PAIR]
        loss.hinge(0.80 - f, 0.002, -df, 1.5)
        loss.hinge(f - 32.0, 0.1, df, 6.0)
        return (
            *base,
            1000 * dist.min(),
            contact.foot_n.min(),
            f.min(),
            1000 * g.max(),
            1000 * contact.sole_m.max(),
        )


def worlds(xml, teacher, selected, rows, second):
    programs = ContactPrograms()
    out = []
    for i, js in selected.items():
        case, z = rows[i]
        if case[2] != "train":
            raise ValueError("Training on a development shot is invalid")
        f = case[-1]
        r = z[js]
        model = rs.native_model(xml, r, f)
        r = tr.measure(model, r["state"], rs.commands(teacher, r), f, r.copy())
        world = Reserve(xml, teacher, r, np.ones(len(r)), f, programs)
        if second:
            world.effort_band = (0.979, 0.000012)
        out.append(world)
    return out


def design():
    knots = (
        0,
        3,
        6,
        9,
        12,
        15,
        *range(17, 30),
        31,
        33,
        35,
        37,
        39,
        *range(40, 53),
        54,
        56,
        58,
    )
    return rs.pulse_basis(knots=knots)


def solve(out, pool, worlds, steps, initial, warm):
    basis = design()
    weights = np.zeros(basis.shape[-1])
    start = basis @ weights if warm is None else warm.copy()
    w = start.copy()
    damping = 1.5e8 if warm is None else 2.6e8
    hist = []
    snap = [w]

    def save():
        np.save(out / "pulses.npy", np.stack(snap))
        write_json(out / "history.json", dict(history=hist))
        k = hist[-1]
        print(
            len(snap) - 1,
            *[
                round(k[key], 6)
                for key in (
                    "loss",
                    "max_demand",
                    "saturated",
                    "min_arm_mm",
                    "min_sole_n",
                    "min_transition_n",
                    "mean_change_mm",
                    "max_change_mm",
                )
            ],
            round(abs(snap[-1]).max(), 6),
            flush=True,
        )

    for i in range(steps):
        a, prev = rel.wrist_loss(pool, worlds, w, basis, initial, True)
        if i == 0:
            hist.append(prev)
            save()
        step, _ = a.solve(prev["shots"] * max(5e6, damping * 0.60**i))
        for frac in (1.0, 0.6, 0.3, 0.15, 0.075, 0.035, 0.018, 0.009):
            v = weights + frac * step
            change = start + basis @ v
            if (
                abs(change).max() > 0.031
                or abs(initial + change[:58, 15:]).max() > 0.105
            ):
                continue
            try:
                b, score = rel.wrist_loss(pool, worlds, change, basis, initial, False)
            except UnsupportedContact:
                continue
            if (
                b.loss < a.loss
                and rel.fit.keeps_handoff(prev, score)
                and score["min_transition_n"]
                >= min(prev["min_transition_n"], 0.22) - 1e-6
            ):
                weights, w = v, change
                hist.append(dict(update=i + 1, fraction=frac, **score))
                snap.append(w)
                save()
                break
        else:
            break
    if len(hist) < 2:
        raise ArithmeticError("No accepted arm update")
    checks = audit(worlds, np.stack(snap), design=basis)
    write_json(out / "checks.json", dict(reports=checks))
    return snap[-1]


def train(out, xml, teacher, actor, rows, base, workers, *, additional=None, warm=None):
    """Optimize the total waveform against the same post-stance teacher."""
    if (additional is None) != (warm is None):
        raise ValueError("The second pass needs the first pulse and its rollout")
    selected = select([key for key, _ in rows], base, additional)
    write_json(
        out / "samples.json",
        dict(rows=[[i, rows[i][0], js] for i, js in selected.items()]),
    )
    batch = worlds(xml, teacher, selected, rows, warm is not None)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return solve(out, pool, batch, 8, actor.handoff_wave.numpy(), warm)


def install_arm(actor, wave):
    rs.validate_pulse(wave)
    if np.any(wave[58:]) or abs(wave).max() > 0.031:
        raise ValueError("Invalid right-arm correction")
    actor.install_handoff_wave(actor.handoff_wave.numpy() + wave[:58, 15:])
