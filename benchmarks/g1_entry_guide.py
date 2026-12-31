"""Differentiate the transfer of load from the left ring and little fingers.

The actor already has a range-dependent bank of pulses. Use its seven
left-arm channels and the same 500 Hz timeline as the native release.
Fit on three increasingly difficult sets of the original training lifts.
Every stage is replayed on the complete active training partition before
selecting the next one. Keep the held-out profiles out of this module.
"""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import torch
from fit_g1_near_reach import report
from fit_g1_substep_release import evaluate
from g1_entry_cases import groups, replay, select
from g1_entry_loss import Entry, aperture, reentry
from g1_near_wrist import verify_gradients
from g1_substep_corners import EPS_N
from g1_substep_release import check_gradient, free_flight
from scipy.linalg import cho_factor, cho_solve

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive import _D_LIMIT
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.finger_loads import PAIR, PUSH
from embodiedforge.basketball.scene import DT, GRAVITY, SPEED

JOINTS = tuple(range(15, 22))
SLOPE = 0.35
RIDGE = 1_400_000
MAX_WAVE_RAD = 0.037
# First promote outward motion, then support through the transfer.
# Finally differentiate the one- or two-tick recontact event directly.
SCHEDULE = (("withdraw", 148, 7), ("support", 206, 10), ("separate", 232, 11))


class Guide(Entry):
    """Keep the shooting arm fixed while shaping the supporting hand."""

    def __init__(self, *args, stage):
        super().__init__(*args)
        self.stage = stage

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        states = trace.states
        if (
            factor != 1
            or abs(np.diff(states[-3:, 78:81], axis=0) + [0, 0, GRAVITY * DT]).max()
            > 1e-7
        ):
            raise UnsupportedContact("Late contact in release")
        lim = model.actuator_forcerange[:, 1]
        kp = model.actuator_gainprm[:, 0] / lim
        kd = model.actuator_biasprm[:, 2] / lim
        effort = (trace.steps[:, 84:113] - states[:-1, 7:36]) * kp + states[
            :-1, 49:78
        ] * kd
        de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kd[:, None]
        for level, sd in ((0.94, 0.0014), (0.973, 0.00025), (0.986, 0.000087)):
            loss.cap(effort, level, sd, de)
        loss.cap(states[:, 49:78] / SPEED, 0.93, 0.00092, dx[:, 49:78] / SPEED[:, None])
        xy, dxy, apex, da = free_flight(states[-1], dx[-1], DT)
        delta = xy - row["crossing"]
        v, dv = states[-1, 78:80], dx[-1, 78:80]
        gap, gx, gh, gv = aperture(xy - row["target"], v, apex)
        initial = aperture(
            row["crossing"] - row["target"], row["horizontal_velocity"], row["apex_m"]
        )[0]
        dg = gx @ dxy + gh[:, None] * da + gv @ dv
        radius = 0.001 * row["shift"][0]
        baseline = initial.min() - radius
        loss.add(delta, 0.00021, dxy)
        loss.add(xy - row["target"], 0.0019, dxy)
        loss.cap(delta, 0.00136, 0.000092, dxy)
        low = np.minimum(0.001 + radius, initial + 0.00006)
        loss.add(
            low - gap, 0.000025 if baseline < 0.0015 else 0.000074, -dg, positive=True
        )
        loss.add(v - row["horizontal_velocity"], 0.022, dv)
        loss.add(np.array([apex - row["apex_m"]]), 0.008, da[None])
        loss.add(contact.region_n - 34, 0.33, tangent.region_n, positive=True)
        loss.add(
            0.00084 - contact.housing_m, 0.000061, -tangent.housing_m, positive=True
        )
        if not self.stage:
            loss.add(13 - contact.foot_n, 0.37, -tangent.foot_n, positive=True)
        else:
            # The force gradient vanishes if a foot has already lifted.
            loss.add(15 - contact.foot_n, 0.16, -tangent.foot_n, positive=True)
            loss.add(7 - contact.foot_n, 0.057, -tangent.foot_n, positive=True)
            loss.add(contact.sole_m + 0.000155, 0.000008, tangent.sole_m, positive=True)
            loss.add(
                contact.sole_m + 0.000090, 0.0000022, tangent.sole_m, positive=True
            )
        w = slice(*(k - grip.START for k in PUSH))
        f = contact.region_n[w, 1][:, PAIR]
        df = tangent.region_n[w, 1][:, PAIR]
        loss.add(1.6 - f, 0.021, -df, positive=True)
        g = contact.tips_m[w, 1][:, PAIR]
        dg = tangent.tips_m[w, 1][:, PAIR]
        loss.add(g + 0.00009, 0.000018, dg, positive=True)
        loss.add(-g - 0.00121, 0.000025, -dg, positive=True)
        hand = contact.hand_n[:, 0]
        dh = tangent.hand_n[:, 0]
        left = contact.region_n[:, 0]
        dl = tangent.region_n[:, 0]
        # Left ring and little finger use region indices 2 and 3. The
        # contact arrays start at the delayed command, 440 ms plus latency.
        gaps = contact.tips_m[:, 0] * 1000
        dt = tangent.tips_m[:, 0] * 1000
        loss.add(3.2 - hand[:18], 0.082, -dh[:18], positive=True)
        loss.add(1.55 - hand[:20], 0.055, -dh[:20], positive=True)
        loss.add(left[:, 3] - 9.5, 0.195, dl[:, 3], positive=True)
        loss.add(left[:, 2] - 16, 0.285, dl[:, 2], positive=True)
        loss.add(left[20:26, 3] - 0.9, 0.30, dl[20:26, 3], positive=True)
        loss.add(
            gaps[18:21, 2] + np.array([0.28, 0.20, 0.12]),
            0.0081,
            dt[18:21, 2],
            positive=True,
        )
        sweep = np.diff(gaps[17:26, 3])
        ds = np.diff(dt[17:26, 3], axis=0)
        aim = np.array([-0.065, -0.012, 0.008, 0.021, 0.032, 0.048, 0.065, 0.080])
        loss.add(aim - sweep, 0.0023, -ds, positive=True)
        if self.stage == 1:
            loss.add(0.028 - sweep[3:6], 0.00098, -ds[3:6], positive=True)
            loss.add(0.006 - sweep[3:6], 0.00028, -ds[3:6], positive=True)
        if self.stage == 2:
            reentry(loss, gaps, dt)
            loss.add(0.008 - sweep[3:6], 0.0024, -ds[3:6], positive=True)
        if self.stage:
            loss.add(0.70 - hand[19:21], 0.016, -dh[19:21], positive=True)
        loss.add(
            np.array([0.04, 0.111, 0.245, 0.43]) - gaps[22:26, 3],
            0.009,
            -dt[22:26, 3],
            positive=True,
        )
        loss.add(0.39 - gaps[26:34, :], 0.018, -dt[26:34, :], positive=True)
        return (
            np.linalg.norm(delta) * 1000,
            abs(effort).max(),
            (gap.min() - radius) * 1000,
            f.min(),
            f.max(),
            -g.min() * 1000,
        )


def basis(actor):
    """Leave every leg, trunk and shooting-arm channel exactly zero."""
    p = actor.pulses.detach().numpy()
    out = np.zeros((len(p), 29, p.shape[1], len(JOINTS)))
    for j, i in enumerate(JOINTS):
        out[:, i, :, j] = p
    return out.reshape(len(p), 29, -1)


@torch.no_grad()
def fold(actor, x):
    """Express the affine range gate in the existing direction weights."""
    design = basis(actor)
    if (
        x.shape != (design.shape[-1],)
        or not np.isfinite(x).all()
        or abs(design @ x).max() > MAX_WAVE_RAD
        or actor.entry_wave is None
    ):
        raise ValueError("Expected a bounded guide update after the entry fit")
    w = np.zeros((actor.pulses.shape[1], len(actor.scale)))
    w[:, np.array(JOINTS) - 12] = x.reshape(-1, len(JOINTS))
    z = torch.from_numpy((w / actor.scale.numpy()).ravel())
    actor.direction[5].add_(z * (1 - SLOPE) / 0.24)
    actor.direction[0].add_(z * SLOPE / _D_LIMIT)


def constrained(design, gram, gradient, params, limit):
    """Solve a damped Gauss-Newton step subject to bounds on the whole waveform.

    Several pulses overlap. Limiting the coefficients independently does not
    bound the requested angle at a motor tick. Use an active set of signed
    waveform rows and one factorization for all equality corrections.
    """
    C = design.reshape(-1, len(params))
    C = C[np.any(C != 0, axis=1)]
    y = C @ params
    if limit <= 0 or not np.isfinite(y).all() or abs(y).max() >= limit + 1.0e-9:
        raise ValueError("Infeasible initial guide adjustment")
    fac = cho_factor(gram)
    free = cho_solve(fac, -gradient)
    step = np.zeros_like(free)
    active = {}
    for _ in range(6 * len(params) + 1):
        w = free.copy()
        if active:
            ids = np.array(list(active))
            signs = np.array(list(active.values()))
            rows = signs[:, None] * C[ids]
            cols = cho_solve(fac, rows.T)
            e = rows @ free + signs * y[ids] - limit
            lag = np.linalg.solve(rows @ cols, e)
            w -= cols @ lag
        p = C @ w + y
        cross = abs(p) > limit + 1.0e-10
        if cross.any():
            prior = C @ step + y
            fraction = np.full(len(C), np.inf)
            np.divide(np.sign(p) * limit - prior, p - prior, out=fraction, where=cross)
            j = int(fraction.argmin())
            if j in active or fraction[j] < -1.0e-5:
                raise ArithmeticError("Inconsistent active guide constraint")
            active[j] = np.sign(p[j])
            step += max(0, fraction[j]) * (w - step)
        elif active and lag.min() < -1.0e-8:
            step = w
            del active[ids[lag.argmin()]]
        else:
            return w
    raise ArithmeticError("Guide steps did not converge")


def select_rows(margins, base, initial, probes, count):
    """Prioritize actual returns and newly missed margins over random anchors."""
    count = min(count, len(base))
    if count < 1 or any(len(v) != len(base) for v in [initial, margins, *probes]):
        raise ValueError("Invalid guide selection")
    focus = []
    for probe in probes:
        bad = (
            (probe["guide_recontacts"] > 0)
            | (probe["min_sole_n"] <= EPS_N)
            | ((probe["swept_mm"] <= 0) & (base["swept_mm"] > 0))
        )
        focus.extend(np.flatnonzero(bad).tolist())
        for key in ("min_sole_n", "max_demand", "min_pair_n", "swept_mm"):
            v = probe[key]
            if key == "max_demand":
                v = -v
            focus.extend(np.argsort(v, kind="stable")[:10].tolist())
    focus.extend(
        np.flatnonzero(
            (initial["guide_recontacts"] + base["guide_recontacts"]) > 0
        ).tolist()
    )
    return list(dict.fromkeys(focus + select(margins, initial, count)))[:count]


def stats(vals, weights):
    result = vals.copy()
    for label in ("min", "mean"):
        result[label + "_aperture_mm"] = result.pop(label + "_centered_clearance_mm")
    result["objective"] = vals["loss"] + RIDGE * (weights @ weights) / vals["shots"]
    return result


def optimize(design, worlds, workers, params, stage):
    name, _, updates = SCHEDULE[stage]
    history = []
    table = [params.copy()]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step in range(updates):
            old, metrics = evaluate(
                pool, worlds, design @ params, design, linearize=True
            )
            if not history:
                history.append(dict(update=0, **stats(metrics, params)))
                print(name, history[-1], flush=True)
            gram = old.gram + RIDGE * np.eye(len(params))
            gradient = old.gradient + RIDGE * params
            if stage == 2:
                delta = constrained(design, gram, gradient, params, MAX_WAVE_RAD - 2e-9)
            else:
                delta = -np.linalg.solve(gram, gradient)
            for alpha in (1.0, 0.62, 0.35, 0.18, 0.083, 0.04, 0.018, 0.009, 0.004):
                nxt = params + alpha * delta
                trial = design @ nxt
                if abs(trial).max() > MAX_WAVE_RAD:
                    continue
                try:
                    energy, m = evaluate(pool, worlds, trial, design, linearize=False)
                except UnsupportedContact:
                    continue
                if energy.loss + RIDGE * nxt @ nxt < old.loss + RIDGE * params @ params:
                    params = nxt
                    table.append(params.copy())
                    history.append(
                        dict(
                            update=step + 1,
                            alpha=alpha,
                            peak_rad=float(abs(trial).max()),
                            **stats(m, params),
                        )
                    )
                    print(name, history[-1], flush=True)
                    break
            else:
                break
    checks = []
    rng = np.random.default_rng(7236518)
    for j in dict.fromkeys([0, len(worlds) // 2]):
        for k in dict.fromkeys([0, len(table) - 1]):
            check = check_gradient(
                worlds[j], design @ table[k], design @ rng.normal(size=len(params))
            )
            checks.append(dict(world=j, update=k, **check))
    verify_gradients(checks, len(table) - 1)
    return np.stack(table), history, checks


@torch.no_grad()
def train(source, actor, rows, margins, base, scores, workers):
    """Fit relative to the same right-arm proposal at every refinement."""
    if actor.entry_wave is None or workers < 1 or len(rows) != len(base):
        raise ValueError("Missing entry candidate or training rows")
    design = basis(actor)
    params = np.zeros(design.shape[-1])
    probes = []
    trace = []
    tables = {}
    programs = ContactPrograms()

    def predict(x):
        return actor(torch.from_numpy(x)[None]).float().numpy()[0]

    for stage, (name, count, _) in enumerate(SCHEDULE):
        ids = select_rows(margins, base, scores, probes, count)
        fit = rows[ids]
        obs = torch.from_numpy(np.column_stack((fit["target"], fit["angles"])))
        distance = actor.aim_coordinates(actor.corrected_aim(obs))[0][:, 0].numpy()
        gate = 1 - SLOPE + SLOPE * distance / _D_LIMIT
        worlds = [
            Guide(source, predict, fit[k], gate[k], programs, stage=stage)
            for k in groups(fit)
        ]
        table, history, checks = optimize(design, worlds, workers, params, stage)
        del worlds
        params = table[-1]
        candidate = deepcopy(actor)
        fold(candidate, params)
        np.testing.assert_allclose(
            (candidate(obs) - actor(obs)).numpy(),
            gate[:, None, None] * (design @ params),
            rtol=0,
            atol=5e-14,
        )
        _, measured = replay(source, None, rows, workers, actor=candidate)
        summary = report(measured, base)
        print("Guide", name, summary, flush=True)
        probes.append(measured)
        trace.append(
            dict(
                stage=name,
                training_rows=ids,
                history=history,
                gradient_checks=checks,
                training=summary,
            )
        )
        tables[name] = table
    record = dict(
        joints=JOINTS,
        ridge=RIDGE,
        max_wave_rad=MAX_WAVE_RAD,
        slope=SLOPE,
        initial=report(scores, base),
        stages=trace,
    )
    tables["metrics"] = np.stack([scores, *probes], axis=1)
    return candidate, measured, record, tables


def check_table(record, table, previous, *, design=None):
    ids = record["training_rows"]
    history = record["history"]
    if (
        table.ndim != 2
        or table.dtype != np.dtype("<f8")
        or not len(history)
        or not table.shape[1]
        or table.shape[1] % len(JOINTS)
        or len(table) != len(history)
        or not np.isfinite(table).all()
        or not np.array_equal(table[0], previous)
        or not ids
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Invalid guide update sequence")
    last = np.inf
    for step, (log, x) in enumerate(zip(history, table, strict=True)):
        objective = log["loss"] + RIDGE * (x @ x) / len(ids)
        if (
            log["update"] != step
            or log["shots"] != len(ids)
            or not 0 <= objective < last
            or not np.isclose(log["objective"], objective, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError("Invalid guide training history")
        if design is not None:
            peak = abs(design @ x).max()
            if peak > MAX_WAVE_RAD or (
                step and not np.isclose(peak, log["peak_rad"], rtol=0, atol=1e-13)
            ):
                raise ValueError("Changed guide amplitude")
        last = objective
    verify_gradients(record["gradient_checks"], len(table) - 1)


def verify(training, info, *, actor=None):
    """Check membership, replay scores, gradients and optionally active commands."""
    from g1_lift_storage import verify_samples

    chosen = info["selected"]
    record = info["candidates"][chosen]["guide_release"]
    path = training / f"guide-{chosen}.npz"
    verify_samples(path, record["updates_sha256"])
    measured = training / "training.npy"
    verify_samples(measured, info["releases_sha256"])
    data = np.load(measured, allow_pickle=False)
    base = data[:, 0]
    n = len(base)
    cases = info["cases"]
    if (
        not n
        or [r["training"] for r in cases] != [True] * n + [False] * (len(cases) - n)
        or tuple(record["joints"]) != JOINTS
        or record["slope"] != SLOPE
        or record["ridge"] != RIDGE
        or record["max_wave_rad"] != MAX_WAVE_RAD
        or len(record["stages"]) != len(SCHEDULE)
    ):
        raise ValueError("Unexpected guide calibration or split")
    margins = np.array([row["prediction_mm"] for row in cases[:n]])
    tables = []
    with np.load(path, allow_pickle=False) as memo:
        metrics = memo["metrics"]
        if (
            metrics.shape != (n, 1 + len(SCHEDULE))
            or metrics.dtype != base.dtype
            or not np.array_equal(metrics[:, -1], data[:, chosen + 1])
            or report(metrics[:, 0], base) != record["initial"]
        ):
            raise ValueError("Mismatched guide measurements")
        design = None if actor is None else basis(actor)
        for i, (name, count, updates) in enumerate(SCHEDULE):
            stage = record["stages"][i]
            table = memo[name]
            expected = select_rows(
                margins, base, metrics[:, 0], metrics[:, 1 : i + 1].T, count
            )
            if (
                stage["stage"] != name
                or len(stage["history"]) > updates + 1
                or stage["training_rows"] != expected
                or report(metrics[:, i + 1], base) != stage["training"]
            ):
                raise ValueError("Changed guide selection or measured outcomes")
            previous = tables[-1][-1] if tables else np.zeros(table.shape[-1])
            check_table(stage, table, previous, design=design)
            tables.append(table)
    return tables
