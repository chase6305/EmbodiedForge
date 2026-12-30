"""Redistribute a late wrist request on the two refined G1 solver clocks.

Only the right wrist yaw changes, and only after confirming separation in
the training scans. All earlier targets, ball states and release times must
survive a second native scan. The existing measured lift gate keeps this
pulse inactive on the unmodified controller. Fit stance on this result.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import g1_foot_load as feet
import numpy as np
import torch
from fit_g1_early_support import bounded_direction
from g1_contact_check import native_derivative
from g1_contact_loss import NormalEquations, contact_results
from g1_lift_storage import verify_samples
from g1_rise_loss import drive_demand
from g1_substep_release import KNOTS, MAX_GRADIENT_ERROR, WINDOW, validate_pulse
from g1_substep_trials import lineage
from g1_support_sensors import effort_ratio

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FACTORS = (2, 4)
FIRST = 270
YAW = 28
OFFSET = FIRST - grip.START
COUNT = KNOTS[-1] - OFFSET
LIMIT = 0.022


def basis():
    """Offsets in controller ticks. Never change the solver frequency here."""
    result = np.zeros((WINDOW, 29, COUNT))
    result[OFFSET : KNOTS[-1], YAW] = np.eye(COUNT)
    return result


@torch.no_grad()
def install(actor, original, delta):
    if (
        original.shape != (WINDOW, 7)
        or delta.shape != (COUNT,)
        or not np.isfinite(delta).all()
        or np.max(abs(delta)) > LIMIT
    ):
        raise ValueError("Invalid late wrist update")
    candidate = np.pad(original, ((0, 0), (22, 0))) + basis() @ delta
    validate_pulse(candidate)
    actor.ball_response.substep_wave.copy_(torch.from_numpy(candidate[:, 22:]))


def _scan(source, actor, teacher, factor, workers):
    @torch.no_grad()
    def one(profile):
        model, initial, commands, gain = feet.prepare(
            source, actor, profile, substeps=factor, pickup=teacher
        )
        if not np.all(gain == 1):
            raise ValueError("Expected fully active refined profiles")
        path, scores = feet.measure(model, initial, commands, substeps=factor)
        first = OFFSET * factor
        # Each new target is compared to the incoming pose, including
        # the first pose just before this correction can take effect.
        peak = effort_ratio(model, path[:, first - 1 : -1], commands[:, first:])[
            :, :, YAW
        ].max(1)
        h = sha256(initial.tobytes())
        h.update(commands[:, :first].tobytes())
        h.update(path[:, :first].tobytes())
        h.update(path[:, first:, 37:44].tobytes())
        h.update(path[:, first:, 79:85].tobytes())
        return scores, peak, h.digest()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(one, feet.domains()))
    table = np.stack([v[0] for v in records])
    wrist = np.stack([v[1] for v in records])
    report = feet.summarize(table)
    if (
        not np.isfinite(table).all()
        or not np.isfinite(wrist).all()
        or report["last_hand_tick"] >= FIRST
    ):
        raise ValueError("Wrist correction would overlap release")
    report.update(
        wrist_peak=float(wrist.max()),
        saturated=int((table[..., 10] >= 1 - 1e-9).sum()),
        trajectory_sha256=sha256(b"".join(v[2] for v in records)).hexdigest(),
    )
    print("Wrist scan", factor, report, flush=True)
    return table, wrist, report


def unchanged(initial, result):
    """Protect separation, support and physical drive limits in each paired scan."""
    a, _, before = initial
    b, _, after = result
    if before["trajectory_sha256"] != after["trajectory_sha256"]:
        raise ArithmeticError("Wrist update changed a release or the ball trajectory")
    np.testing.assert_array_equal(a[..., 12], b[..., 12])
    if (
        after["wrist_peak"] >= 1
        or any(
            after[k] > before[k]
            for k in (
                "wrist_peak",
                "max_demand",
                "saturated",
                "early_unloaded",
                "unloaded",
            )
        )
        or after["max_speed"] >= 1.0
    ):
        raise ArithmeticError("Regressed drive or foot support on wrist scans")


class Trial:
    """Differentiate from the last unmodified state through every substep."""

    def __init__(self, model, initial, control, factor, programs):
        if model.actuator(YAW).name != "right_wrist_yaw":
            raise ValueError("Unexpected motor order")
        self.sim = LaunchAdjoint(model)
        self.pad = ContactTangent(self.sim, compact=True, programs=programs)
        self.control = control[OFFSET * factor : WINDOW * factor]
        self.basis = basis()[OFFSET:].repeat(factor, axis=0)
        early = self.sim.forward(initial[1:], control[: OFFSET * factor])
        self.initial = early.states[-1]
        self.before = self.sim.forward(self.initial, self.control)
        self.feet = self.pad.measure(self.before).foot_n

    def cost(self, delta, linear):
        n = COUNT if linear else 0
        u = self.control + self.basis @ delta
        trace = self.sim.forward(self.initial, u)
        contact = self.pad.measure(trace)
        if contact.hand_n.max() > 1e-6:
            raise ArithmeticError("Hand recontact during wrist adjustment")
        np.testing.assert_array_equal(
            trace.states[:, 36:43], self.before.states[:, 36:43]
        )
        np.testing.assert_array_equal(
            trace.states[:, 78:84], self.before.states[:, 78:84]
        )
        du = self.basis[..., :n]
        if linear:
            dx, dc = self.pad.push(trace, du)
            df = dc.foot_n
        else:
            dx = np.empty((*trace.states.shape, 0))
            df = np.empty((*self.feet.shape, 0))
        rate, de = drive_demand(self.sim.model, trace.states, dx, u, du)
        loss = NormalEquations(n)
        for top, tol in (
            (0.905, 0.001),
            (0.947, 0.000211),
            (0.963, 0.000079),
            (0.979, 0.000016),
        ):
            loss.cap(rate[:, YAW], top, tol, de[:, YAW])
        loss.cap(rate, 0.985, 0.000025, de)
        shift = trace.states - self.before.states
        loss.add(shift[:, 7:36], 0.001, dx[:, 7:36])
        loss.add(shift[-1, 7:36], 0.0001, dx[-1, 7:36])
        loss.add(shift[:, 49:78], 0.28, dx[:, 49:78])
        loss.add(shift[-1, 49:78], 0.014, dx[-1, 49:78])
        loss.add(contact.foot_n - self.feet, 0.5, df)
        return loss, float(abs(rate[:, YAW]).max()), trace.contacts

    def derivative(self, delta, seed):
        direction = np.random.default_rng(seed).normal(size=COUNT)
        direction /= np.linalg.norm(direction)
        current, _, signature = self.cost(delta, True)

        def at(h):
            value, _, keys = self.cost(delta + h * direction, False)
            return value.loss, keys

        result = native_derivative(at, signature)
        slope = 2 * float(current.gradient @ direction)
        ref = result["native"]
        error = abs(slope - ref) / max(1.0, abs(slope), abs(ref))
        if not np.isfinite(error) or error > MAX_GRADIENT_ERROR:
            raise ArithmeticError("Inconsistent wrist derivative")
        return dict(analytic=slope, relative_error=error, **result)


def evaluate(pool, trials, delta, linear):
    n = COUNT if linear else 0
    cost = NormalEquations(n)
    peak = 0.0
    for value, ratio, _ in contact_results(
        pool, lambda t: t.cost(delta, linear), trials
    ):
        cost.loss += value.loss
        cost.gram += value.gram
        cost.gradient += value.gradient
        peak = max(peak, ratio)
    w = np.pad(delta, 2)
    dw = np.pad(np.eye(COUNT)[:, :n], ((2, 2), (0, 0)))
    for i, scale in enumerate((0.00038, 0.00012, 0.000069)):
        cost.add(np.diff(w, n=i), scale, np.diff(dw, n=i, axis=0))
    return cost, peak


@torch.no_grad()
def fit(initial, aim, output, *, workers=1):
    """Find the strongest wrist demands, then validate the fit on all training corners."""
    if workers < 1 or output.exists():
        raise ValueError("Expected a fresh wrist checkpoint and positive workers")
    torch.set_num_threads(1)
    teacher = Deployment(initial / "deploy")
    model = teacher.model()
    source = initial / "deploy/court.xml"
    actor = read_policy(model, aim).eval().requires_grad_(False)
    digest = file_sha256(aim / "run.json")
    info = json.loads((aim / "run.json").read_bytes())
    if (
        info.get("kind") != "g1-substep-correction"
        or actor.source_sha256 != info.get("checkpoint_sha256")
        or actor.ball_response is None
        or actor.ball_response.substep_wave is None
        or actor.handoff_wave is None
        or actor.substep_stance is not None
        or "wrist" in info
        or "stance" in info
        or any(info["teacher"].get(k) != v for k, v in lineage(teacher).items())
    ):
        raise ValueError("Expected a refined arm calibration before stance")
    original = actor.ball_response.substep_wave.numpy().copy()
    programs = ContactPrograms()
    trials = []
    chosen = []
    probes = []
    before = {}
    for factor in FACTORS:
        result = _scan(source, actor, teacher, factor, workers)
        before[factor] = result
        ranks = result[1]
        schedule = {}
        for pos in np.argsort(-ranks.ravel(), kind="stable")[:6]:
            i, j = map(int, np.unravel_index(pos, ranks.shape))
            schedule.setdefault(i, []).append(j)
        probes.append(len(trials))
        for i, slots in schedule.items():
            profile = feet.domains()[i]
            m, states, commands, _ = feet.prepare(
                source, actor, profile, substeps=factor, pickup=teacher
            )
            for j in slots:
                trial = Trial(m, states[j], commands[j], factor, programs)
                _, peak, _ = trial.cost(np.zeros(COUNT), False)
                # Check the full launch window against the longer stance scan.
                np.testing.assert_allclose(peak, ranks[i, j], atol=1e-8, rtol=0)
                trials.append(trial)
                chosen.append(dict(factor=factor, profile=profile, slot=j))
    zero = np.zeros(COUNT)
    values = zero.copy()
    history = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k in range(10):
            loss, peak = evaluate(pool, trials, values, True)
            history.append(
                dict(step=k, loss=loss.loss, wrist_peak=peak, delta_rad=values.tolist())
            )
            print("Wrist APG", k, loss.loss, peak, flush=True)
            if k == 9:
                break
            direction = bounded_direction(
                loss.gram + np.eye(COUNT) * 2e5, loss.gradient, values, limit=LIMIT
            )
            for alpha in (1.0, 0.54, 0.23, 0.071, 0.013):
                candidate = np.clip(values + alpha * direction, -LIMIT, LIMIT)
                new, _ = evaluate(pool, trials, candidate, False)
                if new.loss < loss.loss * (1.0 - 1e-8):
                    values = candidate
                    break
            else:
                break
    checks = []
    for factor, i in zip(FACTORS, probes, strict=True):
        for stage, z in (("initial", zero), ("final", values)):
            result = trials[i].derivative(z, 225 + factor + 17 * (stage == "final"))
            checks.append(dict(factor=factor, stage=stage, **result))
    install(actor, original, values)
    after = {}
    for factor in FACTORS:
        result = _scan(source, actor, teacher, factor, workers)
        unchanged(before[factor], result)
        after[factor] = result[2]
    bounds = actor.command_margin(model)
    if bounds["min_margin_rad"] <= 0:
        raise ArithmeticError("Invalid wrist command envelope")
    verify_samples(aim / "run.json", digest)
    verify_samples(aim / "checkpoint.json", info["checkpoint_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    info.update(
        command_bounds=bounds,
        checkpoint_sha256=file_sha256(path),
        wrist=dict(
            initial_sha256=digest,
            first_tick=FIRST,
            last_tick=FIRST + COUNT - 1,
            motor=model.actuator(YAW).name,
            limit_rad=LIMIT,
            selected=chosen,
            before={k: v[2] for k, v in before.items()},
            after=after,
            history=history,
            gradient=checks,
        ),
    )
    write_json(output / "run.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("initial", "aim", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    fit(**vars(parser.parse_args()))
