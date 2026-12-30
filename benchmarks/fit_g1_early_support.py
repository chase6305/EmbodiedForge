"""Fit G1 support after the 36th pose, through tick 139.

An optional warm start fixes the reference hand loading and launch state.
Keep the eight prequeued targets unchanged. Arm changes require fresh
second-decision readings, nominal aim, material response and stance fits.
Selections from mine_g1_grip_clock.py also protect individual pad normals
on the same 150 ms interval at each native integration rate.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import g1_early_guard as guard
import g1_early_loss as cost
import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from fit_g1_rise import check, evaluate
from g1_ball_trials import _initial
from g1_contact_trials import spec, trial_model
from g1_lift_readout import support_signals
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import LIMIT, SPAN, WINDOW, check_lineage, combine, design
from g1_rise import load_update
from mujoco import rollout
from scipy.linalg import cho_factor, cho_solve

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

REGRESSIONS = (
    (342, 14),
    (2798, 16),
    (5517, 25),
    (4502, 15),
    (2466, 26),
    (3115, 24),
    (2256, 21),
    (2138, 21),
    (3348, 20),
    (1962, 20),
    (3474, 13),
)


def schedule(training, profiles=48):
    """Balance known wrist contacts, random lifts and the solver corners."""
    if not 2 <= profiles <= len(cases.CORNERS):
        raise ValueError("Choose between 2 and 128 profiles per clock")
    rng = np.random.default_rng(627612)
    for factor in (4, 2, 1):
        for i in rng.permutation(len(cases.CORNERS))[:profiles]:
            yield dict(
                kind="corner",
                profile=int(i),
                radius_mm=float(rng.choice(cases.RADII)),
                slots=rng.choice(32, 2, replace=False).tolist(),
                substeps=factor,
            )
    for i, j in REGRESSIONS:
        if i < training:
            for nominal in (False, True):
                yield dict(
                    kind="paired", profile=i, nominal=nominal, slots=[j], substeps=1
                )
    for i in rng.permutation(training)[:profiles]:
        yield dict(
            kind="paired",
            profile=int(i),
            nominal=False,
            slots=rng.choice(28, 2, replace=False).tolist(),
            substeps=1,
        )


def start(source, trial, factor, *, guard_lift=False):
    """The input history includes the original noise batch, before slot selection."""
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError("Expected 1, 2, or 4 integration steps per motor tick")
    m = trial_model(source, spec(trial.dynamics), trial.shift)
    init, ctrl = _initial(m, trial.positions)
    m.opt.timestep = DT / factor
    lag = trial.delay
    t = np.arange(WINDOW.start + int(lag.max()))
    before = ctrl[np.maximum(0, t - lag[:, None])]
    x = rollout.rollout(m, mj.MjData(m), init, before.repeat(factor, axis=1))[0][
        :, factor - 1 :: factor
    ]
    angles = grip.measure(
        x[:, :, 8:37],
        first_step=1,
        sigma=trial.sigma,
        seed=deepcopy(trial.seed),
        windows=WINDOW.windows,
    )
    if trial.previous is not None and factor == 1:
        np.testing.assert_array_equal(angles, trial.previous[:, : WINDOW.width])
    state = x[np.arange(len(lag)), WINDOW.start + lag - 1, 1:]
    initial = m, state, ctrl[WINDOW.start : grip.LIFT.start], angles
    if not guard_lift:
        return *initial, None
    noise = trial.sigma * grip.encoder_noise(
        (len(lag),), deepcopy(trial.seed), windows=grip.LIFT.windows
    )

    def reading(j, support):
        last = WINDOW.start + int(lag[j])
        prefix = x[j, grip.FIRST - 1 : last, 8:37][:, grip.JOINTS].copy()
        targets = ctrl[guard.WINDOW].copy()
        targets[:, 12:] += support[SPAN : SPAN + len(targets)]
        return guard.Reading(prefix, noise[j].copy(), targets)

    return *initial, reading


def clock_spans(slots, ticks, factor):
    """Validate the optional 2 ms reference slots before building a graph."""
    if ticks is None:
        return {}
    if (
        not isinstance(ticks, list)
        or len(ticks) != len(slots)
        or not any(t is not None for t in ticks)
        or any(
            t is not None
            and (type(t) is not int or not WINDOW.start <= t <= grip.LIFT.start - 75)
            for t in ticks
        )
    ):
        raise ValueError("Expected a 150 ms motor interval per aligned slot")
    return {
        j: slice((t - WINDOW.start) * factor, (t - WINDOW.start + 75) * factor)
        for j, t in zip(slots, ticks, strict=True)
        if t is not None
    }


class World:
    def __init__(
        self,
        source,
        trial,
        weights,
        item,
        programs,
        *,
        continuous=False,
        reserve=False,
        balance=False,
        limit_slip=False,
        retain_support=False,
        spread_tip_load=False,
        guard_lift=False,
        shells=None,
        clock_stage=None,
    ):
        self.clock_stage = clock_stage
        self.shells = shells
        self.guard_weights = weights if guard_lift else None
        self.encoder_width = grip.LIFT.width if guard_lift else 0
        self.reserve = reserve
        self.balance = balance
        self.limit_slip = limit_slip
        self.spread_tip_load = spread_tip_load
        self.factor = item["substeps"]
        m, x, ctrl, obs, reading = start(
            source, trial, self.factor, guard_lift=guard_lift
        )
        self.sim = LaunchAdjoint(m)
        aligned = clock_spans(item["slots"], item.get("clock_ticks"), self.factor)
        self.tangent = ContactTangent(
            self.sim,
            sliding=True,
            compact=True,
            programs=programs,
            friction=bool(aligned),
        )
        encoded = support_signals(obs, weights)
        self.shots = []
        slots = item["slots"]
        if (
            not slots
            or len(set(slots)) != len(slots)
            or not all(type(j) is int and 0 <= j < len(obs) for j in slots)
        ):
            raise ValueError("Invalid support training slots")
        for j in slots:
            u = ctrl.copy()
            u[:, 12:] += np.einsum(
                "d,dti->ti", encoded[j], weights["support_waves"][:, :SPAN]
            )
            tr = self.sim.forward(x[j], u.repeat(self.factor, axis=0))
            measured = self.tangent.measure(tr)
            old = cost.reference(
                u,
                tr.states,
                measured,
                self.factor,
                continuous=continuous,
            )
            if j in aligned:
                old.clock_span = aligned[j]
                old.clock_floor = float(measured.tip_normal_n[aligned[j]].min())
            if reading is not None:
                support = np.einsum("d,dti->ti", encoded[j], weights["support_waves"])
                old.lift = reading(j, support)
            if retain_support:
                old.retained = cost.retained_span(old.force, self.factor, old.span)
            self.shots.append((x[j], encoded[j], old))

    def run(self, z, *, linearize, contacts=None):
        factor = self.factor
        matrix = design()
        du = (matrix if linearize else matrix[..., :0]).repeat(factor, axis=0)
        output = []
        for x, features, old in self.shots:
            ctrl = old.ctrl + matrix @ (features @ z)
            tr = self.sim.forward(x, ctrl.repeat(factor, axis=0))
            if contacts is not None and self.guard_weights is None:
                contacts.append(tr.contacts.copy())
            c = self.tangent.measure(tr)
            if linearize:
                dx, dc = self.tangent.push(tr, du)
            else:
                dx = np.empty((*tr.states.shape, 0))
                dc = type(c)(*(np.empty((*v.shape, 0)) for v in vars(c).values()))
            part, stats = cost.score(
                self.sim.model,
                old,
                tr,
                c,
                dx,
                dc,
                du,
                factor,
                reserve=self.reserve,
                balance=self.balance,
                limit_slip=self.limit_slip,
                spread_tip_load=self.spread_tip_load,
                clock_stage=self.clock_stage,
            )
            if self.guard_weights is not None:
                guard.extend(
                    self.sim,
                    self.tangent,
                    self.guard_weights,
                    old,
                    tr,
                    dx,
                    factor,
                    part,
                    stats,
                    contacts,
                    shells=self.shells,
                )
            output.append((part, features, stats))
        return output


def bounded_direction(gram, gradient, current, *, limit=LIMIT):
    """Solve the damped Gauss-Newton step with box limits on the new nodes.

    Reuse a single factorization. Each bound adds one inverse column to
    the small Schur complement. A node can leave its bound when coupling
    with other active nodes reverses the sign of its multiplier.
    """
    z = current.ravel()
    if not np.isfinite(z).all() or limit <= 0 or np.max(np.abs(z)) > limit:
        raise ValueError("Invalid initial support amplitudes")
    factor = cho_factor(gram)
    free = cho_solve(factor, -gradient)
    active = {}
    columns = {}
    step = np.zeros_like(free)
    for _ in range(4 * z.size + 2):
        candidate = free.copy()
        if active:
            ids = np.array(list(active))
            signs = np.array(list(active.values()))
            target = signs * limit - z[ids]
            basis = np.column_stack([columns[i] for i in ids])
            multipliers = np.linalg.solve(basis[ids], free[ids] - target)
            candidate -= basis @ multipliers
            candidate[ids] = target
        # Start from a feasible point and stop at the first new face.
        lo, hi = -limit - z, limit - z
        crossing = (candidate < lo) | (candidate > hi)
        if crossing.any():
            signs_all = np.sign(candidate)
            fraction = np.full(z.size, np.inf)
            np.divide(
                signs_all * limit - z - step,
                candidate - step,
                out=fraction,
                where=crossing,
            )
            hit = int(fraction.argmin())
            step += fraction[hit] * (candidate - step)
            np.clip(step, lo, hi, out=step)
            active[hit] = signs_all[hit]
            step[hit] = active[hit] * limit - z[hit]
            if hit not in columns:
                unit = np.zeros_like(free)
                unit[hit] = 1
                columns[hit] = cho_solve(factor, unit)
            continue
        if active and (signs * multipliers).min() < 0:
            del active[ids[(signs * multipliers).argmin()]]
            step = candidate
            continue
        return candidate.reshape(current.shape)
    raise ArithmeticError("Early support active set failed to converge")


def bounded_trial(initial, proposal, *, limit=LIMIT):
    """Preserve feasibility even after subtracting and re-adding the warm start."""
    trial = np.clip(initial + proposal, -limit, limit) - initial
    outside = np.abs(initial + trial) > limit
    trial[outside] = np.nextafter(trial[outside], 0)
    return trial


def optimize(worlds, initial, pool, updates, *, limit_slip=False, penalty_rate=0.85e6):
    delta = np.zeros_like(initial)
    history = []
    nodes = [initial]
    for i in range(updates):
        base, report = evaluate(
            pool, worlds, delta, linearize=True, penalty_rate=penalty_rate
        )
        if not i:
            baseline = report
            print("Start", report, flush=True)
        base.gram.flat[:: delta.size + 1] += 0.55e6 * len(worlds)
        direction = bounded_direction(base.gram, base.gradient, initial + delta)
        for alpha in (
            1,
            0.68,
            0.45,
            0.31,
            0.19,
            0.125,
            0.08,
            0.05,
            0.03,
            0.02,
            0.01,
            0.005,
        ):
            trial = bounded_trial(initial, delta + alpha * direction)
            try:
                new, stats = evaluate(
                    pool, worlds, trial, linearize=False, penalty_rate=penalty_rate
                )
            except UnsupportedContact:
                continue
            if (
                new.loss < base.loss
                and stats["peak_demand"] < max(1.0, report["peak_demand"])
                and stats["min_span_margin_n"] >= -1e-9
                and stats.get("min_clock_margin_n", 0) >= -1e-9
                and stats.get("clock_interrupted", 0)
                <= report.get("clock_interrupted", 0)
                and stats["max_drift_mm"] <= 1.7
                and (not limit_slip or cost.preserves_grip(baseline, stats))
                and (
                    "min_lift_guard_mm" not in baseline
                    or guard.preserves_margin(baseline, stats)
                )
            ):
                delta = trial
                active = int(np.sum(np.abs(initial + trial) >= LIMIT - 1e-14))
                history.append(
                    dict(update=i + 1, alpha=alpha, active_bounds=active, **stats)
                )
                nodes.append(initial + trial)
                print(history[-1], flush=True)
                break
        else:
            break
    if not history:
        raise ArithmeticError("No improving early support update")
    return baseline, history, np.stack(nodes)


def fit(
    source,
    trials,
    rise,
    output,
    *,
    workers=1,
    updates=9,
    profiles=48,
    selection=None,
    warm_start=None,
    initial_gain=1.0,
    continuous_span=True,
    drive_reserve=False,
    balance_tips=False,
    limit_tip_slip=False,
    retain_support=False,
    spread_tip_load=False,
    guard_lift=False,
    shell_clearance=False,
    clock_stage=None,
):
    if clock_stage is not None and (
        clock_stage not in cost.CLOCK_STAGES
        or not warm_start
        or initial_gain != 1
        or selection is None
    ):
        raise ValueError(
            "A clock stage requires a verified selection and unscaled warm start"
        )
    stage = cost.CLOCK_STAGES.get(clock_stage)
    if stage is not None:
        spread_tip_load = shell_clearance = drive_reserve = True
    guard_lift = guard_lift or shell_clearance
    retain_support = retain_support or spread_tip_load
    limit_tip_slip = limit_tip_slip or retain_support
    if min(workers, updates) < 1 or not 0 < initial_gain <= 1:
        raise ValueError("Invalid support fit schedule")
    if limit_tip_slip and not continuous_span:
        raise ValueError("Limiting fingertip slip requires a continuous support span")
    balance_tips = balance_tips or limit_tip_slip
    rows, base, meta = cases.training(source, trials)
    rise_hash = file_sha256(rise / "run.json")
    _, previous = load_update(rise, source, meta["lift_sha256"])
    if previous["pairs_sha256"] != meta["pairs_sha256"]:
        raise ValueError("Different rise training data")
    initial = np.zeros((len(base["support_waves"]), design().shape[-1]))
    lineage = {}
    if stage is not None:
        lineage["clock_stage"] = dict(name=clock_stage, **asdict(stage))
    shells = None
    if shell_clearance:
        import g1_shell_loss

        shells = g1_shell_loss.library()
        lineage["shell_sha256"] = g1_shell_loss.identity(shells)
    if guard_lift:
        lineage["guard_lift"] = True
    if retain_support:
        lineage["retain_support"] = True
    if spread_tip_load:
        lineage["spread_tip_load"] = True
        lineage["preserve_tip_paths"] = True
    if limit_tip_slip:
        lineage["limit_tip_slip"] = True
    if balance_tips:
        lineage["balance_tips"] = True
    if warm_start:
        lineage["warm_start_sha256"] = file_sha256(warm_start / "run.json")
        record = json.loads((warm_start / "run.json").read_bytes())
        check_lineage(record, previous, rise_hash)
        verify_samples(warm_start / "nodes.npy", record["nodes_sha256"])
        initial = np.load(warm_start / "nodes.npy", allow_pickle=False) * initial_gain
        lineage["initial_gain"] = initial_gain
    late_nodes = np.load(rise / "nodes.npy", allow_pickle=False)[-1]
    weights = combine(base, initial, late_nodes, 1.0)
    if selection is None:
        selected = list(schedule(len(rows), profiles))
    else:
        lineage["selection_sha256"] = file_sha256(selection)
        selected = json.loads(selection.read_bytes())
    if not isinstance(selected, list) or not selected:
        raise ValueError("Empty early support batch")
    if any("clock_ticks" in item for item in selected):
        if not warm_start or initial_gain != 1 or selection is None:
            raise ValueError("A clock selection requires the original warm start")
        manifest = selection.parent / "run.json"
        lineage["clock_selection_sha256"] = file_sha256(manifest)
        alignment = json.loads(manifest.read_bytes())
        if (
            alignment["kind"] != "g1-clock-cases"
            or alignment["population"] != "training"
            or alignment["warm_start_sha256"] != lineage["warm_start_sha256"]
            or alignment["selection_sha256"] != lineage["selection_sha256"]
            or alignment["pairs_sha256"] != meta["pairs_sha256"]
            or alignment["court_sha256"] != meta["court_sha256"]
            or alignment["aligned"]
            != sum(
                len(clock_spans(c["slots"], c.get("clock_ticks"), c["substeps"]))
                for c in selected
            )
        ):
            raise ValueError("Mismatched anchored grip training cases")
        if (alignment.get("only_aligned") or clock_stage == "onset") and alignment[
            "aligned"
        ] != sum(len(item["slots"]) for item in selected):
            raise ValueError("Every onset trial needs a fixed motor interval")
    elif stage is not None:
        raise ValueError("Missing fixed motor intervals for clock stage")
    programs = ContactPrograms()
    worlds = []
    for k, item in enumerate(selected):
        trial = cases.training_trial(rows, item)
        worlds.append(
            World(
                source,
                trial,
                weights,
                item,
                programs,
                continuous=continuous_span,
                reserve=drive_reserve,
                balance=balance_tips,
                limit_slip=limit_tip_slip,
                retain_support=retain_support,
                spread_tip_load=spread_tip_load,
                clock_stage=stage,
                guard_lift=guard_lift,
                shells=shells,
            )
        )
        if k % 32 == 0 or k + 1 == len(selected):
            print("Prepared", k + 1, len(selected), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        baseline, history, nodes = optimize(
            worlds,
            initial,
            pool,
            updates,
            limit_slip=limit_tip_slip,
            penalty_rate=stage.penalty_rate if stage else 0.85e6,
        )
    checks = []
    for factor in sorted({w.factor for w in worlds}):
        world = next(w for w in worlds if w.factor == factor)
        for step in (0, len(history)):
            result = check(world, nodes[step] - initial)
            checks.append(dict(substeps=factor, update=step, **result))
            print(factor, step, result["relative_error"], flush=True)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    verify_samples(rise / "nodes.npy", previous["nodes_sha256"])
    verify_samples(rise / "run.json", rise_hash)
    if warm_start:
        verify_samples(warm_start / "run.json", lineage["warm_start_sha256"])
        verify_samples(warm_start / "nodes.npy", record["nodes_sha256"])
    if selection is not None:
        verify_samples(selection, lineage["selection_sha256"])
        if "clock_selection_sha256" in lineage:
            verify_samples(
                selection.parent / "run.json", lineage["clock_selection_sha256"]
            )
            lineage["clock_ticks"] = [
                item.pop("clock_ticks", None) for item in selected
            ]
    final = combine(base, nodes[-1], late_nodes, 1.0)
    expected = weights["support_waves"].copy()
    for i, w in enumerate(nodes[-1] - initial):
        expected[i, :SPAN] += (design() @ w)[:, 12:]
    np.testing.assert_allclose(final["support_waves"], expected, atol=2e-14, rtol=0)
    output.mkdir(exist_ok=False, parents=True)
    write_json(
        output / "run.json",
        dict(
            kind="g1-early-support",
            deployment=False,
            continuous_span=continuous_span,
            mujoco=mj.__version__,
            support_timing=WINDOW.contract(),
            drive_reserve=drive_reserve,
            before_sha256=meta["lift_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            court_sha256=meta["court_sha256"],
            rise_run_sha256=rise_hash,
            cases=selected,
            profiles=len(worlds),
            shots=baseline["shots"],
            initial=baseline,
            history=history,
            checks=checks,
            nodes_sha256=write_array(output / "nodes.npy", nodes[-1]),
            updates_sha256=write_array(output / "updates.npy", nodes),
            **lineage,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "trials", "rise", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, default=9)
    parser.add_argument("--profiles", type=int, default=48)
    parser.add_argument(
        "--continuous-span",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Prefer an uninterrupted 150 ms support interval in each warm start",
    )
    parser.add_argument(
        "--drive-reserve",
        action="store_true",
        help="Increase the penalty on near-limit drive requests throughout the early pickup",
    )
    parser.add_argument(
        "--balance-tips",
        action="store_true",
        help="Penalize excessive tip force and sliding while supporting the weakest digit",
    )
    parser.add_argument(
        "--limit-tip-slip",
        action="store_true",
        help="Limit individual fingertip travel and speed on fixed 150 ms spans. Includes --balance-tips.",
    )
    parser.add_argument(
        "--shell-clearance",
        action="store_true",
        help="Differentiate clearance to both wrist meshes. Includes --guard-lift.",
    )
    parser.add_argument(
        "--guard-lift",
        action="store_true",
        help="Differentiate the first 50 ms of the next decision to protect wrist clearance.",
    )
    parser.add_argument(
        "--retain-support",
        action="store_true",
        help="Protect all initial 150 ms windows with at least 0.15 N on each tip. Includes --limit-tip-slip.",
    )
    parser.add_argument(
        "--spread-tip-load",
        action="store_true",
        help="Limit reliance on one tip per hand during pickup. Includes --retain-support.",
    )
    parser.add_argument(
        "--clock-stage",
        choices=tuple(cost.CLOCK_STAGES),
        help="Strengthen aligned fingertip support with slip, wrist and drive safeguards",
    )
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--initial-gain", type=float, default=1.0)
    parser.add_argument(
        "--selection",
        type=Path,
        help="Explicit training slots, supported clocks and profiles",
    )
    fit(**vars(parser.parse_args()))
