"""Refit the late arm motion without changing the 60–330 ms support interval.

All inputs to the second and third decisions are measured again from reset.
Keep the existing release only as a local reference during differentiation.
With --exchange use just eight release ticks and preserve the handoff state.
With --rolling also limit slip during the transfer between fingers.
With --tail-ridge use all ten measured support features for the late fit.
With --tail-center also replay the default throw and small deviations.
With --share-load use finer late arm splines and limit time on one digit.
With --steady-transfer also protect hand force during wrist acceleration.
With --refresh-release also evaluate the third decision on changed observations.
With --friction-margin reduce the sticking deficit in the 330–440 ms transfer.
With --match-surface-speed also limit pad speed and added travel on each throw.
With --balance-transfer constrain secondary contact and final middle-finger slip.
With --guide-release use the smooth actor only for proposing update directions.
With --guard-release protect headroom in the refreshed shooting commands.
Run the full observation, inverse, pressure and foot fits before deployment.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import numpy as np
from fit_g1_early_support import bounded_direction, bounded_trial
from fit_g1_rise import World, check, evaluate
from g1_lift_storage import verify_samples
from g1_prepared_support import load_prepared, save_tail
from g1_rise_design import GAINS, LIMIT, tail_columns, tail_design, tail_parent
from g1_rise_exchange import CONTINUATION
from mine_g1_prepared import measurements, merge

from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.hashing import file_sha256


def extremes(data, groups, keep):
    """Sample torque, sliding and single-digit extremes independently."""
    if keep < 1 or data.ndim != 2 or len(groups) != len(data):
        raise ValueError("Invalid tail training population")
    peak = (
        "tail_peak_demand" if "tail_peak_demand" in data.dtype.names else "peak_demand"
    )
    selected = np.zeros(data.size, dtype=bool)
    for key, count in (
        (peak, keep),
        ("right_single_ms", keep // 3),
        ("right_ring_only_ms", keep // 3),
        ("max_loaded_travel_mm", keep // 3),
        ("left_single_ms", keep // 5),
        ("peak_digit_n", keep // 5),
    ):
        if not np.isfinite(data[key]).all():
            raise ValueError("Nonfinite rise data")
        selected[np.argsort(-data[key], axis=None, kind="stable")[:count]] = True
    selected |= (data[peak] >= 1.0).ravel()
    return [
        dict(group, slots=np.flatnonzero(mask).tolist())
        for group, mask in zip(groups, selected.reshape(data.shape), strict=True)
        if mask.any()
    ]


def schedule(study, identity, keep):
    """Use only the three verified corner banks and the late training rows."""
    found, audits = [], {}
    for factor in (1, 2, 4):
        name = f"corners-{factor}"
        run, digest, values, groups, early = measurements(study / name, identity)
        if early or run["factor"] != factor:
            raise ValueError("Expected corner measurements for each integration clock")
        found.append(extremes(values, groups, keep))
        audits[name] = digest
    path = study / "matched/run.json"
    audits["matched"] = file_sha256(path)
    report = json.loads(path.read_bytes())
    if (
        report.get("kind") != "g1-matched-support"
        or report.get("population") != "rise"
        or any(report.get(k) != v for k, v in identity.items())
        or report["shots"] != sum(len(c["slots"]) for c in report["cases"])
    ):
        raise ValueError("Expected the prepared pickup's matched rise cases")
    return merge(*found, report["cases"]), audits


def regularize(result, stats, z, ridge, *, linearize):
    """Damp only the five new modes, with the same weight per shot.

    NormalEquations stores J.T @ r and J.T @ J for the squared norm.
    The exposure of each mode is fixed before the first affected command.
    """
    start = z[:GAINS].size
    extra = z[GAINS:].ravel()
    strength = stats["shots"] * ridge
    squared = np.square(extra).sum()
    result.loss += strength * squared
    if linearize:
        result.gradient[start:] += strength * extra
        result.gram.flat[start * (z.size + 1) :: z.size + 1] += strength
    if not np.isfinite(result.loss):
        raise ArithmeticError("Nonfinite late encoder penalty")
    stats["objective"] = float(result.loss / stats["shots"])
    stats["ridge"] = float(ridge * squared)


def retains_reserve(previous, current):
    """Once the teacher prefix is feasible, never reintroduce clipping."""
    keys = ("max_handoff_demand", "max_refreshed_demand")
    return all(previous[k] >= 1 or current[k] < 1 for k in keys) and current[
        "min_hand_n"
    ] >= min(1.5, previous["min_hand_n"])


def optimize(
    worlds,
    initial,
    pool,
    updates,
    *,
    exchange=False,
    tail_ridge=None,
    guard_release=False,
):
    """Bound absolute spline amplitudes and regularize only the correction."""
    z = np.zeros_like(initial)
    history, steps = [], [z]

    def evaluate_step(point, *, linearize):
        result, stats = evaluate(
            pool,
            worlds,
            point,
            linearize=linearize,
            penalty_rate=0.31e6,
            proposal=linearize,
        )
        if tail_ridge is not None:
            regularize(result, stats, point, tail_ridge, linearize=linearize)
        return result, stats

    for step in range(1, updates + 1):
        old, stats = evaluate_step(z, linearize=True)
        if step == 1:
            baseline = stats
            print("Start", stats, flush=True)
        old.gram.flat[:: z.size + 1] += 1.43e6 * len(worlds)
        delta = bounded_direction(old.gram, old.gradient, initial + z, limit=LIMIT)
        for alpha in (
            1,
            0.68,
            0.45,
            0.31,
            0.19,
            0.13,
            0.08,
            0.05,
            0.03,
            0.02,
            0.01,
            0.005,
        ):
            proposal = bounded_trial(initial, z + alpha * delta, limit=LIMIT)
            try:
                result, measured = evaluate_step(proposal, linearize=False)
            except UnsupportedContact:
                continue
            if (
                result.loss < old.loss
                and (
                    exchange
                    or measured["launch_change_mm"]
                    < max(34, 1.08 * stats["launch_change_mm"])
                )
                and measured["max_ball_shift_mm"] <= 1.85
                and measured["tail_peak_demand"] <= max(0.98, stats["tail_peak_demand"])
                and measured["min_guard_mm"] >= min(0.1, baseline["min_guard_mm"])
                and measured["min_hand_n"] >= min(1.5, baseline["min_hand_n"])
                and (not guard_release or retains_reserve(stats, measured))
            ):
                z = proposal
                steps.append(z)
                history.append(dict(update=step, alpha=alpha, **measured))
                print(history[-1], flush=True)
                break
        else:
            break
    if not history:
        raise ArithmeticError("No feasible improvement to the late rise")
    return baseline, history, np.stack(steps)


def fit(
    initial,
    trials,
    study,
    output,
    *,
    workers=1,
    updates=7,
    keep=28,
    selection=None,
    exchange=False,
    rolling=False,
    tail_ridge=None,
    tail_center=False,
    share_load=False,
    steady_transfer=False,
    refresh_release=False,
    guide_release=False,
    guard_release=False,
    friction_margin=False,
    match_surface_speed=False,
    balance_transfer=False,
):
    match_surface_speed = match_surface_speed or balance_transfer
    friction_margin = friction_margin or match_surface_speed
    guide_release = guide_release or guard_release
    refresh_release = refresh_release or guide_release
    steady_transfer = steady_transfer or refresh_release or friction_margin
    share_load = share_load or steady_transfer
    rolling = rolling or share_load or tail_ridge is not None
    exchange = exchange or rolling
    if min(workers, updates, keep) < 1:
        raise ValueError("Use positive numbers of updates, workers and cases")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    parent = study / "updates"
    digest = file_sha256(parent / "run.json")
    (base, current), config = load_prepared(parent, source, meta["lift_sha256"])
    if (
        "tail" in config
        or config["teacher_policy_sha256"] != teacher["policy_sha256"]
        or config["pairs_sha256"] != meta["pairs_sha256"]
    ):
        raise ValueError(
            "Expected an unrefined pickup from the same teacher and trials"
        )
    identity = dict(
        update_sha256=digest,
        court_sha256=meta["court_sha256"],
        pairs_sha256=meta["pairs_sha256"],
    )
    if selection is None:
        selected, audits = schedule(study, identity, keep)
        inputs = {study / name / "run.json": value for name, value in audits.items()}
    else:
        audits = {"selection": file_sha256(selection)}
        inputs = {selection: audits["selection"]}
        selected = json.loads(selection.read_bytes())
    if not isinstance(selected, list) or not selected or merge(selected) != selected:
        raise ValueError("Expected unique rise training cases")
    if tail_center:
        selected = merge(selected, cases.centered_cases())
    full = np.load(parent / "late.npy", allow_pickle=False)
    full = tail_parent(full, tail_ridge)
    actor = Deployment(source.parent)
    guide = None
    if guide_release:
        from g1_release_guide import LaunchGuide

        guide = LaunchGuide(initial, teacher)
    programs = ContactPrograms()
    worlds = []
    for i, case in enumerate(selected, start=1):
        worlds.append(
            World(
                source,
                actor,
                rows,
                current,
                case,
                programs,
                factor=case["substeps"],
                mixed=True,
                share=True,
                tail=True,
                exchange=exchange,
                rolling=rolling,
                full_modes=tail_ridge is not None,
                share_load=share_load,
                steady_transfer=steady_transfer,
                refresh_release=refresh_release,
                release_guide=guide,
                guard_release=guard_release,
                friction_margin=friction_margin,
                match_surface_speed=match_surface_speed,
                balance_transfer=balance_transfer,
            )
        )
        if i % 32 == 0 or i == len(selected):
            print("Prepared", i, len(selected), flush=True)
    initial_nodes = (
        np.zeros((len(full), tail_design(share_load=True).shape[-1]))
        if share_load
        else full[:, tail_columns()]
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        baseline, history, steps = optimize(
            worlds,
            initial_nodes,
            pool,
            updates,
            exchange=exchange,
            tail_ridge=tail_ridge,
            guard_release=guard_release,
        )
    checks = []
    for factor in sorted({w.factor for w in worlds}):
        world = next(w for w in worlds if w.factor == factor)
        for index in (0, len(history)):
            result = check(world, steps[index])
            checks.append(dict(substeps=factor, update=index, **result))
            print("Gradient", factor, index, result["relative_error"], flush=True)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    for path, expected in inputs.items():
        verify_samples(path, expected)
    if (
        load_prepared(parent, source, meta["lift_sha256"])[1] != config
        or cases.teacher_info(initial, meta) != teacher
    ):
        raise ValueError("Late rise inputs changed during training")
    record = dict(
        cases=selected,
        shots=baseline["shots"],
        audits=audits,
        initial=baseline,
        history=history,
        checks=checks,
    )
    if exchange:
        record["continuation_ticks"] = CONTINUATION
    if rolling:
        record["rolling"] = True
    if share_load:
        record["share_load"] = True
    if steady_transfer:
        record["steady_transfer"] = True
    if friction_margin:
        record["friction_margin"] = True
    if match_surface_speed:
        record["match_surface_speed"] = True
    if balance_transfer:
        record["balance_transfer"] = True
    if refresh_release:
        record["refresh_release"] = True
    if guide is not None:
        record["release_guide"] = guide.report()
    if guard_release:
        record["guard_release"] = True
    if tail_ridge is not None:
        record["tail_ridge"] = tail_ridge
    if tail_center:
        record["tail_center"] = True
    save_tail(parent, output, source, base, config, digest, steps, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "study", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, default=7)
    parser.add_argument(
        "--keep", type=int, default=28, help="Top demand count per clock"
    )
    parser.add_argument(
        "--selection", type=Path, help="Select explicit development cases"
    )
    parser.add_argument(
        "--tail-center",
        action="store_true",
        help="Include clean and near-nominal throws on all three solver clocks.",
    )
    parser.add_argument(
        "--exchange",
        action="store_true",
        help="Transfer load between fingers and track the first 16 ms of the release",
    )
    parser.add_argument(
        "--rolling",
        action="store_true",
        help="Limit loaded fingertip speed and travel while sharing load. Includes --exchange.",
    )
    parser.add_argument(
        "--share-load",
        action="store_true",
        help="Penalize single-digit support with finer late arm splines. Includes --rolling.",
    )
    parser.add_argument(
        "--balance-transfer",
        action="store_true",
        help="Keep a second finger close and limit middle pad travel. Includes --match-surface-speed.",
    )
    parser.add_argument(
        "--match-surface-speed",
        action="store_true",
        help="Match ball and pad speed through contact and limit extra travel on each shot. Includes --friction-margin.",
    )
    parser.add_argument(
        "--friction-margin",
        action="store_true",
        help="Reduce friction cone saturation and preserve support. Includes --steady-transfer.",
    )
    parser.add_argument(
        "--guard-release",
        action="store_true",
        help="Preserve refreshed release drive headroom. Includes --guide-release.",
    )
    parser.add_argument(
        "--guide-release",
        action="store_true",
        help="Use a continuous checkpoint tangent for proposals only. Includes --refresh-release.",
    )
    parser.add_argument(
        "--refresh-release",
        action="store_true",
        help="Recompute the first eight release commands in the late objective. Includes --steady-transfer.",
    )
    parser.add_argument(
        "--steady-transfer",
        action="store_true",
        help="Protect both hand forces, index approach and ball position. Includes --share-load.",
    )
    parser.add_argument(
        "--tail-ridge",
        type=float,
        help="Per-shot penalty on the five additional encoder modes. Includes --rolling.",
    )
    fit(**vars(parser.parse_args()))
