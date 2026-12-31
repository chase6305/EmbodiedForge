"""Fit the last five G1 pitch pulses after correcting a refined release.

The correction uses the lift gate already inside the policy. Training checks
both native integration clocks, including the force at every substep. It
never issues a new target before tick 272. The held-out ONNX audit remains
a separate replay, independent of the calibration scans.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from fit_g1_foot_load import solve
from g1_foot_load import START, WINDOW, extend_selection, scan, select, summarize
from g1_foot_loss import audit, batches, controls
from g1_lift_storage import verify_samples
from g1_substep_trials import lineage

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FACTORS = (2, 4)
WEIGHT_LIMIT = 5.2


@torch.no_grad()
def install(actor, values):
    """Materialize the same basis used to differentiate native recoveries."""
    actor.enable_substep_stance()
    shape = tuple(actor.substep_stance.shape)
    if (
        values.shape != (1, int(np.prod(shape)))
        or not np.isfinite(values).all()
        or abs(values).max() > WEIGHT_LIMIT
    ):
        raise ValueError("Invalid substep pitch parameters")
    actor.substep_stance.copy_(torch.from_numpy(values.reshape(shape)))
    delta = actor.substep_stance_delta().numpy()
    expected = controls(actor) @ values[0]
    if delta[:WINDOW].any():
        raise ArithmeticError("Refined stance altered the launch")
    np.testing.assert_allclose(
        expected[: len(delta) - WINDOW], delta[WINDOW:], atol=1e-14, rtol=0
    )


def rank(reports):
    """Rank first by loss of contact, then by the weakest geometric margin."""
    return (
        sum(r["early_unloaded"] for r in reports.values()),
        sum(r["unloaded"] for r in reports.values()),
        max(max(r["max_gap_mm"]) for r in reports.values()),
        -min(min(r["min_n"]) for r in reports.values()),
    )


def evaluate(source, actor, teacher, workers):
    scores, summaries = {}, {}
    for factor in FACTORS:
        table = scan(source, actor, workers, substeps=factor, pickup=teacher)
        report = summarize(table)
        if report["last_hand_tick"] >= START - 1:
            raise ValueError("Hand contact overlaps the proposed recovery")
        scores[factor] = table
        summaries[factor] = report
        print("foot scan", factor, report, flush=True)
    return scores, summaries


def fit_round(groups, weights, pool, count, *, reinforce):
    for group in groups:
        group.reinforce = reinforce
    history = []
    for item in solve(
        groups,
        count,
        weights,
        step_limit=0.85 if reinforce else 0.6,
        weight_limit=WEIGHT_LIMIT if reinforce else 3.2,
        pool=pool,
    ):
        history.append(item)
        print("stance", item["step"], item["loss"], item["min_force_n"], flush=True)
    return history


def unchanged(before, after):
    """No pitch update may change the handoff time or any earlier minimum."""
    for factor in FACTORS:
        np.testing.assert_array_equal(
            before[factor][..., [6, 7, 12]], after[factor][..., [6, 7, 12]]
        )


@torch.no_grad()
def fit(
    initial,
    aim,
    output,
    workers=1,
    profiles=10,
    slots=6,
    updates=15,
    refinements=1,
):
    if min(workers, updates, profiles, slots) < 1 or refinements < 0:
        raise ValueError("Expected positive fit sizes and nonnegative refinements")
    torch.set_num_threads(1)
    teacher = Deployment(initial / "deploy")
    model = teacher.model()
    source = initial / "deploy/court.xml"
    actor = read_policy(model, aim).eval().requires_grad_(False)
    info = json.loads((aim / "run.json").read_bytes())
    if (
        info.get("kind") != "g1-substep-correction"
        or actor.source_sha256 != info.get("checkpoint_sha256")
        or actor.ball_response is None
        or actor.ball_response.substep_wave is None
        or actor.substep_stance is not None
        or any(info["teacher"].get(k) != v for k, v in lineage(teacher).items())
    ):
        raise ValueError("Expected a paired release pulse and its original pickup")
    aim_digest = file_sha256(aim / "run.json")
    values = np.zeros((1, controls(actor).shape[-1]))
    install(actor, values)
    original, before = evaluate(source, actor, teacher, workers)
    current = original
    best, best_values = before, values.copy()
    rounds = []
    selection = {k: select(original[k], count=profiles, shots=slots) for k in FACTORS}
    programs = ContactPrograms()
    for step in range(refinements + 1):
        # Linearize every round around the original commands and solve for
        # the absolute weights, even when adding previously unseen weak feet.
        install(actor, np.zeros_like(values))
        if step:
            selection = {
                k: extend_selection(selection[k], current[k], limit=24) for k in FACTORS
            }
        groups = []
        samples = {}
        for factor in FACTORS:
            group = batches(
                source,
                actor,
                selection[factor],
                original[factor],
                substeps=factor,
                pickup=teacher,
                programs=programs,
            )
            samples[factor] = group[0]
            groups.extend(group)
        start = best_values.copy()
        values[:] = start
        warmup = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if step == 0:
                warmup = fit_round(groups, values, pool, 6, reinforce=False)
            history = fit_round(groups, values, pool, updates, reinforce=True)
        checks = []
        for factor, sample in samples.items():
            for stage, w in (("initial", start), ("fitted", values)):
                seed = 17519 + factor + 10 * step + 100 * (stage == "fitted")
                checks.append(
                    dict(factor=factor, stage=stage, **audit(sample, w, seed))
                )
        install(actor, values)
        current, report = evaluate(source, actor, teacher, workers)
        unchanged(original, current)
        accepted = rank(report) < rank(best)
        if accepted:
            best, best_values = report, values.copy()
        rounds.append(
            dict(
                round=step,
                selection=selection,
                warmup=warmup,
                history=history,
                gradient=checks,
                weights=values.tolist(),
                scans=report,
                accepted=accepted,
            )
        )
        if rank(best)[1] == 0 and rank(best)[2] < -0.02 and rank(best)[3] < -8:
            break

    install(actor, best_values)
    bounds = actor.command_margin(model)
    if bounds["min_margin_rad"] <= 0 or rank(best) > rank(before):
        raise ArithmeticError("Invalid refined stance")
    verify_samples(aim / "checkpoint.json", info["checkpoint_sha256"])
    verify_samples(aim / "run.json", aim_digest)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    write_json(
        output / "run.json",
        dict(
            **{
                **info,
                "checkpoint_sha256": file_sha256(path),
                "command_bounds": bounds,
            },
            stance=dict(
                initial_sha256=aim_digest,
                first_tick=START,
                factors=FACTORS,
                before=before,
                after=best,
                rounds=rounds,
            ),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "aim", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profiles", type=int, default=10)
    parser.add_argument("--slots", type=int, default=6)
    parser.add_argument("--updates", type=int, default=15)
    parser.add_argument("--refinements", type=int, default=1)
    fit(**vars(parser.parse_args()))
