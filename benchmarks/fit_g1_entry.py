"""Fit a clearance-dependent arm motion after inverse aim calibration.

The frozen pressure policy estimates margin from the pre-launch encoders.
Use active training lifts for contact differentiation and model selection.
Measure the chosen checkpoint on the unused paired profiles afterwards.
All distances here describe a predicted free arc. Verify the exported
controller separately in the physical arena, including the follow-through.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from fit_g1_near_reach import report
from fit_g1_substep_release import optimize
from g1_ball_trials import load_trials
from g1_entry_cases import examples, groups, replay, select
from g1_entry_loss import Entry
from g1_lift_storage import verify_samples, write_array
from g1_pad_trials import load as load_extra
from g1_substep_corners import EPS_N
from g1_substep_release import check_gradient, pulse_basis, validate_pulse

from embodiedforge.basketball.adaptive import ENTRY_BAND_MM, ENTRY_LIMIT_RAD
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def rank(data, baseline, bounds):
    """Reject a gain in clearance paid for with lost support or torque clipping."""
    if (
        bounds["min_margin_rad"] <= 0
        or data["mean_error_mm"] > baseline["mean_error_mm"]
        or data["min_swept_mm"] <= baseline["min_swept_mm"]
        or data["new_touches"]
        or data["max_demand"] >= 1.0
        or data["max_speed"] >= 1.0
        or data["min_pair_n"] <= THRESHOLD_N
        or data["min_sole_n"] <= EPS_N
        or data["max_guard_n"] > EPS_N
        or data["recontacts"]
    ):
        return None
    return (
        data["predicted_touches"],
        data["worse_by_3mm"],
        -data["min_swept_mm"],
        data["mean_error_mm"],
    )


def train(
    source,
    teacher,
    rows,
    amounts,
    indices,
    workers,
    updates,
    *,
    preserve,
    distal=False,
    entry_offset=None,
    guard_growth=False,
):
    if not indices or min(indices) < 0 or max(indices) >= len(rows):
        raise ValueError("Unavailable entry training rows")
    samples = rows[indices]
    selected = amounts[indices]
    programs = ContactPrograms()
    worlds = [
        Entry(
            source,
            teacher,
            samples[ix],
            selected[ix],
            programs,
            preserve=preserve,
            distal=distal,
            guard_growth=guard_growth,
        )
        for ix in groups(samples)
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        history, waves = optimize(
            pool,
            worlds,
            updates,
            max_pulse_rad=ENTRY_LIMIT_RAD,
            pulse_offset=entry_offset,
        )
    rng = np.random.default_rng(9315)
    design = pulse_basis()
    checks = []
    for index in np.argsort([-w.gate.max() for w in worlds])[:2]:
        for step in (0, len(waves) - 1):
            direction = design @ rng.normal(size=design.shape[-1])
            result = check_gradient(worlds[index], waves[step], direction)
            checks.append(dict(world=int(index), update=step, **result))
    return waves, dict(
        training_rows=indices,
        preserve=preserve,
        **({"guard_growth": True} if guard_growth else {}),
        profiles=len(worlds),
        history=history,
        checks=checks,
    )


def fit(
    initial,
    trials,
    supplement,
    output,
    *,
    workers=1,
    shots=176,
    updates=9,
    refine=0,
    guide_release=False,
):
    if min(workers, shots, updates) < 1 or refine < 0:
        raise ValueError("Invalid entry calibration sizes")
    torch.set_num_threads(1)
    bundle = initial / "deploy"
    source = bundle / "court.xml"
    teacher = Deployment(bundle)
    model = teacher.model()
    actor = read_policy(model, initial / "train").eval().requires_grad_(False)
    info = json.loads((initial / "train/run.json").read_bytes())
    pairs, meta = load_trials(trials, source)
    extra, aux = load_extra(source, info, supplement)
    if (
        info.get("kind") != "g1-near-reach"
        or info["checkpoint_sha256"] != actor.source_sha256
        or teacher.manifest["checkpoint_sha256"] != actor.source_sha256
        or info["court_sha256"] != teacher.manifest["court_sha256"]
        or info["mujoco"] != mj.__version__
        or info["pairs_sha256"] != meta["pairs_sha256"]
        or info["lift_sha256"] != meta["lift_sha256"]
        or info["supplement_sha256"] != aux["lift_data_sha256"]
        or actor.entry_wave is not None
        or actor.near_reach is None
        or actor.ball_response.clearance is None
    ):
        raise ValueError("Expected the matching near-range calibration and lifts")
    if "wrist_reserve" in info:
        from g1_near_wrist import verify_fit

        verify_fit(
            initial / "train", info, model=model, teacher=initial.parent / "train"
        )
    split = meta["training_profiles"]
    keys, rows = examples(actor, pairs, split, extra)
    n = sum(k["training"] for k in keys)
    print("Active training and validation releases", n, len(rows) - n, flush=True)
    margin = np.array([k["prediction_mm"] for k in keys[:n]])
    amounts = actor.entry_amount(torch.from_numpy(margin)).numpy()
    launches, previous = replay(source, teacher, rows[:n], workers)
    base = report(previous, previous)
    print("Teacher", base, flush=True)

    proposals = []
    guide_tables = {}
    eligible = []
    metrics = [previous]
    for number in (shots, refine):
        if not number:
            break
        preserve = bool(proposals)
        indices = select(
            margin,
            previous,
            min(n, number),
            proposal=metrics[-1] if preserve else None,
        )
        waves, result = train(
            source,
            teacher,
            launches,
            amounts,
            indices,
            workers,
            updates,
            preserve=preserve,
        )
        validate_pulse(waves[-1])
        candidate = deepcopy(actor)
        candidate.install_entry_wave(waves[-1, :, 22:])
        proposed, values = replay(source, teacher, rows[:n], workers, actor=candidate)
        if guide_release:
            from g1_entry_guide import train as train_guide

            candidate, values, guide, tables = train_guide(
                source, candidate, proposed, margin, previous, values, workers
            )
            result["guide_release"] = guide
            guide_tables[len(proposals)] = tables
        bounds = candidate.command_margin(model)
        training = report(values, previous)
        result.update(command_bounds=bounds, training=training)
        print("Proposal", len(proposals), training, flush=True)
        key = rank(training, base, bounds)
        if key is not None:
            eligible.append((key, len(proposals)))
        proposals.append((candidate, waves, result))
        metrics.append(values)
    if not eligible:
        raise ValueError("No entry pulse improves clearance with a supported release")
    chosen = min(eligible)[1]
    selected, _, record = proposals[chosen]
    validation = {}
    if n < len(rows):
        _, before = replay(source, teacher, rows[n:], workers)
        _, after = replay(source, teacher, rows[n:], workers, actor=selected)
        validation = dict(
            previous=report(before, before), current=report(after, before)
        )
        print("Validation", validation, flush=True)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    verify_samples(supplement / "lifts.npy", aux["lift_data_sha256"])
    verify_samples(bundle / "policy.onnx", teacher.manifest["policy_sha256"])
    verify_samples(initial / "train/checkpoint.json", actor.source_sha256)
    output.mkdir(parents=True, exist_ok=False)
    if validation:
        validation["releases_sha256"] = write_array(
            output / "validation.npy", np.stack((before, after), axis=1)
        )
    for i, (_, waves, item) in enumerate(proposals):
        item["waves_sha256"] = write_array(output / f"waves-{i}.npy", waves)
        if i in guide_tables:
            trace = output / f"guide-{i}.npz"
            np.savez(trace, **guide_tables[i])
            item["guide_release"]["updates_sha256"] = file_sha256(trace)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(selected, model))
    write_json(
        output / "run.json",
        dict(
            kind="g1-shallow-entry",
            mujoco=mj.__version__,
            torch=torch.__version__,
            checkpoint_sha256=file_sha256(path),
            teacher_sha256=actor.source_sha256,
            teacher_policy_sha256=teacher.manifest["policy_sha256"],
            court_sha256=info["court_sha256"],
            lift_sha256=info["lift_sha256"],
            pairs_sha256=info["pairs_sha256"],
            supplement_sha256=info["supplement_sha256"],
            command_bounds=record["command_bounds"],
            band_mm=ENTRY_BAND_MM,
            releases_sha256=write_array(
                output / "training.npy", np.stack(metrics, axis=1)
            ),
            selected=chosen,
            teacher=base,
            candidates=[entry for _, _, entry in proposals],
            training_examples=(2 * split + len(extra)) * pairs.shape[1],
            validation_examples=2 * (len(pairs) - split) * pairs.shape[1],
            validation=validation,
            cases=keys,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "trials", "supplement", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shots", type=int, default=176)
    p.add_argument("--updates", type=int, default=9)
    p.add_argument(
        "--refine",
        type=int,
        default=0,
        help="Refit on these accuracy and load outliers",
    )
    p.add_argument(
        "--guide-release",
        action="store_true",
        help="Also train the left arm on the active set. Its range gate applies at every distance.",
    )
    fit(**vars(p.parse_args()))
