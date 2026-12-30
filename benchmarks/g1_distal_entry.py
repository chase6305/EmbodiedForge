"""Refine only the right-arm entry pulse in the calibrated distal policy.

The measured guards, support loads, aim and ring clearance supervise the
fit. In the exported graph the frozen encoder predicts the gate with no
access to the physics parameters or launch state.
"""

import json
from copy import deepcopy
from pathlib import Path

import g1_distal_stress as challenge
import numpy as np
import torch
from fit_g1_entry import rank, train
from fit_g1_near_reach import FIELDS, report
from g1_entry_cases import replay, select
from g1_lift_storage import verify_samples, write_array
from g1_substep_release import validate_pulse

from embodiedforge.basketball.adaptive import ENTRY_BAND_MM, ENTRY_LIMIT_RAD
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import DISTAL_COURTS, RUBBER_CAPSULES_SHA256
from embodiedforge.runtime.hashing import file_sha256

KIND = "g1-distal-entry"
SHOTS = 192
UPDATES = 7
ADDITIONAL = 24
ROBUST_UPDATES = 2
ACTIVE = np.dtype(
    [
        ("shard", "<i4"),
        ("slot", "<i4"),
        ("prediction_mm", "<f8"),
        ("initial", FIELDS),
        ("result", FIELDS),
    ]
)

MIXED_ACTIVE = np.dtype([*ACTIVE.descr, ("stress", "<i8"), ("probe", FIELDS)])


@torch.no_grad()
def predict_margins(actor, flat):
    predictions = []
    for i in range(0, len(flat), 512):
        part = flat[i : i + 512]
        obs = np.column_stack((part["target"], part["angles"]))
        predictions.append(actor.entry_margin(torch.from_numpy(obs)).numpy().ravel())
    margin = np.concatenate(predictions)
    if margin.shape != (len(flat),) or not np.isfinite(margin).all():
        raise ArithmeticError("Invalid fine entry prediction")
    return margin


@torch.no_grad()
def active(actor, batches, *, stress=None):
    """Stream all training shards. Keep every row seen by the entry gate."""
    launches, keys, records = [], [], []
    for shard, rows, digest in batches:
        flat = rows["launch"].reshape(-1)
        margin = predict_margins(actor, flat)
        which = np.flatnonzero(margin < ENTRY_BAND_MM[1])
        row = np.zeros(len(which), dtype=ACTIVE if stress is None else MIXED_ACTIVE)
        if stress is not None:
            row["stress"] = int(stress)
        row["shard"], row["slot"], row["prediction_mm"] = shard, which, margin[which]
        launches.append(flat[which])
        keys.append(row)
        records.append(
            dict(
                shard=shard, count=len(flat), active=len(which), releases_sha256=digest
            )
        )
    if not keys or not sum(map(len, keys)):
        raise ValueError("No active distal training releases")
    return np.concatenate(launches), np.concatenate(keys), records


def fold(actor, wave):
    """Fold a residual into the original right-arm trajectory exactly once."""
    validate_pulse(wave)
    loaded = actor.entry_wave.detach().numpy()
    actor.install_entry_wave(loaded + wave[:, 22:])


def accept(before, after, bounds):
    initial = report(before, before)
    result = report(after, before)
    if (
        rank(result, initial, bounds) is None
        or result["worse_by_3mm"]
        or result["predicted_touches"]
    ):
        raise ValueError("Distal entry lost grip, clearance or accuracy")
    return initial, result


def additional_rows(ids, initial, probe):
    """Preserve the original anchors and add the largest observed regressions."""
    if (
        len(initial) != len(probe)
        or len(initial) < len(ids) + ADDITIONAL
        or len(set(ids)) != len(ids)
        or any(not 0 <= k < len(initial) for k in ids)
        or not np.isfinite(initial["error_mm"]).all()
        or not np.isfinite(probe["error_mm"]).all()
    ):
        raise ValueError("Invalid paired releases or anchors for the pilot")
    selected = list(ids)
    order = (initial["error_mm"] - probe["error_mm"]).argsort(kind="stable")
    for i in order:
        if int(i) not in selected:
            selected.append(int(i))
            if len(selected) == len(ids) + ADDITIONAL:
                break
    return selected


def families(table, bounds):
    """Require separate accuracy and clearance gains on both types of training lifts."""
    if set(np.unique(table["stress"])) != {0, 1}:
        raise ValueError("Expected regular and stress training releases")
    result = {}
    for value, label in enumerate(("regular", "stress")):
        rows = table[table["stress"] == value]
        before, after = accept(rows["initial"], rows["result"], bounds)
        result[label] = dict(baseline=before, result=after)
    return result


def verify_proposal(proposal, waves, ids, limit, guard):
    from g1_substep_release import MAX_GRADIENT_ERROR, WINDOW

    history = proposal["history"]
    if (
        not proposal["preserve"]
        or proposal.get("guard_growth", False) is not guard
        or proposal["training_rows"] != ids
        or not 2 <= len(history) <= limit + 1
        or waves.shape != (len(history), WINDOW, 29)
        or waves[0].any()
        or [u["update"] for u in history] != list(range(len(history)))
        or any(u["shots"] != len(ids) for u in history)
        or any(not np.isfinite(u["loss"]) or u["loss"] < 0 for u in history)
        or not np.all(np.diff([u["loss"] for u in history]) < 0)
        or len(proposal["checks"]) != 4
        or [c["update"] for c in proposal["checks"]] != [0, len(history) - 1] * 2
        or any(
            not 0 <= c["relative_error"] <= MAX_GRADIENT_ERROR
            for c in proposal["checks"]
        )
    ):
        raise ValueError("Cannot reproduce selected releases or training history")
    for wave in waves:
        validate_pulse(wave)
        if np.max(np.abs(wave)) > ENTRY_LIMIT_RAD:
            raise ValueError("Excessive entry step")


@torch.no_grad()
def fit(source, model, actor, batches, output, workers, *, stress_batches=None):
    extra = {}
    if stress_batches is None:
        rows, table, records = active(actor, batches)
    else:
        regular, ordinary, records = active(actor, batches, stress=False)
        delayed, extreme, checks = active(actor, stress_batches, stress=True)
        rows = np.concatenate([regular, delayed])
        table = np.concatenate([ordinary, extreme])
        extra["stress_training"] = checks
    margins = table["prediction_mm"]
    amounts = actor.entry_amount(torch.from_numpy(margins)).numpy()
    initial, previous = replay(source, None, rows, workers, actor=actor)
    print("Active training shots", len(rows), report(previous, previous), flush=True)

    def predict(obs):
        return actor(torch.from_numpy(obs)[None]).float().numpy()[0]

    ids = select(margins, previous, SHOTS)
    offset = np.pad(actor.entry_wave.detach().numpy(), ((0, 0), (22, 0)))
    robust = stress_batches is not None

    def update(chosen, count, guard):
        return train(
            source,
            predict,
            initial,
            amounts,
            chosen,
            workers,
            count,
            preserve=True,
            distal=True,
            entry_offset=offset,
            guard_growth=guard,
        )

    if robust:
        # Try a single unprotected update, measure every active row, then
        # restart from the same parent. The pilot is never deployed.
        pilot, trial = update(ids, 1, False)
        candidate = deepcopy(actor)
        fold(candidate, pilot[-1])
        _, probe = replay(source, None, rows, workers, actor=candidate)
        table["probe"] = probe
        ids = additional_rows(ids, previous, probe)
        extra["pilot"] = trial
        print("Pilot", report(probe, previous), flush=True)
    waves, proposal = update(ids, ROBUST_UPDATES if robust else UPDATES, robust)
    improved = deepcopy(actor)
    fold(improved, waves[-1])
    _, scores = replay(source, None, rows, workers, actor=improved)
    table["initial"], table["result"] = previous, scores
    bounds = improved.command_margin(model)
    print("Candidate before acceptance", report(scores, previous), bounds, flush=True)
    baseline, result = accept(previous, scores, bounds)
    print("Verified active proposals", result, flush=True)
    if robust:
        extra["families"] = families(table, bounds)
    output.mkdir(parents=True, exist_ok=False)
    if robust:
        extra["pilot_sha256"] = write_array(output / "pilot.npy", pilot)
    return improved, dict(
        kind=KIND,
        **extra,
        training=records,
        proposal=proposal,
        active_sha256=write_array(output / "active.npy", table),
        waves_sha256=write_array(output / "waves.npy", waves),
        baseline=baseline,
        result=result,
    )


def verify(folder, info, train_shards, *, prior=None, model=None):
    """Reject stale profiles, modified motor steps and unsupported selections."""
    from g1_distal_trials import PER_SHARD
    from g1_distal_trials import SHOTS as BATCH

    mixed = "stress_training" in info
    if mixed and (
        info["court_sha256"] != RUBBER_CAPSULES_SHA256
        or [r["shard"] for r in info["stress_training"]] != list(challenge.TRAINING)
    ):
        raise ValueError("Unexpected elevated-load training population")
    if (
        info["kind"] != KIND
        or info["court_sha256"] not in DISTAL_COURTS
        or info["court_sha256"] != info["base"]["court_sha256"]
        or file_sha256(folder / "checkpoint.json") != info["checkpoint_sha256"]
        or [r["shard"] for r in info["training"]] != list(train_shards)
    ):
        raise ValueError("Different distal training population or court")
    for k in ("active", "waves"):
        verify_samples(folder / f"{k}.npy", info[f"{k}_sha256"])
    table = np.load(folder / "active.npy", allow_pickle=False)
    waves = np.load(folder / "waves.npy", allow_pickle=False)
    if (
        table.ndim != 1
        or table.dtype != (MIXED_ACTIVE if mixed else ACTIVE)
        or len(table) < SHOTS
        or not np.isfinite(table["prediction_mm"]).all()
        or np.any(table["prediction_mm"] >= ENTRY_BAND_MM[1])
        or not all(
            np.isfinite(table[k].copy().view(np.float64)).all()
            for k in ("initial", "result")
        )
    ):
        raise ValueError("Invalid distal pressure predictions or scores")
    offset = 0
    groups = [(row, False) for row in info["training"]]
    groups.extend((row, True) for row in info.get("stress_training", ()))
    for r, stress in groups:
        n = r["active"]
        batch = table[offset : offset + n]
        if (
            r["count"] != (challenge.PROFILES if stress else PER_SHARD) * BATCH
            or (mixed and np.any(batch["stress"] != int(stress)))
            or not 0 <= n <= r["count"]
            or len(batch) != n
            or np.any(batch["shard"] != r["shard"])
            or np.any(np.diff(batch["slot"]) <= 0)
            or np.any(batch["slot"] < 0)
            or np.any(batch["slot"] >= r["count"])
        ):
            raise ValueError("Invalid distal training slots")
        offset += n
    if len(table) != offset:
        raise ValueError("Unexpected unassigned distal trials")
    ids = select(table["prediction_mm"], table["initial"], SHOTS)
    if mixed:
        verify_samples(folder / "pilot.npy", info["pilot_sha256"])
        pilot = np.load(folder / "pilot.npy", allow_pickle=False)
        verify_proposal(info["pilot"], pilot, ids, 1, False)
        if not np.isfinite(table["probe"].copy().view(np.float64)).all() or (
            families(table, info["command_bounds"]) != info["families"]
        ):
            raise ValueError("Inconsistent robust training scores")
        ids = additional_rows(ids, table["initial"], table["probe"])
    verify_proposal(
        info["proposal"], waves, ids, ROBUST_UPDATES if mixed else UPDATES, mixed
    )
    if accept(table["initial"], table["result"], info["command_bounds"]) != (
        info["baseline"],
        info["result"],
    ):
        raise ValueError("Inconsistent distal contact audit")
    if prior is not None:
        verify_samples(prior / "checkpoint.json", info["prior_sha256"])
        before = json.loads((prior / "run.json").read_bytes())
        if (
            before["base"] != info["base"]
            or before["round"] != (2 if mixed else 1)
            or (
                mixed
                and (
                    before.get("stress_sampler_sha256")
                    != file_sha256(Path(challenge.__file__))
                    or [
                        (r["shard"], r["releases_sha256"])
                        for r in before["stress_training"]
                    ]
                    != [
                        (r["shard"], r["releases_sha256"])
                        for r in info["stress_training"]
                    ]
                )
            )
            or [(r["shard"], r["releases_sha256"]) for r in before["training"]]
            != [(r["shard"], r["releases_sha256"]) for r in info["training"]]
        ):
            raise ValueError("Different aim training set")
        actor = read_policy(model, prior).eval().requires_grad_(False)
        offset = actor.entry_wave.detach().numpy()
        if np.max(np.abs(offset + waves[:, :, 22:])) > ENTRY_LIMIT_RAD or (
            mixed and np.max(np.abs(offset + pilot[:, :, 22:])) > ENTRY_LIMIT_RAD
        ):
            raise ValueError("A saved entry step exceeds the combined arm limit")
        fold(actor, waves[-1])
        if actor.command_margin(model) != info["command_bounds"] or checkpoint(
            actor, model
        ) != json.loads((folder / "checkpoint.json").read_bytes()):
            raise ValueError("Entry pulse does not reconstruct the selected arm")
    return table, waves
