"""Reproduce wrist protection and supporting-finger APG on the two G1 clocks.

The archived inputs include the exact simulated states at the start of
each optimization window. Only training resets may appear in those
windows. The parent wrist and delay regressions are fitted from a separate
full scan. The validation schedule must stay untouched until export.
"""

from concurrent.futures import ThreadPoolExecutor

import fit_g1_fine_contact as fit
import g1_fine_balance as balance
import g1_fine_grip_apg as pickup
import g1_fine_grip_cases as cases
import g1_fine_grip_forecast as forecast
import g1_fine_grip_lift as lift
import numpy as np
import torch
from g1_lift_storage import bundle_identity, verify_samples

from embodiedforge.runtime.artifacts import write_json

STAGES = ("pitch", "reinforce", "wrist", "carry")


def indices(entries, keys):
    """Convert exact training keys into array coordinates in recorded order."""
    number = {tuple(k): i for i, k in enumerate(keys)}
    coords = []
    for label, slots in entries:
        key = tuple(label)
        if (
            key not in number
            or key[2] != "train"
            or not slots
            or any(
                type(j) is not int or j < 0 or j >= cases.trials.SHOTS for j in slots
            )
        ):
            raise ValueError("Invalid training reset or split")
        coords.extend((number[key], j) for j in slots)
    if len(number) != len(keys) or not coords or len(set(coords)) != len(coords):
        raise ValueError("Empty or repeated training selection")
    return tuple(np.array(q) for q in zip(*coords, strict=True))


def samples(folder, name, keys, baseline):
    chosen = indices(fit.read(folder / f"{name}.json")["cases"], keys)
    with np.load(folder / f"{name}.npz", allow_pickle=False) as data:
        batch = dict(data)
    origin = baseline[chosen]
    if any(len(x) != len(origin) for x in batch.values()):
        raise ValueError("Partial pickup sample")
    np.testing.assert_array_equal(batch["factor"], [keys[i][-1] for i in chosen[0]])
    row = batch["launch"]
    for k in ("target", "lag", "offset", "shift", "dynamic"):
        np.testing.assert_array_equal(row[k], origin[k])
    # The second lift starts after the first update. Only the prefix must be identical.
    if name == "reinforce":
        np.testing.assert_array_equal(row["angles"][:, :120], origin["angles"][:, :120])
    else:
        # Flight labels may have been recomputed with a different release.
        # Pickup ends at the launch state, before those labels are observed.
        for field in ("angles", "state"):
            np.testing.assert_array_equal(row[field], origin[field])
    return batch


def parent_stance(finger, teacher, actor, out, workers):
    path = finger / "balance/reproduction/scores/final"
    report = fit.read(path / "run.json")
    rows = balance.launch_data(finger / "finer")
    if [tuple(k) for k in report["cases"]] != [tuple(k) for k, r in rows]:
        raise ValueError("Inconsistent stance profiles")
    verify_samples(path / "values.npy", report["values"])
    data = np.load(path / "values.npy", mmap_mode="r", allow_pickle=False)
    out.mkdir(parents=True)
    return balance.stance(
        out,
        finger / "balance/deploy/court.xml",
        teacher,
        actor,
        rows,
        data,
        workers,
        polish=True,
    )


def record(folder, items):
    history, waves, checks = items
    if len(waves) < 2 or len(history) != len(waves) or not np.isfinite(waves).all():
        raise ArithmeticError("No verified update")
    folder.mkdir(parents=True)
    np.save(folder / "pulses.npy", waves)
    write_json(folder / "history.json", dict(history=history))
    write_json(folder / "checks.json", dict(reports=checks))
    return waves[-1]


def attach(actor, stage, wave):
    if stage in ("pitch", "reinforce"):
        lift.install(actor, wave)
    elif stage in ("wrist", "carry"):
        pickup.install(actor, wave, wrist=stage == "wrist")
    else:
        raise ValueError("Unknown pickup stage")


@torch.no_grad()
def set_alignment(actor, weights):
    gate = actor.palm_feedback.avoidance
    if weights.shape != tuple(gate.alignment.shape) or not np.isfinite(weights).all():
        raise ValueError("Invalid release alignment")
    gate.alignment.copy_(torch.from_numpy(weights))
    gate.validate()


def restore(actor, history):
    params = fit.read(history / "stance/history.json")["history"][-1]["weights"]
    balance.install_stance(actor, np.asarray(params))
    forecast.install(actor, history / "forecasts")
    for stage in STAGES:
        waves = np.load(history / stage / "pulses.npy", allow_pickle=False)
        attach(actor, stage, waves[-1])
    set_alignment(actor, np.load(history / "alignment.npy", allow_pickle=False))


def realign(actor, before, now, layout):
    """Preserve batch shape for bitwise replay of the encoder calibration.

    The original capture included development slots. Store only their
    positions. Their readings and labels are absent and the zero-filled
    slots are excluded from the normal equations.
    """
    if (
        layout.ndim != 1
        or layout.dtype != np.bool_
        or layout.sum() != len(now)
        or before.shape != now.shape
        or before.dtype != now.dtype
    ):
        raise ValueError("Inconsistent calibration layout")
    previous = np.zeros(len(layout), dtype=before.dtype)
    current = np.zeros_like(previous)
    previous[layout] = before
    current[layout] = now
    return forecast.align(actor, previous, current, layout)


def train(finger, inputs, history, source, teacher, actor, workers):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    fine = finger / "finer"
    xml = fine / "deploy/court.xml"
    keys = cases.schedule(fine, "development")
    scores, baseline = cases.load(source, keys, bundle_identity(fine / "deploy"))
    params = parent_stance(finger, teacher, actor, history / "stance", workers)
    balance.install_stance(actor, params)
    forecast.fit(history / "forecasts", actor, keys, baseline, scores)
    forecast.install(actor, history / "forecasts")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for stage in STAGES:
            batch = samples(inputs, stage, keys, baseline)
            print("phase", stage, len(batch["launch"]), flush=True)
            if stage in ("pitch", "reinforce"):
                result = lift.train(
                    xml, batch, actor, pool, reinforce=stage == "reinforce"
                )
            else:
                seed = (
                    np.load(inputs / "seed.npy", allow_pickle=False)
                    if stage == "wrist"
                    else None
                )
                result = pickup.train(xml, batch, pool, seed=seed)
            wave = record(history / stage, result)
            attach(actor, stage, wave)
    selected = indices(fit.read(inputs / "alignment.json")["cases"], keys)
    now = np.load(inputs / "alignment.npy", allow_pickle=False)
    layout = np.load(inputs / "mask.npy", allow_pickle=False)
    weights = realign(actor, baseline[selected], now, layout)
    set_alignment(actor, weights)
    np.save(history / "alignment.npy", weights)
