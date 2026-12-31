"""Restore actuator reserve at both ends of the G1 shot range.

The first queued command can already exceed PD torque limits. A correction
starting after the ball leaves the hand cannot fix that. Use the original
training lifts from the foot-load scan and differentiate the actual handoff.
Store both endpoint trajectories so the inverse and stance snapshots remain
independently reproducible.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import g1_foot_load as feet
import mujoco as mj
import numpy as np
import torch
from fit_g1_foot_load import archive
from fit_g1_near_reach import report
from g1_entry_cases import LAUNCH_FORMAT, groups, replay
from g1_near_wrist import (
    DEGREE,
    RIDGE,
    Wrist,
    basis,
    fold_endpoint,
    optimize,
    select,
    verify_pulses,
)
from g1_substep_corners import EPS_N
from g1_substep_release import JOINTS

from embodiedforge.basketball.adaptive import _D_LIMIT
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SIDES = (("far", 1), ("near", -1))


def collect(source, actor, workers):
    """Match the training scan up to the first delayed arm command."""

    def job(profile):
        index, radius = profile
        _, _, offsets, lag, targets, angles, states = feet.lift(source, actor, profile)
        repeats = len(targets) // len(states)
        rows = np.zeros(len(targets), dtype=LAUNCH_FORMAT)
        rows["angles"] = np.tile(angles, (repeats, 1))
        rows["state"] = np.tile(states, (repeats, 1))
        rows["offset"] = np.tile(offsets, (repeats, 1))
        rows["lag"] = np.tile(lag, repeats)
        rows["target"] = targets
        rows["shift"] = np.r_[radius, feet.pad_offsets(index, radius, feet.SEED)]
        rows["dynamic"] = feet.CORNERS[index]
        return rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = np.concatenate(list(pool.map(job, feet.domains())))
    return replay(source, None, rows, workers, actor=actor)


def eligible(before, after, bounds):
    """A better drive peak must survive all native launch checks."""
    return (
        bounds["min_margin_rad"] > 0
        and after["max_demand"] < min(1.0, before["max_demand"])
        and after["max_speed"] < 1.0
        and after["min_pair_n"] > THRESHOLD_N
        and after["min_sole_n"] > EPS_N
        and after["max_guard_n"] <= EPS_N
        and not after["new_touches"]
        and not after["recontacts"]
        and after["mean_error_mm"] <= before["mean_error_mm"]
    )


def choose(ranges, scores, sign, count):
    index = np.flatnonzero(sign * ranges > 0)
    if not len(index):
        raise ValueError("Missing release range")
    return index[select(scores[index], min(len(index), count))]


@torch.no_grad()
def verify_reserve(model, training, corrected, info):
    """Return the original inverse only after reproducing the corrected policy."""
    path = training / "drive-reserve.npz"
    actor = (
        read_policy(model, training / "before-reserve.json")
        .eval()
        .requires_grad_(False)
    )
    if (
        actor.source_sha256 != info["initial_sha256"]
        or file_sha256(path) != info["measurements_sha256"]
        or info["seed"] != feet.SEED
        or [tuple(row) for row in info["profiles"]] != feet.domains()
    ):
        raise ValueError("Changed drive reserve inputs")
    restored = deepcopy(actor)
    design = basis(restored)
    with np.load(path, allow_pickle=False) as data:
        prior, final, ranges = (data[k] for k in ("before", "after", "ranges"))
        size = sum(len(feet.cases(i)[2]) for i, _ in feet.domains())
        if (
            ranges.shape != prior.shape
            or prior.shape != final.shape
            or prior.shape != (size,)
            or not np.isfinite(ranges).all()
            or report(prior, prior) != info["before"]
            or report(final, prior) != info["after"]
        ):
            raise ValueError("Inconsistent release measurements")
        cases = [dict(training=True)] * size
        for key, sign in SIDES:
            record, table = info[key], data[key]
            verify_pulses(record, table, cases)
            ids = choose(ranges, prior, sign, info["shots"])
            if record["training_rows"] != ids.tolist():
                raise ValueError("Changed launch reserve ranking")
            for weights, item in zip(table, record["history"], strict=True):
                if not np.isclose(
                    abs(design @ weights).max(),
                    item.get("peak_rad", 0),
                    atol=1e-13,
                    rtol=0,
                ):
                    raise ValueError("Changed launch pulse magnitude")
            fold_endpoint(restored, table[-1], sign=sign)
    bounds = restored.command_margin(model)
    if (
        not eligible(info["before"], info["after"], bounds)
        or bounds != info["command_bounds"]
        or checkpoint(restored, model) != checkpoint(corrected, model)
    ):
        raise ValueError("Drive reserve failed to reproduce the deployed controller")
    return actor


@torch.no_grad()
def fit(source, initial, output, *, workers=1, shots=104, updates=6):
    if min(workers, shots, updates) < 1:
        raise ValueError("Expected positive worker, shot and update counts")
    torch.set_num_threads(1)
    model = build_scene(source, form="adaptive")
    actor = read_policy(model, initial).eval().requires_grad_(False)
    info = json.loads((initial / "run.json").read_bytes())
    if (
        info.get("kind") != "g1-ball-response-inverse"
        or info["court_sha256"] != file_sha256(source)
        or info["checkpoint_sha256"] != actor.source_sha256
        or info["versions"]["mujoco"] != mj.__version__
        or actor.lift_feedback is None
        or actor.support_feedback is None
        or actor.ball_response is None
        or actor.entry_wave is not None
        or actor.near_reach is not None
        or "drive_reserve" in info
        or "foot_load" in info
    ):
        raise ValueError("Expected an unmodified three-decision inverse")
    rows, prior = collect(source, actor, workers)
    original = report(prior, prior)
    print("Before", original, flush=True)
    observation = torch.from_numpy(np.column_stack([rows["target"], rows["angles"]]))
    ranges = actor.aim_coordinates(actor.corrected_aim(observation))[0][:, 0].numpy()
    candidate = deepcopy(actor)
    record = dict(
        seed=feet.SEED,
        profiles=feet.domains(),
        shots=shots,
        initial_sha256=actor.source_sha256,
        before=original,
    )
    measurements = dict(before=prior, ranges=ranges)
    programs = ContactPrograms()

    def predict(x):
        return actor(torch.from_numpy(x)[None]).float().numpy()[0]

    for key, sign in SIDES:
        ids = choose(ranges, prior, sign, shots)
        batch = rows[ids]
        gate = ((_D_LIMIT + sign * ranges[ids]) / (2 * _D_LIMIT)) ** DEGREE
        worlds = [
            Wrist(source, predict, batch[s], gate[s], programs) for s in groups(batch)
        ]
        table, history, checks = optimize(actor, worlds, workers, updates)
        record[key] = dict(
            degree=DEGREE,
            ridge=RIDGE,
            joints=JOINTS,
            training_rows=ids.tolist(),
            history=history,
            gradient_checks=checks,
        )
        measurements[key] = table
        old = candidate(observation[ids]).numpy()
        fold_endpoint(candidate, table[-1], sign=sign)
        np.testing.assert_allclose(
            candidate(observation[ids]).numpy() - old,
            gate[:, None, None] * (basis(actor) @ table[-1]),
            rtol=0,
            atol=5e-14,
        )
    bounds = candidate.command_margin(model)
    _, final = replay(source, None, rows, workers, actor=candidate)
    current = report(final, prior)
    print("Both endpoints", current, flush=True)
    if not eligible(original, current, bounds):
        raise ArithmeticError("Reserve failed the native launch check")
    output.mkdir(parents=True, exist_ok=False)
    archive(initial, info, output, name="before-reserve.json")
    path = output / "drive-reserve.npz"
    np.savez(path, after=final, **measurements)
    record.update(
        command_bounds=bounds, after=current, measurements_sha256=file_sha256(path)
    )
    verify_reserve(model, output, candidate, record)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(candidate, model))
    info.update(
        checkpoint_sha256=file_sha256(path), command_bounds=bounds, drive_reserve=record
    )
    write_json(output / "run.json", info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "initial", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shots", type=int, default=104)
    p.add_argument("--updates", type=int, default=6)
    fit(**vars(p.parse_args()))
