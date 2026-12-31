"""Refine post-release foot support on a fully calibrated three-decision shot.

Replay each inverse snapshot with its original stance. The exported policy
uses the final inverse and the new stance. No encoder, lift or hand weights
are changed. Use --post-release in evaluate_g1_drive_transfer.py to compare
the two ONNX deployments at every simulator step, including the hoop and net.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path
from shutil import copyfile

import mujoco as mj
import numpy as np
import torch
from g1_foot_load import (
    END,
    FIELDS,
    SEED,
    START,
    domains,
    extend_selection,
    recovery_rank,
    scan,
    select,
    summarize,
)
from g1_foot_loss import apply, audit, batches, controls, equations

from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def solve(groups, updates, weights, *, step_limit=0.6, weight_limit=3.2, pool=None):
    """Damped least squares with step rejection on the native trajectories."""
    count = sum(len(g.gains) for g in groups)
    damping = 0.01
    for step in range(updates + 1):
        system, info = equations(groups, weights, step < updates, pool=pool)
        if not np.isfinite(system.loss):
            raise ArithmeticError("Nonfinite recovery objective")
        yield dict(step=step, loss=system.loss / count, **info)
        if step == updates:
            return
        for _ in range(14):
            dw = np.linalg.solve(
                system.gram + np.eye(weights.size) * (damping * count), -system.gradient
            )
            dw *= min(1.0, step_limit / max(float(np.abs(dw).max()), 1e-19))
            predicted = -(2 * system.gradient @ dw + dw @ (system.gram @ dw))
            trial = weights + dw.reshape(weights.shape)
            if predicted <= 0 or np.abs(trial).max() > weight_limit:
                damping *= 3
                continue
            result, _ = equations(groups, trial, False, pool=pool)
            if result.loss < system.loss:
                ratio = (system.loss - result.loss) / predicted
                damping = max(0.0001, damping * max(0.28, 1.0 - (2 * ratio - 1) ** 3))
                weights[:] = trial
                break
            damping *= 3
        else:
            return


def archive(initial, info, output, *, name="before-stance.json"):
    """Keep the source policy and the original inverse-only snapshots."""
    copyfile(initial / "checkpoint.json", output / name)
    if file_sha256(output / name) != info["checkpoint_sha256"]:
        raise ValueError("Changed pre-refinement checkpoint")
    if "drive_reserve" in info:
        for filename, key in (
            ("before-reserve.json", "initial_sha256"),
            ("drive-reserve.npz", "measurements_sha256"),
        ):
            copyfile(initial / filename, output / filename)
            if file_sha256(output / filename) != info["drive_reserve"][key]:
                raise ValueError("Changed launch reserve data")
    for row in info["history"]:
        name = f"inverse-{row['epoch']:04d}.npz"
        copyfile(initial / name, output / name)
        if file_sha256(output / name) != row["inverse_sha256"]:
            raise ValueError("Changed inverse snapshot")


@torch.no_grad()
def fit(source, initial, output, workers=1, updates=10, refinements=1):
    if refinements < 0:
        raise ValueError("Use a nonnegative refinement count")
    if min(workers, updates) < 1:
        raise ValueError("Expected positive worker and update counts")
    torch.set_num_threads(1)
    model = build_scene(source, form="adaptive")
    actor = read_policy(model, initial).requires_grad_(False)
    info = json.loads((initial / "run.json").read_bytes())
    if (
        info["kind"] != "g1-ball-response-inverse"
        or info["court_sha256"] != file_sha256(source)
        or info["checkpoint_sha256"] != actor.source_sha256
        or info["versions"]["mujoco"] != mj.__version__
        or actor.stance_near is None
        or actor.ball_response is None
        or actor.lift_feedback is None
        or actor.support_feedback is None
        or not info["lift_sha256"]
        or "foot_load" in info
    ):
        raise ValueError("Expected an original calibrated three-decision G1 inverse")
    if "drive_reserve" in info:
        from fit_g1_drive_reserve import verify_reserve

        verify_reserve(model, initial, actor, info["drive_reserve"])
    output.mkdir(parents=True, exist_ok=False)
    archive(initial, info, output)
    readings = scan(source, actor, workers)
    before = summarize(readings)
    print("before", before, flush=True)
    selection = select(readings)
    weights = np.zeros((4, controls(actor).shape[-1]))
    history, waves, checks, passes = [], [], [], []
    after, measured = before, readings
    for level in range(refinements + 1):
        if level:
            expanded = extend_selection(selection, measured)
            if expanded == selection:
                break
            selection = expanded
        # Always form pulses relative to the original posture. The first
        # point of this solve is the last accepted pitch vector.
        groups = batches(source, actor, selection, readings)
        if not level:
            checks.append(audit(groups[0], weights, 549171))
        trial = weights.copy()
        rows, recorded = [], []
        for row in solve(groups, updates if not level else min(5, updates), trial):
            if level and not row["step"]:
                continue
            row.update(step=len(history) + len(rows), pass_index=level)
            print(json.dumps(row, allow_nan=False), flush=True)
            rows.append(row)
            recorded.append(trial.copy())
        if not rows or rows[-1]["step"] == 0:
            if not level:
                raise ArithmeticError("No acceptable foot-load update")
            break
        check = audit(groups[-1], trial, 442687 + level)
        del groups
        candidate = deepcopy(actor)
        apply(candidate, trial)
        margin = candidate.command_margin(model)
        scores = scan(source, candidate, workers)
        result = summarize(scores)
        print("after", level, result, flush=True)
        # Check the complete calibration partition, including weak resets
        # not used in the local solve. The hands must release at the same tick.
        np.testing.assert_array_equal(
            scores[..., [6, 7, 12]], readings[..., [6, 7, 12]]
        )
        accepted = (
            margin["min_margin_rad"] > 0
            and result["last_hand_tick"] < START - 1
            and result["max_demand"] < 1.0
            and result["max_speed"] < 1.0
            and recovery_rank(result) < recovery_rank(after)
        )
        samples = [dict(profile=i, slots=v) for i, v in selection.items()]
        passes.append(
            dict(
                first_step=rows[0]["step"],
                last_step=rows[-1]["step"],
                selected=samples,
                accepted=accepted,
                after=result,
            )
        )
        if not accepted:
            if not level:
                raise ArithmeticError("Recovery failed the native check")
            break
        after, measured, weights, bounds = result, scores, trial, margin
        selected = samples
        checks.append(check)
        history.extend(rows)
        waves.extend(recorded)
        if after["unloaded"] == 0 and max(after["max_gap_mm"]) <= -0.02:
            break
    apply(actor, weights)
    record = output / "foot-load.npz"
    np.savez(record, before=readings, after=measured, weights=np.stack(waves))
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    info["foot_load"] = dict(
        start_tick=START,
        stop_exclusive=END,
        seed=SEED,
        profiles=domains(),
        fields=FIELDS,
        selected=selected,
        passes=passes,
        history=history,
        checks=checks,
        before=before,
        after=after,
        initial_sha256=actor.source_sha256,
        measurements_sha256=file_sha256(record),
    )
    info["command_bounds"] = bounds
    info["checkpoint_sha256"] = file_sha256(path)
    write_json(output / "run.json", info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "initial", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument(
        "--refinements",
        type=int,
        default=1,
        help="Recheck the full training set and add up to 24 weak resets per extra pass",
    )
    fit(**vars(parser.parse_args()))
