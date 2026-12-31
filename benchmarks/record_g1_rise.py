"""Recreate the measured contact history at every saved rise update.

Use only the recorded optimization cases. Keep the original teacher,
the optimizer's initial guess and each accepted step distinct.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from audit_g1_rise import metrics, summary
from g1_lift_storage import verify_samples, write_array
from g1_rise import check_waves, load_update, observe
from g1_rise_design import START, expand
from record_g1_support import commands

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def substeps(fit, case):
    """Resolve the solver clock independently of the 500 Hz motor period."""
    factor = case.get("substeps", fit.get("substeps", 1))
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError("Unknown rise integration clock")
    return factor


def snapshots(update, source, prior):
    (old, last), fit = load_update(update, source, prior)
    nodes = np.load(update / "nodes.npy", allow_pickle=False)
    weights = [old]
    for row in nodes[:-1]:
        current = expand(old, row)
        check_waves(old, current)
        weights.append(current)
    weights.append(last)
    if (
        len(fit["cases"]) != fit["profiles"]
        or sum(len(case["slots"]) for case in fit["cases"]) != fit["shots"]
        or not fit["shots"]
    ):
        raise ValueError("Expected a complete set of rise training cases")
    for case in fit["cases"]:
        substeps(fit, case)
    verify_samples(update / "nodes.npy", fit["nodes_sha256"])
    return weights, fit


def replay(source, trial, slots, weights, *, factor=1):
    """Repeat each selected shot from reset, preserving its full noise batch."""
    if (
        not slots
        or len(set(slots)) != len(slots)
        or not all(type(j) is int and 0 <= j < len(trial.delay) for j in slots)
    ):
        raise ValueError("Invalid rise training slots")
    model, init, base, history = cases.setup(
        source, trial, weights[0], factor, sensors=True
    )
    ctrl, path, _, measured = cases.run(
        model, init, base, trial, history, weights[0], factor
    )
    np.testing.assert_array_equal(measured, history)
    early = history[:, : grip.EARLY_WIDTH]
    lag = trial.delay[slots].astype(int)
    prefix = np.arange(ctrl.shape[1]) < START + lag[:, None]
    first = ctrl[slots][prefix]
    states = path[slots][prefix.repeat(factor, axis=1)]
    n = len(slots)
    # Bound the size of the detailed sensor buffers when the fit uses
    # many slots or checkpoints. Preserve update-major row order.
    stride = max(1, 32 // (factor * n))
    for start in range(0, len(weights), stride):
        batch = weights[start : start + stride]
        u = np.concatenate(
            [commands(base, early, w, lag=trial.delay)[slots] for w in batch]
        )
        x, raw = observe(
            model, np.tile(init[slots], (len(batch), 1)), u, substeps=factor
        )
        mask = np.tile(prefix, (len(batch), 1))
        np.testing.assert_array_equal(u[mask], np.tile(first, (len(batch), 1)))
        np.testing.assert_array_equal(
            x[mask.repeat(factor, axis=1)], np.tile(states, (len(batch), 1))
        )
        yield model, lag, u, x, raw


def measure(source, trial, slots, weights, *, factor=1):
    blocks = []
    for model, lag, u, x, raw in replay(source, trial, slots, weights, factor=factor):
        repeated = np.tile(lag, len(u) // len(slots))
        values = metrics(model, repeated, u, x, raw, factor)
        rows = np.empty(len(u), dtype=[(name, "<f8") for name in values])
        for key, vector in values.items():
            rows[key] = vector
        blocks.append(rows.reshape(-1, len(slots)))
    return np.concatenate(blocks)


def select(records):
    """Show the largest initial wrist load and a pronounced ring handoff."""
    before, after = records[0], records[-1]
    guard = records[:2]["peak_guard_n"].max(0)
    wrist = int(np.argmax(guard))
    ring = before["right_ring_only_ms"] - after["right_ring_only_ms"]
    single = before["right_single_ms"] - after["right_single_ms"]
    finger = int(np.argmax(2 * ring + single))
    return dict(wrist=wrist, finger=finger)


def epochs(records, fit):
    count = len(fit["history"])
    if (
        not count
        or records.shape != (count + 2, fit["shots"])
        or not fit["shots"]
        or [row["update"] for row in fit["history"]] != list(range(1, count + 1))
    ):
        raise ValueError("Incomplete rise training trajectory")
    if not all(np.isfinite(records[k]).all() for k in records.dtype.names):
        raise ValueError("Nonfinite rise training record")
    history = []
    for index, rows in enumerate(records):
        step = None if not index else index - 1
        summary_row = summary(rows)
        if step:
            # An independent cold replay of the saved waves must agree
            # with the differentiable optimizer on native contact variables.
            entry = fit["history"][step - 1]
            for field, operation, op in [
                ("min_guard_mm", "min", "min_guard_mm"),
                (
                    "peak_demand",
                    "max",
                    "max_rise_demand" if "max_rise_demand" in entry else "peak_demand",
                ),
                ("right_single_ms", "mean", "mean_right_single_ms"),
            ]:
                np.testing.assert_allclose(
                    summary_row["metrics"][field][operation],
                    entry[op],
                    atol=1e-5,
                    rtol=0,
                )
        history.append(dict(update=step, **summary_row))
    return history


def record(initial, trials, update, output, *, workers=1):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    update_hash = file_sha256(update / "run.json")
    weights, fit = snapshots(update, source, meta["lift_sha256"])
    if (
        fit["pairs_sha256"] != meta["pairs_sha256"]
        or fit["teacher_policy_sha256"] != teacher["policy_sha256"]
    ):
        raise ValueError("Different rise teacher or training batch")

    def group(case):
        trial = cases.training_trial(rows, case)
        return measure(
            source, trial, case["slots"], weights, factor=substeps(fit, case)
        )

    data = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, batch in enumerate(pool.map(group, fit["cases"]), 1):
            data.append(batch)
            if k % 16 == 0 or k == fit["profiles"]:
                print("Training replay", k, fit["profiles"], flush=True)
    records = np.concatenate(data, axis=1)
    history = epochs(records, fit)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        cases.teacher_info(initial, meta) != teacher
        or file_sha256(update / "run.json") != update_hash
        or load_update(update, source, meta["lift_sha256"])[1] != fit
    ):
        raise ValueError("Rise inputs changed during training replay")
    output.mkdir(parents=True, exist_ok=False)
    digest = write_array(output / "metrics.npy", records)
    write_json(
        output / "run.json",
        dict(
            kind="g1-rise-progress",
            population="training",
            mujoco=mj.__version__,
            dt=DT,
            threshold_n=THRESHOLD_N,
            shots=fit["shots"],
            teacher_policy_sha256=teacher["policy_sha256"],
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            update_sha256=update_hash,
            metrics_sha256=digest,
            selected=select(records),
            history=history,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "update", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    record(**vars(p.parse_args()))
