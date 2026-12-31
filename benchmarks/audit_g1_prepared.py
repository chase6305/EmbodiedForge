"""Replay the original, late and combined lifts on the same development shots.

Reuse the recorded training slots, full-batch encoder noise and integration
clocks. No policy reuses observations beyond its first change to the motion.
These trials stop before the shooting controller takes over.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from audit_g1_rise import summary
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import WINDOW, load_prepared
from g1_rise import load_update
from record_g1_prepared import measure_step

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

LABELS = ("original", "late", "combined")


def compare(source, rows, weights, item):
    trial = cases.training_trial(rows, item)
    slots, factor = item["slots"], item["substeps"]
    output = []
    for m, lag, u, x, raw in cases.replay_prepared(
        source, trial, slots, weights, factor=factor
    ):
        fields, _, _ = measure_step(m, lag, u, x, raw, factor)
        batch = np.empty(len(slots), dtype=[(k, "<f8") for k in fields])
        for k, values in fields.items():
            if not np.isfinite(values).all():
                raise ArithmeticError(f"Invalid measurement of {k}")
            batch[k] = values
        output.append(batch)
    return np.stack(output)


def audit(initial, trials, rise, prepared, output, *, workers=1, selection=None):
    if workers <= 0:
        raise ValueError("Use a positive worker count")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    first = meta["lift_sha256"]
    inputs = [rise / "run.json", prepared / "run.json"]
    if selection is not None:
        inputs.append(selection)
    hashes = list(map(file_sha256, inputs))
    (base, late), prior = load_update(rise, source, first)
    (_, current), fit = load_prepared(prepared, source, first)
    if fit["rise_run_sha256"] != hashes[0] or any(
        record["pairs_sha256"] != meta["pairs_sha256"]
        or record["teacher_policy_sha256"] != teacher["policy_sha256"]
        for record in (prior, fit)
    ):
        raise ValueError("Different late update, teacher or original pairs")
    selected = (
        prior["cases"] if selection is None else json.loads(selection.read_bytes())
    )
    if not selected or not isinstance(selected, list):
        raise ValueError("Expected a nonempty development set")

    def replay(item):
        return compare(source, rows, (base, late, current), item)

    batches = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, data in enumerate(pool.map(replay, selected), start=1):
            batches.append(data)
            if k % 32 == 0 or k == len(selected):
                print("Matched support", k, len(selected), flush=True)
    samples = np.concatenate(batches, axis=1)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        hashes != list(map(file_sha256, inputs))
        or cases.teacher_info(initial, meta) != teacher
        or load_update(rise, source, first)[1] != prior
        or load_prepared(prepared, source, first)[1] != fit
    ):
        raise ValueError("Changed support inputs during replay")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-matched-support",
            development=True,
            population="rise" if selection is None else "selection",
            selection_sha256=None if selection is None else hashes[-1],
            mujoco=mj.__version__,
            threshold_n=THRESHOLD_N,
            control_dt_s=DT,
            guard_start_tick=WINDOW.start,
            labels=LABELS,
            cases=selected,
            shots=samples.shape[1],
            teacher_policy_sha256=teacher["policy_sha256"],
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            rise_run_sha256=hashes[0],
            update_sha256=hashes[1],
            metrics_sha256=write_array(output / "metrics.npy", samples),
            **{key: summary(x) for key, x in zip(LABELS, samples, strict=True)},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "rise", "prepared", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--selection", type=Path, help="Override the late fit's case list"
    )
    parser.add_argument("--workers", type=int, default=1)
    audit(**vars(parser.parse_args()))
