"""Replay high wrist requests and marginal contact on a new G1 support fit.

Older screens identify training resets only. Remeasure those resets on
the current controller, retaining the original offsets, encoder draws,
queue and integration clock. Append the new risks to the current case
list from mine_g1_prepared.py. Output selection.json is a training input.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import numpy as np
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import WINDOW, load_prepared
from mine_g1_prepared import measurements, merge, read
from screen_g1_prepared import measure, summarize

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# Split before the right wrist peaks near the switch to the next controller.
BANDS = (WINDOW.start, 75, 125, 134, grip.LIFT.start)
WRIST_YAW = (21, 28)


def failed(values):
    return (
        (values["peak_demand"] >= 1.0)
        | (values["peak_guard_n"] > 1e-6)
        | (values["min_guard_mm"] <= 0)
        | (values["early_tip_floor_n"] <= THRESHOLD_N)
    )


def contact_risk(values, clearance_mm=None, support_n=None):
    """Use the fixed 150 ms six-tip floor, independently of wrist torque."""
    result = np.zeros(values.shape, dtype=bool)
    for field, limit in (
        ("min_guard_mm", clearance_mm),
        ("early_tip_floor_n", support_n),
    ):
        if limit is not None:
            if (
                not np.isfinite(limit)
                or limit < 0
                or not np.isfinite(values[field]).all()
            ):
                raise ValueError("Invalid contact margin or measurement")
            result |= values[field] <= limit
    return result


def wrists(
    values,
    groups,
    *,
    profiles,
    peaks,
    failures=False,
    clearance_mm=None,
    support_n=None,
):
    """Rank wrist peaks within a prefix. Check failures and margins everywhere."""
    if (
        values.ndim != 2
        or len(values) != len(groups)
        or profiles < 1
        or peaks < 0
        or not (peaks or failures or clearance_mm is not None or support_n is not None)
        or not np.isfinite(values["peak_demand"]).all()
    ):
        raise ValueError("Invalid wrist screening population or limits")
    take = contact_risk(values, clearance_mm, support_n)
    if failures:
        take |= failed(values)
    sample = values[:profiles]
    tick = sample["peak_tick"]
    for motor in WRIST_YAW:
        for start, stop in zip(BANDS[:-1], BANDS[1:], strict=True):
            index = np.flatnonzero(
                (sample["motor"] == motor) & (tick >= start) & (tick < stop)
            )
            order = np.argsort(-sample["peak_demand"].ravel()[index], kind="stable")
            take.flat[index[order[:peaks]]] = True
    return [
        dict(case, slots=np.flatnonzero(mask).tolist())
        for case, mask in zip(groups, take, strict=True)
        if mask.any()
    ]


def extend(
    previous, groups, values, *, near, repeat, clearance_mm=None, support_n=None
):
    """Copy near-limit profiles, repeating failures on the other clocks."""
    records = [dict(c, slots=[slot]) for c in groups for slot in c["slots"]]
    if (
        not 0 < near < repeat <= 1
        or values.shape != (len(records),)
        or not np.isfinite(values["peak_demand"]).all()
    ):
        raise ValueError("Invalid wrist rescreen measurements or thresholds")
    demand = values["peak_demand"]
    bad = failed(values)
    order = np.argsort(-demand, kind="stable")
    keep = bad | (demand > near) | contact_risk(values, clearance_mm, support_n)
    risks = [records[i] for i in order if keep[i]]
    others = [
        dict(records[i], substeps=clock)
        for i in order
        if bad[i] or demand[i] >= repeat
        for clock in (1, 2, 4)
    ]
    return merge(previous, risks, others)


def rescreen(
    source,
    trials,
    prepared,
    prior,
    output,
    screens,
    *,
    workers=1,
    profiles=512,
    peaks=50,
    failures=False,
    clearance_mm=None,
    support_n=None,
    all_clocks=False,
    near=0.967,
    repeat=0.995,
):
    if workers < 1 or not screens or not 0 < near < repeat <= 1:
        raise ValueError("Expected training screens and valid wrist rescreen settings")
    rows, _, meta = cases.training(source, trials)
    digest = file_sha256(prepared / "run.json")
    (_, current), fit = load_prepared(prepared, source, meta["lift_sha256"])
    identity = {k: meta[k] for k in ("court_sha256", "pairs_sha256")}
    baseline = read(prior)
    if (
        baseline["kind"] != "g1-early-cases"
        or baseline["population"] != "training"
        or baseline["update_sha256"] != digest
        or any(fit[k] != v or baseline[k] != v for k, v in identity.items())
    ):
        raise ValueError("Expected a training selection for this support update")
    verify_samples(prior / "selection.json", baseline["selection_sha256"])
    previous = json.loads((prior / "selection.json").read_bytes())
    if merge(previous) != previous or baseline["shots"] != sum(
        len(c["slots"]) for c in previous
    ):
        raise ValueError("Incomplete initial selection")

    margins = {
        k: v
        for k, v in (("clearance_mm", clearance_mm), ("support_n", support_n))
        if v is not None
    }
    sources, batches = [], []
    for folder in screens:
        report, stamp, values, groups, early = measurements(folder, identity)
        if not early:
            raise ValueError("Expected per-motor training screens")
        batch = wrists(
            values, groups, profiles=profiles, peaks=peaks, failures=failures, **margins
        )
        batches.append(batch)
        sources.append(
            dict(
                run_sha256=stamp,
                update_sha256=report["update_sha256"],
                selected=sum(len(c["slots"]) for c in batch),
            )
        )
    selected = merge(*batches)
    if not selected:
        raise ValueError("No support profiles selected")
    if all_clocks:
        selected = merge([dict(c, substeps=f) for c in selected for f in (1, 2, 4)])

    def replay(case):
        trial = cases.training_trial(rows, case)
        angles = None if trial.previous is None else trial.previous[:, : WINDOW.width]
        return measure(
            source, trial, angles, current, slots=case["slots"], factor=case["substeps"]
        )

    blocks = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, block in enumerate(pool.map(replay, selected), 1):
            blocks.append(block)
            if i % 256 == 0 or i == len(selected):
                print("Remeasured", i, len(selected), flush=True)
    values = np.concatenate(blocks)
    updated = extend(previous, selected, values, near=near, repeat=repeat, **margins)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    verify_samples(prior / "selection.json", baseline["selection_sha256"])
    if (
        file_sha256(prepared / "run.json") != digest
        or load_prepared(prepared, source, meta["lift_sha256"])[1] != fit
        or read(prior) != baseline
        or any(
            file_sha256(f / "run.json") != s["run_sha256"]
            for f, s in zip(screens, sources, strict=True)
        )
    ):
        raise ValueError("Changed inputs during wrist rescreen")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", updated)
    write_json(
        output / "run.json",
        dict(
            kind="g1-early-cases",
            population="training",
            **identity,
            update_sha256=digest,
            previous_shots=baseline["shots"],
            prior_sha256=file_sha256(prior / "run.json"),
            sources=sources,
            rescreen=dict(
                groups=selected,
                first_profiles=profiles,
                peaks=peaks,
                failures=failures,
                **margins,
                **({"all_clocks": True} if all_clocks else {}),
                near=near,
                repeat=repeat,
                bands=BANDS,
                motors=WRIST_YAW,
                metrics_sha256=write_array(output / "metrics.npy", values),
                **summarize(values),
            ),
            profiles=len(updated),
            shots=sum(len(c["slots"]) for c in updated),
            selection_sha256=file_sha256(output / "selection.json"),
        ),
    )
    print("Current support", summarize(values), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trials", "prepared", "prior", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("screens", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profiles", type=int, default=512)
    parser.add_argument("--peaks", type=int, default=50)
    parser.add_argument(
        "--failures",
        action="store_true",
        help="Also replay failures from the entire screen",
    )
    parser.add_argument(
        "--clearance-mm",
        type=float,
        help="Replay small wrist housing clearances over the full screen",
    )
    parser.add_argument(
        "--support-n",
        type=float,
        help="Replay small weakest-finger loads over the full screen",
    )
    parser.add_argument(
        "--all-clocks",
        action="store_true",
        help="Remeasure each reset with 2, 1 and 0.5 ms physics",
    )
    parser.add_argument("--near", type=float, default=0.967)
    parser.add_argument("--repeat", type=float, default=0.995)
    rescreen(**vars(parser.parse_args()))
