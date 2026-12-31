"""Replay a late support update from reset on matched MuJoCo trajectories.

A development audit, before the aim refit. Keep control and encoder
sampling at 500 Hz even when measuring every 1 or 0.5 ms physics step.
Score both policies on the same profiles, delays and noisy readings.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from g1_lift_storage import verify_samples, write_array
from g1_rise import load_update
from g1_support_sensors import (
    GROUPS,
    GUARDS,
    TIPS,
    effort_ratio,
    housing_gap_mm,
    patch_forces,
    tip_motion,
)

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT, RISE, THRESHOLD_N, rise_signals
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

LABELS = ("previous", "current")
SEED = 83104629


def metrics(model, lag, ctrl, path, sensors, factor, *, start=grip.LIFT.readout):
    """Sample forces and kinematics at the incoming pose, including the queue."""
    dt_s = DT / factor
    idx = np.arange(len(lag))[:, None]
    t = np.arange(start * factor, RISE.stop * factor) + lag[:, None] * factor
    states, raw = path[idx, t - 1], sensors[idx, t]
    pad = patch_forces(raw)
    demand = effort_ratio(model, states, ctrl[idx, t // factor])
    gap = housing_gap_mm(model, states, raw)
    i, g = np.unravel_index(gap.reshape(len(lag), -1).argmin(1), gap.shape[1:])

    # Count single-finger support only over the 160 ms late lift. Start
    # checking torque and housing earlier, at the first modified command.
    window = slice((RISE.start - start) * factor, None)
    fingers = pad[:, window, :, : len(PATCHES)] @ GROUPS
    result = rise_signals(fingers, substeps=factor)
    tips = pad[:, window, :, TIPS]
    velocity, _ = tip_motion(model, raw[:, window])
    speed = np.linalg.norm(velocity, axis=-1) * 1000
    travel = (speed * (tips > THRESHOLD_N)).sum(1) * dt_s
    load = tips.sum((1, 2, 3))
    weighted = (speed * tips).sum((1, 2, 3)) / np.maximum(load, 1e-12)
    result.update(
        peak_guard_n=pad[..., len(PATCHES) :].max((1, 2, 3)),
        min_guard_mm=gap.min((1, 2)),
        nearest_guard_tick=start + i / factor,
        nearest_guard_id=g,
        peak_demand=demand.max((1, 2)),
        tail_peak_demand=demand[:, (LIFT.stop - start) * factor :].max((1, 2)),
        max_loaded_travel_mm=travel.max((1, 2)),
        weighted_speed_mm_s=weighted,
        tip_load_ns=load * dt_s,
    )
    # A late wave overlaps the last 50 ms of the early support test.
    # Measure the weakest of all six tips on one uninterrupted 150 ms span.
    steps = np.arange(LIFT.start * factor, LIFT.stop * factor)
    support = patch_forces(sensors[idx, steps + lag[:, None] * factor])
    weak = support[..., TIPS].min((2, 3))
    spans = np.lib.stride_tricks.sliding_window_view(weak, 75 * factor, axis=1)
    result["best_150ms_floor_n"] = spans.min(2).max(1)
    if not np.isfinite(list(result.values())).all():
        raise ArithmeticError("Nonfinite pickup measurement")
    return result


def paired(source, trial, weights, factor, *, prepared=False):
    if prepared:
        slots = list(range(len(trial.delay)))
        return [
            metrics(m, lag, u, path, raw, factor, start=grip.PREPARED_SUPPORT.start)
            for m, lag, u, path, raw in cases.replay_prepared(
                source, trial, slots, weights, factor=factor
            )
        ]
    model, init, base, history = cases.setup(
        source, trial, weights[0], factor, sensors=True
    )
    results = []
    window = grip.LIFT
    for j, w in enumerate(weights):
        angles = history
        ctrl, path, sensors, measured = cases.run(
            model, init, base, trial, angles, w, factor
        )
        if not j:
            np.testing.assert_array_equal(measured, history)
            commands, states = ctrl, path
        else:
            # This tests also the varying 0..10 tick motor queue. The
            # trajectory includes all fine steps, including the last one
            # just before a changed control can affect the ball.
            stop = window.readout + trial.delay
            prefix = np.arange(ctrl.shape[1]) < stop[:, None]
            np.testing.assert_array_equal(ctrl[prefix], commands[prefix])
            mask = prefix.repeat(factor, axis=1)
            np.testing.assert_array_equal(path[mask], states[mask])
        results.append(
            metrics(
                model, trial.delay, ctrl, path, sensors, factor, start=window.readout
            )
        )
    return results


def groups(rows, population, *, count=None):
    if population == "corners":
        ids = [(i, r) for i in range(len(cases.CORNERS)) for r in cases.RADII]
    elif population in ("varied", "nominal"):
        ids = list(range(len(rows)))
    else:
        raise ValueError("Unknown rise audit population")
    if count is not None and not 1 <= count <= len(ids):
        raise ValueError("Requested more groups than available")
    order = np.random.default_rng(SEED).permutation(len(ids))[:count]
    for k in order:
        item = ids[k]
        if population == "corners":
            yield item, cases.corner(*item)
        else:
            yield (
                (item, None),
                cases.paired(rows, item, nominal=population == "nominal"),
            )


def summary(data):
    value = data.reshape(-1)
    result = {}
    for key in value.dtype.names:
        if key.startswith("nearest_"):
            continue
        x = value[key]
        result[key] = dict(
            min=float(x.min()),
            mean=float(x.mean()),
            p95=float(np.quantile(x, 0.95)),
            max=float(x.max()),
        )
    return dict(
        guard_contacts=int(np.sum(value["peak_guard_n"] > 1e-6)),
        saturations=int(np.sum(value["peak_demand"] >= 1)),
        interrupted_six=int(np.sum(value["best_150ms_floor_n"] <= THRESHOLD_N)),
        hand_unloaded=int(
            np.sum((value["left_unloaded_ms"] + value["right_unloaded_ms"]) > 0)
        ),
        metrics=result,
    )


def audit(
    initial,
    trials,
    update,
    output,
    *,
    workers=1,
    factor=1,
    population="corners",
    count=None,
    prepared=False,
):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    loader = load_update
    if prepared:
        from g1_prepared_support import load_prepared

        loader = load_prepared
    weights, fit = loader(update, source, meta["lift_sha256"])
    if (
        fit["pairs_sha256"] != meta["pairs_sha256"]
        or fit["teacher_policy_sha256"] != teacher["policy_sha256"]
    ):
        raise ValueError("Different rise teacher or training batch")
    update_hash = file_sha256(update / "run.json")
    selected = list(groups(rows, population, count=count))
    output.mkdir(parents=True, exist_ok=False)

    def replay(item):
        return paired(source, item[1], weights, factor, prepared=prepared)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, records in enumerate(pool.map(replay, selected)):
            if not k:
                slots = len(selected[0][1].delay)
                dtype = [(name, "<f8") for name in records[0]]
                data = np.empty((len(selected), len(LABELS), slots), dtype=dtype)
            for j, record in enumerate(records):
                for field in data.dtype.names:
                    data[k, j][field] = record[field]
            if (k + 1) % 64 == 0 or k + 1 == len(selected):
                print("Rise audit", k + 1, len(selected), flush=True)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        cases.teacher_info(initial, meta) != teacher
        or file_sha256(update / "run.json") != update_hash
        or loader(update, source, meta["lift_sha256"])[1] != fit
    ):
        raise ValueError("Rise inputs changed during replay")
    digest = write_array(output / "metrics.npy", data)
    policies = {label: summary(data[:, i]) for i, label in enumerate(LABELS)}
    write_json(
        output / "run.json",
        dict(
            kind="g1-prepared-audit" if prepared else "g1-rise-audit",
            development=True,
            mujoco=mj.__version__,
            population=population,
            seed=SEED,
            factor=factor,
            dt_s=DT / factor,
            control_dt_s=DT,
            threshold_n=THRESHOLD_N,
            groups=[item[0] for item in selected],
            shots=len(selected) * slots,
            labels=LABELS,
            guard_ids=GUARDS,
            teacher_policy_sha256=teacher["policy_sha256"],
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            update_sha256=update_hash,
            metrics_sha256=digest,
            **policies,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "update", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--factor", type=int, choices=(1, 2, 4), default=1)
    p.add_argument(
        "--population", choices=("corners", "varied", "nominal"), default="corners"
    )
    p.add_argument(
        "--prepared",
        action="store_true",
        help="Recompute the second decision from a new early support trajectory",
    )
    p.add_argument("--count", type=int)
    audit(**vars(p.parse_args()))
