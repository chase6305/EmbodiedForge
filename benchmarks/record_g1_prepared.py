"""Reapply each early support update from reset, then remeasure the late lift.

Use the original noisy batch to draw encoder errors. Query each revised
support at pose 36, then its own pose history at 132. The original pickup,
the warm start, and subsequent APG updates are separate rows. The full
trajectory through tick 219 is checked on the native integration clock.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from audit_g1_rise import metrics, summary
from g1_early_loss import best_floor, retained_span, support_span
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import WINDOW, combine, load_prepared
from g1_rise_cases import replay_prepared as replay
from g1_support_sensors import (
    GROUPS,
    TIPS,
    effort_ratio,
    housing_gap_mm,
    patch_forces,
    tip_velocity,
)

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def snapshots(folder, source, digest):
    """Load only a complete fit with a replayable full-scale endpoint."""
    support, update = folder / "support", folder / "updates"
    (old, last), config = load_prepared(update, source, digest)
    fit = json.loads((support / "run.json").read_bytes())
    if (
        "tail" in config
        or config["gain"] != 1.0
        or config["support_run_sha256"] != file_sha256(support / "run.json")
        or fit["kind"] != "g1-early-support"
        or fit.get("deployment") is not False
        or fit["mujoco"] != mj.__version__
        or fit["support_timing"] != WINDOW.contract()
        or fit["before_sha256"] != digest
        or any(
            fit[k] != config[k]
            for k in ("court_sha256", "pairs_sha256", "rise_run_sha256")
        )
        or len(fit["cases"]) != fit["profiles"]
        or not fit["shots"]
        or sum(len(c["slots"]) for c in fit["cases"]) != fit["shots"]
    ):
        raise ValueError("Different early support training or pickup")
    if "shell_sha256" in fit:
        from g1_shell_loss import identity, library

        if not fit.get("guard_lift") or fit["shell_sha256"] != identity(library()):
            raise ValueError("Missing wrist clearance check or different visible mesh")
    verify_samples(support / "updates.npy", fit["updates_sha256"])
    verify_samples(support / "nodes.npy", fit["nodes_sha256"])
    nodes = np.load(support / "updates.npy", allow_pickle=False)
    late = np.load(update / "late.npy", allow_pickle=False)
    if type(fit.get("continuous_span", False)) is not bool:
        raise ValueError("Unknown support interval selection")
    if len(nodes) < 2 or len(nodes) != len(fit["history"]) + 1:
        raise ValueError("Incomplete early support history")
    for path in (support / "nodes.npy", update / "early.npy"):
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), nodes[-1])
    weights = [old] + [combine(old, node, late, 1.0) for node in nodes[:-1]] + [last]
    return weights, fit, config


def measure_step(model, lag, u, path, raw, factor, *, guard_lift=False, shells=None):
    """Distinguish digit-region forces in the fit from loads on tip patches."""
    result = metrics(model, lag, u, path, raw, factor, start=WINDOW.start)
    rows = np.arange(len(lag))[:, None]
    ticks = (
        np.arange(WINDOW.start * factor, grip.LIFT.start * factor)
        + factor * lag[:, None]
    )
    state, sensors = path[rows, ticks - 1], raw[rows, ticks]
    pads = patch_forces(sensors)
    regions = pads[..., : len(PATCHES)] @ GROUPS
    tips = pads[..., TIPS]
    gap = housing_gap_mm(model, state, sensors)
    demand = effort_ratio(model, state, u[rows, ticks // factor])
    end = path[np.arange(len(lag)), ticks[:, -1], 37:40]
    result.update(
        early_min_guard_mm=gap.min((1, 2)),
        early_peak_guard_n=pads[..., len(PATCHES) :].max((1, 2, 3)),
        early_peak_demand=demand.max((1, 2)),
        early_peak_digit_n=regions[..., :3].max((1, 2, 3)),
        early_min_hand_n=regions.sum(-1).min((1, 2)),
        early_tip_floor_n=np.array([best_floor(v, factor) for v in tips]),
    )
    if guard_lift:
        future = (
            np.arange(grip.LIFT.start * factor, LIFT.stop * factor)
            + lag[:, None] * factor
        )
        incoming = path[rows, future - 1]
        clearance = housing_gap_mm(model, incoming, raw[rows, future])
        requests = effort_ratio(model, incoming, u[rows, future // factor])
        result.update(
            early_min_lift_guard_mm=clearance.min((1, 2)),
            early_peak_lift_demand=requests.max((1, 2)),
        )
        if shells is not None:
            from g1_shell_loss import replay as shell_gaps

            result.update(
                early_min_shell_mm=shell_gaps(model, state, sensors, shells),
                early_min_lift_shell_mm=shell_gaps(
                    model, incoming, raw[rows, future], shells
                ),
            )
    return result, regions[..., :3], end


def sliding_trace(model, lag, raw, factor):
    """Six pad forces and true tangential speeds before each integration step."""
    rows = np.arange(len(lag))[:, None]
    ticks = np.arange(WINDOW.start * factor, grip.LIFT.start * factor)
    sensor = raw[rows, ticks + lag[:, None] * factor]
    tips = patch_forces(sensor)[..., TIPS]
    speeds = np.linalg.norm(tip_velocity(model, sensor), axis=-1) * 1000
    return tips, speeds


def sliding_stats(tips, speed, spans, factor):
    """Keep the warm start's intervals fixed, including any later loss of load.

    The differentiable residual uses a 2 mm/s smoothing speed even at rest.
    Check those estimates separately from the measured, loaded slip paths.
    Each summary is a scalar per shot across the six pad contacts.
    """
    if (
        tips.ndim != 4
        or tips.shape[-2:] != (2, 3)
        or tips.shape != speed.shape
        or len(tips) != len(spans)
        or factor not in (1, 2, 4)
        or any(len(t[z]) != 75 * factor for t, z in zip(tips, spans, strict=True))
        or not np.isfinite(speed).all()
        or not np.isfinite(tips).all()
        or (speed < 0).any()
        or (tips < 0).any()
    ):
        raise ValueError("Expected paired forces and speeds over fixed 150 ms spans")
    f, v = [
        np.stack([row[z] for row, z in zip(x, spans, strict=True)])
        for x in (tips, speed)
    ]
    dt = DT / factor
    active = f > THRESHOLD_N
    slide = np.where(active, v, 0)
    weights = np.where(active, f, 0)
    mass = weights.sum(axis=(1, 2, 3))
    weighted = (weights * slide).sum(axis=(1, 2, 3))
    smooth = np.hypot(v, 2.0)
    return dict(
        early_span_floor_n=f.min(axis=(1, 2, 3)),
        early_span_six_ms=active.all(axis=(2, 3)).sum(1) * (1000 * dt),
        early_span_loaded_travel_mm=slide.sum(1).max(axis=(1, 2)) * dt,
        early_span_loaded_speed_mm_s=slide.max(axis=(1, 2, 3)),
        early_span_weighted_mm_s=np.divide(
            weighted, mass, out=np.zeros_like(weighted, dtype=float), where=mass > 0
        ),
        early_peak_span_travel_mm=smooth.sum(1).max(axis=(1, 2)) * dt,
        early_peak_span_speed_mm_s=smooth.max(axis=(1, 2, 3)),
    )


def measure(
    source,
    trial,
    slots,
    weights,
    *,
    factor,
    observer=None,
    continuous=False,
    sliding=False,
    retain_support=False,
    guard_lift=False,
    shell_clearance=False,
):
    shells = None
    if shell_clearance:
        from g1_shell_loss import library

        shells = library()
        guard_lift = True
    data, motion = [], []
    for model, lag, u, x, raw in replay(source, trial, slots, weights, factor=factor):
        data.append(
            measure_step(
                model, lag, u, x, raw, factor, guard_lift=guard_lift, shells=shells
            )
        )
        if sliding:
            motion.append(sliding_trace(model, lag, raw, factor))
        if observer is not None:
            observer(model, lag, u, x, raw)
    _, initial, baseline = data[1]
    spans = [support_span(f, factor, continuous=continuous) for f in initial]
    if retain_support:
        retained = [
            retained_span(f, factor, z) for f, z in zip(initial, spans, strict=True)
        ]
    floor = np.array([min(0.13, 0.9 * best_floor(f, factor)) for f in initial])
    blocks = []
    for index, (measured, regions, end) in enumerate(data):
        if sliding:
            measured.update(sliding_stats(*motion[index], spans, factor))
        if retain_support:
            measured["early_min_retained_n"] = np.array(
                [f[z].min() for f, z in zip(regions, retained, strict=True)]
            )
            measured["early_retained_ms"] = np.array(
                [(z.stop - z.start) * (1000 * DT / factor) for z in retained]
            )
        measured.update(
            early_min_support_n=np.array(
                [f[z].min() for f, z in zip(regions, spans, strict=True)]
            ),
            early_min_span_margin_n=np.array([best_floor(f, factor) for f in regions])
            - floor,
            early_max_drift_mm=np.linalg.norm(end - baseline, axis=-1) * 1000,
        )
        rows = np.empty(len(slots), dtype=[(k, "<f8") for k in measured])
        for key, values in measured.items():
            rows[key] = values
        blocks.append(rows)
    return np.stack(blocks)


def select(data, *, detailed=False):
    """When the warm start has no housing contact, show its smallest gap."""
    warm = data[1]
    peak = warm["early_peak_guard_n"]
    wrist = peak.argmax() if peak.max() > 1e-6 else warm["early_min_guard_mm"].argmin()
    result = dict(wrist=int(wrist), finger=int(data[-1]["best_150ms_floor_n"].argmin()))
    if detailed:
        result["motor"] = int(warm["early_peak_demand"].argmax())
        weakest = int(warm["best_150ms_floor_n"].argmin())
        if weakest != result["finger"]:
            result["weak"] = weakest
    return result


def epochs(data, fit):
    estimates = [fit["initial"], *fit["history"]]
    if (
        data.shape != (len(estimates) + 1, fit["shots"])
        or [r["update"] for r in estimates[1:]] != list(range(1, len(estimates)))
        or not all(np.isfinite(data[k]).all() for k in data.dtype.names)
    ):
        raise ValueError("Incomplete prepared support history")
    history = []
    for index, values in enumerate(data):
        step = index - 1 if index else None
        report = summary(values)
        if step is not None:
            slip = (
                ("peak_span_travel_mm", "peak_span_speed_mm_s")
                if "early_peak_span_travel_mm" in values.dtype.names
                else ()
            )
            for name in (
                "min_guard_mm",
                "peak_demand",
                "min_support_n",
                "min_span_margin_n",
                "min_hand_n",
                "peak_digit_n",
                "max_drift_mm",
                *slip,
                *(("min_retained_n",) if fit.get("retain_support") else ()),
                *(
                    ("min_shell_mm", "min_lift_shell_mm")
                    if fit.get("shell_sha256")
                    else ()
                ),
                *(
                    ("min_lift_guard_mm", "peak_lift_demand")
                    if fit.get("guard_lift")
                    else ()
                ),
            ):
                op = "min" if name.startswith("min_") else "max"
                np.testing.assert_allclose(
                    report["metrics"]["early_" + name][op],
                    estimates[step][name],
                    rtol=0,
                    atol=1e-5,
                    err_msg=f"Mismatch for {name} at update {step}",
                )
        history.append(dict(update=step, **report))
    return history


def record(initial, trials, folder, output, *, workers=1, sliding=False):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    weights, fit, config = snapshots(folder, source, meta["lift_sha256"])
    digest = file_sha256(folder / "updates/run.json")
    if (
        fit["pairs_sha256"] != meta["pairs_sha256"]
        or teacher["policy_sha256"] != config["teacher_policy_sha256"]
    ):
        raise ValueError("Different starting policy or training set")

    def group(case):
        trial = cases.training_trial(rows, case)
        return measure(
            source,
            trial,
            case["slots"],
            weights,
            factor=case["substeps"],
            continuous=fit.get("continuous_span", False),
            sliding=sliding,
            retain_support=fit.get("retain_support", False),
            guard_lift=fit.get("guard_lift", False),
            shell_clearance="shell_sha256" in fit,
        )

    out = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(group, fit["cases"]), 1):
            out.append(batch)
            if i % 16 == 0 or i == fit["profiles"]:
                print("Early replay", i, fit["profiles"], flush=True)
    data = np.concatenate(out, axis=1)
    history = epochs(data, fit)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        cases.teacher_info(initial, meta) != teacher
        or file_sha256(folder / "updates/run.json") != digest
        or snapshots(folder, source, meta["lift_sha256"])[1] != fit
    ):
        raise ValueError("Prepared support inputs changed during replay")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-prepared-progress",
            population="training",
            mujoco=mj.__version__,
            dt=DT,
            threshold_n=THRESHOLD_N,
            shots=fit["shots"],
            teacher_policy_sha256=teacher["policy_sha256"],
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            update_sha256=digest,
            metrics_sha256=write_array(output / "metrics.npy", data),
            selected=select(data, detailed=fit.get("continuous_span", False)),
            history=history,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "folder", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--sliding",
        action="store_true",
        help="Remeasure pad slip over each warm start's fixed 150 ms interval",
    )
    record(**vars(p.parse_args()))
