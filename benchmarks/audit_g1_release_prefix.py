"""Measure the first eight release commands on the exact late training slots.

Compare the previous shooting policy's eight frozen commands to a fresh
readout after a different pickup. Fits with --refresh-release include both
continuations. Reconstruct them independently using native arena sensors.
Neither is the release policy fitted later in the deployment pipeline.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from g1_lift_storage import verify_samples, write_array
from g1_rise import observe
from g1_rise_exchange import CONTINUATION
from g1_support_sensors import (
    TIPS,
    effort_ratio,
    housing_gap_mm,
    instrumented_profile,
    patch_forces,
    tip_motion,
)
from record_g1_rise_tail import snapshots

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

LABELS = ("previous", "frozen", "refreshed")


def measure(model, initial, control, lag, factor):
    """Pair each contact with the incoming pose and request before clipping."""
    if len(initial) != len(lag) or control.shape != (len(lag), CONTINUATION, model.nu):
        raise ValueError("The queued release prefix is incomplete")
    path, raw = observe(model, initial, control, substeps=factor)
    state = np.concatenate((initial[:, None], path[:, :-1]), axis=1)
    demand = effort_ratio(model, state, control.repeat(factor, axis=1))
    i = np.arange(len(initial))
    t, k = np.unravel_index(demand.reshape(len(i), -1).argmax(1), demand.shape[1:])
    pad = patch_forces(raw)
    tips = pad[:, :, 1, TIPS]
    both = (tips[:, :, :2] > THRESHOLD_N).all(-1)
    velocity, gap = tip_motion(model, raw)
    dt = 1000 * DT / factor
    active = tips > THRESHOLD_N
    fields = dict(
        peak_demand=demand[i, t, k],
        motor=k,
        tick=grip.START + t / factor,
        ms=(grip.START + lag + t / factor) * (1000 * DT),
        clipped_ms=(demand.max(-1) >= 1).sum(1) * dt,
        min_guard_mm=housing_gap_mm(model, state, raw).min((1, 2)),
        peak_guard_n=pad[..., len(PATCHES) :].max((1, 2, 3)),
        peak_digit_n=tips.max((1, 2)),
        pair_ms=both.sum(1) * dt,
        single_ms=(active.sum(-1) == 1).sum(1) * dt,
        unloaded_ms=(~active.any(-1)).sum(1) * dt,
        end_index_gap_mm=gap[:, -1, 1, 0] * 1000,
        end_index_n=tips[:, -1, 0],
        end_middle_n=tips[:, -1, 1],
        path_mm=(np.linalg.norm(velocity[:, :, 1], axis=-1) * active).sum(1).max(1)
        * dt,
    )
    scores = np.empty(len(i), dtype=[(name, "<f8") for name in fields])
    for key, values in fields.items():
        if not np.isfinite(values).all():
            raise ArithmeticError("Non-finite release statistic")
        scores[key] = values
    return scores


def compare(source, teacher, trial, slots, factor, weights):
    model = instrumented_profile(
        source, trial.dynamics, trial.shift[0], trial.shift[1:], motion=True
    )
    model.opt.timestep = DT / factor
    lag = trial.delay[slots].astype(int)
    ticks = (grip.START + lag) * factor - 1
    first = (grip.LIFT.start + lag[:, None]) * factor
    rows = np.arange(len(slots))

    def prepare(w):
        _, _, path, angles = cases.tail_inputs(source, trial, slots, w, factor=factor)
        commands = np.stack(
            [
                teacher(np.r_[trial.targets[j], angles[k]])[:CONTINUATION]
                for k, j in enumerate(slots)
            ]
        )
        state = path[rows, ticks]
        return state, commands, angles, path[rows[:, None], first - 1]

    a, b = map(prepare, weights)
    np.testing.assert_array_equal(
        a[2][:, : grip.LIFT.width], b[2][:, : grip.LIFT.width]
    )
    np.testing.assert_array_equal(a[3], b[3])
    results = measure(
        model,
        np.concatenate((a[0], b[0], b[0])),
        np.concatenate((a[1], a[1], b[1])),
        np.tile(lag, 3),
        factor,
    )
    return results.reshape(3, len(slots))


def report(data, names):
    index = int(data["peak_demand"].argmax())
    r = data[index]
    return dict(
        shots=len(data),
        saturated=int(np.sum(data["peak_demand"] >= 1)),
        contacts=int(np.sum(data["peak_guard_n"] > 1e-6)),
        unloaded=int(np.sum(data["unloaded_ms"] > 0)),
        worst=dict(
            index=index,
            name=names[int(r["motor"])],
            **{key: float(r[key]) for key in data.dtype.names},
        ),
        mean_single_ms=float(data["single_ms"].mean()),
        mean_pair_ms=float(data["pair_ms"].mean()),
        mean_path_mm=float(data["path_mm"].mean()),
        mean_end_index_gap_mm=float(data["end_index_gap_mm"].mean()),
    )


def audit(initial, trials, tail, output, *, workers=1):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    source = initial / "deploy/court.xml"
    pairs, _, meta = cases.training(source, trials)
    manifest = cases.teacher_info(initial, meta)
    teacher = Deployment(source.parent)
    digest = file_sha256(tail / "run.json")
    weights, info = snapshots(tail, source, meta["lift_sha256"])
    fit = info["tail"]
    if (
        fit.get("continuation_ticks") != CONTINUATION
        or not fit.get("share_load")
        or info["teacher_policy_sha256"] != manifest["policy_sha256"]
        or info["pairs_sha256"] != meta["pairs_sha256"]
    ):
        raise ValueError("Different teacher or late transfer configuration")

    def one(item):
        return compare(
            source,
            teacher,
            cases.training_trial(pairs, item),
            item["slots"],
            item["substeps"],
            (weights[1], weights[-1]),
        )

    batches = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(one, fit["cases"]), 1):
            batches.append(batch)
            if i % 128 == 0 or i == len(fit["cases"]):
                print("Release prefix", i, len(fit["cases"]), flush=True)
    data = np.concatenate(batches, axis=1)
    model = mj.MjModel.from_xml_path(str(source))
    names = [model.actuator(i).name for i in range(model.nu)]
    measured = [report(x, names) for x in data]
    for j, expected in enumerate((fit["initial"], fit["history"][-1])):
        np.testing.assert_allclose(
            measured[j]["worst"]["peak_demand"],
            expected["max_handoff_demand"],
            rtol=0,
            atol=1e-5,
        )
    if fit.get("refresh_release"):
        for j, expected in ((0, fit["initial"]), (-1, fit["history"][-1])):
            np.testing.assert_allclose(
                measured[j]["worst"]["peak_demand"],
                expected["max_refreshed_demand"],
                rtol=0,
                atol=1e-5,
            )
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        digest != file_sha256(tail / "run.json")
        or snapshots(tail, source, meta["lift_sha256"])[1] != info
        or cases.teacher_info(initial, meta) != manifest
    ):
        raise ValueError("Late lift or teacher changed during replay")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-release-prefix",
            population="training",
            deployment=False,
            teacher_policy_sha256=manifest["policy_sha256"],
            tail_sha256=digest,
            dt=DT,
            mujoco=mj.__version__,
            continuation=CONTINUATION,
            threshold_n=THRESHOLD_N,
            labels=LABELS,
            motors=names,
            shots=data.shape[1],
            cases=fit["cases"],
            summaries=measured,
            metrics_sha256=write_array(output / "metrics.npy", data),
        ),
    )
    print(
        [
            (r["saturated"], r["worst"]["peak_demand"], r["worst"]["name"])
            for r in measured
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "trials", "tail", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    audit(**vars(parser.parse_args()))
