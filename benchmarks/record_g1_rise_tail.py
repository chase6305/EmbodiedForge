"""Verify the late arm fit from reset before retraining the release.

Compare each accepted update on the original noise draws. Check every
command, incoming state and sensor through the last six-tip sample.
Report peaks during the full pickup and the late arm motion separately.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from audit_g1_rise import metrics, summary
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import WINDOW, combine, load_prepared, tail_history
from g1_rise_exchange import CONTINUATION
from g1_support_sensors import GROUPS, effort_ratio, patch_forces, tip_motion

from embodiedforge.basketball.finger_loads import LIFT, RISE, THRESHOLD_N, support_order
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

MOTORS = {
    "wrist": ((19, 20, 21), (26, 27, 28)),
    "shoulder": ((15, 16, 17), (22, 23, 24)),
}


def snapshots(folder, source, digest):
    (base, current), config = load_prepared(folder, source, digest)
    if "tail" not in config:
        raise ValueError("Expected a late arm correction")
    early = np.load(folder / "early.npy", allow_pickle=False)
    records = tail_history(folder, config)
    proposals = [combine(base, early, z, config["gain"]) for z in records[:-1]]
    return [base, *proposals, current], config


def peak_fields(demand, motors, factor):
    """Measure the pre-clipping peak on every physics step, not only motor ticks."""
    values = demand[:, :, motors]
    ticks, local = np.unravel_index(
        values.reshape(len(values), -1).argmax(1), values.shape[1:]
    )
    return dict(
        demand=values[np.arange(len(values)), ticks, local],
        motor=np.asarray(motors)[local],
        tick=LIFT.stop + ticks / factor,
    )


def measure(source, trial, slots, weights, *, factor, observer=None, exchange=False):
    samples = []
    for i, (model, lag, u, path, raw) in enumerate(
        cases.replay_prepared(source, trial, slots, weights, factor=factor)
    ):
        if observer is not None:
            observer(model, lag, u, path, raw)
        idx = np.arange(len(lag))[:, None]
        steps = (
            np.arange(LIFT.stop * factor, RISE.stop * factor) + lag[:, None] * factor
        )
        final = path[np.arange(len(lag)), steps[:, -1]]
        end = final[:, 37:40]
        if i:
            keep = np.arange(u.shape[1]) < (LIFT.stop + lag[:, None])
            native = keep.repeat(factor, axis=1)
            if i == 1:
                initial = end.copy()
                start_vel = final[:, 79:85].copy()
                commands = u[keep]
                states = path[native]
                sensors = raw[native]
            else:
                np.testing.assert_array_equal(u[keep], commands)
                np.testing.assert_array_equal(path[native], states)
                np.testing.assert_array_equal(raw[native], sensors)
        values = metrics(model, lag, u, path, raw, factor, start=WINDOW.start)
        demand = effort_ratio(model, path[idx, steps - 1], u[idx, steps // factor])
        for name, pair in MOTORS.items():
            fields = peak_fields(demand, sum(pair, ()), factor)
            values.update({f"{name}_{k}": v for k, v in fields.items()})
        values["max_ball_shift_mm"] = (
            np.linalg.norm(end - initial, axis=-1) * 1000 if i else np.zeros(len(lag))
        )
        if exchange:
            difference = final[:, 79:85] - start_vel if i else np.zeros((len(lag), 6))
            _, gap = tip_motion(model, raw[idx, steps[:, : -3 * factor]])
            # The movie shows 330–440 ms. A hand can be on one digit
            # only in the earlier, frozen part of the 280–440 ms statistic.
            right = patch_forces(raw[idx, steps])[:, :, 1, : len(PATCHES)] @ GROUPS
            order, solo = support_order(right)
            values.update(
                tail_right_single_impulse_mns=1000
                * DT
                / factor
                * np.where(solo, order[..., -1], 0.0).sum(-1),
                delta_speed_mm_s=1000 * np.linalg.norm(difference[:, :3], axis=-1),
                delta_spin_rad_s=np.linalg.norm(difference[:, 3:], axis=-1),
                max_second_gap_mm=1000 * np.sort(gap, axis=-1)[..., 1].max((1, 2)),
            )
        block = np.empty(len(slots), dtype=[(k, "<f8") for k in values])
        for key, value in values.items():
            block[key] = value
        samples.append(block)
    return np.stack(samples)


def epochs(data, fit):
    recorded = [fit["initial"], *fit["history"]]
    if (
        data.shape != (len(recorded) + 1, fit["shots"])
        or not fit["shots"]
        or not all(np.isfinite(data[k]).all() for k in data.dtype.names)
        or any(r["update"] != i for i, r in enumerate(recorded[1:], start=1))
    ):
        raise ValueError("Incomplete late arm history")
    checks = [
        ("tail_peak_demand", "max", "tail_peak_demand"),
        ("right_single_ms", "mean", "mean_right_single_ms"),
        ("right_ring_only_ms", "mean", "mean_right_ring_only_ms"),
        ("max_ball_shift_mm", "max", "max_ball_shift_mm"),
    ]
    if "continuation_ticks" in fit:
        if fit["continuation_ticks"] != CONTINUATION:
            raise ValueError("Unexpected release horizon")
        checks.extend(
            [
                ("left_single_ms", "mean", "mean_left_single_ms"),
                ("both_single_ms", "mean", "mean_both_single_ms"),
                ("delta_speed_mm_s", "max", "delta_speed_mm_s"),
                ("delta_spin_rad_s", "max", "delta_spin_rad_s"),
                ("max_second_gap_mm", "max", "max_second_gap_mm"),
            ]
        )
    baseline = data["best_150ms_floor_n"][1]
    result = []
    for j, block in enumerate(data):
        report = summary(block)
        if j:
            np.testing.assert_array_equal(block["best_150ms_floor_n"], baseline)
            for field, operation, key in checks:
                np.testing.assert_allclose(
                    report["metrics"][field][operation],
                    recorded[j - 1][key],
                    atol=1e-5,
                    rtol=0,
                    err_msg=f"{field} at update {j - 1}",
                )
        result.append(dict(update=j - 1 if j else None, **report))
    return result


def right_durations(data):
    """Compare identical resets, including unchanged and worsened transfers."""
    duration = data["right_single_ms"]
    if duration.ndim != 2 or len(duration) < 3 or not np.isfinite(duration).all():
        raise ValueError("Expected complete paired right-hand durations")
    change = duration[-1] - duration[1]
    return dict(
        shorter=int((change < 0).sum()),
        equal=int((change == 0).sum()),
        longer=int((change > 0).sum()),
    )


def select(data, *, right_transfer=False):
    """Show the original motor peaks and the worst remaining late demand."""
    warm, end = data[1], data[-1]
    chosen = {
        "wrist": int(warm["wrist_demand"].argmax()),
        "shoulder": int(warm["shoulder_demand"].argmax()),
        "highest": int(end["tail_peak_demand"].argmax()),
        "drift": int(end["max_ball_shift_mm"].argmax()),
    }
    if "delta_speed_mm_s" in data.dtype.names:
        relief = warm["left_single_ms"] - end["left_single_ms"]
        if relief.max() > 0:
            chosen["sharing"] = int(relief.argmax())
        if right_transfer:
            right = warm["right_single_ms"] - end["right_single_ms"]
            if right.max() > 0:
                chosen["right_share"] = int(right.argmax())
        if end["tail_right_single_impulse_mns"].max() > 0:
            chosen["remaining"] = int(end["tail_right_single_impulse_mns"].argmax())
    return chosen


def record(initial, trials, tail, output, *, workers=1):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    digest = file_sha256(tail / "run.json")
    weights, config = snapshots(tail, source, meta["lift_sha256"])
    if (
        teacher["policy_sha256"] != config["teacher_policy_sha256"]
        or config["pairs_sha256"] != meta["pairs_sha256"]
    ):
        raise ValueError("Different teacher or rise trials")
    fit = config["tail"]

    def replay(item):
        trial = cases.training_trial(rows, item)
        return measure(
            source,
            trial,
            item["slots"],
            weights,
            factor=item["substeps"],
            exchange="continuation_ticks" in fit,
        )

    batches = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, block in enumerate(pool.map(replay, fit["cases"]), start=1):
            batches.append(block)
            if i % 32 == 0 or i == len(fit["cases"]):
                print("Late rise", i, len(fit["cases"]), flush=True)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        file_sha256(tail / "run.json") != digest
        or cases.teacher_info(initial, meta) != teacher
        or load_prepared(tail, source, meta["lift_sha256"])[1] != config
    ):
        raise ValueError("Late arm inputs changed during replay")
    data = np.concatenate(batches, axis=1)
    history = epochs(data, fit)
    transfer = "continuation_ticks" in fit
    paired = dict(right_durations=right_durations(data)) if transfer else {}
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-rise-tail-progress",
            mujoco=mj.__version__,
            control_dt_s=DT,
            frozen_until=LIFT.stop,
            threshold_n=THRESHOLD_N,
            shots=fit["shots"],
            history=history,
            selected=select(data, right_transfer=transfer),
            **paired,
            teacher_policy_sha256=teacher["policy_sha256"],
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            update_sha256=digest,
            metrics_sha256=write_array(output / "metrics.npy", data),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "tail", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    record(**vars(parser.parse_args()))
