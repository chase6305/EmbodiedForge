"""Recheck six-tip pickup on the same motor intervals at three MuJoCo rates.

The 2 ms screen defines a 150 ms start for each reset. Never move it when
computing fixed margins. A separate diagnostic maximizes the weakest force
across all three clocks on one common motor interval. Use training data only.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
import screen_g1_prepared as screen
from g1_lift_storage import verify_samples, write_array
from g1_pad_trials import load as load_supplement
from g1_prepared_support import WINDOW, load_prepared
from mine_g1_prepared import measurements

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FACTORS = (1, 2, 4)
SPAN = round(0.150 / DT)
STEPS = grip.LIFT.start - WINDOW.start
TRACE = np.dtype([("normal_n", "<f8"), ("tip", "u1")])


def trace(tips, factor):
    """Preserve the limiting tip at *every* physics tick, including zero load."""
    if (
        tips.ndim != 4
        or tips.shape[1:] != (STEPS * factor, len(SIDES), len(SUPPORT))
        or not np.isfinite(tips).all()
        or np.any(tips < 0)
    ):
        raise ValueError("Invalid native pickup forces")
    result = np.empty(tips.shape[:2], dtype=TRACE)
    flat = tips.reshape(*result.shape, -1)
    result["normal_n"] = flat.min(-1)
    result["tip"] = flat.argmin(-1)
    return result


def spans(logs, *, start_tick=None):
    """Compare a frozen reference, per-clock optima and a shared start."""
    batch = len(logs[1])
    levels, per_clock = [], {}
    for f in FACTORS:
        native = logs[f]
        if native.dtype != TRACE or native.shape != (batch, STEPS * f):
            raise ValueError("Missing native clock or pickup steps")
        weak = native["normal_n"]
        if not np.isfinite(weak).all() or np.any(weak < 0):
            raise ValueError("Invalid tip force")
        windows = np.lib.stride_tricks.sliding_window_view(weak, SPAN * f, axis=1)
        floors = windows.min(-1)
        best = floors.argmax(-1)
        if f == 1:
            if start_tick is None:
                start = best
            else:
                anchor = np.asarray(start_tick)
                if (
                    anchor.shape != (batch,)
                    or anchor.dtype.kind not in "iu"
                    or np.any(anchor < WINDOW.start)
                    or np.any(anchor > grip.LIFT.start - SPAN)
                ):
                    raise ValueError("Invalid 2 ms reference start")
                start = anchor.astype(int) - WINDOW.start
        idx = np.arange(batch)
        frozen = windows[idx, start * f]
        k = frozen.argmin(-1)
        at = start * f + k
        levels.append(floors[:, ::f])
        per_clock[f] = dict(
            best_start_ms=(WINDOW.start + best / f) * (DT * 1000),
            best_n=floors[idx, best],
            fixed_n=frozen[idx, k],
            fixed_at_ms=(WINDOW.start + at / f) * (DT * 1000),
            fixed_tip=native["tip"][idx, at],
            interrupted_ms=(frozen <= THRESHOLD_N).sum(-1) * (1000 * DT / f),
        )
    all_floors = np.minimum.reduce(levels)
    common = all_floors.argmax(-1)
    for f, grid in zip(FACTORS, levels, strict=True):
        per_clock[f]["common_n"] = grid[idx, common]
    return per_clock, dict(
        start_tick=start + WINDOW.start,
        fixed_n=all_floors[idx, start],
        common_tick=common + WINDOW.start,
        common_n=all_floors[idx, common],
    )


def report(logs, *, start_tick=None):
    by_clock, shared = spans(logs, start_tick=start_tick)
    combined = dict(shared)
    for f, row in by_clock.items():
        combined.update({f"{k}_{f}": v for k, v in row.items()})
    data = np.empty(
        len(shared["fixed_n"]), dtype=[(k, v.dtype) for k, v in combined.items()]
    )
    for k, v in combined.items():
        data[k] = v
    return data


def summarize(metrics):
    data = metrics.ravel()
    clocks = {}
    for f in FACTORS:
        diff = data[f"best_start_ms_{f}"] - data["start_tick"] * (DT * 1000)
        clocks[str(f)] = dict(
            dt_s=DT / f,
            changed_start=int(np.count_nonzero(diff)),
            max_shift_ms=float(abs(diff).max()),
            best_floor_n=float(data[f"best_n_{f}"].min()),
            fixed_floor_n=float(data[f"fixed_n_{f}"].min()),
            interrupted=int((data[f"interrupted_ms_{f}"] > 0).sum()),
            max_interruption_ms=float(data[f"interrupted_ms_{f}"].max()),
        )
    return dict(
        clocks=clocks,
        shots=len(data),
        fixed_interrupted=int((data["fixed_n"] <= THRESHOLD_N).sum()),
        common_interrupted=int((data["common_n"] <= THRESHOLD_N).sum()),
        common_floor_n=float(data["common_n"].min()),
        common_changed=int((data["start_tick"] != data["common_tick"]).sum()),
    )


def audit(
    source,
    trials,
    prepared,
    anchor,
    output,
    *,
    supplement=None,
    workers=1,
    reference=None,
):
    if workers < 1 or output.exists():
        raise ValueError("Use positive workers and a new output")
    rows, _, meta = cases.training(source, trials)
    digest = file_sha256(prepared / "run.json")
    (_, weights), fit = load_prepared(prepared, source, meta["lift_sha256"])
    if fit["pairs_sha256"] != meta["pairs_sha256"]:
        raise ValueError("Different support training pairs")
    identity = dict(
        update_sha256=digest,
        court_sha256=meta["court_sha256"],
        pairs_sha256=meta["pairs_sha256"],
    )
    if supplement is not None:
        rows, extra = load_supplement(source, meta, supplement)
        identity["supplement_sha256"] = extra["lift_data_sha256"]
        boundary = len(rows) - extra.get("boundary_profiles", 0)
    baseline = identity.copy()
    if reference is not None:
        # Changing pickup must not change which 150 ms we compare.
        (_, _), previous = load_prepared(reference, source, meta["lift_sha256"])
        if previous["pairs_sha256"] != meta["pairs_sha256"]:
            raise ValueError("Mismatched reference pickup training pairs")
        baseline["update_sha256"] = file_sha256(reference / "run.json")
    run, tag, ref, groups, _ = measurements(anchor, baseline, through_rise=True)
    if (
        run["kind"] != "g1-rise-screen"
        or run["factor"] != 1
        or "share_tick" not in ref.dtype.names
        or not groups
        or ("supplement_sha256" in run) != (supplement is not None)
    ):
        raise ValueError("Expected a 2 ms training screen with --tip-shares")
    screen.training_order(len(rows), profiles=[g["profile"] for g in groups])

    def replay(group):
        i = group["profile"]
        if supplement is not None:
            if group["kind"] != "supplement" or group["boundary"] != (i >= boundary):
                raise ValueError("Different training profile or boundary")
        elif group["kind"] != "paired":
            raise ValueError("Expected original training profiles")
        trial = cases.training_trial(rows, group)
        # Recompute the encoder window even at 2 ms.
        result = {}
        for f in FACTORS:
            captured = []
            screen.measure(
                source, trial, None, weights, factor=f, observe_tips=captured.append
            )
            (tips,) = captured
            result[f] = trace(tips, f)
        return result

    # Bound queued jobs and peak memory independently of the screen size.
    blocks = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(groups), 32):
            batch = list(pool.map(replay, groups[offset : offset + 32]))
            logs = {f: np.concatenate([r[f] for r in batch]) for f in FACTORS}
            original = ref[offset : offset + len(batch)]
            data = report(logs, start_tick=original["share_tick"].ravel())
            blocks.append(data)
            print("Matched", offset + len(batch), len(groups), flush=True)
    metrics = np.concatenate(blocks).reshape(ref.shape)
    np.testing.assert_array_equal(metrics["start_tick"], ref["share_tick"])
    if digest == baseline["update_sha256"]:
        np.testing.assert_array_equal(metrics["fixed_n_1"], ref["early_tip_floor_n"])
        np.testing.assert_array_equal(
            metrics["best_start_ms_1"], ref["share_tick"] * (DT * 1000)
        )
    verify_samples(trials / "pairs.npy", identity["pairs_sha256"])
    if supplement is not None:
        verify_samples(supplement / "lifts.npy", identity["supplement_sha256"])
    verify_samples(anchor / "run.json", tag)
    verify_samples(prepared / "run.json", digest)
    summary = summarize(metrics)
    output.mkdir(parents=True)
    write_json(
        output / "run.json",
        dict(
            kind="g1-grip-clock",
            population="training",
            mujoco=mj.__version__,
            dt_s=DT,
            steps=SPAN,
            threshold_n=THRESHOLD_N,
            tips=[f"{s}_{t}" for s in SIDES for t in SUPPORT],
            groups=groups,
            anchor_sha256=tag,
            reference_sha256=baseline["update_sha256"],
            metrics_sha256=write_array(output / "metrics.npy", metrics),
            **identity,
            **summary,
        ),
    )
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "trials", "prepared", "anchor", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--supplement", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--reference", type=Path, help="Previous prepared pickup used by the anchor"
    )
    audit(**vars(parser.parse_args()))
