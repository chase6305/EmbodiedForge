"""Collect weak G1 pickups from verified training screens and corner audits.

Give the optimizer one copy of each reset on each integration clock. Keep
all earlier training cases and every failed sample. Additional near misses
come from each population separately so large banks cannot hide small ones.
Use the resulting selection.json with fit_g1_early_support.py --selection.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_rise import LABELS, summary
from g1_lift_storage import verify_samples
from g1_prepared_support import KIND, WINDOW
from g1_support_cases import CORNERS, RADII, STRESS_LAG
from g1_tip_sharing import DOMINANT
from screen_g1_prepared import SHARE_FIELDS, record_type, summarize

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import RISE, THRESHOLD_N
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def merge(*batches):
    """Preserve case order, including the basis of the first gradient check."""
    seen = defaultdict(dict)
    for batch in batches:
        for case in batch:
            key = {k: v for k, v in case.items() if k != "slots"}
            slots = seen[json.dumps(key, sort_keys=True)]
            for slot in case["slots"]:
                slots[slot] = None
    return [dict(json.loads(key), slots=list(slots)) for key, slots in seen.items()]


def worst(values, groups, *, keep, early, repeat_failures=False):
    """Select failures first, then distinct extremes per measurement."""
    if keep < 0 or values.ndim != 2 or values.shape[0] != len(groups):
        raise ValueError("Inconsistent pickup batch or candidate budget")
    force = "early_tip_floor_n" if early else "best_150ms_floor_n"
    peak = "peak_tip_n" if early else "peak_digit_n"
    outside = (
        (values[force] <= THRESHOLD_N)
        | (values["peak_demand"] >= 1.0)
        | (values["peak_guard_n"] > 1e-6)
        | (values["min_guard_mm"] <= 0)
    )
    if not np.isfinite(values["peak_guard_n"]).all():
        raise ValueError("Nonfinite support extremes")
    extra = ()
    if "min_shell_mm" in values.dtype.names:
        outside |= values["min_shell_mm"] < 0
        extra = (("min_shell_mm", 1, keep // 2),)
    if "share_tick" in values.dtype.names:
        extra += tuple(
            (f"{side}_{key}", -1, keep // 3) for side in SIDES for key in SHARE_FIELDS
        )
    chosen = outside.ravel().copy()
    for key, sign, quota in (
        (force, 1, keep),
        ("peak_demand", -1, keep),
        ("min_guard_mm", 1, keep // 2),
        (peak, -1, keep // 4),
        *extra,
    ):
        if not np.isfinite(values[key]).all():
            raise ValueError("Nonfinite support extremes")
        order = np.argsort(sign * values[key], axis=None, kind="stable")
        chosen[order[:quota]] = True
    selected = [
        dict(group, slots=np.flatnonzero(mask).tolist())
        for group, mask in zip(groups, chosen.reshape(values.shape), strict=True)
        if mask.any()
    ]
    if repeat_failures:
        # Changing integration step can also move the weak contact to a
        # different digit. Remeasure all three, even for a single failure.
        repeated = [
            dict(group, slots=np.flatnonzero(mask).tolist(), substeps=factor)
            for group, mask in zip(groups, outside, strict=True)
            if mask.any()
            for factor in (1, 2, 4)
        ]
        selected = merge(selected, repeated)
    return selected, int(outside.sum())


def read(path):
    return json.loads((path / "run.json").read_bytes())


def measurements(folder, identity, *, through_rise=False):
    """Load a verified training population and preserve its profile order."""
    digest = file_sha256(folder / "run.json")
    run = read(folder)
    factor = run.get("factor", 1)
    if (
        any(run.get(k) != value for k, value in identity.items())
        or run["mujoco"] != mj.__version__
        or run["threshold_n"] != THRESHOLD_N
        or type(factor) is not int
        or factor not in (1, 2, 4)
        or run["dt_s"] != DT / factor
        or run.get("control_dt_s", DT) != DT
    ):
        raise ValueError("Different support experiment or integration clock")
    path = folder / "metrics.npy"
    verify_samples(path, run["metrics_sha256"])
    data = np.load(path, allow_pickle=False)
    groups = run["groups"]
    screen_kind = "g1-rise-screen" if through_rise else "g1-early-screen"
    if run["kind"] == screen_kind:
        early = not through_rise
        shares = "share_tick" in data.dtype.names
        if shares or "dominant_fraction" in run or "tip_shares" in run:
            if (
                not shares
                or run.get("dominant_fraction") != DOMINANT
                or np.any(data["share_tick"] < WINDOW.start)
                or np.any(
                    (data["share_tick"] + 75) * factor + data["share_substep"]
                    > grip.LIFT.start * factor
                )
                or np.any(
                    (data["share_substep"] < 0) | (data["share_substep"] >= factor)
                )
                or any(
                    not np.isfinite(data[f"{s}_{key}"]).all()
                    or np.any(data[f"{s}_{key}"] < 0)
                    or np.any(data[f"{s}_{key}"] > (150 if key.endswith("_ms") else 1))
                    for s in SIDES
                    for key in SHARE_FIELDS
                )
            ):
                raise ValueError("Invalid pickup load distribution")
        meshes = None
        if "min_shell_mm" in data.dtype.names or "shell_sha256" in run:
            from g1_shell_loss import identity as mesh_identity
            from g1_shell_loss import library

            meshes = library()
            if (
                run.get("shell_sha256") != mesh_identity(meshes)
                or run.get("shell_sides") != [w.side for w in meshes]
                or not np.isfinite(data["min_shell_mm"]).all()
                or not np.array_equal(
                    data["min_shell_mm"] < 0, data["shell_overlaps"] > 0
                )
                or (
                    through_rise
                    and not np.all(data["min_shell_mm"] <= data["tail_min_shell_mm"])
                )
            ):
                raise ValueError(
                    "Different visible wrist meshes or invalid overlap data"
                )
        if (
            run["population"] != "training"
            or (
                "requested_profiles" in run
                and (
                    run["requested_profiles"] != [g["profile"] for g in groups]
                    or len(set(run["requested_profiles"])) != len(groups)
                )
            )
            or data.dtype != record_type(through_rise, meshes, tip_shares=shares)
            or run["first_tick"] != WINDOW.start
            or run["stop_tick"] != (RISE.stop if through_rise else grip.LIFT.start)
            or ("tail_peak_demand" in data.dtype.names) != through_rise
            or data.shape != (len(groups), 28)
            or any(
                g["kind"] not in ("paired", "supplement") or g["substeps"] != factor
                for g in groups
            )
            or any(run[k] != v for k, v in summarize(data).items())
        ):
            raise ValueError("Need a matching training screen")
    elif run["kind"] == "g1-prepared-audit":
        early = False
        if (
            run["population"] != "corners"
            or run["development"] is not True
            or run["labels"] != list(LABELS)
            or data.shape != (len(groups), len(LABELS), len(STRESS_LAG))
            or summary(data[:, 1]) != run["current"]
        ):
            raise ValueError("Need a matching corner audit")
        data = data[:, 1]
        if any(not 0 <= i < len(CORNERS) or r not in RADII for i, r in groups):
            raise ValueError("Invalid corner profile")
        groups = [
            dict(kind="corner", profile=i, radius_mm=r, substeps=factor)
            for i, r in groups
        ]
    else:
        raise ValueError("Expected training screens or support corner audits")
    if (
        data.size != run["shots"]
        or not data.size
        or digest != file_sha256(folder / "run.json")
    ):
        raise ValueError("Incomplete or changed development evaluation")
    return run, digest, data, groups, early


def candidates(folder, identity, keep, *, repeat_failures=False):
    run, digest, data, groups, early = measurements(folder, identity)
    factor = run.get("factor", 1)
    selected, failures = worst(
        data, groups, keep=keep, early=early, repeat_failures=repeat_failures
    )
    return selected, dict(
        kind=run["kind"],
        factor=factor,
        run_sha256=digest,
        shots=data.size,
        failed=failures,
        selected=sum(len(c["slots"]) for c in selected),
    )


def mine(study, output, reports, *, keep=24, repeat_failures=False):
    fit = read(study / "updates")
    initial = read(study / "support")
    if (
        fit["kind"] != KIND
        or fit["support_run_sha256"] != file_sha256(study / "support/run.json")
        or initial["pairs_sha256"] != fit["pairs_sha256"]
        or initial["kind"] != "g1-early-support"
        or not reports
    ):
        raise ValueError("Expected the original support training study and its reports")
    identity = dict(
        update_sha256=file_sha256(study / "updates/run.json"),
        court_sha256=fit["court_sha256"],
        pairs_sha256=fit["pairs_sha256"],
    )
    batches, sources = [], []
    for path in reports:
        cases, info = candidates(path, identity, keep, repeat_failures=repeat_failures)
        batches.append(cases)
        sources.append(info)
    selection = merge(initial["cases"], *batches)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", selection)
    write_json(
        output / "run.json",
        dict(
            kind="g1-early-cases",
            population="training",
            keep=keep,
            repeat_failures=repeat_failures,
            **identity,
            sources=sources,
            previous_shots=initial["shots"],
            profiles=len(selection),
            shots=sum(len(case["slots"]) for case in selection),
            selection_sha256=file_sha256(output / "selection.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument(
        "--keep",
        type=int,
        default=24,
        help="Extremes per bank in addition to failed shots",
    )
    parser.add_argument(
        "--repeat-failures",
        action="store_true",
        help="Include each failed reset at 2, 1 and 0.5 ms",
    )
    mine(**vars(parser.parse_args()))
