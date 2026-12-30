"""Measure a frozen G1 bundle on whole pickup profiles.

This bench runs every ONNX decision afresh. Contact, effort and both
wrist meshes are measured on every internal step. The flight clearance
uses a swept free arc. Use actual arena replays to count made shots.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import g1_hold_followup as followup
import g1_hold_profiles as profiles
import g1_hold_replay as hr
import g1_palm_stress as palm
import g1_pickup_extremes as extremes
import g1_shell_loss as shell
import g1_wrist_trials as wrist
import numpy as np
from g1_lift_storage import bundle_identity as identity
from g1_lift_storage import check_readings, write_array

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json

GROUPS = (*profiles.SHARDS, *profiles.EXTRA, *extremes.KINDS)
MINIMA = (
    "six_n",
    "six_longest_ms",
    "pair_n",
    "guard_mm",
    "shell_mm",
    "arm_mm",
    "foot_n",
    "swept_mm",
)
MAXIMA = (
    "demand",
    "speed",
    "guard_n",
    "peak_tip_n",
    "peak_digit_n",
    "pair_missing_ms",
    "pair_gap_mm",
    "error_mm",
)
MEANS = (
    "six_longest_ms",
    "right_single_ms",
    "left_single_ms",
    "pair_n",
    "pair_speed_mm_s",
    "pair_travel_mm",
    "error_mm",
)


def select(split, groups=None, limit=None):
    if split not in profiles.SPLITS:
        raise ValueError("Unknown profile split")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("Profile limit must be positive")
    valid = GROUPS + (() if split == "validation" else wrist.FOCUSED)
    names = valid if groups is None else tuple(groups)
    if (
        not names
        or len(names) != len(set(names))
        or not set(names) <= set(valid + followup.KINDS + palm.KINDS)
    ):
        raise ValueError("Expected different groups available in this split")
    cases = {}
    for k in names:
        if k in palm.KINDS:
            ids = palm.RANGES[split]
        elif k in followup.KINDS:
            ids = followup.indices(k, split)
        elif k in wrist.FOCUSED:
            ids = wrist.profiles(k, development=split == "development")
        elif k in extremes.KINDS:
            ids = extremes.RANGES[split]
        else:
            ids = chain.from_iterable(profiles.groups(k, split))
        cases[k] = list(ids)[:limit]
    return cases


def draw(kind, index, split):
    if kind in palm.KINDS:
        return palm.draw(kind, index, split=split)
    if kind in wrist.FOCUSED:
        if split not in ("train", "development"):
            raise ValueError("Focused wrist draws lack a validation split")
        return wrist.reset(kind, index, development=split == "development")
    if kind in followup.KINDS:
        return followup.draw(kind, index, split=split)
    generator = extremes if kind in extremes.KINDS else profiles
    return generator.draw(kind, index, split=split)


def summary(scores):
    if not scores.size or not all(
        np.isfinite(scores[k]).all() for k in scores.dtype.names
    ):
        raise ValueError("Expected a nonempty set of finite hold scores")
    flags = failures(scores)
    counts = {k: int(mask.sum()) for k, mask in flags.items()}
    release = tuple(
        key
        for key in (
            "guide_recontacts",
            "guide_return_peak_n",
            "last_guide_tick",
            "guide_little_only_ms",
            "peak_guide_little_n",
        )
        if key in scores.dtype.names
    )
    return dict(
        shots=scores.size,
        failures=counts,
        any_failure=int(np.logical_or.reduce(list(flags.values())).sum()),
        minima={k: float(scores[k].min()) for k in MINIMA},
        maxima={k: float(scores[k].max()) for k in MAXIMA + release},
        means={k: float(scores[k].mean()) for k in MEANS},
    )


def failures(scores):
    """Keep every simultaneous rejection for a trial."""
    flags = dict(
        weak_six=scores["six_n"] <= THRESHOLD_N,
        weak_pair=scores["pair_n"] <= THRESHOLD_N,
        guard_load=scores["guard_n"] > 1.0e-6,
        guard_touch=scores["guard_mm"] <= 0.0,
        shell_touch=scores["shell_mm"] <= 0.0,
        arm_touch=scores["arm_mm"] <= 0.0,
        foot_off=scores["foot_n"] <= 0.0,
        saturation=scores["demand"] >= 1.0,
        speed=scores["speed"] >= 1.0,
        free_arc_risk=scores["swept_mm"] <= 0.0,
    )
    # Earlier archives did not record the handoff. Preserve their original
    # rejection set without imputing an unmeasured zero on those shots.
    if "guide_recontacts" in scores.dtype.names:
        flags["guide_recontact"] = scores["guide_recontacts"] > 0
    return flags


def replay_group(pool, actor, source, meshes, split, kind, ids, substeps):
    def collect(index):
        trial = draw(kind, index, split)
        rep = hr.simulate(source, actor, trial, substeps=substeps)
        scores = hr.scores(rep, meshes=meshes)
        check_readings(rep.launch)
        out = np.empty(
            len(scores), dtype=[("score", scores.dtype), ("launch", rep.launch.dtype)]
        )
        out["score"] = scores
        out["launch"] = rep.launch
        return out

    data = None
    for i, item in enumerate(pool.map(collect, ids)):
        if i == 0:
            data = np.empty((len(ids), *item.shape), dtype=item.dtype)
        if item.dtype != data.dtype or item.shape != data.shape[1:]:
            raise ValueError("Inconsistent trial response")
        data[i] = item
        if i % 64 == 0:
            print(kind, i, len(ids), flush=True)
    return data


def evaluate(
    bundle,
    output,
    *,
    workers=1,
    split="development",
    substeps=1,
    groups=None,
    limit=None,
    g1=None,
    keep_launch=False,
):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected positive worker count")
    if type(substeps) is not int or substeps not in (1, 2, 4):
        raise ValueError("Expected one, two or four substeps")
    cases = select(split, groups, limit)
    files = identity(bundle)
    actor = Deployment(bundle)
    meshes = shell.visible(g1)
    config = dict(
        kind="g1-continuous-hold-evaluation",
        split=split,
        limit=limit,
        policy=files["policy.onnx"],
        files=files,
        groups=cases,
        mesh_sha256=shell.identity(meshes),
        substeps=substeps,
        dt=DT / substeps,
        threshold_n=THRESHOLD_N,
        keep_launch=keep_launch,
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", config)
    details = {}
    scores = []
    hashes = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for kind, ids in cases.items():
            data = replay_group(
                pool, actor, bundle / "court.xml", meshes, split, kind, ids, substeps
            )
            result = data["score"].copy()
            hashes[kind] = write_array(
                output / f"{kind}.npy", data if keep_launch else result
            )
            del data
            details[kind] = summary(result)
            scores.append(result.ravel())
            print(kind, result.size, details[kind]["failures"], flush=True)
    if files != identity(bundle):
        raise ValueError("Bundle changed during evaluation")
    report = dict(
        **config, sha256=hashes, details=details, total=summary(np.concatenate(scores))
    )
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=profiles.SPLITS, default="development")
    parser.add_argument(
        "--groups",
        choices=(*GROUPS, *wrist.FOCUSED, *followup.KINDS, *palm.KINDS),
        nargs="+",
    )
    parser.add_argument("--substeps", choices=(1, 2, 4), type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--keep-launch", action="store_true")
    args = parser.parse_args()
    print(evaluate(**vars(args))["total"])
