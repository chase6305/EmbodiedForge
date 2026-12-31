"""Reconstruct and verify paired, simulated G1 contact studies.

A profile comprises 28 resets, evaluated at both integration resolutions.
Keep both resolutions together when drawing profiles. A fixed-delay study
changes only the motor queue, preserving the targets and encoder noise.
"""

import argparse
from pathlib import Path

import compare_g1_grip_latency as latency
import evaluate_g1_hold as hold
import g1_fine_grip_cases as cases
import g1_fine_slip as slip
import numpy as np
from fit_g1_fine_contact import read
from g1_lift_storage import bundle_identity, verify_samples

from embodiedforge.runtime.hashing import file_sha256

PLAN_SHA256 = "c45ed43327290711569df0fdd97f838446618818d4b8f90dd690ed83bb6a6cbc"
TRAIN = (
    ("recessed", 112),
    ("delayed", 128),
    ("undersize", 80),
    ("oversize", 32),
    ("upper", 32),
    ("elevated", 48),
    ("lower", 48),
    ("high", 48),
    ("diagonal", 64),
    ("raised", 16),
    ("pressure", 64),
)
STUDIES = ("complete", "extra", "train", "development", "new", "sealed", "paired")


def draw(previous, split, seed, counts, tag):
    blocked = {(k[3], k[4]) for k in previous}
    gen = np.random.default_rng(seed)
    result = []
    for kind, count in counts:
        ids = [j for j in hold.select(split, [kind])[kind] if (kind, j) not in blocked]
        for idx in sorted(map(int, gen.choice(ids, count, replace=False))):
            for factor in cases.CLOCKS:
                result.append((tag, len(result), split, kind, idx, factor))
    return result


def groups(parent_keys):
    """Exclude all profiles used by the earlier wrist and queue studies."""
    prior = cases.sample([], validation=True) + latency.fresh() + latency.reserve()
    train = draw(parent_keys, "train", 2026123007, TRAIN, "bridge")
    dev = draw(
        parent_keys,
        "development",
        2026123008,
        [(k, c // 2) for k, c in cases.VALIDATION],
        "extra",
    )
    new = draw(prior, "validation", 2026123011, cases.VALIDATION, "new")
    sealed = draw(prior + new, "validation", 2026123013, cases.VALIDATION, "sealed")
    data = dict(train=train, development=dev, new=new, sealed=sealed)
    used = {(k[3], k[4]) for k in prior + parent_keys}
    for keys in data.values():
        ids = {(k[3], k[4]) for k in keys}
        if used & ids or len(ids) * len(cases.CLOCKS) != len(keys):
            raise ValueError("Overlapping fine contact profiles")
        used.update(ids)
    return data


def schedule(finger, plan, study):
    if file_sha256(plan) != PLAN_SHA256 or study not in STUDIES:
        raise ValueError("Wrong plan or contact study")
    meta = read(plan)
    if meta["teacher"] != [
        file_sha256(finger / name / "frozen.json") for name in ("clearance", "margin")
    ]:
        raise ValueError("Changed baseline controllers")
    old = read(finger / "clearance/pressure/development/run.json")
    if old["source"] != read(finger / "clearance/frozen.json")["deploy"]:
        raise ValueError("Unrecognized development schedule")
    parent = [tuple(k) for k in old["cases"]]
    g = groups(parent)
    if {name: [tuple(k) for k in keys] for name, keys in meta["profiles"].items()} != g:
        raise ValueError("Different training or held-out profiles")
    if study == "extra":
        return g["train"] + g["development"]
    if study == "complete":
        return g["train"] + parent + g["development"]
    if study == "paired":
        return g["new"] + g["sealed"]
    return g[study]


def check_motion(metrics, scores):
    """Reject wrong clocks and slip data inconsistent with the saved forces."""
    if metrics.shape != scores.shape or metrics.dtype != np.dtype(
        [(k, "<f8") for k in slip.METRICS]
    ):
        raise ValueError("Invalid slip measurement layout")
    for k in metrics.dtype.names:
        if not np.isfinite(metrics[k]).all() or (metrics[k] < 0).any():
            raise ValueError(f"Invalid motion metric {k}")
    longer = np.maximum(metrics["index_mm"], metrics["middle_mm"])
    if (
        np.any(metrics["share"] > 0.5 + 1e-12)
        or np.any(metrics["through_release_mm"] + 1e-10 < longer)
        or np.any(metrics["pair_peak_n"] > scores["peak_tip_n"] + 1e-10)
        or np.any(metrics["pair_loaded_ms"] > 240)
    ):
        raise ValueError("Inconsistent pair motion")
    for a, b in (
        (longer, scores["pair_travel_mm"]),
        (metrics["speed_mm_s"], scores["pair_speed_mm_s"]),
        (240.0 - metrics["pair_loaded_ms"], scores["pair_missing_ms"]),
    ):
        if not np.allclose(a, b, atol=1e-10, rtol=0.0):
            raise ValueError("Inconsistent slip and grip measurements")


def verify(folder, keys, identity, fixed_ticks):
    """Recheck the frozen summaries, individual reset queues and motion arrays."""
    scores = cases.load(
        folder, keys, identity, with_launch=False, fixed_ticks=fixed_ticks
    )
    if fixed_ticks is None:
        for i, key in enumerate(keys):
            if not np.array_equal(scores[i]["queue"], cases.trial(key).delay):
                raise ValueError("Changed queue in the original-delay study")
    verify_samples(folder / "slip.npy", read(folder / "run.json")["slip"])
    motion = np.load(folder / "slip.npy", mmap_mode="r", allow_pickle=False)
    check_motion(motion, scores)
    return scores, motion


def run(
    finger,
    model,
    output,
    *,
    plan,
    study,
    workers=1,
    fixed_ticks=None,
    save_launch=False,
):
    keys = schedule(finger, plan, study)
    frozen = model / "frozen.json"
    digest = file_sha256(frozen)
    identity = read(frozen)["deploy"]
    if identity != bundle_identity(model / "deploy"):
        raise ValueError("Unrecognized controller")
    if (
        identity["court.xml"]
        != read(finger / "clearance/frozen.json")["deploy"]["court.xml"]
    ):
        raise ValueError("Different hand or arena")
    print("begin", study, len(keys), digest, flush=True)
    summary = cases.scan(
        model / "deploy",
        output,
        keys,
        workers,
        save_launch=save_launch,
        save_slip=True,
        fixed_ticks=fixed_ticks,
    )
    verify(output, keys, identity, fixed_ticks)
    if file_sha256(frozen) != digest or file_sha256(plan) != PLAN_SHA256:
        raise ValueError("Source changed during a scan")
    print(summary["summary"]["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("finger", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--study", choices=STUDIES, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--fixed-ticks", choices=(3,), type=int)
    p.add_argument("--save-launch", action="store_true")
    run(**vars(p.parse_args()))
