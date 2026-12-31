"""Repeat weak support and high motor demand on all three integration clocks.

Only accept the previous late fit's own training screens or development
corners. Keep its original cases so an improvement on the weakest hand
does not replace the torque, sliding and single-digit training objectives.
With --pickup, retain the cases, then remeasure using the new pickup and its
own three development corner banks. --reserve excludes full profiles from a
separate comparison before ranking extremes. Use selection.json with
fit_g1_rise_tail.py --selection --steady-transfer.
"""

import argparse
from pathlib import Path

import numpy as np
from g1_grip_challenge import profile, reserved
from g1_lift_storage import verify_samples
from g1_prepared_support import KIND
from mine_g1_prepared import measurements, merge, read

from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

MIN_HAND_N = 1.5


def select(data, groups, keep):
    """Recheck weak hands in other clocks. Keep near misses on their own."""
    if keep < 0 or data.ndim != 2 or len(groups) != len(data):
        raise ValueError("Invalid handoff sample budget or profile order")
    weak = data["min_hand_n"] < MIN_HAND_N
    limit = data["tail_peak_demand"] >= 1
    critical = weak | limit
    shell = ()
    if "tail_min_shell_mm" in data.dtype.names:
        critical |= data["tail_min_shell_mm"] < 0
        shell = (("tail_min_shell_mm", 1, keep // 2),)
    include = critical.ravel().copy()
    for name, sign, count in (
        ("min_hand_n", 1, keep),
        ("tail_peak_demand", -1, keep),
        ("right_single_ms", -1, keep // 2),
        ("right_single_impulse_mns", -1, keep // 2),
        ("both_single_ms", -1, keep // 3),
        ("left_single_ms", -1, keep // 3),
        *shell,
    ):
        if not np.isfinite(data[name]).all():
            raise ValueError("Nonfinite handoff measurement")
        order = np.argsort(sign * data[name], axis=None, kind="stable")
        include[order[:count]] = True
    local = [
        dict(group, slots=np.flatnonzero(row).tolist())
        for group, row in zip(groups, include.reshape(data.shape), strict=True)
        if row.any()
    ]
    repeated = [
        dict(group, substeps=f, slots=np.flatnonzero(row).tolist())
        for group, row in zip(groups, critical, strict=True)
        if row.any()
        for f in (1, 2, 4)
    ]
    return merge(local, repeated), int(weak.sum()), int(limit.sum())


def pickup_cases(study, old, count):
    """Change the early command only, keeping the teacher and physics fixed."""
    from fit_g1_rise_tail import schedule

    folder = study / "updates"
    digest = file_sha256(folder / "run.json")
    updated = read(folder)
    keys = (
        "pairs_sha256",
        "court_sha256",
        "mujoco",
        "teacher_policy_sha256",
        "before_sha256",
        "rise_run_sha256",
        "support_timing",
        "timing",
    )
    if (
        updated.get("kind") != KIND
        or updated.get("deployment") is not False
        or "tail" in updated
        or any(updated.get(k) != old[k] for k in keys)
        or updated.get("support_run_sha256") != file_sha256(study / "support/run.json")
    ):
        raise ValueError("Need a new pickup with the same teacher and initial rise")
    verify_samples(folder / "lift.npz", updated["lift_sha256"])
    identity = dict(
        update_sha256=digest,
        court_sha256=old["court_sha256"],
        pairs_sha256=old["pairs_sha256"],
    )
    selected, checks = schedule(study, identity, count)
    verify_samples(folder / "run.json", digest)
    return identity, selected, checks


def collect(
    tail,
    output,
    reports,
    *,
    keep=12,
    pickup=None,
    reserve=None,
    schedule_keep=34,
    corner_keep=None,
):
    digest = file_sha256(tail / "run.json")
    fit = read(tail)
    record = fit.get("tail", {})
    prior = record.get("cases", [])
    if (
        fit["kind"] != KIND
        or record.get("frozen_until") != LIFT.stop
        or not prior
        or not reports
        or merge(prior) != prior
        or record.get("shots") != sum(len(c["slots"]) for c in prior)
    ):
        raise ValueError("Expected a fitted late motion and its development trials")
    verify_samples(tail / "corrections.npy", record["corrections_sha256"])
    verify_samples(tail / "lift.npz", fit["lift_sha256"])
    identity = dict(
        update_sha256=digest,
        court_sha256=fit["court_sha256"],
        pairs_sha256=fit["pairs_sha256"],
    )
    sources, selections, details = [], [], {}
    prior_id = identity
    if pickup is not None:
        identity, extra, checks = pickup_cases(pickup, fit, schedule_keep)
        selections.append(extra)
        details.update(
            prior_update_sha256=digest, schedule_keep=schedule_keep, schedule=checks
        )
    blocked = set()
    if reserve is not None:
        blocked, tag = reserved(reserve, identity)
        details.update(reserve_sha256=tag, reserved_profiles=len(blocked))
        # Never claim that an old observation became unseen by deleting it.
        original = prior + (read(pickup / "support")["cases"] if pickup else [])
        if any(profile(c) in blocked for c in original):
            raise ValueError("Reserved profiles already influenced the input fit")
        selections = [
            [c for c in batch if profile(c) not in blocked] for batch in selections
        ]
    identities = {obj["update_sha256"]: obj for obj in (prior_id, identity)}
    for folder in reports:
        tag = read(folder).get("update_sha256")
        if tag not in identities:
            raise ValueError("Expected a report from this pickup or the prior late fit")
        run, sha, data, groups, _ = measurements(
            folder, identities[tag], through_rise=True
        )
        if any(s["sha256"] == sha for s in sources):
            raise ValueError("Duplicate rise report")
        count = (
            corner_keep
            if run["population"] == "corners" and corner_keep is not None
            else keep
        )
        size = data.size
        if blocked:
            valid = np.array([profile(g) not in blocked for g in groups])
            groups = [g for g in groups if profile(g) not in blocked]
            data = data[valid]
        batch, weak, limit = select(data, groups, count)
        selections.append(batch)
        sources.append(
            dict(
                kind=run["kind"],
                sha256=sha,
                substeps=run["factor"],
                shots=int(size),
                **(
                    dict(
                        update_sha256=tag,
                        eligible_shots=int(data.size),
                        keep=count,
                    )
                    if pickup or reserve or corner_keep is not None
                    else {}
                ),
                weak_hands=weak,
                tail_saturations=limit,
                **(
                    dict(
                        tail_shell_overlap_shots=int(
                            (data["tail_min_shell_mm"] < 0).sum()
                        )
                    )
                    if "tail_min_shell_mm" in data.dtype.names
                    else {}
                ),
            )
        )
    verify_samples(tail / "run.json", digest)
    cases = merge(prior, *selections)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", cases)
    write_json(
        output / "run.json",
        dict(
            kind="g1-late-transfer-cases",
            population="training",
            keep=keep,
            minimum_hand_n=MIN_HAND_N,
            **identity,
            **details,
            sources=sources,
            previous_shots=record["shots"],
            profiles=len(cases),
            shots=sum(len(c["slots"]) for c in cases),
            selection_sha256=file_sha256(output / "selection.json"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tail", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--keep", type=int, default=12)
    parser.add_argument(
        "--pickup", type=Path, help="New pickup study with three corner audits"
    )
    parser.add_argument("--schedule-keep", type=int, default=34)
    parser.add_argument("--corner-keep", type=int)
    parser.add_argument(
        "--reserve", type=Path, help="Exclude all profiles of this grip challenge"
    )
    collect(**vars(parser.parse_args()))
