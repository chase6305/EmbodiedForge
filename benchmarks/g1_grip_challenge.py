"""Compare G1 pickups outside the profiles used to fit their support pulses.

This is a development check. Its extremes come from the anchor's training
screens and are never reported as independent arena trials. Exclude a whole
profile across slots, motor lags, nominal variants and solver clocks.
"""

import json

import numpy as np
from g1_lift_storage import verify_samples
from mine_g1_prepared import measurements, merge

from embodiedforge.runtime.hashing import file_sha256

EXTREMES = (
    ("min_guard_mm", 1),
    ("early_tip_floor_n", 1),
    ("peak_demand", -1),
    ("peak_tip_n", -1),
)


def profile(case):
    return case["kind"], case["profile"]


def reserved(folder, identity):
    """Recover every excluded profile without consulting its replay scores."""
    path = folder / "run.json"
    digest = file_sha256(path)
    run = json.loads(path.read_bytes())
    challenge = run.get("challenge", {})
    groups = []
    used = set()
    for screen in challenge.get("screens", []):
        for pick in screen["selected"]:
            case = pick["case"]
            key = profile(case)
            if (
                key in used
                or key[0] not in ("paired", "supplement")
                or len(case["slots"]) != 1
                or not 0 <= case["slots"][0] < 28
            ):
                raise ValueError("Expected a unique challenge reset per profile")
            used.add(key)
            groups.extend(dict(case, substeps=factor) for factor in (1, 2, 4))
    if (
        run.get("kind") != "g1-grip-challenge"
        or run.get("development") is not True
        or run.get("population") != "training"
        or any(run.get(k) != identity[k] for k in ("pairs_sha256", "court_sha256"))
        or not used
        or len(used) != challenge.get("profiles")
        or len(groups) != run.get("shots")
        or groups != run.get("cases")
        or digest != file_sha256(path)
    ):
        raise ValueError("Need a matching grip challenge with all three clocks")
    return used, digest


def choose(values, groups, used, *, keep):
    """Keep one reset per profile, then repeat that reset on all clocks."""
    if keep < 1 or values.ndim != 2 or len(groups) != len(values):
        raise ValueError("Expected a positive budget and one row per profile")
    found = []
    for name, sign in EXTREMES:
        if not np.isfinite(values[name]).all():
            raise ValueError("Nonfinite grip screen")
        # A single row has one shared profile and possibly many noisy trials.
        score = sign * values[name]
        count = 0
        for i in np.argsort(score.min(1), kind="stable"):
            key = profile(groups[i])
            if key in used:
                continue
            slot = int(score[i].argmin())
            used.add(key)
            item = dict(groups[i], slots=[slot])
            found.append(
                dict(case=item, metric=name, value=float(values[name][i, slot]))
            )
            count += 1
            if count == keep:
                break
        if count != keep:
            raise ValueError(f"Not enough new profiles to rank {name}")
    return found


def collect(screens, fits, identity, *, keep):
    """Bind selection and exclusions to the exact data used in each fit."""
    used, excluded = set(), []
    for path, digest in fits.items():
        verify_samples(path, digest)
        if digest in excluded:
            continue
        run = json.loads(path.read_bytes())
        training = run.get("tail", run)
        if (
            run["kind"]
            not in ("g1-early-support", "g1-rise-experiment", "g1-prepared-support")
            or run["pairs_sha256"] != identity["pairs_sha256"]
            or run["court_sha256"] != identity["court_sha256"]
            or not training.get("cases")
            or training["shots"] != sum(len(c["slots"]) for c in training["cases"])
        ):
            raise ValueError("Expected support or rise fits on the same training data")
        used.update(
            profile(c)
            for c in training["cases"]
            if c["kind"] in ("paired", "supplement")
        )
        excluded.append(digest)
    seen = len(used)
    sources = []
    groups = []
    for folder in screens:
        run, sha, data, labels, early = measurements(folder, identity)
        if not early or any(s["sha256"] == sha for s in sources):
            raise ValueError("Expected distinct early screens from the anchor")
        selected = choose(data, labels, used, keep=keep)
        for row in selected:
            groups.extend(dict(row["case"], substeps=factor) for factor in (1, 2, 4))
        sources.append(dict(sha256=sha, shots=run["shots"], selected=selected))
    if not groups or merge(groups) != groups:
        raise ValueError("Expected distinct challenge cases")
    return groups, dict(
        keep_per_metric=keep,
        excluded_fit_sha256=excluded,
        excluded_profiles=seen,
        profiles=len(used) - seen,
        screens=sources,
    )
