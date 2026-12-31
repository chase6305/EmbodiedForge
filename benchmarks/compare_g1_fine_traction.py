"""Compare fixed-hand G1 releases on the same resets, targets and motor delays.

Count simultaneous rejection flags and the union separately. Keep both
integration clocks under each reset profile. All distances in this study
are launch or contact diagnostics. Scoring requires a court rollout.
"""

import argparse
from pathlib import Path

import evaluate_g1_fine_traction as study
import evaluate_g1_hold as hold
import numpy as np
from fit_g1_fine_contact import read
from g1_lift_storage import bundle_identity

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

MOTION = (
    "lift_mm",
    "release_mm",
    "after_push_mm",
    "through_release_mm",
    "pair_loaded_ms",
    "share",
    "pair_peak_n",
)
SCORES = (
    "pair_travel_mm",
    "pair_speed_mm_s",
    "error_mm",
    "peak_tip_n",
    "six_n",
    "pair_n",
    "shell_mm",
    "swept_mm",
    "demand",
)


def distribution(value):
    low, median, high = np.percentile(value, [5, 50, 95])
    return dict(
        mean=float(value.mean()),
        minimum=float(value.min()),
        p05=float(low),
        median=float(median),
        p95=float(high),
        maximum=float(value.max()),
    )


def change(x, y):
    return dict(
        before=distribution(x),
        after=distribution(y),
        delta=distribution(y - x),
        lower=int(np.sum(y < x)),
        unchanged=int(np.sum(x == y)),
        higher=int(np.sum(y > x)),
    )


def counts(old, new):
    return dict(
        before=int(old.sum()),
        after=int(new.sum()),
        both=int((old & new).sum()),
        resolved=int((old & ~new).sum()),
        added=int((~old & new).sum()),
    )


def flags(x):
    checks = hold.failures(x)
    checks["any"] = np.logical_or.reduce(list(checks.values()))
    return checks


def profile_indices(keys):
    """Keep the older, individually seeded substep trials as separate profiles."""
    indices = {}
    for i, key in enumerate(keys):
        indices.setdefault(tuple(key[2:5]), []).append(i)
    clocks = tuple(sorted(set(k[-1] for k in keys)))
    if not keys or not set(clocks) <= set(study.cases.CLOCKS):
        raise ValueError("Unknown contact clocks")
    for idx in indices.values():
        k = keys[idx[0]]
        # The original training schedule uses a different seed on each
        # substep clock. Never pair two adjacent but different resets.
        if (
            len(idx) == 1
            and k[0] == "additional"
            and k[2] in ("train", "development")
            and k[3] == "substep"
        ):
            continue
        if tuple(sorted(keys[i][-1] for i in idx)) != clocks:
            raise ValueError("Unpaired or duplicated contact clocks")
    return indices


def group(keys, left, right):
    x, u = left
    y, v = right
    if (
        x.shape != y.shape
        or x.ndim != 2
        or x.shape[0] != len(keys)
        or x.dtype != y.dtype
        or not np.array_equal(x["queue"], y["queue"])
    ):
        raise ValueError("Different pressure trials or delays")
    for m, s in ((u, x), (v, y)):
        study.check_motion(m, s)
    a, b = flags(x), flags(y)
    indices = profile_indices(keys)
    profile_flags = []
    for checks in (a, b):
        flagged = checks["any"].any(axis=1)
        profile_flags.append(np.array([flagged[idx].any() for idx in indices.values()]))
    return dict(
        trajectories=int(x.size),
        profiles=len(indices),
        single_clock_profiles=sum(len(idx) == 1 for idx in indices.values()),
        profiles_with_warning=counts(*profile_flags),
        warnings={name: counts(flag, b[name]) for name, flag in a.items()},
        scores={name: change(x[name], y[name]) for name in SCORES},
        motion={name: change(u[name], v[name]) for name in MOTION},
    )


def compare(keys, left, right):
    x, _ = left
    y, _ = right
    summary = {"all": group(keys, left, right)}
    a, b = flags(x), flags(y)
    affected = []
    for i, j in np.argwhere(a["any"] | b["any"]):
        affected.append(
            dict(
                index=int(i),
                slot=int(j),
                profile=keys[i],
                ticks=int(x["queue"][i, j]),
                before=[k for k, m in a.items() if k != "any" and m[i, j]],
                after=[k for k, m in b.items() if k != "any" and m[i, j]],
            )
        )
    parts = {
        f"integration-{2000 // f}us": [i for i, k in enumerate(keys) if k[-1] == f]
        for f in study.cases.CLOCKS
    }
    for i, k in enumerate(keys):
        name = k[0] if k[2] == "validation" else k[2]
        parts.setdefault(name, []).append(i)
    for name, idx in parts.items():
        if 0 < len(idx) < len(keys):
            summary[name] = group(
                [keys[i] for i in idx],
                (left[0][idx], left[1][idx]),
                (right[0][idx], right[1][idx]),
            )
    return summary, affected


def run(
    finger,
    before,
    after,
    first,
    second,
    output,
    *,
    plan,
    name,
    fixed_ticks=None,
    arena=False,
    surfaces=False,
):
    if surfaces and not arena:
        raise ValueError("Surface measurements require a court replay")
    keys = study.schedule(finger, plan, name)
    frozen = [p / "frozen.json" for p in (before, after)]
    manifests = [read(p) for p in frozen]
    court = read(finger / "clearance/frozen.json")["deploy"]["court.xml"]
    scans = [first, second]
    paths = frozen + [p / "run.json" for p in scans]
    digests = list(map(file_sha256, paths))
    data = []
    for model, scan, doc in zip((before, after), scans, manifests, strict=True):
        if (
            doc.get("simulation_only") is not True
            or doc["deploy"] != bundle_identity(model / "deploy")
            or doc["deploy"]["court.xml"] != court
        ):
            raise ValueError(
                "Comparison requires matching frozen controllers and geometry"
            )
        data.append(study.verify(scan, keys, doc["deploy"], fixed_ticks))
    summary, affected = compare(keys, *data)
    if arena:
        from audit_g1_fine_arena import replay_warnings

        summary["warning_court"] = replay_warnings(
            before, after, data, affected, fixed_ticks, surfaces=surfaces
        )
    if (
        digests != list(map(file_sha256, paths))
        or file_sha256(plan) != study.PLAN_SHA256
    ):
        raise ValueError("Study inputs changed")
    output.mkdir(parents=True, exist_ok=False)
    doc = dict(
        kind="g1-traction-comparison",
        simulation_only=True,
        study=name,
        plan=study.PLAN_SHA256,
        frozen=digests[:2],
        scans=digests[2:],
        fixed_ticks=fixed_ticks,
        summary=summary,
        affected=affected,
    )
    write_json(output / "run.json", doc)
    print(summary["all"]["warnings"])
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("finger", "before", "after", "first", "second", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--study", dest="name", choices=study.STUDIES, required=True)
    p.add_argument("--fixed-ticks", type=int, choices=(3,))
    p.add_argument(
        "--arena",
        action="store_true",
        help="Replay both policies with a flexible net on every shot flagged in either scan",
    )
    p.add_argument(
        "--surfaces",
        action="store_true",
        help="With --arena, test loaded fingertips against both the rendered mesh and colliders",
    )
    run(**vars(p.parse_args()))
