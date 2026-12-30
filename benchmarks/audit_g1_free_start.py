"""Compare a held ball, a raised ball, and an open-hand free start.

All three streaming deployments see the same target, ball, drive response,
encoder noise and queue. Only the first condition uses the original ball
height. The other two share the *same* initial ball pose. Recorded trials
can be matched to a later feedback fit by their complete nuisance inputs.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import LoadedMesh
from evaluate_g1_ball_transfer import rollout
from evaluate_g1_drive_transfer import cases

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.hand_geometry import HOUSING, contact_name
from embodiedforge.basketball.motion import SETTLE, Spot, reference
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    DT,
    FREE_START_COURT_SHA256,
    GRAVITY,
    INSCRIBED_COURT_SHA256,
    SIDES,
    ArmDynamics,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

NAMES = ("held", "raised", "opened")


def ballistic(states, first_tick):
    """Include the pose at impact, before the solver applies the impulse."""
    if not 0 < first_tick < SETTLE:
        raise ValueError("Expected a short, unloaded free fall before capture")
    ticks = np.arange(first_tick + 1)
    xyz = np.repeat(states[:1, 36:39], len(ticks), axis=0)
    # MuJoCo integrates velocity first and uses it in the position update.
    xyz[:, 2] -= GRAVITY * DT**2 * ticks * (ticks + 1) * 0.5
    speed = np.zeros((len(ticks), 6))
    speed[:, 2] = -GRAVITY * DT * ticks
    error = abs(states[ticks, 36:39] - xyz).max()
    np.testing.assert_allclose(states[ticks, 36:39], xyz, rtol=0, atol=1e-12)
    np.testing.assert_allclose(states[ticks, -6:], speed, rtol=0, atol=1e-12)
    return float(error)


def approach(mesh, shot, *, ball_radius=BALL_RADIUS):
    """Measure both visible hand surfaces even during the unloaded approach."""
    model, data = mesh.model, mesh.data
    pts = np.empty((SETTLE, 2, 3))
    guards = [model.geom(contact_name(side, p)).id for side in SIDES for p in HOUSING]
    clearance = 1.0
    for k in range(SETTLE):
        data.qpos[:] = shot.states[k, : model.nq]
        mj.mj_fwdPosition(model, data)
        center = data.geom_xpos[mesh.ball]
        for i, hand in enumerate(mesh.meshes):
            pts[k, i] = hand.local(data, center)
        for g in guards:
            clearance = min(
                clearance, mj.mj_geomDistance(model, data, mesh.ball, g, 1.0, None)
            )
    gap = np.column_stack(
        [
            (hand.distance(pts[:, i]) - ball_radius) * 1000
            for i, hand in enumerate(mesh.meshes)
        ]
    )
    # The reusable visual model retains the nominal ball. Signed distance
    # to a sphere shifts by its radius change on the same centre trajectory.
    clearance += float(model.geom_size[mesh.ball, 0]) - ball_radius
    return gap, float(clearance * 1000)


def capture(shot, mesh, *, free=False, ball_radius=BALL_RADIUS):
    gaps, guard = approach(mesh, shot, ball_radius=ball_radius)
    loads = shot.hand_loads_n[:SETTLE]
    active = loads > 1e-6
    if not active.any(axis=0).all():
        raise ValueError("Both hands must take load before the lift")
    first = active.argmax(axis=0)
    tick = int(first.min())
    error = ballistic(shot.states, tick) if free else None
    if free and (gaps[0].min() <= 0 or guard <= 0 or active[0].any()):
        raise ValueError("Initial overlap, wrist impact or premature force")
    return {
        "initial_gap_mm": gaps[0].tolist(),
        "initial_load_n": loads[0].tolist(),
        "first_ticks": first.tolist(),
        "first_gap_mm": gaps[first, np.arange(2)].tolist(),
        "first_drop_mm": float((shot.states[0, 38] - shot.states[tick, 38]) * 1000),
        "gravity_max_error_m": error,
        "peak_hand_n": float(loads.max()),
        "combined_peak_n": float(loads.sum(axis=1).max()),
        "min_guard_gap_mm": guard,
        "loaded_samples": int(active.sum()),
        "separated_loads": int((active & (gaps > 0)).sum()),
        "max_overlap_mm": float(max(0, -gaps.min())),
        "broken_support": bool(np.any((np.arange(SETTLE)[:, None] >= first) & ~active)),
    }


@lru_cache(maxsize=1)
def _setup(previous, current, g1):
    first, second = Deployment(previous), Deployment(current)
    if (
        first.manifest["court_sha256"] != INSCRIBED_COURT_SHA256
        or second.manifest["court_sha256"] != FREE_START_COURT_SHA256
    ):
        raise ValueError("Expected the fitted held and free-start courts")
    delta = second.manifest["contract"]["free_start"]["height_um"] * 1e-6
    base, target = [reference(a.model()) for a in (first, second)]
    check = base[0].copy()
    check[38] += delta
    check[22:36] = target[0][22:36]
    np.testing.assert_array_equal(check, target[0])
    np.testing.assert_array_equal(base[1][SETTLE:], target[1][SETTLE:])
    np.testing.assert_array_equal(base[1][:, :15], target[1][:, :15])
    return first, second, delta, LoadedMesh(g1)


def trials(previous, current, g1, trial):
    first, second, dz, mesh = _setup(previous, current, g1)
    settings = dict(trial)
    spot = Spot(**settings.pop("spot"))
    settings["dynamics"] = ArmDynamics(**settings["dynamics"])
    raised = np.asarray(settings["offset"]) + [0, 0, dz]
    a = rollout(first, spot, **settings, court="arena")
    b = rollout(first, spot, **{**settings, "offset": raised}, court="arena")
    c = rollout(second, spot, **settings, court="arena")
    np.testing.assert_allclose(
        b[0].states[0, 36:43], c[0].states[0, 36:43], atol=1e-14, rtol=0
    )
    np.testing.assert_array_equal(a[0].states[0, :36], b[0].states[0, :36])
    np.testing.assert_array_equal(c[0].states[0, 43:], 0.0)
    results = dict(trial=trial)
    for name, (shot, error) in zip(NAMES, (a, b, c), strict=True):
        results[name] = dict(
            capture=capture(shot, mesh, free=name == "opened"),
            metrics=shot.metrics,
            stream_max_state_error=error,
        )
    return results, (a[0], b[0], c[0])


def _measure(task):
    return trials(*task)[0]


def capture_summary(c):
    """Summarize the first SETTLE steps, without any post-release metrics."""

    def values(key):
        return np.array([v[key] for v in c])

    def stats(key):
        x = values(key)
        return dict(
            mean=float(x.mean()), p95=float(np.quantile(x, 0.95)), max=float(x.max())
        )

    initial = values("initial_gap_mm")
    first_ms = values("first_ticks") * (1000 * DT)
    gravity = [
        s["gravity_max_error_m"] for s in c if s["gravity_max_error_m"] is not None
    ]
    return {
        "shots_clear_at_reset": int((initial.min(axis=1) > 0).sum()),
        "shots_unloaded_at_reset": int(
            (values("initial_load_n").max(axis=1) <= 1e-6).sum()
        ),
        "shots_with_breaks": int(values("broken_support").sum()),
        "initial_min_gap_mm": float(initial.min()),
        "min_guard_gap_mm": float(values("min_guard_gap_mm").min()),
        "first_hand_ms": float(first_ms.min()),
        "last_hand_ms": float(first_ms.max()),
        "first_drop_mm": stats("first_drop_mm"),
        "peak_hand_n": stats("peak_hand_n"),
        "combined_peak_n": stats("combined_peak_n"),
        "max_overlap_mm": stats("max_overlap_mm"),
        "loaded_samples": int(values("loaded_samples").sum()),
        "separated_loads": int(values("separated_loads").sum()),
        "gravity_max_error_m": max(gravity, default=None),
    }


def _summary(rows):
    return {
        **summarize([s["metrics"] for s in rows]),
        "start": {
            **capture_summary([s["capture"] for s in rows]),
            "stream_max_error": max(s["stream_max_state_error"] for s in rows),
        },
    }


def evaluate(
    previous, current, output, *, g1=None, seed=64156231, count=512, workers=1
):
    if type(workers) is not int or workers < 1:
        raise ValueError("Use a positive worker count")
    actors = [Deployment(previous), Deployment(current)]
    draws = list(cases(seed, count))
    tasks = ((previous, current, g1, c) for c in draws)
    output.mkdir(parents=True, exist_ok=False)
    path = output / "captures.jsonl"
    entries = {k: [] for k in NAMES}
    with (
        ProcessPoolExecutor(
            max_workers=min(workers, count), mp_context=mp.get_context("spawn")
        ) as pool,
        path.open("x", encoding="utf-8") as stream,
    ):
        for i, result in enumerate(pool.map(_measure, tasks), 1):
            print(json.dumps(result, allow_nan=False), file=stream)
            for key in NAMES:
                entries[key].append(result[key])
            if i % 32 == 0:
                stream.flush()
                print(i, flush=True)
    results = dict(
        kind="g1-grasp-comparison",
        seed=seed,
        trials=count,
        court="arena",
        dt=DT,
        mujoco=mj.__version__,
        capture_ticks=SETTLE,
        captures_sha256=file_sha256(path),
    )
    for i, key in enumerate(NAMES):
        actor = actors[int(i == 2)]
        results[key] = dict(
            policy_sha256=actor.manifest["policy_sha256"],
            court_sha256=actor.manifest["court_sha256"],
            **_summary(entries[key]),
        )
    write_json(output / "summary.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--seed", type=int, default=64156231)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1)
    report = evaluate(**vars(parser.parse_args()))
    print({k: report[k]["valid_swishes"] for k in NAMES})
