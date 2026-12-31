"""Measure the free ball from reset through the start of the support waveform.

The 36th pose closes the first readout. Up to motor tick 36 plus the
queue the waveform cannot affect the ball. Reproduce this common prefix
from the original pose, offsets and drive response on each solver clock.
Zero load, first nonzero force, and sustained bilateral support are
different events. Use incoming states, including the pre-impulse pose.
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import WINDOW, load_prepared
from g1_rise import observe
from g1_support_sensors import (
    TIPS,
    effort_ratio,
    housing_gap_mm,
    instrumented_profile,
    patch_forces,
    tip_motion,
)

from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import BALL_RADIUS, DT, G1_SHA256, GRAVITY
from embodiedforge.runtime.artifacts import write_json


def verify_fall(states, touch, dt):
    """Check position, translation and spin through the instant of first load."""
    if not 0 < touch < len(states) or dt <= 0:
        raise ValueError("Expected unassisted motion before first contact")
    t = np.arange(touch + 1)
    expected = np.tile(states[0, 37:40], (len(t), 1))
    expected[:, 2] -= GRAVITY * dt**2 * t * (t + 1) / 2
    velocity = np.zeros((len(t), 6))
    velocity[:, 2] = -GRAVITY * dt * t
    x = states[: len(t)]
    np.testing.assert_allclose(x[:, 37:40], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(x[:, 79:85], velocity, rtol=0, atol=1e-12)
    return np.max(np.abs(x[:, 37:40] - expected))


def events(loads):
    """Time of first load on each side, simultaneous load and settled support."""
    if (
        loads.ndim != 2
        or loads.shape[1] != 2
        or not len(loads)
        or not np.isfinite(loads).all()
        or np.any(loads < 0)
    ):
        raise ValueError("Expected nonnegative left and right loads")
    first = loads > 0
    both = (loads > THRESHOLD_N).all(axis=1)
    if first[0].any() or not both.any():
        raise ValueError("Expected a free start and bilateral contact")
    # A last-step loss of support is censored at the end of this recording.
    stable = int(np.flatnonzero(~both)[-1]) + 1
    return first.argmax(0), int(both.argmax()), stable


def rollout(source, trial, slots, factor, *, with_velocity=False):
    """Stop each sample just before its first support command reaches the arms."""
    if (
        type(factor) is not int
        or factor not in (1, 2, 4)
        or not slots
        or len(set(slots)) != len(slots)
        or not all(type(s) is int and 0 <= s < len(trial.delay) for s in slots)
    ):
        raise ValueError("Invalid reset selection")
    model = instrumented_profile(
        source, trial.dynamics, trial.shift[0], trial.shift[1:], motion=True
    )
    init, base = _initial(model, trial.positions[slots])
    lag = trial.delay[slots].astype(int)
    model.opt.timestep = DT / factor
    clock = np.arange(WINDOW.start + lag.max()) - lag[:, None]
    control = base[clock.clip(min=0)]
    path, sensor = observe(model, init, control, substeps=factor)
    x = np.concatenate([init[:, None], path[:, :-1]], axis=1)
    pads = patch_forces(sensor)
    hand = pads[..., : len(PATCHES)].sum(-1)
    housing = housing_gap_mm(model, x, sensor)
    effort = effort_ratio(model, x, control.repeat(factor, axis=1))
    velocity, gap = tip_motion(model, sensor)
    for j, delay in enumerate(lag):
        n = int((WINDOW.start + delay) * factor)
        yield (
            x[j, :n],
            pads[j, :n],
            hand[j, :n],
            housing[j, :n],
            effort[j, :n],
            gap[j, :n],
            *((velocity[j, :n],) if with_velocity else ()),
        )


def metrics(states, pads, hand, guard, effort, gap, *, factor):
    dt = DT / factor
    scale = 1000 * dt
    first, pair, stable = events(hand)
    contact = int(first.min())
    drop = states[0, 39] - states[contact, 39]
    error = verify_fall(states, contact, dt)
    tips = pads[..., TIPS]
    loaded = tips > THRESHOLD_N
    active = (hand > THRESHOLD_N).all(-1)
    return dict(
        factor=factor,
        ticks=len(states),
        left_ms=scale * first[0],
        right_ms=scale * first[1],
        first_ms=scale * contact,
        first_drop_mm=1000 * drop,
        gravity_error_m=error,
        pair_ms=scale * pair,
        stable_ms=scale * stable,
        censored=stable == len(hand),
        paired_break_ms=scale * (~active[pair:]).sum(),
        peak_hand_n=hand.max(),
        peak_tip_n=tips.max(),
        peak_demand=effort.max(),
        peak_guard_n=pads[..., len(PATCHES) :].max(),
        min_guard_mm=guard.min(),
        initial_three_tip_mm=1000 * gap[0].min(),
        loaded_tip_samples=loaded.sum(),
        separated_tip_samples=(loaded & (gap > 0)).sum(),
    )


def summary(data):
    fields = {}
    for key in data.dtype.names:
        v = data[key]
        if not np.isfinite(v).all() or not v.size:
            raise ValueError("Incomplete capture measurements")
        fields[key] = dict(min=float(v.min()), mean=float(v.mean()), max=float(v.max()))
    result = dict(
        shots=len(data),
        left_first=int((data["left_ms"] < data["right_ms"]).sum()),
        right_first=int((data["left_ms"] > data["right_ms"]).sum()),
        simultaneous=int((data["left_ms"] == data["right_ms"]).sum()),
        interrupted=int((data["paired_break_ms"] > 0).sum()),
        censored=int(data["censored"].sum()),
        loaded_tip_samples=int(data["loaded_tip_samples"].sum()),
        separated_tip_samples=int(data["separated_tip_samples"].sum()),
        metrics=fields,
    )
    if "loaded_patch_rays" in data.dtype.names:
        from g1_onset_surface import EPSILON_N

        result["surface"] = dict(
            g1_sha256=G1_SHA256,
            threshold_n=EPSILON_N,
            overlapping_resets=int((data["initial_mesh_mm"] <= 0).sum()),
            loaded_hand_samples=int(data["loaded_hand_samples"].sum()),
            separated_hand_samples=int(data["separated_hand_samples"].sum()),
            loaded_patch_rays=int(data["loaded_patch_rays"].sum()),
            separated_patch_rays=int(data["separated_patch_rays"].sum()),
        )
    return result


def audit(initial, trials, study, output, *, workers=1, hand_mesh=False, g1=None):
    if workers < 1:
        raise ValueError("Use positive worker counts")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    support = study / "support/run.json"
    _, info = load_prepared(study / "updates", source, meta["lift_sha256"])
    digest = info["support_run_sha256"]
    verify_samples(support, digest)
    fit = json.loads(support.read_bytes())
    if (
        info["teacher_policy_sha256"] != teacher["policy_sha256"]
        or info["pairs_sha256"] != meta["pairs_sha256"]
        or fit["kind"] != "g1-early-support"
        or fit["pairs_sha256"] != meta["pairs_sha256"]
        or fit["profiles"] != len(fit["cases"])
        or not fit["shots"]
    ):
        raise ValueError("Different prepared support inputs")

    meshes = threading.local()
    if hand_mesh:
        from audit_g1_hands import LoadedMesh
        from g1_onset_surface import measure as surface

    def measure(case):
        trial = cases.training_trial(rows, case)
        factor = case["substeps"]
        if hand_mesh and not hasattr(meshes, "visual"):
            # Each worker owns its MuJoCo data and spatial indices.
            meshes.visual = LoadedMesh(g1, middle_capsule=True)
        result = []
        for values in rollout(source, trial, case["slots"], factor):
            row = metrics(*values, factor=factor)
            if hand_mesh:
                radius = BALL_RADIUS + trial.shift[0] * 0.001
                row.update(surface(meshes.visual, *values[:3], factor, radius))
            result.append(row)
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        samples = [m for batch in pool.map(measure, fit["cases"]) for m in batch]
    if fit["shots"] != len(samples):
        raise ValueError("Missing reset cases")
    data = np.array(
        [tuple(v.values()) for v in samples], dtype=[(k, "<f8") for k in samples[0]]
    )
    result = summary(data)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    verify_samples(support, digest)
    verify_samples(source, meta["court_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-catch-onset",
            mujoco=mj.__version__,
            dt=DT,
            threshold_n=THRESHOLD_N,
            stop=WINDOW.start,
            support_run_sha256=digest,
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            metrics_sha256=write_array(output / "metrics.npy", data),
            **result,
        ),
    )
    print(len(data), result["metrics"]["first_ms"], result["metrics"]["pair_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "study", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--g1", type=Path)
    parser.add_argument(
        "--hand-mesh",
        action="store_true",
        help="Check visible contact at every substep",
    )
    audit(**vars(parser.parse_args()))
