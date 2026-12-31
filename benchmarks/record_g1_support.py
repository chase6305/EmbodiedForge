"""Record paired three-finger support trials from the measured pickup.

The intermediate snapshots isolate the first decision. Compare the
complete pickup (both pulses) to the previous eight-window pickup on
identical worlds. This deterministic development grid includes stresses
seen during optimization. It is not an independent shooting benchmark.
"""

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_support_gradient import snapshots, stage_waves
from g1_ball_trials import delayed_lift
from g1_finger_loads import LIFT, THRESHOLD_N
from g1_lift_readout import (
    encode,
    load_weights,
    support_delta,
    support_window,
)
from g1_support_cases import (
    CORNERS,
    LAG,
    NOISE,
    OFFSET,
    RADII,
    SEED,
    STRESS_LAG,
    STRESS_NOISE,
    STRESS_OFFSET,
    STRESS_SEED,
    perturb,
    versions,
)
from g1_support_cases import settings as settings
from g1_support_sensors import (
    METRICS,
    TIPS,
    instrumented,
    measures,
    patch_forces,
    tip_velocity,
)
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def sensor_model(source, index, radius, *, motion=False, stress=False):
    return instrumented(
        source, index, radius, perturb(index, radius, stress=stress)[1:], motion=motion
    )


def load(source, fit, carry, calibrated):
    info, support, stages = snapshots(source, fit)
    window = support_window(support)
    meta = json.loads((calibrated / "run.json").read_bytes())
    if (
        meta["initial_sha256"] != file_sha256(carry / "lift.npz")
        or meta["lift_sha256"] != file_sha256(calibrated / "lift.npz")
        or any(
            meta[k] != info[k]
            for k in ("pairs_sha256", "court_sha256", "support_sha256")
        )
        or meta["timing"] != grip.LIFT.contract()
        or meta["support_timing"] != window.contract()
    ):
        raise ValueError("Inconsistent pickup calibrations")
    old = load_weights(carry / "lift.npz")
    new = load_weights(calibrated / "lift.npz")
    for k, v in support.items():
        np.testing.assert_array_equal(v, new[k])
    original = new
    if "transition" in meta:
        from fit_g1_transition import verify

        original = verify(calibrated, meta, new)
    np.testing.assert_array_equal(old["waves"], original["waves"])
    if "support_waves" in old:
        raise ValueError("Use the original eight-window pickup")
    variants = [
        dict(support, support_waves=stage_waves(stages, i, window))
        for i in range(len(stages))
    ]
    return info, meta, [None, *variants, old, new]


def commands(base, early, weights, *, lag=LAG):
    support = later = None
    if weights is not None and "support_waves" in weights:
        support = support_delta(early[:, : support_window(weights).width], weights)
    if weights is not None and "waves" in weights:
        f = encode(early, weights)
        later = (f @ weights["waves"].reshape(f.shape[-1], -1)).reshape(
            len(early), grip.LIFT.steps, 17
        )
    return delayed_lift(base, lag, later, support=support)


def run(source, variants, index, radius, *, record=False, observer=None, stress=False):
    """Optionally observe incoming tip loads and ball-on-tip tangent motion."""
    lag, offset, noise, seed = (
        (STRESS_LAG, STRESS_OFFSET, STRESS_NOISE, STRESS_SEED)
        if stress
        else (LAG, OFFSET, NOISE, SEED)
    )
    model = sensor_model(
        source, index, radius, motion=observer is not None, stress=stress
    )
    data = mj.MjData(model)
    q, base = reference(model)
    n = len(lag)
    initial = np.tile(np.r_[0.0, q, np.zeros(model.nv)], (n, 1))
    initial[:, 37:40] += offset
    aligned = np.arange(grip.START) + lag[:, None]
    slots = np.arange(n)[:, None]
    result, recordings = [], []
    previous = after = None
    names = versions(len(variants) - 3)
    for name, weights in zip(names, variants, strict=True):
        # The unmodified trace supplies only the first observation.
        # The final support trace also supplies the second observation
        # because the pickup wave cannot act until that window is closed.
        early = after if name == "updated" else previous
        control = commands(base, early, weights, lag=lag)
        path, sensor = rollout.rollout(model, data, initial, control)
        obs = grip.measure(
            path[:, :, 8:37],
            first_step=1,
            sigma=noise,
            seed=seed + index,
            windows=grip.LIFT.windows,
        )
        if name == "reference":
            previous = obs
        if name == names[-3]:
            after = obs
        if early is not None:
            width = (
                grip.LIFT.width if "waves" in weights else support_window(weights).width
            )
            np.testing.assert_array_equal(early[:, :width], obs[:, :width])
        state = np.concatenate((initial[:, None], path[:, :-1]), axis=1)
        row = measures(
            model,
            state[slots, aligned],
            control[slots, aligned],
            sensor[slots, aligned],
        )
        if not np.isfinite(row).all():
            raise ArithmeticError("Invalid lift in support sweep")
        result.append(row)
        if observer is not None:
            block = sensor[slots, aligned[:, LIFT]]
            observer(patch_forces(block)[..., TIPS], tip_velocity(model, block))
        if record:
            raw = patch_forces(sensor)
            recordings.append((state[..., 1:], raw[..., TIPS], control, obs))
    return np.stack(result, axis=1), recordings


def stats(values):
    result = {}
    for name, view in zip(
        versions(values.shape[1] - 3), values.transpose(1, 0, 2), strict=True
    ):
        result[name] = {
            k: dict(
                mean=float(y.mean()),
                min=float(y.min()),
                max=float(y.max()),
                zero=int((y == 0).sum()),
            )
            for k, y in zip(METRICS, view.T, strict=True)
        }
    return result


def select(values):
    before, after = values[:, -2], values[:, -1]
    # Rank by the improvement in the longest uninterrupted two-hand hold.
    change = after[:, -1] - before[:, -1]
    return dict(
        recovered=int(change.argmax()),
        minimum=int(after[:, -1].argmin()),
        regression=int(change.argmin()),
    )


def record(source, fit, carry, calibrated, output, workers, sliding=False):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    info, meta, variants = load(source, fit, carry, calibrated)
    if sliding:
        import g1_slide_progress as slide

        if (
            info["timing"]
            not in (grip.QUICK_SUPPORT.contract(), grip.PREPARED_SUPPORT.contract())
            or len(variants) - 3 <= slide.START
        ):
            raise ValueError("Expected a refined 72 ms support fit")
    output.mkdir(exist_ok=False, parents=True)
    jobs = list(itertools.product(range(len(CORNERS)), RADII))

    def evaluate(job):
        readings = []

        def observe(force, velocity):
            readings.append(slide.measures(force, velocity))

        rows, _ = run(source, variants, *job, observer=observe if sliding else None)
        return rows, np.stack(readings, axis=1) if sliding else None

    blocks, movement = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (rows, speeds) in enumerate(pool.map(evaluate, jobs)):
            blocks.append(rows)
            if speeds is not None:
                movement.append(speeds)
            if (i + 1) % 32 == 0:
                print(i + 1, len(jobs), flush=True)
    data = np.concatenate(blocks)
    path = output / "trials.npy"
    np.save(path, data, allow_pickle=False)
    summary = stats(data)
    extra = {}
    if sliding:
        raw = np.concatenate(movement)
        if np.any(data[:, :, METRICS.index("loaded_outside_tips")]):
            raise ValueError("Phalanx loads confound the sliding comparison")
        np.testing.assert_array_equal(
            raw[:, :, slide.FIELDS.index("longest_ms")], data[:, :, -1]
        )
        stats_path = output / "sliding.npy"
        np.save(stats_path, raw, allow_pickle=False)
        extra["sliding"] = dict(
            sha256=file_sha256(stats_path), **slide.describe(raw, list(summary))
        )
    write_json(
        output / "run.json",
        dict(
            kind="g1-support-training-grid",
            source="development",
            count=len(data),
            dt=DT,
            threshold_n=THRESHOLD_N,
            lift_ticks=[LIFT.start, LIFT.stop],
            court_sha256=info["court_sha256"],
            support_sha256=info["support_sha256"],
            support_timing=info["timing"],
            previous_sha256=meta["initial_sha256"],
            lift_sha256=meta["lift_sha256"],
            fit_run_sha256=file_sha256(fit / "run.json"),
            trials_sha256=file_sha256(path),
            encoder_sigma=NOISE,
            encoder_seed=SEED,
            metrics=METRICS,
            versions=list(summary),
            summary=summary,
            selected=select(data),
            **extra,
        ),
    )
    for name in summary:
        print(
            name,
            [(k, round(summary[name][k]["mean"], 2)) for k in METRICS[:3]],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "fit", "carry", "calibrated", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--sliding",
        action="store_true",
        help="Record fingertip relative motion for each refinement snapshot",
    )
    record(**vars(parser.parse_args()))
