"""Fit small load and aim predictors, then learn their motion with contact APG.

Measurements are fixed before each adjustable control window. The coefficients
of the motion pulses are optimized by differentiating the actual 72 or 52
steps left in the throw, including arm dynamics and the compliant ball pads.
The court, original actor, observers and lift graphs remain frozen.
"""

from importlib.metadata import version
from pathlib import Path

import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .adjoint import LaunchAdjoint
from .deploy import Deployment
from .steering import parent_identity
from .steering_fit import (
    THRESHOLD,
    _directions,
    _fit,
    _groups,
    _regress,
    _rows,
    _sensitivities,
)
from .steering_graph import Correction, publish
from .steering_samples import (
    DERATED,
    NOMINAL,
    apply_load,
    collect,
    drives,
)


def fit_steering(
    bundle,
    output,
    source=None,
    *,
    physics="mujoco",
    threads=1,
    seed=143990,
    updates=55,
    refine_release=False,
    track_release=False,
    guard_release=False,
    wide_aim=False,
):
    if (
        type(threads) is not int
        or threads < 1
        or type(updates) is not int
        or updates < 1
    ):
        raise ValueError("Use positive thread and update counts")
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative seed")
    refinement = (refine_release, track_release, guard_release, wide_aim)
    if sum(refinement) > 1:
        raise ValueError("Choose one steering refinement at a time")
    parent = Deployment(bundle)
    if wide_aim and (
        parent.steering is None
        or parent.steering.joint_filter is None
        or parent.steering.wide is not None
    ):
        raise ValueError("Wide aim requires a v4 steering bundle with adaptive inputs")
    if guard_release and (
        parent.steering is None
        or parent.steering.tracking is None
        or parent.steering.effort is not None
        or parent.recovery is None
        or parent.recovery.follow is None
    ):
        raise ValueError("Guard a tracking deployment with a frozen follow-through")
    if track_release and (
        parent.steering is None
        or parent.steering.final is None
        or parent.steering.tracking is not None
    ):
        raise ValueError("Track release from a frozen adaptive steering bundle")
    if refine_release and (
        parent.steering is None or parent.steering.final is not None
    ):
        raise ValueError("Refine a two-stage steering bundle exactly once")
    if not any(refinement) and (
        parent.steering is not None or "phase" not in parent.manifest
    ):
        raise ValueError("Use the unadjusted overhead deployment with both lift phases")
    torch.set_num_threads(1)
    simulators = {
        p: LaunchAdjoint.build(
            source,
            physics=physics,
            threads=threads,
            form="overhead",
            mass=p[0],
            friction=p[1],
            dynamics=drives(p),
        )
        for p in (NOMINAL, DERATED)
    }
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    packages = ["onnx", "onnxruntime", "numpy", "casadi", "torch", "mujoco"]
    if physics == "mjbatch":
        packages.append("mjbatch")
    metadata = dict(
        simulation_only=True,
        refine_release=refine_release,
        track_release=track_release,
        guard_release=guard_release,
        wide_aim=wide_aim,
        steering_parent_sha256=parent.steering_sha256,
        parent=parent_identity(parent.manifest),
        seed=seed,
        physics=physics,
        threads=threads,
        updates=updates,
        versions={name: version(name) for name in packages},
    )
    identity = run_identity("basketball", "fit-steering", "g1-basketball")
    with (
        managed_run(root, identity, metadata=metadata) as run,
        (root / "metrics.jsonl").open("x") as log,
    ):
        if wide_aim:
            from .bearing_training import fit_bearing

            result = fit_bearing(
                parent, Path(bundle), root, log, simulators, threads, seed, updates
            )
            run.update(**result)
            return result
        if guard_release:
            from .effort_training import fit_guarded

            result = fit_guarded(
                parent, Path(bundle), root, log, simulators, threads, seed, updates
            )
            run.update(**result)
            return result
        if track_release:
            from .tracking_training import fit_tracking

            result = fit_tracking(
                parent, Path(bundle), root, log, simulators, threads, seed, updates
            )
            run.update(**result)
            return result
        if refine_release:
            from .release_training import fit_release

            result = fit_release(
                parent, Path(bundle), root, log, simulators, threads, seed, updates
            )
            run.update(**result)
            return result
        batches, anchors = [], []
        for anchor, batch in collect(parent, threads, seed):
            batches.append(batch)
            if anchor:
                anchors.append(batch)
        nominal = simulators[NOMINAL].model
        load_probes = _rows(anchors, "x")[::64].copy()
        forecast = _regress(batches, "load")
        groups = _groups(simulators, anchors, forecast)
        directions, first = _fit(groups, nominal, log, updates)
        load = Correction(forecast, directions, threshold=THRESHOLD)
        n_anchors = len(anchors)
        del anchors, groups
        for index, batch in enumerate(batches):
            batches[index] = apply_load(parent, batch, load, threads)
        anchors = batches[-n_anchors:]
        aim_probes = _rows(anchors, "x")[::64].copy()
        estimate = _regress(batches, "aim")
        initial = _directions(*_sensitivities(simulators, anchors))
        groups = _groups(simulators, anchors, estimate, initial)
        count = sum(len(batch.x) for batch in batches)
        del batches, anchors
        directions, second = _fit(groups, nominal, log, updates, initial=initial)
        aim = Correction(estimate, directions)
        spec = publish(root, parent.manifest, load, aim, load_probes, aim_probes)
        stats = dict(
            samples=count,
            load=first,
            aim=second,
            steering_sha256=file_sha256(root / "steering.json"),
        )
        run.update(**stats)
    return {**stats, "contract": spec["contract"]}
