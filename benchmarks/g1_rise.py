"""Measure the last 80 pickup commands, before the shot.

Both actions see the same noisy two- and eight-window histories. The
comparison ends before any aim correction. All measured forces are from
the incoming poses on the actual integration clock.
"""

import json
from copy import copy
from dataclasses import astuple, dataclass

import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import encoder_error
from g1_ball_trials import delayed_lift
from g1_lift_readout import load_weights, support_delta, support_window
from g1_pad_edges import COUNT, edge_case
from g1_support_sensors import (
    GROUPS,
    TIPS,
    effort_ratio,
    housing_gap_mm,
    instrumented_profile,
    patch_forces,
    tip_motion,
)
from mujoco import rollout
from record_g1_support import commands

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import RISE, THRESHOLD_N, rise_signals
from embodiedforge.basketball.hand_geometry import PATCHES, has_middle_capsule
from embodiedforge.basketball.motion import Spot, place, reference
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import BALL_RADIUS, DT, ArmDynamics
from embodiedforge.runtime.hashing import file_sha256

WINDOW = grip.PREPARED_SUPPORT
TICKS = RISE.stop - RISE.start
SEED = 2346915


@dataclass(frozen=True)
class Rise:
    states: np.ndarray
    forces: np.ndarray
    tips: np.ndarray
    gaps: np.ndarray
    speeds: np.ndarray
    metrics: dict


def check_waves(old, new):
    """Only a support-wave tail may change. Both decision inputs stay fixed."""
    if (
        old.keys() != new.keys()
        or "support_waves" not in old
        or support_window(old) != WINDOW
        or support_window(new) != WINDOW
    ):
        raise ValueError("Expected matching prequeued support policies")
    for key in old:
        a, b = old[key], new[key]
        if key == "support_waves":
            if (
                a.shape != b.shape
                or a.shape[1:] != (WINDOW.steps, 17)
                or not np.isfinite(b).all()
                or b[:, -1].any()
            ):
                raise ValueError("Invalid rise wave")
            # A correction from the existing support decision can begin
            # when the eighth window closes. Its first action changes the
            # following pose. It cannot change either encoder prefix.
            cut = grip.LIFT.readout - WINDOW.start
            a, b = a[:, :cut], b[:, :cut]
        if not np.array_equal(a, b):
            raise ValueError(f"Changed pickup before the rise in {key}")


def prepared(paths):
    weights = [load_weights(path) for path in paths]
    if len(weights) < 2:
        raise ValueError("Expected at least two pickup policies")
    for w in weights[1:]:
        check_waves(weights[0], w)
    return weights


def load_update(directory, source, previous_sha256):
    """Load an offline proposal only for its recorded court and predecessor."""
    run = json.loads((directory / "run.json").read_bytes())
    paths = [directory / "previous.npz", directory / "lift.npz"]
    nodes = directory / "nodes.npy"
    if (
        run.get("kind") != "g1-rise-experiment"
        or run.get("deployment") is not False
        or run.get("court_sha256") != file_sha256(source)
        or run.get("mujoco") != mj.__version__
        or run.get("timing") != grip.lift_contract()
        or run.get("support_timing") != WINDOW.contract()
        or run.get("before_sha256") != previous_sha256
        or list(map(file_sha256, paths)) != [previous_sha256, run.get("lift_sha256")]
        or run.get("nodes_sha256") != file_sha256(nodes)
    ):
        raise ValueError("Mismatched rise experiment or pickup weights")
    history = run["history"]
    steps = np.load(nodes, allow_pickle=False)
    if (
        not history
        or [row["update"] for row in history] != list(range(1, len(history) + 1))
        or steps.ndim != 3
        or steps.shape[0] != len(history) + 1
        or steps.dtype.kind != "f"
        or not np.isfinite(steps).all()
    ):
        raise ValueError("Invalid rise optimization history")
    from g1_rise_design import expand

    weights = prepared(paths)
    expected = expand(weights[0], steps[-1])["support_waves"]
    if not np.allclose(expected, weights[-1]["support_waves"], atol=2e-14, rtol=0):
        raise ValueError("Rise weights do not match the last saved update")
    return weights, run


def example(source, index):
    """Reproduce a published development case with the exact encoder batch."""
    if not 0 <= index < COUNT:
        raise ValueError("Expected a pad-edge development index")
    trial = edge_case(index, SEED, 1, 1, 120, 1.5, 0.04)
    d = ArmDynamics(**trial["dynamics"])
    profile = (
        trial["mass"],
        trial["friction"],
        d.kp_scale,
        d.kv_scale,
        d.mass_scale,
        d.armature_scale,
        d.damping,
    )
    pads = np.asarray(astuple(RubberDynamics(**trial["rubber"]))) - 1
    radius_mm = (trial["radius"] - BALL_RADIUS) * 1000
    model = instrumented_profile(source, profile, radius_mm, pads, motion=True)
    if not has_middle_capsule(model):
        raise ValueError("Expected the middle capsule court")
    return model, trial


def readout(path, noise, windows):
    n = grip.SAMPLES * windows
    joints = path[grip.FIRST - 1 : grip.FIRST - 1 + n, 8:37][:, grip.JOINTS]
    clean = joints if noise is None else joints + noise[:n]
    return grip.means(clean, windows=windows)


def observe(model, initial, controls, *, substeps):
    """Replay held PD commands and retain each native sample."""
    data = mj.MjData(model)
    path, raw = rollout.rollout(model, data, initial, controls.repeat(substeps, axis=1))
    if data.warning.number.any() or not np.isfinite(path).all():
        raise ArithmeticError("Invalid pickup rollout")
    return path, raw


def replay(model, trial, weights, *, substeps=1):
    if type(substeps) is not int or substeps not in (1, 2, 4):
        raise ValueError("Invalid integration factor")
    if len(weights) < 2:
        raise ValueError("Expected at least two pickup policies")
    for w in weights[1:]:
        check_waves(weights[0], w)
    q, base = reference(model)
    if substeps != 1:
        model = copy(model)
        model.opt.timestep = DT / substeps
    q[36:39] += trial["offset"]
    init = np.r_[0.0, place(q, Spot(**trial["spot"])), np.zeros(model.nv)]
    lag = np.array([trial["delay"]])
    noise = encoder_error(
        trial["encoder_sigma"], trial["noise_seed"], trial["noise_slot"]
    )

    def prefix(ctrl, window):
        path, _ = observe(model, init, ctrl[:, : window.readout], substeps=substeps)
        return readout(path[0, substeps - 1 :: substeps], noise, window.windows)[None]

    first = prefix(delayed_lift(base, lag, None), WINDOW)
    pulse = support_delta(first, weights[0])
    early = prefix(delayed_lift(base, lag, None, support=pulse), grip.LIFT)
    np.testing.assert_array_equal(first, early[:, : WINDOW.width])
    control = np.concatenate([commands(base, early, w, lag=lag) for w in weights])
    start, stop = (RISE.start + lag[0], RISE.stop + lag[0])
    ctrl = control[:, :stop]
    path, raw = observe(model, init, ctrl, substeps=substeps)
    for j, result in enumerate(path):
        common = grip.LIFT.readout + lag[0]
        np.testing.assert_array_equal(ctrl[0, :common], ctrl[j, :common])
        np.testing.assert_array_equal(
            result[: common * substeps], path[0, : common * substeps]
        )
        np.testing.assert_array_equal(
            readout(result[substeps - 1 :: substeps], noise, grip.LIFT.windows),
            early[0],
        )

    i, end = start * substeps, stop * substeps
    incoming, sensor = path[:, i - 1 : end - 1], raw[:, i:end]
    pad = patch_forces(sensor)
    forces = pad[..., : len(PATCHES)] @ GROUPS
    tips = pad[..., TIPS]
    velocity, gap = tip_motion(model, sensor)
    speed = 1000 * np.linalg.norm(velocity, axis=-1)
    travel = (speed * (tips > THRESHOLD_N)).sum(axis=1) * DT / substeps
    effort = effort_ratio(model, incoming, ctrl[:, start:].repeat(substeps, axis=1))
    stats = rise_signals(forces, substeps=substeps)
    stats.update(
        peak_guard_n=pad[..., len(PATCHES) :].max((1, 2, 3)),
        min_guard_mm=housing_gap_mm(model, incoming, sensor).min((1, 2)),
        peak_demand=effort.max((1, 2)),
        max_loaded_travel_mm=travel.max((1, 2)),
    )
    return [
        Rise(
            states=incoming[j, :, 1:].copy(),
            forces=forces[j],
            tips=tips[j],
            gaps=gap[j] * 1000,
            speeds=speed[j],
            metrics={key: float(values[j]) for key, values in stats.items()},
        )
        for j in range(len(weights))
    ]
