"""Measure support on the exact delayed ONNX trajectory, including recovery.

Every sensor row belongs to an incoming state. Retain the idle queue so the
surface and effort audits include reset. Finger intervals are in motor time.
The hoop check uses a free arc here. Full arena contacts are a separate run.
"""

from copy import deepcopy
from dataclasses import dataclass, replace

import g1_support_sensors as sensors
import g1_wrist_mesh as casing
import mujoco as mj
import numpy as np
from fit_g1_near_reach import free_gap
from g1_ball_trials import deployed_lift
from g1_foot_load import END
from g1_substep_trials import LAUNCH_FORMAT, annotate
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.finger_loads import (
    PUSH,
    RISE,
    THRESHOLD_N,
    guide_signals,
    hold_signals,
    rise_signals,
)
from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.scene import DT, SOLES, SPEED


@dataclass(frozen=True)
class Replay:
    model: mj.MjModel
    factor: int
    queue: int
    states: np.ndarray
    actions: np.ndarray
    readings: np.ndarray
    launch: np.ndarray

    def interval(self, start, stop):
        """Index a half-open motor interval, including every integration step."""
        return slice(
            (self.queue + start) * self.factor, (self.queue + stop) * self.factor
        )

    def ticks(self):
        return np.arange(self.states.shape[1]) / self.factor - self.queue

    def contacts(self):
        return sensors.patch_forces(self.readings)

    def tips(self):
        return self.contacts()[..., sensors.TIPS]


def subset(trial, slots):
    """Slice a batch without changing any selected encoder noise or reset."""
    indices = np.asarray(slots)
    size = len(trial.positions)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or indices.min() < 0
        or indices.max() >= size
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Expected distinct reset indices in this profile")
    noise = (
        grip.encoder_noise((size,), deepcopy(trial.seed))[indices]
        if trial.sigma
        else None
    )
    return replace(
        trial,
        positions=trial.positions[indices],
        delay=trial.delay[indices],
        targets=trial.targets[indices],
        previous=trial.previous[indices] if trial.previous is not None else None,
    ), noise


def simulate(source, actor, trial, *, substeps=1, slots=None):
    """Exercise all four decision points with fresh encoder histories."""
    if type(substeps) is not int or substeps not in (1, 2, 4):
        raise ValueError("Use one, two or four integration steps per command")
    noise = None
    if slots is not None:
        trial, noise = subset(trial, slots)
    shift = trial.shift
    model = sensors.instrumented_profile(
        source, trial.dynamics, shift[0], shift[1:], motion=True, arms=True, soles=True
    )
    initial, base = _initial(model, trial.positions)
    model.opt.timestep = DT / substeps
    n = len(initial)
    lag = trial.delay
    if (
        lag.shape != (n,)
        or lag.dtype.kind not in "iu"
        or np.any((lag < 0) | (lag > 10))
    ):
        raise ValueError("Invalid motor queue")
    lag = lag.astype(np.intp, copy=False)
    queue = int(lag.max())
    start = (grip.START + queue) * substeps
    width = (END + queue) * substeps
    states = np.empty((n, width, initial.shape[-1]))
    u = np.empty((n, width, model.nu))
    raw = np.empty((n, width, model.nsensordata))

    def record(pickup, path, meas):
        # Right-align the actual pre-launch states. Only the idle portion
        # has padding. Duplicate the reset sample instead of skipping it.
        index = np.maximum(np.arange(start) - (queue - lag[:, None]) * substeps, 0)
        rows = np.arange(n)[:, None]
        states[:, :start] = path[rows, np.maximum(index - 1, 0)]
        for j, delay in enumerate(lag):
            states[j, : (queue - int(delay)) * substeps + 1] = initial[j]
        u[:, :start] = pickup[rows, index]
        raw[:, :start] = meas[rows, index]

    angles, origin = deployed_lift(
        model,
        initial,
        base,
        lag,
        actor,
        sigma=trial.sigma,
        seed=trial.seed,
        record=record,
        substeps=substeps,
        noise=noise,
    )
    inputs = np.column_stack((trial.targets, angles))
    release = np.stack([actor(x) for x in inputs])
    stop = (queue + CUP_END) * substeps
    u[:, start:stop] = release.repeat(substeps, axis=1)
    u[:, stop:] = base[CUP_END:END].repeat(substeps, axis=0)
    path, meas = rollout.rollout(model, mj.MjData(model), origin, u[:, start:])
    states[:, start] = origin
    states[:, start + 1 :] = path[:, :-1]
    raw[:, start:] = meas
    expected = (
        np.maximum(np.arange(width) - (queue - lag[:, None]) * substeps, 0)
        * model.opt.timestep
    )
    np.testing.assert_allclose(states[:, :, 0], expected, rtol=0, atol=1.0e-12)
    rows = np.zeros(n, dtype=LAUNCH_FORMAT)
    for key, value in dict(
        angles=angles,
        lag=lag,
        target=trial.targets,
        dynamic=trial.dynamics,
        shift=shift,
        offset=trial.positions,
    ).items():
        rows[key] = value
    annotate(model, origin, u[:, start:stop], path[:, : stop - start], substeps, rows)
    return Replay(model, substeps, queue, states, u, raw, rows)


def surface(rep, meshes):
    """Evaluate both visible shells on every incoming pose through recovery."""
    center = casing.from_sensors(rep.model, rep.states, rep.readings)
    radius = float(rep.model.geom("ball").size[0])
    gap = np.stack(
        [w.nearest(center[:, :, i], radius)[0] for i, w in enumerate(meshes)], axis=2
    )
    side = np.nanmin(gap, axis=1)
    t = np.nanargmin(gap.reshape(len(gap), -1), axis=1) // len(meshes)
    return dict(
        left_shell_mm=side[:, 0],
        right_shell_mm=side[:, 1],
        shell_mm=side.min(1),
        shell_tick=rep.ticks()[t],
    )


def sole_load(rep):
    """The terminal sensors measure four sole spheres on each side."""
    end = 3 * len(SOLES)
    raw = rep.readings[:, :, -2 * end :]
    n, t = raw.shape[:2]
    loads = raw[:, :, :end:3].reshape(n, t, 2, 4).sum(axis=-1)
    pos = raw[:, :, end + 2 :: 3]
    cache = np.array([rep.model.geom(s).size[0] for s in SOLES])
    gap = ((pos - cache) * 1000).reshape(n, t, 2, 4).min(axis=-1)
    return loads, gap


def scores(rep, *, meshes=None):
    """Summarize load and geometry separately. Gaps have positive sign in air."""
    clock = rep.interval
    body = clock(0, END)
    step = rep.factor
    t = rep.ticks()
    launch = rep.launch
    force = rep.contacts()
    tips = force[..., sensors.TIPS]
    values = hold_signals(tips[:, body], substeps=step)
    rise = clock(RISE.start, RISE.stop)
    grouped = force[..., : len(PATCHES)] @ sensors.GROUPS
    guide = grouped[:, clock(grip.START, CUP_END), 0]
    values.update(
        guide_signals(
            guide.sum(-1),
            guide[..., REGIONS.index("ring")],
            guide[..., REGIONS.index("little")],
            substeps=step,
            include_peak=True,
        )
    )
    carrying = rise_signals(grouped[:, rise], substeps=step)
    for key in ("left_single_ms", "right_single_ms", "min_hand_n"):
        values[key] = carrying[key]
    guard = sensors.housing_gap_mm(rep.model, rep.states, rep.readings)
    forces = force[..., len(PATCHES) :]
    patch = force[..., : len(PATCHES)]
    if np.any(patch[:, clock(CUP_END, END)] > 1.0e-6):
        raise ArithmeticError("Hand contact after the throw")
    gap = guard.min(axis=-1)
    requests = sensors.effort_ratio(rep.model, rep.states, rep.actions)
    peak = requests.max(axis=-1)
    v = np.abs(rep.states[:, :, 50:79] / SPEED)
    vel, dist = sensors.tip_motion(rep.model, rep.readings)
    if np.any(dist[tips > 1.0e-6] > 1.0e-8):
        raise ArithmeticError("Positive normal load on a separated fingertip")
    sliding = np.linalg.norm(vel, axis=-1)
    shooting = clock(RISE.start, PUSH[1])
    pair = tips[:, shooting, 1, :2]
    travel = (sliding[:, shooting, 1, :2] * (pair > THRESHOLD_N)).sum(axis=1) * (
        1000 * DT / step
    )
    loads, sole_gap = sole_load(rep)
    stance = clock(grip.START, END)
    values.update(
        queue=launch["lag"],
        last_tick=np.where(patch.sum(axis=(2, 3)) > 1.0e-6, t, -1.0).max(axis=1),
        peak_tip_n=tips.max(axis=(1, 2, 3)),
        peak_digit_n=grouped[..., :-1].max(axis=(1, 2, 3)),
        rise_index_mm=dist[:, rise, 1, 0].max(axis=1) * 1000,
        pair_gap_mm=dist[:, shooting, 1, :2].max(axis=(1, 2)) * 1000,
        pair_travel_mm=travel.max(axis=1),
        pair_speed_mm_s=1000
        * (sliding[:, shooting, 1, :2] * pair).sum(axis=(1, 2))
        / np.maximum(pair.sum(axis=(1, 2)), 1.0e-12),
        guard_n=forces.max(axis=(1, 2, 3)),
        guard_mm=gap.min(axis=1),
        guard_tick=t[gap.argmin(axis=1)],
        arm_mm=sensors.arm_gaps_mm(rep.readings[:, :, : -6 * len(SOLES)]).min(
            axis=(1, 2)
        ),
        foot_n=loads[:, stance].min(axis=(1, 2)),
        sole_gap_mm=sole_gap[:, stance].max(axis=(1, 2)),
        demand=peak.max(axis=1),
        motor=requests.max(axis=1).argmax(axis=1),
        demand_tick=t[peak.argmax(axis=1)],
        speed=v.max(axis=(1, 2)),
        error_mm=np.linalg.norm(launch["crossing"] - launch["target"], axis=1) * 1000,
        swept_mm=np.array([free_gap(r) for r in launch]),
    )
    if meshes is not None:
        values.update(surface(rep, meshes))
    out = np.empty(len(launch), dtype=[(key, "<f8") for key in values])
    for name, value in values.items():
        if value.shape != out.shape or not np.isfinite(value).all():
            raise ArithmeticError(f"Invalid hold measurement {name}")
        out[name] = value
    return out
