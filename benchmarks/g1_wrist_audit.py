"""Pair real ONNX wrist and parent actions on the same native pickup.

Simulation starts from rest. The support graph sees pose 36. The wrist
graph receives the resulting three complete windows. Each policy then
measures its own pose 132 and pose 212 before lifting and throwing. Check
all four commands on every inactive slot, including the delayed throw.
"""

import g1_support_sensors as sensors
import mujoco as mj
import numpy as np
from fit_g1_near_reach import free_gap
from fit_g1_wrist import sensor
from g1_ball_trials import delayed_lift
from g1_substep_trials import LAUNCH_FORMAT, annotate
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.finger_loads import LIFT, PUSH, THRESHOLD_N, sustained
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import SPEED

FIELDS = (
    "pickup_mm",
    "pickup_guard_n",
    "gap_mm",
    "guard_n",
    "six_n",
    "pair_n",
    "support_ms",
    "speed",
    "push_n",
    "peak_tip_n",
    "demand",
    "error_mm",
    "swept_mm",
)
SUMMARY = np.dtype(
    [("active", "?"), ("pulse_rad", "f8"), *((key, "f8", (2,)) for key in FIELDS)]
)


SURFACE_FIELDS = ("left_shell_mm", "right_shell_mm", "shell_mm", "shell_tick")
SURFACE = np.dtype(SUMMARY.descr + [(key, "f8", (2,)) for key in SURFACE_FIELDS])


def surface_distance(model, meshes, initial, lag, path, raw, trace, pressure):
    """Minimum signed distances on every simulated tick up to release.

    Include the queue from rest, then the policy's own launch rollout.
    Padding repeats the initial pose. Both arrays refer to the incoming
    state, before that tick's motor impulse. Ticks include motor delay.
    """
    from g1_wrist_mesh import from_sensors

    j = np.arange(len(lag))[:, None]
    first = lag.max() - lag
    t = np.maximum(np.arange(grip.START + lag.max())[None] - first[:, None], 0)
    pre = np.concatenate((initial[:, None], path), axis=1)
    release = pre[np.arange(len(lag)), grip.START + lag]
    states = np.concatenate((pre[j, t], release[:, None], trace[:, :-1]), axis=1)
    sensors = np.concatenate((raw[j, t], pressure), axis=1)
    if states.shape[:2] != sensors.shape[:2]:
        raise ValueError("Misaligned wrist poses and frame sensors")
    centers = from_sensors(model, states, sensors)
    radius = float(model.geom("ball").size[0])
    gap = np.stack(
        [w.nearest(centers[:, :, i], radius)[0] for i, w in enumerate(meshes)], axis=2
    )
    side = np.nanmin(gap, axis=1)
    tick = np.nanargmin(gap.reshape(len(gap), -1), axis=1) // len(meshes)
    return dict(
        left_shell_mm=side[:, 0],
        right_shell_mm=side[:, 1],
        shell_mm=side.min(1),
        shell_tick=np.maximum(tick - first, 0),
    )


def metrics(model, initial, commands, lag, path, raw, launch, values):
    count = len(lag)
    j = np.arange(count)[:, None]
    time = np.arange(grip.START)[None] + lag[:, None]
    states = np.concatenate([initial[:, None], path[:, :-1]], axis=1)[j, time]
    reports = raw[j, time]
    gap = sensors.housing_gap_mm(model, states, reports)
    pressure = sensors.patch_forces(reports)
    forces = np.concatenate((pressure, sensors.patch_forces(launch)), axis=1)
    tips = forces[:, :, :, sensors.TIPS]
    support = sustained(tips[:, LIFT].min((2, 3)))
    guards = forces[..., len(PATCHES) :]
    pickup = slice(0, grip.LIFT.start)
    requests = sensors.effort_ratio(model, states, commands[j, time])
    return dict(
        pickup_mm=gap[:, pickup].min((1, 2)),
        pickup_guard_n=guards[:, pickup].max((1, 2, 3)),
        gap_mm=gap.min((1, 2)),
        guard_n=guards.max((1, 2, 3)),
        six_n=support["best_150ms_floor_n"],
        support_ms=support["longest_ms"],
        speed=np.maximum(
            np.abs(states[..., 50:79] / SPEED).max((1, 2)), values["speed"]
        ),
        pair_n=tips[:, 201:229, 1, :2].min((1, 2)),
        push_n=tips[:, PUSH[0] : PUSH[1], 1, :2].min((1, 2)),
        peak_tip_n=tips.max((1, 2, 3)),
        demand=np.maximum(requests.max((1, 2)), values["demand"].max(1)),
        error_mm=np.linalg.norm((values["crossing"] - values["target"]) * 1000, axis=1),
        swept_mm=np.array([free_gap(row) for row in values]),
    )


def batch(source, actors, trial, *, expected=None, slots=None, meshes=None):
    old, new = actors
    spec = trial.shift
    model = sensors.instrumented_profile(source, trial.dynamics, spec[0], spec[1:])
    sim = mj.MjData(model)
    if slots is None:
        slots = np.arange(len(trial.delay))
    read = sensor(trial, slots)
    lag = trial.delay[slots]
    target = trial.targets[slots]
    initial, base = _initial(model, trial.positions[slots])

    def apply(commands):
        return rollout.rollout(model, sim, initial, commands)

    window = grip.PREPARED_SUPPORT
    first = base[np.maximum(0, np.arange(window.readout)[None, :] - lag[:, None])]
    observed = read(apply(first)[0], window.windows)
    support = np.stack([old.support_action(x) for x in observed])
    np.testing.assert_array_equal(
        support, np.stack([new.support_action(x) for x in observed])
    )
    support = support[:, :, 12:]

    def commands(wrist=None, lift=None):
        return delayed_lift(base, lag, lift, support=support, wrist=wrist)

    prefix = read(apply(commands()[:, : grip.WRIST.readout])[0], grip.WRIST.windows)
    np.testing.assert_array_equal(observed, prefix[:, : window.width])
    wrist = np.stack([new.wrist_action(x) for x in prefix])
    if np.any(wrist[:, :, : grip.WRIST.first_motor]):
        raise ArithmeticError("Wrist graph changed non-arm commands")
    rows = np.empty(len(lag), dtype=SUMMARY if meshes is None else SURFACE)
    rows["pulse_rad"] = abs(wrist).max((1, 2))
    rows["active"] = rows["pulse_rad"] > 0
    inactive = ~rows["active"]
    if expected is not None:
        np.testing.assert_array_equal(prefix, expected)
    launches = []
    prior = parent_path = parent_release = None
    for i, (actor, pulse) in enumerate(((old, None), (new, wrist[:, :, 12:]))):
        early = read(
            apply(commands(pulse)[:, : grip.LIFT.readout])[0], grip.LIFT.windows
        )
        np.testing.assert_array_equal(early[:, : grip.WRIST.width], prefix)
        lift = np.stack([actor.early_action(x) for x in early])[:, :, 12:]
        actions = commands(pulse, lift)
        if i == 1:
            np.testing.assert_array_equal(actions[inactive], prior[inactive])
        else:
            prior = actions
        path, raw = apply(actions)
        angles = read(path, grip.WINDOWS)
        np.testing.assert_array_equal(angles[:, : grip.EARLY_WIDTH], early)
        origin = path[np.arange(len(lag)), grip.START + lag - 1]
        release = np.stack([actor(x) for x in np.column_stack((target, angles))])
        if i == 1:
            np.testing.assert_array_equal(path[inactive], parent_path[inactive])
            np.testing.assert_array_equal(release[inactive], parent_release[inactive])
        else:
            parent_path = path
            parent_release = release
        trace, pressure = rollout.rollout(model, sim, origin, release)
        values = np.zeros(len(lag), dtype=LAUNCH_FORMAT)
        for key, v in dict(
            angles=angles,
            lag=lag,
            target=target,
            dynamic=trial.dynamics,
            shift=trial.shift,
            offset=trial.positions[slots],
        ).items():
            values[key] = v
        annotate(model, origin, release, trace, 1, values)
        for name, v in metrics(
            model, initial, actions, lag, path, raw, pressure, values
        ).items():
            rows[name][:, i] = v
        if meshes is not None:
            # Inactive rows have bitwise equal complete paths and commands.
            use = np.flatnonzero(rows["active"]) if i else np.arange(len(lag))
            if i:
                for name in SURFACE_FIELDS:
                    rows[name][inactive, 1] = rows[name][inactive, 0]
            if len(use):
                surface = surface_distance(
                    model,
                    meshes,
                    initial[use],
                    lag[use],
                    path[use],
                    raw[use],
                    trace[use],
                    pressure[use],
                )
                for name, value in surface.items():
                    rows[name][use, i] = value
        launches.append(values)
    np.testing.assert_array_equal(launches[0][inactive], launches[1][inactive])
    for field in rows.dtype.names[2:]:
        x = rows[field]
        if not np.isfinite(x).all():
            raise ArithmeticError("Non-finite wrist measurement")
        np.testing.assert_array_equal(x[inactive, 0], x[inactive, 1])
    return rows, launches


def summary(values):
    result = dict(
        shots=len(values),
        active=int(values["active"].sum()),
        inactive_equal=int((~values["active"]).sum()),
        peak_pulse_rad=float(values["pulse_rad"].max()),
    )
    for i, k in enumerate(("previous", "current")):
        x = {name: values[name][:, i] for name in FIELDS}
        result[k] = dict(
            housing_contacts=int((x["guard_n"] > 1.0e-6).sum()),
            min_clearance_mm=float(x["gap_mm"].min()),
            peak_guard_n=float(x["guard_n"].max()),
            weak_early=int((x["six_n"] <= THRESHOLD_N).sum()),
            min_support_ms=float(x["support_ms"].min()),
            max_speed=float(x["speed"].max()),
            speed_limit=int((x["speed"] >= 1).sum()),
            min_six_n=float(x["six_n"].min()),
            min_push_n=float(x["push_n"].min()),
            peak_tip_n=float(x["peak_tip_n"].max()),
            both_tips=int((x["pair_n"] > THRESHOLD_N).sum()),
            weak_push=int((x["push_n"] <= THRESHOLD_N).sum()),
            max_demand=float(x["demand"].max()),
            saturation=int((x["demand"] >= 1).sum()),
            mean_error_mm=float(x["error_mm"].mean()),
            max_error_mm=float(x["error_mm"].max()),
            min_swept_mm=float(x["swept_mm"].min()),
            predicted_contacts=int((x["swept_mm"] <= 0).sum()),
        )
        if "shell_mm" in values.dtype.names:
            gap = values["shell_mm"][:, i]
            result[k].update(
                min_shell_mm=float(gap.min()),
                shell_overlaps=int((gap <= 0).sum()),
                min_left_shell_mm=float(values["left_shell_mm"][:, i].min()),
                min_right_shell_mm=float(values["right_shell_mm"][:, i].min()),
            )
    return result
