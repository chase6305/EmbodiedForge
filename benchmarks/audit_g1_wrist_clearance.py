"""Replay paired G1 pickup measurements at two known wrist-plate collisions.

Only the initial support policy is active here. Both columns receive the
same noisy encoder means and run until just before the next queued lift.
Each incoming contact sensor is checked against mj_contactForce on the
same state. The distances refer to rigid guards, not the palm or rubber.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_support_gradient import snapshots
from g1_ball_trials import delayed_lift
from g1_catch_cases import readings
from g1_lift_loss import prefix
from g1_lift_readout import load_weights, support_delta, support_window
from g1_support_cases import (
    OFFSETS,
    STRESS_LAG,
    STRESS_NOISE,
    STRESS_OFFSET,
    STRESS_SEED,
    perturb,
)
from g1_support_sensors import (
    GUARDS,
    TIPS,
    housing_gap_mm,
    instrumented,
    patch_forces,
)
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PROFILE = 90
DELAY = 10
SIGMA = 0.000226
SEED = 17892593
SHIFT = perturb(PROFILE, -1.5, stress=True)
RADIUS = BALL_RADIUS + SHIFT[0] * 0.001
WINDOW = grip.PREPARED_SUPPORT
# The same contact set was used to develop the correction. These sensor
# draws test a regression and must not be counted as held-out trials.
CASES = (("left", 4, 258), ("right", 6, 204))
# Profiles, radius shifts in mm and reset slots in the development sweep.
CLOCK_CASES = ((107, 1.5, 24), (80, -1.5, 24), (66, -1.5, 26))


@dataclass(frozen=True)
class WristTrace:
    start: int
    side: str
    poses: np.ndarray
    gap: np.ndarray
    normal: np.ndarray
    tips: np.ndarray
    minimum: np.ndarray
    peak: np.ndarray
    radius: float = RADIUS
    factor: int = 1
    delay: int = DELAY
    profile: int = PROFILE
    caption: str | None = None

    def time_ms(self, index):
        return (self.start + index) * (DT * 1000 / self.factor)

    @property
    def focus(self):
        # A regression can first appear in either column. The curves and
        # both cameras must stop on the same incoming tick.
        if self.normal.max() > 1e-6:
            return int(self.normal.max(axis=0).argmax())
        return int(self.gap.min(axis=0).argmin())


def verify_guard(model, states, commands, index):
    """Measure a selected capsule independently of frame and force sensors."""
    data = mj.MjData(model)
    ball = model.geom("ball").id
    guard = model.geom(GUARDS[index]).id
    gap = np.empty(states.shape[:2])
    normal = np.zeros_like(gap)
    load = np.empty(6)
    for j, t in np.ndindex(gap.shape):
        state = states[j, t]
        data.time = state[0]
        data.qpos[:] = state[1 : 1 + model.nq]
        data.qvel[:] = state[1 + model.nq :]
        data.ctrl[:] = commands[j, t]
        mj.mj_forward(model, data)
        gap[j, t] = 1000 * mj.mj_geomDistance(model, data, guard, ball, 1.0, None)
        for k, contact in enumerate(data.contact):
            if set(contact.geom) == {guard, ball} and contact.efc_address >= 0:
                mj.mj_contactForce(model, data, k, load)
                normal[j, t] += load[0]
    return gap, normal


def replay(source, weights, case):
    side, offset, draw = case
    if len(weights) != 2 or any(support_window(w) != WINDOW for w in weights):
        raise ValueError("Expected two prequeued support calibrations")
    model = instrumented(source, PROFILE, SHIFT[0], SHIFT[1:])
    reset = (DELAY, *np.rint(OFFSETS[offset] * 1000).astype(int))
    start, joints, base = prefix(model, reset, WINDOW)
    # The delay branch follows the zero-delay offsets in the original grid.
    seed = [SEED, PROFILE, len(OFFSETS) + offset]
    sensed = readings(joints, draw + 1, seed, SIGMA)[draw]
    stop = grip.LIFT.start - WINDOW.start
    u = np.tile(base[:stop], (2, 1, 1))
    for j, w in enumerate(weights):
        u[j, :, 12:] += support_delta(sensed, w)[:stop]
    initial = np.tile(np.r_[0.0, start], (2, 1))
    x, sensors = rollout.rollout(model, mj.MjData(model), initial, u)
    states = np.concatenate((initial[:, None], x[:, :-1]), axis=1)
    gap = housing_gap_mm(model, states, sensors)
    forces = patch_forces(sensors)
    loads = forces[..., len(PATCHES) :].reshape(gap.shape)
    i = GUARDS.index(contact_name(side, "plate_guard"))
    distance, force = verify_guard(model, states, u, i)
    np.testing.assert_allclose(distance, gap[..., i], rtol=0, atol=1e-7)
    np.testing.assert_allclose(force, loads[..., i], rtol=2e-6, atol=2e-6)
    trace = WristTrace(
        WINDOW.start + DELAY,
        side,
        states[:, :, 1 : 1 + model.nq],
        distance,
        force,
        forces[..., TIPS],
        gap.min((1, 2)),
        loads.max((1, 2)),
    )
    record = dict(
        side=side,
        offset_mm=list(map(int, reset[1:])),
        draw=draw,
        seed=seed,
        first_tick=trace.start,
        stop_exclusive=trace.start + stop,
        focus_tick=trace.start + trace.focus,
        plate_gap_mm_at_focus=distance[:, trace.focus].tolist(),
        plate_normal_n_at_focus=force[:, trace.focus].tolist(),
        min_plate_gap_mm=distance.min(1).tolist(),
        peak_plate_n=force.max(1).tolist(),
        min_guard_gap_mm=trace.minimum.tolist(),
        peak_guard_n=trace.peak.tolist(),
        weakest_at_focus_n=trace.tips[:, trace.focus].min((1, 2)).tolist(),
    )
    return trace, record


def replay_rise(source, rows, weights, profile, slot, side):
    """Replay one late wrist approach with the full original batch of sensors."""
    import g1_rise_cases as cases
    from g1_rise_design import START

    if rows is None:
        from g1_ball_trials import paired

        group = paired(source, profile, lift=weights[0])
        trial = cases.paired_group(group, profile)
    else:
        trial = cases.paired(rows, profile)
    model, initial, base, angles = cases.setup(
        source, trial, weights[0], 1, sensors=True
    )
    lag = int(trial.delay[slot])
    start, stop = START + lag, START + lag + 44
    controls, states, sensors = [], [], []
    for i, policy in enumerate(weights):
        u, path, raw, obs = cases.run(model, initial, base, trial, angles, policy, 1)
        if i == 0:
            np.testing.assert_array_equal(obs, angles)
            common = path[slot, :start].copy()
        else:
            np.testing.assert_array_equal(path[slot, :start], common)
        controls.append(u[slot, start:stop])
        states.append(path[slot, start - 1 : stop - 1])
        sensors.append(raw[slot, start:stop])
    x, raw = np.stack(states), np.stack(sensors)
    force = patch_forces(raw)
    gap = housing_gap_mm(model, x, raw)
    load = force[..., len(PATCHES) :].reshape(gap.shape)
    index = GUARDS.index(contact_name(side, "plate_guard"))
    distance, normal = verify_guard(model, x, np.stack(controls), index)
    np.testing.assert_allclose(distance, gap[..., index], rtol=0, atol=1e-7)
    np.testing.assert_allclose(normal, load[..., index], rtol=2e-6, atol=2e-6)
    radius = float(model.geom("ball").size[0])
    trace = WristTrace(
        start,
        side,
        x[:, :, 1 : model.nq + 1],
        distance,
        normal,
        force[..., TIPS],
        gap.min((1, 2)),
        load.max((1, 2)),
        radius=radius,
        delay=lag,
        profile=profile,
        caption=f"举球训练样本 {profile} / {slot}    同一段传感器读数",
    )
    k = trace.focus
    record = dict(
        side=side,
        profile=profile,
        slot=slot,
        offset_mm=(trial.positions[slot] * 1000).tolist(),
        shift=trial.shift.tolist(),
        dynamics=trial.dynamics.tolist(),
        sigma_rad=float(trial.sigma),
        radius_mm=radius * 1000,
        delay=lag,
        first_tick=start,
        stop_exclusive=stop,
        focus_tick=start + k,
        plate_gap_mm_at_focus=distance[:, k].tolist(),
        plate_normal_n_at_focus=normal[:, k].tolist(),
        min_guard_gap_mm=trace.minimum.tolist(),
        peak_guard_n=trace.peak.tolist(),
        weakest_at_focus_n=trace.tips[:, k].min((1, 2)).tolist(),
        plate_gap_mm=distance.tolist(),
        plate_normal_n=normal.tolist(),
        tip_n=trace.tips.tolist(),
    )
    return trace, record


RISE_TRIALS = ((342, 14, "left"), (2798, 16, "right"))
RISE_LABELS = ("原举球动作", "手腕调整后")


def compare_rise(source, previous, current):
    """Two training regressions, one on each wrist, including the motor queue."""
    import g1_rise_cases as cases
    from g1_lift_storage import verify_samples
    from g1_rise import load_update

    rows, _, info = cases.training(source, previous)
    weights, update = load_update(current, source, info["lift_sha256"])
    if update.get("pairs_sha256") != info["pairs_sha256"]:
        raise ValueError("Expected the original paired rise trials")
    trials = RISE_TRIALS
    if any(i >= len(rows) for i, _, _ in trials):
        raise ValueError("Missing wrist cases in the training split")
    traces, examples = zip(
        *(replay_rise(source, rows, weights, *case) for case in trials), strict=True
    )
    verify_samples(previous / "pairs.npy", info["pairs_sha256"])
    return dict(
        kind="g1-rise-wrist",
        development=True,
        court_sha256=info["court_sha256"],
        pairs_sha256=info["pairs_sha256"],
        rise_run_sha256=file_sha256(current / "run.json"),
        policies=[info["lift_sha256"], update["lift_sha256"]],
        labels=RISE_LABELS,
        dt=DT,
        examples=examples,
    ), traces


def replay_clock(source, weights, case, *, factor=4):
    """Recover a noisy wrist incident on the finer solver clock.

    The complete reset batch is required to reproduce the noise stream.
    Both columns observe the same first two closed joint windows. The
    motor queue advances once every 2 ms regardless of the solver clock.
    """
    profile, radius, slot = case
    shift = perturb(profile, radius, stress=True)
    if (
        factor not in (1, 2, 4)
        or len(weights) != 2
        or any(support_window(w) != WINDOW for w in weights)
    ):
        raise ValueError("Expected two prequeued pickups and a supported clock")
    model = instrumented(source, profile, radius, shift[1:])
    q, base = reference(model)
    model.opt.timestep = DT / factor
    lag = STRESS_LAG
    prefix = np.tile(np.r_[0.0, q, np.zeros(model.nv)], (len(lag), 1))
    prefix[:, 37:40] += STRESS_OFFSET
    u = delayed_lift(base, lag, None)[:, : WINDOW.readout]
    data = mj.MjData(model)
    path = rollout.rollout(model, data, prefix, u.repeat(factor, axis=1))[0]
    seed = STRESS_SEED + profile
    measured = grip.measure(
        path[:, factor - 1 :: factor, 8:37],
        first_step=1,
        sigma=STRESS_NOISE,
        seed=seed,
        windows=WINDOW.windows,
    )
    stop = int(grip.LIFT.start + lag[slot])
    commands = np.stack(
        [
            delayed_lift(base, lag, None, support=support_delta(measured, w))[
                slot, :stop
            ]
            for w in weights
        ]
    ).repeat(factor, axis=1)
    x, y = rollout.rollout(model, data, prefix[slot], commands)
    start = np.tile(prefix[slot], (2, 1, 1))
    states = np.concatenate((start, x[:, :-1]), axis=1)
    sensors = patch_forces(y)
    gap = housing_gap_mm(model, states, y)
    guards = sensors[..., len(PATCHES) :].reshape(gap.shape)
    part = GUARDS.index(contact_name("right", "plate_guard"))
    distance, normal = verify_guard(model, states, commands, part)
    np.testing.assert_allclose(distance, gap[..., part], atol=1e-7, rtol=0)
    np.testing.assert_allclose(normal, guards[..., part], atol=2e-6, rtol=2e-6)
    if guards[0].max() <= 1e-6 or guards[0].max() != guards[0, :, part].max():
        raise ValueError("The reference does not reproduce the right plate contact")
    center = int(normal.max(axis=0).argmax())
    first = max(0, center - 14 * factor)
    last = min(len(normal[0]), center + 14 * factor + 1)
    trace = WristTrace(
        first,
        "right",
        states[:, first:last, 1 : 1 + model.nq],
        distance[:, first:last],
        normal[:, first:last],
        sensors[:, first:last, :, TIPS],
        gap.min((1, 2)),
        guards.max((1, 2)),
        radius=BALL_RADIUS + radius * 0.001,
        factor=factor,
        delay=int(lag[slot]),
        profile=profile,
    )
    return trace, dict(
        profile=profile,
        slot=slot,
        side=trace.side,
        radius_mm=trace.radius * 1e3,
        pad_shifts=shift[1:].tolist(),
        delay=trace.delay,
        offset_mm=(STRESS_OFFSET[slot] * 1000).tolist(),
        seed=seed,
        first_tick=first,
        stop_exclusive=last,
        focus_tick=center,
        focus_ms=trace.time_ms(trace.focus),
        peak_plate_n=normal.max(1).tolist(),
        plate_gap_mm_at_focus=distance[:, center].tolist(),
        plate_normal_n_at_focus=normal[:, center].tolist(),
        min_plate_gap_mm=distance.min(1).tolist(),
        min_guard_gap_mm=trace.minimum.tolist(),
        peak_guard_n=trace.peak.tolist(),
        weakest_at_focus_n=trace.tips[:, trace.focus].min((1, 2)).tolist(),
    )


def compare_clocks(source, previous, current):
    """Compare two lift.npz files on known 0.5 ms pickup stress cases."""
    paths = (previous, current)
    digests = list(map(file_sha256, paths))
    weights = list(map(load_weights, paths))
    for key in weights[0]:
        if key != "support_waves":
            np.testing.assert_array_equal(weights[0][key], weights[1][key])
    np.testing.assert_array_equal(
        weights[0]["support_waves"][:, : WINDOW.preset],
        weights[1]["support_waves"][:, : WINDOW.preset],
    )
    traces, cases = zip(
        *(replay_clock(source, weights, case) for case in CLOCK_CASES), strict=True
    )
    report = dict(
        kind="g1-wrist-clock",
        development=True,
        court_sha256=file_sha256(source),
        policies=digests,
        labels=["原托球动作", "多步长托球训练"],
        parts=GUARDS,
        sides=SIDES,
        dt=DT / 4,
        control_dt=DT,
        sigma_rad=STRESS_NOISE,
        examples=cases,
    )
    return report, traces


def caption(report):
    if report.get("interval_catch"):
        return "连续受力优化"
    if report.get("sustained_catch"):
        return "持续托球训练"
    if report.get("damped_catch"):
        return "缓冲接球训练"
    return f"托球训练第 {len(report['stages'])} 阶段"


def compare(source, previous, current):
    before, first, _ = snapshots(source, previous)
    after, second, _ = snapshots(source, current)
    if before["pairs_sha256"] != after["pairs_sha256"]:
        raise ValueError("Both support policies must use the same paired lifts")
    traces, reports = zip(
        *(replay(source, [first, second], case) for case in CASES), strict=True
    )
    result = dict(
        kind="g1-wrist-clearance",
        development=True,
        court_sha256=file_sha256(source),
        policies=[before["support_sha256"], after["support_sha256"]],
        labels=[caption(before), caption(after)],
        stages=[len(before["stages"]), len(after["stages"])],
        parts=GUARDS,
        sides=SIDES,
        dt=DT,
        profile=PROFILE,
        radius_mm=float(1000 * RADIUS),
        pad_shifts=SHIFT[1:].tolist(),
        sigma_rad=SIGMA,
        delay=DELAY,
        examples=reports,
    )
    return result, traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous", "current", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--refined",
        action="store_true",
        help="Compare two lift.npz files on fine-clock development cases",
    )
    parser.add_argument(
        "--rise",
        action="store_true",
        help="Compare original paired lifts with the late wrist correction",
    )
    args = parser.parse_args()
    if args.refined and args.rise:
        parser.error("Choose one wrist comparison")
    if args.output.exists():
        raise FileExistsError(args.output)
    compare_pair = (
        compare_rise if args.rise else compare_clocks if args.refined else compare
    )
    report, _ = compare_pair(args.source, args.previous, args.current)
    write_json(args.output, report)
