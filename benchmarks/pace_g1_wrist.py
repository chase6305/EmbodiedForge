"""Pace a full contact replay and verify against a synchronous reference."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np
from fit_g1_wrist_feedback import (
    Experiment,
    WristPolicy,
    WristShot,
    compensated,
    load_pulses,
    load_settings,
    read_checked,
    simulate,
    trials,
)
from g1_wrist_feedback import READOUT, STEPS

from embodiedforge.basketball.court import NQ
from embodiedforge.basketball.scene import DT

PERIOD = round(DT * 1e9)


class Paced:
    """Timestamp command calculation, including the completed sensor pair."""

    def __init__(self, controller):
        self.controller = controller
        self.times = np.empty((STEPS, 2), dtype=np.int64)
        self.origin = None

    def start(self, tick):
        if tick == 0:
            self.origin = perf_counter_ns()
        remaining = self.origin + PERIOD * tick - perf_counter_ns()
        if remaining > 0:
            sleep(remaining * 1e-9)
        self.times[tick, 0] = perf_counter_ns() - self.origin

    def observe_tips(self, tick, pair):
        # The arm encoder history extends beyond the fingertip prefix.
        if tick > READOUT:
            return
        self.start(tick)
        self.controller.observe_tips(tick, pair)

    def step(self, tick, ball, joints):
        if not 0 < tick <= READOUT:
            self.start(tick)
        value = self.controller.step(tick, ball, joints)
        self.times[tick, 1] = perf_counter_ns() - self.origin
        return value

    @property
    def finished(self):
        return self.controller.finished


class PacedShot(WristShot):
    def __init__(self, *args, pool, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool = pool

    def controller(self, target, *, inference_executor=None):
        self.clock = Paced(super().controller(target, inference_executor=self.pool))
        return self.clock


def check_deferred(paced, full, substeps):
    """Compare the complete robot and the ball up to its first net interaction."""
    result, trace, hand = paced
    other, arena, replay = full
    for key in (
        "commands_sha256",
        "release_ms",
        "made",
        "rim_contact",
        "board_contact",
    ):
        if result[key] != other[key]:
            raise ArithmeticError(f"Deferred net replay differs on {key}")
    np.testing.assert_array_equal(hand.targets, replay.targets)
    for key in ("angle", "torque"):
        np.testing.assert_allclose(
            getattr(hand, key), getattr(replay, key), rtol=0, atol=1e-7
        )
    first = other["net"]["first_contact_s"]
    # Include the incoming pose on the first contact step. Afterwards the
    # net is expected to alter the ball velocity, but never the robot.
    count = len(trace.states) if first is None else round(first * substeps / DT) + 1
    if not trace.release < count <= len(trace.states):
        raise ArithmeticError("Unexpected net contact time")
    delta = abs(trace.states - arena.states)
    errors = dict(
        robot_qpos=float(delta[:, :36].max()),
        robot_qvel=float(delta[:, NQ : NQ + 35].max()),
        ball_qpos=float(delta[:count, 36:NQ].max()),
        ball_qvel=float(delta[:count, NQ + 35 :].max()),
    )
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > 1e-7:
        raise ArithmeticError(f"Trajectory mismatch in deferred replay: {errors}")
    return dict(
        errors=errors,
        first_contact_s=first,
        made=other["made"],
        cleared=other["net"]["cleared_below_net"],
        states_sha256=other["states_sha256"],
    )


def profile(experiment, policy, case, pool, *, net, defer=False):
    if net and defer:
        raise ValueError("Cannot defer a net already in the paced scene")
    style, left, t, f = case
    distance = t["spot"]["distance"]
    action = policy.bind(style, distance, t["delay"], left, protect=True)
    offset = load_pulses(load_settings(style, distance) @ policy.load)
    reference, _, hand = experiment.run(case, action, net=net, finger_offset=offset)
    actor = PacedShot(
        experiment.base, experiment.tables[style], pool=pool, left=left, policy=action
    )
    coeff = compensated(experiment.original, experiment.delay, distance, t["delay"])
    r, trace, actual = simulate(actor, t, f, coeff, net=net, finger_offset=offset)
    for key in ("commands_sha256", "states_sha256"):
        if r[key] != reference[key]:
            raise ArithmeticError(f"Paced and reference replay disagree on {key}")
    for field in ("targets", "angle", "torque"):
        np.testing.assert_array_equal(getattr(hand, field), getattr(actual, field))
    extra = {}
    if defer:
        begin = perf_counter_ns()
        full = experiment.run(case, action, net=True, finger_offset=offset)
        extra["deferred_ns"] = perf_counter_ns() - begin
        extra["arena"] = check_deferred((r, trace, actual), full, f)
    return timing(actor.clock, case, r, net, extra)


def timing(clock, case, r, net, extra):
    style, left, t, f = case
    start, end = clock.times.T
    compute = end - start
    late = end - (np.arange(STEPS) + 1) * PERIOD
    return dict(
        style=style,
        net=net,
        left=left,
        substeps=f,
        delay=t["delay"],
        states_sha256=r["states_sha256"],
        commands_sha256=r["commands_sha256"],
        steps=STEPS,
        period_ns=PERIOD,
        readout_ns=int(compute[READOUT]),
        max_compute_ns=int(compute.max()),
        compute_overruns=int((compute > PERIOD).sum()),
        late_commands=int((late > 0).sum()),
        late_through_release=int((late[: int(np.ceil(r["release_ms"] / 2))] > 0).sum()),
        peak_late_tick=int(late.argmax()) if late.max() > 0 else None,
        max_late_ns=int(max(late.max(), 0)),
        elapsed_ns=int(end[-1]),
        **extra,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "policy", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--index", type=int, choices=range(512), metavar="0..511")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument(
        "--defer-net",
        action="store_true",
        help="Pace without the net and verify a full arena replay afterwards",
    )
    scene.add_argument(
        "--no-net",
        action="store_true",
        help="Profile the original court without the flexible net",
    )
    args = parser.parse_args()
    experiment = Experiment(args.bundle, args.models, args.queue)
    policy = WristPolicy(read_checked(args.policy, experiment))
    cases = list(trials("far"))
    # One complete 3.2 m block includes four styles, two hands, both clocks.
    selection = range(16) if args.index is None else [args.index]
    with args.output.open("x") as file, ThreadPoolExecutor(max_workers=1) as pool:
        for i in selection:
            stats = profile(
                experiment,
                policy,
                cases[i],
                pool,
                net=not (args.no_net or args.defer_net),
                defer=args.defer_net,
            )
            print(json.dumps(dict(i=i, **stats)), file=file, flush=True)
