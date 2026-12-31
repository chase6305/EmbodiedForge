"""Replay the simulated palm controller on a 2 ms clock and check determinism."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter_ns

import fit_g1_cup as fit
import g1_cup_feedback as cup
import numpy as np
import pace_g1_wrist as pace

FIRST = min(c - w + 1 for _, c, w in cup.PULSES + cup.PROTECTION)


class TimedSensors(pace.Paced):
    """Finish the frozen sensor prefix before the first nonzero arm correction."""

    def __init__(self, controller, executor=None):
        super().__init__(controller)
        self.executor = executor
        self.pending = None
        self.complete_ns = None
        self.wait_ns = 0

    def finish_prefix(self, pair):
        self.controller.observe_tips(cup.READOUT, pair)
        if self.controller.offset[:FIRST].any():
            raise ArithmeticError("Unexpected early correction")
        return perf_counter_ns() - self.origin

    def observe_palm(self, tick, value):
        if tick <= cup.READOUT:
            self.start(tick)
            self.controller.observe_palm(tick, value)

    def observe_tips(self, tick, pair):
        if tick < cup.READOUT:
            self.controller.observe_tips(tick, pair)
        elif tick == cup.READOUT:
            if self.executor is None:
                self.complete_ns = self.finish_prefix(pair)
            else:
                self.pending = self.executor.submit(self.finish_prefix, pair.copy())

    def step(self, tick, ball, joints):
        if not 0 < tick <= cup.READOUT:
            self.start(tick)
        # The worker only touches the frozen pressure/encoder history and
        # the residual. Until FIRST, the base controller runs independently.
        controller = self.controller
        if self.pending is not None:
            if tick < FIRST:
                controller = controller.original
            else:
                begin = perf_counter_ns()
                self.complete_ns = self.pending.result()
                self.wait_ns = perf_counter_ns() - begin
                self.pending = None
        result = controller.step(tick, ball, joints)
        self.times[tick, 1] = perf_counter_ns() - self.origin
        return result


class TimedShot(cup.CupShot):
    def __init__(self, *args, pool, overlap, **kwargs):
        self.pool = pool
        self.overlap = overlap
        super().__init__(*args, **kwargs)

    def controller(self, target, *, inference_executor=None):
        self.clock = TimedSensors(
            super().controller(target, inference_executor=self.pool),
            self.pool if self.overlap else None,
        )
        return self.clock


def profile(
    exp,
    policy,
    case,
    pool,
    *,
    overlap=False,
    passive=False,
    packet=None,
    mount=0,
    balance=False,
):
    """Pace without the flexible net, then replay the same case in the arena."""
    _, _, t, f = case
    offsets = fit.wrist.inputs(case) @ policy.load
    parent = policy.parent
    hand_options = {}
    if passive:
        import fit_g1_flex as flex

        hand_options = dict(
            finger_type=partial(flex.PassiveFingers, insert=flex.INSERT), steady=True
        )
    if mount:
        from fit_g1_seat import Mounted, mounts

        if not passive or packet is not None:
            raise ValueError("A mounted slide requires its own passive controller")
        hand_options["finger_type"] = partial(Mounted, config=list(mounts())[mount])
    if balance:
        from fit_g1_seat import support

        if mount != 9:
            raise ValueError("Balance pulse requires mount 9")
        hand_options["support_fn"] = support
    if packet is not None:
        hand_options["packet"] = packet
    ref, _, hand = fit.run(
        exp, parent, case, offsets, correction=policy.correct, **hand_options
    )
    actor, actual = cup.prepare(
        exp,
        parent,
        case,
        offsets,
        policy.correct,
        shot_type=partial(TimedShot, pool=pool, overlap=overlap),
        **hand_options,
    )
    r, tr = fit.wrist.court.shoot(
        actor, t, f, court="original", record=True, fingers=actual
    )
    for key in ("states_sha256", "commands_sha256"):
        if r[key] != ref[key]:
            raise ArithmeticError(f"Timed replay mismatch on {key}")
    for key in ("targets", "angle", "torque"):
        np.testing.assert_array_equal(getattr(hand, key), getattr(actual, key))
    if passive:
        np.testing.assert_array_equal(hand.travel, actual.travel)
    begin = perf_counter_ns()
    full = fit.run(
        exp, parent, case, offsets, correction=policy.correct, net=True, **hand_options
    )
    elapsed = perf_counter_ns() - begin
    arena = pace.check_deferred((r, tr, actual), full, f)
    if passive:
        np.testing.assert_allclose(actual.travel, full[2].travel, atol=1e-7, rtol=0)
        arena["slider_sha256"] = hashlib.sha256(full[2].travel.tobytes()).hexdigest()
    clock = actor.clock
    diagnostics = dict(
        deferred_ns=elapsed,
        arena=arena,
        overlap=overlap,
        compute_peak_tick=int(np.argmax(clock.times[:, 1] - clock.times[:, 0])),
        readout_late=bool(
            clock.times[cup.READOUT, 1] > (cup.READOUT + 1) * pace.PERIOD
        ),
        prefix_ns=int(clock.complete_ns - clock.times[cup.READOUT, 0]),
        reserve_ns=FIRST * pace.PERIOD - clock.complete_ns,
        join_ns=clock.wait_ns,
    )
    return pace.timing(clock, case, r, False, diagnostics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "policy", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--index", type=int, choices=range(512), metavar="0..511")
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="Finish tactile feedback on the inference worker before the first correction",
    )
    parser.add_argument(
        "--flex",
        type=Path,
        help="Passive slide predictor paired with the positional cup policy",
    )
    parser.add_argument(
        "--flex-repair",
        type=Path,
        help="Time a simulated flagged outage on the sensor suite with --flex",
    )
    parser.add_argument(
        "--mount",
        type=int,
        choices=(0, 9, 90),
        default=0,
        help="Pair --flex with the specified passive mount",
    )
    parser.add_argument(
        "--balance",
        action="store_true",
        help="Time near high arcs on mount 9 with the revised support pulse",
    )
    args = parser.parse_args()
    if args.balance and args.mount != 9:
        parser.error("--balance requires mount 9")
    if args.mount and (args.flex is None or args.flex_repair is not None):
        parser.error("Mount 9 or 90 requires --flex and does not support --flex-repair")
    if args.flex_repair is not None and (
        args.flex is None or (args.index is not None and args.index >= 384)
    ):
        parser.error("--flex-repair requires --flex and a sensor index in 0..383")
    exp = fit.wrist.Experiment(args.bundle, args.models, args.queue)
    policy = fit.load_policy(exp, args.wrist, args.policy)
    if args.flex is not None:
        if args.mount:
            import fit_g1_seat

            policy = fit_g1_seat.load(policy, args.policy, args.flex, args.mount)
        else:
            from fit_g1_flex import load

            policy = load(policy, args.policy, args.flex)
    if args.flex_repair is not None:
        from audit_g1_cup_packets import perturb
        from fit_g1_flex import read

        repair = read(args.flex_repair, args.flex)
        cases = list(fit.wrist.trials("sensors"))
    else:
        cases = list(fit.trials("close" if args.balance else "far"))
    selection = range(16) if args.index is None else [args.index]
    with args.output.open("x") as file, ThreadPoolExecutor(max_workers=1) as pool:
        for i in selection:
            sensor = {}
            packet = None
            if args.flex_repair is not None:
                packet = partial(
                    perturb, index=i, mode="repair", repair=repair, stats=sensor
                )
            row = profile(
                exp,
                policy,
                cases[i],
                pool,
                overlap=args.overlap,
                passive=args.flex is not None,
                packet=packet,
                mount=args.mount,
                balance=args.balance,
            )
            if args.mount:
                row.update(mount=args.mount, balance=args.balance)
            if packet is not None:
                row.update(suite="sensors", sensor=sensor)
            print(json.dumps(dict(index=i, **row)), file=file, flush=True)
