"""Replay the simulated palm controller on a 2 ms clock and check determinism."""

import argparse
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


def profile(exp, policy, case, pool, *, overlap=False):
    """Pace without the flexible net, then replay the same case in the arena."""
    _, _, t, f = case
    offsets = fit.wrist.inputs(case) @ policy.load
    parent = policy.parent
    ref, _, hand = fit.run(exp, parent, case, offsets, correction=policy.correct)
    actor, actual = cup.prepare(
        exp,
        parent,
        case,
        offsets,
        policy.correct,
        shot_type=partial(TimedShot, pool=pool, overlap=overlap),
    )
    r, tr = fit.wrist.court.shoot(
        actor, t, f, court="original", record=True, fingers=actual
    )
    for key in ("states_sha256", "commands_sha256"):
        if r[key] != ref[key]:
            raise ArithmeticError(f"Timed replay mismatch on {key}")
    for key in ("targets", "angle", "torque"):
        np.testing.assert_array_equal(getattr(hand, key), getattr(actual, key))
    begin = perf_counter_ns()
    full = fit.evaluate(exp, parent, policy, case, "cup")
    elapsed = perf_counter_ns() - begin
    arena = pace.check_deferred((r, tr, actual), full, f)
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
    args = parser.parse_args()
    exp = fit.wrist.Experiment(args.bundle, args.models, args.queue)
    policy = fit.load_policy(exp, args.wrist, args.policy)
    cases = list(fit.trials("far"))
    selection = range(16) if args.index is None else [args.index]
    with args.output.open("x") as file, ThreadPoolExecutor(max_workers=1) as pool:
        for i in selection:
            row = profile(exp, policy, cases[i], pool, overlap=args.overlap)
            print(json.dumps(dict(index=i, **row)), file=file, flush=True)
