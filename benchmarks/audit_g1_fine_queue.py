"""Simulate missing joint targets in an otherwise fixed 6 ms motor queue.

The ONNX controller keeps sampling its simulated encoders at 500 Hz. A
missing message has no payload in the queue. At the actuator, compare
holding the preceding target with interpolating using messages that were
already buffered before this tick. This is a fault-injection study, not
a model of measured OS lateness or a hardware control interface.
"""

import argparse
import json
import math
from collections import deque
from pathlib import Path

import audit_g1_fine_arena as arena
import audit_g1_substeps as court
import mujoco as mj
import numpy as np
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

QUEUE = 3
METHODS = ("hold", "linear")
FACTORS = (2, 4)
# First use of each learned feedback and key phases of lift, drive and separation.
STARTS = (44, 60, 88, 112, 140, 176, 196, 220, 232, 240, 246, 252, 258, 262, 265)


class TargetQueue:
    """Apply one target per tick. The first pose initializes the buffer."""

    def __init__(self, method):
        if method not in METHODS:
            raise ValueError("Unknown gap handling method")
        self.method = method
        self.last = None
        self.pending = deque()

    def push(self, target):
        if target is not None:
            target = np.array(target, dtype=np.float64, copy=True)
            if target.shape != (29,) or not np.isfinite(target).all():
                raise ValueError("Expected a finite 29-joint target")
        if self.last is None:
            if target is None:
                raise ValueError("Missing first pose")
            self.last = target
            self.pending.extend([target] * QUEUE)
        due = self.pending.popleft()
        if due is not None:
            self.last = due
        elif self.method == "linear":
            # The queue contains only two *previously received* messages.
            # For a burst of two, advance by 1/3 and then 1/2 of the remaining gap.
            for distance, anchor in enumerate(self.pending, 1):
                if anchor is not None:
                    self.last = self.last + (anchor - self.last) / (distance + 1)
                    break
        self.pending.append(target)
        return self.last.copy()


class QueuedControl:
    def __init__(self, controller, method, missing):
        self.source = controller
        self.queue = TargetQueue(method)
        self.missing = missing

    @property
    def finished(self):
        return self.source.finished

    def step(self, tick, frame, joints):
        target = self.source.step(tick, frame, joints)
        return self.queue.push(None if tick in self.missing else target)


class Transport:
    """Wrap a frozen deployment, without reading future commands or poses."""

    def __init__(self, actor, method, start, length):
        self.actor = actor
        self.form = actor.form
        self.model = actor.model
        self.method = method
        self.missing = range(start, start + length)

    def controller(self, target):
        return QueuedControl(self.actor.controller(target), self.method, self.missing)


def shoot(actor, trial, factor, method, start, length):
    if trial["delay"] != 0 or factor not in FACTORS:
        raise ValueError("Expected fine steps without an additional court queue")
    if (
        type(start) is not int
        or type(length) is not int
        or length not in (0, 1, 2)
        or not 1 <= start <= court.STEPS - QUEUE - length
    ):
        raise ValueError("Invalid loss interval")
    wrapped = Transport(actor, method, start, length)
    shot, trace = court.shoot(wrapped, trial, factor, court="arena", record=True)
    # The transport already applied the entire delay. Re-align the contact
    # windows to that same delay, without introducing a second command queue.
    contact = court.contact_metrics(trace.regions, trace.tips, QUEUE, factor)
    hold = contact["hold"]
    slip = arena.measured(trace, QUEUE, factor)
    return dict(
        spot=trial["spot"]["name"],
        factor=factor,
        method=method,
        start=start if length else None,
        length=length,
        commands=shot["commands_sha256"],
        states=shot["states_sha256"],
        made=shot["made"],
        swish=shot["swish"],
        cleared=shot["net"]["cleared_below_net"],
        rim=shot["rim_contact"],
        demand=shot["peak_demand_fraction"],
        speed=shot["speed_fraction"],
        foot_n=shot["min_foot_load_n"],
        guard_n=shot["peak_guard_n"],
        collision=any(
            shot[k] for k in ("body_ball_contact", "body_floor_contact", "self_contact")
        ),
        guide=contact["guide_recontacts"],
        six_n=hold["six_n"],
        pair_n=hold["pair_n"],
        pair_missing_ms=hold["pair_missing_ms"],
        slip_mm=slip["through_release_mm"],
        radial_mm=None
        if shot["free_radial_cm"] is None
        else 10 * shot["free_radial_cm"],
        release_ms=contact["release_ms"],
    )


def summarize(rows):
    if not rows:
        raise ValueError("Expected a nonempty loss study")
    demand = [q["demand"] for q in rows]
    crossing = [q["radial_mm"] for q in rows if q["radial_mm"] is not None]
    return dict(
        shots=len(rows),
        **{
            k: sum(bool(q[k]) for q in rows)
            for k in ("made", "swish", "cleared", "rim", "guide", "collision")
        },
        unloaded=sum(q["foot_n"] <= court.EPS_N for q in rows),
        weak_six=sum(q["six_n"] <= THRESHOLD_N for q in rows),
        weak_pair=sum(q["pair_n"] <= THRESHOLD_N for q in rows),
        guards=sum(q["guard_n"] > court.EPS_N for q in rows),
        saturated=sum(v >= 1 - 1e-9 for v in demand),
        overspeed=sum(q["speed"] >= 1 for q in rows),
        max_demand=max(demand),
        free_crossings=len(crossing),
        mean_error_mm=math.fsum(crossing) / len(crossing) if crossing else None,
        max_error_mm=max(crossing, default=None),
        max_slip_mm=max(q["slip_mm"] for q in rows),
    )


def paired(rows):
    expected = tuple(
        (k["factor"], k["spot"], k["start"], k["length"]) for k in rows[::2]
    )
    if not expected or len(expected) != len(set(expected)):
        raise ValueError("Expected unique queue trials")
    for pair, meta in zip(
        zip(rows[::2], rows[1::2], strict=True), expected, strict=True
    ):
        for method, row in zip(METHODS, pair, strict=True):
            key = row["factor"], row["spot"], row["start"], row["length"]
            if row["method"] != method or key != meta:
                raise ValueError("Unmatched queue trials")
    return {method: summarize(rows[i::2]) for i, method in enumerate(METHODS)}


def run(model, reference, output, *, starts=STARTS, spots=None):
    script = Path(__file__)
    code = file_sha256(script)
    trials = list(court.sample(0, 0, False))
    names = [q["spot"]["name"] for q in trials]
    if spots is None:
        spots = names
    if (
        not starts
        or len(set(starts)) != len(starts)
        or not set(starts) <= set(STARTS)
        or not spots
        or len(set(spots)) != len(spots)
        or not set(spots) <= set(names)
    ):
        raise ValueError("Unexpected loss phases or spots")
    bundle = model / "deploy"
    frozen = model / "frozen.json"
    digest = file_sha256(frozen)
    identity = bundle_identity(bundle)
    manifest = json.loads(frozen.read_bytes())
    source = file_sha256(reference)
    check = json.loads(reference.read_bytes())
    if check.get("kind") == "g1-fine-arena":
        check = arena.fingerprints(check)
    if (
        manifest.get("kind") != "g1-fine-finish"
        or manifest["deploy"] != identity
        or manifest["simulation_only"] is not True
        or manifest["control_period_us"] != 2000
        or manifest["integration_us"] != [1000, 500]
        or digest != check["frozen"]
    ):
        raise ValueError("Expected a matching fine-step simulation and court recording")
    actor = Deployment(bundle)
    output.mkdir(parents=True, exist_ok=False)
    baseline = []
    rows = []
    data = output / "trials.jsonl"
    with data.open("x", encoding="utf8") as stream:
        for f in FACTORS:
            for trial, truth in zip(
                trials, check["records"][f"q{QUEUE}_s{f}"], strict=True
            ):
                if trial["spot"]["name"] not in spots:
                    continue
                nominal = shoot(actor, trial, f, "hold", 1, 0)
                if not truth or any(
                    nominal[k] != truth[k]
                    for k in ("spot", "commands", "states", "made", "swish", "cleared")
                ):
                    raise ValueError("Unmodified queue differs from the archived court")
                baseline.append(nominal)
                for start in starts:
                    for length in (1, 2):
                        for method in METHODS:
                            row = shoot(actor, trial, f, method, start, length)
                            stream.write(
                                json.dumps(row, separators=(",", ":"), allow_nan=False)
                                + "\n"
                            )
                            rows.append(row)
                stream.flush()
                print("verified", f, nominal["spot"], len(rows), flush=True)
    if (
        file_sha256(frozen) != digest
        or bundle_identity(bundle) != identity
        or file_sha256(reference) != source
        or file_sha256(script) != code
    ):
        raise ValueError("Simulation or reference changed during the run")
    scores = {
        str(n): paired([row for row in rows if row["length"] == n]) for n in (1, 2)
    }
    result = dict(
        kind="g1-queue-loss",
        simulation_only=True,
        mujoco=mj.__version__,
        frozen=digest,
        reference=source,
        script_sha256=code,
        control_period_us=2000,
        queue_ticks=QUEUE,
        starts=starts,
        spots=spots,
        baseline=baseline,
        summary=scores,
        shots=file_sha256(data),
    )
    write_json(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "reference", type=Path, help="shot/arena/run.json or offline reference.json"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--starts", type=int, nargs="+", choices=STARTS, default=STARTS)
    parser.add_argument("--spots", nargs="+", help="Restrict to named shot positions")
    print(run(**vars(parser.parse_args()))["summary"])
