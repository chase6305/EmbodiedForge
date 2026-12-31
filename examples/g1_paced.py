"""Replay the adaptive G1 at 500 Hz with a single ONNX worker.

Pace the 950 motor commands against an absolute host clock. Measure wake-up
lateness, command latency, physics, and each graph's actual completion time.
Replay synchronously from the same reset and compare every command and state,
including the final delayed commands and 2.7 s of holding the posture. The
hold and the reference replay run without pacing. One, two or four native
steps fit inside each 2 ms command. Simulation only.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from time import perf_counter_ns, sleep

import mujoco as mj
import numpy as np

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import SPOTS, STEPS, place, reference
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256

PERIOD = round(1e9 * DT)
LEAD = grip.START - grip.READOUT


class Observed:
    """Take timestamps in the worker without reading or modifying the plant."""

    def __init__(self, pool):
        self.pool = pool
        self.events = []
        self.tick = None

    def submit(self, action, reading):
        tick = self.tick
        posted = perf_counter_ns()

        def run():
            begin = perf_counter_ns()
            prediction = action(reading)
            self.events.append((tick, posted, begin, perf_counter_ns()))
            return prediction

        return self.pool.submit(run)


def timing(ns):
    values = np.asarray(ns, dtype=np.float64) * 1e-6
    return dict(
        count=values.size,
        p50_ms=float(np.median(values)),
        p95_ms=float(np.percentile(values, 95)),
        max_ms=float(values.max()),
        above_2ms=int((ns > PERIOD).sum()),
    )


def simulate(actor, model, spot, delay, pool=None, *, substeps=1):
    if type(substeps) is not int or substeps not in (1, 2, 4):
        raise ValueError("Use one, two or four integration steps per command")
    # The reference and controller always expect a 2 ms command period.
    pose = reference(model)[0]
    if getattr(actor, "left", False):
        from embodiedforge.basketball.shot_styles import mirror_ready

        pose = mirror_ready(pose)
    initial = place(pose, spot)
    if substeps > 1:
        model = copy(model)
        model.opt.timestep = DT / substeps
    recorder = Observed(pool) if pool is not None else None
    controller = actor.controller(spot.target, inference_executor=recorder)
    horizon = STEPS + HOLD_STEPS
    controls = np.empty((STEPS, model.nu))
    state = np.empty((horizon * substeps, model.nq + model.nv))
    stamps = np.empty((STEPS, 3), dtype=np.int64)
    data = mj.MjData(model)
    data.qpos[:] = initial
    origin = perf_counter_ns()
    for tick in range(horizon):
        active = tick < STEPS
        if active:
            due = origin + PERIOD * tick
            if recorder is not None:
                recorder.tick = tick
                remaining = due - perf_counter_ns()
                if remaining > 0:
                    sleep(remaining * 1e-9)
            start = perf_counter_ns()
            controls[tick] = controller.step(tick, joints=data.qpos[7:36])
        data.ctrl[:] = controls[min(STEPS - 1, max(0, tick - delay))]
        sent = perf_counter_ns()
        for part in range(substeps):
            mj.mj_step(model, data)
            step = tick * substeps + part
            state[step, : model.nq] = data.qpos
            state[step, model.nq :] = data.qvel
        if active:
            stamps[tick] = start - due, sent - start, perf_counter_ns() - start
    if (
        not controller.finished
        or data.warning.number.any()
        or not np.isfinite(state).all()
    ):
        raise ArithmeticError("Invalid paced G1 simulation")
    jobs = []
    if recorder is not None:
        for k, posted, begin, end in recorder.events:
            deadline = origin + PERIOD * (k + LEAD)
            jobs.append(
                dict(
                    readout=k,
                    first_command=k + LEAD,
                    queue_ms=(begin - posted) * 1e-6,
                    compute_ms=(end - begin) * 1e-6,
                    remaining_ms=(deadline - end) * 1e-6,
                )
            )
    return controls, state, stamps, jobs


def run(
    bundle,
    spot="all",
    delay_ticks=0,
    court="arena",
    substeps=1,
    *,
    grid=None,
    guard=None,
    left=False,
    bank=False,
):
    actor = Deployment(bundle)
    if (
        actor.form != "adaptive"
        or type(delay_ticks) is not int
        or not 0 <= delay_ticks <= 10
    ):
        raise ValueError("Use an adaptive bundle and a motor delay of 0 to 10 ticks")
    model = actor.model(court=court)
    spots = [s for s in SPOTS if spot in ("all", s.name)]
    if not spots:
        raise ValueError("Unknown spot")
    if guard and not grid:
        raise ValueError("--guard requires --grid")
    if bank:
        from dataclasses import asdict

        from embodiedforge.basketball.motion import Spot
        from embodiedforge.basketball.shot_styles import BankShot

        if grid or left or len(spots) != 1:
            raise ValueError(
                "Bank shots require one supported --spot and select the hand automatically"
            )
        selected = spots[0]
        actor = BankShot(actor, selected.distance, selected.angle)
        spots = [Spot(**actor.align(asdict(selected)))]
    elif grid or left:
        from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot

        table = ReleaseTable.load(grid, bundle, guard=guard) if grid else None
        actor = StyledShot(actor, table, left=left)
    timings = []
    sync = []
    results = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="g1-onnx") as pool:
        pool.submit(perf_counter_ns).result()
        # Warm the same four graph sessions once before measuring.
        simulate(actor, model, spots[0], delay_ticks, substeps=substeps)
        for s in spots:
            ctrl, truth, old, _ = simulate(
                actor, model, s, delay_ticks, substeps=substeps
            )
            commands, state, current, events = simulate(
                actor, model, s, delay_ticks, pool, substeps=substeps
            )
            np.testing.assert_array_equal(commands, ctrl)
            np.testing.assert_array_equal(state, truth)
            if not events or events[-1]["readout"] != grip.READOUT:
                raise ArithmeticError("Missing queued launch")
            timings.append(current)
            sync.append(old[:, 1])
            results.append(
                dict(
                    spot=s.name,
                    decisions=events,
                    command_sha256=hashlib.sha256(
                        commands.astype("<f8").tobytes()
                    ).hexdigest(),
                    state_sha256=hashlib.sha256(
                        state.astype("<f8").tobytes()
                    ).hexdigest(),
                )
            )
    readings = [r["readout"] for r in results[0]["decisions"]]
    if any([e["readout"] for e in item["decisions"]] != readings for item in results):
        raise ArithmeticError("Inconsistent graph schedule")
    wake, write, step = np.stack(timings).transpose(2, 0, 1)
    slack = [e["remaining_ms"] for row in results for e in row["decisions"]]
    return dict(
        simulation_only=True,
        court=court,
        manifest_sha256=file_sha256(bundle / "manifest.json"),
        hand="left" if getattr(actor, "left", False) else "right",
        bank=bank,
        grid=file_sha256(grid) if grid else None,
        guard=file_sha256(guard) if guard else None,
        period_ms=DT * 1000,
        substeps=substeps,
        integration_ms=DT * 1000 / substeps,
        compared_native_states_per_shot=(STEPS + HOLD_STEPS) * substeps,
        lead_ticks=LEAD,
        delay_ticks=delay_ticks,
        shots=len(spots),
        steps_per_shot=STEPS,
        extra_unpaced_hold_ticks=HOLD_STEPS,
        same_commands_and_states=True,
        workers=1,
        graph_count=len(slack),
        minimum_graph_margin_ms=min(slack),
        graphs_late=sum(s < 0 for s in slack),
        synchronous_decisions=timing(np.stack(sync)[:, readings]),
        queued_decisions=timing(write[:, readings]),
        wake=timing(wake),
        controller_and_write=timing(write),
        scheduled_to_write=timing(wake + write),
        scheduled_to_physics_end=timing(wake + step),
        trials=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=Path)
    parser.add_argument("--guard", type=Path)
    parser.add_argument("--left", action="store_true")
    parser.add_argument("--bank", action="store_true")
    parser.add_argument("--bundle", type=Path, default=Path("deploy"))
    parser.add_argument(
        "--spot", choices=["all", *(s.name for s in SPOTS)], default="all"
    )
    parser.add_argument("--delay-ticks", type=int, choices=range(11), default=0)
    parser.add_argument(
        "--substeps",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="physics steps per 500 Hz command, select 2 or 4 for fine hand policies",
    )
    parser.add_argument("--court", choices=["arena", "original"], default="arena")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2, allow_nan=False))
