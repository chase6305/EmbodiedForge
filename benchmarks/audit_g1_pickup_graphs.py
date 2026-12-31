"""Time full and pruned pickup controllers on exactly the same sensor stream.

Alternate the order within each matched pair. Time the streaming controller
call only. The two command buffers must agree at every tick, including both
overlapping corrections. Use profile_g1.py for the separate solver budget.
"""

import argparse
from copy import copy
from pathlib import Path
from time import perf_counter_ns

import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import encoder_error
from g1_support_cases import STRESS_COUNT, trial
from profile_g1 import summary

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import SPOTS, STEPS, place, reference
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import DT, ArmDynamics
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def verify_pair(actors, spot, index, order):
    sample = trial(index, stress=True)
    model = actors[0].model(
        court="arena",
        mass=sample["mass"],
        friction=sample["friction"],
        radius=sample["radius"],
    )
    ArmDynamics(**sample["dynamics"]).apply(model)
    RubberDynamics(**sample["rubber"]).apply(model)
    controllers = [a.controller(spot.target, encoder_only=True) for a in actors]
    error = encoder_error(
        sample["encoder_sigma"],
        sample["noise_seed"],
        sample["noise_slot"],
        sample["noise_batch"],
    )
    q, _ = reference(model)
    q[36:39] += sample["offset"]
    data = mj.MjData(model)
    data.qpos[:] = place(q, spot)
    issued = np.empty((2, STEPS, model.nu))
    elapsed = np.empty((2, STEPS))
    for k in range(STEPS):
        joints = data.qpos[7:36].copy()
        if grip.FIRST <= k <= grip.READOUT:
            joints[grip.JOINTS] += error[k - grip.FIRST]
        for j in order:
            start = perf_counter_ns()
            issued[j, k] = controllers[j].step(k, None, joints)
            elapsed[j, k] = perf_counter_ns() - start
        data.ctrl[:] = issued[0, max(0, k - sample["delay"])]
        mj.mj_step(model, data)
    if (
        data.warning.number.any()
        or not all(c.finished for c in controllers)
        or not np.isfinite(issued).all()
    ):
        raise ArithmeticError("Invalid streaming pickup comparison")
    np.testing.assert_array_equal(issued[0], issued[1])
    return elapsed * 1e-6


def audit(bundle, output, *, pairs=24, seed=51969738):
    if output.exists():
        raise FileExistsError(output)
    if not 0 < pairs <= STRESS_COUNT or seed < 0:
        raise ValueError("Expected a bounded positive pair count and nonnegative seed")
    pruned = Deployment(bundle)
    if not pruned.actor.pickup_sessions:
        raise ValueError("Export a pickup policy with separate ONNX graphs first")
    full = copy(pruned)
    full.actor = copy(pruned.actor)
    full.actor.pickup_sessions = {}
    actors = (full, pruned)
    events = [grip.LIFT.readout, grip.READOUT]
    if pruned.wrist_feedback is not None:
        events.insert(0, grip.WRIST.readout)
    if pruned.support_window is not None:
        events.insert(0, pruned.support_window.readout)
    indices = np.random.default_rng(seed).choice(STRESS_COUNT, pairs, replace=False)
    times = []
    # Warm both paths before measuring. Every sensor stream is replayed
    # twice so the same model sees each ordering of the two calls.
    verify_pair(actors, SPOTS[0], 0, (0, 1))
    for i, index in enumerate(indices):
        for j in range(2):
            order = (0, 1) if (i + j) % 2 == 0 else (1, 0)
            times.append(verify_pair(actors, SPOTS[i % len(SPOTS)], int(index), order))
    costs = np.stack(times)
    readings = {
        label: {str(t): summary(costs[:, i, t]) for t in events}
        for i, label in enumerate(("original", "pruned"))
    }
    report = dict(
        kind="g1-pickup-graph-parity",
        manifest_sha256=file_sha256(bundle / "manifest.json"),
        policy_sha256=pruned.manifest["policy_sha256"],
        clock="perf_counter_ns",
        includes_physics=False,
        pairs=pairs,
        seed=seed,
        indices=indices.tolist(),
        shots=len(times),
        ticks_per_shot=STEPS,
        identical_command_steps=STEPS * len(times),
        dt=DT,
        per_decision=readings,
    )
    write_json(output, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--seed", type=int, default=51969738)
    print(audit(**vars(parser.parse_args()))["per_decision"])
