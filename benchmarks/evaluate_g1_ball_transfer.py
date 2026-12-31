"""Pair two unmodified ONNX deployments on continuously varying balls.

Controllers are created without access to the randomized world. Feed them
only their designated measurements and queue their commands at 500 Hz.
Replay the applied controls independently to score and verify each shot.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.court import NQ, NV, knots, model_knots
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.motion import SENSE, STEPS, Spot, place, reference
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.replay import observation, replay
from embodiedforge.basketball.scene import BALL_RADIUS, MULTI_FINGER, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def samples(seed, count):
    """Draw each trial once so the two actors get identical perturbations."""
    rng = np.random.default_rng(seed)
    for i in range(count):
        spot = Spot(
            f"transfer-{i:04d}", *rng.uniform([2.0, -62.0, -1.35], [3.2, 62.0, 1.35])
        )
        yield (
            spot,
            {
                "offset": rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002],
                "mass": float(rng.uniform(0.58, 0.63)),
                "friction": float(rng.uniform(0.75, 1.10)),
                "delay": int(rng.integers(0, 11)),
            },
        )


def encoder_error(sigma, seed, slot=None, batch_size=16):
    """Single-shot noise or one exact member of a recorded reset batch."""
    if type(batch_size) is not int or batch_size not in (16, 28, 32):
        raise ValueError("Expected a 16-, 28- or 32-shot reset batch")
    if slot is not None and (type(slot) is not int or not 0 <= slot < batch_size):
        raise ValueError(f"Expected an encoder batch index in [0, {batch_size})")
    if isinstance(seed, dict):
        # Paired lifts share a generator with the reset. Its position
        # after sampling the targets is part of the recorded trial.
        if batch_size != 28 or slot is None or seed.get("bit_generator") != "PCG64":
            raise ValueError("Expected the state of a paired reset generator")
        generator = np.random.PCG64(0)
        generator.state = seed
        seed = np.random.Generator(generator)
    if not sigma:
        return None
    batch = 1 if slot is None else batch_size
    return grip.encoder_noise((batch,), seed)[slot or 0] * sigma


def rollout(
    actor,
    spot,
    *,
    mass,
    friction,
    delay,
    offset,
    dynamics=None,
    radius=BALL_RADIUS,
    rubber=None,
    court="original",
    encoder_sigma=0.0,
    noise_seed=0,
    noise_slot=None,
    noise_batch=16,
    settle=False,
):
    """Run an exported policy, optionally holding its last target for 2.7 s.

    Extend commands before applying delay so every issued target reaches
    the actuators. Check the entire trajectory against independent replay.
    """
    controller = actor.controller(spot.target)
    model = actor.model(mass=mass, friction=friction, radius=radius, court=court)
    if rubber is not None:
        rubber.apply(model)
    if dynamics is not None:
        dynamics.apply(model)
    if encoder_sigma and actor.form != "adaptive":
        raise ValueError("Joint noise here requires the adaptive encoder window")
    error = encoder_error(encoder_sigma, noise_seed, noise_slot, noise_batch)
    data = mj.MjData(model)
    q, _ = reference(model)
    q[36:39] += offset
    data.qpos[:] = place(q, spot)
    horizon = STEPS + (HOLD_STEPS if settle else 0)
    issued = np.empty((horizon, model.nu))
    trajectory = np.empty((horizon, NQ + NV))
    positions = np.empty((horizon, model.nq)) if model.nflex else None
    for k in range(horizon):
        ball = None
        if not controller.encoder_only and SENSE.start <= k < SENSE.stop:
            ball = observation(spot, data.qpos[36:39])[2:]
        joints = data.qpos[7:36].copy()
        if error is not None and grip.FIRST <= k <= grip.READOUT:
            joints[grip.JOINTS] += error[k - grip.FIRST]
        issued[k] = controller.step(k, ball, joints) if k < STEPS else issued[STEPS - 1]
        data.ctrl[:] = issued[max(0, k - delay)]
        mj.mj_step(model, data)
        trajectory[k, :NQ] = data.qpos[:NQ]
        trajectory[k, NQ:] = data.qvel[:NV]
        if positions is not None:
            positions[k] = data.qpos
    if data.warning.number.any() or not controller.finished:
        raise ArithmeticError("Invalid or incomplete streaming shot")
    queued = issued[np.maximum(np.arange(horizon) - delay, 0)]
    result = replay(
        model,
        spot,
        applied_controls=queued,
        offset=offset,
        record_net=positions is not None,
    )
    np.testing.assert_allclose(result.states[1:], trajectory, rtol=0, atol=1e-9)
    if positions is not None:
        expected = knots(positions, model_knots(model)).astype(np.float32)
        np.testing.assert_array_equal(result.net[1:], expected)
    return result, float(np.max(np.abs(result.states[1:] - trajectory)))


def stream(actor, spot, *, mass, friction, delay, offset):
    result, state_error = rollout(
        actor, spot, mass=mass, friction=friction, delay=delay, offset=offset
    )
    return {
        **result.metrics,
        "mass_kg": mass,
        "friction": friction,
        "delay_ticks": delay,
        "offset_m": offset.tolist(),
        "stream_max_state_error": state_error,
    }


def evaluate(previous, current, output, *, count=384, seed=870217):
    actors = [Deployment(path) for path in (previous, current)]
    if tuple(a.form for a in actors) != MULTI_FINGER or count <= 0:
        raise ValueError(
            "Expected cupped then adaptive deployments and positive trial count"
        )
    rows = {a.form: [] for a in actors}
    output.mkdir(parents=True, exist_ok=False)
    path = output / "shots.jsonl"
    with path.open("x", encoding="utf-8") as file:
        for i, (spot, options) in enumerate(samples(seed, count)):
            for actor in actors:
                row = stream(actor, spot, **options)
                print(
                    json.dumps({"form": actor.form, **row}, allow_nan=False), file=file
                )
                rows[actor.form].append(row)
            if (i + 1) % 64 == 0:
                file.flush()
                print(i + 1, flush=True)
    report = {
        "seed": seed,
        "trials": count,
        "mujoco": mj.__version__,
        "shots_sha256": file_sha256(path),
        "court": "original",
    }
    for actor in actors:
        group = rows[actor.form]
        report[actor.form] = {
            "policy_sha256": actor.manifest["policy_sha256"],
            **summarize(group),
            "shots_with_contact_breaks": sum(
                any(row["hands"][s]["contact_breaks"] for s in SIDES) for row in group
            ),
            "max_state_error": max(r["stream_max_state_error"] for r in group),
        }
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=384)
    parser.add_argument("--seed", type=int, default=870217)
    report = evaluate(**vars(parser.parse_args()))
    print({form: report[form]["valid_swishes"] for form in MULTI_FINGER})
