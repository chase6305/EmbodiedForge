"""Measure the right-hand transition into the two-finger push on complete shots.

Replay the fixed pickup graphs, then the unmodified pressure arm and each
accepted refinement with the original inverse aim. Compare optional final
ONNX deployment only after checking its pulse table and pre-launch commands.
All distances, loads and velocities are sampled on the pre-impulse pose.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from evaluate_g1_drive_transfer import cases
from g1_lift_storage import verify_samples, write_array
from g1_pad_motion import rigid_model
from record_g1_pad_training import check_final, restore, shoot

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import PUSH, SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import contact_name
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import BALL_MASS, BALL_RADIUS, DT, ArmDynamics
from embodiedforge.basketball.tip_motion import velocities
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FRAME_MS = 1000 * DT
FIRST = grip.START - 10
STOP = PUSH[1] + 10
TAKE = slice(grip.START - FIRST, PUSH[0] - FIRST)
DRIVE = slice(PUSH[0] - FIRST, PUSH[1] - FIRST)
SAMPLE = np.dtype(
    [
        ("normal_n", "<f8"),
        ("speed_mm_s", "<f8"),
        ("utilization", "<f8"),
        ("gap_mm", "<f8"),
    ]
)


def resets(seed, count):
    """Use every reference spot before the varied development resets."""
    if count < 0:
        raise ValueError("Invalid number of varied resets")
    for spot in SPOTS:
        yield dict(
            spot=asdict(spot),
            mass=BALL_MASS,
            friction=0.9,
            radius=BALL_RADIUS,
            delay=0,
            offset=[0.0, 0.0, 0.0],
            dynamics=asdict(ArmDynamics()),
            rubber=asdict(RubberDynamics()),
        )
    if count:
        yield from cases(
            seed, count, response="pad-random", radius_jitter_mm=1.5, rubber_jitter=0.04
        )


def readout(model, shot, delay):
    """Reconstruct both Jacobians at the actual common contact point."""
    start = delay + FIRST
    span = slice(start, STOP + delay)
    if shot.hand_region_loads_n is None or shot.hand_patch_loads_n is None:
        raise ValueError("A measured shooting hand is required")
    normal, velocity, ratio, err = velocities(
        model,
        shot.states[span],
        shot.commands[span],
        shot.hand_region_loads_n[span],
        patches=shot.hand_patch_loads_n[span],
        steps=STOP - FIRST,
        parts=SUPPORT,
    )
    readings = np.empty((STOP - FIRST, len(SUPPORT)), dtype=SAMPLE)
    readings["normal_n"] = normal[:, 1]
    readings["speed_mm_s"] = np.linalg.norm(velocity[:, 1], axis=-1) * 1000
    readings["utilization"] = ratio[:, 1]
    sphere = model.geom("ball").id
    tips = [model.geom(contact_name("right", k)).id for k in SUPPORT]
    data = mj.MjData(model)
    for tick, state in enumerate(shot.states[span]):
        data.qpos[:] = state[: model.nq]
        mj.mj_fwdPosition(model, data)
        readings["gap_mm"][tick] = [
            1000 * mj.mj_geomDistance(model, data, sphere, tip, 10.0, None)
            for tip in tips
        ]
    if not all(np.isfinite(readings[k]).all() for k in SAMPLE.names) or np.any(
        (readings["normal_n"] > THRESHOLD_N) & (readings["gap_mm"] > 1e-5)
    ):
        raise ValueError("Invalid loaded fingertip geometry")
    metrics = shot.metrics
    return readings, dict(
        valid=bool(metrics["motion_valid"]),
        swish=bool(metrics["swish"]),
        release_ms=1000 * metrics["release_s"],
        velocity_error_m_s=float(err),
    )


def sequence(actors, trial, *, capture=False):
    """Require identical commands and dynamics through the incoming 440 ms pose."""
    world = rigid_model(actors[0], trial)
    prefix = grip.START + trial["delay"]
    records, outcomes, poses = [], [], []
    for actor in actors:
        shot = shoot(actor, trial)
        if not records:
            states = shot.states[: prefix + 1].copy()
            commands = shot.commands[:prefix].copy()
        else:
            np.testing.assert_array_equal(shot.commands[:prefix], commands)
            np.testing.assert_array_equal(shot.states[: prefix + 1], states)
        row, score = readout(world, shot, trial["delay"])
        records.append(row)
        outcomes.append(score)
        if capture:
            span = slice(FIRST + trial["delay"], STOP + trial["delay"])
            poses.append(shot.states[span, : world.nq].copy())
    return np.stack(records), outcomes, np.stack(poses) if capture else None


def scores(x):
    """Measure pair duration and the uninterrupted lead into the push separately."""
    if x.dtype != SAMPLE or x.shape[-2:] != (STOP - FIRST, len(SUPPORT)):
        raise ValueError("Expected right fingertip readings through the push")
    pair = x[..., :2]
    loaded = pair["normal_n"] > THRESHOLD_N
    together = loaded.all(-1)
    handoff = together[..., TAKE]
    push = together[..., DRIVE]
    # Only the trailing continuous interval touches the push boundary.
    lead = np.logical_and.accumulate(handoff[..., ::-1], axis=-1)
    speed = pair["speed_mm_s"] * loaded
    return dict(
        index_ms=loaded[..., TAKE, 0].sum(-1) * FRAME_MS,
        pair_ms=handoff.sum(-1) * FRAME_MS,
        lead_ms=lead.sum(-1) * FRAME_MS * push[..., 0],
        peak_mm_s=speed[..., TAKE, :].max((-2, -1)),
        index_peak_mm_s=speed[..., TAKE, 0].max(-1),
        index_path_mm=speed[..., TAKE, 0].sum(-1) * DT,
        middle_path_mm=speed[..., TAKE, 1].sum(-1) * DT,
        push_ms=push.sum(-1) * FRAME_MS,
        push_floor_n=pair["normal_n"][..., DRIVE, :].min((-2, -1)),
        push_peak_n=pair["normal_n"][..., DRIVE, :].max((-2, -1)),
        push_path_mm=speed[..., DRIVE, :].sum((-2, -1)) * DT,
        push_peak_mm_s=speed[..., DRIVE, :].max((-2, -1)),
    )


def summarize(x, outcomes):
    """x is trials by checkpoints. Keep the fixed and varied groups separate."""
    if not len(x) or x.ndim != 4 or len(outcomes) != len(x):
        raise ValueError("Expected matched handoff trials")
    values = scores(x)
    result = []
    for j in range(x.shape[1]):
        rows = [row[j] for row in outcomes]
        statistics = {}
        for key, array in values.items():
            current, old = array[:, j], array[:, 0]
            statistics[key] = dict(
                minimum=float(current.min()),
                mean=float(current.mean()),
                p95=float(np.quantile(current, 0.95)),
                maximum=float(current.max()),
                increased=int((current > old).sum()),
                decreased=int((current < old).sum()),
            )
        result.append(
            dict(
                trials=len(rows),
                full_push=int(
                    (values["push_ms"][:, j] == (PUSH[1] - PUSH[0]) * FRAME_MS).sum()
                ),
                valid_swishes=sum(row["valid"] and row["swish"] for row in rows),
                max_velocity_error_m_s=max(row["velocity_error_m_s"] for row in rows),
                metrics=statistics,
            )
        )
    return result


def snapshots(teacher, pulses, deployment):
    actors, losses, fit = restore(teacher, pulses)
    if "traction_from" not in fit:
        raise ValueError("Need an incremental fit with the original pressure arm")
    policy = None
    if deployment is not None:
        check_final(actors, deployment)
        final = Deployment(deployment / "deploy")
        policy = final.manifest["policy_sha256"]
        actors.append(final)
    return actors, dict(
        losses=losses,
        teacher_sha256=fit["teacher_sha256"],
        parent_arm_sha256=fit["traction_from"]["arm_sha256"],
        court_sha256=fit["court_sha256"],
        index_handoff=fit.get("index_handoff", False),
        deployed_policy_sha256=policy,
    )


def record(
    teacher, pulses, output, *, count=128, seed=2346915, workers=1, deployment=None
):
    if output.exists() or workers < 1:
        raise ValueError("Use a fresh output and positive worker count")
    torch.set_num_threads(1)
    digest = file_sha256(pulses / "run.json")
    actors, metadata = snapshots(teacher, pulses, deployment)
    trials = list(resets(seed, count))
    rows, outcomes = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (batch, report, _) in enumerate(
            pool.map(lambda trial: sequence(actors, trial), trials), start=1
        ):
            rows.append(batch)
            outcomes.append(report)
            if i % 16 == 0:
                print("Handoff", i, len(trials), flush=True)
    data = np.stack(rows)
    groups = dict(reference=summarize(data[: len(SPOTS)], outcomes[: len(SPOTS)]))
    if count:
        groups["varied"] = summarize(data[len(SPOTS) :], outcomes[len(SPOTS) :])
    verify_samples(pulses / "run.json", digest)
    output.mkdir(parents=True)
    write_json(
        output / "run.json",
        dict(
            kind="g1-index-handoff",
            development=True,
            mujoco=mj.__version__,
            **metadata,
            pulses_sha256=digest,
            first=FIRST,
            stop=STOP,
            push=PUSH,
            dt=DT,
            threshold_n=THRESHOLD_N,
            tips=SUPPORT,
            samples_sha256=write_array(output / "samples.npy", data),
            seed=seed,
            count=count,
            trials=trials,
            outcomes=outcomes,
            groups=groups,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pulses", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2346915)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--deployment", type=Path)
    record(**vars(parser.parse_args()))
