"""Recreate wrist movements from accepted APG steps and complete ONNX shots.

The optimization replay ends just before the lift. The separate arena
replay starts from rest and uses each controller's own noisy encoders.
Keep distances to the casting and to its protective capsule distinct.
"""

from copy import deepcopy
from dataclasses import dataclass

import audit_g1_wrist_feedback as audit
import fit_g1_wrist as fit
import g1_shell_loss as shell
import g1_support_sensors as sensors
import g1_wrist_mesh as geometry
import g1_wrist_motion as motion
import mujoco as mj
import numpy as np
from audit_g1_wrist_clearance import WristTrace, verify_guard
from evaluate_g1_ball_transfer import rollout
from g1_ball_trials import SHOTS, unpack
from mujoco import rollout as native
from record_g1_distal_policy import evidence

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.replay import _ring_gap
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES
from embodiedforge.runtime.hashing import file_sha256

FOCUS = ("hard", 946, 5)
DIFFICULT = ("normal", 782, 9)
WINDOW = grip.PREPARED_SUPPORT.start


visible = shell.visible


def plate_trace(model, meshes, poses, controls, start, delay, *, side, caption):
    # poses contain qpos and qvel at the incoming tick, before its impulse.
    times = np.broadcast_to(
        np.arange(start, start + poses.shape[1]) * DT, poses.shape[:2]
    )
    states = np.concatenate((times[..., None], poses), axis=-1)
    path, raw = native.rollout(model, mj.MjData(model), states[:, 0], controls)
    np.testing.assert_allclose(
        path[:, :-1, :44], states[:, 1:, :44], atol=1.0e-8, rtol=0
    )
    np.testing.assert_allclose(
        (path[:, :-1, 44:] - states[:, 1:, 44:]) * DT, 0.0, atol=1.0e-8, rtol=0
    )
    q = poses[:, :, : model.nq]
    gap = sensors.housing_gap_mm(model, states, raw)
    forces = sensors.patch_forces(raw)
    guards = forces[..., len(PATCHES) :].reshape(gap.shape)
    if side is None:
        k = int(guards[0].max(axis=0).argmax())
        side = SIDES[k // (len(sensors.GUARDS) // len(SIDES))]
    index = sensors.GUARDS.index(contact_name(side, "plate_guard"))
    distance, force = verify_guard(model, states, controls, index)
    np.testing.assert_allclose(distance, gap[..., index], atol=1.0e-6, rtol=0)
    np.testing.assert_allclose(force, guards[..., index], atol=4.0e-5, rtol=4.0e-6)
    centers = geometry.from_poses(model, q)
    radius = float(model.geom("ball").size[0])
    casing = np.stack(
        [
            m.nearest(centers[:, :, j], radius, full=True)[0]
            for j, m in enumerate(meshes)
        ],
        axis=-1,
    )
    trace = WristTrace(
        start,
        side,
        q,
        distance,
        force,
        forces[..., sensors.TIPS],
        gap.min((1, 2)),
        guards.max((1, 2)),
        radius=radius,
        delay=delay,
        caption=caption,
    )
    return trace, casing


def stages(root):
    run = audit.read(root / "staged/run.json")
    fit.verify_motion(run)
    update = 0
    plate = run.get("origin", run)
    for row in plate["history"]:
        if row["step"] or row["stage"] == 0:
            update += int(row["step"] > 0)
            yield dict(row, update=update), motion.pulse(np.asarray(row["parameters"]))
    if "origin" in run:
        from g1_wrist_surface import pulse

        for row in run["history"]:
            if row["step"] or row["stage"] == 0:
                # Stage four starts at the same pulse under a larger training
                # set. Its initial measurement is not an extra APG update.
                update += int(row["step"] > 0)
                yield (
                    dict(row, stage=row["stage"] + len(motion.STAGES), update=update),
                    pulse(np.asarray(row["parameters"])),
                )


def history(initial, root, meshes, updates, *, focus=FOCUS):
    """Roll every accepted window, including the unmodified initial command."""
    source = initial / "deploy/court.xml"
    teacher, actor, _ = fit.teacher_and_actor(initial, root / "estimate")
    if focus not in motion.CASES:
        raise ValueError("APG replay requires an actual training shot")
    setup = motion.Shot(ContactPrograms(), focus, source, teacher, actor)
    trial = fit.trials.reset(*focus[:2])
    delay = int(trial.delay[focus[2]])
    first = grip.WRIST.start - WINDOW
    states, commands, points = [], [], []
    for row, wave in updates:
        u = setup.u[: motion.SPAN].copy()
        u[first:, grip.WRIST.first_motor :] += setup.amount * wave
        trace = setup.sim.forward(setup.initial, u)
        np.testing.assert_array_equal(
            trace.states[: first + 1], setup.old.state[: first + 1]
        )
        np.testing.assert_array_equal(
            setup.means(trace.states)[: grip.WRIST.width], setup.readback
        )
        states.append(trace.states[:-1])
        commands.append(u)
        points.append({k: v for k, v in row.items() if k != "parameters"})
    model = sensors.instrumented_profile(
        source, trial.dynamics, trial.shift[0], trial.shift[1:]
    )
    clip, visible_gap = plate_trace(
        model,
        meshes,
        np.stack(states),
        np.stack(commands),
        WINDOW + delay,
        delay,
        side="right",
        caption="训练难例   /   同一读取时刻与噪声",
    )
    for j, p in enumerate(points):
        p.update(
            plate_mm=float(clip.gap[j].min()),
            plate_n=float(clip.normal[j].max()),
            visible_mm=visible_gap[j].min(0).tolist(),
        )
    return clip, visible_gap, points


@dataclass
class Throw:
    spot: Spot
    shots: list
    clip: WristTrace
    surfaces: np.ndarray
    gaps: np.ndarray
    description: dict


def training_case(actors, trial, entry):
    tag, i, slot = entry
    target = trial.targets[slot]
    angle = float(np.degrees(np.arctan2(target[1], target[0])))
    spot = Spot(f"{tag}-{i}-{slot}", float(np.linalg.norm(target)), angle, angle)
    options = dict(
        court="arena",
        **unpack(trial.dynamics),
        delay=int(trial.delay[slot]),
        offset=trial.positions[slot],
        radius=BALL_RADIUS + trial.shift[0] * 0.001,
        rubber=RubberDynamics(*(1 + trial.shift[1:])),
        encoder_sigma=trial.sigma,
        noise_seed=trial.seed,
        noise_batch=SHOTS,
        noise_slot=slot,
    )
    return spot, [rollout(actor, spot, **deepcopy(options))[0] for actor in actors]


def take(initial, actors, meshes, entry, *, reference=None):
    source = initial / "deploy/court.xml"
    tag, i, slot = entry
    stress = reference is not None
    if stress:
        trial = audit.draw(i, slot // SHOTS, stress=True)
        spot_index = slot
        slot %= SHOTS
        title = "压力留出组"
    else:
        trial = fit.trials.reset(tag, i)
        spot_index = slot
        title = "训练难例"
    measures, launches = audit.paired.batch(
        source, actors, trial, slots=np.array([slot])
    )
    if stress:
        spot, _ = audit.distal.condition(i, spot_index, launches[0][0], stress=True)
        shots = []
        for label, actor, rows in zip(
            audit.compare.LABELS, actors, launches, strict=True
        ):
            shot, meta = audit.distal.arena(actor, i, spot_index, rows[0], stress=True)
            if any(reference[label][k] != v for k, v in meta.items()):
                raise ValueError("Arena replay differs from the fixed held-out record")
            shots.append(shot)
    else:
        spot, shots = training_case(actors, trial, entry)
    delay = int(trial.delay[slot])
    start = WINDOW + delay
    stop = grip.LIFT.start + motion.FOLLOW + delay
    commands = np.stack([item.commands[start:stop] for item in shots])
    states = np.stack([item.states[start:stop] for item in shots])
    states[:, :, :2] -= spot.origin
    states[:, :, 36:38] -= spot.origin
    for item, rows in zip(shots, launches, strict=True):
        launch = item.states[grip.START + delay].copy()
        launch[:2] -= spot.origin
        launch[36:38] -= spot.origin
        np.testing.assert_allclose(
            launch[:43], rows[0]["state"][1:44], atol=1.0e-8, rtol=0
        )
        np.testing.assert_allclose(
            (launch[43:] - rows[0]["state"][44:]) * DT, 0.0, atol=1.0e-8, rtol=0
        )
    model = sensors.instrumented_profile(
        source, trial.dynamics, trial.shift[0], trial.shift[1:]
    )
    code = f"{tag}  {i} / {spot_index}"
    clip, casing = plate_trace(
        model,
        meshes,
        states,
        commands,
        start,
        delay,
        side=None,
        caption=title + "   /   " + code,
    )
    np.testing.assert_allclose(
        clip.peak, measures["guard_n"][0], atol=5.0e-5, rtol=5.0e-6
    )
    gaps = np.stack(
        [1000 * _ring_gap(shot.states[:, 36:39], clip.radius) for shot in shots]
    )
    desc = dict(
        wrist=True,
        held_out=stress,
        title=title,
        group=tag,
        shard=i,
        index=spot_index,
        radius=clip.radius,
        delay=delay,
        distance=spot.distance,
        side=clip.side,
        nearest=gaps.argmin(axis=1).tolist(),
        records=[evidence(shot) for shot in shots],
        first_tick=start,
        focus_tick=start + clip.focus,
        guard_n=clip.peak.tolist(),
        guard_mm=clip.minimum.tolist(),
        visible_mm=casing.min(1).tolist(),
        six_n=measures["six_n"][0].tolist(),
    )
    return Throw(spot, shots, clip, casing, gaps, desc)


def held_out(initial, root, actors):
    """Select the largest *prior* housing load on the matched stress cases."""
    path = root / "stress_validation"
    result = audit.read(path / "run.json")
    if result["population"] != "stress_validation" or result[
        "frozen_sha256"
    ] != audit.check_snapshot(initial, root, actors):
        raise ValueError("Different held-out evaluation")
    if file_sha256(path / "scores.npy") != result["scores_sha256"]:
        raise ValueError("Held-out wrist measurements changed")
    original = [row for row in result["trials"] if row["matched"]]
    case = max(original, key=lambda row: row["previous"]["guard_peak_n"])
    return ("stress", case["shard"], case["index"]), case
