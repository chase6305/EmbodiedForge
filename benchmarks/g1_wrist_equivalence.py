"""Verify a noisy, translated arena pickup against a fixed-origin court.

A change of coordinates can move a window mean across a microradian
rounding boundary. Distinguish the state error with the *same* motor
queue from the difference between two independent closed-loop trials.
Do not feed the stored angles or state into the arena controller.
"""

import audit_g1_distal_policy as distal
import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import encoder_error
from g1_ball_trials import delayed_lift
from g1_support_sensors import instrumented_profile
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.court import NQ
from embodiedforge.basketball.scene import DT


def readings(states, noise):
    """Use actual noisy poses, including the final pose of each window."""
    angles = states[grip.FIRST : grip.READOUT + 1, 7:36][:, grip.JOINTS]
    if noise is not None:
        angles = angles + noise
    observed = grip.means(angles)
    means = angles.reshape(grip.WINDOWS, grip.SAMPLES, grip.CHANNELS).mean(1)
    return observed, means.ravel()


def commands(actor, base, angles, delay):
    """Recreate only the issued pickup, including the prequeued support."""
    support = actor.support_action(angles[: grip.PREPARED_SUPPORT.width])
    wrist = None
    if actor.wrist_feedback is not None:
        pulse = actor.wrist_action(angles[: grip.WRIST.width])
        wrist = pulse[None, :, 12:]
    lift = actor.early_action(angles[: grip.LIFT.width])
    return delayed_lift(
        base,
        np.array([delay]),
        lift[None, :, 12:],
        support=support[None, :, 12:],
        wrist=wrist,
    )[0, : grip.START + delay]


def changed_windows(local, world):
    """Retain each raw window mean on opposite sides of a grid boundary."""
    x, a = local
    y, b = world
    indices = np.flatnonzero(x != y)
    codes = np.rint(np.stack((x, y)) / grip.RESOLUTION_RAD).astype(np.int64)
    if np.any(np.abs(codes[0] - codes[1]) > 1):
        raise ArithmeticError("Encoder readings differ by more than one grid cell")
    return [
        dict(
            tick=grip.FIRST - 1 + (int(i) // grip.CHANNELS + 1) * grip.SAMPLES,
            actuator=grip.JOINTS.start + int(i) % grip.CHANNELS,
            fixed_mean_rad=float(a[i]),
            arena_mean_rad=float(b[i]),
            fixed_code=int(codes[0, i]),
            arena_code=int(codes[1, i]),
        )
        for i in indices
    ]


def arena(source, actor, shard, index, row, *, stress):
    """Reconstruct both feedback paths and pair the resulting action queues."""
    shot, detail, delta, spot, params = distal.arena_measurement(
        actor, shard, index, row, stress=stress
    )
    return paired_pickup(source, actor, row, shot, detail, delta, spot, params)


def paired_pickup(source, actor, row, shot, detail, delta, spot, params):
    """Pair encoder feedback and command queues for a measured arena trajectory."""
    delay = params["delay"]
    count = grip.START + delay
    noise = encoder_error(
        params["encoder_sigma"],
        params["noise_seed"],
        params["noise_slot"],
        params["noise_batch"],
    )
    model = instrumented_profile(
        source, row["dynamic"], row["shift"][0], row["shift"][1:]
    )
    initial, base = _initial(model, row["offset"][None])
    sim = mj.MjData(model)

    def replay(u):
        path = rollout.rollout(model, sim, initial, u[None])[0][0]
        return np.vstack((initial, path))[:, 1:]

    # Recover the unshifted rollout from rest, without using its cached state.
    local_cmd = commands(actor, base, row["angles"], delay)
    fixed = replay(local_cmd)
    np.testing.assert_array_equal(fixed[-1], row["state"][1:])
    local = readings(fixed, noise)
    np.testing.assert_array_equal(local[0], row["angles"])

    # Verify every delayed motor action and the entire launch independently
    # from the arena poses. The actor never receives a future observation.
    world = readings(shot.states, noise)
    queued = commands(actor, base, world[0], delay)
    np.testing.assert_array_equal(queued, shot.commands[:count])
    launch = actor(np.r_[spot.target, world[0]])
    np.testing.assert_array_equal(launch, shot.commands[count : count + len(launch)])
    changes = changed_windows(local, world)
    differing = np.flatnonzero((queued != local_cmd).any(1))
    if differing.size:
        if (
            not changes
            or int(differing[0])
            < changes[0]["tick"] + grip.START - grip.READOUT + delay
        ):
            raise ArithmeticError(
                "Commands changed before the first changed observation"
            )
        aligned = replay(queued)
    else:
        distal.assert_launch_match(delta)
        aligned = fixed
    states = shot.states[: count + 1].copy()
    states[:, :2] -= spot.origin
    states[:, 36:38] -= spot.origin
    residual = states - aligned
    distal.assert_launch_match(residual[-1])
    # A different rounding decision must be explained by the same commands
    # through that observation, before subsequent feedback can diverge.
    stop = int(differing[0]) if differing.size else count
    np.testing.assert_array_equal(fixed[: stop + 1], aligned[: stop + 1])
    if changes:
        distal.assert_launch_match(residual[grip.FIRST : changes[0]["tick"] + 1])
    detail["pickup_replay"] = dict(
        observation_changes=changes,
        first_different_command=int(differing[0]) if differing.size else None,
        peak_pickup_delta_rad=float(np.abs(queued - local_cmd).max()),
        direct_match=bool(
            np.abs(delta[:NQ]).max() <= distal.LAUNCH_TOLERANCE
            and np.abs(delta[NQ:] * DT).max() <= distal.LAUNCH_TOLERANCE
        ),
        same_commands_launch_qpos_error=float(np.abs(residual[-1, :NQ]).max()),
        same_commands_launch_qvel_error=float(np.abs(residual[-1, NQ:]).max()),
        same_commands_max_qpos_error=float(np.abs(residual[:, :NQ]).max()),
        same_commands_max_qvel_error=float(np.abs(residual[:, NQ:]).max()),
    )
    return shot, detail


def summary(cases):
    return {
        key: dict(
            shots=len(cases),
            sensor_changes=sum(
                bool(r[key]["pickup_replay"]["observation_changes"]) for r in cases
            ),
            pickup_changes=sum(
                r[key]["pickup_replay"]["first_different_command"] is not None
                for r in cases
            ),
            direct_mismatches=[
                [r["shard"], r["index"]]
                for r in cases
                if not r[key]["pickup_replay"]["direct_match"]
            ],
            max_paired_qpos=max(
                r[key]["pickup_replay"]["same_commands_launch_qpos_error"]
                for r in cases
            ),
            max_paired_qvel=max(
                r[key]["pickup_replay"]["same_commands_launch_qvel_error"]
                for r in cases
            ),
            max_direct_qpos=max(r[key]["launch_qpos_error"] for r in cases),
            max_direct_qvel=max(r[key]["launch_qvel_error"] for r in cases),
        )
        for key in ("previous", "current")
    }
