"""Generate paired lifts for calibrating the optional ball-size response.

Each pair uses the same target, reset, drives, motor lag and encoder noise.
Radius, shell inertia and rubber response can change. When fitting a second
pass, the early controller may react to the resulting measured differences.
Controller inputs end at the prescribed grip window. State and physical
parameters are stored separately for generating supervision in simulation.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from shutil import copyfile

import mujoco as mj
import numpy as np
from g1_contact_trials import trial_model
from g1_lift_storage import check_readings, verify_samples, write_trials
from mujoco import rollout

from embodiedforge.basketball import adaptive_residual as domain
from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.motion import Spot, contract
from embodiedforge.basketball.relaxed_lift import RubberDynamics, smooth
from embodiedforge.basketball.scene import BALL_RADIUS, ArmDynamics, build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SHOTS = domain.SHOTS
SEED = 6402367
LIMITS = np.array([1.45, 0.075, 0.06, 0.04, 0.06])
# Store matched nominal and perturbed histories on disk in small blocks.
TRIAL = np.dtype(
    [
        ("angles", "f8", (grip.WIDTH,)),
        ("nominal_angles", "f8", (grip.WIDTH,)),
        ("target", "f8", (2,)),
        ("state", "f8", (85,)),
        ("nominal_state", "f8", (85,)),
        ("dynamic", "f8", (7,)),
        ("lag", "f8"),
        ("offset", "f8", (3,)),
        ("shift", "f8", (5,)),
    ]
)


def variation(index):
    rng = np.random.default_rng([index, SEED])
    z = rng.uniform(-1, 1, 5)
    if index % 4 == 0:
        z[1:] = 0.0
    if index % 4 == 1:
        z[0] = 0.0
    if index % 5 == 3:
        z[1:] *= 0.2
    if index % 7 == 0:
        z[0] = np.sign(z[0]) * rng.uniform(0.85, 1)
    return z * LIMITS


def unpack(values):
    mass, mu, kp, kv, inertia, armature, drag = values
    return dict(
        mass=mass,
        friction=mu,
        dynamics=ArmDynamics(
            kp_scale=kp,
            kv_scale=kv,
            mass_scale=inertia,
            armature_scale=armature,
            damping=drag,
        ),
    )


def paired_condition(index, slot):
    """Replay one varied lift in a physical arena with the original noisy batch.

    The policy sees the same local target as in the launch bank. The robot
    faces along +X, so placing the shot only translates the two free bodies.
    Preserve the exact generator state *after* the reset draws, before both
    bias and jitter, without giving any of this information to the controller.
    """
    if (
        type(index) is not int
        or index < 0
        or type(slot) is not int
        or not 0 <= slot < SHOTS
    ):
        raise ValueError("Expected a nonnegative profile and a valid paired slot")
    profile = domain._contact_profile(index, smooth=True)
    offsets, lag, targets, sigma, rng = domain._contact_reset(index, smooth=True)
    radius, *pads = variation(index)
    target = targets[slot]
    angle = float(np.degrees(np.arctan2(target[1], target[0])))
    spot = Spot(
        f"paired-{index:05d}-{slot:02d}", float(np.linalg.norm(target)), angle, angle
    )
    return dict(
        spot=asdict(spot),
        offset=offsets[slot].tolist(),
        delay=int(lag[slot]),
        mass=float(profile["mass"]),
        friction=float(profile["friction"]),
        dynamics=asdict(profile["dynamics"]),
        radius=float(BALL_RADIUS + radius * 1e-3),
        rubber=asdict(RubberDynamics(*(1 + np.asarray(pads)))),
        encoder_sigma=float(sigma),
        noise_seed=rng.bit_generator.state,
        noise_slot=slot,
        noise_batch=SHOTS,
    )


def paired(source, index, *, lift=None):
    profile = domain._contact_profile(index, smooth=True)
    offsets, lag, targets, sigma, rng = domain._contact_reset(index, smooth=True)
    shift = variation(index)
    rows = np.empty(SHOTS, dtype=TRIAL)
    rows["target"], rows["lag"], rows["offset"], rows["shift"] = (
        targets,
        lag,
        offsets,
        shift,
    )
    dynamics = profile["dynamics"]
    rows["dynamic"] = [
        profile["mass"],
        profile["friction"],
        dynamics.kp_scale,
        dynamics.kv_scale,
        dynamics.mass_scale,
        dynamics.armature_scale,
        dynamics.damping,
    ]
    clock = np.maximum(0, np.arange(grip.START + 10) - lag[:, None])
    for prefix, changes in (("nominal_", np.zeros(5)), ("", shift)):
        model = trial_model(source, profile, changes)
        initial, base = _initial(model, offsets)
        if lift is not None:
            angles, state = measured_lift(model, initial, base, lag, lift, sigma, rng)
            rows[prefix + "angles"], rows[prefix + "state"] = angles, state
            continue
        trace = rollout.rollout(model, mj.MjData(model), initial, base[clock])[0]
        rows[prefix + "state"] = trace[np.arange(SHOTS), grip.START + lag - 1]
        rows[prefix + "angles"] = grip.measure(
            trace[..., 8:37], first_step=1, sigma=sigma, seed=deepcopy(rng)
        )
    if not np.isfinite(rows.view(np.float64)).all():
        raise ValueError(f"Invalid paired lift at index {index}")
    return rows


def delayed_lift(base, lag, upper_delta, *, support=None, wrist=None):
    """Issue the entire early correction before applying the motor queue."""
    ticks = np.arange(grip.START + 10)
    n = len(lag)
    commands = np.broadcast_to(base[: len(ticks)], (n, len(ticks), 29)).copy()
    if support is not None:
        if support.ndim != 3 or support.shape[0] != n or support.shape[2] != 17:
            raise ValueError("Expected a batched upper-body support correction")
        window = grip.support_from_steps(support.shape[1])
        commands[:, window.start : grip.START, 12:] += support
    if wrist is not None:
        w = grip.WRIST
        if (
            support is None
            or window != grip.PREPARED_SUPPORT
            or wrist.shape != (n, w.steps, 17)
            or np.any(wrist[:, :, : w.first_motor - 12])
            or not np.isfinite(wrist).all()
        ):
            raise ValueError("Expected a bounded wrist update after prepared support")
        commands[:, w.start : w.stop, 12:] += wrist
    if upper_delta is not None:
        commands[:, grip.EARLY_START : grip.START, 12:] += upper_delta
    return commands[np.arange(n)[:, None], np.maximum(0, ticks - lag[:, None])]


READINGS = np.dtype(
    [(k, "<i4", (grip.EARLY_WIDTH,)) for k in ("angles", "nominal_angles")]
)


def cached_readings(measured):
    """Encode a closed eight-window prefix and check its exact round trip."""
    q = measured[..., : grip.EARLY_WIDTH]
    if q.shape[-1] != grip.EARLY_WIDTH:
        raise ValueError("Incomplete pickup readings")
    values = np.rint(q / grip.RESOLUTION_RAD).astype("<i4")
    if not np.array_equal(values * grip.RESOLUTION_RAD, q):
        raise ValueError("Pickup means are not representable in the encoder grid")
    return values


def save_readings(output, observed):
    """Cache only the two measured histories through the second decision.

    The sensing contract already rounds means to a microradian grid. This
    halves the cache size without reducing the precision of a single mean.
    """
    path = output / "readings.npy"

    def batches():
        for i in range(0, len(observed), 128):
            batch = observed[i : i + 128]
            values = np.empty(batch.shape, dtype=READINGS)
            for key in READINGS.names:
                values[key] = cached_readings(batch[key])
            yield values

    return write_trials(path, READINGS, observed.shape, batches())


def open_readings(folder, digest, profiles):
    path = folder / "readings.npy"
    try:
        verify_samples(path, digest)
    except ValueError as error:
        raise ValueError("Cached pickup readings changed since calibration") from error
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != (profiles, SHOTS) or data.dtype != READINGS:
        raise ValueError("Invalid paired pickup cache")
    return data


def measured_lift(
    model,
    initial,
    base,
    lag,
    weights,
    sigma,
    seed,
    *,
    original=None,
    readings=None,
    substeps=1,
):
    """Replay all enabled decisions in order, including the intervening motion.

    A cached uncorrected trial is valid only up to the FIRST decision.
    Later observations must come from the current support policy. A cache
    recorded during its calibration can skip one redundant prefix simulation.
    Always remeasure and check every decision on the full trajectory.
    """
    from g1_lift_readout import encode, support_delta, support_window

    from embodiedforge.basketball.scene import DT

    if (
        type(substeps) is not int
        or substeps not in (1, 2, 4)
        or model.opt.timestep != DT / substeps
    ):
        raise ValueError("Pickup measurements require the matching integration clock")

    def lift(early):
        signals = encode(early, weights)
        return (signals @ weights["waves"].reshape(signals.shape[1], -1)).reshape(
            len(lag), grip.EARLY_STEPS, 17
        )

    window = support_window(weights) if "support_waves" in weights else None
    return _replay_pickup(
        model,
        initial,
        base,
        lag,
        sigma,
        seed,
        lift,
        window=window,
        support_action=lambda x: support_delta(x, weights),
        substeps=substeps,
        original=original,
        readings=readings,
    )


def actor_lift(model, initial, base, lag, actor, *, sigma, seed):
    """Replay a frozen actor with the same encoder clock as the paired trials."""
    import torch

    def upper(action):
        def evaluate(angles):
            with torch.no_grad():
                return action(torch.from_numpy(angles)).numpy()[:, :, 12:]

        return evaluate

    return _replay_pickup(
        model,
        initial,
        base,
        lag,
        sigma,
        seed,
        upper(actor.lift_delta),
        window=actor.support_window,
        support_action=upper(actor.support_delta),
        wrist_action=upper(actor.wrist_delta)
        if getattr(actor, "wrist_feedback", None) is not None
        else None,
    )


def deployed_lift(
    model,
    initial,
    base,
    lag,
    actor,
    *,
    sigma,
    seed,
    substeps=1,
    record=None,
    noise=None,
):
    """Measure the actual ONNX pickup at a fixed sensor and command rate.

    An optional recorder receives the complete final rollout on the integration
    clock, including sensor readings. No partial decision rollouts are recorded.
    """
    from embodiedforge.basketball.control import pickup_actions
    from embodiedforge.basketball.scene import DT

    actions = pickup_actions(actor)
    window = actor.support_window
    wrist = getattr(actor, "wrist_feedback", None) is not None
    if (
        substeps not in (1, 2, 4)
        or model.opt.timestep != DT / substeps
        or window is None
        or set(actions)
        != (
            {window.readout, grip.EARLY_READOUT}
            | ({grip.WRIST.readout} if wrist else set())
        )
    ):
        raise ValueError("Expected timed pickup decisions at the 500 Hz control rate")

    def upper(action):
        def evaluate(angles):
            out = np.stack([action(x) for x in angles])
            if np.any(out[:, :, :12]) or not np.isfinite(out).all():
                raise ValueError("Invalid deployed upper body pickup")
            return out[:, :, 12:]

        return evaluate

    return _replay_pickup(
        model,
        initial,
        base,
        lag,
        sigma,
        seed,
        upper(actor.early_action),
        window=window,
        support_action=upper(actor.support_action),
        wrist_action=upper(actor.wrist_action) if wrist else None,
        substeps=substeps,
        record=record,
        noise=noise,
    )


def _replay_pickup(
    model,
    initial,
    base,
    lag,
    sigma,
    seed,
    lift,
    *,
    window,
    support_action,
    wrist_action=None,
    original=None,
    readings=None,
    substeps=1,
    record=None,
    noise=None,
):
    sim = mj.MjData(model)

    def simulate(commands, *, final=False):
        # One held motor target per control interval. Read only the final
        # state of each interval, at the same physical times as the policy.
        u = commands if substeps == 1 else commands.repeat(substeps, axis=1)
        path, sensors = rollout.rollout(model, sim, initial, u)
        if final and record is not None:
            record(u, path, sensors)
        if substeps == 1:
            return path
        return path[:, substeps - 1 :: substeps]

    rows = np.arange(len(lag))
    clock = np.maximum(0, np.arange(grip.EARLY_READOUT) - lag[:, None])

    def measure(path, windows):
        if noise is not None:
            if (
                noise.shape != (len(lag), grip.WINDOWS * grip.SAMPLES, grip.CHANNELS)
                or not np.isfinite(noise).all()
            ):
                raise ValueError("Expected a complete encoder noise stream per trial")
            n = windows * grip.SAMPLES
            t = grip.FIRST - 1
            signals = path[:, t : t + n, 8:37][..., grip.JOINTS] + sigma * noise[:, :n]
            return grip.means(signals, windows=windows)
        return grip.measure(
            path[..., 8:37],
            first_step=1,
            sigma=sigma,
            seed=deepcopy(seed),
            windows=windows,
        )

    support = first = None
    if window is not None:
        if original is None:
            path = simulate(base[clock[:, : window.readout]])
            first = measure(path, window.windows)
        else:
            first = original[:, : window.width]
        support = support_action(first)

    wrist = wrist_means = None
    if wrist_action is not None:
        if (
            window != grip.PREPARED_SUPPORT
            or original is not None
            or readings is not None
        ):
            raise ValueError("Wrist feedback requires a fresh prepared pickup")
        before = delayed_lift(base, lag, None, support=support)[:, : grip.WRIST.readout]
        wrist_means = measure(simulate(before), grip.WRIST.windows)
        wrist = wrist_action(wrist_means)

    if readings is not None:
        if (
            support is None
            or original is None
            or readings.shape != (len(rows), grip.EARLY_WIDTH)
        ):
            raise ValueError(
                "Cached pickup readings require the matching paired support trial"
            )
        early = readings * grip.RESOLUTION_RAD
    elif support is not None or original is None:
        controls = (
            base[clock]
            if support is None
            else delayed_lift(base, lag, None, support=support, wrist=wrist)[
                :, : grip.EARLY_READOUT
            ]
        )
        prefix = simulate(controls)
        early = measure(prefix, grip.EARLY_WINDOWS)
    else:
        early = original[:, : grip.EARLY_WIDTH]

    commands = delayed_lift(base, lag, lift(early), support=support, wrist=wrist)
    path = simulate(commands, final=True)
    angles = measure(path, grip.WINDOWS)
    if (
        not np.array_equal(early, angles[:, : grip.EARLY_WIDTH])
        or (first is not None and not np.array_equal(first, angles[:, : window.width]))
        or (
            wrist_means is not None
            and not np.array_equal(wrist_means, angles[:, : grip.WRIST.width])
        )
    ):
        raise ArithmeticError("Pickup feedback changed its own input")
    return angles, path[rows, grip.START + lag - 1]


def adjusted(source, index, original, lift, *, readings=None):
    """Reuse each fixed approach strictly up to the first sensor decision.

    Skip a zero correction only when there is no preceding support pulse.
    Verify all observations through the active decisions at bit precision.
    """
    from g1_lift_readout import encode

    offsets, lag, targets, sigma, rng = domain._contact_reset(index, smooth=True)
    if not all(
        np.array_equal(original[key], value)
        for key, value in (("offset", offsets), ("target", targets), ("lag", lag))
    ):
        raise ValueError("Reset distribution changed since the paired lift")
    profile = unpack(original["dynamic"][0])
    rows = original.copy()
    for prefix, changes in (("nominal_", np.zeros(5)), ("", original["shift"][0])):
        before = rows[prefix + "angles"]
        if (
            "support_waves" not in lift
            and not encode(before[:, : grip.EARLY_WIDTH], lift).any()
        ):
            continue
        model = trial_model(source, profile, changes)
        initial, base = _initial(model, offsets)
        angles, state = measured_lift(
            model,
            initial,
            base,
            lag,
            lift,
            sigma,
            rng,
            original=before,
            readings=None if readings is None else readings[prefix + "angles"],
        )
        rows[prefix + "angles"] = angles
        rows[prefix + "state"] = state
    if not np.isfinite(rows.view(np.float64)).all():
        raise ValueError(f"Invalid adjusted lift at index {index}")
    return rows


def load_trials(path, source):
    info = json.loads((path / "run.json").read_bytes())
    model = build_scene(source, form="adaptive")
    data = path / "pairs.npy"
    if (
        info["court_sha256"] != file_sha256(source)
        or info["contract"] != contract(model)
        or info.get("training_profiles") != info["profiles"] * 13 // 16
        or info.get("shots_per_profile") != SHOTS
        or (
            "lift_sha256" in info
            and file_sha256(path / "lift.npz") != info["lift_sha256"]
        )
    ):
        raise ValueError("Paired lifts do not match the current court or profile")
    verify_samples(data, info["pairs_sha256"])
    rows = np.load(data, mmap_mode="r", allow_pickle=False)
    if rows.dtype != TRIAL or rows.shape != (info["profiles"], SHOTS):
        raise ValueError("Unexpected lift data layout")
    check_readings(rows)
    return rows, info


def transferred_lift(source, directory):
    """Transfer only weights. Remeasure every encoder window on the new hand."""
    from g1_lift_readout import load_weights, support_window

    from embodiedforge.basketball.scene import (
        CRADLE_COURT_SHA256,
        MIDDLE_CAPSULE_SHA256,
    )

    path = directory / "lift.npz"
    info = json.loads((directory / "run.json").read_bytes())
    weights = load_weights(path)
    digest = file_sha256(path)
    if (
        file_sha256(source) != MIDDLE_CAPSULE_SHA256
        or info.get("court_sha256") != CRADLE_COURT_SHA256
        or info.get("lift_sha256") != digest
        or info.get("timing") != grip.lift_contract()
        or "support_waves" not in weights
        or info.get("support_timing") != support_window(weights).contract()
    ):
        raise ValueError("Expected a calibrated cradle pickup and middle capsule court")
    if "transition" in info:
        from fit_g1_transition import verify

        verify(directory, info, weights)
    return weights, dict(
        transfer_court_sha256=info["court_sha256"],
        transfer_run_sha256=file_sha256(directory / "run.json"),
        lift_sha256=digest,
        support_timing=info["support_timing"],
    )


def rise_calibration(source, directory, info, *, prepared=False):
    """Match a rise update to the same court, reset distribution and pickup."""
    from g1_rise import load_update

    from embodiedforge.basketball.scene import (
        CRADLE_COURT_SHA256,
        MIDDLE_CAPSULE_SHA256,
    )

    if (
        info.get("court_sha256") != MIDDLE_CAPSULE_SHA256
        or info.get("transfer_court_sha256") != CRADLE_COURT_SHA256
        or not info.get("transfer_run_sha256")
        or "initial_pairs_sha256" in info
        or "rise_run_sha256" in info
        or not info.get("lift_sha256")
        or info.get("support_timing") != grip.PREPARED_SUPPORT.contract()
        or info.get("mujoco") != mj.__version__
        or info.get("shift_seed") != SEED
        or info.get("shift_limits") != LIMITS.tolist()
    ):
        raise ValueError("Expected the original measured middle capsule pickup")
    details = {}
    if prepared:
        from g1_prepared_support import load_prepared

        (_, weights), run = load_prepared(directory, source, info["lift_sha256"])
        details = dict(
            prepared_run_sha256=file_sha256(directory / "run.json"),
            support_run_sha256=run["support_run_sha256"],
        )
    else:
        (_, weights), run = load_update(directory, source, info["lift_sha256"])
    if run.get("pairs_sha256", info["pairs_sha256"]) != info["pairs_sha256"]:
        raise ValueError("Different training pairs for the rise calibration")
    return weights, dict(
        transfer_court_sha256=info["transfer_court_sha256"],
        transfer_run_sha256=info["transfer_run_sha256"],
        rise_run_sha256=run["rise_run_sha256"]
        if prepared
        else file_sha256(directory / "run.json"),
        **details,
        previous_pairs_sha256=info["pairs_sha256"],
        previous_lift_sha256=info["lift_sha256"],
        lift_sha256=run["lift_sha256"],
        support_timing=run["support_timing"],
    )


def generate(
    source,
    output,
    profiles,
    workers,
    reuse=None,
    lift=None,
    transfer_lift=None,
    rise_lift=None,
    prepared_lift=None,
):
    if prepared_lift is not None:
        if rise_lift is not None:
            raise ValueError("Choose one of --prepared-lift or --rise-lift")
        rise_lift = prepared_lift
    lineage = {}
    readings = None
    if rise_lift is not None:
        if reuse is None or lift is not None or transfer_lift is not None:
            raise ValueError("Use --rise-lift only with --reuse of its predecessor")
        data_in, info = load_trials(reuse, source)
        profiles = len(data_in)
        weights, lineage = rise_calibration(
            source, rise_lift, info, prepared=prepared_lift is not None
        )
    if transfer_lift is not None:
        if reuse is not None or lift is not None:
            raise ValueError("A changed hand needs fresh observations, without reuse")
        transferred, lineage = transferred_lift(source, transfer_lift)
    if rise_lift is None and (reuse is None) != (lift is None):
        raise ValueError("Supply both the original trials and the lift calibration")
    if lift is not None:
        from g1_lift_readout import load_weights

        data_in, info = load_trials(reuse, source)
        result = json.loads((lift / "run.json").read_bytes())
        digest = file_sha256(lift / "lift.npz")
        if (
            "lift_sha256" in info
            or result.get("pairs_sha256") != info["pairs_sha256"]
            or result.get("court_sha256") != info["court_sha256"]
            or result.get("lift_sha256") != digest
            or result.get("timing") != grip.lift_contract()
            or info.get("mujoco") != mj.__version__
            or info.get("shift_seed") != SEED
            or info.get("shift_limits") != LIMITS.tolist()
        ):
            raise ValueError("Incompatible initial lift trials or calibration")
        profiles = len(data_in)
        weights = load_weights(lift / "lift.npz")
        if "transition" in result:
            from fit_g1_transition import verify

            verify(lift, result, weights)
        lineage = dict(initial_pairs_sha256=info["pairs_sha256"], lift_sha256=digest)
        if "support_waves" in weights:
            from g1_lift_readout import support_window

            if result.get("support_timing") != support_window(weights).contract():
                raise ValueError("Incompatible three-finger support timing")
            lineage["support_timing"] = result["support_timing"]
            if "readings_sha256" in result and (lift / "readings.npy").is_file():
                readings = open_readings(lift, result["readings_sha256"], profiles)
                lineage["readings_sha256"] = result["readings_sha256"]

    def simulate(i):
        if transfer_lift is not None:
            return paired(source, i, lift=transferred)
        if rise_lift is not None:
            row = data_in[i]
            if prepared_lift is not None:
                from g1_prepared_support import check_reset

                current = paired(source, i, lift=weights)
                check_reset(current, row)
                return current
            # Reuse only decision inputs. Start both bodies at reset and
            # remeasure every sensor and launch state, including the prefix.
            cache = {key: cached_readings(row[key]) for key in READINGS.names}
            return adjusted(source, i, row, weights, readings=cache)
        if lift is None:
            return paired(source, i)
        return adjusted(
            source,
            i,
            data_in[i],
            weights,
            readings=None if readings is None else readings[i],
        )

    if workers < 1 or profiles < 16 or profiles % 16:
        raise ValueError("Choose a positive worker count and a multiple of 16 profiles")
    model = build_scene(source, form="adaptive")
    if not smooth(model):
        raise ValueError("Paired lifts require progressive rubber")
    output.mkdir(exist_ok=False, parents=True)
    calibration = transfer_lift or lift or rise_lift
    if calibration is not None:
        file = output / "lift.npz"
        copyfile(calibration / "lift.npz", file)
        if file_sha256(file) != lineage["lift_sha256"]:
            raise ValueError("Pickup weights changed before recording")

    def batches():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for first in range(0, profiles, 128):
                stop = min(first + 128, profiles)
                for rows in pool.map(simulate, range(first, stop)):
                    yield rows[None]
                if not first or stop % 512 == 0 or stop == profiles:
                    print(f"paired lifts {stop}/{profiles}", flush=True)

    digest = write_trials(output / "pairs.npy", TRIAL, (profiles, SHOTS), batches())
    if reuse is not None:
        verify_samples(reuse / "pairs.npy", info["pairs_sha256"])
        if readings is not None:
            verify_samples(lift / "readings.npy", result["readings_sha256"])
    write_json(
        output / "run.json",
        dict(
            profiles=profiles,
            training_profiles=profiles * 13 // 16,
            shots_per_profile=SHOTS,
            mujoco=mj.__version__,
            setting=domain.settings(profiles, transition=True, smooth=True),
            shift_seed=SEED,
            shift_limits=LIMITS.tolist(),
            contract=contract(model),
            court_sha256=file_sha256(source),
            pairs_sha256=digest,
            **lineage,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profiles", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--reuse", type=Path, help="original paired lifts, sets profile count"
    )
    parser.add_argument(
        "--lift", type=Path, help="early pickup calibration for --reuse"
    )
    parser.add_argument(
        "--transfer-lift",
        type=Path,
        help="Recompute every pickup measurement on the middle capsule court",
    )
    parser.add_argument(
        "--rise-lift",
        type=Path,
        help="Recompute paired launches after a late support pulse using --reuse",
    )
    parser.add_argument(
        "--prepared-lift",
        type=Path,
        help="Match the original reset but remeasure both decisions after early support training",
    )
    generate(**vars(parser.parse_args()))
