"""Recalibrate the nominal release after optimizing the shooting fingers.

Reuse only the nominal prefix of each paired lift, ending immediately
before the first launch command takes effect. Every correction target
comes from a new MuJoCo launch, including during validation.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from g1_ball_trials import SHOTS, load_trials, unpack, verify_samples
from g1_contact_trials import trial_model

from embodiedforge.basketball import adaptive_residual as aim
from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def examples(actor, source, rows):
    """The original policy's nominal lift is independent of the new shot."""
    model = trial_model(source, unpack(rows["dynamic"][0]), np.zeros(5))
    return aim.launch_examples(
        actor,
        model,
        rows["nominal_state"].copy(),
        torch.from_numpy(rows["nominal_angles"].copy()),
        rows["target"].copy(),
    )


@torch.no_grad()
def transfer(actor, reference, measured, window=grip.SUPPORT):
    """Transfer the existing finger, stance and aim sensors to a new lift.

    Use nominal twins from the training partition only. Fit all 29 latent
    coordinates in one solve and fold the intercept into each readout.
    The copied arm motion can now supply reasonable calibration launches.
    """
    from g1_ball_readout import whitening

    if (
        reference.shape != measured.shape
        or not reference.size
        or not all(
            np.array_equal(reference[k], measured[k])
            for k in ("target", "offset", "dynamic", "lag")
        )
        or not np.array_equal(
            reference["nominal_angles"][..., : window.width],
            measured["nominal_angles"][..., : window.width],
        )
    ):
        raise ValueError("Expected matched nominal sensor histories")
    current = measured["nominal_angles"]
    previous = reference["nominal_angles"]
    origin = actor.center.numpy()[0]
    mean_new, mean_old = (z.mean(axis=(0, 1)) for z in (current, previous))
    axes = torch.cat(
        (actor.projection, actor.finger_sensor[1:], actor.stance_sensor[1:]), dim=1
    ).numpy()
    bias = torch.cat(
        (-actor.origin, actor.finger_sensor[:1], actor.stance_sensor[:1]), dim=1
    ).numpy()[0]
    basis = whitening()
    gram = np.zeros((grip.WIDTH, grip.WIDTH))
    rhs = np.zeros_like(axes)
    for i in range(0, len(reference), 128):
        x = (current[i : i + 128].reshape(-1, grip.WIDTH) - mean_new) @ basis
        y = (previous[i : i + 128].reshape(-1, grip.WIDTH) - mean_old) @ axes
        gram += x.T @ x
        rhs += x.T @ y
    gram.flat[:: grip.WIDTH + 1] += reference.size * 0.00002**2
    updated = basis @ np.linalg.solve(gram, rhs)
    offset = (mean_old - origin) @ axes + bias + (origin - mean_new) @ updated
    modes = actor.projection.shape[1]
    actor.projection.copy_(torch.from_numpy(updated[:, :modes]))
    actor.origin.copy_(torch.from_numpy(-offset[:modes])[None])
    for sensor, ix in (
        (actor.finger_sensor, slice(modes, -1)),
        (actor.stance_sensor, slice(-1, None)),
    ):
        sensor[0].copy_(torch.from_numpy(offset[ix]))
        sensor[1:].copy_(torch.from_numpy(updated[:, ix]))


def launches(actor, source, rows, workers, *, pickup=None):
    data = torch.empty(len(rows), SHOTS, grip.WIDTH + 4, dtype=torch.float64)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for first in range(0, len(rows), 128):
            end = min(len(rows), first + 128)
            group = pool.map(
                lambda trial: examples(actor, source, trial), rows[first:end]
            )
            for j, batch in enumerate(group, first):
                data[j].copy_(batch)
            if not first or end % 512 == 0 or end == len(rows):
                print(f"nominal launches {end}/{len(rows)}", flush=True)
    # Recreate a few complete lifts on both sides of the train/test split.
    for i in (0, len(rows) * 13 // 16 - 1, len(rows) * 13 // 16, len(rows) - 1):
        if pickup is None:
            expected = aim._example(actor, source, i)
        else:
            from g1_ball_trials import adjusted, paired

            fresh = adjusted(source, i, paired(source, i), pickup)
            expected = examples(actor, source, fresh)
        torch.testing.assert_close(data[i], expected, rtol=0, atol=0)
    return data.flatten(0, 1)


def capsule_lift(initial, actor, trials, meta):
    """Check the transferred initializer against the *new* measured pickup."""
    from g1_lift_readout import load_weights, support_window

    from embodiedforge.basketball.hand_geometry import MIDDLE_END_MM
    from embodiedforge.basketball.scene import (
        CRADLE_COURT_SHA256,
        MIDDLE_CAPSULE_SHA256,
    )

    path = initial / "run.json"
    info = json.loads(path.read_bytes())
    weights = trials / "lift.npz"
    if (
        info.get("kind") != "g1-middle-capsule"
        or info.get("checkpoint_sha256") != actor.source_sha256
        or info.get("court_sha256") != MIDDLE_CAPSULE_SHA256
        or info.get("transfer_court_sha256") != CRADLE_COURT_SHA256
        or not info.get("transfer_run_sha256")
        or actor.lift_feedback is not None
        or info.get("lift_sha256") != file_sha256(weights)
        or meta["contract"].get("middle_capsule_end_mm") != list(MIDDLE_END_MM)
        or "initial_pairs_sha256" in meta
        or any(
            info[k] != meta.get(k)
            for k in (
                "court_sha256",
                "transfer_court_sha256",
                "transfer_run_sha256",
                "lift_sha256",
                "support_timing",
            )
        )
    ):
        raise ValueError("Expected fresh middle capsule trials from this pickup")
    pickup = load_weights(weights)
    if info["support_timing"] != support_window(pickup).contract():
        raise ValueError("Inconsistent middle capsule pickup timing")
    return pickup, dict(
        lift_sha256=info["lift_sha256"],
        transfer_run_sha256=info["transfer_run_sha256"],
        capsule_sha256=file_sha256(path),
    )


def rise_transfer(
    source, initial, actor, trials, meta, data, previous, *, prepared_support=False
):
    """Refit the latent arm and stance readouts on matched training lifts."""
    from g1_rise import prepared

    from embodiedforge.basketball.scene import MIDDLE_CAPSULE_SHA256

    raw, old = load_trials(previous, source)
    info = json.loads((initial / "run.json").read_bytes())
    if (
        info.get("kind") != "g1-nominal-inverse"
        or info.get("checkpoint_sha256") != actor.source_sha256
        or info.get("court_sha256") != MIDDLE_CAPSULE_SHA256
        or not info.get("capsule_sha256")
        or actor.lift_feedback is not None
        or not meta.get("rise_run_sha256")
        or prepared_support != bool(meta.get("prepared_run_sha256"))
        or prepared_support != bool(meta.get("support_run_sha256"))
        or "rise_run_sha256" in old
        or meta.get("previous_pairs_sha256") != old["pairs_sha256"]
        or meta.get("previous_lift_sha256") != old.get("lift_sha256")
        or not meta.get("transfer_run_sha256")
        or meta.get("support_timing") != grip.PREPARED_SUPPORT.contract()
        or any(
            info.get(key) != old.get(key)
            for key in (
                "court_sha256",
                "pairs_sha256",
                "lift_sha256",
                "transfer_run_sha256",
            )
        )
        or any(
            meta.get(key) != old.get(key)
            for key in (
                "setting",
                "mujoco",
                "transfer_run_sha256",
                "transfer_court_sha256",
                "shift_seed",
                "shift_limits",
                "training_profiles",
                "support_timing",
            )
        )
        or raw.shape != data.shape
    ):
        raise ValueError("Rise transfer requires the matching nominal pickup and pairs")
    extras = {}
    window = grip.LIFT
    if prepared_support:
        from g1_lift_readout import load_weights
        from g1_prepared_support import check_pair

        pickup = load_weights(trials / "lift.npz")
        check_pair(load_weights(previous / "lift.npz"), pickup)
        window = grip.PREPARED_SUPPORT
        extras = {
            key: meta[key] for key in ("prepared_run_sha256", "support_run_sha256")
        }
    else:
        _, pickup = prepared([previous / "lift.npz", trials / "lift.npz"])
    for start in range(0, len(data), 128):
        current = data[start : start + 128]
        before = raw[start : start + 128]
        if any(
            not np.array_equal(current[key], before[key])
            for key in ("target", "lag", "offset", "shift", "dynamic")
        ) or any(
            not np.array_equal(
                current[key][..., : window.width],
                before[key][..., : window.width],
            )
            for key in ("angles", "nominal_angles")
        ):
            raise ValueError("Changed pickup observations before the rise")
    cut = meta["training_profiles"]
    transfer(actor, raw[:cut], data[:cut], window)
    verify_samples(previous / "pairs.npy", old["pairs_sha256"])
    return pickup, dict(
        lift_sha256=meta["lift_sha256"],
        transfer_run_sha256=meta["transfer_run_sha256"],
        capsule_sha256=info["capsule_sha256"],
        rise_run_sha256=meta["rise_run_sha256"],
        previous_pairs_sha256=meta["previous_pairs_sha256"],
        previous_lift_sha256=meta["previous_lift_sha256"],
        **extras,
    )


def fit(
    source,
    initial,
    trials,
    output,
    workers=1,
    epochs=240,
    original_trials=None,
    retune_release=False,
    retune_middle=False,
    previous_rise=None,
    previous_prepared=None,
):
    if min(workers, epochs) < 1:
        raise ValueError("Expected positive worker and epoch counts")
    torch.set_num_threads(1)
    if (
        sum(
            (
                retune_release,
                retune_middle,
                original_trials is not None,
                previous_rise is not None,
                previous_prepared is not None,
            )
        )
        > 1
    ):
        raise ValueError("Choose a single pickup or release transfer")
    if retune_release:
        from fit_g1_traction import load, release_lineage

        model, actor, data, meta = load(source, initial, trials, tuned=True)
    else:
        model = build_scene(source, form="adaptive")
        actor = read_policy(model, initial).requires_grad_(False)
        data, meta = load_trials(trials, source)
    setting = aim.settings(len(data), transition=True, smooth=True)
    pickup = None
    lineage = {}
    if previous_rise is not None or previous_prepared is not None:
        pickup, lineage = rise_transfer(
            source,
            initial,
            actor,
            trials,
            meta,
            data,
            previous_prepared or previous_rise,
            prepared_support=previous_prepared is not None,
        )
    elif retune_middle:
        pickup, lineage = capsule_lift(initial, actor, trials, meta)
    elif retune_release:
        from g1_lift_readout import load_weights

        pickup = load_weights(trials / "lift.npz")
        lineage = dict(
            lift_sha256=meta["lift_sha256"],
            **release_lineage(meta),
            traction_sha256=file_sha256(initial / "run.json"),
        )
    elif original_trials is not None:
        from g1_lift_readout import load_weights, support_window

        raw, old = load_trials(original_trials, source)
        if (
            meta.get("initial_pairs_sha256") != old["pairs_sha256"]
            or old["training_profiles"] != meta["training_profiles"]
            or "lift_sha256" in old
            or "lift_sha256" not in meta
        ):
            raise ValueError("Incompatible three-finger transfer trials")
        pickup = load_weights(trials / "lift.npz")
        if "support_waves" not in pickup:
            raise ValueError("Missing three-finger calibration")
        cut = meta["training_profiles"]
        window = support_window(pickup)
        if meta.get("support_timing") != window.contract():
            raise ValueError("Incompatible early support timing")
        transfer(actor, raw[:cut], data[:cut], window)
        verify_samples(original_trials / "pairs.npy", old["pairs_sha256"])
        lineage = dict(
            lift_sha256=meta["lift_sha256"], initial_pairs_sha256=old["pairs_sha256"]
        )
    if (
        not actor.calibrated_rubber
        or actor.ball_response is not None
        or not actor.smooth
        or not actor.transition
        or ("lift_sha256" in meta and pickup is None)
        or meta["mujoco"] != mj.__version__
        or json.loads(json.dumps(setting)) != meta["setting"]
    ):
        raise ValueError(
            "Expected the original nominal paired lift and calibrated release"
        )
    output.mkdir(parents=True, exist_ok=False)

    def collect(policy, xml, threads, count):
        if count != len(data):
            raise ValueError("Unexpected number of lift profiles")
        labels = launches(policy, xml, data, threads, pickup=pickup)
        verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
        if pickup is not None:
            # Re-estimate the quadratic aim on the observed lift itself.
            # The finger and stance projections already drive these labels.
            from embodiedforge.basketball.drive_fit import _fit

            _fit(policy, labels[: meta["training_profiles"] * SHOTS])
        return labels

    history = []
    for entry in aim.fit(actor, source, workers, len(data), epochs, examples=collect):
        print(json.dumps(entry, allow_nan=False), flush=True)
        history.append(entry)
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    write_json(
        output / "run.json",
        dict(
            kind="g1-nominal-inverse",
            **lineage,
            initial_sha256=actor.source_sha256,
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            checkpoint_sha256=file_sha256(path),
            command_bounds=actor.command_margin(model),
            history=history,
            setting=setting,
            versions=dict(mujoco=mj.__version__, torch=torch.__version__),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "initial", "trials", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument(
        "--original-trials",
        type=Path,
        help="Matched uncorrected lifts for recalibrating after three-finger support",
    )
    parser.add_argument(
        "--retune-release",
        action="store_true",
        help="Refit the aim after optimizing traction on the same measured lifts",
    )
    parser.add_argument(
        "--retune-middle",
        action="store_true",
        help="Recalibrate a transferred shot on newly measured middle capsule lifts",
    )
    parser.add_argument(
        "--previous-rise",
        type=Path,
        help="Original paired lifts for retuning a late support pulse",
    )
    parser.add_argument(
        "--previous-prepared",
        type=Path,
        help="Match the 36-pose readout and refit on fresh observations of the early support",
    )
    fit(**vars(parser.parse_args()))
