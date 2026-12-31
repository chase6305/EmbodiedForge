"""Recalibrate pickup sensing after adding three-finger support.

Only the first reading is unchanged. The first pulse changes the means
that follow. Replay both partners with that pulse before fitting the
second decision. Hold the original pickup waves fixed during this fit.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_ball_trials import (
    SHOTS,
    TRIAL,
    delayed_lift,
    domain,
    load_trials,
    save_readings,
    unpack,
)
from g1_contact_trials import trial_model
from g1_lift_readout import (
    fit_readout,
    load_weights,
    support_delta,
    support_window,
    validate_readout,
)
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# Only 120 angles per partner and the supervised labels enter fit_readout.
FIELDS = ("dynamic", "shift", "offset", "lag")
SAMPLES = np.dtype(
    [(name, TRIAL.fields[name][0]) for name in FIELDS]
    + [(name, "f8", (grip.EARLY_WIDTH,)) for name in ("angles", "nominal_angles")]
)


def observe(source, index, original, weights):
    offsets, lag, _, sigma, rng = domain._contact_reset(index, smooth=True)
    if not np.array_equal(offsets, original["offset"]) or not np.array_equal(
        lag, original["lag"]
    ):
        raise ValueError("Incompatible support reset")
    profile = unpack(original["dynamic"][0])
    result = np.empty(SHOTS, dtype=SAMPLES)
    window = support_window(weights)
    for key in FIELDS:
        result[key] = original[key]
    for key, change in (
        ("nominal_angles", np.zeros(5)),
        ("angles", original["shift"][0]),
    ):
        first = original[key][:, : window.width]
        support = support_delta(first, weights)
        model = trial_model(source, profile, change)
        initial, base = _initial(model, offsets)
        commands = delayed_lift(base, lag, None, support=support)
        trace = rollout.rollout(
            model, mj.MjData(model), initial, commands[:, : grip.EARLY_READOUT]
        )[0]
        angles = grip.measure(
            trace[..., 8:37],
            first_step=1,
            sigma=sigma,
            seed=deepcopy(rng),
            windows=grip.EARLY_WINDOWS,
        )
        if not np.isfinite(angles).all() or not np.array_equal(
            first, angles[:, : window.width]
        ):
            raise ArithmeticError(
                "The first pulse changed the observations used to select it"
            )
        result[key] = angles
    return result


def fit(source, trials, support, carry, output, workers, cache_readings=False):
    if workers < 1:
        raise ValueError("Expected a positive worker count")
    data, info = load_trials(trials, source)
    base = json.loads((carry / "run.json").read_bytes())
    run = json.loads((support / "run.json").read_bytes())
    if (
        "lift_sha256" in info
        or info["mujoco"] != mj.__version__
        or run["kind"] != "g1-three-finger-support"
        or base["timing"] != grip.LIFT.contract()
        or run["support_sha256"] != file_sha256(support / "support.npz")
        or base["lift_sha256"] != file_sha256(carry / "lift.npz")
        or any(
            info[k] != record[k]
            for k in ("pairs_sha256", "court_sha256")
            for record in (base, run)
        )
    ):
        raise ValueError("Expected matched support, pickup and unmodified paired lifts")
    original = load_weights(carry / "lift.npz")
    if "support_waves" in original:
        raise ValueError("Expected the original eight-window calibration")
    with np.load(support / "support.npz", allow_pickle=False) as f:
        weights = dict(f)
    cut = info["training_profiles"]
    if cut != run["training_profiles"]:
        raise ValueError("Different training split for support and lift")
    window = support_window(weights)
    if run["timing"] != window.contract():
        raise ValueError("Incompatible support timing")
    if window.windows == grip.QUICK_SUPPORT.windows:
        from audit_g1_support_gradient import snapshots

        snapshots(source, support)
    else:
        for key, value in fit_readout(data[:cut], window).items():
            np.testing.assert_allclose(weights[key], value, atol=1e-11, rtol=1e-10)
    output.mkdir(parents=True, exist_ok=False)
    # At 8,192 worlds this array uses about 450 MiB. Keep the raw full
    # trajectories out of it and bound the submission queue independently.
    result = np.empty(data.shape, dtype=SAMPLES)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for first in range(0, len(data), 128):
            end = min(first + 128, len(data))
            batch = pool.map(
                lambda i: observe(source, i, data[i], weights), range(first, end)
            )
            for i, row in enumerate(batch, first):
                result[i] = row
            if not first or end % 512 == 0 or end == len(data):
                print("observed", end, len(data), flush=True)
    updated = fit_readout(result[:cut])
    path = output / "lift.npz"
    np.savez(path, **weights, **updated, waves=original["waves"])
    load_weights(path)
    report = dict(
        kind="g1-support-pickup",
        lift_sha256=file_sha256(path),
        initial_sha256=base["lift_sha256"],
        support_sha256=run["support_sha256"],
        court_sha256=info["court_sha256"],
        pairs_sha256=info["pairs_sha256"],
        support_timing=window.contract(),
        timing=grip.LIFT.contract(),
        training_profiles=cut,
        training_pairs=result[:cut].size,
        original=validate_readout(data[cut:], original),
        uncalibrated=validate_readout(result[cut:], original),
        calibrated=validate_readout(result[cut:], updated),
    )
    if cache_readings:
        report["readings_sha256"] = save_readings(output, result)
    write_json(output / "run.json", report)
    print(report["calibrated"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trials", "support", "carry", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--cache-readings",
        action="store_true",
        help="Keep the paired means for the next full replay (210 MiB for 8192 profiles)",
    )
    fit(**vars(parser.parse_args()))
