"""Supplement the paired inverse with independently sampled near-corner lifts.

The hand parameters and the motor signs use different random streams. The
extra shots are for training only. Validation always uses the original,
disjoint set of paired worlds. A frozen pickup supplies all early controls.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_ball_trials import SHOTS, TRIAL, cached_readings, measured_lift, unpack
from g1_contact_trials import trial_model
from g1_lift_readout import load_weights
from g1_lift_storage import check_readings, verify_samples, write_trials

from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SEED = 42610195
DTYPE = np.dtype(
    [(k, TRIAL.fields[k][0]) for k in TRIAL.names if not k.startswith("nominal_")]
)
CENTER = np.array([0.605, 0.925, 1, 1, 1, 1, 0.01])
DRIVE = np.array([0.025, 0.175, 0.03, 0.03, 0.01, 0.025, 0.01])
OFFSET = np.array([0.003, 0.002, 0.002])


def sample(index, *, boundary=False):
    """Sample one contact model and 28 independent delayed throws."""
    motor, rubber, rng = (np.random.default_rng([SEED, index, k]) for k in range(3))
    # Each cycle of 128 sign patterns is permuted before magnitudes change.
    # A cycle contains both heavy and light balls on every response.
    sign = 2 * np.unpackbits(np.uint8((index * 83 + 21) % 128))[1:].astype(float) - 1
    if boundary:
        z = sign * motor.uniform(0.979, 1.005, 7)
    elif motor.uniform() < 0.64:
        z = sign * motor.uniform(0.975, 1.003, 7)
    else:
        z = motor.uniform(-1, 1, 7)
    z[-1] = np.clip(z[-1], -1, 1)
    varied = CENTER + DRIVE * z
    direction = rubber.choice([-1.0, 1.0], 5)
    mode = rubber.uniform()
    r = rubber.uniform(-1.54, 1.54)
    pads = rubber.uniform(-0.043, 0.043, 4)
    if boundary:
        # The side of the target must not select the lateral reset or
        # the pad signs. At nominal radius include both changed and
        # unchanged pads, independent of the motor profile.
        pads = direction[1:] * rubber.uniform(0.036, 0.044, 4)
        if mode < 0.40:
            r = 0.0
        elif mode < 0.70:
            r = direction[0] * rubber.uniform(1.42, 1.54)
        if mode < 0.105:
            pads[:] = 0.0
    elif mode < 0.53:
        r = direction[0] * rubber.uniform(1.38, 1.55)
        pads = direction[1:] * rubber.uniform(0.033, 0.045, 4)
    elif mode < 0.72:
        r = 0.0
    elif mode < 0.79:
        pads[:] = 0.0
    reset = np.zeros(SHOTS, dtype=DTYPE)
    reset["dynamic"] = varied
    reset["shift"] = np.r_[r, pads]
    reset["offset"] = rng.uniform(-1, 1, (SHOTS, 3)) * OFFSET
    reset["target"] = rng.uniform([1.968, -0.075], [3.238, 0.075], (SHOTS, 2))
    reset["lag"] = rng.integers(0, 11, SHOTS)
    n = 24 if boundary else 18
    reset["offset"][:n] = (
        np.sign(reset["offset"][:n]) * rng.uniform(0.959, 1.003, (n, 3)) * OFFSET
    )
    p = rng.permutation(n)
    d = np.repeat([2.0, 2.60, 3.20], 2)[p % 6]
    reset["target"][:n, 0] = d + rng.uniform(-0.026, 0.026, n)
    reset["target"][:n, 1] = d * (2 * (p % 2) - 1) * rng.uniform(0.0207, 0.0246, n)
    reset["lag"][:n] = rng.choice([0, 4, 7, 10], n)
    if boundary:
        # Cross all eight reset signs with each of the three ranges.
        corners = (
            2
            * np.unpackbits(np.arange(8, dtype=np.uint8)[:, None], axis=1)[
                :, -3:
            ].astype(float)
            - 1
        )
        order = np.concatenate([rng.permutation(8) for _ in range(3)])
        reset["offset"][p] = corners[order] * rng.uniform(0.977, 1.002, (n, 3)) * OFFSET
        distance = np.repeat([2.0, 2.60, 3.20], 8)
        reset["target"][p, 0] = distance + rng.uniform(-0.012, 0.012, n)
        reset["target"][p, 1] = (
            distance * rng.choice([-1, 1], n) * rng.uniform(0.0209, 0.0241, n)
        )
        reset["lag"][p] = np.concatenate(
            [rng.permutation([0, 4, 7, 10] * 2) for _ in range(3)]
        )
    return reset, float(rng.uniform(0.000145, 0.000231)), int(rng.integers(0, 2**32))


def simulate(source, weights, index, *, boundary=False, previous=None, prepared=False):
    rows, sigma, seed = sample(index, boundary=boundary)
    early = {}
    if previous is not None and not prepared:
        if previous.shape != rows.shape or any(
            not np.array_equal(rows[key], previous[key])
            for key in ("target", "lag", "offset", "shift", "dynamic")
        ):
            raise ValueError("Different supplementary reset for the rise calibration")
        angles = previous["angles"]
        early = dict(original=angles, readings=cached_readings(angles))
    m = trial_model(source, unpack(rows["dynamic"][0]), rows["shift"][0])
    state, base = _initial(m, rows["offset"])
    lag = rows["lag"].astype(int)
    rows["angles"], rows["state"] = measured_lift(
        m, state, base, lag, weights, sigma, seed, **early
    )
    if prepared:
        from g1_prepared_support import check_reset

        if previous is None:
            raise ValueError("Missing prepared support reference")
        check_reset(rows, previous)
    if not np.isfinite(rows.view(np.float64)).all():
        raise ValueError(f"Invalid early approach in supplementary profile {index}")
    return rows


def generate(
    source,
    readout,
    output,
    profiles,
    workers,
    boundary_profiles=0,
    reuse=None,
    previous_lifts=None,
):
    if profiles < 1 or workers < 1 or boundary_profiles < 0:
        raise ValueError("Pass positive profile and worker counts")
    info = json.loads((readout / "run.json").read_bytes())
    path = readout / "lift.npz"
    if info["court_sha256"] != file_sha256(source) or info.get(
        "lift_sha256"
    ) != file_sha256(path):
        raise ValueError(
            "Supplement requires the same court and pickup as the paired trials"
        )
    weights = load_weights(path)
    prefix = previous = None
    prepared = info.get("kind") == "g1-prepared-support"
    if prepared and previous_lifts is None:
        raise ValueError("Require --previous-lifts to check the prepared support reset")
    lineage = {}
    if previous_lifts is not None:
        from g1_rise import load_update

        if reuse is not None:
            raise ValueError("Choose either rise recalibration or unchanged reuse")
        prior = json.loads((previous_lifts / "run.json").read_bytes())
        if prepared:
            from g1_prepared_support import load_prepared

            weights_pair, update = load_prepared(readout, source, prior["lift_sha256"])
        else:
            weights_pair, update = load_update(readout, source, prior["lift_sha256"])
        weights = weights_pair[1]
        previous, prior = load(
            source, {"lift_sha256": update["before_sha256"]}, previous_lifts
        )
        if (
            len(previous) != profiles + boundary_profiles
            or prior.get("boundary_profiles", 0) != boundary_profiles
        ):
            raise ValueError("Choose the matching supplementary lift split")
        lineage = dict(
            rise_run_sha256=file_sha256(readout / "run.json"),
            previous_lift_data_sha256=prior["lift_data_sha256"],
            previous_lift_sha256=prior["lift_sha256"],
        )
        if prepared:
            lineage.update(
                prepared_run_sha256=lineage["rise_run_sha256"],
                rise_run_sha256=update["rise_run_sha256"],
                support_run_sha256=update["support_run_sha256"],
            )
    if reuse is not None:
        prefix, record = load(source, info, reuse)
        if record.get("boundary_profiles") or len(prefix) != profiles:
            raise ValueError("Reuse only the same original training profiles")
    start = profiles
    profiles += boundary_profiles
    output.mkdir(parents=True, exist_ok=False)

    def batches():
        if prefix is not None:
            for k in range(0, start, 128):
                yield prefix[k : k + 128]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for first in range(start if prefix is not None else 0, profiles, 128):
                end = min(profiles, first + 128)
                for rows in pool.map(
                    lambda j: simulate(
                        source,
                        weights,
                        j,
                        boundary=j >= start,
                        previous=None if previous is None else previous[j],
                        prepared=prepared,
                    ),
                    range(first, end),
                ):
                    yield rows[None]
                if end % 512 == 0 or end == profiles or first == 0:
                    print(f"supplementary lifts {end}/{profiles}", flush=True)

    digest = write_trials(output / "lifts.npy", DTYPE, (profiles, SHOTS), batches())
    if prefix is not None:
        verify_samples(reuse / "lifts.npy", record["lift_data_sha256"])
    if previous is not None:
        verify_samples(previous_lifts / "lifts.npy", prior["lift_data_sha256"])
    write_json(
        output / "run.json",
        dict(
            kind="g1-supplementary-lifts",
            seed=SEED,
            profiles=profiles,
            **({"boundary_profiles": boundary_profiles} if boundary_profiles else {}),
            shots_per_profile=SHOTS,
            mujoco=mj.__version__,
            court_sha256=info["court_sha256"],
            lift_sha256=info["lift_sha256"],
            lift_data_sha256=digest,
            **lineage,
        ),
    )


def load(source, readout_info, folder):
    info = json.loads((folder / "run.json").read_bytes())
    path = folder / "lifts.npy"
    if (
        info["kind"] != "g1-supplementary-lifts"
        or info["seed"] != SEED
        or info["shots_per_profile"] != SHOTS
        or info["court_sha256"] != file_sha256(source)
        or info["lift_sha256"] != readout_info.get("lift_sha256")
        or info["mujoco"] != mj.__version__
    ):
        raise ValueError("Incompatible supplementary training data")
    verify_samples(path, info["lift_data_sha256"])
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if rows.dtype != DTYPE or rows.shape != (info["profiles"], SHOTS):
        raise ValueError("Malformed supplementary lifts")
    check_readings(rows)
    return rows, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "readout", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--profiles", type=int, default=8192)
    p.add_argument(
        "--boundary-profiles",
        type=int,
        default=0,
        help="Append stratified profiles with both target directions and all reset signs",
    )
    p.add_argument("--reuse", type=Path, help="Reuse an existing unstratified prefix")
    p.add_argument(
        "--previous-lifts",
        type=Path,
        help="Use a rise experiment as the readout and remeasure matched supplementary lifts",
    )
    generate(**vars(p.parse_args()))
