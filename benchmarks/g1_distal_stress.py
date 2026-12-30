"""Collect high-mass and high-delay releases from the distal deployment.

Use a new, independent family of material and motor profiles. Each profile
crosses all four queue delays with seven distance strata. Members of a
single physical profile stay together across selection and validation.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fit_g1_near_reach import free_gap
from g1_ball_trials import SHOTS, deployed_lift, unpack
from g1_contact_trials import trial_model
from g1_distal_trials import SAMPLE, part, provenance
from g1_foot_load import instrumented_profile
from g1_lift_storage import check_readings, verify_samples, write_trials
from g1_pad_trials import DTYPE, OFFSET
from g1_substep_corners import measure
from g1_substep_release import commands

from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SEED = 43617987
PROFILES = 256
TRAINING = (0, 1, 2, 3, 4, 5, 6, 7)
DEVELOPMENT = (8,)
VALIDATION = (9, 10, 11)
GROUPS = ("shallow", "near-fast", "shallow", "mixed")
BANDS = (
    (1.997, 2.035),
    (2.02, 2.18),
    (2.32, 2.55),
    (2.54, 2.74),
    (2.67, 2.97),
    (2.95, 3.08),
    (3.12, 3.21),
)


def reset(index):
    if type(index) is not int or index < 0:
        raise ValueError("Invalid distal stress profile")
    motor, rubber, rng = (np.random.default_rng([SEED, index, k]) for k in range(3))
    group = GROUPS[index % len(GROUPS)]
    signs = motor.choice([-1.0, 1.0], 7)
    if group != "mixed":
        signs[:4] = [1, -1, -1, 1] if group == "shallow" else [1, -1, 1, -1]
    mag = motor.uniform(0.942, 1.002, 7)
    if group == "mixed":
        mag = motor.uniform(0.87, 1.0, 7)
    z = signs * mag
    z[6] = np.clip(z[6], -1.0, 1.0)
    dynamics = np.array([0.605, 0.925, 1.0, 1.0, 1.0, 1.0, 0.01]) + z * np.array(
        [0.025, 0.175, 0.030, 0.030, 0.010, 0.025, 0.01]
    )
    radius = rubber.uniform(1.35, 1.515)
    if group == "mixed":
        radius *= rubber.choice([-1.0, 0.0, 1.0])
    pads = rubber.uniform(0.0335, 0.041, 4) * rubber.choice([-1.0, 1.0], 4)
    batch = np.zeros(SHOTS, dtype=DTYPE)
    batch["dynamic"] = dynamics
    batch["shift"] = np.r_[radius, pads]
    batch["lag"] = np.concatenate([rng.permutation([0, 4, 7, 10]) for _ in BANDS])
    distances = np.concatenate([rng.uniform(a, b, 4) for a, b in BANDS])
    angles = rng.uniform(1.10, 1.36, SHOTS) * rng.choice([-1.0, 1.0], SHOTS)
    inside = rng.random(SHOTS) < 0.25
    angles[inside] *= rng.random(inside.sum())
    radial = np.deg2rad(angles)
    batch["target"] = distances[:, None] * np.column_stack(
        [np.cos(radial), np.sin(radial)]
    )
    loc = rng.choice([-1.0, 1.0], (SHOTS, 3)) * rng.uniform(0.94, 1.002, (SHOTS, 3))
    loc[::5] *= rng.uniform(0.0, 1.0, loc[::5].shape)
    batch["offset"] = loc * OFFSET
    return batch, float(rng.uniform(0.000158, 0.000234)), int(rng.integers(0, 2**32))


def collect(source, actor, index):
    rows, sigma, seed = reset(index)
    result = np.zeros(SHOTS, dtype=SAMPLE)
    launch = result["launch"]
    for k in rows.dtype.names:
        launch[k] = rows[k]
    spec, shift = rows["dynamic"][0], rows["shift"][0]
    model = trial_model(source, unpack(spec), shift)
    initial, base = _initial(model, rows["offset"])
    launch["angles"], launch["state"] = deployed_lift(
        model, initial, base, rows["lag"].astype(int), actor, sigma=sigma, seed=seed
    )
    sensors = instrumented_profile(source, spec, shift[0], shift[1:])
    measured, scores = measure(sensors, launch, commands(actor, launch), 1)
    result["launch"] = measured
    for key in scores.dtype.names:
        result["metrics"][key] = scores[key]
    result["metrics"]["swept_mm"] = [free_gap(r) for r in measured]
    if not np.isfinite(result.view(np.float64)).all():
        raise ValueError("Invalid distal release")
    return result


def identity(bundle, actor):
    return dict(
        kind="g1-distal-stress",
        base=provenance(bundle, actor),
        seed=SEED,
        profiles=PROFILES,
        groups=list(GROUPS),
        sampler_sha256=file_sha256(Path(__file__)),
    )


def population(shard):
    if type(shard) is int:
        for label, group in (
            ("train", TRAINING),
            ("development", DEVELOPMENT),
            ("validation", VALIDATION),
        ):
            if shard in group:
                return label
    raise ValueError("Unknown release split")


def load(bundle, actor, root, shard, *, split="train"):
    if population(shard) != split:
        raise ValueError("Cannot mix training and reserved distal stress trials")
    folder = part(root, shard)
    meta = json.loads((folder / "run.json").read_bytes())
    digest = meta.pop("data_sha256")
    if meta != dict(identity(bundle, actor), shard=shard, population=split):
        raise ValueError("Different deployed pickup or stress sampler")
    file = folder / "release.npy"
    verify_samples(file, digest)
    rows = np.load(file, allow_pickle=False, mmap_mode="r")
    if rows.shape != (PROFILES, SHOTS) or rows.dtype != SAMPLE:
        raise ValueError("Unexpected distal stress rows")
    check_readings(rows["launch"])
    return rows, digest


def generate(bundle, output, start, shards, workers):
    if min(shards, workers) < 1:
        raise ValueError("Invalid number of shards or workers")
    population(start)
    population(start + shards - 1)
    actor = Deployment(bundle)
    meta = identity(bundle, actor)
    source = bundle / "court.xml"

    def one(index):
        return collect(source, actor, index)

    def batches(first):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, PROFILES, 32):
                block = np.stack(list(pool.map(one, range(first + i, first + i + 32))))
                check_readings(block["launch"], first=first + i)
                yield block
                if (i + 32) % 128 == 0:
                    print("Profiles", first // PROFILES, i + 32, flush=True)

    for shard in range(start, start + shards):
        folder = part(output, shard)
        folder.mkdir(parents=True, exist_ok=False)
        digest = write_trials(
            folder / "release.npy", SAMPLE, (PROFILES, SHOTS), batches(shard * PROFILES)
        )
        if identity(bundle, Deployment(bundle)) != meta:
            raise ValueError("Controller or sampler changed")
        write_json(
            folder / "run.json",
            dict(meta, shard=shard, population=population(shard), data_sha256=digest),
        )
        print("Verified", shard, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    generate(**vars(parser.parse_args()))
