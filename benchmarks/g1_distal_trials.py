"""Recollect the lift, contacts and release after fitting the long fingers.

Each sample uses the new court, both pickup graphs, its own queued commands
and the deployed launch graph. No launch states are copied between courts.
Generate bounded independent shards so a failed read can be regenerated from
its profile indices. Reserve whole shards for validation before training.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from fit_g1_near_reach import FIELDS, free_gap
from g1_ball_trials import SHOTS, deployed_lift, unpack
from g1_contact_trials import trial_model
from g1_foot_load import instrumented_profile
from g1_lift_storage import check_readings, verify_samples, write_trials
from g1_pad_trials import SEED, sample
from g1_substep_corners import measure
from g1_substep_release import commands
from g1_substep_trials import LAUNCH_FORMAT

from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.scene import DISTAL_CAPSULES_SHA256
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FIRST = 1327104
PER_SHARD = 512
PROFILE_TYPES = (
    "stock",
    "varied",
    "corners",
    "rubber",
    "stock-pads",
    "varied",
    "corners",
    "stock-pads",
)
SAMPLE = np.dtype([("launch", LAUNCH_FORMAT), ("metrics", FIELDS)])


def reset(index):
    """Balance random dynamics with exact material and actuator settings."""
    kind = PROFILE_TYPES[index % len(PROFILE_TYPES)]
    rows, sigma, seed = sample(index, boundary=kind == "corners")
    if kind in ("stock", "stock-pads"):
        rows["shift"] = 0
    if kind in ("stock", "rubber"):
        rows["dynamic"] = [0.605, 0.9, 1, 1, 1, 1, 0]
    if kind == "stock":
        # Leave a clean lift in each range group. Other rows include
        # latency, reset variation and the full measured encoder noise.
        rows["lag"][::3] = 0
        rows["offset"][::3] = 0
        if (index // len(PROFILE_TYPES)) % 2 == 0:
            sigma = 0.0
    return rows, sigma, seed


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


def provenance(bundle, actor):
    manifest = actor.manifest
    digest = manifest["court_sha256"]
    if digest != DISTAL_CAPSULES_SHA256:
        raise ValueError("Distal trials require a calibrated fingertip court")
    return dict(
        kind="g1-distal-trials",
        seed=SEED,
        mujoco=mj.__version__,
        first=FIRST,
        profiles=PER_SHARD,
        shots=SHOTS,
        types=list(PROFILE_TYPES),
        court_sha256=digest,
        policy_sha256=manifest["policy_sha256"],
        checkpoint_sha256=manifest["checkpoint_sha256"],
        manifest_sha256=file_sha256(bundle / "manifest.json"),
        sampler_sha256=file_sha256(Path(__file__)),
    )


def part(root, shard):
    if type(shard) is not int or shard < 0:
        raise ValueError("Expected a nonnegative shard index")
    return root / f"shard-{shard:04d}"


def load(bundle, actor, root, shard):
    folder = part(root, shard)
    meta = json.loads((folder / "run.json").read_bytes())
    expected = meta.pop("data_sha256")
    if meta != dict(provenance(bundle, actor), shard=shard):
        raise ValueError("Unexpected distal training data")
    path = folder / "release.npy"
    verify_samples(path, expected)
    rows = np.load(path, allow_pickle=False, mmap_mode="r")
    if rows.shape != (PER_SHARD, SHOTS) or rows.dtype != SAMPLE:
        raise ValueError("Wrong launch format")
    check_readings(rows["launch"])
    return rows, expected


def generate(bundle, output, start, shards, workers):
    if min(shards, workers) < 1 or start < 0:
        raise ValueError("Invalid shard interval or worker count")
    actor = Deployment(bundle)
    meta = provenance(bundle, actor)
    source = bundle / "court.xml"

    def one(index):
        return collect(source, actor, index)

    def batches(first):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, PER_SHARD, 32):
                block = np.stack(list(pool.map(one, range(first + i, first + i + 32))))
                check_readings(block["launch"], first=first + i)
                yield block
                if (i + 32) % 128 == 0:
                    print(shard, i + 32, "/", PER_SHARD, flush=True)

    for shard in range(start, start + shards):
        folder = part(output, shard)
        folder.mkdir(parents=True, exist_ok=False)
        first = FIRST + PER_SHARD * shard
        digest = write_trials(
            folder / "release.npy", SAMPLE, (PER_SHARD, SHOTS), batches(first)
        )
        if provenance(bundle, Deployment(bundle)) != meta:
            raise ValueError("Deployment or sampler changed during collection")
        write_json(folder / "run.json", dict(meta, shard=shard, data_sha256=digest))
        print("Verified", shard, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    generate(**vars(parser.parse_args()))
