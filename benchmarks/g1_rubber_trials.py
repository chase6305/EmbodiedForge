"""Recollect and verify release windows on the full rubber-hand court.

Reuse the original resets and native pickup. The collision geometry changes
the history of the ball, so even runs with identical motor weights require
separate data. Keep both older samplers byte-for-byte reproducible.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_distal_stress as challenge
import g1_distal_trials as original
import mujoco as mj
import numpy as np
from g1_distal_trials import (
    FIRST,
    PER_SHARD,
    SAMPLE,
    SHOTS,
    collect,
    part,
)
from g1_distal_trials import (
    reset as reset,
)
from g1_lift_storage import check_readings, verify_samples, write_trials

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.scene import (
    DISTAL_CAPSULES_SHA256,
    RUBBER_CAPSULES_SHA256,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def provenance(bundle, actor):
    manifest = actor.manifest
    digest = manifest["court_sha256"]
    if digest == DISTAL_CAPSULES_SHA256:
        return original.provenance(bundle, actor)
    if digest != RUBBER_CAPSULES_SHA256:
        raise ValueError("Expected a calibrated distal court")
    return dict(
        kind="g1-rubber-trials",
        seed=original.SEED,
        mujoco=mj.__version__,
        first=FIRST,
        profiles=PER_SHARD,
        shots=SHOTS,
        types=list(original.PROFILE_TYPES),
        court_sha256=digest,
        policy_sha256=manifest["policy_sha256"],
        checkpoint_sha256=manifest["checkpoint_sha256"],
        manifest_sha256=file_sha256(bundle / "manifest.json"),
        sampler_sha256=file_sha256(Path(original.__file__)),
        collector_sha256=file_sha256(Path(__file__)),
    )


def _meta(bundle, actor, stress, shard):
    base = provenance(bundle, actor)
    if base["court_sha256"] != RUBBER_CAPSULES_SHA256:
        raise ValueError("Expected the certified rubber court for collection")
    if not stress:
        return dict(base, shard=shard)
    return dict(
        kind="g1-rubber-stress",
        base=base,
        shard=shard,
        population=challenge.population(shard),
        profiles=challenge.PROFILES,
        groups=list(challenge.GROUPS),
        seed=challenge.SEED,
        sampler_sha256=file_sha256(Path(challenge.__file__)),
    )


def load(bundle, actor, root, shard, *, stress=False, split="train"):
    if stress and challenge.population(shard) != split:
        raise ValueError("Cannot mix training and reserved stress samples")
    if actor.manifest["court_sha256"] == DISTAL_CAPSULES_SHA256:
        if stress:
            return challenge.load(bundle, actor, root, shard, split=split)
        return original.load(bundle, actor, root, shard)
    folder = part(root, shard)
    meta = json.loads((folder / "run.json").read_bytes())
    digest = meta.pop("data_sha256")
    if meta != _meta(bundle, actor, stress, shard):
        raise ValueError("Different rubber geometry, sampler or controller")
    path = folder / "release.npy"
    verify_samples(path, digest)
    rows = np.load(path, allow_pickle=False, mmap_mode="r")
    if rows.shape != (meta["profiles"], SHOTS) or rows.dtype != SAMPLE:
        raise ValueError("Unexpected rubber trial format")
    check_readings(rows["launch"])
    return rows, digest


def generate(bundle, output, start, shards, workers, *, stress=False):
    if min(shards, workers) < 1 or start < 0:
        raise ValueError("Invalid shard interval or worker count")
    if stress:
        challenge.population(start + shards - 1)
    actor = Deployment(bundle)
    size = challenge.PROFILES if stress else PER_SHARD
    source = bundle / "court.xml"
    sampler = challenge.collect if stress else collect

    def one(index):
        return sampler(source, actor, index)

    def batches(first):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0, size, 32):
                ids = range(first + i, first + min(i + 32, size))
                batch = np.stack(list(pool.map(one, ids)))
                check_readings(batch["launch"], first=first + i)
                yield batch
                if (i + len(batch)) % 128 == 0:
                    print(shard, i + len(batch), "/", size, flush=True)

    for shard in range(start, start + shards):
        folder = part(output, shard)
        meta = _meta(bundle, actor, stress, shard)
        folder.mkdir(exist_ok=False, parents=True)
        first = (0 if stress else FIRST) + size * shard
        digest = write_trials(
            folder / "release.npy", SAMPLE, (size, SHOTS), batches(first)
        )
        if _meta(bundle, Deployment(bundle), stress, shard) != meta:
            raise ValueError("Deployment or sampler changed during collection")
        write_json(folder / "run.json", dict(meta, data_sha256=digest))
        print("Verified", shard, digest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--stress", action="store_true")
    generate(**vars(parser.parse_args()))
