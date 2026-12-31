"""Paired return-to-stance tests on a stratified sample of full reset batches.

Select whole profiles without reading any scores. Start from rest, replay
the original feedback and delay, and branch the native simulation only
at motor command 386. This local court does not measure hoop contacts.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from audit_g1_hold_arena import return_identity
from evaluate_g1_hold import identity, select
from g1_arm_return_samples import hold, pickup, summary
from g1_ball_trials import SHOTS

from embodiedforge.basketball.arm_return import START, range_gain
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def sample(config, divisor, seed):
    """Keep the original order and all encoder slots in each chosen profile."""
    if type(divisor) is not int or divisor <= 0 or type(seed) is not int or seed < 0:
        raise ValueError("Use a positive divisor and a nonnegative integer seed")
    split = config["split"]
    groups = config["groups"]
    if (
        config["kind"] != "g1-continuous-hold-evaluation"
        or config["limit"] is not None
        or config["substeps"] != 1
        or config["dt"] != DT
        or groups != select(split, list(groups))
    ):
        raise ValueError("Use complete, native profile selections")
    rng = np.random.default_rng(seed)
    choices = {}
    for group, profiles in groups.items():
        if len(profiles) < divisor or len(profiles) % divisor:
            raise ValueError(
                "Each group size must be divisible by the requested divisor"
            )
        choices[group] = sorted(
            rng.choice(profiles, len(profiles) // divisor, replace=False).tolist()
        )
    return choices


def paired(model, states, base, trial, recovery):
    """A common incoming state and the entire delayed motor horizon."""
    old = np.broadcast_to(base[START:], (SHOTS, *base[START:].shape))
    gains = range_gain(trial.targets[:, 0])[:, None, None]
    new = recovery.targets + recovery.slope * gains
    results = {}
    for label, commands in [("raised", old), ("return", new)]:
        poses, stats = hold(model, states, commands)
        # Columns in poses exclude MuJoCo time. Compare the exact common
        # interval [4.1 s, 4.6 s] for each delay in addition to the union.
        i = np.arange(SHOTS)[:, None]
        t = len(poses[0]) - 251 + np.arange(251) - trial.delay[:, None]
        final = poses[i, t]
        for k, window in [
            ("rest_speed_m_s", slice(43, 46)),
            ("rest_rate_rad_s", slice(46, 49)),
        ]:
            actual = np.linalg.norm(final[:, :, window], axis=2).max(1)
            if np.any(actual > stats[k]):
                raise ArithmeticError("Delayed settling window outside union")
            stats["exact_" + k] = actual
        results[label] = stats
        del poses
    return results


def evaluate(
    bundle, return_bundle, selection, output, *, workers=1, divisor=16, seed=2026122907
):
    if type(workers) is not int or workers < 1:
        raise ValueError("Use a positive worker count")
    torch.set_num_threads(1)
    digest = file_sha256(selection)
    config = json.loads(selection.read_bytes())
    groups = sample(config, divisor, seed)
    files = return_identity(bundle, return_bundle)
    if identity(bundle) != config["files"]:
        raise ValueError("The selection does not match this deployment")
    before = Deployment(bundle)
    after = Deployment(return_bundle)
    info = dict(
        kind="g1-arm-return-pairs",
        split=config["split"],
        selection_sha256=digest,
        groups=groups,
        slots=SHOTS,
        seed=seed,
        divisor=divisor,
        dt=DT,
        start_tick=START,
        hold_ticks=HOLD_STEPS,
        window_poses=261,
        return_files=files,
        local_court=True,
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", info)

    def run(case):
        group, index = case
        model, x, base, trial = pickup(
            before, bundle / "court.xml", group, index, config["split"]
        )
        return paired(model, x, base, trial, after.recovery)

    cases = [(k, i) for k, ids in groups.items() for i in ids]
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, row in enumerate(pool.map(run, cases)):
            records.append(row)
            if j % 16 == 0:
                print(j, len(cases), cases[j], flush=True)
    if (
        digest != file_sha256(selection)
        or files != return_identity(bundle, return_bundle)
        or config["files"] != identity(bundle)
    ):
        raise ValueError("Inputs changed during paired evaluation")
    arrays = {}
    total = {}
    for tag in ("raised", "return"):
        data = {k: np.stack([row[tag][k] for row in records]) for k in records[0][tag]}
        total[tag] = summary(data)
        arrays.update({tag + "_" + k: v for k, v in data.items()})
    np.savez_compressed(output / "metrics.npz", **arrays)
    report = dict(
        **info, total=total, metrics_sha256=file_sha256(output / "metrics.npz")
    )
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "return_bundle", "selection", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--divisor", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026122907)
    print(evaluate(**vars(parser.parse_args()))["total"])
