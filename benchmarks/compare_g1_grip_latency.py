"""Paired motor queue experiment for the frozen G1 hand controller.

Change only the simulated transport delay, in whole 2 ms commands. This
does not compensate an actual communication delay. Retain the unmodified
trial and repeat the measurement on a disjoint set of physical profiles.
Both actors and all sensors still run on their original clocks.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import monotonic

import compare_g1_fine_grip as matched
import evaluate_g1_hold as hold
import g1_fine_grip_cases as cases
import numpy as np
from g1_lift_storage import bundle_identity, write_array

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

CAP = 4
FRESH_SEED = 2026122957
RESERVE_SEED = 2026122963


def fresh():
    """Draw a second set of profiles from each stratum without reusing the first."""
    previous = cases.sample([], validation=True)
    return _draw(previous, FRESH_SEED, "queue")


def reserve():
    """Draw another disjoint set for checking a fixed command delay."""
    return _draw(cases.sample([], validation=True) + fresh(), RESERVE_SEED, "reserve")


def _draw(previous, seed, label):
    blocked = {(k[3], k[4]) for k in previous}
    rng = np.random.default_rng(seed)
    keys = []
    for kind, n in cases.VALIDATION:
        ids = [
            j
            for j in hold.select("validation", [kind])[kind]
            if (kind, j) not in blocked
        ]
        for index in sorted(map(int, rng.choice(ids, n // 2, replace=False))):
            for factor in (2, 4):
                keys.append((label, len(keys), "validation", kind, index, factor))
    return keys


def delays(lag, fixed_ticks=None):
    if lag.dtype.kind not in "iu" or lag.ndim != 1 or np.any((lag < 0) | (lag > 10)):
        raise ValueError("Expected known simulator queue lengths")
    if fixed_ticks is None:
        return np.minimum(lag, CAP)
    if type(fixed_ticks) is not int or not 0 <= fixed_ticks <= 10:
        raise ValueError("Expected a fixed motor queue of zero to ten commands")
    return np.full_like(lag, fixed_ticks)


def constrained(trial, fixed_ticks=None):
    return replace(trial, delay=delays(trial.delay, fixed_ticks))


def compare(keys, left, right, fixed_ticks=None):
    raw_delay = np.stack([cases.trial(k).delay for k in keys])
    lag = delays(raw_delay.ravel(), fixed_ticks).reshape(raw_delay.shape)
    if (
        not np.array_equal(raw_delay[::2], raw_delay[1::2])
        or not np.array_equal(left["queue"], raw_delay)
        or not np.array_equal(right["queue"], lag)
    ):
        raise ValueError("Changed queue assignment or reordered clock pair")
    quiet = raw_delay == lag
    for name in left.dtype.names:
        np.testing.assert_allclose(
            left[name][quiet], right[name][quiet], rtol=0, atol=1.0e-8, err_msg=name
        )
    return dict(
        before=cases.summary(keys, left),
        after=cases.summary(keys, right),
        unchanged=int(quiet.sum()),
        changed=int((~quiet).sum()),
        distribution=[
            np.bincount(d.ravel(), minlength=11).tolist() for d in (raw_delay, lag)
        ],
        **matched.paired(left, right),
    )


def baseline(scan, keys, identity, src):
    """Reuse the unmodified scores of a scan or a verified queue comparison."""
    ref = cases.read(scan / "run.json")
    if ref.get("kind") != "g1-grip-latency":
        records = cases.load(scan, keys, identity, with_launch=False)
        return records, ref["scores"], scan / "values.npy"
    origin = scan / "before.npy"
    if (
        ref["frozen"] != src
        or ref["source"] != identity
        or ref["simulation_only"] is not True
        or [tuple(key) for key in ref["cases"]] != keys
        or file_sha256(origin) != ref["scores"][0]
    ):
        raise ValueError("Mismatched original queue scores")
    records = np.load(origin, allow_pickle=False, mmap_mode="r")
    if cases.summary(keys, records) != ref["before"]:
        raise ValueError("Changed original queue metrics")
    return records, ref["scores"][0], origin


def run(model, output, *, scan=None, workers=1, study=None, fixed_ticks=None):
    if study is None:
        study = "validation" if scan is not None else "fresh"
    if study not in ("validation", "fresh", "reserve"):
        raise ValueError("Invalid motor delay study")
    if type(workers) is not int or workers <= 0:
        raise ValueError("Expected a positive worker count")
    src = file_sha256(model / "frozen.json")
    lock = cases.read(model / "frozen.json")
    bundle = model / "deploy"
    identity = bundle_identity(bundle)
    if (
        lock["kind"] not in ("g1-fine-grip", "g1-fine-margin")
        or lock["simulation_only"] is not True
        or lock["deploy"] != identity
    ):
        raise ValueError("Expected a frozen fine grip deployment")
    reference = None
    if study == "validation":
        keys, seed = cases.sample([], validation=True), cases.TEST_SEED
    elif study == "fresh":
        keys, seed = fresh(), FRESH_SEED
    else:
        keys, seed = reserve(), RESERVE_SEED
    delays(np.zeros(1, dtype=int), fixed_ticks)
    if scan is not None:
        reference, expected, origin = baseline(scan, keys, identity, src)
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "selection.json",
        dict(
            source=identity, frozen=src, seed=seed, cases=keys, fixed_ticks=fixed_ticks
        ),
    )
    actor = Deployment(bundle)
    meshes = hold.shell.visible(None)

    def one(key):
        original = cases.trial(key)

        def measure(trial):
            replay = hold.hr.simulate(
                bundle / "court.xml", actor, trial, substeps=key[-1]
            )
            return hold.hr.scores(replay, meshes=meshes)

        raw = measure(original) if reference is None else reference[key[1]]
        return raw, measure(constrained(original, fixed_ticks))

    start = monotonic()
    result = []
    step = max(16, 8 * workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for begin in range(0, len(keys), step):
            result.extend(pool.map(one, keys[begin : begin + step]))
            print(
                len(result),
                len(keys),
                round(monotonic() - start, 1),
                hold.summary(np.concatenate([y for x, y in result]))["failures"],
                flush=True,
            )
    left, right = (np.stack(group) for group in zip(*result, strict=True))
    stats = compare(keys, left, right, fixed_ticks)
    if src != file_sha256(model / "frozen.json") or identity != bundle_identity(bundle):
        raise ValueError("Changed policy during paired latency trial")
    if scan is None:
        before = write_array(output / "before.npy", left)
    else:
        before = file_sha256(origin)
        if before != expected:
            raise ValueError("Changed pressure measurements")
    after = write_array(output / "after.npy", right)
    report = dict(
        kind="g1-grip-latency",
        simulation_only=True,
        frozen=src,
        study=study,
        max_queue_ticks=CAP if fixed_ticks is None else fixed_ticks,
        fixed_ticks=fixed_ticks,
        seed=seed,
        source=identity,
        scores=[before, after],
        cases=keys,
        **stats,
    )
    write_json(output / "run.json", report)
    return {k: stats[k]["all"]["failures"] for k in ("before", "after")}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--scan",
        type=Path,
        help="Reuse the original scores on the selected cohort (validation by default)",
    )
    cli.add_argument("--study", choices=("fresh", "validation", "reserve"))
    cli.add_argument(
        "--fixed-ticks",
        type=int,
        choices=range(11),
        help="Simulate this exact transport delay for every shot instead of capping the queue at four commands",
    )
    cli.add_argument("--workers", type=int, default=1)
    print(run(**vars(cli.parse_args())))
