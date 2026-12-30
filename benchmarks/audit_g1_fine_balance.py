"""Replay a frozen G1 balance study on the physical rim and both fine clocks.

The court omits the flexible net. Every shot starts from a fresh reset and
runs 4.6 seconds on one continuous solver state including the motor queue.
Use --parent to evaluate the parent policy, or --against to borrow the
physical conditions and recorded results from another frozen controller.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import audit_g1_substeps as audit
import mujoco as mj
from evaluate_g1_fine_return import hold
from g1_lift_storage import bundle_identity as identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FACTORS = (2, 4)


def plan(config, series):
    if (
        config.get("kind")
        not in (
            "g1-fine-balance",
            "g1-fine-grip",
            "g1-fine-margin",
            "g1-fine-traction",
            "g1-fine-delay",
            "g1-fine-finish",
        )
        or config.get("control_period_us") != 2000
        or config.get("simulation_only") is not True
        or config.get("integration_us") != [1000, 500]
    ):
        raise ValueError("Expected a frozen two-rate simulation")
    if series == "nominal":
        return [("nominal", 0, None)]
    if series not in config.get("tests", {}):
        raise ValueError("Unknown trial set")
    groups = config["tests"][series]
    if sorted(groups) != ["boundary", "random"]:
        raise ValueError("Incomplete trial set")
    result = []
    for label in ("random", "boundary"):
        n, seed = groups[label]
        if type(n) is not int or n < 1 or type(seed) is not int or seed < 0:
            raise ValueError("Invalid trial count or seed")
        result.append((label, n, seed))
    return result


@lru_cache(maxsize=1)
def policy(bundle):
    return Deployment(bundle)


def one(job):
    bundle, label, index, trial = job
    actor = policy(bundle)
    records = {}
    for f in FACTORS:
        measured, rest = audit.shoot(actor, trial, f, record=True, continuation=hold)
        records[str(f)] = dict(shot=measured, settle=rest)
    return dict(label=label, index=index, trial=trial, factors=records)


def summary(rows, factor):
    entries = [s["factors"][str(factor)] for s in rows]
    rest = [s["settle"] for s in entries]
    return dict(
        **audit.summarize([s["shot"] for s in entries]),
        settled=sum(v["rest_pass"] for v in rest),
        unloaded_full=sum(bool(v["unload"]) for v in rest),
        min_hold_n=min(v["min_hold_n"] for v in rest),
        **{
            k: max(v[k] for v in rest)
            for k in (
                "rest_speed_m_s",
                "rest_rate_rad_s",
                "arm_error_rad",
                "peak_hold_demand",
                "peak_hold_speed",
            )
        },
    )


def jobs(bundle, schedule):
    for label, n, seed in schedule:
        for i, trial in enumerate(audit.sample(n, seed, label == "boundary")):
            yield bundle, label, i, trial


def matched_schedule(folder, config, series):
    """Borrow a frozen balance test plan without editing the new controller."""
    from compare_g1_fine_balance import recorded

    # Check the candidate's own integration and motor clocks first.
    plan(config, "nominal")
    source = folder / "frozen.json"
    digest = file_sha256(source)
    baseline = json.loads(source.read_bytes())
    schedule = plan(baseline, series)
    if (
        baseline["deploy"] != identity(folder / "deploy")
        or baseline["deploy"]["court.xml"] != config["deploy"]["court.xml"]
    ):
        raise ValueError("Expected matching G1 balance courts")
    original = recorded(folder, baseline, series)
    if file_sha256(source) != digest:
        raise ValueError("Changed balance reference")
    return schedule, original, digest


def run(folder, output, series, workers, *, parent=None, against=None):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    frozen = folder / "frozen.json"
    config = json.loads(frozen.read_bytes())
    if against is not None:
        if parent is not None:
            raise ValueError("Select one balance reference")
        schedule, original, digest = matched_schedule(against, config, series)
    else:
        schedule = plan(config, series)
    if parent is None:
        bundle = folder / "deploy"
        key = "deploy"
    else:
        if file_sha256(parent / "frozen.json") != config["parent"]:
            raise ValueError("Changed parent manifest")
        bundle = parent / "deploy"
        key = "teacher"
    if identity(bundle) != config[key]:
        raise ValueError("Deployment differs from the frozen experiment")
    output.mkdir(parents=True, exist_ok=False)
    data = output / "shots.jsonl"
    records = []
    with (
        (
            ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
            if workers > 1
            else nullcontext()
        ) as pool,
        data.open("x", encoding="utf8") as out,
    ):
        tasks = jobs(bundle, schedule)
        rows = (
            pool.map(one, tasks, chunksize=2) if pool is not None else map(one, tasks)
        )
        for item in rows:
            line = json.dumps(item, separators=(",", ":"), allow_nan=False)
            out.write(line + "\n")
            records.append(item)
            if len(records) % 32 == 0:
                out.flush()
                print(series, len(records), flush=True)
    if identity(bundle) != config[key] or json.loads(frozen.read_bytes()) != config:
        raise ValueError("Deployment changed during the audit")
    report = dict(
        kind="g1-balance-replay",
        mujoco=mj.__version__,
        series=series,
        source=key,
        frozen=file_sha256(frozen),
        policy=config[key],
        shots=file_sha256(data),
        summary={str(k): summary(records, k) for k in FACTORS},
    )
    if against is not None:
        from compare_g1_fine_balance import compare

        report["against"] = dict(
            frozen=digest,
            schedule=schedule,
            results={str(f): compare(original, records, f) for f in FACTORS},
        )
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("balance", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--series", required=True)
    ref = parser.add_mutually_exclusive_group()
    ref.add_argument("--parent", type=Path)
    ref.add_argument(
        "--against",
        type=Path,
        help="Controller with a matching court and already audited test schedule",
    )
    args = parser.parse_args()
    result = run(
        args.balance,
        args.output,
        args.series,
        args.workers,
        parent=args.parent,
        against=args.against,
    )
    for f, q in result["summary"].items():
        print(
            f,
            q["shots"],
            q["swishes"],
            q["saturated_shots"],
            q["unloaded_full"],
            q["settled"],
        )
