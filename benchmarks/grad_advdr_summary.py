"""Summarize paired recovery JSONL shards with equal weight per training seed."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import fmean, stdev


def seed_metrics(record, check_interior=False):
    result = {
        name: record["clean"][name]
        for name in (
            "nominal_loss",
            "grid_mean_loss",
            "grid_max_loss",
            "interior_mean_loss",
            "interior_max_loss",
        )
    }
    result.update(suite_metrics(record, (8, 16, 24), (8, 14, 18)))
    if check_interior:
        extra = suite_metrics(record["interior"], (12, 20, 28), (10, 16, 20))
        result.update({f"interior_{key}": value for key, value in extra.items()})
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError("Non-finite metric")
    return result


def suite_metrics(record, steps, forces):
    cases = {(c["step"], c["newtons"]): c for c in record["cases"]}
    expected = {(s, f) for s in steps for f in forces}
    if cases.keys() != expected or len(record["cases"]) != len(expected):
        raise ValueError("Expected exactly one record per disturbance")
    result = {}
    for name in (
        "pulse_recovery_rate",
        "pulse_terminal_rate",
        "pulse_capped_time_s",
        "pulse_force_mae",
        "pulse_speed_mae",
        "pulse_peak_force",
    ):
        result[name] = fmean(c[name] for c in cases.values())
    # Older records only tracked whether contact was lost at least once.
    for name in ("pulse_separation_rate", "pulse_zero_force_s"):
        if any(name in c for c in cases.values()):
            if not all(name in c for c in cases.values()):
                raise ValueError(f"Incomplete disturbance metric: {name}")
            result[name] = fmean(c[name] for c in cases.values())
    result["worst_terminal"] = min(c["pulse_terminal_rate"] for c in cases.values())
    for (step, force), case in sorted(cases.items()):
        result[f"terminal_{step}_{force}N"] = case["pulse_terminal_rate"]
    return result


def collect(rows):
    reference = None
    pairs = {}
    for row in rows:
        config = row["config"].copy()
        seed = config.pop("seed")
        if config.pop("reseed_seed") != seed + 2:
            raise ValueError("Unexpected reseed seed")
        if seed in pairs:
            raise ValueError(f"Duplicate seed {seed}")
        current = (config, row["torch"])
        if reference is None:
            reference = current
        if reference != current:
            raise ValueError("Training configuration or Torch version differs")
        extra = config.get("check_interior", False)
        pairs[seed] = (
            seed_metrics(row["uniform"], extra),
            seed_metrics(row["adv"], extra),
        )
    if not pairs:
        raise ValueError("No paired records")

    return reference[0], reference[1], pairs


def compare(pairs, left, right):
    metrics = {}
    shared = set.intersection(*(set(row) for pair in pairs.values() for row in pair))
    for name in sorted(shared):
        differences = [b[name] - a[name] for a, b in pairs.values()]
        metrics[name] = {
            left: fmean(a[name] for a, _ in pairs.values()),
            right: fmean(b[name] for _, b in pairs.values()),
            f"{right}_minus_{left}": fmean(differences),
            "paired_se": stdev(differences) / math.sqrt(len(pairs))
            if len(pairs) > 1
            else None,
            f"{right}_higher": sum(d > 0 for d in differences),
            f"{right}_lower": sum(d < 0 for d in differences),
        }
    return metrics


def summarize(rows, *, baseline=None):
    """Pair methods within a recipe and optionally pair recipes within each method."""
    config, version, pairs = collect(rows)
    report = {
        "seeds": sorted(pairs),
        "config": config,
        "torch": version,
        "metrics": compare(pairs, "uniform", "adv"),
    }
    if baseline is not None:
        old_config, old_version, old = collect(baseline)
        if old.keys() != pairs.keys():
            raise ValueError("Baseline must have the same training seeds")
        if (
            version != old_version
            or config.get("check_interior", False)
            != old_config.get("check_interior", False)
            or config.get("substeps", 1) != old_config.get("substeps", 1)
        ):
            raise ValueError(
                "Baseline must use the same Torch version and evaluation suite"
            )
        report["baseline_config"] = old_config
        report["changes"] = {
            mode: compare(
                {seed: (old[seed][i], pair[i]) for seed, pair in pairs.items()},
                "baseline",
                "candidate",
            )
            for i, mode in enumerate(("uniform", "adv"))
        }
    return report


def select_slice(case, parameter, value):
    """Match one reported physical value, allowing for float32 grid rounding."""
    slices = case.get("by_parameter", {}).get(parameter, [])
    matches = [
        group
        for group in slices
        if math.isclose(group["value"], value, rel_tol=1e-6, abs_tol=1e-8)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {parameter}={value} group at step {case['step']}. "
            "Replay with --breakdown and select an existing grid value."
        )
    return {"step": case["step"], **matches[0]}


def collect_replays(rows, *, group=None):
    """Collect one checkpoint per training seed under a fixed replay protocol."""
    config = None
    by_seed = {}
    for row in rows:
        seed = row["seed"]
        if seed in by_seed:
            raise ValueError(f"Duplicate replay seed {seed}")
        cases = row["pulses"]
        steps = sorted(case["step"] for case in cases)
        if not steps or len(set(steps)) != len(steps):
            raise ValueError("Expected one replay per pulse step")
        current = {
            key: row[key]
            for key in ("worlds", "substeps", "clean_horizon", "window", "newtons")
        }
        current.update(
            steps=steps,
            deadline=row.get("deadline"),
            grid=row.get("grid", "standard"),
            tangent_delay=row.get("tangent_delay", 0),
        )
        if group is not None:
            cases = [select_slice(case, *group) for case in cases]
            sizes = {case["worlds"] for case in cases}
            if len(sizes) != 1 or not 0 < cases[0]["worlds"] <= row["worlds"]:
                raise ValueError("Invalid replay group size")
            current["group"] = dict(
                parameter=group[0], value=group[1], worlds=cases[0]["worlds"]
            )
        if config is not None and config != current:
            raise ValueError("Inconsistent replay settings")
        config = current
        # The clean rollout records only full-grid losses.
        metrics = (
            {}
            if group is not None
            else {key: row[key] for key in ("clean_mean_loss", "clean_max_loss")}
        )
        names = ["terminal_rate", "zero_force_s", "peak_force", "separation_rate"]
        if config["deadline"] is not None:
            names += ["deadline_rate", "sustained_rate", "relapse_rate"]
        for name in names:
            field = "pulse_" + name
            values = []
            for case in cases:
                value = case[field]
                values.append(value)
                metrics[f"step_{case['step']}/{name}"] = value
            metrics[f"mean/{name}"] = fmean(values)
        if not all(math.isfinite(x) for x in metrics.values()):
            raise ValueError("Non-finite replay metric")
        by_seed[seed] = metrics
    if not by_seed:
        raise ValueError("No replay records")
    return config, by_seed


def compare_replays(rows, baseline, *, group=None):
    """Pair by seed before computing differences, keeping each pulse timing visible."""
    config, current = collect_replays(rows, group=group)
    reference, old = collect_replays(baseline, group=group)
    if old.keys() != current.keys() or reference != config:
        raise ValueError("Expected identical replay settings and seed sets")
    pairs = {seed: (old[seed], current[seed]) for seed in sorted(old)}
    return {
        "seeds": sorted(pairs),
        "config": config,
        "metrics": compare(pairs, "baseline", "candidate"),
    }


def records(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument(
        "--baseline",
        type=Path,
        nargs="+",
        help="Reference JSONL shards using the same seeds and evaluation suite",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Pair grad_advdr_replay JSONL records by seed against --baseline.",
    )
    parser.add_argument(
        "--slice",
        nargs=2,
        metavar=("PARAMETER", "VALUE"),
        help="Restrict replay comparisons to one group collected with --breakdown.",
    )
    args = parser.parse_args()
    group = None
    if args.slice:
        if not args.replay:
            parser.error("--slice requires --replay")
        try:
            group = (args.slice[0], float(args.slice[1]))
        except ValueError:
            parser.error("--slice requires a numeric value")
        if not math.isfinite(group[1]):
            parser.error("--slice requires a finite value")
    if args.replay and not args.baseline:
        parser.error("--replay requires --baseline")
    baseline = records(args.baseline) if args.baseline else None
    report = (
        compare_replays(records(args.paths), baseline, group=group)
        if args.replay
        else summarize(records(args.paths), baseline=baseline)
    )
    print(json.dumps(report, indent=2, allow_nan=False))
