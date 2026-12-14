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
    result["worst_terminal"] = min(c["pulse_terminal_rate"] for c in cases.values())
    for (step, force), case in sorted(cases.items()):
        result[f"terminal_{step}_{force}N"] = case["pulse_terminal_rate"]
    return result


def summarize(rows):
    """Compute paired differences and their standard error over independent seeds."""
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

    metrics = {}
    for name in next(iter(pairs.values()))[0]:
        differences = [a[name] - u[name] for u, a in pairs.values()]
        metrics[name] = {
            "uniform": fmean(u[name] for u, _ in pairs.values()),
            "adv": fmean(a[name] for _, a in pairs.values()),
            "adv_minus_uniform": fmean(differences),
            "paired_se": stdev(differences) / math.sqrt(len(pairs))
            if len(pairs) > 1
            else None,
            "adv_higher": sum(d > 0 for d in differences),
            "adv_lower": sum(d < 0 for d in differences),
        }
    return {
        "seeds": sorted(pairs),
        "config": reference[0],
        "torch": reference[1],
        "metrics": metrics,
    }


def records(paths):
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(summarize(records(args.paths)), indent=2, allow_nan=False))
