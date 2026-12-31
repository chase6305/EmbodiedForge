"""Match complete physical conditions in the G1 balance experiment."""

import argparse
import json
from pathlib import Path

import audit_g1_fine_balance as replay
import mujoco as mj
from compare_g1_substeps import read
from g1_lift_storage import bundle_identity as identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def load(path):
    return json.loads(path.read_bytes())


def recorded(folder, config, series, *, parent=False, against=None):
    """Verify a stored replay, including its paired audit when available."""
    source = "teacher" if parent else "deploy"
    sub = ("parent-" if parent else "") + series
    run = folder / "audit" / sub
    report = load(run / "run.json")
    data = run / "shots.jsonl"
    expected = dict(
        kind="g1-balance-replay",
        mujoco=mj.__version__,
        series=series,
        source=source,
        frozen=file_sha256(folder / "frozen.json"),
        policy=config[source],
        shots=file_sha256(data),
    )
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Inconsistent balance replay")
    with data.open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    if against is None:
        if "against" in report:
            raise ValueError("The balance replay needs its reference")
        schedule = replay.plan(config, series)
    else:
        if parent:
            raise ValueError("Select one balance reference")
        schedule, original, digest = replay.matched_schedule(against, config, series)
        if config["deploy"] != identity(folder / "deploy"):
            raise ValueError("Modified balance controller")
        paired = dict(
            frozen=digest,
            schedule=[list(record) for record in schedule],
            results={str(f): compare(original, rows, f) for f in replay.FACTORS},
        )
        if report.get("against") != paired:
            raise ValueError("Changed balance comparison")
    jobs = replay.jobs(None, schedule)
    for item, (_, label, i, trial) in zip(rows, jobs, strict=True):
        if (
            item["label"] != label
            or item["index"] != i
            or item["trial"] != trial
            or set(item["factors"]) != {"2", "4"}
        ):
            raise ValueError("Changed trial or clock")
    if report["summary"] != {str(f): replay.summary(rows, f) for f in replay.FACTORS}:
        raise ValueError("Changed balance metrics")
    return rows


def previous(parent, actor, series, manifest):
    """Reuse the verified 1.9 s prefix and the matching 2.7 s continuation."""
    original = []
    schedule = replay.plan(manifest, series)
    for label, n, seed in schedule:
        run = parent / "audit" / series / label / "fine"
        rows, report = read(run, actor, label)
        if len(rows) != n or report["seed"] != seed:
            raise ValueError("Changed original trial set")
        original.extend(dict(label=label, **item) for item in rows)
    for factor in replay.FACTORS:
        record = load(parent / "return" / f"{series}-{factor}" / "run.json")
        if (
            record["frozen"] != manifest["parent"]
            or record["series"] != series
            or record["factor"] != factor
        ):
            raise ValueError("Changed arm return evaluation")
        for trial, settle in zip(original, record["shots"], strict=True):
            if any(trial[k] != settle[k] for k in ("label", "index")):
                raise ValueError("The settlement record belongs to a different shot")
            data = trial["factors"]
            data[str(factor)] = dict(shot=data[str(factor)], settle=settle)
    return original


def failures(record):
    result = record["shot"]
    rest = record["settle"]
    return dict(
        miss=not result["made"],
        non_swish=not result["swish"],
        unloaded=bool(rest["unload"]),
        limit=max(result["peak_demand_fraction"], rest["peak_hold_demand"]) >= 1 - 1e-9,
        speed=max(result["speed_fraction"], rest["peak_hold_speed"]) >= 1.0,
        guard=result["peak_guard_n"] > 1e-6,
        weak_pair=result["hold"]["pair_n"] <= replay.audit.THRESHOLD_N,
        weak_six=result["hold"]["six_n"] <= replay.audit.THRESHOLD_N,
        guide=result["guide_recontacts"] > 0,
        contact=any(
            result[k]
            for k in ("body_ball_contact", "body_floor_contact", "self_contact")
        ),
        unsettled=not rest["rest_pass"],
    )


def compare(left, right, factor):
    before = replay.summary(left, factor)
    after = replay.summary(right, factor)
    changes = {}
    for a, b in zip(left, right, strict=True):
        if any(a[k] != b[k] for k in ("trial", "label", "index")):
            raise ValueError("Different physical trials")
        x, y = [failures(item["factors"][str(factor)]) for item in (a, b)]
        for name, old in x.items():
            group = changes.setdefault(name, dict(resolved=[], new=[], both=[]))
            if old or y[name]:
                key = "both" if old and y[name] else "resolved" if old else "new"
                group[key].append([a["label"], a["index"]])
    return dict(before=before, after=after, changes=changes)


def run(folder, parent, output):
    frozen = folder / "frozen.json"
    config = load(frozen)
    if (
        config["parent"] != file_sha256(parent / "frozen.json")
        or config["teacher"] != identity(parent / "deploy")
        or config["deploy"] != identity(folder / "deploy")
    ):
        raise ValueError("Different policy in the matched runs")
    actor = Deployment(parent / "deploy")
    first = load(parent / "frozen.json")
    results = {}
    parents = {"g1-fine-grip": "g1-fine-balance", "g1-fine-margin": "g1-fine-grip"}
    for series in config["tests"]:
        if config["kind"] in parents:
            if (
                first.get("kind") != parents[config["kind"]]
                or first["deploy"] != config["teacher"]
            ):
                raise ValueError("Expected the preceding frozen grip policy")
            # Reuse a complete archived parent series only on the same schedule.
            if first["tests"].get(series) == config["tests"][series]:
                left = recorded(parent, first, series)
            else:
                left = recorded(folder, config, series, parent=True)
        elif series == "independent":
            left = recorded(folder, config, series, parent=True)
        else:
            left = previous(parent, actor, series, config)
        right = recorded(folder, config, series)
        results[series] = {str(f): compare(left, right, f) for f in replay.FACTORS}
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(kind="g1-paired-fine-balance", frozen=file_sha256(frozen), series=results),
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("balance", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.balance, args.parent, args.output)
