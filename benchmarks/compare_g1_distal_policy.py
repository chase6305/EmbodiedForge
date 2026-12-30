"""Cross-check the two releases on the union of their held-out extremes.

Recreate each missing arena throw with the same noise batch, motor lag and net.
Reuse an existing throw only after validating the original selection and release
scores. Predictions and arena observations are kept as separate fields.
"""

import argparse
from pathlib import Path

import audit_g1_distal_policy as audit
import numpy as np
import torch

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

LABELS = ("previous", "current")


SAME = "g1-distal-matched"
HANDOFF = "g1-arm-handoff-matched"
INPUTS = ("target", "dynamic", "shift", "lag", "offset")
# All complete sensor windows strictly before the first arm correction.
PREFIX = (LIFT.stop - grip.FIRST) // grip.SAMPLES * grip.CHANNELS


def check_inputs(before, after):
    """Match reset and noise slots, allowing only later measurements to change."""
    if before.shape != after.shape or before.dtype != after.dtype or not before.size:
        raise ValueError("Incompatible matched batches")
    for name in (*INPUTS, "angles"):
        x, y = before[name], after[name]
        if name == "angles":
            if x.shape[-1] != grip.WIDTH:
                raise ValueError("Incomplete matched encoder history")
            x, y = x[..., :PREFIX], y[..., :PREFIX]
        if x.tobytes() != y.tobytes():
            raise ValueError(f"Different matched {name}")


def scheme(roots, info, scores):
    """Accept either one common pickup or the verified child of the first policy."""
    before, after = (r["base"] for r in info)
    pairs = list(zip(info[0]["profiles"], info[1]["profiles"], strict=True))
    if before == after:
        if not np.array_equal(scores[0]["base"], scores[1]["base"]) or any(
            p["releases_sha256"] != q["releases_sha256"] for p, q in pairs
        ):
            raise ValueError("Need identical lifts for common pickup policies")
        return dict(kind=SAME)

    from fit_g1_arm_handoff import verify

    omit = {"policy_sha256", "checkpoint_sha256", "manifest_sha256"}
    if {k: v for k, v in before.items() if k not in omit} != {
        k: v for k, v in after.items() if k not in omit
    } or any(p["releases_sha256"] == q["releases_sha256"] for p, q in pairs):
        raise ValueError("Expected fresh handoff lifts on the same court and sampler")
    # Reconstruct both parts of the pulse from the parent's exact checkpoint.
    train = roots[1] / "base/train"
    verify(roots[0] / "entry", train)
    return dict(
        kind=HANDOFF,
        handoff_sha256=file_sha256(train / "run.json"),
        prefix_width=PREFIX,
        matched_inputs=list(INPUTS),
        release_batches=[
            [p["releases_sha256"], q["releases_sha256"]] for p, q in pairs
        ],
    )


def load_shard(root, teacher, data, profile, block, stress):
    values, digest = audit.samples.load(
        root / "base/deploy",
        teacher,
        data,
        profile["shard"],
        stress=stress,
        split="validation",
    )
    raw = values.reshape(-1)
    if digest != profile["releases_sha256"] or not np.array_equal(
        block["base"], raw["metrics"]
    ):
        raise ValueError("Mismatched held-out sample batch")
    return raw["launch"]


def arena_stats(rows):
    return dict(
        shots=len(rows),
        made=sum(int(m["made"]) for m in rows),
        valid_swishes=sum(int(m["swish"] and m["motion_valid"]) for m in rows),
        invalid=sum(int(not m["motion_valid"]) for m in rows),
        rim_contacts=sum(int(m["rim_contact"]) for m in rows),
        min_clearance_mm=min(float(m["clearance_lower_mm"]) for m in rows),
    )


def matched(before, after):
    """Compute changes using paired scores, independent of each policy's base."""
    if before.shape != after.shape or before.ndim != 1 or not len(before):
        raise ValueError("Unpaired release windows")
    delta = after["error_mm"] - before["error_mm"]
    gap = after["swept_mm"] - before["swept_mm"]
    if not np.isfinite(delta).all() or not np.isfinite(gap).all():
        raise ValueError("Invalid release comparison")
    return dict(
        previous=audit.report(before, before),
        current=audit.report(after, before),
        better_by_3mm=int((delta < -3).sum()),
        max_gain_mm=float(-delta.min()),
        max_loss_mm=float(delta.max()),
        mean_clearance_change_mm=float(gap.mean()),
    )


def evidence(root, population, models, stress):
    teacher, actor = models
    folder = root / population
    info = audit.read(folder / "run.json")
    sampler = audit.challenge if stress else audit.samples
    count = (
        audit.challenge.PROFILES if stress else audit.samples.PER_SHARD
    ) * audit.SHOTS
    shards = tuple(audit.challenge.VALIDATION if stress else audit.VALIDATION)
    name = "g1-rubber-stress-validation" if stress else "g1-distal-validation"
    if (
        info["kind"] != name
        or info["population"] != "held-out"
        or info["mujoco"] != audit.mj.__version__
        or info["dt"] != audit.DT
        or info["base"] != audit.samples.provenance(root / "base/deploy", teacher)
        or info["controller"] != audit.samples.provenance(root / "entry/deploy", actor)
        or info["sampler_sha256"] != file_sha256(Path(sampler.__file__))
        or [p["shard"] for p in info["profiles"]] != list(shards)
        or any(p["count"] != count for p in info["profiles"])
    ):
        raise ValueError("Different controller, sampler or validation split")
    path = folder / "scores.npy"
    audit.verify_samples(path, info["window_scores_sha256"])
    data = np.load(path, allow_pickle=False)
    if (
        data.shape != (count * len(shards),)
        or data.dtype != audit.COLUMNS
        or audit.report(data["final"], data["base"]) != info["final"]
    ):
        raise ValueError("Inconsistent release scores")
    blocks = dict(zip(shards, data.reshape(len(shards), count), strict=True))
    keys = [(s, i) for s in shards for i in audit.choose(blocks[s]["final"])]
    if [(t["shard"], t["index"]) for t in info["trials"]] != keys:
        raise ValueError("Incomplete or reordered arena trials")
    old = dict(zip(keys, info["trials"], strict=True))
    for (s, i), item in old.items():
        row = blocks[s]["final"][i]
        if (
            row["swept_mm"] != item["predicted_clearance_mm"]
            or row["error_mm"] != item["predicted_error_mm"]
        ):
            raise ValueError("Different arena selection")
    return info, data, blocks, old


def checked_match(roots, models, pop):
    """Bind the published pairing to both score arrays and all saved throws."""
    stress = pop == "stress_validation"
    if not stress and pop != "validation":
        raise ValueError("Unknown validation population")
    meta = audit.read(roots[1] / "matched" / f"{pop}.json")
    info, scores, blocks, records = zip(
        *(
            evidence(root, pop, m, stress)
            for root, m in zip(roots, models, strict=True)
        ),
        strict=True,
    )
    keys = sorted(records[0].keys() | records[1].keys())
    pair = scheme(roots, info, scores)
    if (
        any(meta.get(k) != value for k, value in pair.items())
        or meta["population"] != pop
        or meta["source_sha256"]
        != [file_sha256(root / pop / "run.json") for root in roots]
        or meta["controller"] != [m["controller"] for m in info]
        or meta["windows"] != matched(*(v["final"] for v in scores))
        or [(row["shard"], row["index"]) for row in meta["trials"]] != keys
    ):
        raise ValueError("Different matched population, source or prediction")
    for j, label in enumerate(LABELS):
        details = [row[label] for row in meta["trials"]]
        if meta["arena"][label] != arena_stats([v["metrics"] for v in details]):
            raise ValueError("Inconsistent matched arena results")
        for key, t in zip(keys, details, strict=True):
            s, i = key
            row = blocks[j][s]["final"][i]
            if (
                (t["shard"], t["index"]) != key
                or t["predicted_clearance_mm"] != row["swept_mm"]
                or t["predicted_error_mm"] != row["error_mm"]
                or (key in records[j] and t != records[j][key])
            ):
                raise ValueError("Different matched arena throw")
    for t in meta["trials"]:
        if any(t["previous"][k] != t["current"][k] for k in ("spot", "delay_ticks")):
            raise ValueError("Different matched spot or delay")
    return meta


def compare(roots, data, *, stress=False, current_data=None):
    models = [audit.verified(root) for root in roots]
    pop = "stress_validation" if stress else "validation"
    info, scores, blocks, records = zip(
        *(
            evidence(root, pop, m, stress)
            for root, m in zip(roots, models, strict=True)
        ),
        strict=True,
    )
    pair = scheme(roots, info, scores)
    separate = pair["kind"] == HANDOFF
    if separate != (current_data is not None):
        raise ValueError("Separate current data required only for handoff lifts")
    windows = matched(*(v["final"] for v in scores))
    selection = sorted(records[0].keys() | records[1].keys())
    extra = [0, 0]
    for p, q in zip(info[0]["profiles"], info[1]["profiles"], strict=True):
        shard = p["shard"]
        batches = [(data, p)]
        if separate:
            batches.append((current_data, q))
        rows = [
            load_shard(
                roots[j], models[j][0], folder, profile, blocks[j][shard], stress
            )
            for j, (folder, profile) in enumerate(batches)
        ]
        if separate:
            check_inputs(*rows)
        for j, (_, actor) in enumerate(models):
            launches = rows[j if separate else 0]
            missing = [
                i for s, i in selection if s == shard and (s, i) not in records[j]
            ]
            if not missing:
                continue
            extra[j] += audit.native_pickups(
                roots[j] / "entry/deploy/court.xml",
                actor,
                shard,
                missing,
                launches,
                stress=stress,
            )
            for i in missing:
                _, detail = audit.arena(actor, shard, i, launches[i], stress=stress)
                score = blocks[j][shard]["final"][i]
                detail.update(
                    predicted_clearance_mm=float(score["swept_mm"]),
                    predicted_error_mm=float(score["error_mm"]),
                )
                records[j][shard, i] = detail
            print(
                pop,
                LABELS[j],
                shard,
                len(missing),
                "additional arena trials",
                flush=True,
            )
        for folder, profile in batches:
            audit.verify_samples(
                audit.samples.part(folder, shard) / "release.npy",
                profile["releases_sha256"],
            )
    trials = [
        dict(
            shard=s,
            index=i,
            **{key: rows[s, i] for key, rows in zip(LABELS, records, strict=True)},
        )
        for s, i in selection
    ]
    for t in trials:
        for k in ("spot", "delay_ticks", "shard", "index"):
            if t["previous"][k] != t["current"][k]:
                raise ValueError("Different physical trial")
    arena = {key: arena_stats([t[key]["metrics"] for t in trials]) for key in LABELS}
    print(pop, arena, flush=True)
    return dict(
        **pair,
        population=pop,
        controller=[v["controller"] for v in info],
        source_sha256=[file_sha256(r / pop / "run.json") for r in roots],
        windows=windows,
        arena=arena,
        additional_pickups=extra,
        trials=trials,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "data", "stress_data", "output"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--current-data",
        type=Path,
        help="Handoff data root with separate regular and stress pickup shards",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    for stress, folder in enumerate((args.data, args.stress_data)):
        current = None
        if args.current_data:
            current = args.current_data / ("stress" if stress else "regular")
        result = compare(
            (args.previous, args.current),
            folder,
            stress=bool(stress),
            current_data=current,
        )
        write_json(args.output / (result["population"] + ".json"), result)
