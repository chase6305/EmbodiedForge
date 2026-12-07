"""Motion identity and paired full-clip comparisons for G1 evaluation records."""

import hashlib
import json
from pathlib import Path

from embodiedforge.runtime.hashing import snapshot_file_hashes


def evaluation_protocol(snapshot, motion_files, backend, robot_hash):
    inputs = [Path(name) for name in motion_files]
    # Clip names in a compact library are inside its payload. CSV names come
    # from their stems. Moving the same library does not change the comparison.
    sources = [
        (
            p.stem if p.suffix != ".pt" else "",
            snapshot_file_hashes(p.resolve(strict=True))[0],
        )
        for p in inputs
    ]
    task = {
        k: v
        for k, v in snapshot["contract_snapshot"].items()
        if k.startswith("env.")
        and k
        not in {"env.commands.motion.motion_files", "env.commands.motion.mjcf_path"}
    }
    return {
        "backend": backend,
        "robot_xml_sha256": robot_hash,
        "motions_sha256": hashlib.sha256(json.dumps(sources).encode()).hexdigest(),
        "task_sha256": hashlib.sha256(
            json.dumps(task, sort_keys=True).encode()
        ).hexdigest(),
    }


def read_evaluation(directory):
    manifest = json.loads((directory / "run.json").read_text())
    identity = manifest["run_contract"]
    if (
        manifest["status"] != "complete"
        or identity["workflow"] != "uni-supermimic"
        or identity["operation"] != "eval"
    ):
        raise ValueError(f"Expected a completed Uni-SuperMimic evaluation: {directory}")
    result = json.loads((directory / "result.json").read_text())
    if "evaluation_protocol" not in result:
        raise ValueError(
            f"Re-evaluate this checkpoint to record its motion and model identity: {directory}"
        )
    return manifest["source"]["revision"], result


def tracking_progress(per_clip, reference_steps):
    """Count tracked physics steps against the complete reference on each clip."""
    if not per_clip or per_clip.keys() != reference_steps.keys():
        raise ValueError("Reference lengths must cover the evaluated clips")
    total = 0
    fractions = []
    for name, clip in per_clip.items():
        length = reference_steps[name]
        steps = clip["steps"]
        if length < 1 or not 0 <= steps <= length:
            raise ValueError(f"Invalid tracked steps on {name}: {steps} of {length}")
        total += steps
        fractions.append(steps / length)
    return {
        "tracked_steps": total,
        "frame_fraction": total / sum(reference_steps.values()),
        "mean_clip_fraction": sum(fractions) / len(fractions),
    }


def paired_comparison(baseline_dir, candidate_dir):
    revision, baseline = read_evaluation(baseline_dir)
    other_revision, candidate = read_evaluation(candidate_dir)
    if revision != other_revision:
        raise ValueError(f"SDK revisions must match: {revision} != {other_revision}")
    first, second = baseline["evaluation_protocol"], candidate["evaluation_protocol"]
    if first != second:
        missing = object()
        changed = sorted(
            key
            for key in first.keys() | second.keys()
            if first.get(key, missing) != second.get(key, missing)
        )
        raise ValueError(f"Evaluation protocols must match. Check {', '.join(changed)}")
    left, right = baseline["per_clip"], candidate["per_clip"]
    if not left or left.keys() != right.keys():
        raise ValueError("Paired comparison needs identical, nonempty clip sets")
    recovered, regressed = [], []
    deltas = {}
    for name in sorted(left):
        a, b = left[name], right[name]
        if a["failed"] and not b["failed"]:
            recovered.append(name)
        if b["failed"] and not a["failed"]:
            regressed.append(name)
        deltas[name] = b["norm_return"] - a["norm_return"]
    result = {
        "clips": len(left),
        "baseline_iteration": baseline["iteration"],
        "candidate_iteration": candidate["iteration"],
        "baseline_completed": len(left) - baseline["n_failed"],
        "candidate_completed": len(right) - candidate["n_failed"],
        "recovered": recovered,
        "regressed": regressed,
        "mean_return_delta": sum(deltas.values()) / len(deltas),
        "frame_weighted_return_delta": candidate["norm_return_framew"]
        - baseline["norm_return_framew"],
        "per_clip": deltas,
    }
    if "actor_state_sha256" in baseline and "actor_state_sha256" in candidate:
        result["same_actor_state"] = (
            baseline["actor_state_sha256"] == candidate["actor_state_sha256"]
        )
    # Older records already contain step counts. A matched new evaluation can
    # supply the denominators for both sides without replaying the older policy.
    lengths = candidate.get("reference_steps") or baseline.get("reference_steps")
    if lengths is not None:
        if any(
            r.get("reference_steps", lengths) != lengths for r in (baseline, candidate)
        ):
            raise ValueError(
                "Reference clip lengths differ between matched evaluations"
            )
        a, b = tracking_progress(left, lengths), tracking_progress(right, lengths)
        result["tracking_delta"] = {k: b[k] - a[k] for k in a}
        result["per_clip_step_delta"] = {
            n: right[n]["steps"] - left[n]["steps"] for n in sorted(left)
        }
    return result
