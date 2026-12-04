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


def _evaluation(directory):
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


def paired_comparison(baseline_dir, candidate_dir):
    revision, baseline = _evaluation(baseline_dir)
    other_revision, candidate = _evaluation(candidate_dir)
    if (
        revision != other_revision
        or baseline["evaluation_protocol"] != candidate["evaluation_protocol"]
    ):
        raise ValueError(
            "The SDK revision, backend, motion library, model and task must match"
        )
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
    return {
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
