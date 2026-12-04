"""Read the inference actor independently of training-only checkpoint tensors."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_identity, snapshot_file_hashes


def load_checkpoint(path):
    import torch

    # Current SDK archives can page in just the deployed weights. Legacy torch
    # files use the regular CPU loader because their storages cannot be mapped.
    return torch.load(
        path, map_location="cpu", weights_only=True, mmap=is_zipfile(path)
    )


def actor_state_sha256(actor):
    """Fingerprint deployed weights and buffers independently of the torch file layout."""
    import torch

    digest = hashlib.sha256(b"uni-supermimic-actor-state-v1\0")
    for name, tensor in sorted(actor.items()):
        header = json.dumps(
            [name, str(tensor.dtype), list(tensor.shape)], separators=(",", ":")
        )
        digest.update(header.encode("ascii") + b"\0")
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(memoryview(raw.numpy()))
    return digest.hexdigest()


def evaluation_directory(checkpoint, snapshot, library, output):
    if library is None:
        return checkpoint.parent
    library = Path(library).resolve(strict=True)
    if library.suffix != ".pt" or not library.is_file():
        raise ValueError(f"Expected a compact G1 .pt motion library: {library}")
    # This snapshot was read for this evaluation only. The training run on disk
    # retains the original library and the SDK restores all other task fields.
    snapshot["config"]["env"]["commands"]["motion"]["motion_files"] = [str(library)]
    snapshot["contract_snapshot"]["env.commands.motion.motion_files"] = [str(library)]
    write_json(output / "run_config.json", snapshot)
    return output


def _average_policy(checkpoint, state, average_from):
    """Average deployed parameters from numbered checkpoints in this training directory."""
    if not 0 <= average_from < state["iteration"]:
        raise ValueError("Average start must precede the final checkpoint iteration")
    paths = []
    for path in checkpoint.parent.glob("ckpt_*.pt"):
        suffix = path.stem.removeprefix("ckpt_")
        if (
            suffix.isascii()
            and suffix.isdigit()
            and average_from <= int(suffix) < state["iteration"]
        ):
            paths.append((int(suffix), path))
    if not paths:
        raise ValueError(
            "No earlier numbered checkpoints in the requested averaging interval"
        )
    latest = state["models"]["policy"]
    # Every trainable tensor of the pinned MLP and Joint Attention actors is a
    # weight or bias. Keep the latest observation/goal moments and position buffers.
    params = {
        k: t.clone() for k, t in latest.items() if k.endswith((".weight", ".bias"))
    }
    if not params:
        raise ValueError("No deployed actor parameters to average")
    sources = []
    seen = set()
    for count, (step, path) in enumerate(sorted(paths), start=2):
        if step in seen:
            raise ValueError(f"Duplicate numbered checkpoint iteration: {step}")
        seen.add(step)
        digest, _, info = snapshot_file_hashes(path)
        other = load_checkpoint(path)
        if other["iteration"] != step or any(
            state[k] != other[k] for k in ("algorithm", "format", "task", "config")
        ):
            raise ValueError(f"Incompatible checkpoint for averaging: {path}")
        actor = other["models"]["policy"]
        if actor.keys() != latest.keys() or any(
            t.shape != latest[k].shape or t.dtype != latest[k].dtype
            for k, t in actor.items()
        ):
            raise ValueError(f"Deployed actor tensor layout differs: {path}")
        for key, tensor in params.items():
            tensor.lerp_(actor[key], 1 / count)
        sources.append(
            (path, info, {"iteration": step, "sha256": digest, "file": path.name})
        )
        del other, actor
    return latest | params, sources


def export_policy(checkpoint, snapshot, output, *, average_from=None):
    import torch
    from unisupermimic import ALGORITHM, CHECKPOINT_FORMAT

    source_hash, _, source_info = snapshot_file_hashes(checkpoint)
    state = load_checkpoint(checkpoint)
    if state.get("format") != CHECKPOINT_FORMAT or state.get("algorithm") != ALGORITHM:
        raise ValueError(
            "Export needs a checkpoint from the pinned Uni-SuperMimic learner"
        )
    policy = {
        k: state[k] for k in ("algorithm", "format", "task", "config", "iteration")
    }
    # The SDK stores its deployed EMA and input normalizers under this key.
    actor, sources = state["models"]["policy"], []
    if average_from is not None:
        actor, sources = _average_policy(checkpoint, state, average_from)
    policy["models"] = {"policy": actor}
    target = output / "policy.pt"
    with TemporaryDirectory(dir=output) as temporary:
        path = Path(temporary) / target.name
        torch.save(policy, path)
        actor_digest = actor_state_sha256(actor)
        if any(
            file_identity(p.stat()) != file_identity(info) for p, info, _ in sources
        ):
            raise ValueError("Earlier checkpoint changed during export")
        if file_identity(checkpoint.stat()) != file_identity(source_info):
            raise ValueError("Source checkpoint changed during export")
        write_json(output / "run_config.json", snapshot)
        path.replace(target)
    result = {
        "policy": target.name,
        "iteration": policy["iteration"],
        "source_sha256": source_hash,
        "policy_sha256": snapshot_file_hashes(target)[0],
        "actor_state_sha256": actor_digest,
        "source_bytes": source_info.st_size,
        "policy_bytes": target.stat().st_size,
    }
    if sources:
        result["averaged_checkpoints"] = [record for _, _, record in sources] + [
            {
                "iteration": state["iteration"],
                "sha256": source_hash,
                "file": checkpoint.name,
            }
        ]
    return result
