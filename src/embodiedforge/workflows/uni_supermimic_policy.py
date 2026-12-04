"""Read the inference actor independently of training-only checkpoint tensors."""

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


def export_policy(checkpoint, snapshot, output):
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
    policy["models"] = {"policy": state["models"]["policy"]}
    target = output / "policy.pt"
    with TemporaryDirectory(dir=output) as temporary:
        path = Path(temporary) / target.name
        torch.save(policy, path)
        if file_identity(checkpoint.stat()) != file_identity(source_info):
            raise ValueError("Source checkpoint changed during export")
        write_json(output / "run_config.json", snapshot)
        path.replace(target)
    return {
        "policy": target.name,
        "iteration": policy["iteration"],
        "source_sha256": source_hash,
        "policy_sha256": snapshot_file_hashes(target)[0],
        "source_bytes": source_info.st_size,
        "policy_bytes": target.stat().st_size,
    }
