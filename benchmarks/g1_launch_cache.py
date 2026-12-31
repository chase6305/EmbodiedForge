"""Verified replay of full nominal, varied and supplementary launch labels."""

import json

import numpy as np
import torch
from g1_lift_storage import verify_samples, write_array

from embodiedforge.runtime.artifacts import write_json


def labels(folder, name, provenance, shape, generate):
    """Retain the clearance column as well as the inverse target for a restart.

    Keep paired and extra launches separate. Never interpret an old inverse
    example file without clearance as a new physical training sample.
    """
    if folder is None:
        return generate()
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{name}.npy"
    receipt = folder / f"{name}.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_bytes())
        if saved["source"] != provenance:
            raise ValueError(f"Mismatched cached launch inputs or samples at {file}")
        try:
            verify_samples(file, saved["sha256"])
        except ValueError as error:
            raise ValueError(
                f"Mismatched cached launch inputs or samples at {file}"
            ) from error
        result = torch.from_numpy(np.load(file, allow_pickle=False))
    else:
        result = generate()
    if (
        tuple(result.shape) != shape
        or result.dtype != torch.float32
        or not all(torch.isfinite(x).all() for x in result.split(64))
    ):
        raise ValueError("Expected complete, finite float32 launch labels")
    if not receipt.is_file():
        # No replacement of a partially written file or concurrent writer.
        digest = write_array(file, result.numpy())
        write_json(receipt, dict(source=provenance, sha256=digest))
    return result
