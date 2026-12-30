"""Rebuild the calibrated finger controller from a palm checkpoint.

Only the right middle lift uses the replayed APG history here. The other
nine fitted response arrays are read from the archived load calibration.
Verify the common encoder centering, the actual motor wave and the ONNX
graphs independently before binding the result to an evaluation.
"""

import argparse
import shutil
from pathlib import Path

import g1_pair_history as history
import numpy as np
import torch

from embodiedforge.basketball.deploy import Deployment, export
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


@torch.no_grad()
def install(actor, fields, wave, center, sense):
    palm = actor.palm_feedback
    if palm is None or palm.load is not None:
        raise ValueError("Expected a palm checkpoint before hand load calibration")
    parent = actor.center.detach().cpu().numpy()[0, : len(center)]
    expected = sense.copy()
    expected[0] += (parent - center) * 1.0e3 @ expected[1:]
    palm.enable_load()
    parameters = dict(palm.load.named_parameters())
    if set(parameters) != set(fields):
        raise ValueError("Wrong set of hand load coefficients")
    for key, tensor in parameters.items():
        value = fields[key]
        if (
            value.shape != tuple(tensor.shape)
            or value.dtype != np.dtype("float64")
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"Invalid coefficient array for {key}")
    if not np.allclose(expected, fields["sense"], rtol=0, atol=1.0e-12):
        raise ValueError("Different encoder centering or gain")
    if not np.array_equal(wave, np.pad(fields["middle"], ((0, 0), (15, 0)))):
        raise ValueError("The fitted lift does not match the applied middle correction")
    for key, tensor in parameters.items():
        tensor.copy_(torch.from_numpy(fields[key]))
    actor.hold_feedback.validate()


def rebuild(teacher, pair, coefficients, output):
    torch.set_num_threads(1)
    samples = history.read(teacher, pair / "samples")
    waves, record = history.weights(samples, pair / "history")
    model = samples.actor.model()
    actor = read_policy(model, teacher / "train").eval()
    digest = file_sha256(coefficients)
    with (
        np.load(coefficients, allow_pickle=False) as z,
        np.load(pair / "samples/lift.npz", allow_pickle=False) as data,
    ):
        install(actor, dict(z), waves[-1], data["center"], data["sense"])
    margin = actor.command_margin(model)
    if margin["min_margin_rad"] <= 0:
        raise ValueError("Motor targets exceed the joint envelope")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "train"
    path.mkdir()
    write_json(path / "checkpoint.json", checkpoint(actor, model))
    shutil.copyfile(coefficients, output / "load.npz")
    if file_sha256(output / "load.npz") != digest:
        raise ValueError("Changed calibration file")
    export(path, output / "deploy", samples.source)
    deployed = Deployment(output / "deploy")
    manifest = deployed.manifest
    if (
        manifest["court_sha256"] != samples.actor.manifest["court_sha256"]
        or manifest["checkpoint_sha256"] != file_sha256(path / "checkpoint.json")
        or not manifest["simulation_only"]
    ):
        raise ValueError("Court or exported checkpoint changed")
    metadata = dict(
        kind="g1-finger-contact-calibration",
        base_policy=samples.actor.manifest["policy_sha256"],
        base_checkpoint=samples.teacher,
        pair_samples=samples.sha,
        pair_weights=record["sha256"],
        pair_history=file_sha256(pair / "history/run.json"),
        pair_step=record["history"][-1]["step"],
        load_sha256=digest,
        command_bounds=margin,
        checkpoint_sha256=manifest["checkpoint_sha256"],
        policy_sha256=manifest["policy_sha256"],
    )
    write_json(output / "calibration.json", metadata)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "pair", "coefficients", "output"):
        parser.add_argument(name, type=Path)
    result = rebuild(**vars(parser.parse_args()))
    print(result["checkpoint_sha256"], result["policy_sha256"])
