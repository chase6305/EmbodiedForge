"""Transfer a free-start policy to the relaxed-lift adaptive court.

Preserve the launch for the same deviation from a nominal encoder trace,
then estimate the drive response on lifts made with the new arm motion.
Use --smooth for the subsequent material-only transfer, which preserves
both the arm motion and the trained stance sensor. Refitting the aim and
the residual is a separate training step. Use --cradle on that progressive
court to change the lift and estimate the pressure and stance sensors again.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.scene import (
    CRADLE_COURT_SHA256,
    RELAXED_COURT_SHA256,
    SMOOTH_COURT_SHA256,
    build_scene,
    scene_xml,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def recenter(policy, model):
    """Update the physical zero of all encoder features together."""
    import torch

    from embodiedforge.basketball.policy import prefix

    with torch.no_grad():
        _, center = prefix(model, np.zeros((1, 3)))
        observations = torch.as_tensor(
            np.asarray(policy.probes(model)), dtype=center.dtype
        )
        shift = center - policy.center
        previous = observations.clone()
        previous[:, 2:] -= shift
        before = policy(previous)
        policy.center.copy_(center)
        after = policy(observations)
        torch.testing.assert_close(before, after, rtol=0, atol=1e-10)
        return {
            "center_shift_rad": shift.abs().max().item(),
            "matched_deviation_max_delta_rad": (before - after).abs().max().item(),
        }


def prepare(initial, output, g1=None, threads=1, *, smooth=False, cradle=False):
    from prepare_g1_free_start import check_start

    from embodiedforge.basketball.drive_fit import fit_stance_sensor
    from embodiedforge.basketball.finger_fit import transfer_sensor
    from embodiedforge.basketball.policy import checkpoint, read_policy

    if threads < 1:
        raise ValueError("Expected a positive thread count")
    if smooth and cradle:
        raise ValueError("Choose a single source and destination lift pair")
    original = build_scene(
        g1, form="adaptive", free_start=True, relaxed=smooth, smooth=cradle
    )
    policy = read_policy(original, initial)
    if policy.stance_sensor is None:
        raise ValueError("Expected a free-start policy with drive-response feedback")
    if (smooth or cradle) and (not policy.transition or policy.residual is not None):
        raise ValueError(
            "Transfer after transition training and before fitting the residual"
        )
    xml = ET.tostring(
        scene_xml(g1, form="adaptive", relaxed=True, smooth=smooth, cradle=cradle),
        encoding="utf-8",
    )
    digest = sha256(xml).hexdigest()
    expected = SMOOTH_COURT_SHA256 if smooth else RELAXED_COURT_SHA256
    if digest != (CRADLE_COURT_SHA256 if cradle else expected):
        raise ValueError("Unexpected relaxed-lift court")
    model = mj.MjModel.from_xml_string(xml.decode())
    clearance = check_start(model, g1)
    old_center = policy.center.detach().clone()
    reference = recenter(policy, model)
    output.mkdir(parents=True, exist_ok=False)
    source = output / "court.xml"
    source.write_bytes(xml)
    if cradle:
        reference["finger_transfer"] = transfer_sensor(
            policy, old_center, original, source, threads
        )
    rmse = None if smooth else fit_stance_sensor(policy, source, threads)
    path = output / "checkpoint.json"
    data = checkpoint(policy, model)
    write_json(path, data)
    info = {
        "kind": "g1-relaxed-lift",
        "court_sha256": digest,
        "initial_sha256": policy.source_sha256,
        "checkpoint_sha256": file_sha256(path),
        "motion": data["contract"]["relaxed_lift"],
        "clearance": clearance,
        "sensor_training_rmse": rmse,
        **reference,
    }
    write_json(output / "run.json", info)
    return info


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smooth",
        action="store_true",
        help="Move a relaxed policy onto the progressive rubber material",
    )
    mode.add_argument(
        "--cradle",
        action="store_true",
        help="Transfer a progressive rubber policy to the three-finger lift",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(prepare(**vars(args)), indent=2))
