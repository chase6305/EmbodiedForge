"""Relearn aim on the *new* native G1 pickups after arm handoff training.

The base deployment owns the collection. At the first pass the native
labels already contain its ONNX launch. Every subsequent pass rolls out
the new aim from its matching delayed state. Only the training shards
are used here. Reserve whole profiles for development and testing.
"""

import argparse
from pathlib import Path

import fit_g1_arm_handoff as handoff
import fit_g1_distal_policy as distal
import g1_arm_handoff as arm
import numpy as np
import torch
from g1_lift_storage import verify_samples
from g1_rise_design import STEPS

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive import HANDOFF_STEPS
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.scene import RUBBER_CAPSULES_SHA256

ROUNDS = ("aim", "refined", "robust", "entry")


def prepared(base):
    """Bind stored actions, scene and deployment before accepting any lifts."""
    teacher = Deployment(base / "deploy")
    model = teacher.model()
    train = base / "train"
    info = distal.read(train / "run.json")
    actor = read_policy(model, train).eval().requires_grad_(False)
    if (
        info["kind"] != handoff.KIND
        or info["court_sha256"] != RUBBER_CAPSULES_SHA256
        or info["court_sha256"] != teacher.manifest["court_sha256"]
        or info["checkpoint_sha256"] != teacher.manifest["checkpoint_sha256"]
        or actor.source_sha256 != info["checkpoint_sha256"]
        or actor.handoff_wave is None
        or actor.entry_wave is None
        or actor.support_window != grip.PREPARED_SUPPORT
        or not actor.calibrated_rubber
        or actor.command_margin(model) != info["command_bounds"]
    ):
        raise ValueError("Expected the newly fitted handoff and its ONNX teacher")
    verify_samples(train / "updates.npy", info["updates_sha256"])
    sequence = np.load(train / "updates.npy", allow_pickle=False)
    wave = handoff.verify_series(sequence, info)
    prior = handoff.previous_release(info)
    target = wave[STEPS : STEPS + HANDOFF_STEPS, arm.ARM]
    if prior is not None:
        target = prior + target
    np.testing.assert_array_equal(actor.handoff_wave.detach().numpy(), target)
    return teacher, model, actor


def fit(root, data, stage, *, workers=1):
    if workers < 1 or stage not in ROUNDS:
        raise ValueError("Expected an arm release stage and positive workers")
    torch.set_num_threads(1)
    step = ROUNDS.index(stage)
    base = root / "base"
    teacher, model, actor = prepared(base)
    regular, stress = data / "regular", data / "stress"
    prior = base / "train"
    for k, name in enumerate(ROUNDS[:step]):
        target = root / name
        if distal.read(target / "run.json")["round"] != k:
            raise ValueError("Unexpected order of handoff calibration")
        actor = distal.restore_aim(
            base,
            regular,
            teacher,
            model,
            actor,
            prior,
            target,
            stress_data=stress if k == 2 else None,
        )
        prior = target
    output = root / stage
    if step == 3:
        output = output / "train"
    if output.exists():
        raise ValueError("Need a separate output for every handoff stage")
    args = base, regular, output, workers, teacher, model, actor, prior
    if step < 2:
        distal.calibrate_regular(*args, step, from_deployment=step == 0)
    elif step == 2:
        distal.calibrate_mixed(*args, stress)
    else:
        distal.calibrate_entry(*args, stress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("stage", choices=ROUNDS)
    parser.add_argument("--workers", type=int, default=1)
    fit(**vars(parser.parse_args()))
