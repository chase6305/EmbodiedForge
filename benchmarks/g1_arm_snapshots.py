"""Rebuild arm training snapshots and measure the true delayed launch.

The support pulse changes the motion *before* the last encoder readout.
Each saved arm action must therefore be run from reset with its own
three exported graphs. The goal and the disturbance batch stay fixed.
"""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import fit_g1_arm_handoff as fit
import numpy as np
import torch
from audit_g1_distal_policy import SHOTS, challenge, samples, trial_profile

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment, export
from embodiedforge.basketball.policy import checkpoint
from embodiedforge.runtime.artifacts import write_json


def labels(report=None):
    yield "source", 0
    balanced = report is not None and fit.previous_release(report) is not None
    for name, _, steps in fit.balance.STAGES if balanced else fit.STAGES:
        for k in range(1, steps + 1):
            yield "arm_" + name, k


@torch.no_grad()
def controllers(initial, base, teacher):
    """The last arm step is exactly the teacher for every subsequent stage."""
    if initial is None:
        raise ValueError("Arm updates need the original entry checkpoint")
    sequence = fit.verify(initial, base / "train")
    info = json.loads((base / "train/run.json").read_bytes())
    balanced = fit.previous_release(info) is not None
    original, model, start = fit.parent(initial, rebalance=balanced)
    yield original
    basis = fit.balance.design() if balanced else fit.arm.design()
    court = initial / "deploy/court.xml"
    for params in sequence[1:-1]:
        actor = deepcopy(start)
        fit.arm.fold(actor, basis @ params, rebalance=balanced)
        with TemporaryDirectory(prefix="ef-g1-step-") as tmp:
            folder = Path(tmp)
            train = folder / "train"
            train.mkdir()
            write_json(train / "checkpoint.json", checkpoint(actor, model))
            export(train, folder / "deploy", court)
            snapshot = Deployment(folder / "deploy")
            if snapshot.manifest["court_sha256"] != original.manifest["court_sha256"]:
                raise ValueError("Hand geometry changed while replaying the transfer")
            yield snapshot
    yield teacher


def launch(court, controller, case, reference):
    """Draw all noise slots again, compare only the fixed inputs and early codes."""
    stress = case.get("stress", False)
    generator = challenge if stress else samples
    profile, slot = divmod(case["index"], SHOTS)
    batch = generator.collect(
        court, controller, trial_profile(case["shard"], profile, stress=stress)
    )
    row = batch["launch"][slot]
    for key in ("target", "dynamic", "shift", "lag", "offset"):
        np.testing.assert_array_equal(row[key], reference[key])
    np.testing.assert_array_equal(
        row["angles"][: grip.EARLY_WIDTH], reference["angles"][: grip.EARLY_WIDTH]
    )
    return row


def verify_prefix(commands, delay, count):
    """Before the fitted support tail, all stages issue identical targets."""
    start = fit.arm.BEGIN + 1
    if count < 2 or count >= len(commands):
        raise ValueError("Expected both arm and aim snapshots")
    for j, lag in enumerate((0, delay)):
        early = commands[:, j, : start + lag]
        np.testing.assert_array_equal(early, np.broadcast_to(early[0], early.shape))
        legs = commands[:, j, : grip.START + lag, :15]
        np.testing.assert_array_equal(legs, np.broadcast_to(legs[0], legs.shape))
        changed = commands[:count, j, start + lag : grip.START + lag, 15:]
        if not np.any(changed[-1] != changed[0]):
            raise ValueError("Missing pre-release arm correction")
