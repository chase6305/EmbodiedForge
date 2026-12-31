"""Frozen motor-time inputs for a controlled G1 guide-hand experiment.

The incoming full state is the native state just before control 220. During
fitting the right arm, target and pickup are held fixed, even on a missed
shot. This isolates the left-hand reload from a second change in aim.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from evaluate_g1_hold import draw
from g1_ball_trials import SHOTS, unpack
from g1_contact_trials import trial_model
from g1_substep_trials import LAUNCH_FORMAT

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.palm_feedback import STOP
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Samples:
    source: Path
    keys: list
    origin: np.ndarray
    commands: np.ndarray
    pair: np.ndarray
    sha: str
    teacher: str

    def model(self, index):
        row = self.origin[index]
        return trial_model(self.source, unpack(row["dynamic"]), row["shift"])

    def bounds(self):
        actor = Deployment(self.source.parent)
        model = actor.model()
        controller = read_policy(model, self.source.parents[1] / "train")
        with torch.no_grad():
            lo, hi = controller.command_bounds()
        tick = slice(0, STOP - grip.START)
        return lo[tick].numpy() - model.jnt_range[1:30, 0], model.jnt_range[
            1:30, 1
        ] - hi[tick].numpy()


def verify(key, row):
    kind, profile, slot = key
    if type(slot) is not int or not 0 <= slot < SHOTS:
        raise ValueError("Unknown encoder slot")
    reset = draw(kind, profile, "train")
    expected = dict(
        dynamic=reset.dynamics,
        offset=reset.positions[slot],
        target=reset.targets[slot],
        lag=reset.delay[slot],
        shift=reset.shift,
    )
    for k, v in expected.items():
        if not np.array_equal(row[k], v):
            raise ValueError(f"Guide reset mismatch at {key} in {k}")
    if abs(row["state"][0] - (grip.START + row["lag"]) * DT) > 1.0e-11:
        raise ValueError("Wrong motor queue at launch")


def read(teacher, folder):
    teacher = Path(teacher)
    folder = Path(folder)
    note = json.loads((folder / "samples.json").read_bytes())
    path = folder / "launch.npz"
    source = teacher / "deploy/court.xml"
    if (
        note["kind"] != "g1-guide-withdrawal-samples"
        or note["split"] != "train"
        or note["sha256"] != file_sha256(path)
        or note["teacher"] != file_sha256(teacher / "train/checkpoint.json")
        or note["court"] != file_sha256(source)
    ):
        raise ValueError("Mismatched guide calibration inputs")
    with np.load(path, allow_pickle=False) as z:
        rows, commands, pair = (z[k] for k in ("origin", "commands", "pair"))
    keys = note["cases"]
    n = len(keys)
    if (
        n == 0
        or n != note["entries"]
        or len(set(map(tuple, keys))) != n
        or rows.shape != (n,)
        or rows.dtype != np.dtype(LAUNCH_FORMAT)
        or commands.shape != (n, CUP_END - grip.START, 29)
        or pair.shape != (n,)
        or not np.isfinite(commands).all()
        or not np.isfinite(pair).all()
        or np.any(pair < 0)
        or not all(np.isfinite(rows[k]).all() for k in rows.dtype.names)
    ):
        raise ValueError("Invalid guide sample archive")
    for key, row in zip(keys, rows, strict=True):
        verify(key, row)
    return Samples(source, keys, rows, commands, pair, note["sha256"], note["teacher"])
