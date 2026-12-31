"""Native lift experiments on measured G1 training profiles.

Each record can be recovered from its reset ID, slot and the previous ONNX
controller. Store the readings and the launch state for a strict replay check.
Only the first 45 readings determine the strength of the extra arm targets.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from g1_ball_trials import delayed_lift, unpack
from g1_contact_trials import trial_model
from g1_guide_samples import verify
from g1_substep_trials import LAUNCH_FORMAT

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import read_policy
from embodiedforge.runtime.hashing import file_sha256


def gain(q, center, sense):
    """Encoder estimator shared with HandLoadFeedback.lift_gains."""
    x, y, _, _, delay = sense[0] + (q[: grip.WRIST.width] - center) * 1000.0 @ sense[1:]
    return (
        np.clip((-x - 1.05) / 0.62, 0.0, 1.0)
        * np.clip((y + 0.234) / 0.47, 0.0, 1.0)
        * np.clip((delay - 6.86) / 1.47, 0.0, 1.0)
    )


@dataclass(frozen=True)
class Samples:
    source: Path
    actor: Deployment
    keys: list
    launch: np.ndarray
    six: np.ndarray
    gains: np.ndarray
    baseline: np.ndarray
    sha: str
    teacher: str

    def model(self, index):
        row = self.launch[index]
        return trial_model(self.source, unpack(row["dynamic"]), row["shift"])

    def controls(self, index, model):
        row = self.launch[index]
        state, base = _initial(model, row["offset"][None])
        q = row["angles"]
        lag = int(row["lag"])
        lift = self.actor.early_action(q[: grip.LIFT.width])[None, :, 12:]
        wrist = self.actor.wrist_action(q[: grip.WRIST.width])[None, :, 12:]
        support = self.actor.support_action(q[: self.actor.support_window.width])[
            None, :, 12:
        ]
        commands = delayed_lift(
            base, np.array([lag]), lift, support=support, wrist=wrist
        )
        return state[0], commands[0, : grip.START + lag]


def read(teacher, folder):
    teacher, folder = Path(teacher), Path(folder)
    note = json.loads((folder / "samples.json").read_bytes())
    path = folder / "lift.npz"
    source = teacher / "deploy/court.xml"
    if (
        note["kind"] != "g1-finger-pair-samples"
        or note["split"] != "train"
        or note["sha256"] != file_sha256(path)
        or note["teacher"] != file_sha256(teacher / "train/checkpoint.json")
        or note["court"] != file_sha256(source)
    ):
        raise ValueError("Mismatched lift calibration inputs")
    actor = Deployment(source.parent)
    if note["policy"] != actor.manifest["policy_sha256"]:
        raise ValueError("Incompatible pickup controller")
    with np.load(path, allow_pickle=False) as z:
        rows, six, center, sense = (z[k] for k in ("launch", "six", "center", "sense"))
    keys = note["cases"]
    n = len(keys)
    if (
        n == 0
        or n != note["entries"]
        or len(set(map(tuple, keys))) != n
        or rows.shape != (n,)
        or rows.dtype != LAUNCH_FORMAT
        or six.shape != (n,)
        or center.shape != (grip.WRIST.width,)
        or sense.shape != (grip.WRIST.width + 1, 5)
        or not all(np.isfinite(x).all() for x in (six, center, sense))
        or np.any(six < 0)
        or not all(np.isfinite(rows[k]).all() for k in rows.dtype.names)
    ):
        raise ValueError("Invalid lift sample archive")
    for key, row in zip(keys, rows, strict=True):
        verify(key, row)
    gains = np.array([gain(q, center, sense) for q in rows["angles"]])
    if not np.all(gains > 0.0):
        raise ValueError("Inactive middle finger calibration sample")
    net = read_policy(actor.model(), teacher / "train")
    if net.palm_feedback is None or net.palm_feedback.load is not None:
        raise ValueError("Expected the previous palm controller")
    baseline = net.palm_feedback.lift_wave().detach().numpy()
    return Samples(
        source, actor, keys, rows, six, gains, baseline, note["sha256"], note["teacher"]
    )
