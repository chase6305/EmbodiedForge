"""Re-simulate the first continuous-support APG pass from saved spline weights.

The original optimization holds the teacher release fixed. This audit ends
before that release. Only the 61 ticks from 140 up to (excluding) 201 enter
the initial training curve. Use g1_hold_replay for the 120-tick policy test.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import g1_arm_handoff as arm
import g1_support_sensors as sensors
import mujoco as mj
import numpy as np
from mujoco import rollout
from scipy.interpolate import BSpline

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256

BEGIN = 140
STOP = 201
RELEASE = 220
SPAN = slice(0, STOP - BEGIN)
KNOTS = (
    145,
    150,
    155,
    160,
    165,
    170,
    175,
    180,
    184,
    188,
    192,
    195,
    198,
    201,
    204,
    207,
    210,
    213,
    216,
)


def design():
    """Return the original right and left arm spline, in motor time."""
    knots = [BEGIN] * 4 + list(KNOTS) + [RELEASE] * 4
    t = np.arange(BEGIN, RELEASE)
    raw = BSpline(knots, np.eye(len(knots) - 4), 3)(t)[:, 1:-1]
    ramp = np.clip(np.minimum((t - BEGIN) / 7, (RELEASE - t) / 5), 0, 1)
    return raw * (ramp * ramp * (3 - 2 * ramp))[:, None]


def expand(parameters):
    basis = design()
    if (
        parameters.ndim != 2
        or parameters.shape[1] != 14 * basis.shape[1]
        or len(parameters) < 2
        or not np.isfinite(parameters).all()
        or np.any(parameters[0])
    ):
        raise ValueError("Expected a sequence of APG steps starting at zero")
    return basis @ parameters.reshape(len(parameters), -1, 14)


@dataclass(frozen=True)
class Clip:
    key: tuple[str, int, int]
    delay: int
    radius: float
    poses: np.ndarray
    tips: np.ndarray
    gap_mm: np.ndarray

    def pair(self):
        return self.tips[:, :, 1, :2]

    def supported(self):
        return (self.pair()[:, SPAN] > THRESHOLD_N).all(axis=-1)

    def index_mm(self):
        return self.gap_mm[:, SPAN, 1, 0]


def trajectory(source, teacher, waves, group):
    """Keep the reset, queued actions and readouts identical through tick 139."""
    kind, index, slots = group
    trial = arm.training_reset(kind, index)
    _, shots = arm.pickup(source, teacher, trial, slots)
    model = sensors.instrumented_profile(
        source, trial.dynamics, trial.shift[0], trial.shift[1:], motion=True
    )
    radius = float(model.geom("ball").size[0])
    for slot, shot in zip(slots, shots, strict=True):
        delay = int(trial.delay[slot])
        first = BEGIN + delay
        u = np.vstack((shot.prefix, shot.targets))
        if len(u) != RELEASE + delay:
            raise ValueError("Wrong motor queue in training history")
        controls = np.tile(u, (len(waves), 1, 1))
        controls[:, first:, 15:] += waves
        initial = np.tile(np.r_[0.0, shot.initial], (len(waves), 1))
        path, raw = rollout.rollout(model, mj.MjData(model), initial, controls)
        np.testing.assert_array_equal(path[0, -1, 1:], shot.state)
        if np.any(path[:, :first] != path[:1, :first]):
            raise ArithmeticError("APG wave changed the earlier pickup")
        readings = raw[:, first:]
        tips = sensors.patch_forces(readings)[..., sensors.TIPS]
        _, gap = sensors.tip_motion(model, readings)
        if np.any(gap[tips > 1e-6] > 1e-8):
            raise ArithmeticError("Measured force across an air gap")
        yield Clip(
            (kind, index, slot),
            delay,
            radius,
            path[:, first - 1 : -1, 1:44].copy(),
            tips,
            gap * 1000,
        )


def history(initial, folder):
    """Verify the entire history before choosing the largest initial opening."""
    folder = Path(folder)
    folder_info = json.loads((folder / "history.json").read_text())
    bundle = Path(initial) / "deploy"
    weights = folder / "weights.npz"
    if (
        file_sha256(weights) != folder_info["weights_sha256"]
        or file_sha256(bundle / "policy.onnx") != folder_info["teacher_sha256"]
    ):
        raise ValueError("Hold training history or starting policy changed")
    with np.load(weights, allow_pickle=False) as data:
        waves = expand(data["parameters"])
    training = folder_info["training"]
    if [r["step"] for r in training] != list(range(len(waves))):
        raise ValueError("Incomplete training timeline")
    rows = [dict(r, stage=1) for r in training]
    if (folder / "stages.json").is_file():
        # Only compare the additive rise splines, holding the pickup teacher
        # fixed. These later passes used different fitting populations.
        later = folder / "later.npz"
        archive = json.loads((folder / "stages.json").read_text())
        if file_sha256(later) != archive["later_sha256"]:
            raise ValueError("Later arm splines do not match the archive")
        with np.load(later, allow_pickle=False) as data:
            ends = data["waves"]
        stages = archive["stages"]
        if (
            ends.shape != (len(stages), *waves.shape[1:])
            or not np.isfinite(ends).all()
            or [r["stage"] for r in stages] != list(range(2, len(stages) + 2))
        ):
            raise ValueError("Invalid arm checkpoints")
        waves = np.concatenate((waves, ends))
        rows.extend(dict(stage=r["stage"], step=r["steps"]) for r in stages)
    teacher = Deployment(bundle)
    clips = [
        c
        for group in folder_info["cases"]
        for c in trajectory(bundle / "court.xml", teacher, waves, group)
    ]
    if not clips or len({x.key for x in clips}) != len(clips):
        raise ValueError("Missing or duplicate training shots")
    peak = np.stack([c.index_mm().max(axis=1) for c in clips])
    count = np.stack([c.supported().sum(axis=1) for c in clips])
    np.testing.assert_allclose(
        peak.max(axis=0)[: len(training)],
        [r["max_gap"] for r in training],
        rtol=0,
        atol=2e-8,
    )
    np.testing.assert_array_equal(
        count.mean(axis=0)[: len(training)], [r["mean_roll"] for r in training]
    )
    focus = clips[int(peak[:, 0].argmax())]
    report = []
    for j, row in enumerate(rows):
        report.append(
            dict(
                stage=row["stage"],
                step=row["step"],
                scale=row.get("scale"),
                max_gap_mm=float(peak[:, j].max()),
                mean_pair_ms=float(count[:, j].mean() * DT * 1000),
                weak=int((count[:, j] != STOP - BEGIN).sum()),
                shots=len(clips),
                selected_index_mm=float(focus.index_mm()[j].max()),
                selected_pair_ms=float(focus.supported()[j].sum() * DT * 1000),
            )
        )
    return focus, report
