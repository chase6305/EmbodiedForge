"""Replay native palm updates against independent MuJoCo contact sensors."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import g1_palm_geometry as geometry
import g1_shell_loss as casing
import g1_support_sensors as sensors
import mujoco as mj
import numpy as np
import torch
from g1_palm_inputs import (
    PROFILES,
    SAMPLE,
    SLIDING,
    SPAN,
    WRIST,
    Pickup,
    Teacher,
    design,
    lift_cue,
)
from g1_rise_cases import centered
from mujoco import rollout

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Clip:
    poses: np.ndarray
    loads: np.ndarray
    speed: np.ndarray
    distances: np.ndarray
    guards: np.ndarray
    demand: np.ndarray


def verified(initial, folder):
    report = json.loads((folder / "run.json").read_bytes())
    for path, key in [
        (initial / "deploy/court.xml", "court_sha256"),
        (initial / "deploy/policy.onnx", "policy_sha256"),
        (initial / "train/checkpoint.json", "checkpoint_sha256"),
        (folder / "weights.npz", "weights_sha256"),
    ]:
        if file_sha256(path) != report[key]:
            raise ValueError(f"Modified palm training input {path}")
    rows = report["history"]
    with np.load(folder / "weights.npz", allow_pickle=False) as f:
        z = f["parameters"]
        lift = lift_cue(f["lift"])
    basis = design()
    if (
        report["kind"] != "g1-palm-pickup"
        or report["profiles"] != list(PROFILES)
        or len(report["gains"]) != len(PROFILES)
        or not np.all(np.isfinite(report["gains"]))
        or not all(0 <= g <= 1 for g in report["gains"])
        or report["release_evaluated"] is not False
        or len(rows) < 2
        or [r["step"] for r in rows] != list(range(len(rows)))
        or any(row["stage"] != int(i > 8) for i, row in enumerate(rows))
        or z.shape != (len(rows), basis.shape[-1])
        or not np.isfinite(z).all()
        or np.any(z[0])
    ):
        raise ValueError("Incomplete palm optimization history")
    return report, lift, np.stack([basis @ w for w in z])


def sensor_replay(teacher, profile, waves, expected_gain):
    trial = centered(profile)
    scene = teacher.bundle / "court.xml"
    model = sensors.instrumented_profile(
        scene, trial.dynamics, trial.shift[0], trial.shift[1:], motion=True, arms=True
    )
    shot = Pickup(teacher, profile)
    np.testing.assert_allclose(shot.gain, expected_gain, atol=1e-11, rtol=0)
    commands = []
    reference = []
    for w in waves:
        trace, _, u = shot.rollout(w)
        commands.append(np.vstack((shot.prefix, u)))
        reference.append(trace.states[:-1, : model.nq])
    u = np.stack(commands)
    start = len(shot.prefix)
    path, raw = rollout.rollout(model, mj.MjData(model), np.r_[0.0, shot.initial], u)
    states = path[:, start - 1 : -1]
    sensors_now = raw[:, start:]
    poses = states[:, :, 1 : 1 + model.nq]
    np.testing.assert_allclose(poses, reference, atol=4e-9, rtol=1e-10)
    loads = sensors.patch_forces(sensors_now)[..., sensors.TIPS]
    speed = np.linalg.norm(sensors.tip_velocity(model, sensors_now), axis=-1) * 1e3
    demand = sensors.effort_ratio(
        model, states[:, :SPAN], u[:, start : start + SPAN]
    ).max(axis=2)
    guards = sensors.housing_gap_mm(model, states, sensors_now).min(axis=2)
    shell = casing.replay(model, states, sensors_now, teacher.housings)
    # The first training reset has a nominal ball and no actuator delay.
    # Collect its whole trajectory for the movie. Other resets only need
    # the 11 geometric samples used by the objective.
    samples = np.arange(WRIST.start, SPAN) if profile == 0 else SAMPLE
    x = poses[:, samples].reshape(-1, model.nq)
    gap = geometry.observe(teacher.palms, model, x, np.empty((*x.shape, 0)))[0]
    gap = gap.reshape(len(poses), len(samples), 2, 2) * 1000
    clip = None
    if profile == 0:
        clip = Clip(
            poses[:, WRIST].copy(),
            loads[:, WRIST],
            speed[:, WRIST],
            gap,
            guards[:, WRIST],
            demand[:, WRIST],
        )
        gap = gap[:, SAMPLE - WRIST.start]
    span = loads.min((2, 3))
    sustained = (
        np.lib.stride_tricks.sliding_window_view(span, 75, axis=1).min(-1).max(1)
    )
    speed = speed[:, SLIDING]
    mask = loads[:, SLIDING] > THRESHOLD_N
    metrics = dict(
        mean_gap=gap.mean((1, 2, 3)),
        mean_palm=gap[..., 0].mean((1, 2)),
        mean_thumb=gap[..., 1].mean((1, 2)),
        max_gap=gap.max((1, 2, 3)),
        min_gap=gap.min((1, 2, 3)),
        mean_slide=speed.mean((1, 2, 3)),
        max_slide=speed.max((1, 2, 3)),
        min_pair=loads[:, SPAN:, 1, :2].min((1, 2)),
        min_force=sustained,
        min_guard=guards.min(1),
        min_mesh=shell,
        max_demand=demand.max(1),
        loaded=mask.sum((1, 2, 3)),
        speed_sum=np.where(mask, speed, 0.0).sum((1, 2, 3)),
    )
    return clip, metrics


def history(initial, folder, *, g1=None):
    torch.set_num_threads(1)
    initial, folder = Path(initial), Path(folder)
    report, lift, waves = verified(initial, folder)
    teacher = Teacher.open(initial, lift, g1=g1)
    clip = None
    groups = []
    for index, gain in zip(PROFILES, report["gains"], strict=True):
        current, stats = sensor_replay(teacher, index, waves, gain)
        if index == 0:
            clip = current
        groups.append(stats)
    combined = {k: np.stack([row[k] for row in groups]) for k in groups[0]}
    rows = report["history"]
    for name, array in combined.items():
        if name in ("loaded", "speed_sum"):
            continue
        reduce = {"min": np.min, "mean": np.mean, "max": np.max}[name.split("_")[0]]
        np.testing.assert_allclose(
            reduce(array, axis=0),
            [r[name] for r in rows],
            atol=5e-7,
            rtol=1e-8,
            err_msg=name,
        )
    total = combined["loaded"].sum(axis=0)
    if not np.all(total > 0):
        raise ValueError("No supported fingertips for the pickup film")
    for i, row in enumerate(rows):
        row.update(
            loaded_samples=int(total[i]),
            loaded_slide_mm_s=float(combined["speed_sum"][:, i].sum() / total[i]),
        )
    return clip, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--g1", type=Path)
    _, report = history(**vars(parser.parse_args()))
    for row in report["history"]:
        print(
            row["step"],
            row["mean_palm"],
            row["mean_thumb"],
            row["loaded_slide_mm_s"],
            row["loaded_samples"],
        )
