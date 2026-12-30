"""Independent native sensor replay of every accepted two-finger update."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import g1_support_sensors as sensors
import mujoco as mj
import numpy as np
from g1_pair_loss import design
from g1_pair_samples import read
from mujoco import rollout

from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.grip_history import EARLY_START, START
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Clip:
    key: list
    lag: int
    radius: float
    target: np.ndarray
    qpos: np.ndarray
    tips: np.ndarray
    regions: np.ndarray
    gaps: np.ndarray
    speed: np.ndarray
    demand: np.ndarray
    shift: np.ndarray


def weights(samples, path):
    path = Path(path)
    r = json.loads((path / "run.json").read_bytes())
    p = path / "weights.npz"
    if (
        r["kind"] != "g1-finger-pair-fit"
        or r["entries"] != len(samples.keys)
        or r["teacher"] != samples.teacher
        or r["samples"] != samples.sha
        or r["sha256"] != file_sha256(p)
    ):
        raise ValueError("Lift history does not match the samples")
    spline = design()
    with np.load(p, allow_pickle=False) as z:
        trace = z["weights"]
        if (
            trace.shape != (len(r["history"]), spline.shape[-1])
            or len(trace) < 2
            or np.any(trace[0])
            or not np.isfinite(trace).all()
            or [k["step"] for k in r["history"]] != list(range(len(trace)))
        ):
            raise ValueError("Invalid sequence of lift updates")
        waves = np.stack([spline @ w for w in trace])
        np.testing.assert_allclose(waves[-1], z["wave"], rtol=0, atol=1e-13)
    return waves, r


def replay(samples, j, waves):
    row = samples.launch[j]
    model = sensors.instrumented_profile(
        samples.source, row["dynamic"], row["shift"][0], row["shift"][1:], motion=True
    )
    origin, u = samples.controls(j, model)
    initial = np.tile(origin, (len(waves), 1))
    actions = np.tile(u, (len(waves), 1, 1))
    cut = EARLY_START + int(row["lag"])
    actions[:, cut:] += samples.gains[j] * waves
    path, meas = rollout.rollout(model, mj.MjData(model), initial, actions)
    np.testing.assert_allclose(path[0, -1], row["state"], rtol=1.0e-8, atol=5.0e-9)
    state = path[:, cut - 1 : -1]
    demand = sensors.effort_ratio(model, state, actions[:, cut:]).max(-1)
    force = sensors.patch_forces(meas[:, cut:])
    tips = force[..., sensors.TIPS]
    regions = force[..., : len(PATCHES)] @ sensors.GROUPS
    motion, gaps = sensors.tip_motion(model, meas[:, cut:])
    if np.any(gaps[tips > 1.0e-6] > 1.0e-9):
        raise ArithmeticError("Pad force across an open collision gap")
    pair = tips[:, :, 1, :2]
    dur = DT * 1000.0
    metrics = dict(
        min_pair=pair.min((1, 2)),
        max_demand=demand.max(1),
        max_digit=regions[..., :5].max((1, 2, 3)),
        weak_ms=(pair.min(2) <= THRESHOLD_N).sum(1) * dur,
        open_ms=(gaps[:, :, 1, :2].max(2) > 0.0).sum(1) * dur,
    )
    return metrics, Clip(
        samples.keys[j],
        int(row["lag"]),
        float(model.geom("ball").size[0]),
        row["target"].copy(),
        state[:, :, 1 : 1 + model.nq].copy(),
        tips,
        regions,
        gaps * 1000.0,
        np.linalg.norm(motion, axis=-1) * 1000.0,
        demand,
        row["shift"].copy(),
    )


def history(teacher, samples, folder):
    data = read(teacher, samples)
    waves, run = weights(data, folder)
    table = []
    clip = None
    longest = -1.0
    for j in range(len(data.keys)):
        metrics, cur = replay(data, j, waves)
        table.append(metrics)
        if metrics["open_ms"][0] > longest:
            clip = cur
            longest = metrics["open_ms"][0]
    if longest <= 0:
        raise ValueError("No open contact in the reference lift")
    values = {k: np.stack([z[k] for z in table]) for k in table[0]}
    rows = []
    for i, record in enumerate(run["history"]):
        force = values["min_pair"][:, i]
        weak = int((force <= THRESHOLD_N).sum())
        if weak != record["weak"]:
            raise ArithmeticError("Mismatch in native finger load count")
        demand = float(values["max_demand"][:, i].max())
        peak = float(values["max_digit"][:, i].max())
        np.testing.assert_allclose(
            [force.min(), demand, peak],
            [record["min_pair"], record["max_demand"], record["max_digit"]],
            rtol=1.0e-6,
            atol=5.0e-6,
        )
        rows.append(
            dict(
                step=i,
                entries=len(data.keys),
                weak=weak,
                separated=int((values["open_ms"][:, i] > 0.0).sum()),
                max_open_ms=float(values["open_ms"][:, i].max()),
                max_weak_ms=float(values["weak_ms"][:, i].max()),
                min_pair_n=float(force.min()),
                max_demand=demand,
                peak_digit_n=peak,
            )
        )
    return clip, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "samples", "folder"):
        parser.add_argument(key, type=Path)
    clip, rows = history(**vars(parser.parse_args()))
    print(clip.key, EARLY_START, START)
    for record in rows:
        print(record)
