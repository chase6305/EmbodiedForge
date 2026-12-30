"""Independent native replay of every saved guide-arm update.

All samples contribute to the return counts. The film follows the largest
initial return, chosen before looking at any trained motion.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import g1_support_sensors as sensors
import mujoco as mj
import numpy as np
from g1_guide_exit_loss import design
from g1_guide_samples import read
from g1_wrist_mesh import from_sensors
from mujoco import rollout

from embodiedforge.basketball.finger_loads import guide_signals
from embodiedforge.basketball.grip_history import START
from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS, contact_name
from embodiedforge.basketball.palm_feedback import STOP
from embodiedforge.runtime.hashing import file_sha256


@dataclass(frozen=True)
class Clip:
    key: list
    delay: int
    radius: float
    target: np.ndarray
    poses: np.ndarray
    left: np.ndarray
    right: np.ndarray
    little: np.ndarray
    gap: np.ndarray
    demand: np.ndarray


def weights(samples, path):
    path = Path(path)
    r = json.loads((path / "run.json").read_bytes())
    p = path / "weights.npz"
    if (
        r["kind"] != "g1-guide-withdrawal-fit"
        or r["entries"] != len(samples.keys)
        or r["teacher"] != samples.teacher
        or r["samples"] != samples.sha
        or r["sha256"] != file_sha256(p)
    ):
        raise ValueError("Guide history does not match the samples")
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
            raise ValueError("Invalid sequence of guide updates")
        waves = np.stack([spline @ w for w in trace])
        np.testing.assert_allclose(waves[-1], z["wave"], rtol=0, atol=1e-13)
    return waves, r


def replay(samples, j, waves):
    row = samples.origin[j]
    model = sensors.instrumented_profile(
        samples.source, row["dynamic"], row["shift"][0], row["shift"][1:]
    )
    n = len(waves)
    initial = np.tile(row["state"], (n, 1))
    actions = np.tile(samples.commands[j], (n, 1, 1))
    actions[:, : STOP - START] += waves
    path, meas = rollout.rollout(model, mj.MjData(model), initial, actions)
    state = np.concatenate((initial[:, None], path[:, :-1]), axis=1)
    forces = sensors.patch_forces(meas)
    groups = forces[..., : len(PATCHES)] @ sensors.GROUPS
    left = groups[:, :, 0]
    guide = left.sum(-1)
    metrics = guide_signals(
        guide,
        left[..., REGIONS.index("ring")],
        left[..., REGIONS.index("little")],
        include_peak=True,
    )
    pair = forces[:, :40, 1, sensors.TIPS[:2]]
    np.testing.assert_allclose(pair[0].min(), samples.pair[j], rtol=1.0e-6, atol=5.0e-6)
    metrics["pair_n"] = pair.min((1, 2))
    metrics["late_n"] = guide[:, 31:57].max(1)
    demand = sensors.effort_ratio(model, state, actions).max(-1)
    metrics["demand"] = demand[:, : STOP - START].max(-1)
    centers = from_sensors(model, state, meas)[:, :, 0]
    tip = model.geom(contact_name("left", "little"))
    radius = float(model.geom("ball").size[0])
    gap = (np.linalg.norm(centers - tip.pos, axis=-1) - tip.size[0] - radius) * 1000.0
    little = forces[:, :, 0, list(PATCHES).index("little")]
    if np.any(gap[little > 1.0e-6] > 1.0e-6):
        raise ArithmeticError("Loaded little fingertip with a positive collider gap")
    return metrics, Clip(
        samples.keys[j],
        int(row["lag"]),
        radius,
        row["target"].copy(),
        state[:, :, 1 : 1 + model.nq].copy(),
        guide,
        groups[:, :, 1],
        little,
        gap,
        demand,
    )


def history(teacher, samples, folder):
    data = read(teacher, samples)
    waves, run = weights(data, folder)
    peak = 0.0
    clip = None
    table = []
    for j in range(len(data.keys)):
        r, row = replay(data, j, waves)
        table.append(r)
        high = float(r["guide_return_peak_n"][0])
        if high > peak:
            peak = high
            clip = row
    if clip is None:
        raise ValueError("No guide recontact in the baseline")
    values = {key: np.stack([z[key] for z in table]) for key in table[0]}
    rows = []
    for i, record in enumerate(run["history"]):
        late = values["late_n"][:, i]
        hits = int((late > 1.0e-6).sum())
        if hits != record["hits"]:
            raise ArithmeticError("Native late load count changed")
        np.testing.assert_allclose(
            [late.max(), values["pair_n"][:, i].min(), values["demand"][:, i].max()],
            [record["max_guide"], record["min_pair"], record["max_demand"]],
            rtol=1.0e-6,
            atol=5.0e-6,
        )
        rows.append(
            dict(
                step=i,
                returns=int((values["guide_recontacts"][:, i] > 0).sum()),
                peak_n=float(values["guide_return_peak_n"][:, i].max()),
                max_demand=float(values["demand"][:, i].max()),
                min_pair_n=float(values["pair_n"][:, i].min()),
                entries=len(data.keys),
            )
        )
    return clip, rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "samples", "folder"):
        parser.add_argument(key, type=Path)
    clip, rows = history(**vars(parser.parse_args()))
    print(clip.key, clip.delay, clip.radius)
    for r in rows:
        print(r)
