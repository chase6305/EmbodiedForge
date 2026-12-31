"""Read future propulsion loads from the pre-launch encoder history.

Only training rollouts of the frozen inverse have extra MuJoCo sensors.
The resulting regressors take 195 joint means. The six labels describe
first contact, two load transfers and the end of shared propulsion.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from g1_ball_readout import _ridge, whitening
from g1_ball_trials import unpack
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.ball_response import PRESSURE_SIGNALS
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name, region
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import BALL_RADIUS, scene_xml

MIN_RADIUS_MM = 0.27
RIDGE = 0.000027
LAST = 40
TRACE_STEPS = 52


def labels(force, gap):
    """Use the first tick of [11,40) and a few short averages to reduce noise."""
    middle, index = force.transpose(2, 0, 1)
    diff, total = middle - index, middle + index
    return np.column_stack(
        (
            gap[:, 11],
            diff[:, 13:19].mean(1),
            total[:, 14:20].mean(1),
            diff[:, 23:31].mean(1),
            diff[:, 37:40].mean(1),
            total[:, 37:40].mean(1),
        )
    )


def pressure_gaps(model, names, positions, ball, *, middle_axis=None):
    """Pre-step ball gaps in index, middle and guide-little order.

    The training-only frame sensor is at the centre of the geom. For a
    capsule the nearest point may be anywhere along the moving axis.
    """
    radius = model.geom("ball").size[0] + np.array(
        [model.geom(name).size[0] for name in names]
    )
    lines = positions - ball[..., None, :]
    if len(names) > 1:
        middle = model.geom(names[1])
        if middle.type[0] == mj.mjtGeom.mjGEOM_CAPSULE:
            if middle_axis is None or middle_axis.shape != ball.shape:
                raise ValueError(
                    "Expected the right middle axis at every pressure step"
                )
            half = middle.size[1]
            along = (lines[..., 1, :] * middle_axis).sum(-1, keepdims=True)
            lines[..., 1, :] -= middle_axis * np.clip(along, -half, half)
    return 1000 * (np.linalg.norm(lines, axis=-1) - radius)


@torch.no_grad()
def sample(source, actor, rows, *, trace=False):
    profile = unpack(rows["dynamic"][0])
    arm = profile.pop("dynamics")
    mm, *pads = rows["shift"][0]
    root = scene_xml(
        source, form="adaptive", radius=BALL_RADIUS + mm * 0.001, **profile
    )
    sensor = ET.SubElement(root, "sensor")
    groups = []
    for name in PATCHES:
        if region(name) in (0, 1):
            ET.SubElement(
                sensor,
                "contact",
                data="force",
                geom1=contact_name("right", name),
                geom2="ball",
            )
            groups.append(region(name))
    names = [contact_name("right", "index")]
    if trace:
        names.extend((contact_name("right", "middle"), contact_name("left", "little")))
    for name in names:
        ET.SubElement(sensor, "framepos", objtype="geom", objname=name)
    if trace:
        ET.SubElement(sensor, "framezaxis", objtype="geom", objname=names[1])
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    arm.apply(model)
    RubberDynamics(*(1 + np.asarray(pads))).apply(model)
    obs = torch.from_numpy(np.column_stack((rows["target"], rows["angles"])))
    state = rows["state"].copy()
    steps = TRACE_STEPS if trace else LAST
    commands = actor(obs).numpy()[:, :steps]
    path, readings = rollout.rollout(model, mj.MjData(model), state, commands)
    axis = None
    if trace:
        readings, axis = readings[..., :-3], readings[..., -3:]
    sensors = 3 * len(names)
    normal = readings[:, :, :-sensors].reshape(len(rows), steps, len(groups), 3)[..., 0]
    forces = normal @ np.eye(2)[groups]
    # Sensors observe the world before integration. Pair each sample with
    # the incoming ball centre, never the subsequent rollout state.
    ball = np.concatenate((state[:, None, 37:40], path[:, :-1, 37:40]), axis=1)
    positions = readings[:, :, -sensors:].reshape(len(rows), steps, len(names), 3)
    gap = pressure_gaps(model, names, positions, ball, middle_axis=axis)
    if trace:
        return np.concatenate((forces, gap), axis=2)
    return labels(forces, gap[..., 0])


def collect(source, actor, rows, workers, *, trace=False):
    if workers < 1:
        raise ValueError("Use at least one worker")
    data = (
        np.empty((*rows.shape, TRACE_STEPS, 5), dtype=np.float32)
        if trace
        else np.empty((*rows.shape, PRESSURE_SIGNALS))
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(rows), 128):
            batch = rows[i : i + 128]
            result = pool.map(lambda x: sample(source, actor, x, trace=trace), batch)
            data[i : i + len(batch)] = list(result)
            end = i + len(batch)
            if not i or end % 512 == 0 or end == len(rows):
                print(f"pressure samples {end}/{len(rows)}", flush=True)
    return data


def regress(rows, targets, center, split):
    """Fit a ridge model for each direction of radius change, by profile.

    The correction is attenuated near zero. The held-out profiles below
    diagnose these projections only. All rows are supplementary training
    data for the later inverse. That inverse has separate paired validation.
    """
    if (
        not 0 < split < len(rows)
        or targets.shape != (*rows.shape, PRESSURE_SIGNALS)
        or not np.isfinite(targets).all()
    ):
        raise ValueError("Invalid pressure labels or missing train/validation split")
    basis = whitening()
    origin = np.asarray(center).reshape(grip.WIDTH)
    results, weights = {}, []
    for sign, name in [(-1, "small"), (1, "large")]:
        chosen = np.flatnonzero(sign * rows["shift"][:, 0, 0] > MIN_RADIUS_MM)
        n = int((chosen < split).sum()) * rows.shape[1]
        x = rows["angles"][chosen].reshape(-1, grip.WIDTH)
        y = targets[chosen].reshape(-1, PRESSURE_SIGNALS)
        if n < 2 or len(y) - n < 2:
            raise ValueError(f"Insufficient {name}-ball pressure data")
        mu = x[:n].mean(axis=0)
        x = (x - mu) @ basis
        std = y[:n].std(axis=0)
        if not np.all(std > 0):
            raise ValueError("Pressure supervision needs nonconstant measurements")
        y = (y - y[:n].mean(axis=0)) / std
        gram = x[:n].T @ x[:n]
        coef = _ridge(gram, x[:n].T @ y[:n], n, RIDGE)
        rms = np.sqrt(np.diag(coef.T @ gram @ coef) / n)
        # Normalize each prediction with a small floor to damp noisy modes.
        projection = (basis @ coef) / (1.72 * rms + 0.145)
        weights.append(np.vstack(((origin - mu) @ projection, projection)))
        residual = y[n:] - x[n:] @ coef
        results[name] = dict(
            training=n,
            validation=len(y) - n,
            validation_rmse=(np.sqrt((residual**2).mean(0)) * std).tolist(),
        )
    bank = np.stack(weights)
    if not np.isfinite(bank).all():
        raise ValueError("Nonfinite pressure projection")
    return bank, results


def fit(
    source,
    teacher,
    supplement,
    output,
    profiles,
    training_profiles,
    workers,
    forecast_epochs=0,
):
    from g1_pad_trials import load

    from embodiedforge.basketball.policy import read_policy
    from embodiedforge.basketball.scene import build_scene
    from embodiedforge.runtime.artifacts import write_json
    from embodiedforge.runtime.hashing import file_sha256

    if not 0 < training_profiles < profiles or workers < 1 or forecast_epochs < 0:
        raise ValueError(
            "Provide workers and separate training and validation profiles"
        )
    torch.set_num_threads(1)
    run = json.loads((teacher / "run.json").read_bytes())
    actor = read_policy(build_scene(source, form="adaptive"), teacher).requires_grad_(
        False
    )
    if (
        run.get("kind") != "g1-ball-response-inverse"
        or run["court_sha256"] != file_sha256(source)
        or run.get("pulses_sha256") is not None
        or actor.lift_feedback is None
        or actor.ball_response is None
        or actor.ball_response.arm.count_nonzero()
        or actor.ball_response.pressure is not None
    ):
        raise ValueError("Use the fixed-arm inverse on the same court")
    rows, info = load(source, run, supplement)
    if profiles > len(rows):
        raise ValueError("Not enough supplementary training profiles")
    output.mkdir(exist_ok=False, parents=True)
    data = collect(source, actor, rows[:profiles], workers, trace=bool(forecast_epochs))
    if forecast_epochs:
        samples = data.reshape(-1, TRACE_STEPS, 5).astype(np.float64)
        targets = labels(samples[:, :LAST, :2], samples[:, :LAST, 2]).reshape(
            profiles, -1, PRESSURE_SIGNALS
        )
        del samples
    else:
        targets = data
    weights, report = regress(
        rows[:profiles], targets, actor.center.numpy(), training_profiles
    )
    forecast = None
    if forecast_epochs:
        from g1_pressure_forecast import fit as train_forecast

        state, forecast = train_forecast(
            actor, rows[:profiles], data, weights, training_profiles, forecast_epochs
        )
        path = output / "pressure.npz"
        np.savez(path, projection=weights, **state)
    else:
        path = output / "pressure.npy"
        np.save(path, weights, allow_pickle=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-encoder-pressure",
            teacher_sha256=actor.source_sha256,
            court_sha256=run["court_sha256"],
            lift_sha256=run["lift_sha256"],
            supplementary_sha256=info["lift_data_sha256"],
            pressure_sha256=file_sha256(path),
            profiles=profiles,
            training_profiles=training_profiles,
            ridge=RIDGE,
            min_radius_mm=MIN_RADIUS_MM,
            projections=report,
            **({"forecast": forecast} if forecast else {}),
        ),
    )
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "teacher", "supplement", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--profiles", type=int, default=6144)
    parser.add_argument("--training-profiles", type=int, default=5120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--forecast-epochs",
        type=int,
        default=0,
        help="Also predict reference force and gap histories before the arm fit",
    )
    fit(**vars(parser.parse_args()))
