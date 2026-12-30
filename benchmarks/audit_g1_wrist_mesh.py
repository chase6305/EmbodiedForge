"""Audit the two wrist meshes on recorded poses or replayed training slots.

The training check starts with the first queued pickup update and ends
before the first shooting command. The arena check uses every recorded pose.
The four housing guards and the physical outer mesh are measured separately.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import g1_wrist_mesh as shell
import mujoco as mj
import numpy as np
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import WINDOW, load_prepared
from g1_support_sensors import housing_gap_mm, patch_forces

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import (
    HOUSING,
    PATCHES,
    contact_name,
    nearest_cap,
)
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def physical(model, lag, path, raw, factor, meshes, *, check=False):
    step = np.arange(WINDOW.start * factor, grip.START * factor) + lag[:, None] * factor
    row = np.arange(len(lag))[:, None]
    states, sensor = path[row, step - 1], raw[row, step]
    radius = float(model.geom("ball").size[0])
    centers = shell.from_sensors(model, states, sensor)
    if check:
        ref = shell.from_poses(model, states[..., 1 : 1 + model.nq])
        np.testing.assert_allclose(centers, ref, atol=2e-13, rtol=0)
    capsule = housing_gap_mm(model, states, sensor).reshape(*step.shape, 2, -1)
    forces = patch_forces(sensor)[..., len(PATCHES) :]
    return shell.statistics(
        meshes,
        centers,
        radius,
        capsule.min(-1),
        forces.max(-1),
        step * (1000 * DT / factor),
    )


def arena(root, view, meshes):
    record = load_recording(root / "arena")
    if not (
        record.middle_capsule
        and record.run["court"] == "arena"
        and record.run["court_sha256"] == file_sha256(root / "deploy/court.xml")
        and record.run["policy_sha256"] == file_sha256(root / "deploy/policy.onnx")
    ):
        raise ValueError("A matching middle capsule arena recording is required")
    model = mj.MjModel.from_xml_path(str(root / "deploy/court.xml"))
    data = mj.MjData(model)
    poses = record.states[..., : model.nq]
    centers = shell.from_poses(view, poses)
    shape = centers.shape[:-1]
    ball = model.geom("ball").id
    radius = float(model.geom_size[ball, 0])
    guards = {
        model.geom(contact_name(s, k)).id: i
        for i, s in enumerate(SIDES)
        for k in HOUSING
    }
    gap = np.full(shape, np.inf)
    loads = np.zeros(shape)
    wrench = np.empty(6)
    if record.commands.shape[:2] != poses[:, :-1].shape[:2]:
        raise ValueError("Expected one terminal pose per shot")
    for i, t in np.ndindex(record.commands.shape[:2]):
        data.time = t * DT
        data.qpos[:] = poses[i, t]
        data.qvel[:] = record.states[i, t, model.nq : model.nq + model.nv]
        data.ctrl[:] = record.commands[i, t]
        mj.mj_forward(model, data)
        point = data.geom_xpos[ball]
        for geom, j in guards.items():
            delta = point - nearest_cap(model, data, geom, point)
            distance = 1000 * (
                np.linalg.norm(delta) - model.geom_size[geom, 0] - radius
            )
            gap[i, t, j] = min(gap[i, t, j], distance)
        for k, ct in enumerate(data.contact):
            if ball in ct.geom and ct.efc_address >= 0:
                other = int(ct.geom.sum() - ball)
                if other in guards:
                    mj.mj_contactForce(model, data, k, wrench)
                    j = guards[other]
                    loads[i, t, j] = max(loads[i, t, j], wrench[0])
    clock = np.broadcast_to(
        (DT * 1000) * np.arange(shape[1] - 1), record.commands.shape[:2]
    )
    rows = shell.statistics(
        meshes, centers[:, :-1], radius, gap[:, :-1], loads[:, :-1], clock
    )
    return rows, dict(
        population="arena",
        court_sha256=record.run["court_sha256"],
        policy_sha256=record.run["policy_sha256"],
        recording_sha256=file_sha256(root / "arena/run.json"),
        control_steps=clock.shape[1],
    )


def prepared(root, trials, updates, selection, meshes, workers):
    source = root / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(root, meta)
    (base, fitted), config = load_prepared(updates, source, meta["lift_sha256"])
    if (
        config["pairs_sha256"] != meta["pairs_sha256"]
        or config["teacher_policy_sha256"] != teacher["policy_sha256"]
    ):
        raise ValueError("A matching teacher and set of training pairs are required")
    groups = json.loads(selection.read_bytes())
    if not groups or not isinstance(groups, list):
        raise ValueError("Expected nonempty selection")

    def measure(item):
        i, case = item
        trial = cases.training_trial(rows, case)
        factor = case["substeps"]
        runs = cases.replay_prepared(
            source, trial, case["slots"], [base, fitted], factor=factor
        )
        next(runs)
        m, lag, _, path, sensors = next(runs)
        return physical(m, lag, path, sensors, factor, meshes, check=i == 0)

    batches = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, data in enumerate(pool.map(measure, enumerate(groups)), 1):
            batches.append(data)
            if k % 64 == 0 or k == len(groups):
                print("Wrist meshes", k, len(groups), flush=True)
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        cases.teacher_info(root, meta) != teacher
        or load_prepared(updates, source, meta["lift_sha256"])[1] != config
    ):
        raise ValueError("Changed support run during mesh replay")
    return np.concatenate(batches), dict(
        population="selection",
        cases=groups,
        development=True,
        aligned_start=WINDOW.start,
        aligned_stop=grip.START,
        court_sha256=config["court_sha256"],
        teacher_policy_sha256=teacher["policy_sha256"],
        pairs_sha256=config["pairs_sha256"],
        selection_sha256=file_sha256(selection),
        update_sha256=file_sha256(updates / "run.json"),
    )


def audit(
    root, output, *, g1=None, trials=None, updates=None, selection=None, workers=1
):
    files = [root / "deploy/court.xml", root / "deploy/policy.onnx"]
    if any(x is not None for x in (trials, updates, selection)):
        if any(x is None for x in (trials, updates, selection)) or workers < 1:
            raise ValueError(
                "Provide trials, updates, selection and a positive number of workers"
            )
        files.extend([trials / "run.json", updates / "run.json", selection])
    else:
        files.append(root / "arena/run.json")
    hashes = list(map(file_sha256, files))
    view = visual_model(
        g1, 80, 60, form="adaptive", inscribed=True, middle_capsule=True
    )
    meshes = [shell.Wrist(view, s) for s in SIDES]
    if selection:
        scores, info = prepared(root, trials, updates, selection, meshes, workers)
    else:
        scores, info = arena(root, view, meshes)
    overview = shell.summarize(scores)
    if hashes != list(map(file_sha256, files)):
        raise ValueError("Wrist mesh inputs changed during replay")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-wrist-mesh",
            dt=DT,
            mujoco=mj.__version__,
            sides=SIDES,
            metrics_sha256=write_array(output / "metrics.npy", scores),
            summary=overview,
            **info,
        ),
    )
    print(overview, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output"):
        parser.add_argument(key, type=Path)
    for key in ("g1", "trials", "updates", "selection"):
        parser.add_argument("--" + key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    audit(**vars(parser.parse_args()))
