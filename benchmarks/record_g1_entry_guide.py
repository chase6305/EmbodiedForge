"""Re-simulate the same lifted ball through each accepted G1 guide update.

Read two training lifts with the original encoder history, pad offsets, lag and
native state. Compare both ONNX endpoints, the isolated right-arm proposal
and all accepted guide pulses. No trajectory interpolation or ball attachment.
Forces and poses refer to the same pre-integration sample.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from g1_ball_trials import load_trials
from g1_entry_cases import LAUNCH_FORMAT
from g1_entry_guide import SCHEDULE, fold
from g1_foot_load import instrumented_profile
from g1_lift_storage import check_readings, verify_samples
from g1_pad_trials import load as load_extra
from g1_substep_corners import EPS_N, GROUPS, measure
from g1_support_sensors import patch_forces
from mujoco import rollout
from render_g1_entry import verify, verify_proposal

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.scene import DT, SOLES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

EXAMPLES = (14331, 11708)


def contacts(loads):
    """Half-open intervals of left hand load on the physical motor clock."""
    mask = np.asarray(loads) > EPS_N
    if mask.ndim != 1 or not mask.any() or not np.isfinite(loads).all():
        raise ValueError("Missing guide handoff")
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def read_lift(key, pairs, extra, split):
    label = key["group"]
    i, j = key["profile"], key["slot"]
    supplement = label == "supplement"
    data = extra if supplement else pairs
    if (
        not key["training"]
        or label not in ("varied", "nominal", "supplement")
        or not 0 <= i < (len(data) if supplement else split)
        or not 0 <= j < data.shape[1]
    ):
        raise ValueError("Expected a training lift")
    launch = np.zeros(1, dtype=LAUNCH_FORMAT)
    for name in ("target", "offset", "dynamic", "lag"):
        launch[name] = data[i, j][name]
    for name in ("angles", "state"):
        source = "nominal_" + name if label == "nominal" else name
        launch[name] = data[i, j][source]
    if label != "nominal":
        launch["shift"] = data[i, j]["shift"]
    check_readings(launch[None])
    return launch


def stages(teacher, policy, student, waves, tables):
    """Keep every right-arm command constant through all left-arm updates."""
    yield "before", 0, teacher
    proposal = deepcopy(policy)
    proposal.install_entry_wave(waves[-1, :, 22:])

    def predict(net):
        return lambda x: net(torch.from_numpy(x)[None]).float().numpy()[0]

    yield "right", 0, predict(proposal)
    for (name, _, _), table in zip(SCHEDULE, tables, strict=True):
        for k, weights in enumerate(table[1:], 1):
            current = deepcopy(proposal)
            fold(current, weights)
            yield name, k, predict(current)
    yield "after", 0, student


def native(model, launch, control):
    """Roll out one 84-tick command window with the original incoming state."""
    trajectory, sensors = rollout.rollout(
        model, mj.MjData(model), launch["state"], control[None]
    )
    states = np.concatenate((launch["state"], trajectory[0, :-1]), axis=0)
    patches = patch_forces(sensors[0, :, 6 * len(SOLES) :])[:, 0, : len(PATCHES)]
    regions = patches @ GROUPS
    intervals = contacts(regions.sum(-1))
    _, metrics = measure(model, launch, control[None], 1)
    if len(intervals) - 1 != metrics["guide_recontacts"][0]:
        raise ValueError("Different guide recontact count")
    peaks = [float(regions[a:b].sum(1).max()) for a, b in intervals[1:]]
    return (
        states[:, 1:],
        regions,
        dict(
            contacts=intervals,
            peak_return_n=max(peaks, default=0.0),
            error_mm=float(metrics["error_mm"][0]),
            demand=float(metrics["max_demand"][0]),
            min_pair_n=float(metrics["min_pair_n"][0]),
            min_sole_n=float(metrics["min_sole_n"][0]),
            guard_n=float(metrics["guard_n"][0]),
        ),
    )


def compare(data, expected):
    if expected["guide_recontacts"] != len(data["contacts"]) - 1:
        raise ValueError("Different training recontact label")
    for field in ("error_mm", "min_pair_n", "guard_n", "min_sole_n", "max_demand"):
        got = data["demand" if field == "max_demand" else field]
        if not np.isclose(got, expected[field], rtol=0, atol=2e-9):
            raise ValueError(f"Different release reading for {field}")


@torch.no_grad()
def capture(
    source, launch, teacher, policy, student, waves, tables, baseline, measurements
):
    radius, *pads = launch["shift"][0]
    model = instrumented_profile(source, launch["dynamic"][0], radius, np.asarray(pads))
    observation = np.r_[launch["target"][0], launch["angles"][0]]
    records = []
    paths = []
    forces = []
    controls = []
    ends = [1, *list(1 + np.cumsum([len(t) - 1 for t in tables]))]
    for name, step, predict in stages(teacher, policy, student, waves, tables):
        control = predict(observation)
        if (
            control.shape != (len(waves[-1]), model.nu)
            or not np.isfinite(control).all()
        ):
            raise ValueError("Invalid launch commands")
        if len(records) > 1 and name != "after":
            fixed = np.r_[0:15, 22:29]
            np.testing.assert_array_equal(control[:, fixed], controls[1][:, fixed])
        states, loads, row = native(model, launch, control)
        if not records:
            compare(row, baseline)
        for index, stop in enumerate(ends):
            if len(records) == stop:
                compare(row, measurements[index])
        paths.append(states)
        controls.append(control)
        forces.append(loads)
        records.append(dict(stage=name, update=step, **row))
    if not np.isfinite(paths).all() or not np.isfinite(forces).all():
        raise ValueError("Nonfinite recorded guide release")
    np.testing.assert_array_equal(
        np.stack(paths)[:, 0], np.tile(launch["state"][:, 1:], (len(paths), 1))
    )
    deviation = float(np.abs(controls[-2] - controls[-1]).max())
    if deviation > 2e-5 or records[-1]["contacts"] != records[-2]["contacts"]:
        raise ValueError("ONNX output changed this guide handoff")
    trace = dict(
        states=np.stack(paths),
        regions=np.stack(forces),
        commands=np.stack(controls),
        launch=launch,
    )
    return trace, dict(
        endpoints=[int(x) for x in ends],
        history=records,
        port_delta_rad=deviation,
        start_tick=grip.START + int(launch["lag"][0]),
        lag_ticks=int(launch["lag"][0]),
        radius_m=float(model.geom("ball").size[0]),
        target_m=launch["target"][0].tolist(),
    )


@torch.no_grad()
def record(before, after, trials, supplement, output, *, examples=EXAMPLES):
    torch.set_num_threads(1)
    info, waves = verify(after / "train")
    teacher, student = (Deployment(path / "deploy") for path in (before, after))
    source = before / "deploy/court.xml"
    model = teacher.model()
    policy = read_policy(model, before / "train").eval().requires_grad_(False)
    tables = verify_proposal(policy, after / "train", info, waves, model)
    pairs, meta = load_trials(trials, source)
    extra, aux = load_extra(source, info, supplement)
    if (
        len(examples) != 2
        or examples[0] == examples[1]
        or not tables
        or teacher.manifest["checkpoint_sha256"] != info["teacher_sha256"]
        or teacher.manifest["policy_sha256"] != info["teacher_policy_sha256"]
        or student.manifest["checkpoint_sha256"] != info["checkpoint_sha256"]
        or teacher.manifest["court_sha256"] != info["court_sha256"]
        or student.manifest["court_sha256"] != info["court_sha256"]
        or meta["pairs_sha256"] != info["pairs_sha256"]
        or aux["lift_data_sha256"] != info["supplement_sha256"]
    ):
        raise ValueError("Expected matching guide training and deployment inputs")
    chosen = info["selected"]
    prior = np.load(after / "train/training.npy", allow_pickle=False)[:, 0]
    with np.load(after / f"train/guide-{chosen}.npz", allow_pickle=False) as data:
        measured = data["metrics"]
    clips = []
    for i in examples:
        if not 0 <= i < len(prior):
            raise ValueError("Cannot use a validation row as a training update")
        key = info["cases"][i]
        lift = read_lift(key, pairs, extra, meta["training_profiles"])
        trace, report = capture(
            source, lift, teacher, policy, student, waves, tables, prior[i], measured[i]
        )
        clips.append((trace, dict(row=i, case=key, **report)))
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    verify_samples(supplement / "lifts.npy", aux["lift_data_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    samples = []
    for trace, report in clips:
        file = output / f"launch-{report['row']}.npz"
        np.savez(file, **trace)
        samples.append(dict(sha256=file_sha256(file), **report))
    write_json(
        output / "run.json",
        dict(
            kind="g1-entry-guide-updates",
            mujoco=mj.__version__,
            dt=DT,
            fit_sha256=file_sha256(after / "train/run.json"),
            regions=REGIONS,
            court_sha256=info["court_sha256"],
            policy_sha256=student.manifest["policy_sha256"],
            parent_policy_sha256=teacher.manifest["policy_sha256"],
            samples=samples,
        ),
    )
    for sample in samples:
        print(
            sample["row"],
            [
                (h["stage"], h["update"], round(h["peak_return_n"], 3))
                for h in sample["history"]
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "trials", "supplement", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--examples", nargs=2, type=int, default=EXAMPLES)
    record(**vars(p.parse_args()))
