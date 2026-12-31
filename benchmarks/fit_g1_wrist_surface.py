"""Continue a frozen wrist run with explicit ball-to-casing clearance."""

import argparse
import shutil
from pathlib import Path

import audit_g1_wrist_feedback as audit
import fit_g1_wrist as fit
import fit_g1_wrist_aim as aim
import g1_wrist_surface as surface
import numpy as np
import torch
from g1_lift_storage import verify_samples

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def selected(root, record):
    """Require the frozen pickup's own training rows before adding any shots."""
    launch = audit.read(root / "entry/train/run.json")["aim"]
    manifest = audit.read(record / "run.json")
    if (
        manifest["policy_sha256"] != launch["policy_sha256"]
        or manifest["arrays"] != launch["training"]
    ):
        raise ValueError("Different wrist pickup replay")

    def array(name):
        path = record / (name + ".npy")
        verify_samples(path, manifest["samples"][name])
        data = np.load(path, allow_pickle=False)
        if aim.digest(data) != launch["training"][name]:
            raise ValueError("Unexpected wrist replay data")
        return data

    ids, scores = array("slots"), array("scores")
    if (
        ids.dtype != aim.SLOT
        or scores.dtype != aim.paired.SUMMARY
        or ids.shape != (launch["baseline"]["shots"],)
        or ids.shape != scores.shape
        or not scores["active"].all()
    ):
        raise ValueError("Expected active pickup training rows")
    close = (scores["gap_mm"][:, 1] < 0.39) | (scores["six_n"][:, 1] < 0.27)
    extra = sorted(set(ids[close].tolist()) - set(fit.motion.CASES))
    if tuple(extra) != surface.EXTRA:
        raise ValueError("Different wrist training cases")
    return launch["training"]


def train(initial, root, record, output, *, workers=1):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty surface experiment directory")
    actors = audit.verify(initial, root)
    frozen = audit.check_snapshot(initial, root, actors)
    origin = audit.read(root / "staged/run.json")
    if "origin" in origin:
        raise ValueError("Expected the original three-stage plate controller")
    arrays = selected(root, record)
    teacher, actor, _ = fit.teacher_and_actor(initial, root / "estimate")
    wave, report = surface.fit(
        initial / "deploy/court.xml",
        teacher,
        actor,
        origin["history"][-1]["parameters"],
        fit.verify_motion(origin),
        workers=workers,
    )
    if audit.check_snapshot(initial, root, audit.verify(initial, root)) != frozen:
        raise ValueError("Wrist source changed during optimization")
    meta = dict(
        kind=fit.KIND,
        policy_sha256=origin["policy_sha256"],
        predictor_sha256=origin["predictor_sha256"],
        mujoco=origin["mujoco"],
        source_sha256=frozen,
        training=arrays,
        origin=origin,
        **report,
    )
    np.testing.assert_array_equal(fit.verify_motion(meta), wave)
    estimate = output / "estimate"
    estimate.mkdir(parents=True, exist_ok=False)
    for name in ("run.json", "predictor.npz"):
        shutil.copyfile(root / "estimate" / name, estimate / name)
    verify_samples(estimate / "predictor.npz", origin["predictor_sha256"])
    staged = output / "staged"
    staged.mkdir()
    path = staged / "wave.npy"
    np.save(path, wave, allow_pickle=False)
    write_json(staged / "run.json", dict(meta, wave_sha256=file_sha256(path)))
    print(file_sha256(path), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "root", "record", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    train(**vars(parser.parse_args()))
