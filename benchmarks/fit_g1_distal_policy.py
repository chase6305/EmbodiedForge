"""Train the G1 release on the distal capsule court from verified native lifts.

The first stage learns motor pulses by differentiating the native handoff.
The second calibrates the aim from the flight actually produced by those
pulses. The final pass refines the shallowest entries. All three stages
preserve the encoder-only interface at deployment.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import g1_distal_aim as aim
import g1_distal_contact as contact
import g1_distal_entry as arc
import g1_distal_stress as challenge
import g1_rubber_trials as trials
import mujoco as mj
import numpy as np
import torch
from fit_g1_near_reach import report
from g1_entry_cases import replay
from g1_lift_storage import verify_samples, write_array

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import DISTAL_COURTS, RUBBER_CAPSULES_SHA256
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# Split before selection. Every member of a physical profile, including
# its nominal resets, belongs to exactly one of the three populations.
TRAIN = (0, 1, 2, *range(5, 15))
DEVELOPMENT = (3,)
VALIDATION = (4, 15, 16)
APG = "g1-distal-release-apg"


def read(path):
    return json.loads(path.read_bytes())


def parent(base):
    bundle = base / "deploy"
    teacher = Deployment(bundle)
    model = teacher.model()
    data = teacher.manifest
    fit = read(base / "train/run.json")
    actor = read_policy(model, base / "train").eval().requires_grad_(False)
    if (
        fit["kind"] != "g1-distal-capsule-transfer"
        or data["court_sha256"] not in DISTAL_COURTS
        or fit["court_sha256"] != data["court_sha256"]
        or fit["checkpoint_sha256"] != data["checkpoint_sha256"]
        or actor.source_sha256 != data["checkpoint_sha256"]
        or actor.ball_response is None
        or actor.ball_response.nominal is None
        or actor.entry_wave is None
    ):
        raise ValueError("Need matching distal grip, launch graph and calibrated aim")
    return teacher, model, actor


def selection(base, data, teacher, shard):
    if type(shard) is not int or shard not in TRAIN:
        raise ValueError("Cannot train on a reserved distal profile")
    return trials.load(base / "deploy", teacher, data, shard)


def save(output, actor, model, spec):
    path = output / "checkpoint.json"
    bounds = actor.command_margin(model)
    if not bounds["min_margin_rad"] > 0:
        raise ValueError("No command margin left")
    write_json(path, checkpoint(actor, model))
    digest = file_sha256(path)
    verify_samples(path, digest)
    reconstructed = read_policy(model, output)
    for name, x in actor.state_dict().items():
        if not torch.equal(reconstructed.state_dict()[name], x):
            raise ArithmeticError(f"Different reloaded policy tensor {name}")
    write_json(
        output / "run.json",
        dict(**spec, checkpoint_sha256=digest, command_bounds=bounds),
    )
    print("Saved", path, digest, flush=True)


def fit_contact(base, data, output, *, workers=1):
    teacher, model, actor = parent(base)
    rows, digest = selection(base, data, teacher, TRAIN[0])
    bundle = base / "deploy"
    selected, sequence, report = contact.fit(
        bundle / "court.xml", teacher, actor, rows, workers
    )
    verify_samples(trials.part(data, TRAIN[0]) / "release.npy", digest)
    output.mkdir(parents=True, exist_ok=False)
    sha = write_array(output / "pulses.npy", sequence)
    save(
        output,
        selected,
        model,
        dict(
            kind=APG,
            shard=TRAIN[0],
            releases_sha256=digest,
            pulses_sha256=sha,
            base=trials.provenance(bundle, teacher),
            court_sha256=teacher.manifest["court_sha256"],
            torch=torch.__version__,
            mujoco=mj.__version__,
            **report,
        ),
    )


def read_contact(base, data, teacher, actor, model, path):
    """Reconstruct the exact first stage, without drawing any new profiles."""
    report = read(path / "run.json")
    rows, digest = selection(base, data, teacher, TRAIN[0])
    file = path / "pulses.npy"
    verify_samples(file, report["pulses_sha256"])
    pulses = np.load(file, allow_pickle=False)
    history = report["history"]
    if (
        report["kind"] != APG
        or report["shard"] != TRAIN[0]
        or report["releases_sha256"] != digest
        or report["base"] != trials.provenance(base / "deploy", teacher)
        or report["ids"] != [list(key) for key in contact.select(rows)]
        or report["court_sha256"] != teacher.manifest["court_sha256"]
        or [entry["update"] for entry in history] != list(range(len(pulses)))
        or not 2 <= len(pulses) <= contact.UPDATES + 1
        or not np.isfinite(pulses).all()
        or pulses[0].any()
        or any(
            a["loss"] <= b["loss"]
            for a, b in zip(history[:-1], history[1:], strict=True)
        )
        or report["checkpoint_sha256"] != file_sha256(path / "checkpoint.json")
    ):
        raise ValueError("Different training profiles or contact updates")
    contact.fold(actor, pulses[-1])
    if (
        checkpoint(actor, model) != read(path / "checkpoint.json")
        or actor.command_margin(model) != report["command_bounds"]
    ):
        raise ValueError("Cannot reproduce distal contact update")
    return actor


AIM = "g1-distal-aim"


def restore_aim(
    base, data, teacher, model, actor, prior, directory, index=-1, *, stress_data=None
):
    """Validate the prior native release set and materialize one training epoch."""
    report = read(directory / "run.json")
    step = report["round"]
    if (
        report["kind"] != AIM
        or type(step) is not int
        or not 0 <= step < len(aim.SCHEDULES)
        or report["schedule"] != asdict(aim.SCHEDULES[step])
        or report["base"] != trials.provenance(base / "deploy", teacher)
        or report["court_sha256"] != teacher.manifest["court_sha256"]
        or report["prior_sha256"] != file_sha256(prior / "checkpoint.json")
        or [p["shard"] for p in report["training"]] != list(TRAIN)
        or report["history"][-1]["epoch"] != aim.SCHEDULES[step].epochs
    ):
        raise ValueError("Different aim update or training split")
    if step == 2:
        if (
            stress_data is None
            or report["court_sha256"] != RUBBER_CAPSULES_SHA256
            or report["stress_sampler_sha256"] != file_sha256(Path(challenge.__file__))
            or [r["shard"] for r in report["stress_training"]]
            != list(challenge.TRAINING)
            or read(prior / "run.json")["round"] != 1
        ):
            raise ValueError("Different augmented training family")
        for item in report["stress_training"]:
            src = trials.part(stress_data, item["shard"])
            meta = read(src / "run.json")
            if (
                meta["population"] != "train"
                or meta["data_sha256"] != item["releases_sha256"]
                or meta["base"] != report["base"]
                or meta["shard"] != item["shard"]
            ):
                raise ValueError("Different high-delay releases")
    elif stress_data is not None:
        raise ValueError("Stress data requires a robust aim checkpoint")
    for item in report["training"]:
        src = trials.part(data, item["shard"])
        if read(src / "run.json")["data_sha256"] != item["releases_sha256"]:
            raise ValueError("Different distal trials")
    path = directory / "heads.npz"
    verify_samples(path, report["heads_sha256"])
    with np.load(path, allow_pickle=False) as params:
        for name in ("nominal", "inverse"):
            head = getattr(actor.ball_response, name)
            start = (
                torch.nn.utils.parameters_to_vector(head.parameters()).detach().numpy()
            )
            if params[name].shape != (
                len(report["history"]),
                len(start),
            ) or not np.array_equal(params[name][0], start):
                raise ValueError("Initial aim weights changed")
        aim.restore(actor.ball_response, params, index)
    if index == -1 and (
        file_sha256(directory / "checkpoint.json") != report["checkpoint_sha256"]
        or checkpoint(actor, model) != read(directory / "checkpoint.json")
        or actor.command_margin(model) != report["command_bounds"]
    ):
        raise ValueError("Aim update does not reconstruct the deployed checkpoint")
    return actor


def fit_aim(base, data, output, *, workers, calibrate, refine=None):
    """Use only training shards, with one native rollout per delayed lift."""
    if workers < 1:
        raise ValueError("Need a positive number of workers")
    teacher, model, actor = parent(base)
    actor = read_contact(base, data, teacher, actor, model, calibrate)
    prior = calibrate
    step = int(refine is not None)
    if refine is not None:
        actor = restore_aim(base, data, teacher, model, actor, calibrate, refine)
        prior = refine
    calibrate_regular(base, data, output, workers, teacher, model, actor, prior, step)


def calibrate_regular(
    base,
    data,
    output,
    workers,
    teacher,
    model,
    actor,
    prior,
    step,
    *,
    from_deployment=False,
):
    """Calibrate against actual shots, including a freshly collected first pass."""
    if step not in (0, 1) or workers < 1:
        raise ValueError("Invalid regular aim pass")
    if from_deployment and (
        step
        or checkpoint(actor, model) != read(base / "train/checkpoint.json")
        or file_sha256(base / "train/checkpoint.json")
        != teacher.manifest["checkpoint_sha256"]
    ):
        raise ValueError("Saved trajectories require the original deployed checkpoint")
    settings = aim.SCHEDULES[step]
    tensors = []
    records = []
    bundle = base / "deploy"
    for shard in TRAIN:
        rows, digest = selection(base, data, teacher, shard)
        flat = rows.reshape(-1)
        if from_deployment:
            measured, metrics = flat["launch"], flat["metrics"]
        else:
            measured, metrics = replay(
                bundle / "court.xml", None, flat["launch"], workers, actor=actor
            )
        summary = report(metrics, flat["metrics"])
        print("Before calibration", shard, summary, flush=True)
        tensors.append(aim.labels(actor, measured, settings))
        records.append(dict(shard=shard, releases_sha256=digest, summary=summary))
        verify_samples(trials.part(data, shard) / "release.npy", digest)
    batch = [torch.cat(column) for column in zip(*tensors, strict=True)]
    del tensors
    save_aim(output, model, actor, batch, teacher, bundle, prior, step, records)


def save_aim(
    output, model, actor, batch, teacher, bundle, prior, step, records, **extra
):
    settings = aim.SCHEDULES[step]
    history, weights = aim.fit(actor.ball_response, batch, settings)
    aim.restore(actor.ball_response, weights, -1)
    output.mkdir(parents=True, exist_ok=False)
    file = output / "heads.npz"
    np.savez(file, **weights)
    digest = file_sha256(file)
    verify_samples(file, digest)
    save(
        output,
        actor,
        model,
        dict(
            kind=AIM,
            round=step,
            schedule=asdict(settings),
            training=records,
            base=trials.provenance(bundle, teacher),
            court_sha256=teacher.manifest["court_sha256"],
            prior_sha256=file_sha256(prior / "checkpoint.json"),
            heads_sha256=digest,
            **extra,
            torch=torch.__version__,
            mujoco=mj.__version__,
            history=history,
        ),
    )


def restore_refined(base, data, teacher, model, actor, calibrate, refine, entry):
    """Restore the original two native calibration passes in order."""
    actor = read_contact(base, data, teacher, actor, model, calibrate)
    for index, (prior, directory) in enumerate(((calibrate, refine), (refine, entry))):
        if read(directory / "run.json")["round"] != index:
            raise ValueError("Unexpected order of aim passes")
        actor = restore_aim(base, data, teacher, model, actor, prior, directory)
    return actor


def fit_robust(base, data, output, *, workers, calibrate, refine, entry, stress_data):
    """Re-measure the calibrated checkpoint on two independent training families."""
    if workers < 1 or stress_data is None or data.resolve() == stress_data.resolve():
        raise ValueError("Need separate full-hand stress samples and a worker")
    teacher, model, actor = parent(base)
    if teacher.manifest["court_sha256"] != RUBBER_CAPSULES_SHA256:
        raise ValueError("Robust aim requires the full rubber court")
    actor = restore_refined(base, data, teacher, model, actor, calibrate, refine, entry)
    calibrate_mixed(
        base, data, output, workers, teacher, model, actor, entry, stress_data
    )


def calibrate_mixed(
    base, data, output, workers, teacher, model, actor, entry, stress_data
):
    """Use the same order, physical relabelling and weighting for both pickups."""
    bundle = base / "deploy"
    if (
        workers < 1
        or stress_data is None
        or data.resolve() == stress_data.resolve()
        or teacher.manifest["court_sha256"] != RUBBER_CAPSULES_SHA256
    ):
        raise ValueError("Invalid rubber-hand training populations")
    schedule = aim.SCHEDULES[2]
    tensors = []
    records = []
    extra = []
    for stress, src, shards, destination in (
        (True, stress_data, challenge.TRAINING, extra),
        (False, data, TRAIN, records),
    ):
        for shard in shards:
            if stress:
                rows, digest = trials.load(
                    bundle, teacher, src, shard, stress=True, split="train"
                )
            else:
                rows, digest = selection(base, data, teacher, shard)
            flat = rows.reshape(-1)
            observed, scores = replay(
                bundle / "court.xml", None, flat["launch"], workers, actor=actor
            )
            summary = report(scores, flat["metrics"])
            predictions = arc.predict_margins(actor, flat["launch"])
            order = aim.weighted_indices(predictions, scores["swept_mm"])
            labels = aim.labels(actor, observed, schedule)
            tensors.append([t[order] for t in labels])
            verify_samples(trials.part(src, shard) / "release.npy", digest)
            destination.append(
                dict(
                    shard=shard,
                    releases_sha256=digest,
                    summary=summary,
                    draws=len(order),
                )
            )
            print(
                "Stress" if stress else "Regular",
                shard,
                len(order),
                summary,
                flush=True,
            )
    batch = [torch.cat(column) for column in zip(*tensors, strict=True)]
    del tensors
    save_aim(
        output,
        model,
        actor,
        batch,
        teacher,
        bundle,
        entry,
        2,
        records,
        stress_training=extra,
        stress_sampler_sha256=file_sha256(Path(challenge.__file__)),
    )


def fit_entry(
    base,
    data,
    output,
    *,
    workers,
    calibrate,
    refine,
    entry,
    robust=None,
    stress_data=None,
):
    """Rebuild the calibration before optimizing the final entry pulse."""
    if workers < 1 or refine is None or entry is None:
        raise ValueError("Need both aim checkpoints and at least one worker")
    teacher, model, actor = parent(base)
    actor = restore_refined(base, data, teacher, model, actor, calibrate, refine, entry)
    if robust is not None:
        actor = restore_aim(
            base, data, teacher, model, actor, entry, robust, stress_data=stress_data
        )
        entry = robust
    calibrate_entry(
        base,
        data,
        output,
        workers,
        teacher,
        model,
        actor,
        entry,
        stress_data if robust is not None else None,
    )


def calibrate_entry(
    base, data, output, workers, teacher, model, actor, entry, stress_data
):
    """Apply the same active-set and acceptance checks after either aim fit."""

    def batches():
        for shard in TRAIN:
            rows, digest = selection(base, data, teacher, shard)
            yield shard, rows, digest
            verify_samples(trials.part(data, shard) / "release.npy", digest)

    def delayed():
        for shard in challenge.TRAINING:
            rows, digest = trials.load(
                base / "deploy", teacher, stress_data, shard, stress=True, split="train"
            )
            yield shard, rows, digest
            verify_samples(trials.part(stress_data, shard) / "release.npy", digest)

    result, spec = arc.fit(
        base / "deploy/court.xml",
        model,
        actor,
        batches(),
        output,
        workers,
        stress_batches=delayed() if stress_data is not None else None,
    )
    save(
        output,
        result,
        model,
        dict(
            **spec,
            base=trials.provenance(base / "deploy", teacher),
            court_sha256=teacher.manifest["court_sha256"],
            prior_sha256=file_sha256(entry / "checkpoint.json"),
            torch=torch.__version__,
            mujoco=mj.__version__,
        ),
    )
    arc.verify(output, read(output / "run.json"), TRAIN, prior=entry, model=model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--calibrate", type=Path, help="Refit aim with this first-stage APG result"
    )
    parser.add_argument(
        "--refine",
        type=Path,
        help="Recollect the prior aim fit and train a second pass",
    )
    parser.add_argument(
        "--entry", type=Path, help="Train a shallow arc pulse after the second aim pass"
    )
    parser.add_argument(
        "--stress-data", type=Path, help="Separate collection of high-delay profiles"
    )
    parser.add_argument(
        "--robust",
        type=Path,
        help="Apply this augmented aim checkpoint before entry APG",
    )
    parser.add_argument(
        "--fit-robust",
        action="store_true",
        help="After --entry calibration, train the augmented aim heads",
    )
    torch.set_num_threads(1)
    args = parser.parse_args()
    fit_augment = vars(args).pop("fit_robust")
    if (
        (fit_augment and args.robust is not None)
        or ((fit_augment or args.robust is not None) != (args.stress_data is not None))
        or (args.stress_data is not None and args.entry is None)
    ):
        parser.error(
            "Use --stress-data with --entry and exactly one of --fit-robust or --robust"
        )
    if args.entry is not None:
        if args.calibrate is None or args.refine is None:
            parser.error("--entry needs the original --calibrate and --refine stages")
        if fit_augment:
            vars(args).pop("robust")
            fit_robust(**vars(args))
        else:
            fit_entry(**vars(args))
    elif args.calibrate is not None:
        fit_aim(
            args.base,
            args.data,
            args.output,
            workers=args.workers,
            calibrate=args.calibrate,
            refine=args.refine,
        )
    elif args.refine is None:
        fit_contact(args.base, args.data, args.output, workers=args.workers)
    else:
        parser.error("--refine requires the original --calibrate result")
