"""Compare the original and expanded wrist margins with identical delays.

Reproduce each full scan with g1_fine_grip_cases.py. If the preceding
launch grid still exists, an equivalent shortcut is available. On each
parent reading call every ONNX decision at its own observed prefix. A
different output requires a new simulation from reset, including that
slot's original noise. Otherwise both deterministic commands and dynamics
are unchanged through recovery and the parent measurements can be reused.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import compare_g1_fine_grip as grip
import compare_g1_grip_latency as latency
import g1_fine_grip_cases as cases
import numpy as np
from g1_lift_storage import bundle_identity, verify_samples, write_array

from embodiedforge.basketball import grip_history as history
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def unchanged(parent, child, row):
    x = row["angles"]
    for name, window in (
        ("support_action", history.PREPARED_SUPPORT),
        ("wrist_action", history.WRIST),
        ("early_action", history.LIFT),
    ):
        prefix = x[: window.width]
        if not np.array_equal(
            getattr(parent, name)(prefix), getattr(child, name)(prefix)
        ):
            return False
    u = np.r_[row["target"], x]
    return np.array_equal(parent(u), child(u))


def setup(finger, model):
    teacher = finger / "clearance"
    lock = cases.read(model / "frozen.json")
    if (
        lock["kind"] != "g1-fine-margin"
        or lock["simulation_only"] is not True
        or lock["deploy"] != bundle_identity(model / "deploy")
        or lock["teacher"] != bundle_identity(teacher / "deploy")
        or lock["parent"] != file_sha256(teacher / "frozen.json")
        or lock["teacher"]["court.xml"] != lock["deploy"]["court.xml"]
    ):
        raise ValueError("Mismatched clearance and margin policies")
    return teacher, lock


def replay(finger, model, source, output, study, workers=1):
    teacher, lock = setup(finger, model)
    if (
        study not in ("development", "validation")
        or type(workers) is not int
        or workers <= 0
    ):
        raise ValueError("Expected a parent grid and positive worker count")
    keys = cases.schedule(finger / "finer", study)
    old, launch = cases.load(source, keys, lock["teacher"])
    parent = Deployment(teacher / "deploy")
    child = Deployment(model / "deploy")
    # Only the checkpoint ID in the recovery file may change.
    if (
        parent.recovery.payload(child.manifest["checkpoint_sha256"])
        != (model / "deploy/recovery.npz").read_bytes()
    ):
        raise ValueError("Changed arm recovery")
    mesh = cases.hold.shell.visible(None)
    output.mkdir(parents=True, exist_ok=False)
    scores = old.copy()
    active = np.zeros(scores.shape, bool)
    changes = []

    def one(i):
        key = keys[i]
        js = [j for j, row in enumerate(launch[i]) if not unchanged(parent, child, row)]
        if not js:
            return js, None, None
        rep = cases.hold.hr.simulate(
            model / "deploy/court.xml",
            child,
            cases.trial(key),
            substeps=key[-1],
            slots=js,
        )
        np.testing.assert_array_equal(
            launch[i, js]["angles"][:, : history.PREPARED_SUPPORT.width],
            rep.launch["angles"][:, : history.PREPARED_SUPPORT.width],
        )
        return js, cases.hold.hr.scores(rep, meshes=mesh), rep.launch

    start = monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (js, score, rows) in enumerate(pool.map(one, range(len(keys)))):
            if js:
                scores[i, js] = score
                active[i, js] = True
                changes.append(rows)
            if (i + 1) % 120 == 0 or i + 1 == len(keys):
                print(
                    study,
                    i + 1,
                    len(keys),
                    active.sum(),
                    round(monotonic() - start, 2),
                    flush=True,
                )
    if setup(finger, model)[1] != lock:
        raise ValueError("Policies changed during comparison")
    digest = write_array(output / "values.npy", scores)
    meta = dict(
        scores=digest,
        source=lock["deploy"],
        cases=keys,
        kind="g1-fine-grip",
        simulation_only=True,
        summary=cases.summary(keys, scores),
        launch=None,
    )
    write_json(output / "run.json", meta)
    rows = np.concatenate(changes) if changes else np.empty((0,), dtype=launch.dtype)
    write_json(
        output / "audit.json",
        dict(
            frozen=file_sha256(model / "frozen.json"),
            parent=lock["parent"],
            compared=old.size,
            changed=int(active.sum()),
            scores=digest,
            source=file_sha256(source / "run.json"),
            mask=write_array(output / "mask.npy", active),
            changes=write_array(output / "changes.npy", rows),
        ),
    )
    return meta["summary"]["all"]


def cohort(finger, model, folder, study):
    teacher, cfg = setup(finger, model)
    if study == "validation":
        keys = cases.sample([], validation=True)
        src = teacher / "pressure/validation"
        before = cases.load(src, keys, cfg["teacher"], with_launch=False)
        digest = file_sha256(src / "values.npy")
    elif study == "fresh":
        keys = latency.fresh()
        src = teacher / "latency/fresh"
        ref = cases.read(src / "run.json")
        if (
            cfg["study"]["profile_seed"] != latency.FRESH_SEED
            or ref["seed"] != latency.FRESH_SEED
            or ref["source"] != cfg["teacher"]
            or ref["frozen"] != cfg["parent"]
            or [tuple(k) for k in ref["cases"]] != keys
        ):
            raise ValueError(
                "Different initial conditions in the independent comparison"
            )
        digest = ref["scores"][0]
        verify_samples(src / "before.npy", digest)
        before = np.load(src / "before.npy", allow_pickle=False, mmap_mode="r")
        if cases.summary(keys, before) != ref["before"]:
            raise ValueError("Changed independent scores")
    else:
        raise ValueError("Unknown wrist comparison")
    after = cases.load(folder, keys, cfg["deploy"], with_launch=False)
    if not np.array_equal(before["queue"], after["queue"]) or not np.array_equal(
        before["queue"][::2], before["queue"][1::2]
    ):
        raise ValueError("Different motor delay in a paired trial")
    return keys, before, after, [digest, file_sha256(folder / "values.npy")]


def compare(finger, model, folder, output, study):
    keys, before, after, digests = cohort(finger, model, folder, study)
    report = dict(
        kind="g1-margin-paired",
        simulation_only=True,
        study=study,
        independent=(study == "fresh"),
        frozen=file_sha256(model / "frozen.json"),
        parent=file_sha256(finger / "clearance/frozen.json"),
        scores=digests,
        before=cases.summary(keys, before),
        after=cases.summary(keys, after),
        **grip.paired(before, after),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", report)
    return report["before_clocks"], report["after_clocks"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("finger", "model", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument(
        "--study", choices=("development", "validation", "fresh"), required=True
    )
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument(
        "--reuse",
        type=Path,
        help="Re-evaluate changed shots using a complete parent scan with launch.npy",
    )
    cli.add_argument(
        "--compare",
        type=Path,
        help="Pair an existing margin scan with the corresponding parent",
    )
    args = cli.parse_args()
    if args.reuse is not None and args.compare is not None:
        cli.error("Choose one operation")
    if args.compare:
        print(compare(args.finger, args.model, args.compare, args.output, args.study))
    elif args.reuse:
        print(
            replay(
                args.finger,
                args.model,
                args.reuse,
                args.output,
                args.study,
                args.workers,
            )
        )
    else:
        setup(args.finger, args.model)
        keys = (
            latency.fresh()
            if args.study == "fresh"
            else cases.schedule(args.finger / "finer", args.study)
        )
        print(
            cases.scan(
                args.model / "deploy",
                args.output,
                keys,
                args.workers,
                save_launch=False,
            )["summary"]["all"]
        )
