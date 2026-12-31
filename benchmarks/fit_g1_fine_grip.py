"""Rebuild or train the two-clock G1 hand controller from the recorded experiment.

The root argument is the finger_contact directory. Rebuilding consumes
the balance checkpoint and the clearance stage histories. Training also
uses the selected training windows and the archived finer launch grids.
Regenerated scans may be kept in a separate cache. Both paths require
an identical deployable bundle, including the bound arm-return table.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import fit_g1_fine_contact as fit
import g1_fine_grip_aim as aim
import g1_fine_grip_apg as pickup
import g1_fine_grip_calibration as calibration
import g1_fine_grip_cases as cases
import g1_fine_grip_lift as lift
import g1_fine_grip_overlap as overlap
import g1_fine_grip_recipe as recipe
import g1_fine_grip_release as release
import g1_fine_grip_training as training
import g1_fine_grip_transfer as transfer
import g1_fine_grip_transition as transition
import numpy as np
import torch
from g1_hold_replay import free_gap
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def validate(finger, source, *, rebuild):
    parent = finger / "balance"
    cfg = fit.read(source / "frozen.json")
    if (
        cfg.get("kind") != "g1-fine-grip"
        or cfg.get("simulation_only") is not True
        or cfg.get("integration_us") != [1000, 500]
        or cfg.get("control_period_us") != 2000
        or cfg["parent"] != file_sha256(parent / "frozen.json")
        or cfg["teacher"] != bundle_identity(parent / "deploy")
        or fit.read(parent / "frozen.json")["deploy"] != cfg["teacher"]
    ):
        raise ValueError("Changed balance teacher or fine-clock experiment")
    stage = "history" if rebuild else "inputs"
    if not cfg.get(stage) or fit.hashes(source / stage) != cfg[stage]:
        raise ValueError("Incomplete or different grip " + stage)
    return cfg


def study(folder, bundle, keys, workers, expected):
    if not folder.exists():
        cases.scan(bundle, folder, keys, workers)
    report = fit.read(folder / "run.json")
    # The first scan reused finer launch states. Its previous flight annotations
    # are immaterial to the pickup fit. Compare the independently measured scores.
    if any(report[k] != expected[k] for k in ("source", "scores", "summary")):
        raise ValueError("Different training observations")
    return cases.load(folder, keys, bundle_identity(bundle))


def export(folder, tag, teacher, actor, xml, expected):
    print("export", tag, flush=True)
    out = folder / tag
    model, _ = fit.publish(out, teacher, actor, xml, expected[tag]["deploy"])
    if file_sha256(out / "train/checkpoint.json") != expected[tag]["checkpoint_sha256"]:
        raise ValueError("Changed training checkpoint " + tag)
    return model


def handoff(h, inputs, xml, pickup_actor, aimed, actor, keys, rows, pool):
    initial = actor.handoff_wave.detach().cpu().numpy()
    args = dict(pool=pool, initial=initial)

    def batch(name):
        r, f = choose(inputs, name, keys, rows)
        print("phase", name, len(f), flush=True)
        return r, f

    join = training.record(
        h / "join", release.train(xml, pickup_actor, *batch("join"), **args)
    )
    refine = training.record(
        h / "refine",
        release.train(xml, pickup_actor, *batch("refine"), warm=join, **args),
    )
    training.record(
        h / "guide",
        transition.train(
            xml, pickup_actor, *batch("guide"), warm=refine, guide=True, **args
        ),
    )
    training.record(
        h / "edge",
        transition.train(
            xml, aimed, *batch("edge"), warm=recipe.joined(h), guide=False, **args
        ),
    )

    support = training.samples(inputs, "support", keys, rows)
    reserve = training.samples(inputs, "reserve", keys, rows)
    training.record(h / "support", pickup.train(xml, support, pool))
    training.record(h / "reserve", lift.polish(xml, reserve, actor, pool))
    recipe.hands(actor, h)


def choose(folder, name, keys, rows):
    items = fit.read(folder / f"{name}.json")["cases"]
    which = training.indices(items, keys)
    return rows[which], [keys[i][-1] for i in which[0]]


def pressure(h, inputs, xml, engine, actor, keys, rows, pool, estimate):
    np.savez(h / "estimate.npz", **estimate)
    ref = actor.handoff_wave.detach().cpu().numpy()

    def stage(tag, kind, steps, **kwargs):
        batch, factors = choose(inputs, tag, keys, rows)
        print("phase", tag, len(batch), flush=True)
        data = transition.pressure_stage(
            xml, engine, pool, ref, batch, factors, kind=kind, steps=steps, **kwargs
        )
        return training.record(h / tag, data)

    heavy = stage("heavy", transition.LocalWindow, 5)
    low = stage("light", transition.Fingertips, 7)
    light = stage("pressure", transition.Fingertips, 6, start=low, epoch=7)
    high = dict(heavy=heavy, regression=estimate)
    left = stage("unload", transition.Unload, 11, **high)
    depart = stage("depart", transition.Depart, 7, light=light, left=left, **high)
    stage("separate", transition.Separate, 5, light=light, left=left + depart, **high)
    recipe.finish(actor, h)


def train(finger, source, out, cache, teacher, actor, workers):
    h = out / "history"
    inputs = source / "inputs"
    fine = finger / "finer"
    xml = finger / "balance/deploy/court.xml"
    expected = fit.read(inputs / "intermediate.json")
    keys = cases.schedule(fine, "development")

    baseline = cache / "source"
    print("source", len(keys), flush=True)
    study(baseline, fine / "deploy", keys, workers, fit.read(inputs / "source.json"))
    training.train(finger, inputs, h, baseline, teacher, actor, workers)

    with TemporaryDirectory(dir=out) as name:
        tmp = Path(name)
        first = export(tmp, "pickup", teacher, actor, xml, expected)
        actor = fit.load_actor(first, tmp / "pickup/train/checkpoint.json")
        scores, rows = study(
            cache / "pickup",
            tmp / "pickup/deploy",
            keys,
            workers,
            fit.read(inputs / "pickup-scan.json"),
        )
        estimate = transfer.fit(keys, rows)
        weights = aim.fit(actor, keys, rows, scores)
        np.savez(h / "aim.npz", **weights)
        aim.install(actor, weights)
        aimed = export(tmp, "aim", teacher, actor, xml, expected)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            handoff(h, inputs, xml, first, aimed, actor, keys, rows, pool)
        del aimed, first
        engine = export(tmp, "transition", teacher, actor, xml, expected)
        scores, rows = study(
            cache / "transition",
            tmp / "transition/deploy",
            keys,
            workers,
            fit.read(inputs / "transition-scan.json"),
        )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pressure(h, inputs, xml, engine, actor, keys, rows, pool, estimate)

        # One last light-load correction continues the same 86 selections.
        # It is applied after calibration, so retain the preceding labels.
        initial = np.asarray(
            fit.read(tmp / "transition/train/checkpoint.json")["handoff_wave"]
        )
        batch, factors = choose(inputs, "pressure", keys, rows)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = transition.pressure_stage(
                xml,
                engine,
                pool,
                initial,
                batch,
                factors,
                kind=transition.Preload,
                steps=5,
                start=recipe.pulses(h, "pressure")[-1],
                epoch=13,
            )
            preload = training.record(h / "preload", result)
        del engine
        export(tmp, "pressure", teacher, actor, xml, expected)
        bundle = tmp / "pressure/deploy"
        extra = cache / "additional"
        schedule = calibration.choose(keys, scores)
        if not extra.exists():
            calibration.generate(extra, bundle, schedule, workers)
        add = calibration.load(extra, bundle, keys)
        if (
            fit.read(extra / "run.json") != fit.read(inputs / "additional.json")
            or [tuple(k) for k in fit.read(extra / "run.json")["cases"]] != schedule
        ):
            raise ValueError("Changed additional training cohort")
        data = calibration.relabel(
            bundle, tmp / "transition/deploy", keys, rows, workers
        )
        margins = np.asarray([free_gap(r) for r in data.ravel()]).reshape(data.shape)
        params, limit = aim.update(actor, keys, data, margins, add)
        np.savez(h / "calibration.npz", **params)
        np.save(h / "retreat.npy", limit)
        transfer.install(actor, estimate, preload, recipe.pulses(h, "heavy")[-1])
        prior = export(tmp, "preload", teacher, actor, xml, expected)
        window = training.samples(inputs, "overlap", keys, rows)
        overlap.verify(actor, prior, window)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result = overlap.optimize(xml, window, pool, 5)
            overlap.install(actor, training.record(h / "overlap", result))
    recipe.check(h)
    return actor


def run(finger, output, workers, *, source=None, rebuild=False, cache=None):
    if type(workers) is not int or workers < 1:
        raise ValueError("Expected a positive worker count")
    if rebuild and cache is not None:
        raise ValueError("A rebuild requires no sample cache")
    if source is None:
        source = finger / "clearance"
    digest = file_sha256(source / "frozen.json")
    cfg = validate(finger, source, rebuild=rebuild)
    parent = finger / "balance"
    teacher = Deployment(parent / "deploy")
    actor = fit.load_actor(teacher, parent / "train/checkpoint.json")
    output.mkdir(parents=True, exist_ok=False)
    if rebuild:
        actor = recipe.restore(actor, source / "history", teacher.model(), output)
    elif cache is not None:
        actor = train(finger, source, output, cache, teacher, actor, workers)
    else:
        with TemporaryDirectory(dir=output) as tmp:
            actor = train(finger, source, output, Path(tmp), teacher, actor, workers)
    actor.requires_grad_(False)
    _, margin = fit.publish(
        output, teacher, actor, parent / "deploy/court.xml", cfg["deploy"]
    )
    if (
        file_sha256(output / "train/checkpoint.json") != cfg["checkpoint_sha256"]
        or file_sha256(source / "frozen.json") != digest
        or cfg != validate(finger, source, rebuild=rebuild)
    ):
        raise ValueError("Changed grip experiment")
    report = dict(
        kind="g1-fine-grip",
        simulation_only=True,
        command_margin=margin,
        deploy=cfg["deploy"],
        checkpoint_sha256=cfg["checkpoint_sha256"],
        frozen=digest,
        rebuilt=rebuild,
        history=cfg["history"] if rebuild else fit.hashes(output / "history"),
    )
    write_json(output / "training.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="frozen clearance experiment")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="assemble all verified updates without retraining",
    )
    parser.add_argument("--cache", type=Path, help="reuse or retain the training scans")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(run(**vars(args))["checkpoint_sha256"])
