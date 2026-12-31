"""Reproduce the pickup fits and their calibrated, simulation-only G1 graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fit_g1_fine_contact as fit
import fit_g1_fine_traction as traction
import g1_fine_calibration as calibration
import g1_fine_delay as apg
import g1_fine_grip_cases as cases
import numpy as np
import torch
from evaluate_g1_fine_traction import schedule
from g1_early_loss import support_span
from g1_fine_grip_training import record
from g1_substep_trials import LAUNCH_FORMAT, SHOTS

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.wrist_clearance import DELAY_START, DELAY_STOP
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def validate(finger, parent, source):
    upstream = traction.validate(finger / "clearance", parent)
    doc = fit.read(source / "frozen.json")
    if (
        doc["kind"] != "g1-fine-delay"
        or doc["simulation_only"] is not True
        or doc["control_period_us"] != 2000
        or doc["integration_us"] != [1000, 500]
        or doc["parent"] != file_sha256(parent / "frozen.json")
        or doc["teacher"] != upstream["deploy"]
        or doc["teacher"] != fit.identity(parent / "deploy")
        or doc["teacher"]["court.xml"] != doc["deploy"]["court.xml"]
        or not doc["inputs"]
        or not doc["history"]
        or doc["inputs"] != fit.hashes(source / "inputs")
        or doc["history"] != fit.hashes(source / "history")
        or set(doc["epochs"]) not in (set(apg.MODES[:2]), set(apg.MODES))
        or any(
            type(v) is not int or not 1 <= v <= apg.MAX_STEPS[name]
            for name, v in doc["epochs"].items()
        )
    ):
        raise ValueError("Changed pickup fit or lineage")
    return doc


def selection(inputs, training):
    windows = fit.read(inputs / "windows.json")
    if set(windows) != {"pickup", "paired"}:
        raise ValueError("Missing pickup or calibration resets")
    for items in windows.values():
        seen = set()
        for key, slots in items:
            k = tuple(key)
            if (
                k not in training
                or k[2] != "train"
                or k in seen
                or type(k[4]) is not int
                or type(k[5]) is not int
                or not slots
                or any(type(i) is not int or not 0 <= i < SHOTS for i in slots)
                or len(slots) != len(set(slots))
            ):
                raise ValueError("Expected unique training profiles and reset slots")
            seen.add(k)
        if {k[-1] for k in seen} != set(cases.CLOCKS):
            raise ValueError("Missing integration clock")
    return windows["pickup"], windows["paired"]


def capture(xml, teacher, actor, pool, rows, mode):
    def one(item):
        key, slots = item
        f = key[-1]
        rep = cases.hold.hr.simulate(
            xml, teacher, cases.trial(key), slots=slots, substeps=f
        )
        tips = rep.tips()
        use = rep.interval(DELAY_START, DELAY_STOP)
        offset = (DELAY_START - LIFT.start) * f
        result = []
        for i in range(len(slots)):
            ref = tips[i, rep.interval(LIFT.start, LIFT.stop)]
            span = support_span(ref, f, continuous=True)
            lo = max(0, span.start - offset)
            hi = min(apg.STEPS * f, span.stop - offset)
            result.append(
                (
                    rep.launch[i].copy(),
                    rep.states[i, use.start].copy(),
                    rep.actions[i, use][::f].copy(),
                    f,
                    lo,
                    hi,
                    rep.states[i, use.stop].copy(),
                    tips[i, use].min(),
                )
            )
        return result

    items = [v for group in pool.map(one, rows) for v in group]
    data = dict(
        zip(
            ("launch", "state", "ctrl", "factor", "lo", "hi", "target", "force"),
            map(np.array, zip(*items, strict=True)),
            strict=True,
        )
    )
    amp = calibration.gains(actor, data["launch"]["angles"], mode)
    data["gain"] = np.repeat(amp[:, None], apg.STEPS, 1)
    return data


def samples(inputs, rows, actor, mode):
    with np.load(inputs / "samples.npz", allow_pickle=False) as z:
        d = dict(z)
    n = sum(len(js) for _, js in rows)
    if (
        set(d)
        != {"launch", "state", "ctrl", "factor", "lo", "hi", "target", "force", "gain"}
        or d["launch"].shape != (n,)
        or d["launch"].dtype != LAUNCH_FORMAT
        or d["state"].shape != (n, 85)
        or d["target"].shape != (n, 85)
        or d["ctrl"].shape != (n, apg.STEPS, 29)
        or d["gain"].shape != (n, apg.STEPS)
        or any(d[k].shape != (n,) for k in ("lo", "hi", "factor", "force"))
        or any(d[k].dtype.kind != "i" for k in ("lo", "hi", "factor"))
        or np.any(d["lo"] < 0)
        or np.any(d["hi"] <= d["lo"])
        or np.any(d["hi"] > apg.STEPS * d["factor"])
        or np.any(d["gain"] <= 0)
        or np.any(d["gain"] > 1)
        or any(not np.isfinite(v).all() for k, v in d.items() if k != "launch")
    ):
        raise ValueError("Invalid pickup windows")
    offset = 0
    for key, slots in rows:
        t = cases.trial(key)
        for slot in slots:
            row = d["launch"][offset]
            if (
                row["lag"] != t.delay[slot]
                or d["factor"][offset] != key[-1]
                or not np.array_equal(row["target"], t.targets[slot])
                or not np.array_equal(row["dynamic"], t.dynamics)
                or not np.array_equal(row["shift"], t.shift)
                or not np.array_equal(row["offset"], t.positions[slot])
                or abs(d["state"][offset, 0] - (DELAY_START + row["lag"]) * DT) > 1e-12
                or abs(d["target"][offset, 0] - (DELAY_STOP + row["lag"]) * DT) > 1e-12
            ):
                raise ValueError("Wrong reset or pickup clock")
            offset += 1
    amp = calibration.gains(actor, d["launch"]["angles"], mode)
    np.testing.assert_allclose(
        d["gain"], np.repeat(amp[:, None], apg.STEPS, 1), atol=1e-11, rtol=0
    )
    return d


def validate_waves(waves, epoch):
    if (
        waves.shape != (1 + epoch, apg.STEPS, 29)
        or waves.dtype != np.float64
        or waves[0].any()
        or not np.isfinite(waves).all()
    ):
        raise ValueError("Expected the complete frozen APG pulse history")


def train_mode(
    mode,
    source,
    history,
    epoch,
    teacher,
    actor,
    xml,
    pool,
    rows,
    paired,
    remeasure,
    *,
    recorded=None,
):
    """Use saved APG pulses only when explicitly auditing the calibration."""
    if recorded is not None and not remeasure:
        raise ValueError("Recalibration requires freshly measured inputs")
    data = samples(source, rows, actor, mode)
    if remeasure:
        replay = capture(xml, teacher, actor, pool, rows, mode)
        for k, value in data.items():
            if k == "gain":
                # Reuse the recorded double after checking the equivalent
                # integer-scaled thresholds used in the exported graphs.
                np.testing.assert_allclose(replay[k], value, atol=1e-11, rtol=0)
                replay[k] = value
            else:
                np.testing.assert_array_equal(replay[k], value, err_msg=k)
        data = replay
    if recorded is None:
        pulse = record(history, apg.fit(xml, data, pool, epoch, mode))
    else:
        waves = np.load(recorded, allow_pickle=False)
        validate_waves(waves, epoch)
        history.mkdir(parents=True, exist_ok=False)
        np.save(history / "pulses.npy", waves, allow_pickle=False)
        pulse = waves[-1]
    with np.load(source / "alignment.npz", allow_pickle=False) as pairs:
        early, launch = calibration.alignment(
            xml, paired, teacher, actor, pool, mode, pulse, pairs, remeasure
        )
    np.save(history / "lift.npy", early)
    np.save(history / "launch.npy", launch)


def run(
    finger,
    output,
    plan,
    workers=1,
    *,
    parent=None,
    source=None,
    rebuild=False,
    remeasure=False,
    recalibrate=False,
):
    if (
        type(workers) is not int
        or workers < 1
        or sum((rebuild, remeasure, recalibrate)) > 1
    ):
        raise ValueError("Expected positive workers and one reproduction mode")
    parent = parent or finger / "traction"
    source = source or finger / "delay"
    digest = file_sha256(source / "frozen.json")
    manifest = validate(finger, parent, source)
    training = {k for k in schedule(finger, plan, "complete") if k[2] == "train"}
    # The pulse experiments use the original clearance controller. The
    # traction policy only changes motor targets after the last readout.
    baseline = finger / "clearance"
    teacher = Deployment(baseline / "deploy")
    deploy = Deployment(parent / "deploy")
    actor = fit.load_actor(deploy, parent / "train/checkpoint.json")
    xml = baseline / "deploy/court.xml"
    output.mkdir(parents=True, exist_ok=False)
    root = source / "history" if rebuild else output / "history"
    counts = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for mode in apg.MODES:
            if mode not in manifest["epochs"]:
                continue
            inputs = source / "inputs" / mode
            rows, paired = selection(inputs, training)
            counts[mode] = [sum(len(js) for _, js in v) for v in (rows, paired)]
            epoch = manifest["epochs"][mode]
            history = root / mode
            if not rebuild:
                if recalibrate:
                    print("Replaying", mode, counts[mode], flush=True)
                train_mode(
                    mode,
                    inputs,
                    history,
                    epoch,
                    teacher,
                    actor,
                    xml,
                    pool,
                    rows,
                    paired,
                    remeasure or recalibrate,
                    recorded=source / "history" / mode / "pulses.npy"
                    if recalibrate
                    else None,
                )
            for name in ("pulses.npy", "lift.npy", "launch.npy"):
                if file_sha256(history / name) != manifest["history"][f"{mode}/{name}"]:
                    raise ArithmeticError("Pickup or calibration mismatch")
            waves, early, launch = (
                np.load(history / f"{k}.npy", allow_pickle=False)
                for k in ("pulses", "lift", "launch")
            )
            validate_waves(waves, epoch)
            calibration.install(actor, mode, waves[-1], early, launch)
    _, margin = fit.publish(output, deploy, actor, xml, manifest["deploy"])
    checkpoint = file_sha256(output / "train/checkpoint.json")
    if (
        checkpoint != manifest["checkpoint_sha256"]
        or file_sha256(source / "frozen.json") != digest
        or validate(finger, parent, source) != manifest
    ):
        raise ValueError("Different pickup policy after export")
    result = dict(
        kind=manifest["kind"],
        simulation_only=True,
        frozen=digest,
        deploy=manifest["deploy"],
        checkpoint_sha256=checkpoint,
        rebuilt=rebuild,
        remeasured=remeasure or recalibrate,
        windows=counts,
        command_margin=margin,
        history=fit.hashes(root),
    )
    if recalibrate:
        result.update(recalibrated=True, refitted_pulses=False)
    write_json(output / "training.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    methods = parser.add_mutually_exclusive_group()
    methods.add_argument(
        "--rebuild",
        action="store_true",
        help="Use recorded updates and re-export all four graphs",
    )
    methods.add_argument(
        "--remeasure",
        action="store_true",
        help="Replay every training window before refitting",
    )
    methods.add_argument(
        "--recalibrate",
        action="store_true",
        help="Replay every window, retain frozen APG pulses and refit both encoder corrections",
    )
    torch.set_num_threads(1)
    print(run(**vars(parser.parse_args()))["checkpoint_sha256"])
