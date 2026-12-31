"""Reproduce a simulated G1 release fit, optionally remeasuring the input windows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fit_g1_fine_contact as fit
import g1_fine_grip_cases as cases
import g1_fine_traction as apg
import g1_substep_trials as trials
import numpy as np
import torch
from g1_fine_grip_training import record

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def selection(inputs, parent):
    """Accept only training profiles and preserve the original reset noise slot."""
    rows = fit.read(inputs / "selection.json")["cases"]
    parent_keys = {
        tuple(k)
        for k in fit.read(parent / "pressure/development/run.json")["cases"]
        if k[2] == "train"
    }
    valid = {}
    seen = set()
    for k, slot in rows:
        if (
            len(k) != 6
            or k[2] != "train"
            or type(k[4]) is not int
            or type(k[5]) is not int
            or k[5] not in cases.CLOCKS
            or type(slot) is not int
            or not 0 <= slot < trials.SHOTS
        ):
            raise ValueError("Expected a fine training window")
        if tuple(k) not in parent_keys:
            kind = k[3]
            if kind not in valid:
                valid[kind] = set(cases.hold.select("train", [kind])[kind])
            if k[4] not in valid[kind]:
                raise ValueError("Unknown training profile")
        identity = (*k[3:], slot)
        if identity in seen:
            raise ValueError("Duplicate training window")
        seen.add(identity)
    if {k[-1] for k, _ in rows} != set(cases.CLOCKS):
        raise ValueError("Expected both integration clocks")
    return rows


def capture(teacher, xml, pool, rows):
    def one(item):
        key, slot = item
        f = key[-1]
        rep = cases.hold.hr.simulate(
            xml, teacher, cases.trial(key), substeps=f, slots=[slot]
        )
        use = rep.interval(apg.FIRST, CUP_END)
        return (
            rep.launch[0].copy(),
            rep.states[0, use.start].copy(),
            rep.actions[0, use][::f].copy(),
            f,
        )

    values = list(pool.map(one, rows))
    return dict(
        zip(
            ("launch", "state", "ctrl", "factor"),
            map(np.stack, zip(*values, strict=True)),
            strict=True,
        )
    )


def samples(inputs, rows):
    with np.load(inputs / "samples.npz", allow_pickle=False) as data:
        values = dict(data)
    n = len(rows)
    if (
        set(values) != {"state", "ctrl", "launch", "factor"}
        or values["state"].shape != (n, 85)
        or values["ctrl"].shape != (n, apg.STEPS, 29)
        or values["launch"].shape != (n,)
        or values["launch"].dtype != trials.LAUNCH_FORMAT
        or not np.array_equal(values["factor"], [k[-1] for k, _ in rows])
        or not np.isfinite(values["state"]).all()
        or not np.isfinite(values["ctrl"]).all()
    ):
        raise ValueError("Invalid release input window")
    for i, (k, j) in enumerate(rows):
        row = values["launch"][i]
        profile = cases.trial(k)
        if (
            row["lag"] != profile.delay[j]
            or not np.array_equal(row["target"], profile.targets[j])
            or not np.array_equal(row["dynamic"], profile.dynamics)
            or not np.array_equal(row["shift"], profile.shift)
            or not np.array_equal(row["offset"], profile.positions[j])
            or abs(values["state"][i, 0] - (apg.FIRST + row["lag"]) * DT) > 1.0e-12
        ):
            raise ValueError("Wrong physical profile, slot or motor clock")
    return values


def optimize(xml, data, actor, pool, steps, *, finish=False):
    programs = ContactPrograms()
    worlds = [
        apg.Release(
            xml,
            {name: arr[i] for name, arr in data.items()},
            int(f),
            programs,
            finish=finish,
        )
        for i, f in enumerate(data["factor"])
    ]
    initial = apg.initial_weights(actor)
    return apg.fit(pool, worlds, initial, apg.make_basis(initial), steps, verbose=True)


def validate(parent, source, *, finish=False):
    manifest = fit.read(source / "frozen.json")
    origin = fit.read(parent / "frozen.json")
    if finish and (
        origin["kind"] != "g1-fine-delay"
        or origin["simulation_only"] is not True
        or origin["control_period_us"] != 2000
        or origin["integration_us"] != [1000, 500]
        or origin["checkpoint_sha256"] != file_sha256(parent / "train/checkpoint.json")
    ):
        raise ValueError("Refinement requires the exact pickup controller")
    if (
        manifest["kind"] != ("g1-fine-finish" if finish else "g1-fine-traction")
        or manifest["simulation_only"] is not True
        or manifest["control_period_us"] != 2000
        or manifest["integration_us"] != [1000, 500]
        or manifest["parent"] != file_sha256(parent / "frozen.json")
        or manifest["teacher"] != origin["deploy"]
        or manifest["teacher"] != fit.identity(parent / "deploy")
        or manifest["teacher"]["court.xml"] != manifest["deploy"]["court.xml"]
        or type(manifest["epoch"]) is not int
        or not 1 <= manifest["epoch"] <= 16
        or not manifest["inputs"]
        or not manifest["history"]
        or manifest["inputs"] != fit.hashes(source / "inputs")
        or manifest["history"] != fit.hashes(source / "history")
    ):
        raise ValueError("Changed traction inputs, fit or parent")
    return manifest


def run(
    finger,
    output,
    workers=1,
    *,
    source=None,
    parent=None,
    rebuild=False,
    remeasure=False,
):
    if type(workers) is not int or workers < 1 or rebuild and remeasure:
        raise ValueError("Expected positive workers and one reproduction mode")
    finish = parent is not None
    if source is None:
        source = finger / ("finish" if finish else "traction")
    if not finish:
        parent = finger / "clearance"
    digest = file_sha256(source / "frozen.json")
    manifest = validate(parent, source, finish=finish)
    inputs = source / "inputs"
    rows = selection(inputs, finger / "clearance")
    teacher = Deployment(parent / "deploy")
    actor = fit.load_actor(teacher, parent / "train/checkpoint.json")
    xml = parent / "deploy/court.xml"
    epoch = manifest["epoch"]
    output.mkdir(parents=True, exist_ok=False)
    history = source / "history"
    if not rebuild:
        data = samples(inputs, rows)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            if remeasure:
                measured = capture(teacher, xml, pool, rows)
                for k, array in data.items():
                    np.testing.assert_array_equal(measured[k], array, err_msg=k)
                data = measured
            updates = optimize(xml, data, actor, pool, epoch, finish=finish)
        history = output / "history"
        record(history, updates)
    pulses = np.load(history / "pulses.npy", allow_pickle=False)
    if (
        pulses.shape != (1 + epoch, apg.STEPS, 29)
        or pulses.dtype != np.float64
        or pulses[0].any()
        or not np.isfinite(pulses).all()
        or file_sha256(history / "pulses.npy") != manifest["history"]["pulses.npy"]
    ):
        raise ArithmeticError("Changed APG updates")
    apg.install(actor, pulses[-1])
    _, margin = fit.publish(output, teacher, actor, xml, manifest["deploy"])
    checkpoint = file_sha256(output / "train/checkpoint.json")
    if (
        checkpoint != manifest["checkpoint_sha256"]
        or file_sha256(source / "frozen.json") != digest
        or validate(parent, source, finish=finish) != manifest
    ):
        raise ValueError("Different policy after export")
    result = dict(
        kind=manifest["kind"],
        simulation_only=True,
        frozen=digest,
        deploy=manifest["deploy"],
        checkpoint_sha256=checkpoint,
        rebuilt=rebuild,
        remeasured=remeasure,
        windows=len(rows),
        command_margin=margin,
        history=fit.hashes(history),
    )
    write_json(output / "training.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--parent", type=Path, help="Refine the release from this pickup controller"
    )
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
    torch.set_num_threads(1)
    print(run(**vars(parser.parse_args()))["checkpoint_sha256"])
