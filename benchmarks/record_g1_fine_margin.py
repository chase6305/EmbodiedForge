"""Save native pairs for the G1 earlier-wrist-avoidance replay.

The local training pair changes only its fitted pulse. Every court pair
runs the original and expanded wrist policies from one identical reset.
Time zero on every trace is the reset, including the motor queue.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from embodiedforge.basketball.motion import place
from embodiedforge.basketball.replay import _ring_gap, actuator_demand
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

TRIALS = {
    "separate": (119, 26, 1),
    "guard": (197, 12, 0),
    "limit": (173, 18, 1),
    "hoop": (193, 21, 1),
    "support": (133, 23, 1),
    "rim": (129, 2, 1),
}


def training(folder):
    import audit_g1_fine_grip_surface as surface
    import g1_fine_grip_apg as apg
    import g1_fine_grip_cases as cases

    selections = cases.read(folder / "inputs/selection.json")["cases"]
    i, key, slots = selections[0]
    j = slots[0]
    if key[2] != "train" or key[-1] != 4:
        raise ValueError("Unexpected APG selection")
    trial = surface.condition(tuple(key), j)
    spot, _ = surface.court.parameters(trial)
    with np.load(folder / "inputs/samples.npz", allow_pickle=False) as z:
        sample = {k: v[0] for k, v in z.items()}
    world = apg.Pickup(
        folder / "deploy/court.xml",
        sample,
        apg.ContactPrograms(),
        apg.shell.visible(None),
    )
    model = world.sim.model
    np.testing.assert_allclose(
        spot.target, sample["launch"]["target"], atol=1e-12, rtol=0
    )
    start = 2 * (46 + trial["delay"])
    np.testing.assert_allclose(start, sample["state"][0] * 1000, atol=1e-6, rtol=0)
    pulses = np.load(folder / "history/pulses.npy", allow_pickle=False)
    history = cases.read(folder / "history/history.json")["history"]
    details = []
    arrays = []
    for step, (wave, report) in enumerate(zip(pulses, history, strict=True)):
        u = (world.ctrl + wave * world.gain).repeat(world.factor, axis=0)
        trace = world.sim.forward(world.x, u)
        ratio = (
            np.abs(actuator_demand(model, trace.states, u))
            / model.actuator_forcerange[:, 1]
        )
        if ratio.max() > report["max_effort"] + 1.0e-9:
            raise ArithmeticError("Unexpected APG motor demand")
        tips = world.pad.measure(trace).tip_normal_n
        details.append(dict(update=step, peak=float(ratio.max()), group=report))
        if step not in (0, len(pulses) - 1):
            continue
        arrays.append(
            dict(
                poses=np.stack([place(x[:43], spot) for x in trace.states[:-1]]),
                signal=ratio[:, 28] * 100.0,
                extra=tips.min(axis=(1, 2)),
            )
        )
    np.testing.assert_allclose(
        arrays[0]["signal"].max(), 100 * history[0]["max_effort"], atol=1.0e-6, rtol=0
    )
    meta = dict(
        index=i,
        slot=j,
        case=key,
        trial=trial,
        side=1,
        start_ms=start,
        details=details,
        joint=model.actuator(28).name,
        size=sum(len(js) for _, _, js in selections),
    )
    return meta, arrays


def court_pairs(finger, folder, g1):
    import audit_g1_fine_grip_surface as surface
    import audit_g1_grip_exceptions as audit
    import compare_g1_fine_margin as paired
    import g1_wrist_mesh as wrist

    from embodiedforge.basketball.arena import visual_model
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.hand_geometry import HandFit
    from embodiedforge.basketball.scene import SIDES

    cohorts = {
        study: paired.cohort(finger, folder, folder / "pressure" / study, study)
        for study in ("validation", "fresh")
    }
    a, b = Deployment(finger / "clearance/deploy"), Deployment(folder / "deploy")
    m = visual_model(g1, 80, 60, form="adaptive", distal_capsules=HandFit.RUBBER)
    meshes = [wrist.Wrist(m, s) for s in SIDES]
    for label, (i, j, side) in TRIALS.items():
        study = "fresh" if label in ("support", "rim") else "validation"
        keys, old, new, _ = cohorts[study]
        key = keys[i]
        f = key[-1]
        if f != 4:
            raise ValueError("Unexpected presentation clock")
        trial = surface.condition(key, j)
        arrays = []
        details = []
        for actor, reference in [(a, old), (b, new)]:
            result, trace = surface.shot(actor, trial, f)
            stop = (audit.END + trial["delay"]) * f
            centers = wrist.from_poses(m, trace.states[:stop])
            gap = np.column_stack(
                [
                    w.nearest(centers[None, :, k], trial["radius"], full=True)[0][0]
                    for k, w in enumerate(meshes)
                ]
            )
            load = trace.guard_peak_n[:stop]
            stats = audit.contacts(gap, load, f)
            audit.check(stats, result, reference[i, j], trial["delay"])
            details.append(dict(shot=result, wrist=stats, release=int(trace.release)))
            if label in ("hoop", "rim"):
                poses = trace.states[:-1, :43]
                signal = _ring_gap(poses[:, 36:39], trial["radius"]) * 1000
                extra = poses[:, 38]
            elif label == "support":
                poses = trace.states[:stop, :43]
                tips = trace.distal_n[:stop, :, :3]
                signal = tips.min(axis=(1, 2))
                extra = tips.sum(axis=(1, 2))
                details[-1]["weakest"] = tips.reshape(stop, 6).argmin(axis=1).tolist()
            else:
                poses = trace.states[:stop, :43]
                signal = gap[:, side]
                extra = load[:, side]
            arrays.append(dict(poses=poses, signal=signal, extra=extra))
        yield (
            label,
            (
                dict(
                    study=study,
                    index=i,
                    slot=j,
                    case=key,
                    trial=trial,
                    side=side,
                    start_ms=0,
                    details=details,
                ),
                arrays,
            ),
        )


def save(finger, folder, output, *, g1=None):
    import compare_g1_fine_margin as paired
    import torch

    torch.set_num_threads(1)
    parent, cfg = paired.setup(finger, folder)
    frozen = file_sha256(folder / "frozen.json")
    for directory in ("inputs", "history"):
        for key, expected in cfg[directory].items():
            if file_sha256(folder / directory / key) != expected:
                raise ValueError("Changed margin training material")
    output.mkdir(parents=True, exist_ok=False)
    pairs = dict(training=training(folder), **dict(court_pairs(finger, folder, g1)))
    results = {}
    for name, (meta, streams) in pairs.items():
        f = output / (name + ".npz")
        np.savez_compressed(
            f,
            **{
                field: np.stack([a[field] for a in streams])
                for field in ("poses", "signal", "extra")
            },
        )
        results[name] = dict(**meta, sha256=file_sha256(f))
        print(
            name,
            meta["index"],
            meta["slot"],
            [
                tuple(round(float(fn(c["signal"])), 5) for fn in [np.min, np.max])
                for c in streams
            ],
            flush=True,
        )
    if (
        file_sha256(folder / "frozen.json") != frozen
        or paired.setup(finger, folder)[1] != cfg
    ):
        raise ValueError("The margin policy changed while recording")
    write_json(
        output / "run.json",
        dict(
            kind="g1-margin-recording",
            simulation_only=True,
            dt_ms=0.5,
            control_ms=2,
            frozen=frozen,
            parent=file_sha256(parent / "frozen.json"),
            pairs=results,
        ),
    )


def load(folder):
    doc = json.loads((folder / "run.json").read_bytes())
    if (
        doc["kind"] != "g1-margin-recording"
        or doc.get("simulation_only") is not True
        or doc["dt_ms"] != 0.5
        or doc["control_ms"] != 2
        or set(doc["pairs"]) != {"training", *TRIALS}
    ):
        raise ValueError("Expected the synchronized wrist recording")
    arrays = {}
    for name, info in doc["pairs"].items():
        path = folder / (name + ".npz")
        if file_sha256(path) != info["sha256"]:
            raise ValueError("Changed paired frames")
        with np.load(path, allow_pickle=False) as data:
            streams = dict(data)
        frames = streams["poses"]
        if (
            frames.ndim != 3
            or frames.shape[0] != 2
            or frames.shape[2] != 43
            or not frames.shape[1]
            or info["case"][-1] != 4
            or any(streams[k].shape != frames.shape[:2] for k in ("signal", "extra"))
            or not all(np.isfinite(x).all() for x in streams.values())
            or not np.array_equal(frames[0, 0], frames[1, 0])
        ):
            raise ValueError("Unmatched poses or samples")
        arrays[name] = streams
    return doc, arrays


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for n in ("finger", "folder", "output"):
        cli.add_argument(n, type=Path)
    cli.add_argument("--g1", type=Path)
    args = cli.parse_args()
    save(**vars(args))
    load(args.output)
