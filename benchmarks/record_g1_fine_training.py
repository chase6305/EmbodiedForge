"""Recover individual G1 APG iterates with their original incoming states.

Each strip contains local, open-loop training windows from one reset. The
deployed, closed-loop court replay is recorded and scored separately.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.motion import CUP_END, place
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# The recorded pickup clips end before command 170. Readers can validate the
# original format without importing torch, CasADi or the contact optimizer.
PICKUP_STOP = 170

# A wrist contact on a smaller ball, an unloaded supporting finger, a
# shorter queue near the casing, and a low-load right middle finger during lift.
EXAMPLES = {
    "delay": ("undersize", 762, 2, 12),
    "pressure": ("diagonal", 222, 4, 10),
    "near": ("recessed", 228, 4, 12),
    "release": ("delayed", 190, 2, 10),
    "finish": ("delayed", 190, 2, 10),
}


def locate(inputs, stage):
    if stage in ("release", "finish"):
        rows = json.loads((inputs / "selection.json").read_bytes())["cases"]
    else:
        groups = json.loads((inputs / "windows.json").read_bytes())["pickup"]
        rows = [(key, j) for key, js in groups for j in js]
    if not rows or any(key[2] != "train" for key, _ in rows):
        raise ValueError("Expected APG training resets")
    found = [
        (i, key, j)
        for i, (key, j) in enumerate(rows)
        if (*key[3:], j) == EXAMPLES[stage]
    ]
    if len(found) != 1:
        raise ValueError("Expected one original training exposure")
    i, key, j = found[0]
    with np.load(inputs / "samples.npz", allow_pickle=False) as archive:
        sample = {name: values[i].copy() for name, values in archive.items()}
    return key, j, len(rows), sample


def one_window(stage, inputs, history, xml, programs, meshes):
    import audit_g1_fine_grip_surface as surface
    import g1_fine_delay as pickup
    import g1_fine_traction as release
    import g1_wrist_mesh as wrist

    if pickup.DELAY_STOP != PICKUP_STOP:
        raise ValueError("Different pickup training interval")
    key, slot, count, sample = locate(inputs, stage)
    trial = surface.condition(tuple(key), slot)
    spot, _ = surface.court.parameters(trial)
    f = key[-1]
    start = release.FIRST if stage in ("release", "finish") else pickup.DELAY_START
    delay = trial["delay"]
    dt = DT / f
    time0 = DT * (start + delay)
    np.testing.assert_allclose(sample["state"][0], time0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        sample["launch"]["target"], spot.target, atol=1e-12, rtol=0
    )
    if int(sample["factor"]) != f or sample["launch"]["lag"] != delay:
        raise ValueError("Wrong training clock or motor queue")
    if stage in ("release", "finish"):
        world = release.Release(xml, sample, f, programs)
        sensor = world.tangent
        gain = 1.0
    else:
        cls = {
            "delay": pickup.Wrist,
            "pressure": pickup.SupportPressure,
            "near": pickup.Pressure,
        }[stage]
        world = cls(xml, sample, programs, meshes)
        sensor = world.pad
        gain = world.gain
    m = world.sim.model
    radius = float(m.geom("ball").size[0])
    if abs(radius - trial["radius"]) > 1e-12:
        raise ValueError("Changed training ball")
    history_rows = json.loads((history / "history.json").read_bytes())["history"]
    waves = np.load(history / "pulses.npy", allow_pickle=False)
    if waves[0].any() or len(waves) < 2 or not np.isfinite(waves).all():
        raise ValueError("Invalid APG training history")
    arrays = []
    reports = []
    # This is the fixed support interval used in the pickup objective, which
    # can start after the first sample of this local APG window.
    support = (
        None
        if stage in ("release", "finish")
        else (int(sample["lo"]), int(sample["hi"]))
    )
    for i, (pulse, report) in enumerate(zip(waves, history_rows, strict=True)):
        targets = (sample["ctrl"] + gain * pulse).repeat(f, axis=0)
        trace = world.sim.forward(sample["state"][1:], targets)
        contact = sensor.measure(trace)
        states = trace.states[:-1]
        poses = np.stack([place(q[:43], spot) for q in states])
        centers = wrist.from_poses(m, states)
        pairs = [
            mesh.nearest(centers[None, :, j], radius, full=True)
            for j, mesh in enumerate(meshes)
        ]
        housing = np.column_stack([gap[0] for gap, _ in pairs])
        witnesses = np.stack([p[0] for _, p in pairs], axis=1)
        tips = contact.tip_normal_n
        right = tips[:, 1, :2]
        speed = np.linalg.norm(contact.slip_m_s[:, 1, :2], axis=-1) * 1000
        # Only count the part of the push in this local release window.
        stop = release.PUSH_END * f if stage in ("release", "finish") else len(right)
        sliding = np.cumsum(np.where(right > THRESHOLD_N, speed * dt, 0.0), axis=0)
        minimum = right[:stop].min()
        six = None if support is None else float(tips[slice(*support)].min())
        if stage in ("release", "finish"):
            if (
                minimum < report["min_pair"] - 1e-6
                or sliding[stop - 1].max() > report["max_travel"] + 1e-6
            ):
                raise ArithmeticError("Unmatched release window")
        elif (
            housing.min() < report["min_shell"] - 1e-6 or six < report["min_six"] - 1e-6
        ):
            raise ArithmeticError("Unmatched pickup window")
        reports.append(
            dict(
                update=i,
                aggregate=report,
                min_pair_n=float(minimum),
                min_six_n=six,
                wrist_mm=float(housing.min()),
                through_push_mm=float(sliding[stop - 1].max()),
            )
        )
        arrays.append(
            dict(
                poses=poses,
                tips=tips,
                guide=contact.hand_n[:, 0],
                shell=housing,
                local=witnesses,
                distance=sliding,
                speed=speed,
            )
        )
    data = {name: np.stack([row[name] for row in arrays]) for name in arrays[0]}
    meta = dict(
        case=key,
        slot=slot,
        windows=count,
        trial=trial,
        dt_ms=dt * 1000,
        first_tick=start,
        first_ms=time0 * 1000,
        steps=reports,
        stop=stop,
        support=support,
    )
    return meta, data


def record(model, output, stages):
    import fit_g1_fine_contact as fit
    import g1_shell_loss as shell

    from embodiedforge.basketball.contact_tangent import ContactPrograms

    frozen = model / "frozen.json"
    manifest = fit.read(frozen)
    sha = file_sha256(frozen)
    if (
        manifest["simulation_only"] is not True
        or manifest["deploy"] != fit.identity(model / "deploy")
        or manifest["inputs"] != fit.hashes(model / "inputs")
        or manifest["history"] != fit.hashes(model / "history")
    ):
        raise ValueError("Changed APG history, training data or graph")
    if manifest["kind"] == "g1-fine-traction":
        names = ("release",)
    elif manifest["kind"] == "g1-fine-finish":
        names = ("finish",)
    elif manifest["kind"] == "g1-fine-delay":
        names = tuple(manifest["epochs"])
    else:
        raise ValueError("Unknown APG controller")
    if (
        not stages
        or len(set(stages)) != len(stages)
        or any(name not in names or name not in EXAMPLES for name in stages)
    ):
        raise ValueError("Unexpected stage for this controller")
    programs = ContactPrograms()
    meshes = shell.visible(None)
    output.mkdir(parents=True, exist_ok=False)
    details = {}
    for name in stages:
        subdir = "." if name in ("release", "finish") else name
        meta, arrays = one_window(
            name,
            model / "inputs" / subdir,
            model / "history" / subdir,
            model / "deploy/court.xml",
            programs,
            meshes,
        )
        path = output / (name + ".npz")
        np.savez_compressed(path, **arrays)
        details[name] = dict(**meta, sha256=file_sha256(path))
        print(name, meta["case"], meta["slot"], len(meta["steps"]), flush=True)
    if file_sha256(frozen) != sha:
        raise ValueError("Changed policy during training replay")
    write_json(
        output / "run.json",
        dict(kind="g1-apg-windows", simulation_only=True, frozen=sha, stages=details),
    )


def load(folder):
    doc = json.loads((folder / "run.json").read_bytes())
    if (
        doc["kind"] != "g1-apg-windows"
        or doc["simulation_only"] is not True
        or not doc["stages"]
    ):
        raise ValueError("Expected individual training windows")
    out = {}
    for name, meta in doc["stages"].items():
        if name not in EXAMPLES or (*meta["case"][3:], meta["slot"]) != EXAMPLES[name]:
            raise ValueError("Unexpected APG window")
        path = folder / (name + ".npz")
        if file_sha256(path) != meta["sha256"]:
            raise ValueError("Changed training window")
        with np.load(path, allow_pickle=False) as z:
            a = dict(z)
        n = len(meta["steps"])
        f = meta["case"][-1]
        start, end = (
            (grip.READOUT + 1, CUP_END)
            if name in ("release", "finish")
            else (grip.PREPARED_SUPPORT.feedback_start, PICKUP_STOP)
        )
        if meta["first_tick"] != start:
            raise ValueError("Changed start of the APG window")
        t = (end - start) * f
        dims = dict(
            poses=(43,),
            tips=(2, 3),
            guide=(),
            shell=(2,),
            local=(2, 3),
            distance=(2,),
            speed=(2,),
        )
        support = meta["support"]
        if name in ("release", "finish"):
            if support is not None:
                raise ValueError("Unexpected pickup support span during release")
        elif (
            not isinstance(support, list)
            or len(support) != 2
            or not (0 <= support[0] < support[1] <= t)
        ):
            raise ValueError("Unmatched six-tip support span")
        if (
            meta["case"][2] != "train"
            or n < 2
            or meta["dt_ms"] != 1000 * DT / f
            or set(a) != set(dims)
            or any(
                a[k].shape != (n, t, *s) or not np.isfinite(a[k]).all()
                for k, s in dims.items()
            )
            or not np.all(a["poses"][:, 0] == a["poses"][0, 0])
            or (np.diff(a["distance"], axis=1) < 0).any()
        ):
            raise ValueError("Invalid or unmatched training samples")
        out[name] = (meta, a)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("stages", nargs="+", choices=tuple(EXAMPLES))
    args = p.parse_args()
    record(**vars(args))
    load(args.output)
