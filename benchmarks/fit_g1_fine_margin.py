"""Reproduce the additional G1 wrist margin on the fixed two-clock court.

The reference inputs are native windows from the frozen clearance actor
with the 0.90 mm approach ramp enabled. Their first two decisions use
30 and 45 measured angles. No delay label enters the policy.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fit_g1_fine_contact as fit
import g1_fine_grip_apg as apg
import g1_fine_grip_cases as cases
import g1_fine_grip_training as training
import numpy as np
import torch
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.wrist_clearance import DURATION
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def validate(finger, source, rebuild):
    parent = finger / "clearance"
    cfg = fit.read(source / "frozen.json")
    stage = "history" if rebuild else "inputs"
    if (
        cfg.get("kind") != "g1-fine-margin"
        or cfg.get("simulation_only") is not True
        or cfg.get("control_period_us") != 2000
        or cfg.get("integration_us") != [1000, 500]
        or file_sha256(parent / "frozen.json") != cfg["parent"]
        or fit.read(parent / "frozen.json")["deploy"] != cfg["teacher"]
        or bundle_identity(parent / "deploy") != cfg["teacher"]
        or cfg["teacher"]["court.xml"] != cfg["deploy"]["court.xml"]
        or type(cfg["epoch"]) is not int
        or not 1 <= cfg["epoch"] <= 4
        or not cfg[stage]
        or cfg[stage] != fit.hashes(source / stage)
    ):
        raise ValueError("Different wrist experiment or parent")
    return cfg


def samples(finger, inputs):
    keys = cases.schedule(finger / "finer", "development")
    selection = fit.read(inputs / "selection.json")["cases"]
    if not all(0 <= i < len(keys) and tuple(k) == keys[i] for i, k, _ in selection):
        raise ValueError("Unmatched margin training profiles")
    coords = training.indices([(k, slots) for i, k, slots in selection], keys)
    with np.load(inputs / "samples.npz", allow_pickle=False) as z:
        data = dict(z)
    if (
        not data
        or any(len(v) != len(coords[0]) for v in data.values())
        or data["gain"].shape != (len(coords[0]), DURATION)
        or not np.isfinite(data["gain"]).all()
        or np.any((data["gain"] < 0) | (data["gain"] > 1.0 + 1e-12))
    ):
        raise ValueError("Invalid gain or incomplete observations")
    np.testing.assert_array_equal(data["factor"], [keys[i][-1] for i in coords[0]])
    for row, (i, j) in zip(data["launch"], zip(*coords, strict=True), strict=True):
        t = cases.trial(keys[i])
        for field, v in dict(
            lag=t.delay[j],
            offset=t.positions[j],
            target=t.targets[j],
            shift=t.shift,
            dynamic=t.dynamics,
        ).items():
            np.testing.assert_array_equal(row[field], v)
    return data


def optimize(xml, data, initial, pool):
    """Fit a bounded residual, tapering the basis near the pulse limit."""
    programs = apg.ContactPrograms()
    meshes = apg.shell.visible(None)
    shots = [
        apg.Pickup(xml, {k: v[i] for k, v in data.items()}, programs, meshes)
        for i in range(len(data["factor"]))
    ]
    basis = apg.wrist_basis()
    scale = np.clip((0.029 - abs(initial)) / 0.011, 0, 1)
    basis[:, 15:] *= scale[..., None]
    # The final launch already uses a strict bound for the combined pulse.
    z = np.zeros(basis.shape[-1])
    waves = [basis @ z]
    hist = []
    for i in range(4):
        cost, a = apg.lift.evaluate(pool, shots, z, initial, True, basis)
        if i == 0:
            print("start", a, flush=True)
            hist.append(a)
        step, _ = cost.solve(len(shots) * max(3.0e6, 18.0e6 * 0.58**i))
        del cost
        for frac in (1.0, 0.67, 0.42, 0.25, 0.125, 0.0625, 0.03125):
            y = z + frac * step
            w = basis @ y
            if abs(initial + w[:, 15:]).max() > 0.0399 or abs(w).max() > 0.014:
                continue
            try:
                _, b = apg.lift.evaluate(pool, shots, y, initial, False, basis)
            except apg.UnsupportedContact:
                continue
            if (
                b["loss"] < a["loss"]
                and b["sat"] <= a["sat"]
                and b["weak"] <= a["weak"]
            ):
                hist.append({**b, "fraction": frac})
                waves.append(w)
                z = y
                print("step", i + 1, frac, b, flush=True)
                break
        else:
            break
    waves = np.stack(waves)
    return hist, waves, apg.lift.audit(shots, waves)


def run(finger, output, workers=1, *, source=None, rebuild=False):
    if type(workers) is not int or workers <= 0:
        raise ValueError("Expected positive worker count")
    if source is None:
        source = finger / "margin"
    parent = finger / "clearance"
    digest = file_sha256(source / "frozen.json")
    cfg = validate(finger, source, rebuild)
    teacher = Deployment(parent / "deploy")
    actor = fit.load_actor(teacher, parent / "train/checkpoint.json")
    gate = actor.palm_feedback.avoidance
    if gate is None or gate.margin_mm is not None:
        raise ValueError("Expected a single new approach ramp")
    initial = gate.pulse.detach().numpy().copy()
    gate.enable_margin()
    actor.requires_grad_(False)
    xml = parent / "deploy/court.xml"
    output.mkdir(parents=True, exist_ok=False)
    history = source / "history"
    if not rebuild:
        data = samples(finger, source / "inputs")
        history = output / "history"
        with ThreadPoolExecutor(max_workers=workers) as pool:
            training.record(history, optimize(xml, data, initial, pool))
    waves = np.load(history / "pulses.npy", allow_pickle=False)
    if (
        waves.shape != (1 + cfg["epoch"], DURATION, 29)
        or not np.isfinite(waves).all()
        or np.any(waves[0])
        or np.any(waves[:, :, :15])
        or np.max(abs(waves)) > 0.014
        or np.max(abs(waves[:, :, 15:] + initial)) > 0.0399
    ):
        raise ValueError("Invalid wrist margin updates")
    wave = waves[-1].copy()
    wave[:, 15:] += initial
    apg.install(actor, wave, wrist=True)
    _, margin = fit.publish(output, teacher, actor, xml, cfg["deploy"])
    if (
        cfg["checkpoint_sha256"] != file_sha256(output / "train/checkpoint.json")
        or file_sha256(source / "frozen.json") != digest
        or cfg != validate(finger, source, rebuild)
    ):
        raise ValueError("Changed margin checkpoint")
    result = dict(
        kind=cfg["kind"],
        simulation_only=True,
        frozen=digest,
        deploy=cfg["deploy"],
        rebuilt=rebuild,
        command_margin=margin,
        checkpoint_sha256=cfg["checkpoint_sha256"],
        history=fit.hashes(history),
    )
    write_json(output / "training.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--source", type=Path)
    torch.set_num_threads(1)
    print(run(**vars(parser.parse_args()))["checkpoint_sha256"])
