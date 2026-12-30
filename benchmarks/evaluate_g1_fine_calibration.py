"""Replay the development split and the retained wrist correction.

Use the fine-step labels recorded before the aim fit. The selection
estimate adds pulses to the teacher commands in double precision and
rounds once. Verify the deployed ONNX separately on both solver clocks.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fit_g1_fine_contact as fit
import g1_substep_release as rs
import g1_substep_trials as trials
import numpy as np
from evaluate_g1_fine_contact import select
from g1_lift_storage import bundle_identity, verify_samples
from g1_pressure_loss import centered_clearance

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def score(x):
    err = np.linalg.norm(x["target"] - x["crossing"], axis=-1) * 1e3
    gap = (
        centered_clearance(x["apex_m"], x["horizontal_velocity"])[0] * 1e3
        - x["shift"][:, 0]
    )
    return np.column_stack((err, gap, x["demand"].max(axis=-1)))


def summary(values):
    a, b, d = values.T
    if not len(a) or not np.isfinite(values).all():
        raise ArithmeticError("Invalid development measurements")
    return dict(
        shots=len(a),
        saturated=int((d >= 1).sum()),
        peak=float(d.max()),
        close=int((d > 0.99).sum()),
        mean=float(a.mean()),
        risk=int((a >= b).sum()),
    )


def retained(samples, info, xml, aimed, actor):
    """Use the same 55 training shots for zero, full and deployed corrections."""
    worlds = fit.follow_up(xml, aimed, samples, info, "wrist", ContactPrograms())
    scores = []
    for world in worlds:
        world.commands = rs.commands(actor, world.rows)
        _, values = world.evaluate(
            np.zeros((rs.WINDOW, 29)), np.zeros((rs.WINDOW, 29, 0)), linearize=False
        )
        scores.append(values)
    return rs.summary(np.vstack(scores))


def run(finger, aimed_bundle, output, workers):
    folder = finger / "finer"
    samples = folder / "samples"
    frozen = fit.read(folder / "frozen.json")
    if (
        workers < 1
        or frozen["samples"] != file_sha256(samples / "run.json")
        or frozen["history"] != fit.hashes(folder / "history")
    ):
        raise ValueError("Invalid calibration or worker count")
    info = fit.read(samples / "run.json")
    if bundle_identity(aimed_bundle) != info["aimed"]:
        raise ValueError("Mismatched pre-wrist actor")
    for key, digest in info["files"].items():
        verify_samples(samples / key, digest)
    actor = Deployment(select(finger, 2))
    aimed = Deployment(aimed_bundle)
    xml = folder / "deploy/court.xml"
    grids = {}
    keys = []
    for tag in ("profiles", "additional"):
        p = samples / tag
        record = fit.read(p / "run.json")
        if record["source"] != info["labels"]:
            raise ValueError("Mismatched launch labels")
        grids[tag] = np.load(p / "launch.npy", mmap_mode="r", allow_pickle=False)
        keys.extend(
            (tag, i, f)
            for i, (split, _, _, f) in enumerate(record["cases"])
            if split == "development"
        )
    wrist = folder / "history/wrist"
    hist = np.load(wrist / "pulses.npy", allow_pickle=False)
    choices = fit.read(wrist / "selection.json")["selection"]

    def measure(key):
        tag, i, f = key
        rows = grids[tag][i]
        m = rs.native_model(xml, rows, f)

        def actual(u):
            return score(trials.measure(m, rows["state"], u, f, rows.copy()))

        deployed = actual(rs.commands(actor, rows))
        predictions = None
        if f == 4:
            u = rs.commands(aimed, rows)
            predictions = np.stack(
                [
                    actual((u + c["gain"] * hist[c["step"]]).astype(np.float32))
                    for c in choices
                ]
            )
        return score(rows), deployed, predictions

    with ThreadPoolExecutor(max_workers=workers) as pool:
        measured = list(pool.map(measure, keys))
    candidates = np.concatenate(
        [pred for _, _, pred in measured if pred is not None], axis=1
    )
    for c, x in zip(choices, candidates, strict=True):
        if any(c[k] != v for k, v in summary(x).items()):
            raise ValueError("Different development sweep")
    results = {}
    for factor in (2, 4):
        batch = [r for r, key in zip(measured, keys, strict=True) if key[2] == factor]
        results[str(factor)] = {
            name: summary(np.vstack([x[k] for x in batch]))
            for k, name in enumerate(("initial", "deployed"))
        }
    training = retained(samples, info, xml, aimed, actor)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(
        output / "scores.npz",
        initial=np.stack([v[0] for v in measured]),
        deployed=np.stack([v[1] for v in measured]),
        candidates=candidates,
    )
    report = dict(
        kind="g1-fine-development",
        frozen=file_sha256(folder / "frozen.json"),
        cases=keys,
        selection=choices,
        training=training,
        summary=results,
        columns=["radial_mm", "centered_margin_mm", "peak_release_demand"],
        scores=file_sha256(output / "scores.npz"),
    )
    write_json(output / "run.json", report)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("finger", "aimed_bundle", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    print(run(**vars(parser.parse_args())))
