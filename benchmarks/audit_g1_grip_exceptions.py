"""Inspect flagged wrist and fingertip cases alongside the parent on the court.

Use every native incoming pose, including the motor queue through the end
of recovery. Times in this report start at reset. A duration counts sampled
solver intervals, without interpolation of sub-step crossing times.
"""

import argparse
from pathlib import Path

import audit_g1_fine_grip_surface as surface
import evaluate_g1_hold as hold
import g1_fine_grip_cases as cases
import g1_wrist_mesh as wrist
import numpy as np
from g1_foot_load import END
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def span(mask, factor):
    """Return half-open contact intervals, with each sampled interval counted once."""
    if mask.ndim != 1 or mask.dtype != bool or not len(mask) or factor not in (2, 4):
        raise ValueError("Expected a complete fine contact clock")
    cuts = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    dt = 2.0 / factor
    ms = (cuts[:, 1] - cuts[:, 0]) * dt
    return dict(
        duration_ms=float(ms.sum()),
        longest_ms=float(ms.max(initial=0)),
        intervals_ms=(cuts * dt).tolist(),
    )


def contacts(gap, guard, factor):
    if (
        gap.shape != guard.shape
        or gap.ndim != 2
        or gap.shape[1] != len(SIDES)
        or not len(gap)
        or not np.isfinite(gap).all()
        or not np.isfinite(guard).all()
        or guard.min() < 0
    ):
        raise ValueError("Expected synchronized signed gaps and nonnegative loads")
    i, j = np.unravel_index(gap.argmin(), gap.shape)
    overlap = gap < 0
    loaded = guard > 1.0e-6
    return dict(
        min_mm=float(gap[i, j]),
        at_ms=float(i * 2 / factor),
        side=SIDES[j],
        peak_n=float(guard.max()),
        overlap=span(overlap.any(1), factor),
        load=span(loaded.any(1), factor),
        unsupported_overlap=span((overlap & ~loaded).any(1), factor),
    )


def summarize(records):
    def group(label):
        rows = [r[label] for r in records]
        return dict(
            shots=len(rows),
            overlap=sum(r["min_mm"] < 0 for r in rows),
            loaded=sum(r["peak_n"] > 1.0e-6 for r in rows),
            deepest_mm=min(r["min_mm"] for r in rows),
            peak_n=max(r["peak_n"] for r in rows),
            max_overlap_ms=max(r["overlap"]["duration_ms"] for r in rows),
            longest_ms=max(r["overlap"]["longest_ms"] for r in rows),
            max_load_ms=max(r["load"]["duration_ms"] for r in rows),
            made=sum(r["shot"]["made"] for r in rows),
            swishes=sum(r["shot"]["swish"] for r in rows),
            saturation=sum(r["shot"]["saturated_ms"] > 0 for r in rows),
            recontact=sum(r["shot"]["guide_recontacts"] > 0 for r in rows),
            weak_six=sum(r["shot"]["hold"]["six_n"] <= hold.THRESHOLD_N for r in rows),
            weak_pair=sum(
                r["shot"]["hold"]["pair_n"] <= hold.THRESHOLD_N for r in rows
            ),
        )

    return {label: group(label) for label in ("before", "after", "shorter")}


def run(model, parent, scan, output, *, g1=None, study="validation"):
    src = file_sha256(model / "frozen.json")
    lock = cases.read(model / "frozen.json")
    if (
        lock["kind"] not in ("g1-fine-grip", "g1-fine-margin")
        or lock["simulation_only"] is not True
        or lock["deploy"] != bundle_identity(model / "deploy")
        or lock["teacher"] != bundle_identity(parent / "deploy")
        or lock["parent"] != file_sha256(parent / "frozen.json")
    ):
        raise ValueError("Changed fine grip deployment or parent")
    if study == "fresh":
        from compare_g1_grip_latency import fresh

        keys = fresh()
    elif study == "validation":
        keys = cases.sample([], validation=True)
    else:
        raise ValueError("Unknown pressure study")
    scores = cases.load(scan, keys, lock["deploy"], with_launch=False)
    flags = hold.failures(scores)
    selected = np.argwhere(np.logical_or.reduce(list(flags.values())))
    if not len(selected):
        raise ValueError("No flagged shots")
    old = Deployment(parent / "deploy")
    new = Deployment(model / "deploy")
    m = visual_model(g1, 80, 60, form="adaptive", distal_capsules=HandFit.RUBBER)
    meshes = [wrist.Wrist(m, s) for s in SIDES]
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for i, j in selected.tolist():
        key = keys[i]
        f = key[-1]
        base = surface.condition(key, j)
        rec = dict(
            index=i,
            slot=j,
            case=key,
            trial=base,
            flags=[k for k, v in flags.items() if v[i, j]],
        )
        arrays = {}
        for name, actor in (("before", old), ("after", new), ("shorter", new)):
            trial = dict(base)
            if name == "shorter":
                trial["delay"] = min(trial["delay"], 4)
            result, trace = surface.shot(actor, trial, f)
            end = (END + trial["delay"]) * f
            centers = wrist.from_poses(m, trace.states[:end])
            gap = np.column_stack(
                [
                    w.nearest(centers[None, :, k], trial["radius"], full=True)[0][0]
                    for k, w in enumerate(meshes)
                ]
            )
            guard = trace.guard_peak_n[:end]
            contact = contacts(gap, guard, f)
            if result["peak_guard_n"] != contact["peak_n"]:
                raise ValueError("Unmeasured guard contact after recovery")
            if name == "after":
                check(contact, result, scores[i, j], trial["delay"])
            rec[name] = dict(**contact, shot=result, delay=trial["delay"])
            arrays[name + "_gap_mm"] = gap
            arrays[name + "_guard_n"] = guard
        file = output / f"pair-{i:03d}-{j:02d}.npz"
        np.savez_compressed(file, **arrays)
        records.append(dict(rec, data=file.name, sha256=file_sha256(file)))
        print(
            i,
            j,
            *(round(rec[k]["min_mm"], 5) for k in ("before", "after", "shorter")),
            flush=True,
        )
    if (
        src != file_sha256(model / "frozen.json")
        or lock["deploy"] != bundle_identity(model / "deploy")
        or lock["teacher"] != bundle_identity(parent / "deploy")
    ):
        raise ValueError("Changed deployment during replay")
    report = dict(
        kind="g1-grip-exceptions",
        study=study,
        simulation_only=True,
        frozen=src,
        parent=lock["parent"],
        source=file_sha256(scan / "values.npy"),
        sides=list(SIDES),
        end_motor_tick=END,
        proposal_max_ticks=4,
        records=records,
        summary=summarize(records),
    )
    write_json(output / "run.json", report)
    return report["summary"]


def check(contact, result, row, delay):
    np.testing.assert_allclose(
        [
            contact["min_mm"],
            contact["peak_n"],
            contact["at_ms"],
            result["hold"]["six_n"],
            result["hold"]["pair_n"],
            result["hold"]["index_n"],
            result["hold"]["middle_n"],
            result["free_radial_cm"] * 10,
        ],
        [
            row["shell_mm"],
            row["guard_n"],
            (row["shell_tick"] + delay) * 2,
            row["six_n"],
            row["pair_n"],
            row["index_n"],
            row["middle_n"],
            row["error_mm"],
        ],
        atol=1.0e-5,
        rtol=0,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "parent", "scan", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--g1", type=Path)
    cli.add_argument("--study", choices=("validation", "fresh"), default="validation")
    print(run(**vars(cli.parse_args())))
