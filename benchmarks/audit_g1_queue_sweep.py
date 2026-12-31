"""Check all warnings in a fixed-delay reserve study on the physical court.

Retain real index and middle fingertip forces. For any issue introduced
by the fixed delay, also sweep zero to ten commands on both clocks, with
the same slot of the original batch of encoder errors. Use only in simulation.
"""

import argparse
from pathlib import Path

import audit_g1_fine_grip_surface as surface
import audit_g1_grip_exceptions as audit
import compare_g1_grip_latency as queue
import g1_wrist_mesh as wrist
import numpy as np
from g1_lift_storage import bundle_identity, verify_samples

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import PUSH, RISE, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS, HandFit
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def selected(changes):
    rows = changes["any_failure"]
    indices = sorted(
        (i, j) for label in ("new", "both", "resolved") for i, j in rows[label]
    )
    if len(set(indices)) != len(indices):
        raise ValueError("Same shot appeared in multiple warning groups")
    introduced = {(i // 2, j) for i, j in rows["new"]}
    return indices, sorted(introduced)


def push(trace, delay, f):
    # Finger order on the court follows REGIONS, not the ordering in SUPPORT.
    right = trace.distal_n[:, SIDES.index("right")]
    two = right[:, [REGIONS.index(k) for k in ("index", "middle")]]
    missing = np.zeros(len(two), dtype=bool)
    part = slice((delay + RISE.start) * f, (delay + PUSH[1]) * f)
    missing[part] = two[part].min(axis=1) <= THRESHOLD_N
    return two, audit.span(missing, f)


def run(model, scan, output, *, g1=None):
    cfg = queue.cases.read(scan / "run.json")
    sha = file_sha256(model / "frozen.json")
    deploy = bundle_identity(model / "deploy")
    keys = queue.reserve()
    fixed = cfg["fixed_ticks"]
    if (
        cfg["kind"] != "g1-grip-latency"
        or cfg["simulation_only"] is not True
        or cfg["study"] != "reserve"
        or cfg["seed"] != queue.RESERVE_SEED
        or cfg["source"] != deploy
        or cfg["frozen"] != sha
        or type(fixed) is not int
        or not 0 <= fixed <= 10
        or [tuple(k) for k in cfg["cases"]] != keys
    ):
        raise ValueError("Expected paired reserve scores on a fixed command queue")
    scores = []
    for name, expected in zip(["before", "after"], cfg["scores"], strict=True):
        f = scan / (name + ".npy")
        verify_samples(f, expected)
        scores.append(np.load(f, allow_pickle=False, mmap_mode="r"))
    pair = queue.compare(keys, *scores, fixed)
    if any(pair[k] != cfg[k] for k in pair):
        raise ValueError("Invalid paired report")
    flagged, extra = selected(pair["changes"])
    actor = Deployment(model / "deploy")
    m = visual_model(g1, 80, 60, form="adaptive", distal_capsules=HandFit.RUBBER)
    meshes = [wrist.Wrist(m, s) for s in SIDES]
    output.mkdir(parents=True, exist_ok=False)
    results = {}

    def measure(i, j, delay):
        idx = f"{i}-{j}-{delay}"
        if idx in results:
            return results[idx]
        key = keys[i]
        f = key[-1]
        trial = dict(surface.condition(key, j), delay=delay)
        r, tr = surface.shot(actor, trial, f)
        end = (audit.END + delay) * f
        pts = wrist.from_poses(m, tr.states[:end])
        gap = np.column_stack(
            [
                mesh.nearest(pts[None, :, k], trial["radius"], full=True)[0][0]
                for k, mesh in enumerate(meshes)
            ]
        )
        contact = audit.contacts(gap, tr.guard_peak_n[:end], f)
        for a in scores:
            row = a[i, j]
            if delay == row["queue"]:
                audit.check(contact, r, row, delay)
        curve, miss = push(tr, delay, f)
        np.testing.assert_allclose(
            miss["duration_ms"], r["hold"]["pair_missing_ms"], atol=1.0e-10, rtol=0
        )
        file = output / (idx + ".npz")
        np.savez_compressed(
            file, tips_n=curve[:end], gap_mm=gap, guard_n=tr.guard_peak_n[:end]
        )
        results[idx] = dict(
            index=i,
            slot=j,
            case=key,
            delay=delay,
            shot=r,
            contact=contact,
            weak_pair=miss,
            file=file.name,
            sha256=file_sha256(file),
        )
        return results[idx]

    for k, j in extra:
        for i in (2 * k, 2 * k + 1):
            for t in range(11):
                row = measure(i, j, t)
                print(
                    i,
                    j,
                    t,
                    round(row["shot"]["hold"]["pair_n"], 6),
                    row["weak_pair"]["duration_ms"],
                    row["shot"]["swish"],
                    flush=True,
                )

    def summary(delays):
        group = [measure(i, j, t) for (i, j), t in zip(flagged, delays, strict=True)]
        return dict(
            shots=len(group),
            made=sum(r["shot"]["made"] for r in group),
            swish=sum(r["shot"]["swish"] for r in group),
            loaded=sum(r["contact"]["peak_n"] > 1e-6 for r in group),
            overlap=sum(r["contact"]["min_mm"] <= 0 for r in group),
            weak_pair=sum(r["weak_pair"]["duration_ms"] > 0 for r in group),
        )

    before = summary([int(scores[0][i, j]["queue"]) for i, j in flagged])
    after = summary([fixed] * len(flagged))
    if sha != file_sha256(model / "frozen.json") or deploy != bundle_identity(
        model / "deploy"
    ):
        raise ValueError("Policy changed during physical replay")
    write_json(
        output / "run.json",
        dict(
            kind="g1-reserve-queue-court",
            simulation_only=True,
            source=file_sha256(scan / "run.json"),
            frozen=sha,
            selected=flagged,
            swept=extra,
            fingers=["right_index", "right_middle"],
            sides=list(SIDES),
            before=before,
            after=after,
            records=results,
        ),
    )
    return before, after


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "scan", "output"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--g1", type=Path)
    print(run(**vars(cli.parse_args())))
