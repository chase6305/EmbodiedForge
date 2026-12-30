"""Replay a verified ONNX arena set and partition its loaded mesh samples by time."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from audit_g1_free_start import capture, capture_summary
from audit_g1_hands import LoadedMesh
from audit_g1_patches import PatchRays, merge_rays
from evaluate_g1_ball_transfer import rollout
from evaluate_g1_drive_transfer import replay_metrics

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import SETTLE, Spot
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    CAPSULE_COURTS,
    DISTAL_COURTS,
    DT,
    SIDES,
    ArmDynamics,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def phases(gaps, delay, index):
    """Align issued commands to when they actually reach the motor queue."""
    edges = [0, 1, SETTLE + delay, grip_history.START + delay, len(gaps)]
    if any(b <= a for a, b in zip(edges[:-1], edges[1:], strict=True)):
        raise ValueError("Incomplete timeline for the specified delay")
    result = {}
    for tag, a, b in zip(
        ("initial", "settle", "lift", "throw"), edges[:-1], edges[1:], strict=True
    ):
        gap = gaps[a:b]
        active = np.isfinite(gap)
        if not active.any():
            continue

        def extremum(fn, gap=gap, a=a):
            tick, side = np.unravel_index(fn(gap), gap.shape)
            return dict(
                mm=float(gap[tick, side]),
                tick=int(tick + a),
                side=SIDES[side],
                index=index,
            )

        result[tag] = dict(
            loaded_steps=int(active.sum()),
            positive_gap_steps=int((gap > 0).sum()),
            minimum=extremum(np.nanargmin),
            maximum=extremum(np.nanargmax),
        )
    return result


@lru_cache(maxsize=1)
def _context(bundle, g1):
    deployed = Deployment(bundle)
    return deployed, LoadedMesh(
        g1,
        middle_capsule=deployed.manifest["court_sha256"] in CAPSULE_COURTS,
        distal_capsules=DISTAL_COURTS.get(deployed.manifest["court_sha256"], False),
    )


def replay_trial(actor, index, row, version):
    """Replay the recorded draw, including its radius and encoder noise seed."""
    spec = dict(row["trial"])
    spot = Spot(**spec.pop("spot"))
    spec["dynamics"] = ArmDynamics(**spec["dynamics"])
    if "rubber" in spec:
        spec["rubber"] = RubberDynamics(**spec["rubber"])
    radius = spec.get("radius", BALL_RADIUS)
    shot, error = rollout(actor, spot, court="arena", **spec)
    if replay_metrics(shot, error, version) != row["current"]:
        raise ValueError(f"Replay mismatch on trial {index}")
    return shot, radius


def _measure(task):
    bundle, g1, index, row, patch_rays, version = task
    actor, mesh = _context(bundle, g1)
    shot, radius = replay_trial(actor, index, row, version)
    checker = PatchRays(mesh, shot, index, ball_radius=radius) if patch_rays else None
    audit, gaps = mesh.trace(shot, on_loaded_step=checker, ball_radius=radius)
    if audit != row["hand_mesh"]["current"]:
        raise ValueError(f"Hand geometry mismatch on trial {index}")
    start = None
    if "free_start" in actor.manifest["contract"]:
        start = capture(shot, mesh, free=True, ball_radius=radius)
    return (
        phases(gaps, row["trial"]["delay"], index),
        start,
        checker.report() if checker else None,
    )


def aggregate(items):
    result = {}
    for phases_for_shot in items:
        for name, part in phases_for_shot.items():
            merged = result.setdefault(
                name,
                dict(
                    minimum=part["minimum"],
                    maximum=part["maximum"],
                    loaded_steps=0,
                    positive_gap_steps=0,
                ),
            )
            for key in ("loaded_steps", "positive_gap_steps"):
                merged[key] += part[key]
            for key, fn in [("minimum", min), ("maximum", max)]:
                merged[key] = fn(merged[key], part[key], key=lambda point: point["mm"])
    return result


def measure(bundle, report, output, *, workers=1, g1=None, patch_rays=False):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    source = json.loads((report / "summary.json").read_bytes())
    actor = Deployment(bundle)
    current = source["current"]
    path = report / "pairs.jsonl"
    if (
        source["court"] != "arena"
        or file_sha256(path) != source["pairs_sha256"]
        or any(
            current[key] != actor.manifest[key]
            for key in ("policy_sha256", "court_sha256")
        )
    ):
        raise ValueError("Expected paired arena logs from this court and policy")
    if output.exists():
        raise FileExistsError(output)
    with path.open(encoding="utf-8") as stream:
        tasks = [
            (
                bundle,
                g1,
                i,
                json.loads(line),
                patch_rays,
                source.get("metrics_version", 1),
            )
            for i, line in enumerate(stream)
        ]
    if not tasks or len(tasks) != source["trials"]:
        raise ValueError("Trial count mismatch")
    with ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)), mp_context=mp.get_context("spawn")
    ) as pool:
        rows, captures, rays = [], [], []
        for i, (row, start, contacts) in enumerate(pool.map(_measure, tasks), 1):
            if contacts is not None:
                rays.append(contacts)
            rows.append(row)
            if start is not None:
                captures.append(start)
            if i % 64 == 0:
                print(i, flush=True)
    parts = aggregate(rows)
    if captures and (len(captures) != len(tasks) or "initial" in parts):
        raise ValueError("A free start must begin without any hand load")
    for key in ("loaded_steps", "positive_gap_steps"):
        expected = sum(current["hand_mesh"][side][key] for side in SIDES)
        if sum(row[key] for row in parts.values()) != expected:
            raise ValueError(f"Aggregate mismatch for {key}")
    write_json(
        output,
        dict(
            kind="g1-loaded-hand-phases",
            policy_sha256=current["policy_sha256"],
            court_sha256=current["court_sha256"],
            pairs_sha256=source["pairs_sha256"],
            seed=source["seed"],
            trials=len(tasks),
            dt=DT,
            settle_until=SETTLE,
            throw_from=grip_history.START,
            add_motor_delay=True,
            phases=parts,
            **(
                {"patch_rays": merge_rays(rays, current["hand_mesh"])}
                if patch_rays
                else {}
            ),
            **({"start": capture_summary(captures)} if captures else {}),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--g1", type=Path)
    parser.add_argument(
        "--patch-rays",
        action="store_true",
        help="Check both normal rays at every loaded finger patch",
    )
    measure(**vars(parser.parse_args()))
