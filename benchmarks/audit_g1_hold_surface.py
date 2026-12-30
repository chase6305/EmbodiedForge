"""Measure signed clearance at the actual contact normals of all nominal shots.

The hand-wide closest point cannot identify a loaded fingertip. Use two
opposed rays through each patch, also querying unloaded tips so the movie
can show release. Keep hidden faces distinct from zero clearance.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from audit_g1_contact_mesh import contact_loads
from audit_g1_hands import LoadedMesh
from audit_g1_patches import PatchRays, merge_rays
from review_g1_contact import TipProbe, _record

from embodiedforge.basketball.finger_loads import PUSH, RISE, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES, TIPS, contact_name
from embodiedforge.basketball.motion import CUP_END, SPOTS
from embodiedforge.basketball.scene import DT, SIDES, build_scene
from embodiedforge.basketball.tip_motion import velocities
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

STOP = CUP_END + 1


def loads(entry, record, index):
    _, patches, regional = contact_loads(entry, record, index)
    lookup = {
        contact_name(s, f): (i, j)
        for i, s in enumerate(SIDES)
        for j, f in enumerate(PATCHES)
    }
    values = np.zeros((*regional.shape[:2], len(PATCHES)))
    for k, sample in patches.items():
        for name, newtons in sample.items():
            i, j = lookup[name]
            values[k, i, j] = newtons
    if np.any(values[CUP_END:] > 1.0e-6):
        raise ValueError("Unexpected late contact")
    return SimpleNamespace(hand_patch_loads_n=values, hand_region_loads_n=regional)


def describe(values):
    """Use the larger of two per-finger paths, measured only while loaded."""
    span = values[:, RISE.start : PUSH[1], 1]
    pair = span[:, :, [tuple(TIPS).index(k) for k in ("index", "middle")]]
    normal = pair["normal_n"]
    speed = pair["speed_mm_s"]
    travel = (speed * (normal > THRESHOLD_N)).sum(axis=1) * DT
    total = normal.sum(axis=(1, 2))
    if np.any(total <= 0):
        raise ValueError("No shooting-finger pressure in a nominal trial")
    weighted = (normal * speed).sum(axis=(1, 2)) / total
    touched = values["normal_n"] > 1.0e-6
    if not touched.any() or not values["visible"][touched].all():
        raise ValueError("Missing loaded tip ray")
    radial = values["mesh_mm"][touched]
    return dict(
        samples=int(touched.sum()),
        positive=int((radial > 0).sum()),
        min_mesh_mm=float(radial.min()),
        max_mesh_mm=float(radial.max()),
        max_collider_mm=float(values["collider_mm"][touched].max()),
        mean_pair_travel_mm=float(travel.max(axis=1).mean()),
        max_pair_travel_mm=float(travel.max()),
        mean_weighted_mm_s=float(weighted.mean()),
        max_weighted_mm_s=float(weighted.max()),
    )


def audit(entry, output, *, g1=None):
    record, manifest = _record(entry)
    # The arena recording stores flexible net states in a separate array.
    # Reconstruct the contacts from the recorded rigid poses and velocities.
    model = build_scene(entry / "deploy/court.xml", form="adaptive")
    mesh = LoadedMesh(
        g1, middle_capsule=record.middle_capsule, distal_capsules=record.distal_capsules
    )
    counts = {s: {"patch_steps": {}} for s in SIDES}
    report = []
    dtype = [
        ("normal_n", "f8"),
        ("mesh_mm", "f8"),
        ("collider_mm", "f8"),
        ("visible", "?"),
        ("speed_mm_s", "f8"),
        ("friction_ratio", "f8"),
    ]
    values = np.empty((len(SPOTS), STOP, len(SIDES), len(TIPS)), dtype=dtype)
    worst = 0.0
    for i, spot in enumerate(SPOTS):
        shot = loads(entry, record, i)
        patches = shot.hand_patch_loads_n
        rays = PatchRays(mesh, shot, i)
        probe = TipProbe(mesh, model, patches[:STOP, :, : len(TIPS)])

        def sample(t, rays=rays, probe=probe):
            rays(t)
            probe(t)

        states = record.states[i]
        mesh.gaps(states[:STOP], on_loaded_step=sample)
        probe.report()
        all_parts = rays.report()
        report.append(dict(spot=spot.name, parts=all_parts))
        normal, v, ratio, error = velocities(
            model,
            states,
            record.commands[i],
            record.hand_region_loads_n[i],
            steps=STOP,
            parts=tuple(TIPS),
            patches=patches,
        )
        worst = max(worst, float(error))
        data = values[i]
        data["normal_n"] = normal
        data["mesh_mm"], data["collider_mm"], data["visible"] = np.moveaxis(
            probe.samples, -1, 0
        )
        data["speed_mm_s"] = np.linalg.norm(v, axis=-1) * 1000
        data["friction_ratio"] = ratio
        for j, side in enumerate(SIDES):
            for a, part in enumerate(PATCHES):
                qty = int((patches[:, j, a] > 1.0e-6).sum())
                if qty:
                    counter = counts[side]["patch_steps"]
                    counter[part] = counter.get(part, 0) + qty
    summary = describe(values)
    parts = merge_rays([row["parts"] for row in report], counts)
    rows = [v for group in parts.values() for v in group.values()]
    full = dict(
        samples=sum(v["samples"] for v in rows),
        positive=sum(v["positive"] for v in rows),
        min_mesh_mm=min(v["minimum_mm"] for v in rows),
        max_mesh_mm=max(v["maximum"]["mm"] for v in rows),
    )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "tips.npz"
    np.savez_compressed(path, samples=values)
    write_json(
        output / "run.json",
        dict(
            policy_sha256=manifest["policy_sha256"],
            recording_sha256=record.run["recordings"]["policy"]["sha256"],
            points_sha256=file_sha256(entry / "points/points.csv"),
            tips_sha256=file_sha256(path),
            tips=list(TIPS),
            sides=list(SIDES),
            dt=DT,
            last_tick=STOP - 1,
            threshold_n=THRESHOLD_N,
            max_velocity_error_m_s=worst,
            tip_summary=summary,
            all_parts=full,
            by_part=parts,
            shots=report,
        ),
    )
    print(summary, full, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    audit(**vars(parser.parse_args()))
