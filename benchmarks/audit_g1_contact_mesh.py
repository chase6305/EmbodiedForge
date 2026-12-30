"""Compare every loaded ball surface point with the original G1 hand triangles.

A single closest distance from ball centre to hand can hide a second finger
which carries load without reaching the ball. Check each active contact
separately, without combining the fingers into one centre of pressure.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import (
    PATCHES,
    contact_name,
    region,
)
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES, build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def sources(directory):
    if (directory / "comparison.json").is_file():
        info = json.loads((directory / "comparison.json").read_text())
        path = directory / "poses.npz"
        if file_sha256(path) != info["poses_sha256"]:
            raise ValueError("Comparison and poses differ")
        with np.load(path, allow_pickle=False) as poses:
            for form in ("cupped", "adaptive"):
                yield (
                    form,
                    dict(mass=info["mass_kg"], friction=info["friction"]),
                    info["poses_sha256"],
                    [
                        (
                            form,
                            poses[form + "_states"],
                            poses[form + "_commands"],
                            poses[form + "_forces"],
                        )
                    ],
                )
    else:
        rec = load_recording(directory)
        if rec.hand_region_loads_n is None:
            raise ValueError("Multi-finger loads are required")
        yield (
            rec.run["form"],
            {
                "inscribed": rec.inscribed,
                "free_start": rec.free_start,
                "relaxed": rec.relaxed,
                "smooth": rec.smooth,
                "cradle": rec.cradle,
                "middle_capsule": rec.middle_capsule,
                **(
                    {"distal_capsules": rec.distal_capsules}
                    if rec.distal_capsules
                    else {}
                ),
            },
            rec.run["recordings"]["policy"]["sha256"],
            zip(
                [s["name"] for s in rec.shots],
                rec.states,
                rec.commands,
                rec.hand_region_loads_n,
                strict=True,
            ),
        )


def measure(source, form, physical, throws, writer):
    model = build_scene(source, form=form, **physical)
    view = visual_model(
        source,
        80,
        60,
        form=form,
        inscribed=physical.get("inscribed", False),
        middle_capsule=physical.get("middle_capsule", False),
        distal_capsules=physical.get("distal_capsules", False),
    )
    data, shown = mj.MjData(model), mj.MjData(view)
    meshes = [Surface(view, side) for side in SIDES]
    ball = model.geom("ball").id
    parts = {
        model.geom(contact_name(side, name)).id: (i, name)
        for i, side in enumerate(SIDES)
        for name in PATCHES
    }
    gaps = [[], []]
    residuals = [[], []]
    for name, states, commands, loads in throws:
        # Include the lift and post-release interval on the original time grid.
        count = min(300, len(loads))
        if np.any(loads[count:] > 1e-6):
            raise ValueError("Late contact outside the verification window")
        checked = np.zeros_like(loads[:count])
        centers = np.empty((2, count, 3))
        contacts = [[], []]
        for k, u in enumerate(commands[:count]):
            data.qpos[:] = shown.qpos[:] = states[k, : model.nq]
            data.qvel[:] = states[k, model.nq :]
            data.ctrl[:] = u
            mj.mj_forward(model, data)
            mj.mj_fwdPosition(view, shown)
            center = data.geom_xpos[ball]
            for i, mesh in enumerate(meshes):
                centers[i, k] = mesh.local(shown, center)
            for j, contact in enumerate(data.contact):
                a, b = contact.geom
                if contact.efc_address < 0 or ball not in (a, b):
                    continue
                pad = b if a == ball else a
                if pad not in parts:
                    continue
                force = np.empty(6)
                mj.mj_contactForce(model, data, j, force)
                if force[0] <= 1e-6:
                    continue
                i, part = parts[pad]
                checked[k, i, region(part)] += force[0]
                ray = contact.pos - center
                surface = center + BALL_RADIUS * ray / np.linalg.norm(ray)
                contacts[i].append((k, part, force[0], meshes[i].local(shown, surface)))
        np.testing.assert_allclose(checked, loads[:count], atol=1e-5, rtol=1e-6)
        for i, mesh in enumerate(meshes):
            if not contacts[i]:
                raise ValueError("Both hands must carry load")
            gap = (mesh.distance(centers[i]) - BALL_RADIUS) * 1000
            errors = mesh.distance(np.stack([row[-1] for row in contacts[i]])) * 1000
            gaps[i].extend(gap[checked[:, i].sum(1) > 1e-6])
            residuals[i].extend(errors)
            for (k, part, load, _), err in zip(contacts[i], errors, strict=True):
                writer.writerow(
                    (
                        form,
                        name,
                        SIDES[i],
                        round(k * DT * 1000),
                        part,
                        load,
                        gap[k],
                        err,
                    )
                )
    return {
        side: dict(
            loaded_steps=len(gaps[i]),
            contacts=len(residuals[i]),
            min_signed_gap_mm=float(np.min(gaps[i])),
            max_signed_gap_mm=float(np.max(gaps[i])),
            p95_contact_distance_mm=float(np.percentile(residuals[i], 95)),
            max_contact_distance_mm=float(np.max(residuals[i])),
        )
        for i, side in enumerate(SIDES)
    }


def measurements(root, clip, i):
    """Read the per-patch audit and the signed gap of each hand."""
    gaps, patches, _ = contact_loads(root, clip, i)
    return gaps, patches


def contact_loads(root, clip, i):
    """Match the audit to the original rollout and sum every active patch."""
    log = root / "points/points.csv"
    audit = json.loads((root / "points/summary.json").read_bytes())
    if (
        audit["points_sha256"] != file_sha256(log)
        or audit["adaptive"]["source"] != clip.run["recordings"]["policy"]["sha256"]
        or clip.run["form"] != "adaptive"
        or clip.hand_region_loads_n is None
    ):
        raise ValueError("Contact audit does not match the replay")
    gaps = np.full(clip.hand_region_loads_n[i].shape[:2], np.nan)
    loads = np.zeros_like(clip.hand_region_loads_n[i])
    contacts = {}
    with log.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["shot"] != SPOTS[i].name:
                continue
            side, part = row["side"], row["part"]
            j, tick = SIDES.index(side), int(row["time_ms"]) // 2
            force = float(row["force_n"])
            gap = float(row["hand_gap_mm"])
            if (
                part not in PATCHES
                or row["form"] != "adaptive"
                or not 0 <= tick < len(loads)
                or int(row["time_ms"]) != round(tick * DT * 1000)
                or force <= 0
                or not math.isfinite(gap)
                or (np.isfinite(gaps[tick, j]) and gaps[tick, j] != gap)
            ):
                raise ValueError("Inconsistent contact audit sample")
            gaps[tick, j] = gap
            loads[tick, j, region(part)] += force
            name = contact_name(side, part)
            patches = contacts.setdefault(tick, {})
            patches[name] = patches.get(name, 0.0) + force
    np.testing.assert_allclose(loads, clip.hand_region_loads_n[i], rtol=1e-6, atol=1e-5)
    return gaps, contacts, loads


def audit(directory, output, g1=None):
    output.mkdir(parents=True, exist_ok=False)
    report = {"mujoco": mj.__version__}
    path = output / "points.csv"
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "form",
                "shot",
                "side",
                "time_ms",
                "part",
                "force_n",
                "hand_gap_mm",
                "surface_distance_mm",
            )
        )
        for form, physical, digest, throws in sources(directory):
            report[form] = dict(
                source=digest, **measure(g1, form, physical, throws, writer)
            )
    report["points_sha256"] = file_sha256(path)
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Paired comparison or nominal evaluation"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    print(audit(**vars(parser.parse_args())))
