"""Probe calibration errors in the radii of the ten distal contact shapes.

Recompile a separate physical plant. The visible hand mesh, all shape axes,
body inertias, control policy and ball are fixed. Measure the mesh on each
new trajectory. Include an unmodified reference for every shot and clock.
"""

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import audit_g1_fine_arena as arena
import audit_g1_substeps as court
import mujoco as mj
import numpy as np
from audit_g1_fine_surface import Surfaces
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import TIPS, contact_name
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

OFFSETS = (-100, -50, -20, 0, 20, 50, 100)
DIGITS = tuple(contact_name(side, part) for side in SIDES for part in TIPS)


def shifted(xml, reference, um):
    """Change one radius per tip in source MJCF so the BVH is also rebuilt."""
    if type(um) is not int or um not in OFFSETS:
        raise ValueError("Expected an integer fingertip radius test offset")
    root = ET.fromstring(xml)
    sizes = reference.geom_size.copy()
    for name in DIGITS:
        node = root.find(f".//geom[@name='{name}']")
        geom = reference.geom(name)
        if node is None or geom.type[0] not in (
            mj.mjtGeom.mjGEOM_CAPSULE,
            mj.mjtGeom.mjGEOM_SPHERE,
        ):
            raise ValueError("Missing distal shape")
        size = node.attrib["size"].split()
        radius = float(size[0]) + um * 1e-6
        if radius <= 0:
            raise ValueError("Non-positive fingertip radius")
        node.set("size", " ".join([str(radius), *size[1:]]))
        sizes[geom.id, 0] += um * 1e-6
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    np.testing.assert_array_equal(sizes, model.geom_size)
    for key in (
        "body_mass",
        "body_inertia",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "geom_type",
        "geom_bodyid",
        "qpos0",
        "actuator_gainprm",
        "actuator_biasprm",
    ):
        np.testing.assert_array_equal(
            getattr(reference, key), getattr(model, key), err_msg=key
        )
    return model


def surface_probe(points, closest, um):
    # Changing a radius cannot move the nearest point on a rigid centreline.
    # The signed collider distance translates by exactly minus the offset.
    # The visual ray is always measured on the original mesh at the new pose.
    values = points.copy()
    values[:, 5] -= um * 0.001
    surface = arena.contact_gaps(values, closest)
    if surface["positive_collider"]:
        raise ArithmeticError("Adjusted collider does not reach the ball")
    separated = values[values[:, 4] > 0]
    if len(separated):
        top = separated[separated[:, 3].argmax()]
        surface["worst_gap_load"] = dict(
            ms=float(top[0]),
            side=SIDES[int(top[1])],
            digit=tuple(TIPS)[int(top[2])],
            n=float(top[3]),
            visible_mm=float(top[4]),
            collider_mm=float(top[5]),
        )
    return surface


def verify_rays(points, trace, visual, regions, factor, radius, um):
    """Test each positive contact ray against the full clipped tip region.

    A radial separation can coexist with a closer visual triangle away
    from the ray. Keep a separate count of gaps confirmed by both checks.
    """
    from g1_wrist_mesh import from_poses

    rows = points[points[:, 4] > 0].copy()
    confirmed = []
    if len(rows):
        steps = (rows[:, 0] * factor / 2).astype(int)
        np.testing.assert_array_equal(steps, rows[:, 0] * factor / 2)
        centers = from_poses(visual, trace.states[steps, :43])
        gaps = np.full(len(rows), np.nan)
        for (side, digit), surface in regions.items():
            mask = (rows[:, 1] == side) & (rows[:, 2] == digit)
            if not mask.any():
                continue
            values = centers[mask, side]
            distance, nearest = surface.nearest(values)
            np.testing.assert_allclose(
                np.linalg.norm(nearest - values, axis=-1), distance, rtol=0, atol=1e-10
            )
            gaps[mask] = (distance - radius) * 1000
        if not np.isfinite(gaps).all() or np.any(gaps > rows[:, 4] + 1e-6):
            raise ValueError("Inconsistent hand triangle and contact ray")
        for point, gap in zip(rows, gaps, strict=True):
            if gap > 0:
                confirmed.append(
                    dict(
                        ms=float(point[0]),
                        side=SIDES[int(point[1])],
                        digit=tuple(TIPS)[int(point[2])],
                        n=float(point[3]),
                        radial_mm=float(point[4]),
                        nearest_mm=float(gap),
                        collider_mm=float(point[5] - um * 0.001),
                    )
                )
    return dict(
        count=len(confirmed),
        above_threshold=sum(v["n"] > court.THRESHOLD_N for v in confirmed),
        largest=max(confirmed, key=lambda v: v["nearest_mm"], default=None),
        strongest=max(confirmed, key=lambda v: v["n"], default=None),
        other_peak_n=float(
            np.max(trace.regions.sum(axis=-1) - trace.distal_n.sum(axis=-1))
        ),
    )


def summarize(shots):
    gaps = [s["surface"] for s in shots]
    return dict(
        shots=len(shots),
        made=sum(s["made"] for s in shots),
        swishes=sum(s["swish"] for s in shots),
        rim=sum(s["rim_contact"] for s in shots),
        cleared=sum(s["net"]["cleared_below_net"] for s in shots),
        weak_six=sum(s["hold"]["six_n"] <= court.THRESHOLD_N for s in shots),
        weak_pair=sum(s["hold"]["pair_n"] <= court.THRESHOLD_N for s in shots),
        saturated=sum(s["saturated_ms"] > 0 for s in shots),
        max_demand=max(s["peak_demand_fraction"] for s in shots),
        peak_digit_n=max(s["peak_digit_n"] for s in shots),
        min_pair_n=min(s["hold"]["pair_n"] for s in shots),
        min_six_n=min(s["hold"]["six_n"] for s in shots),
        mean_sliding_mm=float(
            np.mean([s["slip"]["through_release_mm"] for s in shots])
        ),
        mean_error_mm=float(np.mean([10 * s["radial_cm"] for s in shots]))
        if all(s["radial_cm"] is not None for s in shots)
        else None,
        loaded=sum(x["samples"] for x in gaps),
        visible_gaps=sum(x["visible_gaps"] for x in gaps),
        confirmed=sum(s["probe"]["count"] for s in shots),
        above_threshold=sum(s["probe"]["above_threshold"] for s in shots),
        max_nearest_mm=max(
            (s["probe"]["largest"]["nearest_mm"] for s in shots if s["probe"]["count"]),
            default=None,
        ),
        max_separated_n=max(
            (s["probe"]["strongest"]["n"] for s in shots if s["probe"]["count"]),
            default=None,
        ),
        other_peak_n=max(s["probe"]["other_peak_n"] for s in shots),
        positive_collider=sum(x["positive_collider"] for x in gaps),
        visible_mm=[
            min(x["visible_gap_mm"][0] for x in gaps),
            max(x["visible_gap_mm"][1] for x in gaps),
        ],
        peak_gap_load_n=max(
            (x["worst_gap_load"]["n"] for x in gaps if x["visible_gaps"]), default=0.0
        ),
    )


def checked(path, recording, origin, ticks, factor):
    """Bind a complete sensitivity table to the original 16 net replays."""
    data = json.loads((path / "run.json").read_bytes())
    group = origin["records"][f"q{ticks}_s{factor}"]
    if (
        data.get("kind") != "g1-fingertip-radius"
        or data["simulation_only"] is not True
        or data["frozen"] != origin["frozen"]
        or data["recording"] != recording
        or data["integration_us"] != 2000 // factor
        or data["delay_ticks"] != ticks
        or tuple(data["geoms"]) != DIGITS
        or tuple(data["offsets_um"]) != OFFSETS
        or set(data["records"]) != {str(k) for k in OFFSETS}
        or data["spots"] != [s.name for s in court.SPOTS]
        or data["spots"] != [v["trial"]["spot"]["name"] for v in group["shots"]]
    ):
        raise ValueError("Unexpected fingertip radius study")
    for key, block in data["records"].items():
        rows = block["shots"]
        if block["summary"] != summarize(rows):
            raise ValueError("Changed radius test summary")
        for row, ref in zip(rows, group["shots"], strict=True):
            witness = row["probe"]
            n = witness["count"]
            if (
                not 0
                <= witness["above_threshold"]
                <= n
                <= row["surface"]["visible_gaps"]
                <= row["surface"]["samples"]
            ):
                raise ValueError("Invalid count of visible gaps")
            for name in ("strongest", "largest"):
                v = witness[name]
                if (
                    (v is not None) != bool(n)
                    or v is not None
                    and not (
                        v["side"] in SIDES
                        and v["digit"] in TIPS
                        and v["n"] > court.EPS_N
                        and v["collider_mm"] <= 0
                        and 0 < v["nearest_mm"] <= v["radial_mm"] + 1e-6
                        and 0 <= v["ms"] < row["release_ms"]
                        and v["ms"] * factor % 2 == 0
                    )
                ):
                    raise ValueError("Invalid offset witness")
            if (
                key == "0"
                and {k: v for k, v in row.items() if k != "probe"} != ref["shot"]
            ):
                raise ValueError("Changed reference throw at zero offset")
    return data


def run(model, folder, output, *, substeps=4, delay_ticks=0, spots=None, g1=None):
    archive = folder / "run.json"
    reference = json.loads(archive.read_bytes())
    digest = file_sha256(model / "frozen.json")
    if (
        substeps not in (2, 4)
        or delay_ticks not in (0, 3)
        or reference["simulation_only"] is not True
        or reference["frozen"] != digest
        or reference["source"] != bundle_identity(model / "deploy")
    ):
        raise ValueError("Expected the original frozen simulation controller and court")
    actor = Deployment(model / "deploy")
    original = reference["records"][f"q{delay_ticks}_s{substeps}"]
    arena.verify_patches(folder, original)
    trials = list(court.sample(0, 0, False))
    names = [t["spot"]["name"] for t in trials]
    if spots is None:
        spots = names
    if not spots or len(set(spots)) != len(spots) or not set(spots) <= set(names):
        raise ValueError("Select distinct standard shots")
    from audit_g1_grasp_clearance import Region

    surfaces = Surfaces(actor.model(), g1)
    regions = {
        (i, j): Region(surfaces.m, side, name)
        for i, side in enumerate(SIDES)
        for j, name in enumerate(TIPS)
    }
    xml = actor.court_xml(court="arena")
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for um in (0, *(k for k in OFFSETS if k)):
        shots = []
        for name in spots:
            idx = names.index(name)
            trial = dict(trials[idx], delay=delay_ticks)
            base = original["shots"][idx]
            if trial != base["trial"]:
                raise ValueError("Mismatched reset or motor queue")
            shot, trace = court.shoot(
                actor,
                trial,
                substeps,
                record=True,
                court="arena",
                balance=True,
                perturb_plant=lambda m, offset=um: shifted(xml, m, offset),
            )
            shot["slip"] = arena.measured(trace, delay_ticks, substeps)
            points, closest = surfaces.measure(trace, substeps, radius=trial["radius"])
            shot["surface"] = surface_probe(points, closest, um)
            if um == 0 and shot != base["shot"]:
                mismatch = [k for k in shot if shot[k] != base["shot"].get(k)]
                raise ArithmeticError(f"Changed control replay at {name}: {mismatch}")
            shot["probe"] = verify_rays(
                points, trace, surfaces.m, regions, substeps, trial["radius"], um
            )
            shots.append(shot)
        summary = summarize(shots)
        records[str(um)] = dict(summary=summary, shots=shots)
        print("radius", um, summary, flush=True)
    doc = dict(
        kind="g1-fingertip-radius",
        simulation_only=True,
        frozen=digest,
        recording=file_sha256(archive),
        integration_us=2000 // substeps,
        delay_ticks=delay_ticks,
        offsets_um=list(OFFSETS),
        geoms=list(DIGITS),
        spots=spots,
        records=records,
    )
    write_json(output / "run.json", doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "folder", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--substeps", type=int, choices=(2, 4), default=4)
    p.add_argument("--delay-ticks", type=int, choices=(0, 3), default=0)
    p.add_argument("--spots", nargs="+")
    p.add_argument("--g1", type=Path)
    run(**vars(p.parse_args()))
