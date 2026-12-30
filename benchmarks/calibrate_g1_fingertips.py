"""Recompute conservative G1 fingertip radii from both original rubber meshes.

A sphere uses the distance to its nearest triangle. For a capsule the
centreline is subdivided until lower and upper bounds agree to 0.00001 mm.
The visual triangles, joint reference and contact centres are never edited.
"""

import argparse
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import (
    GEOMETRY,
    INSCRIBED_MM,
    TIPS,
    contact_name,
)
from embodiedforge.basketball.scene import (
    INSCRIBED_COURT_SHA256,
    SIDES,
    build_scene,
    scene_xml,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def winding(triangles, point):
    """Sum oriented triangle solid angles in units of a full sphere."""
    a, b, c = (triangles - point).transpose(1, 0, 2)
    na, nb, nc = np.linalg.norm([a, b, c], axis=2)

    def dot(u, v):
        return np.einsum("ij,ij->i", u, v)

    den = na * nb * nc + na * dot(b, c) + nb * dot(a, c) + nc * dot(a, b)
    return np.arctan2(dot(np.cross(a, b), c), den).sum() / (2 * np.pi)


def bounds(mesh, points, tolerance=1e-8):
    """Bound minimum unsigned surface distance along a line, in metres."""
    d = mesh.distance(points)
    if len(points) == 1:
        return d[0], d[0]
    # Distance to a closed set is 1-Lipschitz. Within an interval of
    # length h the lower bound is the intersection of the two endpoint
    # cones, (d_left + d_right - h) / 2. Only refine competitive intervals.
    x, y = points[:1], points[1:]
    a, b = d[:1], d[1:]
    upper = d.min()
    for _ in range(32):
        length = np.linalg.norm(x - y, axis=1)
        select = (a + b - length) / 2 < upper - tolerance
        if not select.any():
            return upper - tolerance, upper
        x, y, a, b = (z[select] for z in (x, y, a, b))
        mid = (x + y) / 2
        dm = mesh.distance(mid)
        upper = min(upper, dm.min())
        x, y = np.vstack((x, mid)), np.vstack((mid, y))
        a, b = np.r_[a, dm], np.r_[dm, b]
    raise ArithmeticError("Insufficient precision in capsule fit")


def measure(source=None, *, middle_capsule=False):
    model = visual_model(source, 80, 60, form="adaptive", middle_capsule=middle_capsule)
    parts = [*TIPS, *(p + "_end" for p in TIPS)]
    result = {part: {} for part in parts}
    for side in SIDES:
        mesh = Surface(model, side)
        transform = np.empty(9)
        mj.mju_quat2Mat(transform, model.geom_quat[mesh.geom])
        for part in parts:
            geom = model.geom(contact_name(side, part))
            ends = geom.pos[None]
            if geom.size[1] > 0:
                rot = np.empty(9)
                mj.mju_quat2Mat(rot, geom.quat)
                axis = rot.reshape(3, 3)[:, 2] * geom.size[1]
                ends = geom.pos + np.stack([axis, -axis])
            pts = (ends - model.geom_pos[mesh.geom]) @ transform.reshape(3, 3)
            lo, hi = bounds(mesh, pts)
            w = [winding(mesh.triangles, p) for p in pts]
            if lo <= 0 or not np.allclose(w, 1, rtol=0, atol=1e-5):
                raise ValueError(f"Invalid internal centreline for {side} {part}")
            result[part][side] = {
                "minimum_radius_mm": lo * 1000,
                "upper_bound_mm": hi * 1000,
                "winding": w,
            }
    for part, row in result.items():
        low = min(row[s]["minimum_radius_mm"] for s in SIDES)
        row["previous_radius_mm"] = GEOMETRY[part][-1]
        row["radius_mm"] = float(np.floor(100 * low) / 100)
        row["margin_mm"] = low - row["radius_mm"]
    return result


def calibrate(output, g1=None, initial=None):
    """Prepare an explicit training court. Only the adaptive weights transfer."""
    radii = measure(g1)
    if {k: v["radius_mm"] for k, v in radii.items()} != INSCRIBED_MM:
        raise ValueError("Measured radii differ from the supported fitted court")
    xml = ET.tostring(scene_xml(g1, form="adaptive", inscribed=True), encoding="utf-8")
    digest = sha256(xml).hexdigest()
    if digest != INSCRIBED_COURT_SHA256:
        raise ValueError("Fitted XML differs from the supported court")
    info = dict(kind="g1-fingertip-calibration", court_sha256=digest, parts=radii)
    if initial is not None:
        from embodiedforge.basketball.policy import checkpoint, read_policy

        actor = read_policy(build_scene(g1, form="adaptive"), initial)
        model = mj.MjModel.from_xml_string(xml.decode())
        weights = checkpoint(actor, model)
        info["initial_sha256"] = actor.source_sha256
    output.mkdir(parents=True, exist_ok=False)
    (output / "court.xml").write_bytes(xml)
    if initial is not None:
        weights_file = output / "checkpoint.json"
        write_json(weights_file, weights)
        info["checkpoint_sha256"] = file_sha256(weights_file)
    write_json(output / "run.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g1", type=Path, help="original mjlab 1.3.0 G1 asset")
    parser.add_argument("--initial", type=Path, help="transfer an adaptive checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    report = calibrate(**vars(parser.parse_args()))
    print({k: v["radius_mm"] for k, v in report["parts"].items()})
