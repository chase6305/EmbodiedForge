"""Certify the compiled G1 rubber pads against the complete visual mesh.

Only the 23 load-bearing rubber patches belong to this check. The separate
wrist guards remain collision detectors. The segment-to-triangle test has
no distance tolerance in mesh units and does not depend on the fitting
solver or the nearest point implementation used for fitting.
"""

import argparse
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface
from calibrate_g1_fingertips import winding

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import (
    PATCHES,
    HandFit,
    contact_name,
    hand_fit,
    validate_hand,
)
from embodiedforge.basketball.scene import RUBBER_CAPSULES_SHA256, SIDES, build_scene
from embodiedforge.runtime.artifacts import write_json

MIN_WALL_MM = 0.002
MIN_OVERLAP_MM = 0.045


def dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def project(a, b, p):
    edge = b - a
    r = dot(edge, p - a) / np.maximum(dot(edge, edge), np.finfo(float).tiny)
    return a + np.clip(r, 0, 1)[..., None] * edge


def distance2(x, y):
    return dot(x - y, x - y)


def axis_clearance(triangles, points):
    """Per-triangle distance from a closed axis segment, in millimetres.

    Check crossings, endpoint projections onto the face, and all three
    boundary segments. A parallel axis with a closest point over the face
    has the same minimum at an endpoint or at a projected boundary.
    """
    triangles = np.asarray(triangles, dtype=float)
    points = np.asarray(points, dtype=float)
    if (
        triangles.ndim != 3
        or triangles.shape[1:] != (3, 3)
        or len(triangles) == 0
        or points.shape not in ((1, 3), (2, 3))
        or not np.isfinite(triangles).all()
        or not np.isfinite(points).all()
    ):
        raise ValueError("Expected finite mesh triangles and a point or segment")
    p, q = points[0], points[-1]
    d = q - p
    x, y, z = triangles.transpose(1, 0, 2)
    n = np.cross(y - x, z - x)
    nn = dot(n, n)
    h = dot(n, p - x)
    slope = dot(n, d)
    hits = slope != 0
    t = np.zeros_like(h)
    np.divide(-h, slope, out=t, where=hits)
    hits &= (t >= 0) & (t <= 1)
    down = p + t[:, None] * d

    def inside(a):
        return (
            (nn > 0)
            & (dot(np.cross(y - x, a - x), n) >= 0)
            & (dot(np.cross(z - y, a - y), n) >= 0)
            & (dot(np.cross(x - z, a - z), n) >= 0)
        )

    closest = np.full(len(n), np.inf)
    closest[hits & inside(down)] = 0.0
    for a in points:
        h = dot(n, a - x)
        dist = h * h / np.maximum(nn, np.finfo(float).tiny)
        mask = inside(a)
        closest[mask] = np.minimum(closest[mask], dist[mask])
    for a, b in ((x, y), (y, z), (z, x)):
        e = b - a
        # Interior minima along two skew lines. Parallel segments can
        # always use at least one endpoint in a closest pair.
        cross = np.cross(d, e)
        area = dot(cross, cross)
        t = dot(np.cross(a - p, e), cross)
        u = dot(np.cross(a - p, d), cross)
        interior = (area > 0) & (t >= 0) & (t <= area) & (u >= 0) & (u <= area)
        tt = t[interior] / area[interior]
        uu = u[interior] / area[interior]
        closest[interior] = np.minimum(
            closest[interior],
            distance2(p + d * tt[:, None], a[interior] + e[interior] * uu[:, None]),
        )
        for v in points:
            closest = np.minimum(closest, distance2(v, project(a, b, v)))
        for v in (a, b):
            closest = np.minimum(closest, distance2(v, project(p, q, v)))
    return np.sqrt(closest)


def endpoints(x):
    return x[:3], x[:3] if len(x) == 4 else x[3:6]


def closest(x, y):
    """Gap, line parameters and vector between the two closest points."""
    p, q = endpoints(x)
    a, b = endpoints(y)
    u, v = q - p, b - a
    uu, vv = u @ u, v @ v
    t = np.cross(u, v)
    out = []

    def add(s, r):
        d = p + u * s - a - v * r
        out.append((float(np.linalg.norm(d) - x[-1] - y[-1]), s, r, d))

    if t @ t > 0:
        s = np.cross(a - p, v) @ t / (t @ t)
        r = np.cross(a - p, u) @ t / (t @ t)
        if 0 < s < 1 and 0 < r < 1:
            add(s, r)
    for z in [0.0, 1.0]:
        add(z, np.clip((p + z * u - a) @ v / max(vv, 1e-18), 0, 1))
        add(np.clip((a + z * v - p) @ u / max(uu, 1e-18), 0, 1), z)
    return min(out, key=lambda item: item[0])


def connected(patches, threshold=MIN_OVERLAP_MM):
    """Build a spanning tree using the thickest remaining connection."""
    if not patches or threshold < 0 or not np.isfinite(threshold):
        raise ValueError("Expected rubber patches and an overlap threshold")
    edges = []
    values = list(patches.items())
    for i, (key, a) in enumerate(values):
        if np.shape(a) not in ((4,), (7,)) or not np.isfinite(a).all() or a[-1] <= 0:
            raise ValueError("Invalid fitted shape")
        for other, b in values[:i]:
            gap = closest(np.asarray(a), np.asarray(b))[0]
            edges.append((-gap, key, other))
    tree = []
    group = {name: name for name in patches}
    for related, a, b in sorted(edges, reverse=True):
        if related < threshold:
            break
        if group[a] == group[b]:
            continue
        tree.append(dict(source=a, target=b, overlap_mm=related))
        old = group[b]
        for key in group:
            if group[key] == old:
                group[key] = group[a]
    if len(tree) != len(patches) - 1:
        raise ValueError("Disconnected rubber hand geometry")
    return tree


def geometry(model, side, part):
    """Read the compiled centreline, never the source table."""
    g = model.geom(contact_name(side, part))
    pos = g.pos
    if g.type[0] == mj.mjtGeom.mjGEOM_SPHERE:
        ends = pos
    elif g.type[0] == mj.mjtGeom.mjGEOM_CAPSULE:
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, g.quat)
        half = mat.reshape(3, 3)[:, 2] * g.size[1]
        ends = np.r_[pos + half, pos - half]
    else:
        raise ValueError("Only spheres and capsules are supported")
    return np.r_[ends, g.size[0]] * 1000


def require_closed(triangles):
    """Every directed edge must have exactly one opposite partner.

    Merge duplicate positions on the visual mesh's UV seams before the
    test. An open or inconsistently oriented mesh cannot certify an inset.
    """
    vertices, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    ids = index.reshape(-1, 3).astype(np.int64)
    a, b = ids.ravel(), np.roll(ids, -1, axis=1).ravel()
    edges = a * len(vertices) + b
    reverse = b * len(vertices) + a
    if (
        not len(vertices)
        or np.any(a == b)
        or not np.isfinite(vertices).all()
        or len(np.unique(edges)) != len(edges)
        or not np.array_equal(np.sort(edges), np.sort(reverse))
    ):
        raise ValueError("Expected a closed oriented rubber surface")


def certify(model, view):
    """Every pad must be inside the rubber and join the rest of the hand."""
    records = {}
    for m in (model, view):
        if hand_fit(m) != HandFit.RUBBER:
            raise ValueError("Expected a full rubber fit in both solver and camera")
    for side in SIDES:
        validate_hand(model, side)
        validate_hand(view, side)
        surface = Surface(view, side)
        require_closed(surface.triangles)
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, view.geom_quat[surface.geom])
        origin = view.geom_pos[surface.geom]
        shapes = {}
        parts = {}
        for name in PATCHES:
            shape = geometry(model, side, name)
            np.testing.assert_allclose(
                geometry(view, side, name), shape, atol=1e-10, rtol=0
            )
            shapes[name] = shape
            segment = (shape[:-1].reshape(-1, 3) / 1000 - origin) @ mat.reshape(3, 3)
            # A connected tube with no surface crossing is inside iff
            # any one point on its centreline is inside the closed shell.
            turns = float(winding(surface.triangles, segment[0]))
            distances = axis_clearance(surface.triangles * 1000, segment * 1000)
            i = int(np.argmin(distances))
            margin = float(distances[i] - shape[-1])
            if (
                not np.isfinite([turns, margin]).all()
                or abs(turns - 1) > 1e-5
                or margin < MIN_WALL_MM
            ):
                raise ValueError(
                    f"{side} {name} is outside the fitted rubber reserve at {margin} mm, winding {turns}"
                )
            parts[name] = dict(
                surface_mm=margin, face=i, winding=turns, radius_mm=float(shape[-1])
            )
        tree = connected(shapes)
        records[side] = dict(
            triangles=len(surface.triangles),
            mesh_sha256=sha256(surface.triangles.astype("<f8").tobytes()).hexdigest(),
            min_surface_mm=min(r["surface_mm"] for r in parts.values()),
            min_overlap_mm=min(r["overlap_mm"] for r in tree),
            parts=parts,
            links=tree,
        )
    return dict(
        kind="g1-rubber-geometry",
        court_sha256=RUBBER_CAPSULES_SHA256,
        required_surface_mm=MIN_WALL_MM,
        required_overlap_mm=MIN_OVERLAP_MM,
        hands=records,
    )


def audit(output, *, g1=None):
    flags = dict(form="adaptive", distal_capsules=HandFit.RUBBER)
    report = certify(build_scene(g1, **flags), visual_model(g1, 64, 64, **flags))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", report)
    for side, row in report["hands"].items():
        print(
            side,
            len(row["parts"]),
            len(row["links"]),
            row["min_surface_mm"],
            row["min_overlap_mm"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    audit(**vars(parser.parse_args()))
