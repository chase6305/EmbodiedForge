"""Check which fingertips on a fitted rigid G1 hand can reach a basketball.

Lengths are in mm. In the reflected wrist frame the ball is on the palm
side (Y >= 0). Index, middle and ring caps must all touch the ball. The
wrist plate must stay clear. Other obstacles and forces can only further
restrict this set. Bounds refer to the collision caps, not mesh distances.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from embodiedforge.basketball.hand_geometry import (
    HOUSING,
    INSCRIBED_MM,
    MIDDLE_END_MM,
    TIPS,
)
from embodiedforge.basketball.scene import BALL_RADIUS
from embodiedforge.runtime.artifacts import write_json

PARTS = ("index", "middle", "ring", "little", "thumb")
CENTRES = np.array([TIPS[k][:3] for k in PARTS])
RADII = np.array([INSCRIBED_MM[k] for k in PARTS])
BALL = BALL_RADIUS * 1000
MIDDLE_AXIS = np.asarray(MIDDLE_END_MM) - CENTRES[1]
PLATE = np.asarray(HOUSING["plate_guard"])
# Widen exclusion tests to tolerate double precision roundoff in mm or mm².
EPS = 1e-6


def excluded(part, depth, gap, *, clearance=0.0, levels=48, middle_capsule=False):
    """Rule out a gap <= gap. An inconclusive search returns False.

    Boxes contain q_i = |p - C_i|² - R² for the three supporting caps
    and ball radius R. The projection of p onto their plane is affine in
    q because subtracting two squared distances cancels |p|² and R².
    The normal component has two signs. Bound both, including tangencies.
    """
    if (
        part not in PARTS[3:]
        or not 0 < depth < RADII[:3].min()
        or not np.isfinite([gap, clearance]).all()
        or gap < 0
        or clearance < 0
    ):
        raise ValueError("Expected an outer digit and non-negative clearances")
    origin = CENTRES[0]
    e = CENTRES[1:3] - origin
    normal = np.cross(*e)
    normal /= np.linalg.norm(normal)
    # p = origin + offset + P @ q +/- normal * h
    k = np.linalg.pinv(e) / 2
    offset = k @ (e**2).sum(axis=1)
    projection = k @ np.array([[1, -1, 0], [1, 0, -1]])
    index = PARTS.index(part)
    # Three inscribed spheres give necessary constraints for the capsule.
    plate = np.linspace(PLATE[:3], PLATE[3:6], 3)
    delta = np.vstack([CENTRES[index], plate]) - origin
    radii = np.r_[RADII[index] + gap, np.full(3, PLATE[-1] + clearance)]
    # |p - C|² - (R + r)² = b + T @ q - 2*r*R +/- s*h
    b = (delta**2).sum(axis=1) - 2 * delta @ offset - radii**2
    matrix = -2 * delta @ projection + np.array([1, 0, 0])
    s = -2 * delta @ normal
    small, large = BALL - 1.5, BALL + 1.5
    inner, outer = RADII[:3] - depth, RADII[:3].copy()
    if middle_capsule:
        # The old sphere is contained in the capsule. A ball that touches
        # any point along the capsule must also lie within the original
        # outer radius plus the full centreline length (triangle inequality).
        # This wider shell is a necessary condition, so exclusion is safe.
        outer[1] += np.linalg.norm(MIDDLE_AXIS)
    lo = np.r_[inner * (2 * small + inner), small][None, :]
    hi = np.r_[outer * (2 * large + outer), large][None, :]

    for _ in range(levels):
        c, half = (lo + hi) / 2, (hi - lo) / 2
        low = inner * (2 * lo[:, 3:] + inner)
        high = outer * (2 * hi[:, 3:] + outer)
        keep = ((lo[:, :3] <= high + EPS) & (hi[:, :3] >= low - EPS)).all(1)
        x = offset + c[:, :3] @ projection.T
        dx = half[:, :3] @ abs(projection).T
        lower = lo[:, 0] + lo[:, 3] ** 2 - ((abs(x) + dx) ** 2).sum(1)
        upper = hi[:, 0] + hi[:, 3] ** 2 - ((abs(x) - dx).clip(0) ** 2).sum(1)
        keep &= upper >= -EPS
        h0 = np.sqrt((lower - EPS).clip(0))[:, None]
        h1 = np.sqrt((upper + EPS).clip(0))[:, None]
        centre = b + c[:, :3] @ matrix.T - 2 * c[:, 3:] * radii
        error = half[:, :3] @ abs(matrix).T + 2 * half[:, 3:] * radii
        possible = np.zeros(len(c), dtype=bool)
        for sign in (1, -1):
            a, z = sign * s * h0, sign * s * h1
            y = normal[1] * sign
            palm = origin[1] + x[:, 1] + dx[:, 1] + np.maximum(y * h0, y * h1)[:, 0]
            near = centre - error + np.minimum(a, z)
            far = centre + error + np.maximum(a, z)
            possible |= (
                (palm >= -EPS) & (near[:, 0] <= EPS) & (far[:, 1:] >= -EPS).all(1)
            )
        keep &= possible
        if not keep.any():
            return True
        if keep.sum() > 32768:
            return False
        left, mid, right = lo[keep], c[keep], hi[keep]
        # The split order affects only how soon we can exclude the box.
        axis = np.argmax((right - left) * [1, 2, 1, 3], axis=1)
        split = axis[:, None] == np.arange(4)
        lo = np.vstack([left, np.where(split, mid, left)])
        hi = np.vstack([np.where(split, mid, right), right])
    return False


@lru_cache(maxsize=2)
def limits(*, middle_capsule=False):
    checks = []
    for part, depth, guard, gap in (
        ("thumb", 1.7, 0.0, 2.9),
        ("thumb", 1.0, 0.0, 3.9),
        ("thumb", 1.0, 3.0, 4.9),
        ("little", 1.2, 0.0, 0.0),
        ("little", 1.0, 0.0, 0.3),
    ):
        if not excluded(
            part, depth, gap, clearance=guard, middle_capsule=middle_capsule
        ):
            raise ValueError(f"Cannot confirm {part} gap for {depth} mm indentation")
        checks.append(dict(part=part, depth_mm=depth, plate_mm=guard, gap_gt_mm=gap))
    return dict(
        ball_radius_mm=[BALL - 1.5, BALL + 1.5],
        palm_side=True,
        supporting_caps=PARTS[:3],
        **(
            {"middle_axis_length_mm": float(np.linalg.norm(MIDDLE_AXIS))}
            if middle_capsule
            else {}
        ),
        checks=checks,
    )


def check_fitted_ranges(root, manifest, spot, gaps):
    """Check all five compiled patches, including thumb and free fingers."""
    import mujoco as mj

    from embodiedforge.basketball.hand_geometry import (
        contact_name,
        hand_fit,
        validate_hand,
    )
    from embodiedforge.basketball.recording import load_recording
    from embodiedforge.basketball.scene import DISTAL_COURTS, SIDES, build_scene
    from embodiedforge.runtime.hashing import file_sha256

    path = root / "deploy/court.xml"
    clip = load_recording(root / "arena")
    digest = file_sha256(path)
    if (
        digest != manifest["court_sha256"]
        or digest not in DISTAL_COURTS
        or clip.run["court_sha256"] != digest
        or clip.run["policy_sha256"] != manifest["policy_sha256"]
        or not 0 <= spot < len(clip.shots)
        or not 0 < len(gaps) <= clip.states.shape[1]
    ):
        raise ValueError("Different fingertip court or recording")
    model = build_scene(path, form="adaptive")
    if hand_fit(model) != DISTAL_COURTS[digest]:
        raise ValueError("Unexpected fitted hand profile")
    for side in SIDES:
        validate_hand(model, side)
    data = mj.MjData(model)
    ball = model.geom("ball").id
    pads = [model.geom(contact_name(side, part)).id for side in SIDES for part in PARTS]
    readings = []
    for q in clip.states[spot, : len(gaps), : model.nq]:
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        readings.append(
            [1000 * mj.mj_geomDistance(model, data, ball, g, 1.0, None) for g in pads]
        )
    observed = np.array(readings).reshape(-1, len(SIDES), len(PARTS))
    if np.shape(gaps) != observed.shape or not np.allclose(
        observed, gaps, atol=EPS, rtol=0
    ):
        raise ValueError("Measured gaps differ from the fitted fingertip court")


def placement(gaps, forces, threshold, *, middle_capsule=False):
    """Recover the nominal ball centre per hand and select applicable bounds."""
    gaps, forces = np.asarray(gaps), np.asarray(forces)
    if (
        gaps.ndim != 3
        or gaps.shape[1:] != (2, 5)
        or forces.shape != gaps.shape
        or not np.isfinite(gaps).all()
        or not np.isfinite(forces).all()
    ):
        raise ValueError("Expected two nominal hands with five cap measurements each")
    ranges = BALL + RADII + gaps
    a = np.column_stack([np.ones(5), -2 * CENTRES])
    b = ranges**2 - (CENTRES**2).sum(1)
    # Unknowns are |p|² and the three coordinates of p. Check against
    # all original distances before using the reconstructed position.
    # For the capsule solve from the other four spheres, then check the
    # measured range to the exact closest point on the middle centreline.
    use = [0, 2, 3, 4] if middle_capsule else list(range(5))
    p = (b[..., use] @ np.linalg.pinv(a[use]).T)[..., 1:]
    relative = p[..., None, :] - CENTRES
    if middle_capsule:
        t = (relative[..., 1, :] @ MIDDLE_AXIS / (MIDDLE_AXIS @ MIDDLE_AXIS)).clip(0, 1)
        relative[..., 1, :] -= t[..., None] * MIDDLE_AXIS
    measured = np.linalg.norm(relative, axis=-1)
    if not np.allclose(measured, ranges, atol=EPS, rtol=0):
        raise ValueError("Fingertip distances do not match the fitted rigid hand")
    axis = PLATE[3:6] - PLATE[:3]
    relative = p - PLATE[:3]
    t = (relative @ axis / (axis @ axis)).clip(0, 1)
    plate = np.linalg.norm(relative - t[..., None] * axis, axis=-1) - PLATE[-1] - BALL
    support = gaps[..., :3]
    touches = (forces[..., :3] > threshold).all(-1) & (support <= 0).all(-1)
    eligible = touches & (p[..., 1] >= EPS)
    depth = -support.min(axis=-1)
    # Each hand may satisfy a different constraint at the same tick.
    result = np.full((*depth.shape, 2), -1.0)
    for row in limits(middle_capsule=middle_capsule)["checks"]:
        i = PARTS.index(row["part"])
        valid = (
            eligible
            & (plate >= row["plate_mm"] + EPS)
            & (depth <= row["depth_mm"] - EPS)
        )
        floor = row["gap_gt_mm"]
        if (gaps[..., i][valid] <= floor).any():
            raise ValueError("Measured gap contradicts the rigid hand bound")
        current = result[..., i - 3]
        current[valid] = np.maximum(current[valid], floor)
    return dict(
        plate=plate.tolist(),
        depth=np.where(touches, depth, -1).tolist(),
        bounds=result.tolist(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--middle-capsule", action="store_true")
    args = parser.parse_args()
    write_json(args.output, limits(middle_capsule=args.middle_capsule))
