"""Differentiate the swept-sphere clearance on the active descending chord."""

import numpy as np

from embodiedforge.basketball.scene import (
    DT,
    GRAVITY,
    RIM_HEIGHT,
    RIM_RADIUS,
    RIM_SEGMENTS,
    TUBE_RADIUS,
)

TIMES = DT * np.arange(-60, 61)
PARTS = 32
HALF = np.pi / RIM_SEGMENTS


def _closest(points):
    """Return distances and outward normals to the polygonal rim centre line."""
    theta = np.arctan2(points[:, 1], points[:, 0])
    angle = (np.floor(theta / (2 * HALF)) * 2 + 1) * HALF
    n = np.column_stack((np.cos(angle), np.sin(angle)))
    tangent = np.column_stack((-n[:, 1], n[:, 0]))
    half_length = RIM_RADIUS * np.sin(HALF)
    parameter = (points[:, :2] * tangent).sum(1).clip(-half_length, half_length)
    offset = points.copy()
    offset[:, :2] -= RIM_RADIUS * np.cos(HALF) * n + parameter[:, None] * tangent
    norm = np.linalg.norm(offset, axis=1)
    if not np.all(norm > 0):
        raise ArithmeticError("Ball on the rim centre line")
    return norm, offset / norm[:, None]


def clearance(offset, horizontal, apex, radius):
    """Return metres and the local gradient in (x, y, vx, vy, apex) order.

    Position is relative to the hoop centre. Interpolate straight segments on
    the fixed command clock, including the derivative of the chord bound.
    The active-segment derivative applies away from changes of closest point.
    """
    offset = np.asarray(offset, dtype=np.float64)
    horizontal = np.asarray(horizontal, dtype=np.float64)
    if (
        offset.shape != (2,)
        or horizontal.shape != (2,)
        or not np.isfinite(offset).all()
        or not np.isfinite(horizontal).all()
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Expected a finite horizontal trajectory and positive radius")
    if not np.isfinite(apex) or not apex > RIM_HEIGHT:
        raise ValueError("Expected descending flight past the rim")
    fall = np.sqrt(2 * GRAVITY * (apex - RIM_HEIGHT))
    p = np.column_stack(
        (offset + TIMES[:, None] * horizontal, -TIMES * (fall + 0.5 * GRAVITY * TIMES))
    )
    length, _ = _closest(p)
    chord = np.diff(p, axis=0)
    travel = np.linalg.norm(chord, axis=1)
    low = (length[1:] + length[:-1] - travel) * 0.5
    idx = np.flatnonzero(low <= length.min() + 1.0e-12)
    alpha = np.arange(PARTS + 1) / PARTS
    points = p[idx, None, :] + alpha[None, :, None] * chord[idx, None, :]
    norm, normal = _closest(points.reshape(-1, 3))
    norm = norm.reshape(-1, PARTS + 1)
    normal = normal.reshape(-1, PARTS + 1, 3)
    bounds = (norm[:, 1:] + norm[:, :-1] - travel[idx, None] / PARTS) * 0.5
    i, j = divmod(int(bounds.argmin()), PARTS)
    k = idx[i]
    t = TIMES[k] + DT * alpha[j : j + 2]
    along = chord[k] / travel[k]
    grad = normal[i, j : j + 2].copy()
    grad[0] += along
    grad[1] -= along
    result = (
        0.5
        * np.r_[
            grad[:, :2].sum(axis=0), t @ grad[:, :2], -GRAVITY / fall * (t @ grad[:, 2])
        ]
    )
    return float(bounds[i, j] - TUBE_RADIUS - radius), result
