"""Build offline hand tracks from native pre-impulse poses and contact readings."""

import mujoco as mj
import numpy as np
from audit_g1_patches import radial_gap
from review_g1_3d import encode

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N, support_order
from embodiedforge.basketball.hand_geometry import REGIONS, contact_name, nearest_cap
from embodiedforge.basketball.scene import SIDES

# Videos list index, middle, ring. The WebGL model orders middle, index, ring.
PARTS = [SUPPORT.index(part) for part in REGIONS[:3]]


def hand_track(model, hand, side, poses, *, loads, gaps, speed, regions, radius, label):
    """Keep the recorded readings. Verify distances independently using the hand mesh."""
    loads, gaps, speed = (v[:, PARTS] for v in (loads, gaps, speed))
    if (
        poses.shape != (len(poses), 43)
        or not len(poses)
        or regions.shape != (len(poses), len(REGIONS))
        or any(v.shape != (len(poses), 3) for v in (loads, gaps, speed))
        or not np.isfinite(radius)
        or radius <= 0
    ):
        raise ValueError("Misaligned fingertip measurements or invalid radius")
    data = mj.MjData(model)
    patches = [model.geom(contact_name(SIDES[side], part)).id for part in REGIONS[:3]]
    _, solo = support_order(regions)
    if not all(
        np.isfinite(a).all() for a in (poses, loads, gaps, speed, regions)
    ) or np.any(loads < 0):
        raise ValueError("Nonfinite motion or negative contact load")
    rays = []
    separation = np.empty(gaps.shape, dtype=np.float64)
    for i, q in enumerate(poses):
        data.qpos[:] = q
        mj.mj_fwdPosition(model, data)
        ball = data.geom_xpos[model.geom("ball").id]
        row = []
        for k, patch in enumerate(patches):
            center = nearest_cap(model, data, patch, ball)
            separation[i, k] = (
                np.linalg.norm(ball - center) - model.geom_size[patch, 0] - radius
            ) * 1000
            loaded = loads[i, k] > 1e-6
            gap = radial_gap(
                model,
                data,
                hand.geom,
                patch,
                ball,
                ball_radius=radius,
                allow_occluded=not loaded,
            )
            if loaded and (gap is None or max(gap, gaps[i, k]) > 1e-4):
                raise ArithmeticError("Loaded tip separated from visible ball")
            row.append(gap)
        rays.append(row)
    np.testing.assert_allclose(separation, gaps, rtol=0, atol=1e-5)
    return dict(
        label=label,
        poses=encode(np.asarray(poses, dtype="<f8").tobytes()),
        hand=regions.sum(-1).tolist(),
        solo=solo.tolist(),
        tips=[
            dict(
                force=loads[:, k].tolist(),
                collider=gaps[:, k].tolist(),
                mesh=[row[k] for row in rays],
                speed=[
                    float(v) if f > THRESHOLD_N else None
                    for v, f in zip(speed[:, k], loads[:, k], strict=True)
                ],
            )
            for k in range(3)
        ],
    )
