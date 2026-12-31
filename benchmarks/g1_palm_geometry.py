"""Visible G1 palm and thumb distances for the pickup optimizer.

Use a triangle witness from the unmodified rubber mesh in the wrist's
local coordinates. At a fixed closest feature, barycentric motion along
the surface is orthogonal to the distance derivative. The projection
used for the rigid casing therefore works for these two regions too.
"""

import g1_shell_loss as casing
import g1_wrist_mesh as shell
import mujoco as mj
import numpy as np
from audit_g1_grasp_clearance import Region

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.scene import SIDES

REGIONS = ("palm", "thumb")


def surfaces(g1=None):
    model = visual_model(
        g1, 80, 60, form="adaptive", middle_capsule=True, distal_capsules=HandFit.RUBBER
    )
    return tuple(tuple(Region(model, side, name) for side in SIDES) for name in REGIONS)


def observe(regions, model, states, tangent):
    """Gap in metres, indexed by pose, hand and region. Tangents are optional.

    States start with qpos, without the rollout time column. A zero-width
    tangent evaluates only the distances and skips the MuJoCo Jacobians.
    """
    if (
        states.ndim != 2
        or states.shape[1] not in (model.nq, model.nq + model.nv)
        or not len(states)
        or tangent.ndim != 3
        or tangent.shape[:2] != states.shape
    ):
        raise ValueError("Expected a G1 pose or state matrix and matching tangents")
    poses = states[:, : model.nq]
    centers = shell.from_poses(model, poses)
    radius = float(model.geom("ball").size[0])
    n = tangent.shape[-1]
    gap = np.empty((len(states), len(SIDES), len(REGIONS)))
    derivative = np.empty((*gap.shape, n))
    if n:
        data = mj.MjData(model)
    for k, (pair, _) in enumerate(zip(regions, REGIONS, strict=True)):
        for j, (zone, side) in enumerate(zip(pair, SIDES, strict=True)):
            if zone.side != side:
                raise ValueError("Unexpected hand surface order")
            distance, closest = zone.nearest(centers[:, j])
            gap[:, j, k] = distance - radius
            if not n:
                continue
            body = model.body(side + "_wrist_yaw_link").id
            for t, witness in enumerate(closest):
                data.qpos[:] = poses[t]
                row = casing.gap_row(model, data, body, witness)
                derivative[t, j, k] = row @ tangent[t, : model.nq]
    if not np.isfinite(gap).all() or not np.isfinite(derivative).all():
        raise ArithmeticError("Invalid hand distance or derivative")
    return gap, derivative
