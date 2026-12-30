"""APG residual for the visible casing on each wrist yaw link.

Use a rigid triangle's closest point as a local witness. Holding its
barycentric coordinates fixed gives the distance derivative along the
current closest feature. The world Jacobian is projected onto the line
from this point to the ball centre. No new contact is introduced.
"""

from functools import lru_cache
from hashlib import sha256

import g1_wrist_mesh as shell
import mujoco as mj
import numpy as np

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.scene import SIDES

# Both columns are metres. The weaker outer band reduces approach speed
# before a rare near-contact dominates the line search.
CLEARANCE = (
    (0.000440, 2.12e-6),
    (0.000265, 5.5e-7),
    (0.000162, 1.08e-7),
    (0.000103, 4.8e-8),
)


@lru_cache(maxsize=2)
def library(g1=None):
    model = visual_model(
        g1, 80, 60, form="adaptive", inscribed=True, middle_capsule=True
    )
    return tuple(shell.Wrist(model, s) for s in SIDES)


def visible(g1=None):
    """Require the training and rendering assets to have identical wrist triangles."""
    model = visual_model(
        g1,
        80,
        60,
        form="adaptive",
        inscribed=True,
        middle_capsule=True,
        distal_capsules=HandFit.RUBBER,
    )
    meshes = tuple(shell.Wrist(model, s) for s in SIDES)
    if identity(meshes) != identity(library(g1)):
        raise ValueError("Wrist shell geometry differs between training and display")
    return meshes


def identity(meshes):
    digest = sha256()
    for wrist in meshes:
        digest.update(wrist.side.encode("ascii"))
        for v in (wrist.position, wrist.rotation, wrist.surface.triangles):
            digest.update(np.asarray(v, dtype="<f8").tobytes())
    return digest.hexdigest()


def gap_row(model, data, body, witness):
    """Derivative per qpos coordinate of a wrist to ball signed distance."""
    if (model.nq, model.nv) != (43, 41):
        raise ValueError("A G1 with two free joints is required")
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    point = data.xpos[body] + data.xmat[body].reshape(3, 3) @ witness
    jac = np.empty((3, model.nv))
    mj.mj_jac(model, data, jac, None, point, body)
    direction = data.qpos[36:39] - point
    direction /= np.linalg.norm(direction)
    angular = -direction @ jac
    # MuJoCo expresses a free joint's angular velocity locally.
    # omega = 2 * vector(conjugate(q) * qdot) for a unit quaternion.
    w, x, y, z = data.qpos[3:7]
    angular_map = 2 * np.array([[-x, w, z, -y], [-y, -z, w, x], [-z, y, -x, w]])
    result = np.zeros(model.nq)
    result[:3] = angular[:3]
    result[3:7] = angular[3:6] @ angular_map
    result[7:36] = angular[6:35]
    result[36:39] = direction
    return result


def add(
    loss, meshes, model, states, directions, factor, *, bands=CLEARANCE, anticipate=None
):
    """Add native-step penalties to a loss already normalized by substeps.

    The optional pair (query range, hinge margin) also retains nearby
    inactive constraints in a piecewise linearized wrist update.
    """
    radius = float(model.geom("ball").size[0])
    poses = states[:-1, : model.nq]
    center = shell.from_poses(model, poses)
    data = mj.MjData(model) if directions.shape[-1] else None
    threshold = max(margin for margin, _ in bands)
    if anticipate is not None:
        query, reserve = anticipate
        if not threshold <= query <= reserve or not np.isfinite(reserve):
            raise ValueError("Invalid wrist linearization range")
        threshold = query
    minimum = np.inf
    for i, mesh in enumerate(meshes):
        gap, position = mesh.nearest(center[None, :, i], radius, margin=threshold)
        minimum = min(minimum, float(np.nanmin(gap)))
        gap = gap[0] * 0.001
        idx = np.flatnonzero(gap < threshold)
        if not len(idx):
            continue
        jac = np.empty((len(idx), directions.shape[-1]))
        if data is not None:
            body = model.body(mesh.side + "_wrist_yaw_link").id
            for k, t in enumerate(idx):
                data.qpos[:] = poses[t]
                row = gap_row(model, data, body, position[0, t])
                jac[k] = row @ directions[t, : model.nq]
        for margin, width in bands:
            if anticipate is None:
                loss.add(
                    margin - gap[idx], width * np.sqrt(factor), -jac, positive=True
                )
            else:
                loss.hinge(margin - gap[idx], width * np.sqrt(factor), -jac, reserve)
    return minimum


def replay(model, states, sensors, meshes):
    """Recheck minima using the native frame sensors rather than the pose Jacobian."""
    radius = float(model.geom("ball").size[0])
    ball = shell.from_sensors(model, states, sensors)
    return np.minimum.reduce(
        [
            np.nanmin(mesh.nearest(ball[:, :, i], radius)[0], axis=1)
            for i, mesh in enumerate(meshes)
        ]
    )
