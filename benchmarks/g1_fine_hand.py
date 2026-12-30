"""Record both G1 hand surfaces in wrist coordinates for the offline court viewer."""

import base64
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_fine_surface import Surfaces
from g1_finger_section import rubber_geom
from g1_wrist_mesh import from_poses
from review_g1_3d import _hand_shapes, asset_notices

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import SUPPORT
from embodiedforge.basketball.hand_geometry import GEOMETRY, REGIONS
from embodiedforge.basketball.scene import SIDES

DIGITS = (*SUPPORT, "little", "thumb")


def _packet(values, dtype):
    raw = np.ascontiguousarray(values, dtype=dtype).tobytes()
    return base64.b64encode(raw).decode("ascii")


def mesh(model, side):
    """Use the actual mesh transform. The geom origin differs from the wrist."""
    geom = model.geom(rubber_geom(model, side))
    ident = int(geom.dataid[0])
    start = model.mesh_vertadr[ident]
    first = model.mesh_faceadr[ident]
    vertices = model.mesh_vert[start : start + model.mesh_vertnum[ident]]
    faces = model.mesh_face[first : first + model.mesh_facenum[ident]]
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, geom.quat)
    local = vertices @ rotation.reshape(3, 3).T + geom.pos
    if not np.isfinite(local).all() or faces.min() < 0 or faces.max() >= len(local):
        raise ValueError("Invalid rubber hand mesh")
    return dict(vertices=_packet(local, "<f4"), faces=_packet(faces, "<u4"))


def collider_mm(centers, shape, radius):
    """Distance to the closest point on the capsule, including its two caps."""
    a, b, r, _ = shape
    axis = np.subtract(b, a)
    z = centers - a
    length2 = axis @ axis
    if length2:
        position = ((z @ axis) / length2).clip(0.0, 1.0)
        z = z - position[..., None] * axis
    return (np.linalg.norm(z, axis=-1) - r - radius) * 1000


def local_view(bundle, qpos, signals, notices):
    """Verify every loaded capsule against the corresponding MuJoCo measurement."""
    controller = Deployment(bundle)
    deployed = controller.model()
    model = Surfaces(deployed, None).m
    centers = from_poses(model, qpos)
    radius = float(deployed.geom("ball").size[0])
    shapes = _hand_shapes(deployed)
    if shapes != _hand_shapes(model) or model.geom("ball").size[0] != radius:
        raise ValueError("Different display and solver geometry")
    if (
        centers.shape != (len(signals), len(signals[0]), 2, 3)
        or not np.isfinite(centers).all()
    ):
        raise ValueError("Expected a pair of wrist frames for every sample")
    columns = np.asarray(signals, dtype=np.float64)
    checks = 0
    indices = [REGIONS.index(k) for k in DIGITS]
    for side in range(2):
        for finger, index in enumerate(indices):
            row = side * len(GEOMETRY) + index
            offset = 21 + 2 * (side * len(DIGITS) + finger)
            values = columns[:, :, offset + 1]
            measured = np.isfinite(values)
            np.testing.assert_array_equal(measured, np.isfinite(columns[:, :, offset]))
            computed = collider_mm(centers[:, :, side], shapes["shapes"][row], radius)
            np.testing.assert_allclose(
                computed[measured], values[measured], atol=5.1e-7, rtol=0
            )
            checks += int(measured.sum())
    if not checks:
        raise ValueError("Missing contact measurements")
    return dict(
        meshes=[mesh(model, side) for side in SIDES],
        grip=shapes,
        ballRadius=radius,
        centers=_packet(centers, "<f8"),
        digits=indices,
        samples=checks,
        notices=asset_notices(notices),
    )


def inspector():
    """Keep the offline viewer self contained, with the existing section math."""
    files = ("g1_3d_scene.js", "g1_3d_section.js", "g1_fine_hand.js")
    sources = [Path(__file__).with_name(p).read_text(encoding="utf-8") for p in files]
    return (
        "(function installHandView(D){\n" + "\n".join(sources) + "\n})(info.geometry)"
    )
