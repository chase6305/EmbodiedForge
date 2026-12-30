"""Measure the ball-to-mesh gap on every loaded hand of a verified recording.

Requires the local G1 render assets, SciPy and trimesh. The visible mesh
is kept distinct from the contact primitive. A positive signed clearance
means visible separation. A negative value means the sphere overlaps the
nearest triangle. These distances do not enter the controller.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import PATCHES, TIPS, HandFit, hand_fit
from embodiedforge.basketball.hands import HandTrace
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES
from embodiedforge.runtime.artifacts import write_json


def clip_palm(triangles, signed_x):
    """Clip to the negative half-space without closing the cut."""
    inside = signed_x <= 0
    full = triangles[inside.all(1)]
    pieces = []
    for index in np.flatnonzero(inside.any(1) & ~inside.all(1)):
        face, distances = triangles[index], signed_x[index]
        polygon = []
        for j in range(3):
            a, b = face[j - 1], face[j]
            x, y = distances[j - 1], distances[j]
            if x * y < 0:
                polygon.append(a + (b - a) * (x / (x - y)))
            if y <= 0:
                polygon.append(b)
        for k in range(2, len(polygon)):
            pieces.append([polygon[0], polygon[k - 1], polygon[k]])
    if pieces:
        full = np.concatenate((full, np.asarray(pieces)))
    if not len(full):
        raise ValueError("Palm plane removed the whole hand")
    return full


DISTAL = ("middle", "index", "ring", "little")
DISTAL_XY_MM = (143.0, 20.0)


def distal_faces(triangles, part, side, rotation, origin):
    """Retain actual distal rubber triangles, in the original mesh frame.

    Split the four long fingertips at their z midplanes in wrist space.
    The x and y cuts discard the palm and back of the hand. The thumb is
    proximal to the x cut. No caps or synthetic cut faces are introduced.
    """
    if part not in DISTAL or side not in SIDES:
        raise ValueError("Expected a long fingertip on a G1 rubber hand")
    x, y = np.asarray(DISTAL_XY_MM) * 0.001
    direction = -1 if side == "left" else 1
    z_values = sorted(TIPS[k][2] * 0.001 for k in DISTAL)
    z = TIPS[part][2] * 0.001
    i = z_values.index(z)
    planes = [(0, -1, x), (1, -direction, direction * y)]
    if i:
        planes.append((2, -1, 0.5 * (z_values[i - 1] + z)))
    if i + 1 < len(z_values):
        planes.append((2, 1, 0.5 * (z_values[i + 1] + z)))
    for j, sign, level in planes:
        coordinate = triangles @ rotation[j] + origin[j]
        triangles = clip_palm(triangles, sign * (coordinate - level))
    return triangles


class Surface:
    def __init__(
        self,
        model,
        side,
        *,
        wrist_x_max=None,
        wrist_z_min=None,
        wrist_z_max=None,
        distal=None,
        housing=False,
        precise=False,
    ):
        self.precise = precise or hand_fit(model) == HandFit.RUBBER
        clipped = any(v is not None for v in (wrist_x_max, wrist_z_min, wrist_z_max))
        if housing and (clipped or distal is not None):
            raise ValueError("Rubber hand cuts do not apply to the wrist shell")
        mesh = model.mesh(side + ("_wrist_yaw_link" if housing else "_rubber_hand")).id
        self.geom = np.flatnonzero(
            (model.geom_dataid == mesh) & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)
        ).item()
        v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        vertices = model.mesh_vert[v : v + model.mesh_vertnum[mesh]].astype(float)
        faces = model.mesh_face[f : f + model.mesh_facenum[mesh]]
        self.triangles = vertices[faces]
        self.body = model.geom_bodyid[self.geom]
        if clipped or distal is not None:
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, model.geom_quat[self.geom])
            origin = model.geom_pos[self.geom]
            if distal is not None:
                if clipped:
                    raise ValueError("Choose either the wrist cut or a distal patch")
                self.triangles = distal_faces(
                    self.triangles, distal, side, rotation.reshape(3, 3), origin
                )
            else:
                for axis, sign, level in (
                    (0, 1, wrist_x_max),
                    (2, -1, wrist_z_min),
                    (2, 1, wrist_z_max),
                ):
                    if level is not None:
                        normal = rotation.reshape(3, 3)[axis]
                        offset = self.triangles @ normal + origin[axis] - level
                        self.triangles = clip_palm(self.triangles, sign * offset)
            # The vertex bound must use only vertices on retained faces.
            vertices = self.triangles.reshape(-1, 3)
        self.vertices = cKDTree(vertices)
        centers = self.triangles.mean(1)
        radii = np.linalg.norm(self.triangles - centers[:, None], axis=2).max(1)
        self.diameter_bound = 2 * radii.max()
        self.groups = []
        levels = np.ceil(np.log2(np.maximum(radii, 1e-5)))
        for level in np.unique(levels):
            ids = np.flatnonzero(levels == level)
            self.groups.append((cKDTree(centers[ids]), ids, radii[ids].max()))

    def local(self, data, ball):
        return (ball - data.geom_xpos[self.geom]) @ data.geom_xmat[self.geom].reshape(
            3, 3
        )

    def distance(self, points, *, return_closest=False):
        """Exact unsigned distances, optionally with the nearest mesh point."""
        distances, locations = [], []
        for start in range(0, len(points), 40):
            chunk = points[start : start + 40]
            # A vertex is an upper bound on distance to the surface. Any
            # triangle that improves it must have its centroid no farther
            # than that bound plus the enclosing radius of its group.
            best, vertex = self.vertices.query(chunk)
            if return_closest:
                location = self.vertices.data[vertex].copy()
            for tree, ids, radius in self.groups:
                rows = tree.query_ball_point(chunk, best + radius + 1e-11)
                counts = [len(row) for row in rows]
                if not sum(counts):
                    continue
                i = np.repeat(np.arange(len(chunk)), counts)
                faces = ids[np.concatenate(rows).astype(int)]
                if self.precise:
                    # The region tests in closest_point compare fourth powers
                    # of edge lengths to an absolute tolerance. Work near
                    # millimetre scale without rescaling any stored samples.
                    near = (
                        closest_point(self.triangles[faces] * 1024, chunk[i] * 1024)
                        / 1024
                    )
                else:
                    near = closest_point(self.triangles[faces], chunk[i])
                distance = np.linalg.norm(near - chunk[i], axis=1)
                np.minimum.at(best, i, distance)
                if return_closest:
                    chosen = distance == best[i]
                    location[i[chosen]] = near[chosen]
            distances.append(best)
            if return_closest:
                locations.append(location)
        result = np.concatenate(distances)
        return (result, np.concatenate(locations)) if return_closest else result


class LoadedMesh:
    """Distance to the outer rubber surface on every frame with hand load."""

    def __init__(self, source=None, *, middle_capsule=False, distal_capsules=False):
        self.model = visual_model(
            source,
            80,
            60,
            form="adaptive",
            middle_capsule=middle_capsule,
            distal_capsules=distal_capsules,
        )
        self.data = mj.MjData(self.model)
        self.meshes = [Surface(self.model, side) for side in SIDES]
        self.ball = self.model.geom("ball").id

    def __call__(self, shot):
        return self.trace(shot)[0]

    def gaps(
        self, states, *, active=None, on_loaded_step=None, ball_radius=BALL_RADIUS
    ):
        """Signed mm from the ball to each hand mesh, including free flight.

        A load mask restricts the measurement to specified ticks and hands.
        Excluded entries are NaN, so they cannot be read as touching.
        """
        # Ball and wrist poses are independent of the net, drive response
        # and contact parameters once the physical trajectory is known.
        if active is None:
            active = np.ones((len(states), len(SIDES)), dtype=bool)
        elif active.shape != (len(states), len(SIDES)) or active.dtype != np.bool_:
            raise ValueError("Expected a boolean per hand and measured state")
        signed = np.full(active.shape, np.nan)
        points = np.empty((*active.shape, 3))
        for k in np.flatnonzero(active.any(axis=1)):
            self.data.qpos[:] = states[k, : self.model.nq]
            mj.mj_fwdPosition(self.model, self.data)
            ball = self.data.geom_xpos[self.ball]
            if on_loaded_step is not None:
                on_loaded_step(k)
            for i, mesh in enumerate(self.meshes):
                points[k, i] = mesh.local(self.data, ball)
        for i, mesh in enumerate(self.meshes):
            ticks = np.flatnonzero(active[:, i])
            if len(ticks):
                signed[ticks, i] = (
                    mesh.distance(points[ticks, i]) - ball_radius
                ) * 1000
        return signed

    def trace(self, shot, *, on_loaded_step=None, ball_radius=BALL_RADIUS):
        """Return the audit and signed gaps in mm. Unloaded samples are NaN."""
        loads = shot.hand_region_loads_n.sum(axis=-1)
        active = loads > 1e-6
        signed = self.gaps(
            shot.states[: len(loads)],
            active=active,
            on_loaded_step=on_loaded_step,
            ball_radius=ball_radius,
        )
        result = {}
        for i, side in enumerate(SIDES):
            ticks = np.flatnonzero(active[:, i])
            if not len(ticks):
                raise ValueError(f"No measured load on the {side} hand")
            gap = signed[ticks, i]
            separated = ticks[gap > 0]
            counts = (shot.hand_patch_loads_n[:, i] > 1e-6).sum(0)
            result[side] = {
                "loaded_steps": len(ticks),
                "patch_steps": {
                    k: int(n) for k, n in zip(PATCHES, counts, strict=True) if n
                },
                "positive_gap_steps": len(separated),
                "max_gap_tick": int(ticks[gap.argmax()]),
                "min_signed_gap_mm": float(gap.min()),
                "max_signed_gap_mm": float(gap.max()),
                "max_separated_force_n": float(loads[separated, i].max(initial=0)),
            }
        return result, signed


def measure(path, source=None):
    record = load_recording(path)
    form = record.run.get("form", "two-hand")
    model = visual_model(
        source,
        80,
        60,
        form=form,
        inscribed=record.inscribed,
        middle_capsule=record.middle_capsule,
        distal_capsules=record.distal_capsules,
    )
    data = mj.MjData(model)
    meshes = [Surface(model, side) for side in SIDES]
    ball = model.geom("ball").id
    release = np.array([round(r["release_s"] / DT) for r in record.shots])
    after = [0, 100, 140, 200]
    ticks = np.rint(np.array(after) / (DT * 1000)).astype(int)
    count = int(release.max() + ticks[-1] + 1)
    contacts, shots = [], {}
    points = np.empty((len(SPOTS), count, 2, 3))
    elevations = np.empty((len(SPOTS), count, 2))
    for i, spot in enumerate(SPOTS):
        trace = HandTrace(model, count)
        for tick in range(count):
            data.qpos[:] = record.states[i, tick, : model.nq]
            data.qvel[:] = record.states[i, tick, model.nq :]
            data.ctrl[:] = record.commands[i, tick]
            mj.mj_forward(model, data)
            for j, mesh in enumerate(meshes):
                points[i, tick, j] = mesh.local(data, data.geom_xpos[ball])
                # Local +X follows the rigid finger axis. Its world Z
                # component is the sine of its elevation above horizontal.
                elevations[i, tick, j] = data.xmat[mesh.body, 6]
            for (a, b), address in zip(
                data.contact.geom, data.contact.efc_address, strict=True
            ):
                if address < 0 or ball not in (a, b):
                    continue
                pad = a if b == ball else b
                if pad in trace.pads:
                    trace.record(data, tick, pad, data.efc_force[address])
        row = trace.metrics(record.states[i])
        expected = record.shots[i]
        if any(row[s]["last_load_s"] is None for s in SIDES):
            raise ValueError("Both hands must support the ball")
        if "hands" in expected and any(
            row[s]["last_load_s"] != expected["hands"][s]["last_load_s"] for s in SIDES
        ):
            raise ValueError("Hand loading differs from the recording")
        if max(row[s]["last_load_s"] for s in SIDES) != expected["release_s"]:
            raise ValueError("Reconstructed release differs from the recording")
        shots[spot.name] = row
        contacts.append(trace.load)
    loads = np.stack(contacts)
    result = {}
    for j, (side, mesh) in enumerate(zip(SIDES, meshes, strict=True)):
        active = loads[:, :, j] > 1e-6
        gap = (mesh.distance(points[:, :, j][active]) - BALL_RADIUS) * 1000
        last = np.array(
            [round(row[side]["last_load_s"] / DT) for row in shots.values()]
        )
        k = np.arange(count)[None, :]
        post = (k >= last[:, None]) & (k <= release[:, None] + ticks[-1])
        free = points[:, :, j][post]
        # Inactive hands move far from the ball. Bound the nearest face
        # from below by the nearest vertex distance minus a face diameter.
        upper = mesh.vertices.query(free)[0]
        near = upper - mesh.diameter_bound <= max(float(upper.min()), BALL_RADIUS)
        clearance = (mesh.distance(free[near]) - BALL_RADIUS) * 1000
        sin = elevations[np.arange(len(SPOTS))[:, None], release[:, None] + ticks, j]
        median = np.median(np.rad2deg(np.arcsin(np.clip(sin, -1, 1))), axis=0)
        result[side] = {
            "sample_count": len(gap),
            "signed_min_mm": float(gap.min()),
            "signed_max_mm": float(gap.max()),
            "mean_abs_mm": float(np.abs(gap).mean()),
            "p95_abs_mm": float(np.percentile(np.abs(gap), 95)),
            "max_bend_deg": max(x[side]["max_wrist_bend_deg"] for x in shots.values()),
            "backside_steps": sum(x[side]["backside_steps"] for x in shots.values()),
            "breaks": sum(x[side]["contact_breaks"] for x in shots.values()),
            "unloaded_samples": int(post.sum()),
            "unloaded_overlap_steps": int((clearance < 0).sum()),
            "unloaded_min_gap_mm": float(clearance.min()),
            "median_finger_elevation_deg_by_ms": dict(
                zip(map(str, after), median.tolist(), strict=True)
            ),
        }
    lead = [x["guide_lead_ms"] for x in shots.values()]
    result["lead_ms"] = [min(lead), max(lead)]
    return {
        "form": form,
        "source": record.run["recordings"]["policy"]["sha256"],
        "summary": result,
        "shots": shots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new JSON output file")
    report = measure(args.evaluation, args.g1)
    write_json(args.output, report)
    print(report["summary"])


if __name__ == "__main__":
    main()
