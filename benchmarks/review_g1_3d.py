"""Export an offline, rotatable recording of the G1 overhead shot.

The page contains the actual link geometry, joint coordinates and optional
net nodes. Reintegrating the recorded actions provides contact measurements
and checks that the model being displayed matches the trajectory. There is
no browser-side dynamics model or inverse kinematics.
"""

import argparse
import base64
import gzip
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.court import CORD_RADIUS, CORDS, KNOTS, NQ
from embodiedforge.basketball.hand_geometry import (
    GEOMETRY,
    PATCHES,
    REGIONS,
    contact_name,
    region,
)
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.replay import replay, score
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    DT,
    G1_SHA256,
    MULTI_FINGER,
    PADS,
    RIM_HEIGHT,
    SIDES,
    build_scene,
    shot_form,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

NOTICES = (
    "NOTICE.txt",
    "mjlab-LICENSE",
    "menagerie-unitree_g1-LICENSE",
    "unitree_mujoco-LICENSE",
)
NET_SCALE = 20000


def encode(data):
    return base64.b64encode(gzip.compress(data, compresslevel=4, mtime=0)).decode(
        "ascii"
    )


def low_detail(xyz, faces, cell):
    """Cluster close vertices for slow players. Pausing always shows full detail."""
    cells = np.rint(xyz / cell).astype(np.int32)
    _, pick, group = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    a, b, c = pick[group.ravel()][faces].T
    return np.column_stack((a, b, c))[(a != b) & (a != c) & (b != c)]


def _hand_shapes(m):
    """Centre lines in the actual moving frames used by the contact solver."""
    shapes = []
    for side in SIDES:
        for part in GEOMETRY:
            geom = m.geom(contact_name(side, part))
            matrix = np.empty(9)
            mj.mju_quat2Mat(matrix, geom.quat)
            delta = geom.size[1] * matrix.reshape(3, 3)[:, 2]
            shapes.append(
                [
                    (geom.pos - delta).tolist(),
                    (geom.pos + delta).tolist(),
                    float(geom.size[0]),
                    region(part) if part in PATCHES else -1,
                ]
            )
    labels = dict(
        middle="中指",
        index="食指",
        ring="无名指",
        little="小指",
        thumb="拇指",
        palm="掌面",
    )
    return {
        "shapes": shapes,
        "count": len(PATCHES),
        "regions": [labels[key] for key in REGIONS],
    }


def geometry(m, *, full_hands=False):
    if (
        m.nbody != 32
        or m.nq != NQ
        or m.body("basketball").id != 31
        or not np.array_equal(m.jnt_bodyid, np.arange(1, 32))
        or not np.array_equal(m.jnt_qposadr[1:], np.arange(7, 37))
        or np.any(m.jnt_pos)
        or np.any(m.qpos0[7:36])
        or not np.array_equal(m.mesh_face, m.mesh_facenormal)
    ):
        raise ValueError("Incompatible G1 joint or surface layout")
    # Each vertex has a float32 position, three signed normal bytes and
    # a byte identifying the rigid body and material. All meshes use local
    # face indices in MuJoCo. Convert these to a common index space here.
    vertex = np.dtype([("p", "<3f4"), ("n", "3i1"), ("code", "u1")])
    pads = [[int(m.geom(key).bodyid[0]), m.geom(key).pos.tolist()] for key in PADS]
    hands = {body for body, _ in pads}
    points, faces, simple, offset = [], [], [], 0
    court = []
    for j in range(m.ngeom):
        g = m.geom(j)
        body = int(g.bodyid[0])
        mat = int(g.matid[0])
        material = m.material(mat).name if mat >= 0 else None
        if body == 0:
            kind = {
                mj.mjtGeom.mjGEOM_BOX: "box",
                mj.mjtGeom.mjGEOM_CAPSULE: "rod",
                mj.mjtGeom.mjGEOM_PLANE: "plane",
            }[g.type[0]]
            court.append(
                [
                    kind,
                    material or g.name,
                    g.pos.tolist(),
                    g.quat.tolist(),
                    g.size.tolist(),
                ]
            )
            continue
        if g.type[0] != mj.mjtGeom.mjGEOM_MESH:
            continue
        mesh = int(g.dataid[0])
        start, size = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
        normal = int(m.mesh_normaladr[mesh])
        first = int(m.mesh_faceadr[mesh])
        tri = m.mesh_face[first : first + m.mesh_facenum[mesh]]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, g.quat)
        transform = rotation.reshape(3, 3).T
        buf = np.empty(size, dtype=vertex)
        buf["p"] = m.mesh_vert[start : start + size] @ transform + g.pos
        vec = m.mesh_normal[normal : normal + size] @ transform
        buf["n"] = np.rint(np.clip(vec, -1, 1) * 127)
        buf["code"] = body + (32 if material == "black" else 0)
        points.append(buf)
        faces.append(tri + offset)
        if full_hands and body in hands:
            # Vertex clustering can visibly open a gap at the point of
            # contact. Keep the measured hand surface even during playback.
            simple.append(tri + offset)
        else:
            simple.append(
                low_detail(buf["p"], tri, 0.0015 if body in hands else 0.004) + offset
            )
        offset += size
    full = np.concatenate(faces).astype("<u4")
    lod = np.concatenate(simple).astype("<u4")
    crown = m.geom("head_collision")
    return {
        "vertices": offset,
        "triangles": len(full),
        "simpleTriangles": len(lod),
        "mesh": encode(
            np.concatenate(points).tobytes() + full.tobytes() + lod.tobytes()
        ),
        "links": [
            [
                int(m.body_parentid[k]),
                m.body_pos[k].tolist(),
                m.body_quat[k].tolist(),
                m.jnt_axis[k - 1].tolist(),
            ]
            for k in range(2, 31)
        ],
        "pads": pads,
        **({"grip": _hand_shapes(m)} if shot_form(m) in MULTI_FINGER else {}),
        "crown": [int(crown.bodyid[0]), crown.pos.tolist(), float(crown.size[0])],
        "elbows": [m.body(side + "_elbow_link").id for side in SIDES],
        "court": court,
        "ballRadius": BALL_RADIUS,
        "netEdges": CORDS.tolist(),
        "netSize": len(KNOTS),
        "netRadius": CORD_RADIUS,
        "netScale": NET_SCALE,
        "rimZ": RIM_HEIGHT,
    }


def compress_net(vertices):
    """Store tick differences of quantized positions, not quantized velocities."""
    relative = vertices.astype(np.float64)
    relative[..., 2] -= RIM_HEIGHT
    quantized = np.rint(relative * NET_SCALE)
    steps = np.diff(quantized, axis=1, prepend=0.0)
    if max(np.abs(quantized).max(), np.abs(steps).max()) > 32767:
        raise ValueError("Net position exceeds the playback encoding range")
    return steps.astype("<i2").tobytes()


def _spot_indices(spots):
    names = [spot.name for spot in SPOTS]
    if spots is None:
        return list(range(len(names)))
    if not spots or len(set(spots)) != len(spots):
        raise ValueError("Select one or more distinct recorded spots")
    return [names.index(name) for name in spots]


def track(model, record, label, *, spots=None):
    indices = _spot_indices(spots)
    checks = []
    state_error = net_error = 0.0
    for i in indices:
        spot = SPOTS[i]
        row = record.shots[i]
        check = replay(
            model, spot, applied_controls=record.commands[i], record_net=True
        )
        state_error = max(
            state_error, float(np.max(np.abs(check.states - record.states[i])))
        )
        if record.net is not None:
            net_error = max(net_error, float(np.max(np.abs(check.net - record.net[i]))))
        metrics = check.metrics
        if record.hand_region_loads_n is not None and not np.allclose(
            record.hand_region_loads_n[i], check.hand_region_loads_n, rtol=0, atol=1e-6
        ):
            raise ValueError(f"Finger loads disagree at {spot.name}")
        if (
            state_error > 1e-7
            or net_error > 2e-6
            or any(metrics[k] != row[k] for k in ("made", "swish", "release_s"))
            or any(
                metrics["hands"][key]["last_load_s"] != row["hands"][key]["last_load_s"]
                for key in SIDES
            )
        ):
            raise ValueError(
                f"Recording and simulated controls disagree at {spot.name}"
            )
        checks.append(check)
    track = encode_track(
        label,
        record.run["recordings"]["policy"]["sha256"],
        [SPOTS[i] for i in indices],
        checks,
        state_error=state_error,
        net_error=net_error,
    )
    if record.inscribed:
        # The distal radius or centre line can change. Keep the hand poses and load order
        # shared, but carry the measured shapes with their own trajectory.
        track["shapes"] = _hand_shapes(model)["shapes"]
    for row, i in zip(track["shots"], indices, strict=True):
        row["spinGate"] = record.shots[i].get("spin_gate")
    return track


def late_tick(centers, release, cutoff=STEPS):
    """Find first completion after cutoff, excluding any later floor bounce."""
    heights = centers[release:, 2]
    floor = np.flatnonzero(heights <= BALL_RADIUS)
    end = release + int(floor[0]) if len(floor) else len(centers) - 1

    def through(last):
        return score(centers[release : last + 1], hit_rim=False, hit_board=False)[
            "made"
        ]

    if through(cutoff):
        raise ValueError("Expected a miss at the standard cutoff")
    if end <= cutoff or not through(end):
        return None
    lo, hi = cutoff, end
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if through(mid):
            hi = mid
        else:
            lo = mid
    return hi


def encode_track(label, digest, spots, checks, *, state_error, net_error):
    """Encode both scored shots and extended disturbance trials."""
    frames = len(checks[0].states)
    channels = np.zeros((len(checks), frames, NQ + 5), dtype="<f4")
    rows = []
    for i, (spot, check) in enumerate(zip(spots, checks, strict=True)):
        metrics = check.metrics
        channels[i, :, :NQ] = check.states[:, :NQ]
        # Hand contact is scored for the first 1.9 s. A returning ball
        # counts as a separate body contact and never changes release time.
        channels[i, : len(check.hand_loads_n), NQ : NQ + 2] = check.hand_loads_n
        channels[i, :-1, NQ + 2] = check.arm_gaps_m * 1000
        channels[i, :-1, NQ + 3 :] = check.foot_loads_n
        turn_ms = metrics["right_hand_turn"]["below_wrist_ms"]
        dip = None
        if turn_ms is not None:
            dip = round((metrics["release_s"] + turn_ms / 1000) / DT)
        minimum, side = np.unravel_index(
            check.foot_loads_n.argmin(), check.foot_loads_n.shape
        )
        net = metrics.get("net", {})
        ball = check.states[:, 36:39]
        near_rim = int(
            np.argmin(np.linalg.norm(ball[: STEPS + 1] - [0, 0, RIM_HEIGHT], axis=1))
        )
        floor = np.flatnonzero(
            (ball[:-1, 2] <= BALL_RADIUS + 0.002) & (ball[1:, 2] > ball[:-1, 2])
        )
        contact = metrics.get("post_shot_ball_impact")
        rows.append(
            {
                "name": spot.name,
                "angle": spot.angle,
                "yawError": float(spot.aim_error),
                "distance": spot.distance,
                "origin": spot.origin.tolist(),
                "left": round(metrics["hands"]["left"]["last_load_s"] / DT),
                "right": round(metrics["hands"]["right"]["last_load_s"] / DT),
                "dip": dip,
                "lightest": int(minimum),
                "lightFoot": int(side),
                "net": [
                    None if net.get(k) is None else round(net[k] / DT)
                    for k in ("first_contact_s", "last_contact_s")
                ],
                "closest": round(metrics["closest_arm_s"] / DT),
                "nearLink": metrics["closest_arm_geom"],
                "apex": metrics["apex_m"],
                "apexTick": int(np.argmax(ball[: STEPS + 1, 2])),
                "backspin": metrics["backspin_rad_s"],
                "made": metrics["made"],
                "swish": metrics["swish"],
                "releaseSpeed": metrics["release_speed_m_s"],
                "nearRim": near_rim,
                "bounce": int(floor[0]) if len(floor) else None,
                "impact": round(contact["time_s"] / DT) if contact else None,
            }
        )
        if frames > STEPS + 1 and not metrics["made"]:
            completion = late_tick(ball, round(metrics["release_s"] / DT))
            if completion is not None:
                rows[-1]["lateTick"] = completion
    net_data = (
        compress_net(np.stack([r.net for r in checks]))
        if checks[0].net is not None
        else b""
    )
    patches = {}
    if getattr(checks[0], "hand_patch_loads_n", None) is not None:
        forces = np.asarray([r.hand_patch_loads_n for r in checks], dtype="<f4")
        patches["loads"] = encode(forces.tobytes())
    return {
        **patches,
        "label": label,
        "sha256": digest,
        "maxStateDelta": state_error,
        "maxNetDelta": net_error,
        "shots": rows,
        "data": encode(channels.tobytes() + net_data),
    }


def export(
    evaluation,
    output,
    notices,
    *,
    previous=None,
    encoders=None,
    baseline=None,
    spots=None,
    source=None,
):
    record = load_recording(evaluation)
    form = record.run.get("form")
    if form not in ("overhead", *MULTI_FINGER) or record.run.get("encoders_sha256"):
        raise ValueError("Expected an overhead or multi-finger recording")
    court = record.run.get("court", "original")
    model = build_scene(
        source,
        form=form,
        court=court,
        inscribed=record.inscribed,
        free_start=record.free_start,
        relaxed=record.relaxed,
        smooth=record.smooth,
        cradle=record.cradle,
        middle_capsule=record.middle_capsule,
    )
    spin = "spin_active" in record.shots[0]
    if baseline is not None and (not spin or not previous):
        raise ValueError("A pre-hold comparison needs both the hold and the spin run")
    hold = None
    tracks = [track(model, record, "后旋控制" if spin else "当前动作", spots=spots)]
    for path, label, joints in (
        (previous, "双手保持" if spin else "上一版", False),
        (encoders, "纯关节", True),
    ):
        if path is None:
            continue
        target = load_recording(path)
        keys = ["form", "world_sha256", "court_sha256", "policy_sha256"]
        if joints:
            keys.extend(("steering_sha256", "recovery_sha256"))
        if (
            target.run.get("court", "original") != court
            or bool(target.run.get("encoders_sha256")) != joints
            or any(record.run.get(k) != target.run.get(k) for k in keys)
            or (
                not joints
                and not spin
                and target.run["recovery_sha256"] == record.run["recovery_sha256"]
            )
        ):
            raise ValueError(f"Incompatible recording in {path}")
        if spin and not joints:
            from audit_g1_spin import verify_pair

            verify_pair(target, record)
            hold = target
        tracks.append(track(model, target, label, spots=spots))
    if baseline is not None:
        from audit_g1_hold import verify_hold

        initial = load_recording(baseline)
        verify_hold(initial, hold)
        tracks.append(track(model, initial, "原随挥", spots=spots))
    return publish(
        output,
        notices,
        source,
        tracks,
        court,
        record.net is not None,
        STEPS + 1,
        form=form,
    )


def asset_notices(notices):
    content = {name: (notices / name).read_text(encoding="utf-8") for name in NOTICES}
    if not all(s.strip() for s in content.values()):
        raise ValueError("Missing asset notice")
    return content


def write_viewer(output, payload, *, template_name="g1_3d"):
    """Embed verified motion, meshes and the two common rendering modules."""
    template = Path(__file__).with_name(template_name + ".html")
    page = template.read_text(encoding="utf-8")
    for token, script in (
        ("__SCENE__", "g1_3d_scene.js"),
        ("__SECTION__", "g1_3d_section.js"),
        ("__PLAYER__", template_name + ".js"),
    ):
        if page.count(token) != 1:
            raise ValueError(f"Missing {script} template slot")
        page = page.replace(
            token, template.with_name(script).read_text(encoding="utf-8")
        )
    if page.count("__RECORDING__") != 1:
        raise ValueError("Invalid G1 viewer template")
    data = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    output.mkdir(parents=True, exist_ok=True)
    viewer = output / "index.html"
    viewer.write_text(
        page.replace("__RECORDING__", data.replace("<", r"\u003c")), encoding="utf-8"
    )
    return viewer


def publish(
    output,
    notices,
    source,
    tracks,
    court,
    net,
    frames,
    *,
    form="overhead",
    initial_view=None,
):
    content = asset_notices(notices)
    model = visual_model(source, 64, 64, form=form)
    payload = {
        "schema": 2,
        "dt": DT,
        "frames": frames,
        "handSteps": STEPS,
        "courtType": court,
        "net": net,
        "assets": content,
        "g1": G1_SHA256,
        "tracks": tracks,
        **geometry(model, full_hands=any("meshGaps" in t for t in tracks)),
    }
    if initial_view is not None:
        payload["initialView"] = initial_view
    viewer = write_viewer(output, payload)
    info = {
        "kind": "basketball-3d-playback",
        "form": form,
        "sha256": file_sha256(viewer),
        "bytes": viewer.stat().st_size,
        "links": 30,
        "triangles": payload["triangles"],
        "court": court,
        "time_step_s": DT,
        "frames": frames,
        "net_rounding_per_axis_m": 0.5 / NET_SCALE if payload["net"] else None,
        "tracks": [
            {k: x[k] for k in ("label", "sha256", "maxStateDelta", "maxNetDelta")}
            for x in tracks
        ],
    }
    write_json(output / "run.json", info)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evaluation", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--notices", type=Path, required=True, help="G1 asset notice and license files"
    )
    p.add_argument("--previous", type=Path)
    p.add_argument("--encoders", type=Path)
    p.add_argument(
        "--spots",
        nargs="+",
        choices=[s.name for s in SPOTS],
        help="export just these recorded shots in the given order on every track",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        help="same shot before the two-hand hold supplied with --previous",
    )
    p.add_argument("--source", type=Path, help="Path to the supported G1 XML")
    print(json.dumps(export(**vars(p.parse_args())), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
