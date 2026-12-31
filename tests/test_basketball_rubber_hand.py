"""Physical and geometric invariants of the complete rubber hand fit."""

import os
import xml.etree.ElementTree as ET
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


@pytest.fixture
def geometry(monkeypatch):
    for dep in ("scipy", "trimesh"):
        pytest.importorskip(dep)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_rubber_geometry

    return g1_rubber_geometry


def test_axis_to_triangle_cases(geometry):
    query = geometry.axis_clearance
    face = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    cases = (
        ([[0.5, 1, -1], [0.5, 1, 2]], 0),  # through the face
        ([[0.5, 1, 2]], 2),  # projected strictly inside
        ([[0.5, 1, 2], [0.5, 1, 2]], 2),  # coincident capsule ends
        ([[3, 4, 0]], 2.4),  # projection onto the hypotenuse
        ([[-2, 1, 3], [6, 1, 3]], 3),  # both ends outside, parallel
        ([[-1, -1, 0], [2, -1, 0]], 1),  # collinear projections
        ([[1, -1, -2], [1, -1, 2]], 1),  # two skew segments
        ([[3, 0, -1], [3, 0, 1]], 0),  # vertex
        ([[-3, -4, 0]], 5),
    )
    for pts, target in cases:
        for scale in (1, 1e-4):
            triangles = np.array([face, face[::-1]]) * scale
            got = query(triangles, np.array(pts[::-1]) * scale)
            np.testing.assert_allclose(got, target * scale, atol=1e-11, rtol=0)
    edge = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(
        query([edge, edge * 0], [[0.5, 1, 0]]), [1, np.sqrt(1.25)]
    )
    for bad in ([], [[1, 2, np.nan]], np.zeros((3, 3))):
        with pytest.raises(ValueError):
            query([face], bad)


def test_closed_orientation_and_graph(geometry):
    tetra = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    mesh = tetra[[[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]]]
    geometry.require_closed(mesh)
    with pytest.raises(ValueError, match="closed"):
        geometry.require_closed(mesh[:-1])
    mesh[0] = mesh[0, ::-1]
    with pytest.raises(ValueError, match="closed"):
        geometry.require_closed(mesh)
    a = np.array([0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.6])
    b = np.array([1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 0.6])
    c = np.array([1.0, 2.0, 0.0, 0.5])
    for x, y in ((a, b), (b, a), (b, c), (a, c)):
        gap, s, t, d = geometry.closest(x, y)
        inv, u, v, r = geometry.closest(y, x)
        np.testing.assert_allclose([gap, s, t], [inv, v, u], atol=1e-12)
        np.testing.assert_allclose(d, -r, atol=1e-12)
    graph = geometry.connected({"a": a, "b": b, "c": c})
    np.testing.assert_allclose([row["overlap_mm"] for row in graph], [0.2, 0.1])
    for bad in ({"a": a, "c": c}, {"a": a, "c": [1, 2, 3, -1]}):
        with pytest.raises(ValueError):
            geometry.connected(bad)
    with pytest.raises(ValueError):
        geometry.connected({"a": a, "b": b, "c": c}, threshold=0.15)


@pytest.fixture(scope="module")
def courts(tmp_path_factory):
    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Needs stock G1 assets")
    from embodiedforge.basketball.hand_geometry import HandFit
    from embodiedforge.basketball.scene import (
        DISTAL_CAPSULES_SHA256,
        MIDDLE_CAPSULE_SHA256,
        RUBBER_CAPSULES_SHA256,
        build_scene,
        scene_xml,
    )

    root = tmp_path_factory.mktemp("rubber")
    paths = []
    for tag, digest in (
        (False, MIDDLE_CAPSULE_SHA256),
        (True, DISTAL_CAPSULES_SHA256),
        (HandFit.RUBBER, RUBBER_CAPSULES_SHA256),
    ):
        path = root / f"model-{int(tag)}.xml"
        raw = ET.tostring(
            scene_xml(form="adaptive", middle_capsule=True, distal_capsules=tag)
        )
        assert sha256(raw).hexdigest() == digest
        path.write_bytes(raw)
        paths.append(path)
    for i in (0, 2):
        assert (
            ET.tostring(
                scene_xml(paths[i], form="adaptive", distal_capsules=HandFit.RUBBER)
            )
            == paths[2].read_bytes()
        )
    with pytest.raises(ValueError):
        scene_xml(paths[1], form="adaptive", distal_capsules=HandFit.RUBBER)
    with pytest.raises(ValueError):
        scene_xml(paths[2], form="adaptive", distal_capsules=True)
    return tuple(build_scene(path, form="adaptive") for path in paths)


def test_approved_geometry_and_deployment(courts, geometry):
    from evaluate_g1_drive_transfer import _check_lifts

    from embodiedforge.basketball.hand_geometry import (
        HOUSING,
        PATCHES,
        RUBBER_MM,
        HandFit,
        contact_name,
        hand_fit,
    )
    from embodiedforge.basketball.motion import contract
    from embodiedforge.basketball.scene import (
        MIDDLE_CAPSULE_SHA256,
        RUBBER_CAPSULES_SHA256,
        SIDES,
    )

    old, tips, new = courts
    assert hand_fit(old).flag is False
    assert hand_fit(tips).flag is True
    assert hand_fit(new) == HandFit.RUBBER
    assert set(RUBBER_MM) == set(PATCHES)
    assert set(HOUSING).isdisjoint(RUBBER_MM)
    keep = np.ones(new.ngeom, dtype=bool)
    for side in SIDES:
        for patch in PATCHES:
            keep[new.geom(contact_name(side, patch)).id] = False
    for name in ("geom_size", "geom_pos", "geom_quat", "geom_type"):
        np.testing.assert_array_equal(
            getattr(old, name)[keep], getattr(new, name)[keep]
        )
    for name in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "geom_margin",
        "geom_gap",
        "geom_friction",
        "geom_solimp",
        "geom_solref",
        "geom_contype",
        "geom_conaffinity",
        "actuator_gainprm",
        "actuator_forcerange",
    ):
        np.testing.assert_array_equal(getattr(old, name), getattr(new, name))
    base = dict(contract=contract(old), court_sha256=MIDDLE_CAPSULE_SHA256)
    final = dict(contract=contract(new), court_sha256=RUBBER_CAPSULES_SHA256)
    _check_lifts(base, final)
    for key in (
        "rubber_patches_mm",
        "distal_tips_mm",
        "inscribed_radii_mm",
        "joint_names",
    ):
        with pytest.raises(ValueError, match="fitted"):
            _check_lifts(base, dict(final, contract={**final["contract"], key: {}}))
    with pytest.raises(ValueError, match="original middle"):
        _check_lifts(
            {**base, "contract": {**base["contract"], "rubber_patches_mm": {}}}, final
        )


def test_compiled_native_and_render_mesh(courts, geometry):
    from audit_g1_distal_surfaces import compare_caps

    from embodiedforge.basketball.arena import visual_model
    from embodiedforge.basketball.hand_geometry import (
        DISTAL_MM,
        PATCHES,
        HandFit,
        contact_name,
        distal_shape,
    )
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import BALL_RADIUS, SIDES

    _, tips, solver = courts
    view = visual_model(None, 64, 64, form="adaptive", distal_capsules=HandFit.RUBBER)
    with pytest.raises(ValueError, match="full rubber"):
        geometry.certify(tips, view)
    report = geometry.certify(solver, view)
    data = mj.MjData(solver)
    data.qpos[:] = reference(solver)[0]
    for side in SIDES:
        row = report["hands"][side]
        assert set(row["parts"]) == set(PATCHES)
        assert len(row["links"]) == len(PATCHES) - 1
        assert row["min_surface_mm"] >= geometry.MIN_WALL_MM
        assert row["min_overlap_mm"] >= geometry.MIN_OVERLAP_MM
        link = solver.body(f"{side}_wrist_yaw_link").id
        for part in DISTAL_MM:
            pts, r = distal_shape(side, part, profile=HandFit.RUBBER)
            local = pts.mean(0) + (BALL_RADIUS + r) * np.eye(3)
            _, gaps, _ = compare_caps(local, side, part, distal_capsules=HandFit.RUBBER)
            i = solver.geom(contact_name(side, part)).id
            for v, gap in zip(local, gaps, strict=True):
                mj.mj_kinematics(solver, data)
                data.qpos[36:39] = data.xpos[link] + data.xmat[link].reshape(3, 3) @ v
                mj.mj_fwdPosition(solver, data)
                actual = mj.mj_geomDistance(
                    solver, data, solver.geom("ball").id, i, 0.02, None
                )
                assert gap == pytest.approx(1000 * actual, abs=1e-8)
    view.geom(contact_name("left", "palm")).size[0] += 0.00001
    with pytest.raises(ValueError, match="palm"):
        geometry.certify(solver, view)
