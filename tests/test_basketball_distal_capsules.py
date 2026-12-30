"""The fitted long fingertips must agree in the solver, camera and analysis."""

import os
import xml.etree.ElementTree as ET
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


@pytest.fixture(scope="module")
def courts(tmp_path_factory):
    from embodiedforge.basketball.scene import (
        DISTAL_CAPSULES_SHA256,
        MIDDLE_CAPSULE_SHA256,
        build_scene,
        scene_xml,
    )

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Needs the original G1 meshes")
    root = tmp_path_factory.mktemp("distal")
    old = root / "middle.xml"
    old.write_bytes(ET.tostring(scene_xml(form="adaptive", middle_capsule=True)))
    new = root / "distal.xml"
    new.write_bytes(ET.tostring(scene_xml(form="adaptive", distal_capsules=True)))
    assert sha256(old.read_bytes()).hexdigest() == MIDDLE_CAPSULE_SHA256
    assert sha256(new.read_bytes()).hexdigest() == DISTAL_CAPSULES_SHA256
    for path in old, new:
        assert (
            ET.tostring(scene_xml(path, form="adaptive", distal_capsules=True))
            == new.read_bytes()
        )
    return tuple(build_scene(path, form="adaptive") for path in (old, new))


def test_only_long_fingertips_change(courts, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import _check_lifts

    from embodiedforge.basketball.hand_geometry import (
        DISTAL_MM,
        contact_name,
        has_distal_capsules,
        has_middle_capsule,
        validate_hand,
    )
    from embodiedforge.basketball.motion import contract, reference
    from embodiedforge.basketball.scene import (
        DISTAL_CAPSULES_SHA256,
        MIDDLE_CAPSULE_SHA256,
        SIDES,
    )

    old, new = courts
    assert new.neq == new.nmocap == 0
    assert has_middle_capsule(new) and has_distal_capsules(new)
    assert not has_distal_capsules(old)
    for before, after in zip(reference(old), reference(new), strict=True):
        np.testing.assert_array_equal(before, after)
    keep = np.ones(new.ngeom, dtype=bool)
    for side in SIDES:
        validate_hand(new, side)
        for part in DISTAL_MM:
            i = new.geom(contact_name(side, part)).id
            keep[i] = False
            assert new.geom_type[i] == (
                mj.mjtGeom.mjGEOM_SPHERE
                if part == "little"
                else mj.mjtGeom.mjGEOM_CAPSULE
            )
    assert (~keep).sum() == 8
    for field in ("geom_size", "geom_pos", "geom_quat", "geom_type"):
        np.testing.assert_array_equal(
            getattr(old, field)[keep], getattr(new, field)[keep]
        )
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "geom_solref",
        "geom_solimp",
        "geom_margin",
        "geom_gap",
        "geom_contype",
        "geom_conaffinity",
        "geom_friction",
    ):
        np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
    base = dict(contract=contract(old), court_sha256=MIDDLE_CAPSULE_SHA256)
    final = dict(contract=contract(new), court_sha256=DISTAL_CAPSULES_SHA256)
    _check_lifts(base, final)
    for name, value in (
        ("control_period_s", 0.004),
        ("distal_tips_mm", {}),
        ("inscribed_radii_mm", {}),
    ):
        with pytest.raises(ValueError, match="distal tips"):
            _check_lifts(base, dict(final, contract={**final["contract"], name: value}))


def test_tip_gaps_match_native_solver_and_both_camera_models(courts, monkeypatch):
    for dep in ("scipy", "trimesh"):
        pytest.importorskip(dep)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_distal_surfaces import compare_caps

    from embodiedforge.basketball.arena import visual_model
    from embodiedforge.basketball.hand_geometry import (
        DISTAL_MM,
        contact_name,
        distal_shape,
        has_distal_capsules,
        validate_hand,
    )
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import BALL_RADIUS, SIDES

    _, m = courts
    view = visual_model(None, 64, 64, form="adaptive", distal_capsules=True)
    assert has_distal_capsules(view)
    data = mj.MjData(m)
    data.qpos[:] = reference(m)[0]
    rng = np.random.default_rng(20261228)
    for side in SIDES:
        validate_hand(view, side)
        j = m.body(f"{side}_wrist_yaw_link").id
        for part in DISTAL_MM:
            a, radius = distal_shape(side, part)
            i = m.geom(contact_name(side, part)).id
            neighbor = rng.normal(size=(10, 3))
            neighbor /= np.linalg.norm(neighbor, axis=1, keepdims=True)
            ball = a.mean(0) + neighbor * (
                BALL_RADIUS + radius + np.linspace(-0.0009, 0.0012, 10)[:, None]
            )
            original, fitted, t = compare_caps(ball, side, part, distal_capsules=True)
            np.testing.assert_array_equal(original, compare_caps(ball, side, part)[0])
            assert np.all((t >= 0) & (t <= 1))
            for v, gap in zip(ball, fitted, strict=True):
                mj.mj_kinematics(m, data)
                data.qpos[36:39] = data.xpos[j] + data.xmat[j].reshape(3, 3) @ v
                mj.mj_fwdPosition(m, data)
                actual = mj.mj_geomDistance(m, data, m.geom("ball").id, i, 0.02, None)
                assert gap == pytest.approx(1000 * actual, abs=1e-8)
    with pytest.raises(ValueError):
        distal_shape("left", "thumb")
    with pytest.raises(ValueError):
        distal_shape("upper", "index")
