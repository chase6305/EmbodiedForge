"""Regression tests for the free-ball start of the adaptive G1 shot."""

import hashlib
import os
import xml.etree.ElementTree as ET
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


@pytest.fixture(scope="module")
def courts():
    from embodiedforge.basketball.scene import build_scene

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires a local G1 asset")
    return build_scene(form="adaptive", inscribed=True), build_scene(
        form="adaptive", free_start=True
    )


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_free_start_xml_and_contract(courts, tmp_path):
    from embodiedforge.basketball import pickup
    from embodiedforge.basketball.motion import contract
    from embodiedforge.basketball.scene import (
        FREE_START_COURT_SHA256,
        build_scene,
        scene_xml,
    )

    held, free = courts
    assert pickup.program(held) is None
    assert contract(free) == {**contract(held), "free_start": pickup.program(free)}
    assert free.neq == held.neq == 0
    for key in (
        "body_mass",
        "body_inertia",
        "geom_size",
        "geom_pos",
        "geom_solref",
        "geom_solimp",
        "geom_margin",
        "geom_gap",
        "actuator_gainprm",
        "actuator_biasprm",
        "jnt_actfrcrange",
    ):
        np.testing.assert_array_equal(getattr(free, key), getattr(held, key))
    path = tmp_path / "court.xml"
    for fitted in (False, True):
        src = scene_xml(form="adaptive", inscribed=fitted)
        path.write_bytes(ET.tostring(src, encoding="utf-8"))
        xml = ET.tostring(
            scene_xml(path, form="adaptive", free_start=True), encoding="utf-8"
        )
        assert hashlib.sha256(xml).hexdigest() == FREE_START_COURT_SHA256
        path.write_bytes(xml)
        assert contract(build_scene(path, form="adaptive")) == contract(free)
        assert (
            ET.tostring(
                scene_xml(path, form="adaptive", free_start=True), encoding="utf-8"
            )
            == xml
        )
    with pytest.raises(ValueError, match="adaptive"):
        scene_xml(form="cupped", free_start=True)
    invalid = build_scene(path, form="adaptive")
    invalid.numeric_data[-1] += 1
    with pytest.raises(ValueError, match="free-start"):
        contract(invalid)


def test_arm_prefix_is_local_and_unassisted(courts):
    from embodiedforge.basketball import pickup
    from embodiedforge.basketball.motion import SETTLE, SPOTS, reference
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import DT, GRAVITY

    held, free = courts
    q0, u0 = reference(held)
    q, u = reference(free)
    end = max(b for _, b in pickup.INTERVALS)
    np.testing.assert_array_equal(u[:, :15], u0[:, :15])
    np.testing.assert_array_equal(u[end:], u0[end:])
    np.testing.assert_array_equal(q[:22], q0[:22])
    np.testing.assert_array_equal(q[39:], q0[39:])
    np.testing.assert_allclose(q[36:39] - q0[36:39], [0, 0, 0.008], rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        q[22:36] - q0[22:36], np.array(pickup.POSE) * 1e-6, atol=1e-15
    )
    assert 0 < abs(u - u0).max() < 0.002
    with pytest.raises(ValueError, match="pulses"):
        pickup.basis(SETTLE, [(0, SETTLE)])
    data = mj.MjData(free)
    data.qpos[:] = q
    mj.mj_fwdPosition(free, data)
    assert free.geom("ball").id not in data.contact.geom
    shot = replay(free, SPOTS[5])
    np.testing.assert_array_equal(shot.states[0, 43:], 0)
    active = shot.hand_loads_n[:SETTLE] > 1e-6
    ticks = np.arange(SETTLE)
    np.testing.assert_array_equal(active, ticks[:, None] >= [13, 12])
    k = ticks[:13]
    states = shot.states[k]
    np.testing.assert_allclose(states[:, -4], -GRAVITY * DT * k, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        states[:, 38], q[38] - GRAVITY * DT**2 * k * (k + 1) / 2, rtol=0, atol=1e-12
    )


def test_free_start_contact_and_mesh(courts, scripts):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    pytest.importorskip("PIL")
    from audit_g1_free_start import ballistic, capture, capture_summary
    from audit_g1_hands import LoadedMesh
    from audit_g1_patches import PatchRays, merge_rays
    from prepare_g1_free_start import check_start
    from render_g1_free_start import timeline

    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import g1_path

    if not (g1_path().parent / "assets").is_dir():
        pytest.skip("Requires original G1 meshes")
    held, free = courts
    with pytest.raises(ValueError, match="clearance"):
        check_start(held)
    limits = check_start(free)
    shot = replay(free, SPOTS[5])
    mesh = LoadedMesh()
    info = capture(shot, mesh, free=True)
    rays = PatchRays(mesh, shot, 5)
    with pytest.raises(ValueError, match="Unvisited"):
        rays.report()
    counts, loaded = mesh.trace(shot, on_loaded_step=rays)
    capture_gaps = mesh.gaps(shot.states[:20])
    assert np.all(capture_gaps[0] > 0) and np.all(capture_gaps[-1] < 0)
    assert np.isnan(loaded[0]).all() and np.isfinite(capture_gaps).all()
    mask = np.isfinite(loaded[:20])
    np.testing.assert_allclose(capture_gaps[mask], loaded[:20][mask], atol=1e-9)
    with pytest.raises(ValueError, match="boolean"):
        mesh.gaps(shot.states[:20], active=mask[:, 0])
    result = merge_rays([rays.report()], counts)
    records = [r for parts in result.values() for r in parts.values()]
    assert sum(r["samples"] for r in records) == np.count_nonzero(
        shot.hand_patch_loads_n > 1e-6
    )
    assert all(r["maximum"]["mm"] <= 0 and r["maximum"]["index"] == 5 for r in records)
    with pytest.raises(ValueError, match="count mismatch"):
        merge_rays([rays.report()] * 2, counts)
    assert info["first_ticks"] == [13, 12]
    summary = capture_summary([info])
    assert summary["first_hand_ms"] == 24 and summary["last_hand_ms"] == 26
    assert summary["shots_unloaded_at_reset"] == summary["shots_clear_at_reset"] == 1
    assert summary["shots_with_breaks"] == summary["separated_loads"] == 0
    assert summary["loaded_samples"] == info["loaded_samples"]
    assert info["gravity_max_error_m"] < 1e-12
    assert info["separated_loads"] == 0
    assert not info["broken_support"]
    assert info["min_guard_gap_mm"] > 5
    for i, row in enumerate(limits.values()):
        assert row["wide_lower_bound_mm"] > 0
        assert row["nominal_gap_mm"] == pytest.approx(info["initial_gap_mm"][i])
    assert timeline(12, 13)[2][1] == 12
    with pytest.raises(ValueError, match="successive"):
        timeline(12, 12)
    fake = shot.states.copy()
    fake[5, 38] += 1e-4
    with pytest.raises(AssertionError):
        ballistic(fake, 12)


def test_rebase_preserves_encoder_policy(courts, scripts):
    torch = pytest.importorskip("torch")
    from prepare_g1_free_start import rebase

    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.policy import make_policy, prefix

    held, free = courts
    policy = make_policy(held)
    policy.reset_feedback(DRIVE_MODES)
    policy.enable_stance_feedback()
    policy.enable_near_stance()
    g = torch.Generator().manual_seed(912)
    with torch.no_grad():
        for param in (
            policy.projection,
            policy.origin,
            policy.feedback,
            policy.stance_sensor,
            policy.stance_rate,
        ):
            param.normal_(0, 0.03, generator=g)
        probe = torch.from_numpy(np.array(policy.probes(held)))
        before = policy(probe)
        signal = policy.drive_signal(probe[:, 2:])
        previous = policy.center.clone()
        assert rebase(policy, free) < 1e-11
        assert not torch.equal(previous, policy.center)
        torch.testing.assert_close(policy.center, prefix(free, np.zeros((1, 3)))[1])
        torch.testing.assert_close(
            signal, policy.drive_signal(probe[:, 2:]), rtol=0, atol=1e-11
        )
        torch.testing.assert_close(before, policy(probe), rtol=0, atol=1e-11)


def test_opening_gradient_checks_state_and_controls(courts, scripts):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from fit_g1_free_start import Grasp, derivative_check

    from embodiedforge.basketball import pickup

    problem = Grasp()
    point = torch.zeros((1 + len(pickup.INTERVALS), 14), dtype=torch.float64)
    check = derivative_check(problem, point)
    assert check["passed"]
    assert abs(check["analytic"]) > 0.1
