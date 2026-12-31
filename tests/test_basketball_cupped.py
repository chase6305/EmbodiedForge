"""Cupped G1 hands, contact attribution, control clocks and launch gradients."""

import hashlib
import os
import xml.etree.ElementTree as ET
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


def test_palm_clip_keeps_only_original_faces(monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_hands import clip_palm

    # The first triangle loses one quarter of its area. The second has
    # one vertex exactly on the cut, and the third touches it at one point.
    faces = np.array(
        [
            [[-1, 0, 0], [-1, 2, 0], [1, 0, 0]],
            [[-1, 0, 1], [0, 2, 1], [1, 0, 1]],
            [[0, 0, 2], [1, 2, 2], [1, 0, 2]],
        ],
        dtype=float,
    )
    result = clip_palm(faces, faces[:, :, 0])
    assert result.shape == (3, 3, 3)
    assert (result[:, :, 0] <= 0).all()
    assert (np.ptp(result[:, :, 2], axis=1) == 0).all()
    a, b, c = result.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    assert areas.min() > 0
    assert areas.sum() == pytest.approx(2.5)
    with pytest.raises(ValueError, match="whole hand"):
        clip_palm(faces, np.ones((3, 3)))


@pytest.fixture(scope="module")
def cupped():
    from embodiedforge.basketball.scene import build_scene

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires a local G1 asset")
    return build_scene(form="cupped")


def test_canonical_courts_and_profile_isolation(cupped, tmp_path):
    from embodiedforge.basketball.hand_geometry import GEOMETRY, contact_name
    from embodiedforge.basketball.scene import (
        COURT_SHA256,
        SIDES,
        build_scene,
        scene_xml,
        shot_form,
    )

    for form, digest in COURT_SHA256.items():
        xml = ET.tostring(scene_xml(form=form), encoding="utf-8")
        assert hashlib.sha256(xml).hexdigest() == digest
    path = tmp_path / "court.xml"
    path.write_bytes(ET.tostring(scene_xml(form="cupped"), encoding="utf-8"))
    with pytest.raises(ValueError, match="does not match"):
        build_scene(path, form="overhead")
    m = build_scene(path, form="cupped", mass=0.58, friction=0.78)
    assert shot_form(m) == "cupped" and m.neq == 0
    assert m.body("basketball").mass[0] == 0.58
    assert m.geom("ball").friction[0] == 0.78
    for side in SIDES:
        geometries = [m.geom(contact_name(side, part)) for part in GEOMETRY]
        assert len({g.id for g in geometries}) == 27
        assert all(g.friction[0] == 0.78 for g in geometries)
        assert sum(g.type[0] == mj.mjtGeom.mjGEOM_CAPSULE for g in geometries) == 22
    m.geom("left_index_contact").size[0] += 0.001
    with pytest.raises(ValueError, match="geometry"):
        shot_form(m)


def test_inscribed_fingertips_are_explicit_and_portable(cupped, tmp_path):
    from embodiedforge.basketball.hand_geometry import (
        GEOMETRY,
        INSCRIBED_MM,
        contact_name,
        inscribed,
    )
    from embodiedforge.basketball.motion import contract
    from embodiedforge.basketball.scene import (
        INSCRIBED_COURT_SHA256,
        SIDES,
        build_scene,
        scene_xml,
        shot_form,
    )

    old = build_scene(form="adaptive")
    assert not inscribed(old)
    with pytest.raises(ValueError, match="adaptive"):
        scene_xml(form="cupped", inscribed=True)
    path = tmp_path / "court.xml"
    xml = ET.tostring(scene_xml(form="adaptive", inscribed=True), encoding="utf-8")
    assert hashlib.sha256(xml).hexdigest() == INSCRIBED_COURT_SHA256
    path.write_bytes(xml)
    assert ET.tostring(scene_xml(path, form="adaptive"), encoding="utf-8") == xml
    with pytest.raises(ValueError, match="does not match"):
        build_scene(path, form="cupped")
    m = build_scene(path, form="adaptive")
    assert inscribed(m) and shot_form(m) == "adaptive" and m.neq == 0
    assert contract(m) == {**contract(old), "inscribed_radii_mm": INSCRIBED_MM}
    np.testing.assert_array_equal(m.body_mass, old.body_mass)
    np.testing.assert_array_equal(m.body_inertia, old.body_inertia)
    expected = old.geom_size.copy()
    for side in SIDES:
        for part, r in INSCRIBED_MM.items():
            assert 0 < r < GEOMETRY[part][-1]
            expected[m.geom(contact_name(side, part)).id, 0] = r / 1000
    np.testing.assert_array_equal(m.geom_size, expected)
    for field in ("geom_pos", "geom_quat", "geom_margin", "geom_gap"):
        np.testing.assert_array_equal(getattr(m, field), getattr(old, field))
    m.geom("right_index_contact").size[0] += 1e-6
    with pytest.raises(ValueError, match="geometry"):
        shot_form(m)


def test_remeasure_fingertip_centrelines_and_transfer(cupped, tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    pytest.importorskip("torch")
    from embodiedforge.basketball.hand_geometry import INSCRIBED_MM
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy
    from embodiedforge.basketball.scene import SIDES, build_scene, g1_path
    from embodiedforge.runtime.artifacts import write_json

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from calibrate_g1_fingertips import calibrate

    if not (g1_path().parent / "assets").is_dir():
        pytest.skip("Requires original G1 meshes")
    model = build_scene(form="adaptive")
    first = tmp_path / "first.json"
    policy = make_policy(model)
    policy.enable_stance_feedback()
    policy.enable_near_stance()
    weights = checkpoint(policy, model)
    write_json(first, weights)
    path = tmp_path / "fitted"
    report = calibrate(path, initial=first)
    for part, row in report["parts"].items():
        for side in SIDES:
            assert row[side]["minimum_radius_mm"] >= INSCRIBED_MM[part]
            assert row[side]["upper_bound_mm"] - row[side]["minimum_radius_mm"] < 1.1e-5
    fitted = build_scene(path / "court.xml", form="adaptive")
    with pytest.raises(ValueError, match="Incompatible"):
        read_policy(model, path)
    with pytest.raises(ValueError, match="Incompatible"):
        read_policy(fitted, first)
    restored = checkpoint(read_policy(fitted, path), fitted)
    assert restored == {**weights, "contract": restored["contract"]}


def test_unassisted_hold_and_force_conservation(cupped):
    from embodiedforge.basketball.hand_geometry import HOUSING, REGIONS, contact_name
    from embodiedforge.basketball.hands import HandTrace
    from embodiedforge.basketball.motion import SPOTS, STEPS, contract, reference
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import SIDES

    q, commands = reference(cupped)
    assert commands.shape == (STEPS, 29)
    assert (commands >= cupped.jnt_range[1:30, 0]).all()
    assert (commands <= cupped.jnt_range[1:30, 1]).all()
    limits = contract(cupped)
    assert (limits["decision_step"], limits["window_steps"]) == (164, 140)
    trace = HandTrace(cupped, 1)
    assert len(trace.pads) == 46
    for side in SIDES:
        for name in HOUSING:
            assert cupped.geom(contact_name(side, name)).id not in trace.pads
    record = replay(cupped, SPOTS[4])
    np.testing.assert_array_equal(record.states[0, 43:], 0)
    np.testing.assert_allclose(
        record.states[0, 36:39] - q[36:39], [-2, 0, 0], atol=1e-12
    )
    loads = record.hand_region_loads_n
    assert loads.shape == (STEPS, 2, len(REGIONS))
    np.testing.assert_allclose(loads.sum(2), record.hand_loads_n, atol=1e-10)
    np.testing.assert_allclose(
        record.hand_patch_loads_n.sum(2), record.hand_loads_n, atol=1e-10
    )
    np.testing.assert_array_equal(
        loads[0] >= 0.1, [[True, True, True, False, False, False]] * 2
    )
    assert (record.hand_loads_n[:210] > 0).all()
    assert not np.any(record.hand_loads_n[280:])
    assert record.metrics["motion_valid"]
    for side in SIDES:
        hand = record.metrics["hands"][side]
        assert hand["backside_steps"] == hand["contact_breaks"] == 0


def test_contact_adjoint_and_finite_difference(cupped):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contacts import ContactMeasurements
    from embodiedforge.basketball.launch import launch
    from embodiedforge.basketball.motion import CUP_END, CUP_START, SPOTS, reference
    from embodiedforge.basketball.policy import prefix
    from embodiedforge.basketball.replay import replay

    sim = LaunchAdjoint(cupped)
    start, _ = prefix(cupped, np.zeros((1, 3)))
    _, controls = reference(cupped)
    u = controls[None, CUP_START:CUP_END]
    expected = replay(cupped, SPOTS[4]).hand_loads_n[CUP_START:CUP_END]
    cmd = torch.tensor(u, requires_grad=True)
    measure = ContactMeasurements(cupped)
    states = launch(sim, start, cmd)
    values = measure(states)
    force = values[0, :, :, 1]
    np.testing.assert_allclose(force.detach(), expected, rtol=2e-6, atol=3e-6)
    assert torch.isfinite(values).all()
    weights = torch.linspace(0.1, 1.0, len(expected), dtype=torch.float64)

    def objective(x):
        return (x[:, 1] * weights).sum()

    (gradient,) = torch.autograd.grad(objective(force), cmd)
    assert torch.isfinite(gradient).all()
    perturb = np.zeros_like(u)
    perturb[0, 13:19, 22:29] = np.linspace(-0.1, 0.1, 7)

    def native(delta):
        commands = controls.copy()
        commands[CUP_START:CUP_END] += delta * perturb[0]
        shot = replay(cupped, SPOTS[4], applied_controls=commands)
        return objective(torch.as_tensor(shot.hand_loads_n[CUP_START:CUP_END])).item()

    eps = 1e-7
    numerical = (native(eps) - native(-eps)) / (2 * eps)
    assert abs(numerical) > 1e-3
    assert (gradient.numpy() * perturb).sum() == pytest.approx(
        numerical, rel=3e-4, abs=1e-4
    )


def test_batch_mask_includes_high_bits(cupped):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("mjbatch")
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.diagnostics import _branches
    from embodiedforge.basketball.motion import CUP_END, CUP_START, reference
    from embodiedforge.basketball.policy import prefix
    from embodiedforge.basketball.scene import launch_pairs

    assert len(launch_pairs("cupped")) == 62
    start, _ = prefix(cupped, np.zeros((1, 3)))
    commands = reference(cupped)[1][None, CUP_START:CUP_END]
    native = LaunchAdjoint(cupped).forward_batch(start.numpy(), commands)
    batch = LaunchAdjoint.build(form="cupped", physics="mjbatch")
    other = batch.forward_batch(start.numpy(), commands)
    assert other.contacts.dtype == native.contacts.dtype == np.uint64
    assert np.any(native.contacts > (1 << 32))
    np.testing.assert_array_equal(other.contacts, native.contacts)
    np.testing.assert_allclose(other.states, native.states, rtol=0, atol=1e-10)
    # A wrist guard can set bit 61 while a sole sets bit zero.
    native.contacts[0, 0] = (1 << 61) | 1
    branches = _branches(cupped, native, commands)
    assert branches.dtype == np.uint64
    assert int(branches[0, 0]) == (1 << 61) | 1


def test_actor_checkpoint_and_stream_clock(cupped, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import (
        CUP_END,
        CUP_START,
        SENSE,
        STEPS,
        reference,
    )
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy
    from embodiedforge.runtime.artifacts import write_json

    actor = make_policy(cupped)
    with torch.no_grad():
        actor.direction[0, 2] = 0.04
    file = tmp_path / "checkpoint.json"
    write_json(file, checkpoint(actor, cupped))
    loaded = read_policy(cupped, file)
    _, commands = reference(cupped)
    observation = np.r_[3.0, 0, actor.center[0].numpy()]
    window = loaded.act(observation)
    assert window.shape == (140, 29)
    assert np.any(window != commands[CUP_START:CUP_END])
    np.testing.assert_array_equal(window[:, :12], commands[CUP_START:CUP_END, :12])
    calls = []

    def policy(obs):
        calls.append(obs)
        return loaded.act(obs)

    controller = ShotController(cupped, observation[:2], policy)
    expected = commands.copy()
    expected[CUP_START:CUP_END] = window
    actual = np.stack(
        [
            controller.step(
                t, observation[2:] if SENSE.start <= t < SENSE.stop else None
            )
            for t in range(STEPS)
        ]
    )
    assert controller.finished
    np.testing.assert_allclose(calls, observation[None], rtol=0, atol=1e-14)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13)


def test_palm_probe_keeps_derived_geometry_separate_from_deployed_contacts(
    cupped, monkeypatch
):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_hands import LoadedMesh
    from compare_g1_grip import CUT, CollisionClearance, PalmProbe

    from embodiedforge.basketball.hand_geometry import contact_name
    from embodiedforge.basketball.scene import BALL_RADIUS, SIDES, build_scene

    mesh = LoadedMesh()
    model = build_scene(form="adaptive", inscribed=True)
    data = mj.MjData(model)
    data.qpos[:] = model.qpos0
    # Include a point close to a real fingertip. The visual model retains
    # its original radius and the deployment uses a smaller inscribed one.
    mj.mj_fwdPosition(model, data)
    tip = model.geom(contact_name("right", "little")).id
    body = model.body("right_wrist_yaw_link").id
    axis = data.xmat[body].reshape(3, 3)[:, 1]
    states = np.tile(np.r_[data.qpos, data.qvel], (3, 1))
    states[:, 36:39] = (
        data.geom_xpos[tip]
        + (
            BALL_RADIUS
            + model.geom_size[tip, 0]
            + np.array([-0.0002, 0.0, 0.001])[:, None]
        )
        * axis
    )
    whole = mesh.gaps(states)
    probe = PalmProbe(mesh.model, model)
    values = probe.sample(states, whole)
    np.testing.assert_allclose(values[:, 1, 3], [-0.2, 0.0, 1.0], atol=1e-7)
    assert np.all(values[:, :, 0] + 1e-6 >= whole)
    for k, state in enumerate(states):
        data.qpos[:] = state[: model.nq]
        mj.mj_fwdPosition(model, data)
        for j, side in enumerate(SIDES):
            wrist = model.body(side + "_wrist_yaw_link").id
            local = (values[k, j, 5:] - data.xpos[wrist]) @ data.xmat[wrist].reshape(
                3, 3
            )
            assert local[0] <= CUT + 1e-8
            gaps = CollisionClearance(model, side)(data)
            np.testing.assert_allclose(
                values[k, j, 1:5], [gaps[key] for key in probe.channels[1:5]]
            )
    with pytest.raises(ArithmeticError, match="palm"):
        probe.sample(states, values[:, :, 0] + 1.0)


def test_example_includes_queue_and_transition_in_continuous_hold(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from g1_cupped import hold_report

    from embodiedforge.basketball.finger_loads import THRESHOLD_N
    from embodiedforge.basketball.hand_geometry import PATCHES

    delay = 10
    patches = np.full((delay + 261, 2, len(PATCHES)), 2.0)
    patches[:delay] = 0
    index = list(PATCHES).index("index")
    middle = list(PATCHES).index("middle")
    patches[139 + delay, 1, middle] = 0
    patches[260 + delay, 1, index] = 0
    ready = hold_report(patches, delay)
    assert ready["passed"] and not ready["weak_intervals"]
    assert ready["six_start_tick"] == 30 + delay
    assert ready["pair_longest_ms"] == 240
    # Shaft loads still read 2 N while the distal patch unloads.
    patches[229 + delay : 231 + delay, 1, index] = THRESHOLD_N
    patches[230 + delay, 1, middle] = 0.065
    value = hold_report(patches, delay)
    assert not value["passed"]
    assert (value["start_tick"], value["stop_exclusive"]) == (150, 270)
    assert value["pair_missing_ms"] == 4 and value["pair_tick"] == 240
    assert value["weak_intervals"] == [
        dict(finger="index", start_tick=239, stop_exclusive=241, min_n=THRESHOLD_N),
        dict(finger="middle", start_tick=240, stop_exclusive=241, min_n=0.065),
    ]
    patches[229 + delay : 231 + delay] = 2
    patches[delay + 30 : delay + 165, 0, index] = 0.05
    result = hold_report(patches, delay)
    assert result["pair_n"] == 2 and not result["passed"]
    with pytest.raises(ValueError):
        hold_report(patches, -1)
    with pytest.raises(ValueError):
        hold_report(patches[:260], delay)


def test_example_reports_actual_finger_intervals_and_queued_commands(monkeypatch):
    import csv
    import io

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from g1_cupped import rise_report, write_hands

    from embodiedforge.basketball.finger_loads import RISE
    from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS

    delay = 8
    first = RISE.start + delay
    stop = RISE.stop + delay
    loads = np.zeros((stop + 3, 2, len(REGIONS)))
    middle, index, palm = (REGIONS.index(k) for k in ("middle", "index", "palm"))
    loads[first - 4 : first + 2, 1, middle] = 3
    loads[first + 1, 1, middle] = 4
    loads[first + 2 : first + 5, 1, index] = 2.5
    loads[first + 4, 1, palm] = 0.2
    loads[stop - 1 :, 1, index] = 5
    stats = rise_report(loads, delay)
    assert stats["start_tick"] == first and stats["stop_exclusive"] == stop
    assert stats["right_single_ms"] == 10
    assert stats["single_intervals"]["left"] == []
    assert [
        (r["finger"], r["start_tick"], r["stop_exclusive"], r["peak_tick"], r["peak_n"])
        for r in stats["single_intervals"]["right"]
    ] == [
        ("middle", first, first + 2, first + 1, 4),
        ("index", first + 2, first + 4, first + 2, 2.5),
        ("index", stop - 1, stop, stop - 1, 5),
    ]
    pads = np.zeros((len(loads), 2, len(PATCHES)))
    pads[first, 1, list(PATCHES).index("middle")] = 1.5
    pads[first, 0, list(PATCHES).index("little")] = 0.92
    pads[first, 1, list(PATCHES).index("thumb")] = 0.17
    stream = io.StringIO()
    write_hands(stream, [("test", delay, loads, pads)])
    rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
    assert len(rows) == len(loads)
    assert rows[delay - 1]["command_tick"] == "0"
    assert float(rows[first]["time_ms"]) == first * 2
    assert int(rows[first]["command_tick"]) == RISE.start
    assert float(rows[first]["right_middle_tip_n"]) == 1.5
    assert float(rows[first]["left_little_tip_n"]) == 0.92
    assert float(rows[first]["right_thumb_tip_n"]) == 0.17
    assert float(rows[first]["right_little_tip_n"]) == 0
    assert float(rows[first]["right_middle_n"]) == 3
    assert float(rows[first + 4]["right_palm_n"]) == 0.2
    with pytest.raises(ValueError):
        write_hands(io.StringIO(), [("test", delay, loads, pads[:-1])])
