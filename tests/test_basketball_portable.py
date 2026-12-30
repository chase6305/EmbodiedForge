"""Collision-only training, command timing and arm measurements."""

import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "docs" / "experiments" / "assets"


@pytest.fixture(params=["two-hand", "overhead"])
def court(request, tmp_path, monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    form = request.param
    tag = "g1-basketball-apg-20261224" if form == "two-hand" else "g1-follow-20261224"
    path = tmp_path / "court.xml"
    with ZipFile(ASSETS / (tag + ".zip")) as archive:
        path.write_bytes(archive.read(tag + "/bundle/court.xml"))
    monkeypatch.setenv("EMBODIEDFORGE_G1_XML", str(path))
    return path, form


def test_collision_scene_round_trip_and_calibration(court):
    from embodiedforge.basketball.scene import PADS, build_scene, scene_xml, shot_form

    path, form = court
    assert ET.tostring(scene_xml(form=form), encoding="utf-8") == path.read_bytes()
    model = build_scene(path, mass=0.63, friction=0.78, form=form, contact_counts=True)
    assert shot_form(model) == form
    assert (model.nq, model.nv, model.nu) == (43, 41, 29)
    assert model.nsensor > 1 and model.nmesh == model.nflex == 0
    assert model.body("basketball").mass[0] == 0.63
    for name in (*PADS, "ball"):
        assert model.geom(name).friction[0] == 0.78
    net = build_scene(path, form=form, court="arena")
    assert net.nflex == 1 and net.nu == model.nu
    assert (
        ET.tostring(scene_xml(path, form=form), encoding="utf-8") == path.read_bytes()
    )


def test_reject_unverified_or_mismatched_physics(court):
    from embodiedforge.basketball.scene import g1_path, scene_xml

    path, form = court
    other = "overhead" if form == "two-hand" else "two-hand"
    with pytest.raises(ValueError, match="form"):
        scene_xml(path, form=other)
    with pytest.raises(ValueError, match="Rendering"):
        scene_xml(path, visuals=True, form=form)
    with pytest.raises(ValueError, match="Rendering"):
        g1_path(path)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Unsupported G1"):
        scene_xml(form=form)


def test_wrist_bend_from_link_frames_matches_joint_geometry(court, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "benchmarks"))
    from audit_g1_wrist import crossing, series, timings

    from embodiedforge.basketball.scene import build_scene

    path, form = court
    model = build_scene(path, form=form)
    states = np.tile(model.qpos0, (6, 1))
    states[:, 33:36] = np.random.default_rng(331).uniform(-0.4, 0.4, (6, 3))
    # Roll around an extended forearm. The lateral offset of the contact
    # sphere must move in Z without rotating the finger axis up or down.
    states[:2, 33:36] = [[-np.pi / 2, 0, 0], [np.pi / 2, 0, 0]]
    axis, center, bend = series(model, states).T
    expected = np.arccos(np.cos(states[:, 34]) * np.cos(states[:, 35]))
    np.testing.assert_allclose(bend, np.rad2deg(expected), atol=1e-10)
    assert axis[0] == pytest.approx(axis[1])
    np.testing.assert_allclose(bend[:2], 0, atol=2e-6)
    if form == "overhead":
        assert center[0] < -13 < 0 < 13 < center[1]
    assert crossing([1.0, 0.0, -0.1]) == 4
    assert crossing([0.0, 0.1]) is None
    cases = {"a": {"value": None}, "b": {"value": 128}}
    assert timings(cases, "value")["median_ms"] == 128
    assert timings(cases, "value")["not_observed"] == 1
    assert timings({"a": {"value": None}}, "value")["median_ms"] is None


def test_report_separates_control_deadline_from_simulation_step(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(REPO / "benchmarks"))
    from profile_g1 import latency_events, phase_timings

    sent = np.array([[2.0, 2.01, 0.15], [0.4, 0.3, 0.5]])
    full = sent + [[0.0, 0.1, 2.7], [0.1, 0.2, 0.3]]
    report = latency_events(np.full_like(sent, 0.1), sent, full)
    assert report["slowest_command"]["tick"] == 1
    assert report["slowest_step"]["tick"] == 2
    budget = report["deadline"]
    assert budget["late_at_command"] == budget["late_only_after_physics"] == 1
    assert [x["tick"] for x in budget["longest_late_steps"]] == [2, 1]
    assert budget["longest_late_steps"][0]["physics_ms"] == pytest.approx(2.7)
    work = np.zeros((*sent.shape, 3), dtype=int)
    assert set(phase_timings(sent, full, work)) == {"other"}
    work[0, 2] = (17, 148, 8)
    phases = phase_timings(sent, full, work)
    assert phases["ball_on_net"]["physics"]["above_2ms"] == 1
    assert phases["ball_on_net"]["sense_and_control"]["above_2ms"] == 0
    assert phases["other"]["physics"]["count"] == 5
    report = latency_events(np.full_like(sent, 0.1), sent, full, work)
    assert report["slowest_step"]["flex_contacts"] == 17
    assert report["slowest_step"]["constraints"] == 148


def test_finger_axes_and_pullback_match_mujoco(court, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(REPO / "benchmarks"))
    from audit_g1_wrist import series

    from embodiedforge.basketball.contacts import FingerAxes
    from embodiedforge.basketball.scene import build_scene

    path, form = court
    model = build_scene(path, form=form)
    rng = np.random.default_rng(209)
    q = np.tile(model.qpos0, (6, 1))
    q[:, 7:36] = rng.uniform(-0.55, 0.55, size=(len(q), 29))
    x = torch.tensor(q.reshape(2, 3, -1), requires_grad=True)
    axes = FingerAxes(model)(x)
    assert axes.shape == (2, 3, 2)

    def elevation_sine(states):
        return np.sin(np.deg2rad(series(model, states)[:, 0]))

    values = axes[:, :, 1].flatten()
    np.testing.assert_allclose(values.detach(), elevation_sine(q), atol=1e-12)
    weights = rng.standard_normal(len(q))
    (values @ torch.from_numpy(weights)).backward()
    delta = np.zeros_like(q)
    delta[:, 7:36] = rng.standard_normal((len(q), 29))
    approx = (
        elevation_sine(q + 1e-6 * delta) - elevation_sine(q - 1e-6 * delta)
    ) / 2e-6
    analytic = (x.grad.numpy().reshape(q.shape) * delta).sum(axis=1)
    np.testing.assert_allclose(analytic, weights * approx, rtol=1e-7, atol=1e-9)


def test_spatial_turn_distinguishes_pitch_twist_and_projection(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(REPO / "benchmarks"))
    from audit_g1_wrist import spatial_turn

    # Rotate steadily about X. The rigid hand turns, the local X axis stays put.
    theta = np.deg2rad(np.arange(126))
    c, s = np.cos(theta), np.sin(theta)
    pose = np.repeat(np.eye(3)[None], len(c), axis=0)
    pose[:, 1, 1] = pose[:, 2, 2] = c
    pose[:, 1, 2], pose[:, 2, 1] = -s, s
    roll = spatial_turn(pose)
    assert roll["largest_20ms_finger_turn_deg"] == 0
    assert roll["rms_20ms_hand_turn_deg"] == pytest.approx(10)
    # The same rotation about world Z changes the finger direction at zero elevation.
    yaw = spatial_turn(pose[:, [1, 2, 0]][:, :, [1, 2, 0]])
    assert yaw["largest_20ms_finger_turn_deg"] == pytest.approx(10)
    assert yaw["largest_20ms_hand_turn_deg"] == pytest.approx(10)
    with pytest.raises(ValueError, match="Incomplete"):
        spatial_turn(pose[1:])


def test_retraining_recipe_bounds_workers_and_supplies_portable_xml(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "examples"))
    from train_g1_arc import recipe

    steps = list(recipe(Path("prior"), Path("out"), "mjbatch", 3))
    assert len(set(k for k, _ in steps)) == len(steps)
    for key, args in steps:
        if args[0].startswith("fit-") or args[0] == "calibrate-plan":
            assert 0 < args[args.index("--threads") + 1] <= 3
        if args[0].startswith("fit-") or args[0] == "export":
            assert args[args.index("--g1") + 1] == Path("prior/bundle/court.xml")
        if "--output" in args:
            assert args[args.index("--output") + 1] == Path("out") / key
    assert "--split-final" in dict(steps)["deploy-split"]
    assert "--encoder-only" in dict(steps)["joints"]


def test_archived_guard_is_only_used_before_footing(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "examples"))
    from train_g1_arc import recipe

    checkpoint = Path("release/training/guarded-flick")
    stages = dict(
        recipe(Path("prior"), Path("out"), "mujoco", 2, initial_guard=checkpoint)
    )
    assert "tracked-flick" not in stages and "guarded-flick" not in stages
    assert "--guard-release" in stages["guarded-anchor"]
    for name, path in (("flick", checkpoint), ("anchor", Path("out/guarded-anchor"))):
        args = stages[f"adapt-{name}"]
        assert args[args.index("--steering") + 1] == path
        assert "--adaptive-inputs" in args


def test_optional_wrist_recipe_keeps_the_unmodified_release(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "examples"))
    from train_g1_arc import recipe

    args = (Path("previous"), Path("run"), "mjbatch", 2)
    original = list(recipe(*args))
    extended = list(recipe(*args, refine_wrist=True))
    assert extended[: len(original)] == original
    extra = dict(extended[len(original) :])
    assert len(extra) == 6
    train = extra["soft"]
    assert train[0] == "fit-wrist" and train[train.index("--threads") + 1] == 2
    assert train[train.index("--bundle") + 1] == Path("run/deploy")
    export = extra["deploy-soft"]
    assert export[export.index("--wrist") + 1] == Path("run/soft")
    assert "--split-final" in export
    for mode in ("soft-eval", "soft-joints"):
        run = extra[mode]
        assert run[run.index("--bundle") + 1] == Path("run/deploy-soft")
        assert ("--encoder-only" in run) == (mode == "soft-joints")
        assert extra["audit-" + mode][-1] == Path("run") / mode
