"""Physical launch, contact gradients, scoring and the deployed inference path."""

import json
from importlib.util import find_spec

import numpy as np
import pytest

from embodiedforge.cli import main

mj = pytest.importorskip("mujoco", minversion="3.10")


@pytest.fixture(scope="module")
def court():
    import os

    from embodiedforge.basketball.scene import build_scene

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("G1 basketball requires the local mjlab 1.3.0 XML")
    return build_scene()


def test_full_ball_downward_crossing_and_no_contact():
    from embodiedforge.basketball.replay import score
    from embodiedforge.basketball.scene import RIM_HEIGHT

    def shot(height, x=0.0, rim=False, board=False):
        path = np.zeros((len(height), 3))
        path[:, 0] = x
        path[:, 2] = RIM_HEIGHT + np.asarray(height)
        return score(path, hit_rim=rim, hit_board=board)

    good = shot([0.25, 0.01, -0.01, -0.25], x=[0.12, 0.03, -0.01, -0.03])
    assert good["made"] and good["swish"]
    assert good["radial_cm"] == pytest.approx(1.0)
    assert good["clearance_lower_mm"] > 0
    for contact in ({"rim": True}, {"board": True}):
        touched = shot([0.2, -0.2], **contact)
        assert touched["made"] and not touched["swish"]
    assert not shot([-0.3, 0.25])["made"]
    assert not shot([0.3, -0.02, 0.2])["made"]
    assert not shot([0.05, -0.25])["made"]
    assert not shot([0.25, -0.05])["made"]
    assert not shot([0.25, -0.25], x=0.5)["made"]
    assert shot([-0.3, 0.25])["radial_cm"] is None


def test_clearance_handles_between_step_collisions():
    from embodiedforge.basketball.replay import swept_clearance
    from embodiedforge.basketball.scene import (
        BALL_RADIUS,
        RIM_HEIGHT,
        RIM_RADIUS,
        RIM_SEGMENTS,
        TUBE_RADIUS,
    )

    path = np.zeros((2, 3))
    path[:, 2] = RIM_HEIGHT + np.array([0.2, -0.2])
    exact = RIM_RADIUS * np.cos(np.pi / RIM_SEGMENTS) - BALL_RADIUS - TUBE_RADIUS
    assert 0 < swept_clearance(path) <= exact
    path[:, 0] = RIM_RADIUS
    assert swept_clearance(path) == pytest.approx(-BALL_RADIUS - TUBE_RADIUS, abs=1e-12)


def test_reference_is_reproducible_from_rest(court):
    from mujoco import rollout

    from embodiedforge.basketball.motion import SPOTS, STEPS, place, reference
    from embodiedforge.basketball.replay import replay

    shot = replay(court, SPOTS[5])
    qpos, controls = reference(court)
    start = np.r_[0.0, place(qpos, SPOTS[5]), np.zeros(court.nv)]
    np.testing.assert_array_equal(shot.states[0], start[1:])
    # Independent native integration of just the 29 joint targets must
    # reproduce every root, ball, joint and velocity sample.
    native, _ = rollout.rollout(court, mj.MjData(court), start, controls)
    assert shot.states.shape == (STEPS + 1, 84)
    np.testing.assert_allclose(shot.states[1:], native[0, :, 1:], atol=1e-10)
    stats = shot.metrics
    assert stats["motion_valid"] and stats["unloaded_steps"] == 0
    assert stats["foot_min_n"] > 0 and stats["hand_peak_n"] > 0
    assert stats["apex_m"] > 3.2 and 0.3 < stats["release_s"] < 0.42
    assert stats["torque_fraction"] <= 1 + 1e-10
    assert stats["peak_demand_fraction"] > 1.1
    assert stats["longest_saturation_ms"] > 0
    assert stats["motion_violations"] == []


def test_actuator_bursts_do_not_join_across_steps_or_joints(court):
    from embodiedforge.basketball.replay import _actuator_metrics
    from embodiedforge.basketball.scene import DT, EFFORT, SPEED

    efforts = np.zeros((8, court.nu))
    rates = np.zeros_like(efforts)
    efforts[:2, 1] = -EFFORT[1]
    efforts[-3:, 0] = EFFORT[0]
    efforts[4, 0] = EFFORT[0]
    efforts[5, 0] = EFFORT[0] * 0.9
    rates[6, 7] = -SPEED[7] * 1.02
    stats = _actuator_metrics(court, rates, efforts)
    assert stats["saturated_joints"] == 2
    assert stats["longest_saturation_ms"] == 2 * DT * 1000
    assert stats["peak_speed_joint"] == court.actuator(7).name
    assert stats["speed_fraction"] == pytest.approx(1.02)
    assert stats["peak_speed_s"] == pytest.approx(6 * DT)


def test_drive_variants_change_only_the_requested_arm_parameters(court):
    from embodiedforge.basketball.evaluation import _drive_trials
    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import ArmDynamics, build_scene

    variants = list(_drive_trials())
    assert len({v.name for v in variants}) == len(variants) == 11
    assert all(v.placement and v.dynamics is not None for v in variants)
    for params in ({"mass_scale": 0}, {"damping": -1}, {"kp_scale": np.nan}):
        with pytest.raises(ValueError, match="arm scales"):
            ArmDynamics(**params).apply(court)
    changed = build_scene(
        dynamics=ArmDynamics(
            kp_scale=0.97,
            kv_scale=1.03,
            damping=0.02,
            mass_scale=1.01,
            torque_scale=0.9,
            armature_scale=1.025,
        )
    )
    for field in ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange"):
        np.testing.assert_array_equal(
            getattr(changed, field)[:15], getattr(court, field)[:15]
        )
    assert changed.actuator_gainprm[15:, 0] == pytest.approx(
        court.actuator_gainprm[15:, 0] * 0.97
    )
    assert changed.actuator_biasprm[15:, 2] == pytest.approx(
        court.actuator_biasprm[15:, 2] * 1.03
    )
    assert changed.actuator_forcerange[15:] == pytest.approx(
        court.actuator_forcerange[15:] * 0.9
    )
    assert changed.body_mass[-1] == court.body_mass[-1]
    assert changed.body_mass[17:31] == pytest.approx(court.body_mass[17:31] * 1.01)
    assert changed.dof_damping[21:35] == pytest.approx(np.full(14, 0.02))
    assert changed.dof_armature[21:35] == pytest.approx(
        court.dof_armature[21:35] * 1.025
    )
    stats = replay(changed, SPOTS[5]).metrics
    assert stats["torque_fraction"] == pytest.approx(1.0)
    assert stats["peak_demand_fraction"] > 1


def test_huber_feedback_rejects_a_large_unreachable_outlier():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.correction import _regression

    jac = np.ones((10, 1))
    target = np.full(10, 0.02)
    target[-1] = -0.15
    ridge = _regression(jac, target, -target, clean=2, standard=10)
    robust = _regression(jac, target, -target, clean=2, standard=8)
    assert ridge.item() == pytest.approx(target.mean())
    assert abs(robust.item() - 0.02) < 1e-4


def test_feedback_only_uses_past_samples(court):
    from embodiedforge.basketball.motion import (
        CORRECTION_STEP,
        DECISION,
        LATE_SAMPLES,
        SENSE,
        TAIL,
        WINDOW,
        Spot,
        measure_late,
        reference,
    )
    from embodiedforge.basketball.replay import observation, replay

    spot = Spot("off-axis", 2.74, 48, -1.2)
    _, controls = reference(court)
    seen = []
    delta = np.zeros((TAIL, court.nu))
    delta[2, 15] = 1e-5

    def first(obs):
        seen.append(obs.copy())
        return controls[DECISION : DECISION + WINDOW]

    def second(obs):
        seen.append(obs.copy())
        return delta

    shot = replay(court, spot, first, correction=second, delay=2)
    assert len(seen) == 2
    early = observation(spot, shot.states[SENSE, 36:39].mean(0))
    np.testing.assert_allclose(seen[0], early)
    past = shot.states[: LATE_SAMPLES[-1] + 1]
    late = measure_late(past, spot=spot)
    np.testing.assert_allclose(seen[1], np.r_[early, late.ravel()])
    with pytest.raises(ValueError, match="Missing pre-release"):
        measure_late(past[:-1], spot=spot)
    assert CORRECTION_STEP - LATE_SAMPLES[-1] == DECISION - (SENSE.stop - 1) == 8
    controls[CORRECTION_STEP : CORRECTION_STEP + TAIL] += delta
    np.testing.assert_allclose(shot.commands[2:], controls[:-2])


def test_refuse_invalid_robot_controller(court):
    from embodiedforge.basketball.motion import SPOTS, WINDOW
    from embodiedforge.basketball.replay import replay

    with pytest.raises(ValueError, match="joint range"):
        replay(court, SPOTS[0], lambda _: np.full((WINDOW, 29), 100.0))
    with pytest.raises(ValueError, match="invalid joint trajectory"):
        replay(court, SPOTS[0], lambda _: np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        replay(court, SPOTS[1], sensor_error=(0.0, np.nan))


def test_contact_adjoint_against_native_shots(court):
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
    from embodiedforge.basketball.diagnostics import gradient_check
    from embodiedforge.basketball.motion import WINDOW, reference

    report = gradient_check()
    assert report["passed"] and report["actor_gradient_norm"] > 1e-8
    assert report["horizon"] == WINDOW
    assert len(report["directions"]) == len(report["analytic"]) == 7
    assert report["directions"][-1] == "actor"
    assert all(c["max_rollout_delta"] < 1e-9 for c in report["central_differences"])
    q, u = reference(court)
    sim = LaunchAdjoint(court)
    data = mj.MjData(court)
    data.qpos[:] = q
    mj.mj_fwdPosition(court, data)
    head = court.geom("head_collision")
    reach = head.size[0] + court.geom("ball").size[0]
    q[36:39] = data.geom_xpos[head.id] + [0.0, 0.0, reach + 0.001]
    distance, grad = sim.clearance(q)
    assert float(distance) == pytest.approx(0.001, abs=1e-10)
    assert float(grad[38]) == pytest.approx(1.0)
    q[38] -= 0.002
    with pytest.raises(UnsupportedContact, match="head_collision"):
        sim.forward(np.r_[q, np.zeros(court.nv)], u[:1])
    q[36:39] = [1.0, 0.0, 0.119]  # the ball touches the floor
    with pytest.raises(UnsupportedContact, match="floor"):
        sim.forward(np.r_[q, np.zeros(court.nv)], u[:1])


def test_mjbatch_launch_tape_and_contact_guards(court):
    pytest.importorskip("mjbatch")
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
    from embodiedforge.basketball.motion import DECISION, WINDOW, reference
    from embodiedforge.basketball.policy import prefix

    a = LaunchAdjoint(court)
    b = LaunchAdjoint.build(physics="mjbatch", threads=2)
    x = prefix(court, np.array([[-0.001, 0, 0], [0.001, 0, 0]]))[0].numpy()
    q, u = reference(court)
    action = np.tile(u[DECISION : DECISION + WINDOW], (len(x), 1, 1))
    left = a.forward_batch(x, action)
    right = b.forward_batch(x, action)
    # Re-use the engine before doing the backward pass. The first tape
    # must retain its original accelerations, states and contact masks.
    b.forward_batch(x[::-1], action)
    np.testing.assert_array_equal(left.contacts, right.contacts)
    np.testing.assert_allclose(left.steps, right.steps, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(left.states, right.states, rtol=0.0, atol=1e-10)
    delta = np.random.default_rng(91).normal(size=left.states.shape)
    for one, two in zip(
        a.backward_batch(left, delta), b.backward_batch(right, delta), strict=True
    ):
        np.testing.assert_allclose(one, two, rtol=1e-10, atol=1e-10)
    q[36:39] = (1.0, 0, 0.119)
    with pytest.raises(UnsupportedContact, match="mjbatch row 0"):
        b.forward_batch(np.r_[q, np.zeros(court.nv)][None], u[None, :1])
    x[1, 7] = court.jnt_range[1, 1] + 0.001
    with pytest.raises(UnsupportedContact, match="mjbatch row 1"):
        b.forward_batch(x, action[:, :1])


def test_wider_grip_preserves_centre_and_trains_both_sides(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.correction import Correction
    from embodiedforge.basketball.policy import ShotPolicy, checkpoint, read_policy

    policy = ShotPolicy(court)
    centre = torch.cat([policy.center.new_tensor([[2.4, 0.03]]), policy.center], 1)
    outer = centre.repeat(2, 1)
    outer[:, 2] += centre.new_tensor([-0.007, 0.007])
    before = policy(centre).detach()
    policy.widen()
    policy(outer).sum().backward()
    assert policy.extension.grad[:7].norm().item() > 0
    assert policy.extension.grad[7:].norm().item() > 0
    with torch.no_grad():
        policy.extension.fill_(0.003)
    torch.testing.assert_close(policy(centre), before, rtol=0.0, atol=0.0)
    assert not torch.equal(policy(outer), before.expand(2, -1, -1))
    saved = tmp_path / "checkpoint.json"
    saved.write_text(json.dumps(checkpoint(policy, court)))
    restored = read_policy(court, saved)
    torch.testing.assert_close(restored(outer), policy(outer))
    correct = Correction(policy.center, wide_grip=True)
    loaded = Correction.load(restored.center, correct.record())
    assert loaded.wide_grip
    assert loaded.act(np.zeros(30)).shape == (25, 29)
    legacy = correct.record()
    del legacy["curvature"]
    assert not Correction.load(restored.center, legacy).curvature
    for wide, width in ((False, 373), (True, 545)):
        curved = Correction(policy.center, wide_grip=wide, curvature=True)
        obs = torch.cat([outer, torch.ones_like(outer[:, :1]).expand(2, 26)], dim=1)
        features = curved.features(obs)
        assert features.shape == (2, width)
        assert torch.isfinite(features).all()
        assert Correction.load(policy.center, curved.record()).curvature
        wrong = curved.record()
        wrong["curvature"] = False
        with pytest.raises(ValueError, match="coefficients"):
            Correction.load(policy.center, wrong)


def test_effort_refinement_gradient_and_checkpoint(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.effort import FOLLOW, curriculum
    from embodiedforge.basketball.motion import WINDOW
    from embodiedforge.basketball.policy import ShotPolicy, checkpoint, read_policy
    from embodiedforge.basketball.training import _fit, _objective, _prepare

    policy = ShotPolicy(court)
    sim = LaunchAdjoint(court)
    stage = next(curriculum(False))
    batch = _prepare(sim, [(2.6, 0.0, 0.0)])
    prior = policy(batch.inputs).detach()
    policy.refine_effort(court)
    assert torch.equal(prior, policy(batch.inputs))
    assert len(policy.reserve.follow) == FOLLOW
    loss, stats = _objective(policy, [batch], stage)
    assert stats[-1].item() > 1
    weight = policy.reserve.aim
    (grad,) = torch.autograd.grad(loss, weight)
    assert torch.isfinite(grad).all() and grad.norm() > 0
    direction = grad / grad.norm()
    with torch.no_grad():
        h = 1e-7
        weight.copy_(h * direction)
        plus = _objective(policy, [batch], stage)[0]
        weight.copy_(-h * direction)
        minus = _objective(policy, [batch], stage)[0]
        weight.zero_()
    assert float((plus - minus) / (2 * h)) == pytest.approx(
        float(grad.norm()), rel=2e-4, abs=3e-6
    )
    row = next(_fit(policy, stage, [batch], 2))
    assert row["follow_steps"] == FOLLOW and row["loss"] < loss.item()
    assert torch.equal(policy.arm_targets(batch.inputs), prior)
    commands = policy(batch.inputs)
    assert commands.shape == (1, WINDOW, 29)
    assert not torch.equal(commands, prior)
    assert torch.equal(commands[:, :, :14], prior[:, :, :14])
    assert torch.equal(commands[:, -1], prior[:, -1])
    saved = tmp_path / "reserve.json"
    saved.write_text(json.dumps(checkpoint(policy, court)))
    assert torch.equal(read_policy(court, saved)(batch.inputs), commands)


def test_mixed_friction_requires_an_effort_policy(court, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.effort import derating, stabilization
    from embodiedforge.basketball.training import Schedule, train

    stages = list(stabilization(True))
    assert [len(s.samples()) for s in stages] == [15, 32, 48]
    assert list(stabilization(False)) == stages[:2]
    derated = list(derating(True))
    assert list(derating(False)) == derated[:4]
    assert [mixed for _, mixed in derated] == [False, False, True, True, True]
    assert [len(s.samples()) for s, _ in derated] == [36, 72, 15, 32, 48]
    for options in ({"stabilize": True}, {"derate": True}):
        schedule = Schedule(0, 0, 0, **options)
        with pytest.raises(ValueError, match="reserve"):
            train(tmp_path / "invalid", schedule=schedule)
    assert not (tmp_path / "invalid").exists()


def test_camera_capture_deadlines_do_not_accumulate_frame_rounding():
    from embodiedforge.basketball.camera import CameraProfile

    thirty = CameraProfile.from_hz(30, latency=6)
    np.testing.assert_array_equal(thirty.captures(90), [17, 34, 50, 67, 84])
    np.testing.assert_array_equal(thirty.captures(89), [17, 34, 50, 67])
    np.testing.assert_array_equal(thirty.captures(56), [17, 34, 50])
    sixty = CameraProfile.from_hz(60, latency=6, phase=2)
    np.testing.assert_array_equal(sixty.captures(33), [2, 11, 19, 27])
    np.testing.assert_array_equal(sixty.captures(7), [])
    for hz in (24, 30, 50, 60, 120, 240, 500):
        profile = CameraProfile.from_hz(hz, latency=0)
        ticks = profile.captures(500)
        assert len(ticks) == hz
        rounding = ticks * hz - np.arange(1, hz + 1) * 500
        assert np.all((rounding >= 0) & (rounding < hz))
    for value in (0, -10, 501, 3, 60.5, True):
        with pytest.raises(ValueError):
            CameraProfile.from_hz(value)


def test_small_training_run_and_portable_onnx(court, tmp_path, monkeypatch):
    for module in ("torch", "casadi", "onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(module)
    from embodiedforge.basketball.camera import CameraProfile
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.policy import read_policy
    from embodiedforge.basketball.replay import observation, replay

    def run(*args):
        main(["basketball", *map(str, args)])

    train, calibrated, bundle = [tmp_path / p for p in ("fit", "late", "bundle")]
    run(
        "train",
        "--output",
        train,
        "--aim-updates",
        1,
        "--feedback-updates",
        0,
        "--robust-updates",
        0,
    )
    train_run = json.loads((train / "run.json").read_text())
    assert train_run["status"] == "complete"
    model = read_policy(court, train)
    assert train_run["checkpoint_sha256"] == model.source_sha256
    assert model.aim.abs().sum().item() > 0
    run(
        "calibrate",
        "--checkpoint",
        train,
        "--output",
        calibrated,
        "--batch",
        2,
        "--drives",
        "--curvature",
    )
    calibrated_run = json.loads((calibrated / "run.json").read_text())
    assert calibrated_run["source_sha256"] == model.source_sha256
    calibration = calibrated_run["calibration"]
    assert calibration["feature_count"] == 373
    assert calibration["drive_samples"] == 200
    assert calibration["samples"] == 516 and calibration["regression"] == "huber-irls"
    run("export", "--checkpoint", calibrated, "--output", bundle)
    # Exercise pairing and deployment without running a second optimization.
    with_joints = tmp_path / "joint.json"
    record = json.loads((calibrated / "checkpoint.json").read_text())
    record["correction"]["encoders"] = _joint_feedback(model.center[0].numpy()).record()
    with_joints.write_text(json.dumps(record))
    joint_bundle = tmp_path / "joint"
    updated = tmp_path / "recalibrated"
    run(
        "calibrate",
        "--checkpoint",
        with_joints,
        "--batch",
        1,
        "--output",
        updated,
    )
    assert json.loads((updated / "run.json").read_text())["retained_encoders"]
    recalibrated = json.loads((updated / "checkpoint.json").read_text())
    assert recalibrated["correction"]["encoders"] == record["correction"]["encoders"]
    run("export", "--checkpoint", with_joints, "--output", joint_bundle)
    with (train / "checkpoint.json").open("a") as changed:
        changed.write(" ")
    with pytest.raises(ValueError, match="SHA-256"):
        read_policy(court, train)
    monkeypatch.setenv("EMBODIEDFORGE_G1_XML", "missing.xml")
    controller = Deployment(bundle)
    assert (
        controller.manifest["checkpoint_sha256"] == calibrated_run["checkpoint_sha256"]
    )
    assert controller.correction is not None
    assert controller.manifest["onnx_opset"] == 18
    for name in ("policy.onnx", "correction.onnx"):
        data = (bundle / name).read_bytes()
        assert b"pkg.torch.onnx.stack_trace" not in data
    for info in (controller.manifest, controller.manifest["correction"]):
        assert info["parity_probes"] > 10 and info["max_delta_rad"] < 2e-5
    shot = replay(
        controller.model(), SPOTS[5], controller, correction=controller.correction
    )
    np.testing.assert_allclose(
        controller(shot.observation), model.act(shot.observation), atol=2e-5
    )
    with pytest.raises(ValueError, match="finite observation"):
        controller([0.0] * 3)
    profile = CameraProfile(period=10, latency=6, phase=4)
    camera = controller.camera_filter(profile)
    spot = SPOTS[2]
    delayed = replay(
        controller.model(),
        spot,
        controller,
        correction=controller.correction,
        camera_filter=camera,
    )
    online = controller.controller(spot.target, camera=camera)
    for t, command in enumerate(delayed.commands):
        joints = delayed.states[t, 7:36]
        packet = None
        if t in camera.arrivals:
            if t == 10:
                with pytest.raises(ValueError, match="delivered ball packet"):
                    online.step(t, None, joints)
            xyz = delayed.states[t - profile.latency, 36:39]
            packet = observation(spot, xyz)[2:]
        np.testing.assert_allclose(online.step(t, packet, joints), command, atol=1e-7)
    assert online.finished
    with pytest.raises(ValueError, match="period"):
        CameraProfile(period=0)
    with pytest.raises(ValueError, match="uncertainties"):
        CameraProfile(camera_sigma_mm=float("nan"))
    with pytest.raises(FileExistsError):
        run("evaluate", "--bundle", bundle, "--output", train, "--trials", 0)
    evaluation = tmp_path / "evaluation"
    run(
        "evaluate",
        "--bundle",
        bundle,
        "--output",
        evaluation,
        "--record",
        "--trials",
        1,
        "--drives",
        "--cameras",
    )
    summary = json.loads((evaluation / "summary.json").read_text())
    assert summary["arm_kp_low"]["dynamics"]["kp_scale"] == 0.97
    assert summary["camera_60hz"]["camera_rate_hz"] == 60
    assert summary["camera_30hz"]["camera_latency_ticks"] == 6
    assert summary["arm_limit"]["shots"] == 1
    assert summary["arm_limit"]["valid_swishes_without_saturation"] in (0, 1)
    run("audit", "--bundle", bundle, "--evaluation", evaluation)
    if find_spec("mjbatch"):
        run(
            "audit",
            "--bundle",
            bundle,
            "--evaluation",
            evaluation,
            "--physics",
            "mjbatch",
        )
    report = tmp_path / "offline"
    run(
        "report",
        "--bundle",
        bundle,
        "--evaluation",
        evaluation,
        "--output",
        report,
    )
    page = (report / "index.html").read_text(encoding="utf-8")
    dataset = json.loads(page.split('id="dataset">', 1)[1].split("</script>", 1)[0])
    assert not dataset["hasVideo"] and dataset["calibrated"]
    assert len(dataset["shots"]) == len(SPOTS)
    policy, prior = dataset["shots"][5]
    assert policy["metrics"]["name"] == prior["metrics"]["name"] == SPOTS[5].name
    assert len(policy["ball"]) == dataset["steps"] + 1
    assert policy["ball"][0] == prior["ball"][0]
    assert policy["ball"] != prior["ball"]
    joint_run = tmp_path / "joint_run"
    run(
        "evaluate",
        "--bundle",
        joint_bundle,
        "--output",
        joint_run,
        "--encoder-only",
        "--record",
        "--trials",
        1,
        "--limits",
    )
    run("audit", "--bundle", joint_bundle, "--evaluation", joint_run)
    paired = tmp_path / "paired"
    args = (
        "report",
        "--bundle",
        joint_bundle,
        "--evaluation",
        evaluation,
        "--encoders",
    )
    with pytest.raises(ValueError, match="paired"):
        run(*args, evaluation, "--output", paired)
    run(*args, joint_run, "--output", paired)
    page = (paired / "index.html").read_text(encoding="utf-8")
    modes = json.loads(page.split('id="dataset">', 1)[1].split("</script>", 1)[0])
    assert not modes["encoderOnly"] and modes["jointMode"]["encoderOnly"]
    assert modes["jointMode"]["shots"][5][1] == modes["shots"][5][1]
    assert modes["jointMode"]["current"]["grip_combined"]["bias_mm"] == 0
    assert modes["jointMode"]["current"]["grip_combined"]["camera_sigma_mm"] == 0
    (joint_bundle / "encoders.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Incompatible encoder"):
        Deployment(joint_bundle)
    with pytest.raises(ValueError, match="paired"):
        run(
            "report",
            "--bundle",
            bundle,
            "--evaluation",
            evaluation,
            "--compare",
            evaluation,
            "--output",
            tmp_path / "bad",
        )
    with (evaluation / "shots.jsonl").open("a") as f:
        print("{}", file=f)
    with pytest.raises(ValueError, match="changed since evaluation"):
        run("audit", "--bundle", bundle, "--evaluation", evaluation)
    (bundle / "camera.npz").write_bytes(b"modified")
    with pytest.raises(ValueError, match="camera calibration"):
        Deployment(bundle)
    (bundle / "correction.onnx").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Incompatible basketball correction"):
        Deployment(bundle)
    (bundle / "policy.onnx").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Invalid or incomplete"):
        Deployment(bundle)


def _joint_feedback(center=(0.35, 1.2)):
    from embodiedforge.basketball.encoders import (
        APPLY,
        DELAY_TICKS,
        EARLY_WIDTH,
        LATE_WIDTH,
        EncoderFeedback,
    )
    from embodiedforge.basketball.motion import DECISION, TAIL, WINDOW

    maps = np.zeros((len(DELAY_TICKS) + 2, EARLY_WIDTH + 1))
    maps[0, -1] = 1.0
    maps[1, -1] = -1.2
    maps[3, -1] = 1.2  # calibrated bin for a one-tick delay
    pulses = np.zeros((10, DECISION + WINDOW - APPLY, 15))
    pulses[0, :, 0] = 0.0001
    weights = np.zeros(LATE_WIDTH + 1)
    weights[-1] = 0.25
    basis = np.zeros((TAIL, 29))
    basis[:, 17] = 0.0002
    return EncoderFeedback(center, maps, pulses, weights, basis)


def test_encoder_delay_bins_history_and_coefficient_validation():
    from embodiedforge.basketball.encoders import (
        CHANNELS,
        EARLY_WIDTH,
        OBSERVE,
        EncoderFeedback,
        estimate,
        grip_features,
    )

    feedback = _joint_feedback()
    targets = np.array([[2.6, 0.0], [2.6, 0.08]])
    samples = np.zeros((2, OBSERVE, CHANNELS))
    samples[:, -5:, -1] = 0.01
    features = grip_features(targets, samples)
    assert features.shape == (2, EARLY_WIDTH)
    np.testing.assert_allclose(features[:, -1], 10.0)
    maps = feedback.maps.copy()
    maps[0, 0] = 0.5
    grip, delays = estimate(maps, features)
    np.testing.assert_allclose(delays, [1, 1.5])
    np.testing.assert_allclose(grip, [0.0012, -0.0012])
    with pytest.raises(ValueError, match="130"):
        grip_features(targets, samples[:, :-1])
    record = feedback.record()
    np.testing.assert_array_equal(EncoderFeedback.load(record).maps, feedback.maps)
    record["weights"][2] = np.nan
    with pytest.raises(ValueError, match="weights"):
        EncoderFeedback.load(record)
    record["contract"]["observe_ticks"][0] -= 1
    with pytest.raises(ValueError, match="Incompatible"):
        EncoderFeedback.load(record)


def test_wide_encoder_feedback_respects_noise_gate_and_response():
    from dataclasses import replace

    from embodiedforge.basketball.encoders import (
        CHANNELS,
        HOLD,
        HOLD_WIDTH,
        LAST,
        OBSERVE,
        RESPONSE_WIDTH,
        EncoderFeedback,
    )
    from embodiedforge.basketball.motion import DECISION

    base = _joint_feedback()
    hold_maps = np.zeros((len(base.maps), HOLD_WIDTH + 1))
    hold_maps[2, -1] = 5.0
    response_maps = np.zeros((len(base.maps), RESPONSE_WIDTH + 1))
    response_maps[2, -1] = -0.8
    extended = replace(
        base,
        hold_maps=hold_maps,
        response_maps=response_maps,
        outer_weights=-base.weights,
        projection=np.array([1.5, -1.6]),
    )
    controller = EncoderFeedback.load(extended.record())
    target = np.array([2.3, 0.02])
    history = np.zeros((LAST, CHANNELS))
    nominal = np.r_[target, base.center]
    obs, preliminary = controller.initial(target, history[:HOLD])
    assert preliminary == pytest.approx(0.005)
    np.testing.assert_allclose(obs - nominal, [0, 0, 0.005 * (1.5 - 1.6 * 0.005), 0])
    noisy = history[:HOLD].copy()
    noisy[::2] = 0.001
    fallback, offset = controller.initial(target, noisy)
    assert offset == 0
    np.testing.assert_array_equal(fallback, nominal)
    with pytest.raises(ValueError, match="commands"):
        controller.early(target, history[:OBSERVE], preliminary)
    _, estimates = controller.early(
        target, history[:OBSERVE], preliminary, np.zeros((OBSERVE - DECISION, 29))
    )
    np.testing.assert_allclose(estimates[0], [0.0042])
    np.testing.assert_allclose(estimates[1], [0])
    assert estimates[2] == preliminary
    np.testing.assert_allclose(
        controller.late(target, history, estimates), -0.15 * base.basis
    )
    partial = extended.record()
    del partial["response_maps"]
    with pytest.raises(ValueError, match="response_maps"):
        EncoderFeedback.load(partial)
    partial["hold_maps"] = None
    with pytest.raises(ValueError, match="Incompatible"):
        EncoderFeedback.load(partial)


@pytest.mark.parametrize("late", [False, True])
def test_encoder_limits_preserve_residual_shape_and_hard_check(court, late):
    from embodiedforge.basketball.control import apply_encoder_update, update_commands
    from embodiedforge.basketball.encoders import APPLY
    from embodiedforge.basketball.motion import (
        CORRECTION_STEP,
        DECISION,
        WINDOW,
        reference,
    )

    start = CORRECTION_STEP if late else APPLY
    window = slice(start, DECISION + WINDOW)
    _, commands = reference(court)
    original = commands.copy()
    low, high = court.jnt_range[1:30].T
    change = np.zeros_like(commands[window])
    change[0, 21] = 2 * (low[21] - commands[start, 21])
    change[1, 19] = 0.25 * (high[19] - commands[start + 1, 19])
    with pytest.raises(ValueError, match="joint range"):
        update_commands(court, commands, change, late=late, grip=not late)
    np.testing.assert_array_equal(commands, original)
    factor = apply_encoder_update(court, commands, change, late=late)
    assert factor == pytest.approx(0.5)
    np.testing.assert_allclose(
        commands[window] - original[window], change * factor, atol=1e-12
    )
    np.testing.assert_array_equal(commands[:start], original[:start])
    assert np.all((commands[window] >= low) & (commands[window] <= high))
    before = commands.copy()
    change[0, 21] = np.nan
    with pytest.raises(ValueError, match="encoder correction"):
        apply_encoder_update(court, commands, change, late=late)
    np.testing.assert_array_equal(commands, before)


def test_joint_only_replay_and_stream_never_request_ball(court, monkeypatch):
    from embodiedforge.basketball import replay
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.encoders import APPLY, GRIP_UNIT_M, KNOT, MAX_RANGE_M
    from embodiedforge.basketball.motion import (
        CORRECTION_STEP,
        DECISION,
        SPOTS,
        WINDOW,
        reference,
    )

    _, controls = reference(court)
    spot = SPOTS[1]
    feedback = _joint_feedback()

    def policy(obs):
        np.testing.assert_array_equal(obs, np.r_[spot.target, feedback.center])
        return controls[DECISION : DECISION + WINDOW]

    def unexpected(*args, **kwargs):
        pytest.fail("Read a ball measurement in joint-only mode")

    for name in ("observation", "measure_late", "history"):
        monkeypatch.setattr(replay, name, unexpected)
    with pytest.raises(ValueError, match="no ball feedback"):
        replay.replay(court, spot, policy, encoders=feedback, camera_sigma=0.1)
    checked = replay.replay(
        court, spot, policy, encoders=feedback, offset=(0.002, 0, 0)
    )
    assert checked.late_observation is None
    commands = checked.commands
    np.testing.assert_array_equal(commands[:APPLY], controls[:APPLY])
    expected = controls.copy()
    expected[APPLY : DECISION + WINDOW, 14] += 0.0001 * 0.0012 / (GRIP_UNIT_M * KNOT)
    expected[CORRECTION_STEP : DECISION + WINDOW, 17] += MAX_RANGE_M * 0.0002
    np.testing.assert_allclose(commands, expected, rtol=0, atol=1e-13)
    stream = ShotController(court, spot.target, policy, encoders=feedback)
    with pytest.raises(ValueError, match="only joint angles"):
        stream.step(0, ball=[1.0, 1.0])
    for tick, expected in enumerate(commands):
        if tick == 1:
            with pytest.raises(ValueError, match="joints"):
                stream.step(tick)
        actual = stream.step(tick, joints=checked.states[tick, 7:36])
        np.testing.assert_array_equal(actual, expected)
    assert stream.finished
    assert stream.grip_scale == checked.metrics["grip_scale"] == 1.0
    assert stream.release_scale == checked.metrics["release_scale"] == 1.0


def test_joint_only_pulses_match_torch_actor(court):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from dataclasses import replace

    from embodiedforge.basketball.encoder_training import _Residual
    from embodiedforge.basketball.encoders import APPLY, CHANNELS, OBSERVE
    from embodiedforge.basketball.motion import DECISION
    from embodiedforge.basketball.policy import ShotPolicy

    policy = _Residual(court, ShotPolicy(court))
    rng = np.random.default_rng(41)
    with torch.no_grad():
        grip = policy.reserve.grip
        grip.copy_(torch.from_numpy(rng.normal(0, 0.005, grip.shape)))
    feedback = replace(_joint_feedback(), pulses=policy.pulses())
    for offset in [-3.2, -1.15, 0, 1.15, 3.2]:
        maps = feedback.maps.copy()
        maps[3, -1] = offset
        target = rng.uniform([2.0, -0.075], [3.2, 0.075])
        delta, _ = replace(feedback, maps=maps).early(
            target, np.zeros((OBSERVE, CHANNELS))
        )
        x = torch.tensor([[*target, offset / 1000, 0.0]], dtype=torch.float64)
        with torch.no_grad():
            actual = (policy(x) - policy.arm_targets(x))[0].numpy()
        np.testing.assert_array_equal(actual[: APPLY - DECISION], 0)
        np.testing.assert_allclose(
            actual[APPLY - DECISION :], delta, rtol=0, atol=1e-14
        )


def test_streaming_controller_timing_and_observation_limits(court):
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import (
        DECISION,
        LATE_SAMPLES,
        SENSE,
        STEPS,
        TAIL,
        WINDOW,
        reference,
    )

    _, reference_controls = reference(court)
    calls = []

    def predict(obs):
        calls.append(tick)
        np.testing.assert_allclose(obs, [2.5, 0, 0.3, 1.0])
        return reference_controls[DECISION : DECISION + WINDOW]

    def refine(obs):
        calls.append(tick)
        assert obs.shape == (30,)
        np.testing.assert_allclose(obs[4:].reshape(2, -1)[:, :2], [[0.3, 1.0]] * 2)
        return np.zeros((TAIL, 29))

    ctrl = ShotController(court, [2.5, 0], predict, refine)
    with pytest.raises(ValueError, match="consecutive"):
        ctrl.step(2)
    for tick in range(STEPS):
        if tick == SENSE.start:
            with pytest.raises(ValueError, match="finite"):
                ctrl.step(tick)
        actual = ctrl.step(tick, [0.3, 1.0], reference_controls[tick])
        np.testing.assert_array_equal(actual, reference_controls[tick])
    assert ctrl.finished
    assert calls == [SENSE.stop - 1, LATE_SAMPLES[-1]]
    with pytest.raises(ValueError, match="consecutive"):
        ctrl.step(STEPS)


def test_constant_sensor_bias_invariant_to_changes_of_origin(court):
    from mujoco import rollout

    from embodiedforge.basketball.motion import SENSE, reference
    from embodiedforge.basketball.observer import (
        BiasEstimator,
        fit_bias_estimator,
        history,
        window_means,
    )

    q, controls = reference(court)
    initial = np.tile(np.r_[0, q, np.zeros(court.nv)], (12, 1))
    initial[:, 37] += np.linspace(-0.003, 0.003, len(initial))
    u = np.tile(controls[: SENSE.stop - 1], (len(initial), 1, 1))
    states = rollout.rollout(court, mj.MjData(court), initial, u)[0]
    samples = history(states[..., 1:])
    estimator = fit_bias_estimator(window_means(samples))
    restored = BiasEstimator.load(estimator.record())
    bias = np.array([0.004, -0.003])
    translated = samples[2].copy()
    translated[:, :2] += bias
    np.testing.assert_allclose(restored(translated), bias, atol=0.00025)
    assert np.array_equal(restored(translated), estimator(translated))
    with pytest.raises(ValueError, match="history"):
        estimator(translated[:-1])
    with pytest.raises(ValueError, match="coefficients"):
        BiasEstimator.load({**estimator.record(), "weights": [np.nan]})
