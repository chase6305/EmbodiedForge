"""Release timing, contact derivatives and deploy-only overhead feedback."""

import json
import os
from importlib.util import find_spec

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


@pytest.fixture(scope="module")
def overhead():
    from embodiedforge.basketball.scene import build_scene

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires the local mjlab 1.3.0 G1 asset")
    return build_scene(form="overhead")


def test_arm_pose_forward_and_pullback(overhead):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.contacts import ArmPoses
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import PADS, SIDES

    data = mj.MjData(overhead)
    initial, controls = reference(overhead)
    data.qpos[:] = initial
    samples, truth = [], []
    for tick in range(351):
        data.ctrl[:] = controls[tick]
        mj.mj_step(overhead, data)
        if tick not in (150, 188, 237, 290, 350):
            continue
        mj.mj_forward(overhead, data)
        samples.append(np.r_[data.qpos, data.qvel])
        pairs = []
        for sign, pad, side in zip((-1, 1), PADS, SIDES, strict=True):
            wrist = data.body(f"{side}_wrist_yaw_link")
            pairs.append(
                np.r_[
                    data.body(f"{side}_elbow_link").xpos,
                    wrist.xpos,
                    data.geom(pad).xpos,
                    sign * wrist.xmat.reshape(3, 3)[:, 1],
                ]
            )
        truth.append(pairs)
    values = torch.tensor(np.stack(samples)[None], requires_grad=True)
    pose = ArmPoses(overhead)
    measured = pose(values)
    np.testing.assert_allclose(measured[0].detach(), truth, atol=2e-12, rtol=0)
    rng = np.random.default_rng(330511)
    w = torch.tensor(rng.normal(size=measured.shape))
    v = torch.tensor(rng.normal(size=values.shape))
    gradient = torch.autograd.grad((measured * w).sum(), values)[0]
    assert torch.count_nonzero(gradient[..., 36:]) == 0
    with torch.no_grad():
        eps = 1e-6
        numerical = ((pose(values + eps * v) - pose(values - eps * v)) * w).sum() / (
            2 * eps
        )
    torch.testing.assert_close((gradient * v).sum(), numerical, atol=2e-8, rtol=2e-8)


def test_arm_clearance_matches_capsules_and_pullback(overhead):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.contacts import ArmPoses
    from embodiedforge.basketball.motion import reference

    data = mj.MjData(overhead)
    q, _ = reference(overhead)
    poses = np.tile(q, (32, 1))
    # Include a few aligned axes and configurations at both ends of each
    # capsule. Compare against independent native closest-point queries.
    poses[0, 22:36] = 0
    poses[1:, 22:36] = np.random.default_rng(12031).uniform(
        *overhead.jnt_range[16:30].T, (31, 14)
    )
    limbs = [
        overhead.geom(f"{side}_{part}_collision").id
        for side in ("left", "right")
        for part in ("shoulder_yaw", "elbow_yaw", "wrist")
    ]
    torso = overhead.geom("torso_collision").id
    truth = []
    for qpos in poses:
        data.qpos[:] = qpos
        mj.mj_fwdPosition(overhead, data)
        truth.append(
            [mj.mj_geomDistance(overhead, data, torso, g, 1.0, None) for g in limbs]
        )
    from embodiedforge.basketball.arm_clearance import ArmClearance

    probe = ArmClearance(overhead)
    states = np.column_stack((poses, np.zeros((len(poses), overhead.nv))))
    rng = np.random.default_rng(683719)
    directions = np.zeros((*states.shape, 3))
    directions[:, 22:36] = rng.normal(size=(len(states), 14, 3))
    distance, slopes = probe(states, directions)
    np.testing.assert_allclose(
        distance, np.asarray(truth)[:, [0, 3]], atol=2e-12, rtol=0.0
    )
    assert slopes.shape == (32, 2, 3)
    for j in range(3):
        delta = directions[1:, :, j] * 1e-6
        measured = (probe(states[1:] + delta) - probe(states[1:] - delta)) / 2e-6
        np.testing.assert_allclose(slopes[1:, :, j], measured, atol=3e-8, rtol=1e-6)
    assert probe(states, directions[..., :0])[1].shape == (32, 2, 0)
    with pytest.raises(ValueError, match="directions"):
        probe(states, directions[:-1])

    gap = ArmPoses(overhead).clearance
    values = torch.tensor(poses[None], requires_grad=True)
    np.testing.assert_allclose(
        gap(values).detach().reshape(-1, 6), truth, atol=2e-12, rtol=0
    )
    assert torch.autograd.gradcheck(gap, (values[:, 1:],), fast_mode=True)


def test_sole_gap_matches_loaded_and_unloaded_pads(overhead):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.contacts import SoleGaps
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import SOLES

    initial, controls = reference(overhead)
    data = mj.MjData(overhead)
    data.qpos[:] = initial
    states, truth = [], []
    soles = [overhead.geom(name).id for name in SOLES]
    floor = overhead.geom("floor").id
    for tick in range(240):
        data.ctrl[:] = controls[tick]
        mj.mj_step(overhead, data)
        if tick not in (45, 130, 185, 195, 212, 231):
            continue
        mj.mj_fwdPosition(overhead, data)
        states.append(data.qpos.copy())
        truth.append(
            [mj.mj_geomDistance(overhead, data, floor, g, 1.0, None) for g in soles]
        )
    assert np.min(truth) < 0 < np.max(truth)
    gap = SoleGaps(overhead)
    poses = torch.tensor(np.stack(states)[None, :], requires_grad=True)
    np.testing.assert_allclose(
        gap(poses).detach().reshape(-1, 8), truth, atol=2e-12, rtol=0
    )
    assert torch.autograd.gradcheck(gap, (poses,), fast_mode=True)


def test_follow_is_additive_and_preserves_the_old_return(overhead):
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.recovery import FOLLOW, LENGTH, START, Recovery

    _, controls = reference(overhead)
    targets = controls[START:].copy()
    expected = np.zeros(LENGTH)
    legacy = Recovery(targets, expected)
    lead = np.zeros((START - FOLLOW, 29))
    lead[2:-2, 17] = 0.002
    new = Recovery(targets, expected, lead)
    for policy in (legacy, new):
        payload = policy.payload("source")
        loaded = Recovery.load(payload, overhead, "source")
        assert loaded.contract == policy.contract
        window = controls.copy()
        window[FOLLOW + 3, 17] += 0.005  # A per-shot steering adjustment.
        before = window.copy()
        loaded.apply_follow(overhead, window)
        if policy is legacy:
            assert loaded.follow is None
        else:
            assert not loaded.follow.flags.writeable
            before[FOLLOW:START] += lead
        np.testing.assert_array_equal(before, window)
        with pytest.raises(ValueError, match="checkpoint"):
            Recovery.load(payload, overhead, "another-actor")
    for tick, value in ((0, 0.01), (-1, 0.05), (3, np.nan), (45, 0.25)):
        bad = lead.copy()
        bad[tick, 17] = value
        with pytest.raises(ValueError, match="follow-through|transition"):
            Recovery(targets, expected, bad).check(overhead)


def test_follow_training_windows_are_continuous():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.follow_training import (
        _CLOSE_GUIDE,
        _EXTENDED,
        _GUIDE,
        _HIGH_WRIST,
        _basis,
        _curve,
    )
    from embodiedforge.basketball.recovery import FOLLOW

    t = np.arange(FOLLOW, 845)
    b = _basis(t).numpy()
    assert not b[0].any() and not b[-50:].any()
    assert b.min() >= 0 and b.sum(1).max() <= 1 + 1e-12
    slow = _basis(t, 22).numpy()
    assert not slow[0].any() and slow[10].sum() < b[10].sum()
    np.testing.assert_array_equal(slow[22:], b[22:])
    for waypoints in (_GUIDE, _HIGH_WRIST, _CLOSE_GUIDE, _EXTENDED):
        table = np.asarray(waypoints)
        points = _curve(table[:, 0], waypoints)
        np.testing.assert_allclose(points[:, :9], table[:, 1:10] * 0.01, atol=1e-14)
        np.testing.assert_allclose(points[:, 9:], table[:, 10:], atol=1e-14)


def test_follow_torso_tilt_matches_kinematics(overhead):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.follow_training import _upright

    data = mj.MjData(overhead)
    rng = np.random.default_rng(64898)
    poses, expected = [], []
    for _ in range(12):
        q = data.qpos
        quat = rng.normal(size=4)
        q[3:7] = quat / np.linalg.norm(quat)
        q[19:22] = rng.uniform(-0.44, 0.44, 3)
        mj.mj_kinematics(overhead, data)
        poses.append(q.copy())
        expected.append(data.body("torso_link").xmat[8])
    x = torch.tensor(np.stack(poses), requires_grad=True)
    tilt = _upright(x)
    np.testing.assert_allclose(tilt.detach(), expected, atol=2e-14, rtol=0)
    assert torch.autograd.gradcheck(_upright, (x,), fast_mode=True)


def test_reference_support_and_laterality(overhead):
    from mujoco import rollout

    from embodiedforge.basketball.motion import SETTLE, Spot, contract, place, reference
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import (
        DT,
        PADS,
        TIP_RADIUS,
        build_scene,
        shot_form,
    )

    assert shot_form(overhead) == contract(overhead)["form"] == "overhead"
    default = build_scene()
    assert shot_form(default) == "two-hand" and "form" not in contract(default)
    assert contract(default)["motion_sha256"] != contract(overhead)["motion_sha256"]
    with pytest.raises(ValueError, match="form"):
        build_scene(form="other")
    for name, direction in zip(PADS, (-1, 1), strict=True):
        pad = overhead.geom(name)
        assert pad.size[0] == TIP_RADIUS
        assert direction * pad.pos[1] > 0
    q, u = reference(overhead)
    assert np.all(u[:SETTLE] == u[0]) and not np.array_equal(u[SETTLE], u[0])
    spot = Spot("centre", 2.60, 0)
    shot = replay(overhead, spot)
    native, _ = rollout.rollout(
        overhead,
        mj.MjData(overhead),
        np.r_[0, place(q, spot), np.zeros(overhead.nv)],
        u,
    )
    np.testing.assert_allclose(shot.states[1:], native[0, :, 1:], rtol=0, atol=1e-10)
    m = shot.metrics
    assert m["swish"] and m["motion_valid"] and m["foot_min_n"] > 20
    assert shot.foot_loads_n.shape == (len(u), 2)
    assert shot.foot_loads_n.min() == m["foot_min_n"]
    assert m["peak_demand_fraction"] < 1 and m["unloaded_steps"] == 0
    assert m["min_arm_torso_gap_mm"] > 0
    data = mj.MjData(overhead)
    data.qpos[:] = shot.states[round(m["closest_arm_s"] / DT), : overhead.nq]
    mj.mj_fwdPosition(overhead, data)
    gap = mj.mj_geomDistance(
        overhead,
        data,
        overhead.geom("torso_collision").id,
        overhead.geom(m["closest_arm_geom"]).id,
        1.0,
        None,
    )
    assert m["min_arm_torso_gap_mm"] == pytest.approx(1000 * gap, abs=1e-9)
    assert min(shot.arm_gaps_m) == pytest.approx(gap)
    assert np.argmin(shot.arm_gaps_m) == round(m["closest_arm_s"] / DT)
    for index, side in enumerate(("left", "right")):
        forces = shot.hand_loads_n[:, index]
        assert max(forces) == pytest.approx(m["hands"][side]["peak_n"])
        assert forces.sum() * DT == pytest.approx(m["hands"][side]["normal_impulse_ns"])
    for offset in (250, 550):
        tick = round((m["release_s"] + offset / 1000) / DT)
        data.qpos[:] = shot.states[tick, : overhead.nq]
        mj.mj_fwdPosition(overhead, data)
        for side, geom in zip(("left", "right"), PADS, strict=True):
            pose = m["follow_ms"][str(offset)][side]
            assert pose["pad_height_m"] == pytest.approx(data.geom(geom).xpos[2])
    hands = m["hands"]
    assert 40 <= hands["guide_lead_ms"] <= 60
    assert hands["right"]["last_load_s"] == m["release_s"]
    assert hands["right"]["normal_impulse_ns"] > hands["left"]["normal_impulse_ns"]
    for side in ("left", "right"):
        assert hands[side]["min_palm_cos"] > 0.2
        assert hands[side]["min_finger_up"] > 0
        assert hands[side]["max_wrist_bend_deg"] < 65
        assert hands[side]["backside_steps"] == hands[side]["contact_breaks"] == 0


def test_support_adjoint_matches_native_force(overhead):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contacts import ContactMeasurements
    from embodiedforge.basketball.launch import launch
    from embodiedforge.basketball.motion import DECISION, reference
    from embodiedforge.basketball.policy import prefix
    from embodiedforge.basketball.scene import PADS

    sim = LaunchAdjoint(overhead)
    start, _ = prefix(overhead, np.zeros((1, 3)))
    _, base = reference(overhead)
    command = torch.tensor(base[None, DECISION : DECISION + 24], requires_grad=True)
    measure = ContactMeasurements(overhead)
    values = measure(launch(sim, start, command))
    force = values[0, :, :, 1]

    def native(u):
        d = mj.MjData(overhead)
        d.qpos[:] = start[0, : overhead.nq]
        d.qvel[:] = start[0, overhead.nq :]
        expected = np.zeros((len(u), 2))
        pads = {overhead.geom(p).id: i for i, p in enumerate(PADS)}
        ball = overhead.geom("ball").id
        for k, step in enumerate(u):
            d.ctrl[:] = step
            mj.mj_step(overhead, d)
            for pair, address in zip(
                d.contact.geom, d.contact.efc_address, strict=True
            ):
                if address >= 0 and ball in pair:
                    other = pair[0] if pair[0] != ball else pair[1]
                    if other in pads:
                        expected[k, pads[other]] = d.efc_force[address]
        return expected

    u = command[0].detach().numpy()
    np.testing.assert_allclose(force.detach().numpy(), native(u), rtol=1e-6, atol=1e-7)
    direction = np.zeros_like(u)
    direction[10:16, 22:29] = np.linspace(-0.1, 0.1, 7)
    # Measure the entire response per hand. A single signed sum over time
    # can cancel the load and unload phases of the shooting wrist.
    tangent = torch.as_tensor(direction)
    analytic = np.empty(force.shape)
    for k, side in np.ndindex(analytic.shape):
        (gradient,) = torch.autograd.grad(force[k, side], command, retain_graph=True)
        analytic[k, side] = (gradient[0] * tangent).sum().item()
    eps = 1e-4  # peak change of 10 microradians
    finite = (native(u + eps * direction) - native(u - eps * direction)) / (2 * eps)
    magnitude = np.linalg.norm(finite, axis=0)
    assert (magnitude > 1).all()
    assert (np.linalg.norm(analytic - finite, axis=0) < 1e-5 * magnitude).all()


def test_lift_deadlines_and_windows(overhead):
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import (
        DECISION,
        LIFT_SAMPLES,
        LIFT_STEP,
        WINDOW,
        correction_contract,
        measure_late,
        reference,
    )

    _, base = reference(overhead)
    length = DECISION + WINDOW - LIFT_STEP
    assert length == correction_contract("overhead")["delta_steps"] == 68
    assert LIFT_STEP - LIFT_SAMPLES[-1] == 8
    assert correction_contract()["delta_steps"] == 25
    measurements = np.zeros((132, 84))
    measurements[:, 36] = np.arange(len(measurements)) * 0.001
    measurements[131, 36] = np.nan
    means = measure_late(measurements, ends=LIFT_SAMPLES)
    np.testing.assert_allclose(means[:, 0], [0.1005, 0.1205])
    calls = []

    def actor(obs):
        calls.append(tick)
        return base[DECISION : DECISION + WINDOW]

    def correction(obs):
        calls.append(tick)
        np.testing.assert_allclose(obs[4:], means.ravel())
        delta = np.zeros((length, 29))
        delta[0, 22] = -0.001
        return delta

    controller = ShotController(overhead, [2.6, 0], actor, correction)
    for tick in range(210):
        args = ([0.001 * tick, 0], np.zeros(29)) if tick <= 130 else ()
        command = controller.step(tick, *args)
        expected = base[tick].copy()
        if tick == LIFT_STEP:
            expected[22] -= 0.001
        np.testing.assert_array_equal(command, expected)
    assert calls == [90, 130]


def test_overhead_checkpoint_and_calibration_types(overhead, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.lift import FEATURES, STEPS, LiftCorrection
    from embodiedforge.basketball.policy import ShotPolicy, checkpoint, read_policy
    from embodiedforge.basketball.scene import build_scene
    from embodiedforge.basketball.training import Schedule

    policy = ShotPolicy(overhead)
    policy.enable_support(overhead)
    with torch.no_grad():
        policy.support[2, 4] = 0.02
    path = tmp_path / "checkpoint.json"
    path.write_text(json.dumps(checkpoint(policy, overhead)))
    restored = read_policy(overhead, path)
    np.testing.assert_array_equal(
        policy.act([2.3, 0.04, 0.2, 1.32]), restored.act([2.3, 0.04, 0.2, 1.32])
    )
    assert Schedule.for_form("overhead").aim == 18
    with pytest.raises(ValueError, match="Incompatible"):
        read_policy(build_scene(), path)
    rng = np.random.default_rng(70)
    for curved in (False, True):
        coeff = rng.normal(0, 0.003, (FEATURES, 2))
        basis = rng.normal(0, 0.04, (6 if curved else 4, STEPS, 29))
        net = LiftCorrection(np.zeros(30), np.eye(30), coeff, basis, curvature=curved)
        obs = rng.normal(size=30)
        np.testing.assert_array_equal(
            net.act(obs), LiftCorrection.load(net.record()).act(obs)
        )
        with pytest.raises(ValueError, match="basis"):
            LiftCorrection.load({**net.record(), "basis": basis[:2].tolist()})
        with pytest.raises(ValueError, match="Incompatible"):
            LiftCorrection.load({**net.record(), "contract": {}})


def test_arm_filter_uses_only_available_readings(overhead):
    from embodiedforge.basketball.arm_sensors import (
        CHANNELS,
        LAST,
        LATE,
        RANK,
        SIZE,
        TARGET,
        ArmCalibration,
        ArmFilter,
    )
    from embodiedforge.basketball.camera import CameraProfile, CameraStream
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import DECISION, LIFT_STEP, WINDOW, reference

    def constant(value):
        center = np.zeros(SIZE)
        center[TARGET:LATE] = [0.21, 1.34]
        center[LATE:] = value
        return ArmCalibration(center, np.zeros((SIZE, RANK)))

    fast, delayed = constant(1.0), constant(2.0)
    control = ArmFilter(fast, lambda x: None, delayed=delayed, threshold=0.1)
    assert control.encoder_only and not control.arrivals
    assert control.channels == 15
    assert not control.first.ticks.size and not control.late.ticks.size
    np.testing.assert_array_equal(control.joints(np.arange(29)), np.arange(14, 29))
    signals = np.zeros((LAST, CHANNELS))
    signals[90:] = np.nan
    packets = np.empty((0, 2))
    estimate = control.first(packets, signals)
    np.testing.assert_allclose(estimate, [0.21, 1.34])
    obs = np.r_[2.5, 0.0, estimate]
    signals[90:, :] = 1.0
    np.testing.assert_array_equal(control.late(packets, signals, obs), np.full(26, 2.0))
    signals[70:90, 0] = 0.12
    np.testing.assert_array_equal(control.late(packets, signals, obs), np.ones(26))
    # Reject a ball packet without consuming that tick, even at reset.
    _, base = reference(overhead)
    calls = []

    def policy(x):
        calls.append((tick, x.copy()))
        return base[DECISION : DECISION + WINDOW]

    def correction(x):
        calls.append((tick, x.copy()))
        return np.zeros((DECISION + WINDOW - LIFT_STEP, 29))

    feedback = ArmFilter(fast, correction, delayed=delayed, threshold=0.1)
    ctrl = ShotController(overhead, [2.5, 0], policy, encoders=feedback)
    assert ctrl.encoder_only
    with pytest.raises(ValueError, match="only joint"):
        ctrl.step(0, [0.15, 1.20])
    for tick in range(145):
        u = ctrl.step(tick, joints=np.zeros(29) if tick <= 130 else None)
        np.testing.assert_array_equal(u, base[tick])
    assert [t for t, _ in calls] == [90, 130]
    np.testing.assert_allclose(calls[1][1], np.r_[obs, np.full(26, 2.0)])

    profile = CameraProfile.from_hz(60, latency=6, phase=2)
    camera = ArmFilter(fast, correction, profile)
    assert not camera.encoder_only
    np.testing.assert_array_equal(camera.first.ticks, profile.captures(90))
    assert max(camera.arrivals) <= 130
    stream = CameraStream(camera)
    with pytest.raises(ValueError, match="delivered ball"):
        stream.accept(min(camera.arrivals), None, np.zeros(29))
    with pytest.raises(ValueError, match="without camera"):
        ShotController(overhead, [2.5, 0], policy, encoders=camera)
    with pytest.raises(ValueError, match="phase threshold"):
        ArmFilter(fast, correction, delayed=delayed, threshold=np.nan)
    with pytest.raises(ValueError, match="calibration"):
        ArmCalibration(np.zeros(SIZE), np.zeros((RANK, SIZE)))
    with pytest.raises(ValueError, match="encoder contract"):
        ArmCalibration.load({**fast.record(), "contract": {"hold_end": 91}})


def test_phase_observer_and_correction_use_measured_angles():
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.lift import PhaseCorrection
    from embodiedforge.basketball.motion import LATE_FIELDS
    from embodiedforge.basketball.observer import (
        SIZE,
        WIDTH,
        BiasEstimator,
        PhaseObserver,
    )

    weights = np.zeros((SIZE, 2))
    weights[0, 0] = 1.0
    fast = BiasEstimator(np.zeros(SIZE), weights, align_lift=True)
    delayed = BiasEstimator(np.full(SIZE, 0.001), weights, align_lift=True)
    configured = PhaseObserver(fast, delayed, 0.1)
    observer = PhaseObserver.load(configured.record())
    history = np.zeros((90, WIDTH))
    waist = LATE_FIELDS.index("waist_pitch")
    history[:70, waist] = 0.8
    np.testing.assert_allclose(observer(history), [-0.001, 0])
    history[70:, waist] = 0.11
    np.testing.assert_allclose(observer(history), [0, 0])
    with pytest.raises(ValueError, match="threshold"):
        PhaseObserver.load({**configured.record(), "waist_threshold_rad": True})
    with pytest.raises(ValueError, match="history"):
        observer(history[:-1])

    class Head(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def forward(self, obs):
            return obs.new_full((len(obs), 68, 29), self.value)

    policy = PhaseCorrection(Head(1), Head(2), -0.24)
    signal = torch.zeros((2, 30), dtype=torch.float64)
    signal[1, 4 + LATE_FIELDS.index("hip_pitch")] = -0.25
    output = policy(signal)
    assert (output[0] == 1).all() and (output[1] == 2).all()
