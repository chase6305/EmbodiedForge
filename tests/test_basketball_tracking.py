"""Tests for the high-jitter overhead observer and its streaming decisions."""

import io
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")


def calibration():
    from embodiedforge.basketball.grip import (
        CENTER,
        PHASES,
        RANK,
        SIZE,
        GripCalibration,
    )

    rng = np.random.default_rng(3481)
    mean = rng.uniform(-1, 1, (PHASES, SIZE))
    mean[:, -2:] = CENTER
    factor = rng.normal(0, 0.00015, (PHASES, SIZE, RANK))
    return GripCalibration(mean, factor)


def test_grip_limit_is_continuous_and_uses_the_actor_height_weight():
    from embodiedforge.basketball.grip import CENTER, limit_grip

    heights = [-0.002, 0, 0.002]
    displacement = np.linspace(-0.010, 0.010, 101)
    for dz in heights:
        y = np.array(
            [limit_grip(np.array(CENTER) + [d - 0.64 * dz, dz]) for d in displacement]
        )
        np.testing.assert_array_equal(y[:, 1], np.full(len(y), CENTER[1] + dz))
        x = y[:, 0] - CENTER[0] + 0.64 * dz
        assert (np.diff(x) > 0).all()
        interior = np.abs(displacement) <= 0.003
        np.testing.assert_allclose(x[interior], displacement[interior], atol=1e-14)
        assert np.max(np.abs(x)) < 0.00415


@pytest.mark.parametrize("camera", (True, False))
def test_delayed_arm_projection_matches_full_noise_covariance(camera):
    from embodiedforge.basketball.camera import CameraProfile
    from embodiedforge.basketball.grip import ANGLES, BALL, HOLD

    bank = calibration()
    profile = CameraProfile.from_hz(60, phase=3, latency=6) if camera else None
    result = bank.project(profile)
    phase = 8
    ticks = result.ticks
    if camera:
        assert ticks[-1] + profile.latency <= HOLD
        np.testing.assert_array_equal(ticks, profile.captures(HOLD))
    else:
        assert not len(ticks)
    rows = (2 * (ticks[:, None] - 1) + np.arange(2)).ravel()
    idx = np.r_[rows, BALL : BALL + ANGLES]
    noise = np.zeros((len(idx), len(idx)))
    count = len(rows)
    if count:
        ball = (np.eye(len(ticks)) * 1.8**2 + 0.3**2 / 3) * 1e-6
        noise[:count, :count] = np.kron(ball, np.eye(2))
    angular = (np.eye(18) / 5 + 0.25**2) * (0.72e-3) ** 2
    noise[count:, count:] = np.kron(angular, np.eye(15))
    signals = bank.factor[phase, idx]
    expected = np.linalg.solve(
        signals @ signals.T + noise, signals @ bank.factor[phase, -2:].T
    )
    np.testing.assert_allclose(result.weight[phase], expected, atol=1e-11)

    # Force a recognizable phase through the delivered arm measurements.
    # NaNs stand for samples that cannot have arrived yet.
    arms = np.repeat(result.phases[phase], 5, axis=0)
    arms = np.vstack((arms, np.full((40, 15), np.nan)))
    packets = np.vstack(
        (bank.mean[phase, rows].reshape(-1, 2), np.full((10, 2), np.nan))
    )
    prediction = result(packets, arms)
    expected = bank.mean[phase, -2:].copy()
    expected[0] -= 0.00015 / (1 + len(ticks) / 8)
    np.testing.assert_allclose(prediction, expected, atol=1e-11)


def test_grip_calibration_validates_all_phase_data():
    from embodiedforge.basketball.grip import GripCalibration

    bank = calibration()
    for mean in (bank.mean[:-1], bank.mean.astype(np.float32), bank.mean * np.nan):
        with pytest.raises(ValueError, match="grip calibration"):
            GripCalibration(mean, bank.factor)
    buffer = io.BytesIO()
    np.savez(buffer, mean=bank.mean, factor=bank.factor)
    loaded = GripCalibration.load(buffer.getvalue())
    np.testing.assert_array_equal(loaded.factor, bank.factor)
    buffer = io.BytesIO()
    np.savez(buffer, mean=bank.mean, weights=bank.factor)
    with pytest.raises(ValueError, match="calibration fields"):
        GripCalibration.load(buffer.getvalue())


@pytest.mark.parametrize("noisy", (True, False))
def test_tracking_steps_follow_measurements_and_bounded_commands(noisy):
    from embodiedforge.basketball.steering import (
        END,
        LOAD_COMPUTE,
        TRACK_COMPUTE,
        TRACK_STEPS,
        TRACK_TICKS,
        TRACK_WIDTHS,
        Steering,
        SteeringState,
    )

    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    calls = []

    def tracking(index):
        def execute(values):
            assert values.shape == (TRACK_WIDTHS[index],)
            assert np.isfinite(values).all()
            calls.append(index)
            if index:
                expected = 0.5 if index == 1 else 1
                np.testing.assert_allclose(
                    values[-2:], np.array([0.03, -0.02]) * expected
                )
            delta = np.zeros((END - TRACK_STEPS[index], 29))
            delta[:, index] = 0.2
            return delta, np.array([0.03, -0.02])

        return execute

    def normal(entries, size, label):
        def execute(values):
            assert values.shape == (entries,) and np.isfinite(values).all()
            calls.append(label)
            return (np.full((size, 29), 0.001),)

        return execute

    def load(inputs):
        assert tick == LOAD_COMPUTE
        assert np.isfinite(inputs).all()
        return np.zeros((72, 29)), np.zeros(19)

    policy = Steering(
        load,
        normal(286, 52, "aim"),
        final=normal(410, 36, "finish"),
        tracking=tuple(tracking(j) for j in range(4)),
    )
    state = SteeringState(policy)
    state.angles[:] = np.nan
    commands = np.zeros((950, 29))
    commands[135, 0] = 0.9
    for tick in range(1, 174):
        state.angles[tick - 1] = 0.002 if noisy and tick % 2 else 0
        if tick == 90:
            state.observe_hold()
        before = commands.copy() if tick in TRACK_COMPUTE else commands
        count = len(calls)
        if tick == 130:
            state.redistribute(model, commands, np.zeros(30))
        state.update(model, commands, tick)
        if tick in TRACK_COMPUTE:
            if noisy:
                index = TRACK_COMPUTE.index(tick)
                start = TRACK_STEPS[index]
                assert TRACK_TICKS[index] <= tick < start
                assert len(calls) == count + 1
                np.testing.assert_array_equal(commands[:start], before[:start])
                assert np.any(commands[start] != before[start])
        else:
            assert len(calls) == count
    assert not commands[END:].any()
    assert abs(commands).max() <= 1
    if noisy:
        assert calls == [0, 1, 2, 3]
        assert state.scale == pytest.approx(0.5)
        np.testing.assert_allclose(
            state.metrics()["tracking_requests_m"][0], [0.015, -0.010]
        )
    else:
        assert calls == ["aim", "finish"]
        assert "tracking_requests_m" not in state.metrics()


def test_tracking_input_ignores_later_windows():
    from embodiedforge.basketball.steering import (
        TRACK_TICKS,
        TRACK_WIDTHS,
        track_inputs,
    )

    rng = np.random.default_rng(3453)
    history = rng.normal(size=(3, TRACK_WIDTHS[0]))
    request = rng.normal(size=(3, 2))
    for i in range(1, len(TRACK_TICKS)):
        angles = rng.normal(size=(3, 43, 29))
        angles[:, TRACK_TICKS[i] - TRACK_TICKS[0] :] = np.nan
        result = track_inputs(history, angles, request, i)
        assert result.shape == (3, TRACK_WIDTHS[i])
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[:, -2:], request)
        for row in range(3):
            single = track_inputs(history[row], angles[row], request[row], i)
            np.testing.assert_allclose(single, result[row], atol=1e-12)
        history = result


def test_wrist_limit_scales_only_lift_and_keeps_the_queued_prefix():
    from embodiedforge.basketball.control import apply_lift
    from embodiedforge.basketball.motion import LIFT_STEP
    from embodiedforge.basketball.steering import END, Steering, SteeringState

    model = SimpleNamespace(nu=29, jnt_range=np.tile([-2.0, 2.0], (30, 1)))
    model.jnt_range[27, 0] = -1.97222
    plan = np.zeros((950, model.nu))
    plan[182, 26] = -1.925891
    delta = np.zeros((END - LIFT_STEP, model.nu))
    delta[182 - LIFT_STEP, 26] = -0.057654
    delta[:, 19] = 0.03
    original = plan.copy()
    # Reproduce an outlying long shot on the right wrist roll axis.
    with pytest.raises(ValueError, match="joint range"):
        apply_lift(model, plan, delta, LIFT_STEP, None)
    np.testing.assert_array_equal(plan, original)
    policy = Steering(None, None, final=True, tracking=(None,) * 4)
    state = SteeringState(policy)
    scale = apply_lift(model, plan, delta, LIFT_STEP, state)
    assert 0.80 < scale < 0.81 and state.metrics()["lift_scale"] == scale
    np.testing.assert_array_equal(plan[:LIFT_STEP], original[:LIFT_STEP])
    np.testing.assert_array_equal(plan[END:], original[END:])
    np.testing.assert_allclose(
        plan[LIFT_STEP:END] - original[LIFT_STEP:END], delta * scale
    )
    assert plan[182, 26] >= model.jnt_range[27, 0]
    snapshot = plan.copy()
    delta[0, 20] = np.nan
    with pytest.raises(ValueError, match="Invalid encoder correction"):
        apply_lift(model, plan, delta, LIFT_STEP, state)
    np.testing.assert_array_equal(plan, snapshot)


def test_follow_and_tracking_commands(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball import (
        follow_training,
        footing_training,
        steering_training,
    )
    from embodiedforge.basketball.cli import main

    calls = []

    def fit(bundle, output, source, **kwargs):
        assert bundle == tmp_path and source is None and output == tmp_path / "new"
        calls.append(kwargs)
        return {}

    monkeypatch.setattr(follow_training, "fit_follow", fit)
    monkeypatch.setattr(footing_training, "fit_footing", fit)
    monkeypatch.setattr(steering_training, "fit_steering", fit)
    common = [
        "--bundle",
        str(tmp_path),
        "--output",
        str(tmp_path / "new"),
        "--threads",
        "3",
        "--physics",
        "mjbatch",
        "--updates",
        "4",
    ]
    main(["fit-follow", *common, "--high-wrist"])
    main(["fit-steering", *common, "--track-release", "--seed", "12"])
    main(["fit-steering", *common, "--guard-release"])
    main(["fit-follow", *common, "--compact-guide"])
    main(["fit-follow", *common, "--quick-wrist"])
    main(["fit-steering", *common, "--wide-aim"])
    main(["fit-footing", *common, "--seed", "17"])
    for options in calls:
        assert options["threads"] == 3
        assert options["physics"] == "mjbatch" and options["updates"] == 4
    assert calls[0]["high_wrist"]
    assert calls[1]["track_release"] and not calls[1]["refine_release"]
    assert calls[1]["seed"] == 12
    assert calls[2]["guard_release"] and not calls[2]["track_release"]
    assert calls[3]["compact_guide"] and not calls[3]["high_wrist"]
    assert calls[4]["quick_wrist"] and not calls[3]["quick_wrist"]
    assert calls[5]["wide_aim"] and not calls[5]["guard_release"]
    assert calls[6]["seed"] == 17
    with pytest.raises(SystemExit):
        main(["fit-steering", *common, "--wide-aim", "--guard-release"])
    with pytest.raises(SystemExit):
        main(["fit-steering", *common, "--track-release", "--refine-release"])
    with pytest.raises(SystemExit):
        main(["fit-steering", *common, "--guard-release", "--track-release"])
    assert len(calls) == 7


@pytest.mark.parametrize("noisy", [False, True])
def test_guard_observes_the_issued_request_and_no_future_angles(noisy):
    from embodiedforge.basketball.steering import (
        EFFORT_COMPUTE,
        EFFORT_INPUT,
        END,
        GUARDED,
        TRACK_WIDTHS,
        Steering,
        SteeringState,
    )

    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    events = []

    def adjust(index):
        def apply(values):
            events.append(tick)
            assert np.isfinite(values).all() and len(values) == TRACK_WIDTHS[index]
            if index == 2:
                history.append(values.copy())
            if index == 3:
                np.testing.assert_allclose(values[-2:], [0.03, -0.02])
                np.testing.assert_allclose(values[-23:-8], angles[171:178, 14:].mean(0))
                assert tick == 178
            pulse = np.zeros((END - GUARDED.steps[index], 29))
            pulse[:, index] = 0.2
            return pulse, np.array([0.06, -0.04])

        return apply

    def guard(values):
        assert tick == EFFORT_COMPUTE
        events.append(tick)
        assert values.shape == (EFFORT_INPUT,)
        np.testing.assert_array_equal(values[:-2], history[-1])
        np.testing.assert_allclose(values[-2:], [0.03, -0.02])
        delta = np.zeros((36, 29))
        delta[0, 28] = -0.01
        return (delta,)

    history = []
    state = SteeringState(
        Steering(
            load=lambda x: (np.zeros((72, 29)), np.zeros(19)),
            aim=lambda x: (np.zeros((52, 29)),),
            final=lambda x: (np.zeros((36, 29)),),
            tracking=tuple(adjust(i) for i in range(4)),
            effort=guard,
        )
    )
    angles = state.angles
    assert len(angles) == 178
    angles[:] = np.nan
    commands = np.zeros((950, 29))
    commands[170, 2] = 0.9
    for tick in range(1, 180):
        if tick <= len(angles):
            angles[tick - 1] = tick * 0.0001 + (0.002 if noisy and tick % 2 else 0)
        if tick == 90:
            state.observe_hold()
        if tick == 130:
            state.redistribute(model, commands, np.zeros(30))
        queued = commands[: tick + 1].copy()
        state.update(model, commands, tick)
        np.testing.assert_array_equal(commands[: tick + 1], queued)

    if noisy:
        assert events == [132, 146, 166, 167, 178]
        assert commands[170, 28] == pytest.approx(-0.01)
        assert commands[179, 3] == pytest.approx(0.2)
        assert len(state.metrics()["tracking_requests_m"]) == 4
    else:
        assert events == []
        assert commands[170, 28] == 0
    assert not commands[END:].any()


@pytest.mark.parametrize("stage", [0, 2, 3])
def test_effort_guard_is_per_joint_and_decays_before_window_end(stage):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.effort_guard import (
        ARMS,
        TAIL,
        EffortGuard,
        effort_inputs,
        effort_steps,
    )
    from embodiedforge.basketball.steering import END, GUARDED, TRACK_WIDTHS

    x = torch.zeros((2, TRACK_WIDTHS[stage]), dtype=torch.float64)
    shift = x[:, :2]
    width = effort_inputs(x, shift, stage).shape[1]
    count = effort_steps(stage)
    weights = np.zeros((width, count, ARMS))
    weights[0, -1, -1] = 1.1
    weights[0, 0, -2] = -1.1
    weights[0, :, 1] = 0.87
    guard = EffortGuard(stage, weights.reshape(width, -1), np.full(29, 0.16))
    (delta,) = guard(torch.cat((x, shift), 1))
    assert delta.shape == (2, END - GUARDED.steps[stage], 29)
    assert not torch.any(delta[:, :, :27])
    assert not torch.any(delta[:, : count - 1, -1])
    assert not torch.any(delta[:, count - 1 + len(TAIL) :, :])
    assert delta[0, 0, -2] > 0 and delta[0, count - 1, -1] < 0
    np.testing.assert_allclose(delta[0, : len(TAIL), -2] / delta[0, 0, -2], TAIL)


def test_effort_calibration_matches_a_centered_ridge_solve_in_chunks():
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.effort_guard import ARMS, effort_inputs, effort_steps
    from embodiedforge.basketball.effort_training import _EffortFit
    from embodiedforge.basketball.steering import TRACK_WIDTHS

    rng = np.random.default_rng(417)
    x = rng.normal(0, 0.003, (131, TRACK_WIDTHS[2]))
    x[:, :4] += [2.6, 0, 0.21256, 1.31325]
    r = rng.normal(0, 0.02, (len(x), 2))
    y = rng.normal(0, 0.25, (len(x), effort_steps(2), ARMS))
    fit = _EffortFit(2)
    for rows in np.array_split(np.arange(len(x)), 7):
        fit.add(x[rows], r[rows], y[rows])
    model = SimpleNamespace(
        actuator_forcerange=np.ones((29, 2)), actuator_gainprm=np.ones((29, 1))
    )
    a = effort_inputs(torch.from_numpy(x), torch.from_numpy(r), 2).numpy()
    z = a - a.mean(0)
    scale = z.std(0) + 0.0002
    scale[0] = z[:, 0] = 1.0
    z /= scale
    penalty = np.full(z.shape[1], 1e-6)
    penalty[: z.shape[1] - x.shape[1]] = 1e-7
    gram = z.T @ z + np.diag(penalty * len(z))
    reference = z @ np.linalg.solve(gram, z.T @ y.reshape(len(y), -1))
    np.testing.assert_allclose(
        a @ fit.finish(model).weights.numpy(), reference, atol=2e-8
    )
    assert fit.count == len(x)


def test_effort_bundle_requires_matching_recovery_and_timing(tmp_path):
    from embodiedforge.basketball.deploy import _sha, _steering_files
    from embodiedforge.basketball.steering import GUARDED, contract, parent_identity

    manifest = {
        "phase": {},
        "policy_sha256": "p",
        "court_sha256": "c",
        "correction": {"sha256": "l", "bias_estimator_sha256": "b"},
        "encoders": {"sha256": "e", "correction_sha256": "j"},
        "recovery": {"sha256": "r"},
    }
    spec = {
        "contract": contract(final=True, tracking=True, guarded=True),
        "parent": parent_identity(manifest),
        "recovery_sha256": "r",
    }
    for name in ("load", "aim", "final", "effort166", "grip", *GUARDED.stages):
        path = tmp_path / (name + (".npz" if name == "grip" else ".onnx"))
        path.write_bytes(name.encode())
        spec[name + "_sha256"] = _sha(path.read_bytes())
    files = _steering_files(tmp_path, spec, manifest)
    assert "track178.onnx" in files and "track173.onnx" not in files
    selection = contract(final=True, tracking=True, guarded=True, adaptive_inputs=True)
    assert selection["kind"] == "g1-overhead-steering-v4"
    assert files == _steering_files(tmp_path, dict(spec, contract=selection), manifest)
    selection["input_selection"]["packet_through"] += 1
    with pytest.raises(ValueError, match="steering calibration"):
        _steering_files(tmp_path, dict(spec, contract=selection), manifest)
    with pytest.raises(ValueError, match="effort-aware"):
        contract(final=True, tracking=True, adaptive_inputs=True)
    with pytest.raises(ValueError, match="recovery"):
        _steering_files(tmp_path, dict(spec, recovery_sha256="other"), manifest)
    with pytest.raises(ValueError, match="steering calibration"):
        _steering_files(
            tmp_path, dict(spec, contract=contract(final=True, tracking=True)), manifest
        )
    (tmp_path / "effort166.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="steering graph"):
        _steering_files(tmp_path, spec, manifest)


def test_packet_loss_is_causal_and_does_not_accept_invalid_measurements():
    from embodiedforge.basketball.camera import CameraStream, dropped_arrivals

    def first(packets, angles):
        assert packets[0].tolist() == [1.0, 2.0]
        return packets[0].copy()

    def fallback(packets, angles, early=None):
        # A missing packet cannot leave unread storage in the observation.
        assert packets.size == 0
        return (angles[0, :2] if early is None else early) + 3

    camera = SimpleNamespace(
        arrivals={1: 0, 3: 1, 4: 2},
        channels=2,
        samples=[4],
        joints=lambda q: q[:2],
        first=first,
        late=SimpleNamespace(ticks=[1, 3, 4]),
    )
    angles = np.arange(29)
    strict = CameraStream(camera)
    with pytest.raises(ValueError, match="delivered"):
        strict.accept(1, None, angles)
    backup = SimpleNamespace(first=fallback, late=fallback)
    stream = CameraStream(camera, fallback=backup)
    with pytest.raises(ValueError, match="delivered"):
        stream.accept(1, [np.nan, 2.0], angles)
    stream.accept(1, [1.0, 2.0], angles)
    stream.accept(2, None, angles)
    assert stream.first_missing is None
    early = stream.first()
    stream.accept(3, None, angles)
    stream.accept(4, [5.0, 2.0], angles)
    assert stream.missing == 1 and stream.first_missing == 3
    np.testing.assert_array_equal(stream.late(early), [4.0, 5.0])
    early_loss = CameraStream(camera, fallback=backup)
    early_loss.accept(1, None, angles)
    np.testing.assert_array_equal(early_loss.first(), [3.0, 4.0])
    assert dropped_arrivals(camera, 13, cut=3) == {3, 4}
    assert dropped_arrivals(camera, 13, probability=1.0) == {1, 3, 4}
    assert not dropped_arrivals(camera, 13)
    with pytest.raises(ValueError, match="camera"):
        dropped_arrivals(None, 13, cut=0)
    with pytest.raises(ValueError, match="probability"):
        dropped_arrivals(camera, 13, probability=float("nan"))


@pytest.mark.parametrize("hz,latency", [(30, 10), (60, 6), (100, 0), (500, 0)])
def test_sensor_selection_uses_only_delivered_data(hz, latency):
    from embodiedforge.basketball.arm_sensors import ArmFilter
    from embodiedforge.basketball.camera import CameraProfile
    from embodiedforge.basketball.grip import BALL, HOLD
    from embodiedforge.basketball.sensing import assess, measured_ticks

    bank = calibration()
    index = 4
    # Hold a fixed phase signature in the arm channels while the ball
    # follows an arbitrary, non-stationary trajectory from calibration.
    bank.mean[index, BALL:-2] = 0.013
    profile = CameraProfile.from_hz(hz, latency=latency)
    projection = bank.project(profile)
    camera = SimpleNamespace(
        profile=profile,
        encoder_only=False,
        joints=ArmFilter.joints,
        grip=bank,
        first=SimpleNamespace(ticks=projection.ticks, noisy=projection),
    )
    joints = SimpleNamespace(encoder_only=True)
    q = np.full((178, 29), np.nan)
    q[:HOLD, 14:] = 0.013
    ticks = measured_ticks(camera)
    assert 3 <= len(ticks) and max(ticks) + latency < HOLD
    packets = np.full((len(ticks) + 10, 2), np.nan)
    # Static bias alone should not trigger a change in the feedback path.
    packets[: len(ticks)] = bank.mean[index, :BALL].reshape(-1, 2)[ticks - 1] + [
        0.003,
        -0.004,
    ]
    quiet = assess(joints, camera, packets, q)
    assert quiet.count == len(ticks) and not quiet.track and not quiet.rejected
    assert quiet.residual_mm < 1e-10
    off = (np.arange(len(ticks)) % 2)[:, None] * 2 - 1
    packets[: len(ticks)] += off * 0.0015
    tracking = assess(joints, camera, packets, q)
    assert tracking.track and not tracking.rejected
    assert not tracking.metrics()["high_encoder_jitter"]
    packets[: len(ticks)] += off * 0.004
    bad = assess(joints, camera, packets, q)
    assert bad.selected(camera) is joints and bad.rejected
    assert tracking.selected(camera) is camera
    packets[0] = np.nan
    with pytest.raises(ValueError, match="packets"):
        assess(joints, camera, packets, q)
    q[:HOLD, 14:] += np.random.default_rng(18).normal(0, 0.00025, (HOLD, 15))
    joint = assess(joints, joints, None, q)
    assert joint.count == 0 and joint.track and not joint.rejected
    assert joint.metrics()["high_encoder_jitter"]


def test_bad_camera_and_late_loss_use_matching_joint_filter():
    from embodiedforge.basketball.camera import CameraStream
    from embodiedforge.basketball.sensing import Selection

    def rejected(packets, encoders, early=None):
        assert packets.size == 0
        return np.array([3.0, 4.0]) if early is None else early + 5

    def good(packets, encoders, early=None):
        return packets[0] if early is None else early - 2

    def readout(f):
        return SimpleNamespace(
            noisy=f, regular=lambda *_: pytest.fail("wrong path"), ticks=[1, 3]
        )

    joint = SimpleNamespace(
        encoder_only=True, first=readout(rejected), late=readout(rejected)
    )
    camera = SimpleNamespace(
        encoder_only=False,
        first=readout(good),
        late=readout(good),
        arrivals={1: 0, 3: 1},
        channels=2,
        samples=[4],
        joints=lambda q: q[:2],
    )
    angles = np.zeros(29)
    for discard in (True, False):
        stream = CameraStream(camera, fallback=joint)
        stream.accept(1, [8.0, 2.0], angles)
        stream.selection = Selection(0.4, 5.0 if discard else 0.2, 4, discard, joint)
        early = stream.first()
        assert stream.selected is (joint if discard else camera)
        np.testing.assert_array_equal(early, [3.0, 4.0] if discard else [8.0, 2.0])
        stream.accept(3, None, angles)
        assert stream.selected is joint
        np.testing.assert_array_equal(stream.late(early), early + 5)
