"""Causality and bounds for the experimental wrist and fingertip policy."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def wrist(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.11")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_wrist_feedback

    return g1_wrist_feedback


def params():
    return dict(
        pulses=np.zeros((13, 24)),
        mapping=np.zeros((3, 2, 24)),
        coef=np.zeros((595, 2)),
        mean=np.zeros(34),
        std=np.ones(34),
        protection=np.zeros((10, 22)),
        recovery=np.zeros((34, 20)),
    )


def test_wrist_sensor_order_quantization_and_clip(wrist):
    forces = np.tile([1.04, 2.06], (200, 1))
    forces[-20:] = [42.0, 3.0]
    expected = np.tile([1.0, 2.1], 10)
    expected[-2:] = [40.0, 3.0]
    np.testing.assert_array_equal(wrist.sensor(forces), expected)
    for invalid in [forces[1:], -forces, np.full_like(forces, np.nan)]:
        with pytest.raises(ValueError):
            wrist.sensor(invalid)


def test_wrist_readout_has_no_access_to_future_tips(wrist):
    class Arm:
        def step(self, tick, ball, joints):
            return np.zeros(29)

    observed = []

    def policy(pressure):
        observed.append(pressure)
        return np.ones(24)

    controller = wrist.WristController(Arm(), (-1, 1), False, policy)
    with pytest.raises(ValueError):
        controller.step(200)
    with pytest.raises(ValueError):
        controller.observe_tips(2, [1.0, 1.0])
    for tick in range(1, 200):
        controller.observe_tips(tick, [1.0, 0.0])
        assert not controller.step(tick).any()
    assert not observed
    controller.observe_tips(200, [11.0, 2.0])
    np.testing.assert_allclose(observed[0][-2:], [1.5, 0.1])
    controller.observe_tips(201, [100.0, 100.0])
    assert len(observed) == 1
    assert not controller.step(213).any()
    assert controller.step(214).any()
    assert not controller.step(300).any()


def test_wrist_residual_is_bounded_and_mirrored_once(wrist):
    for n in [24, 46]:
        weights = np.linspace(-2, 2, n)
        right = wrist.wave(weights, False)
        np.testing.assert_array_equal(
            wrist.wave(weights, True), wrist.mirror_joints(right)
        )
        assert not right[:214].any()
        assert not right[:, :22].any()
    for invalid in [np.zeros(25), np.full(46, np.inf), np.full(24, 50.0)]:
        with pytest.raises(ValueError):
            wrist.wave(invalid, False)


def test_wrist_policy_bounds_feedback_and_rejects_incomplete_packets(wrist):
    values = params()
    values["coef"][0] = [100, -50]
    values["mapping"][:, 0, 0] = 1.0
    values["recovery"][0, :] = 6.5
    policy = wrist.WristPolicy(values)
    pressure = np.ones(20)
    fixed = policy.bind("high", 3.2, 10, False, feedback=False)
    action = policy.bind("high", 3.2, 10, False, protect=True)
    assert not fixed(pressure).any()
    assert action(pressure).shape == (46,)
    assert action(pressure)[0] == -7.0
    settings = wrist.context("high", 3.2, 10)
    pressure[1] = np.nan
    with pytest.raises(ValueError):
        action(pressure)
    restored = policy.recover(settings, False, pressure)
    assert restored[1] == 6.5 and np.isnan(pressure[1])
    pressure[4] = np.nan
    with pytest.raises(ValueError):
        policy.recover(settings, False, pressure)
    with pytest.raises(ValueError):
        wrist.WristPolicy(dict(values, protection=np.zeros((22, 10))))


def test_recovery_is_independent_of_missing_value_and_training_labels(wrist):
    import fit_g1_wrist_feedback as fit

    x = np.random.default_rng(12).normal(size=(128, 36))
    x[:, 0] = 1
    x[:, 14] = 2 * x[:, 15] + 1
    matrix = fit.recovery_matrix(x)
    x[:, 34:] = np.nan
    np.testing.assert_array_equal(fit.recovery_matrix(x), matrix)
    np.testing.assert_allclose(np.diag(matrix[14:]), 0, atol=1e-12)
    assert np.mean(abs(x[:, :34] @ matrix[:, 0] - x[:, 14])) < 0.05


def test_policy_uses_disjoint_trial_streams(wrist):
    import fit_g1_wrist_feedback as fit

    calibration = {t["noise_seed"] for _, _, t, _ in fit.calibration_cases()}
    assert len(list(fit.protection_cases())) == 68
    for suite, n in [("unseen", 512), ("load", 96), ("sensors", 384), ("far", 512)]:
        trials = list(fit.trials(suite))
        assert len(trials) == n
        seeds = {c[2]["noise_seed"] for c in trials}
        assert calibration.isdisjoint(seeds)
        calibration.update(seeds)


def test_distance_correction_only_moves_fingers_late(wrist):
    for style in wrist.STYLES:
        for distance in [2.0, 2.6]:
            assert not wrist.load_settings(style, distance).any()
        weights = wrist.load_settings(style, 3.2) @ np.ones((5, 10))
        trace = wrist.load_pulses(weights)
        assert trace.shape == (wrist.STEPS, 2)
        assert not trace[:236].any()
        assert trace[245, 0] > 0 and trace[266, 1] > 0
        assert not trace[270:].any()
    with pytest.raises(ValueError):
        wrist.WristPolicy(dict(params(), load=np.full((5, 10), 6.1)))


def test_support_is_isolated_to_opposite_hip_after_release(wrist):
    for left, motor, peak in [(False, 1, 0.006), (True, 7, -0.006)]:
        trace = wrist.wave(np.zeros(46), left, support=True)
        ticks, motors = np.nonzero(trace)
        np.testing.assert_array_equal(ticks, np.arange(284, 315))
        assert np.all(motors == motor)
        assert trace[299, motor] == pytest.approx(peak)
        assert not wrist.wave(np.zeros(46), left).any()


def test_repeat_suite_changes_only_encoder_noise(wrist):
    import fit_g1_wrist_feedback as fit

    repeat = list(fit.trials("repeat"))
    stance = list(fit.trials("stance"))
    assert len(repeat) == 256 and len(stance) == 192
    seen = {trial["noise_seed"] for _, _, trial, _ in stance}
    seeds = {trial["noise_seed"] for _, _, trial, _ in repeat}
    assert len(seeds) == 64 and seen.isdisjoint(seeds)
    for style, left, trial, f in repeat:
        anchor = stance[32 if left else 0][2]
        assert style == "direct" and f in (2, 4)
        assert dict(trial, noise_seed=anchor["noise_seed"]) == anchor


def test_capsule_surface_gap_handles_end_and_side(wrist):
    pytest.importorskip("scipy")
    import mujoco as mj
    from audit_g1_wrist_surface import capsule_gap

    model = mj.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="capsule" fromto="0 0 0 .1 0 0" '
        'size=".01"/></worldbody></mujoco>'
    )
    data = mj.MjData(model)
    mj.mj_fwdPosition(model, data)
    for center, expected in [([0.05, 0.129, 0], -1), ([0.235, 0, 0], 5)]:
        assert capsule_gap(model, data, 0, np.array(center), 0.12) == pytest.approx(
            expected
        )


def test_visual_tip_weights_follow_hinges_without_moving_palm(wrist):
    pytest.importorskip("PIL")
    from film_g1_wrist_surface import weights

    points = (
        np.array([[164, 41, 31], [170, 42, 7], [80, 36, 11], [165, 40, -16]]) / 1000
    )
    expected = [[1, 0], [0, 1], [0, 0], [0, 0]]
    np.testing.assert_array_equal(weights(points, False), expected)
    np.testing.assert_array_equal(weights(points * [1, -1, 1], True), expected)


def test_deferred_net_compares_whole_robot_and_precontact_ball(wrist):
    from types import SimpleNamespace

    import pace_g1_wrist as pace

    result = dict(
        commands_sha256="tape",
        release_ms=1,
        made=True,
        rim_contact=False,
        board_contact=False,
        states_sha256="simulation",
    )
    net = dict(first_contact_s=0.003, cleared_below_net=True)
    hand = SimpleNamespace(targets=np.zeros(2), angle=np.zeros(2), torque=np.zeros(2))
    trace = SimpleNamespace(states=np.zeros((6, 84)), release=1)
    arena = SimpleNamespace(states=trace.states.copy(), release=1)
    paced = result, trace, hand
    full = dict(result, net=net), arena, hand
    arena.states[4:, 36] = 1
    assert pace.check_deferred(paced, full, 2)["cleared"]
    arena.states[3, 36] = 1
    with pytest.raises(ArithmeticError, match="Trajectory mismatch"):
        pace.check_deferred(paced, full, 2)
    arena.states[3, 36] = 0
    arena.states[5, pace.NQ + 34] = 1
    with pytest.raises(ArithmeticError, match="Trajectory mismatch"):
        pace.check_deferred(paced, full, 2)
    arena.states[5, pace.NQ + 34] = 0
    net["first_contact_s"] = None
    with pytest.raises(ArithmeticError, match="Trajectory mismatch"):
        pace.check_deferred(paced, full, 2)


def test_paced_readout_starts_each_command_once(wrist):
    from types import SimpleNamespace

    import pace_g1_wrist as pace

    starts, readings = [], []
    base = SimpleNamespace(
        step=lambda tick, ball, joints: tick,
        observe_tips=lambda tick, pair: readings.append(tick),
    )
    clock = pace.Paced(base)
    clock.start = starts.append
    clock.origin = 0
    for tick in range(214):
        if 0 < tick <= 212:
            clock.observe_tips(tick, [0, 0])
        assert clock.step(tick, None, None) == tick
    assert starts == list(range(214))
    assert readings == list(range(1, 201))
