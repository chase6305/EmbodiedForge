"""Causality, joint limits and settling for the G1 overhead controller."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")


def test_jitter_uses_only_quiet_hold():
    from embodiedforge.basketball.arm_sensors import coarse_feedback

    rng = np.random.default_rng(3424)
    # Unknown constant bias, slow linear motion and missing future readings.
    q = rng.uniform(-1, 1, 29) + np.arange(166)[:, None] * 0.0003
    q[:23] = np.nan
    q[90:] = np.nan
    q[23:90, :14] = rng.normal(size=(67, 14))
    noise = rng.standard_normal(q.shape)
    assert not coarse_feedback(q + noise * 0.0001)
    assert coarse_feedback(q + noise * 0.0008)
    assert coarse_feedback((q + noise * 0.0008)[:90, 14:])
    with pytest.raises(ValueError, match="hold"):
        coarse_feedback(q[:89])
    q[89, 28] = np.nan
    with pytest.raises(ValueError, match="hold"):
        coarse_feedback(q)


@pytest.mark.parametrize("jitter", (False, True))
def test_steering_reads_only_available_history_and_changes_future(jitter):
    from embodiedforge.basketball.steering import Steering, SteeringState

    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    calls = {}

    def stage(name, steps, amplitude):
        def graph(values):
            assert np.isfinite(values).all()
            calls[name] = values.copy()
            output = np.full((steps, 29), amplitude)
            if name == "load":
                return output, np.arange(19)
            return (output,)

        return graph

    policy = Steering(
        load=stage("load", 72, 0.1),
        aim=stage("aim", 52, 0.2),
        noisy_aim=stage("noisy", 52, 0.1),
        final=stage("final", 36, 0.05),
    )
    state = SteeringState(policy)
    state.angles[:] = np.nan
    q = np.zeros((166, 29))
    if jitter:
        q[:90:2, 14:] = 0.002
    state.angles[:90] = q[:90]
    state.observe_hold()
    assert state.noisy is jitter
    commands = np.zeros((950, 29))
    # Only one wrist approaches its upper limit. All subsequent deltas
    # must see the same scale, including the history supplied at tick 166.
    commands[158, -1] = 0.8
    original = commands.copy()
    state.angles[:130] = q[:130]
    state.redistribute(model, commands, np.zeros(30))
    np.testing.assert_array_equal(commands[:134], original[:134])
    np.testing.assert_allclose(commands[134:206] - original[134:206], 0.1)
    previous = commands.copy()
    state.angles[130:146] = q[130:146]
    state.aim(model, commands)
    np.testing.assert_array_equal(commands[:154], previous[:154])
    np.testing.assert_allclose(commands[154:206] - previous[154:206], 0.1)
    assert state.scale == pytest.approx(1 / 3 if jitter else 0.5)
    previous = commands.copy()
    state.angles[146:166] = q[146:166]
    state.finish(model, commands)
    np.testing.assert_array_equal(commands[:170], previous[:170])
    np.testing.assert_allclose(commands[170:206] - previous[170:206], 0.05)
    np.testing.assert_array_equal(commands[206:], original[206:])
    assert np.abs(commands).max() <= 1
    assert calls["load"].shape == (237,)
    assert calls["aim"].shape == (286,)
    assert calls["final"].shape == (410,)
    assert calls["final"][-1] == int(jitter)
    np.testing.assert_allclose(calls["final"][-46:-1], 0.1)
    assert ("noisy" in calls) is jitter
    if jitter:
        assert calls["noisy"].shape == (331,)
        np.testing.assert_allclose(calls["noisy"][-45:], 0.2)


def test_ankle_feedback_is_bounded_and_fades_before_hold():
    from embodiedforge.basketball.recovery import (
        LENGTH,
        LIMIT,
        PITCH,
        START,
        Balance,
        Recovery,
    )

    data = Recovery(np.zeros((LENGTH, 29)), np.zeros(LENGTH))
    left, right = Balance(data), Balance(data)
    bias = np.linspace(-0.05, 0.05, 29)
    for i in range(LENGTH):
        angles = np.zeros(29)
        angles[list(PITCH)] = 0.12 if i % 100 >= 25 else 0
        u = left.step(START + i, angles)
        v = right.step(START + i, angles + bias)
        np.testing.assert_allclose(u, v, atol=1e-14)
        assert abs(u[4]) <= LIMIT and u[10] == u[4]
        assert np.count_nonzero(u) <= 2
    assert left.peak == LIMIT
    np.testing.assert_array_equal(u, data.targets[-1])
    assert not data.targets.any()
    with pytest.raises(ValueError, match="outside|Outside"):
        left.step(START + LENGTH, np.zeros(29))
    with pytest.raises(ValueError, match="recovery"):
        left.step(START, np.full(29, np.nan))


def test_adaptive_graph_uses_only_selected_predicted_error():
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.steering_graph import AdaptivePredictor, Correction

    # An extreme regression output must still obey the forward and sideways
    # correction bounds used to train the motion pulses.
    def regular(x):
        return x[:, 2:4]

    def noisy(x):
        return -regular(x)

    basis = np.zeros((12, 36, 29))
    basis[0, :, 14] = 1
    basis[4, :, 15] = 1
    graph = Correction(AdaptivePredictor(regular, noisy), basis)
    samples = torch.zeros((2, 410), dtype=torch.float64)
    samples[:, :4] = torch.tensor([2.6, 0.0, 1.0, -2.0])
    samples[1, -1] = 1
    (u,) = graph(samples)
    np.testing.assert_allclose(u[0, :, 14], -0.175)
    np.testing.assert_allclose(u[0, :, 15], 0.088)
    np.testing.assert_array_equal(u[1], -u[0])

    # At high jitter only, the same error can require a different motor
    # adjustment depending on the shoulder command that is already queued.
    wide = np.zeros((19, 36, 29))
    wide[15, :, 22] = 1
    graph = Correction(AdaptivePredictor(regular, noisy), basis, noisy_directions=wide)
    samples[:, -16 + 8] = 0.032
    samples[:, -31 + 8] = 0.016
    (queued,) = graph(samples)
    np.testing.assert_array_equal(queued[0], u[0])
    np.testing.assert_allclose(queued[1, :, 22], 1.5 * 0.175)
    assert torch.count_nonzero(queued[1]) == 36


def test_native_drive_labels_are_separate_from_adjoint_courts():
    pytest.importorskip("torch")
    from embodiedforge.basketball.steering_samples import (
        DERATED,
        NOMINAL,
        _release_challenges,
        drives,
    )

    labels = list(_release_challenges(np.random.default_rng(301327), False))
    assert all(params not in (NOMINAL, DERATED) for params, _, _ in labels)
    models = [drives(params) for params, _, _ in labels]
    assert max(m.damping for m in models) > 0.02
    assert min(m.mass_scale for m in models) < 0.99
    assert max(m.armature_scale for m in models) > 1.025
    assert drives(NOMINAL).damping == drives(DERATED).damping == 0
    queued = list(_release_challenges(np.random.default_rng(705156), True))
    assert all(0 <= delay <= 10 for _, delay, _ in queued)
    assert {p for p, delay, _ in queued if delay == 10} >= {NOMINAL, DERATED}
