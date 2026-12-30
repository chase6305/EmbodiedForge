"""Causality, scheduling and deployment checks for high-noise aim."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from embodiedforge.basketball import jitter, range_guard, spin, wrist
from embodiedforge.basketball.steering import END, Steering, SteeringState


def test_reach_recipe_preserves_prior_stages_and_uses_the_calibrated_policy(
    monkeypatch, tmp_path
):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(repo / "examples"))
    import train_g1_arc as train

    args = (Path("previous"), Path("run"), "mjbatch", 2)
    prior = list(train.recipe(*args, spin=True, near=True))
    full = list(train.recipe(*args, reach=True))
    assert full[: len(prior)] == prior
    new = dict(full[len(prior) :])
    assert len(new) == 6
    forecast = new["forecast"]
    assert Path("run/deploy-final") in forecast
    script = "calibrate_g1_reach.py"
    assert Path(train._command(forecast)[1]) == repo / "benchmarks" / script
    monkeypatch.setattr(train, "__file__", str(tmp_path / "train_g1_arc.py"))
    offline = tmp_path / "evidence" / script
    offline.parent.mkdir()
    offline.touch()
    assert Path(train._command(forecast)[1]) == offline
    export = new["deploy-guarded"]
    for key, stage in (("spin", "spin"), ("wrist", "hold"), ("jitter", "forecast")):
        assert export[export.index("--" + key) + 1] == Path("run") / stage
    for mode in ("eval", "joints"):
        name = "guarded-" + mode
        assert ("--encoder-only" in new[name]) == (mode == "joints")
        assert Path("run/deploy-guarded") in new["audit-" + name]


def _calibration():
    p = np.zeros((2, jitter.WIDTH + 1, jitter.RANK + 2))
    p[:, 0, 0] = [-0.03, -0.045]
    p[:, 0, 2] = 6.0
    q = np.zeros((2, len(jitter.PRODUCTS[0]), 2))
    q[:, 0, 1] = 0.001
    d = np.zeros((2, 8, 20, 29))
    d[:, 0, 1:-1, 25] = np.sin(np.arange(1, 19) * np.pi / 19)
    return jitter.Jitter(p, q, d)


def _memory(phase=7):
    motion = np.arange(11)[:, None, None] * np.arange(18)[None, :, None] * 0.001
    phases = np.broadcast_to(motion, (11, 18, 15))
    policy = Steering(
        None,
        None,
        effort=object(),
        tracking=(None,) * 4,
        reach=object(),
        joint_filter=SimpleNamespace(
            joints=lambda x: x[:, 14:],
            first=SimpleNamespace(noisy=SimpleNamespace(phases=phases)),
        ),
        jitter=_calibration(),
    )
    state = SteeringState(policy)
    state.noisy = True
    state.selection = SimpleNamespace(
        rejected=False,
        joint_mrad=0.81,
        count=2,
        residual_mm=None,
        metrics=lambda: {},
    )
    state.measured = np.array([3.1, 0.01])
    state.tracked = np.zeros(389)
    state.request = np.array([0.03, -0.02])
    state.adjustments = [[0.1, -0.1]]
    state.angles.fill(np.nan)
    state.angles[:173] = 0.0
    state.angles[:90, 14:] = phases[phase].repeat(5, axis=0)
    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    return state, model, np.zeros((950, 29))


def test_shared_parent_allows_either_schedule_and_binds_hold():
    model = _calibration()
    base = dict(steering="same", wrist=dict(sha256="hold"))
    data = model.payload(base)
    full = dict(base, spin=dict(sha256="s"), jitter=dict(sha256="j"), split_final=True)
    assert spin.parent_id(base) == spin.parent_id(full)
    assert wrist.parent_id(base) == wrist.parent_id(full)
    actual = jitter.Jitter.load(data, full)
    np.testing.assert_array_equal(actual.directions, model.directions)
    assert not actual.directions.flags.writeable
    for key in ("steering", "wrist", "court_sha256"):
        with pytest.raises(ValueError, match="original hold"):
            jitter.Jitter.load(data, {**full, key: "different"})


def _near():
    base = _calibration()
    p = np.zeros((jitter.WIDTH + 1, jitter.NEAR_RANK + 2))
    p[0, :2] = [-0.018, 0.012]
    q = np.zeros((len(jitter.NEAR_PRODUCTS[0]), 2))
    return replace(
        base,
        near_projection=p,
        near_products=q,
        near_directions=base.directions[1].copy() * 0.2,
    )


def test_near_artifact_roundtrip_and_validation():
    model = _near()
    parent = dict(wrist=dict(sha256="same"))
    loaded = jitter.Jitter.load(model.payload(parent), parent)
    assert jitter.contract(loaded.near)["kind"] == "g1-overhead-jitter-v2"
    assert jitter.contract()["kind"] == "g1-overhead-jitter-v1"
    for key in ("near_projection", "near_products", "near_directions"):
        value = getattr(loaded, key)
        assert not value.flags.writeable
        np.testing.assert_array_equal(value, getattr(model, key))
        with pytest.raises(ValueError, match="Incomplete"):
            replace(loaded, **{key: None})
        with pytest.raises(ValueError, match="data"):
            replace(loaded, **{key: value[:-1]})
    d = loaded.near_directions.copy()
    d[2, 3, 26] = 0.1
    with pytest.raises(ValueError, match="support"):
        replace(loaded, near_directions=d)


@pytest.mark.parametrize("phase", [2, 7, 10])
def test_near_grip_uses_only_initial_angles_and_preserves_the_tape(phase):
    state, _, _ = _memory(phase)
    state.selection.off_axis = True
    state.selection.joint_mrad = 0.95
    state.selection.count = 0
    state.off_axis = object()
    state.measured = np.array([2.50, 0.12])
    state.angles[jitter.HOLD :] = np.nan
    reading = np.array(jitter.CENTER) + [0.003, 0.0]
    previous = reading.copy()
    # A version-one controller must continue to use the old wrist prior.
    np.testing.assert_array_equal(state.adjust_hold(reading), previous)
    state.policy = replace(state.policy, jitter=_near())
    adjusted = state.adjust_hold(reading)
    expected = {2: 0, 7: 0.003 * jitter.GRIP_SHRINK, 10: jitter.GRIP_LIMIT}
    np.testing.assert_allclose(adjusted, previous - [expected[phase], 0.0])
    np.testing.assert_array_equal(reading, previous)
    assert state.hold_offset == pytest.approx(-expected[phase])
    state.selection.count = 2
    np.testing.assert_array_equal(state.adjust_hold(reading), previous)
    state.selection.rejected = True
    np.testing.assert_array_equal(state.adjust_hold(reading), adjusted)
    state.measured = np.array([3.10, 0.12])
    np.testing.assert_array_equal(state.adjust_hold(reading), previous)


def test_only_forward_overestimates_get_the_stronger_shrink():
    state, _, _ = _memory(10)
    state.off_axis = object()
    state.measured = np.array([2.45, 0.12])
    state.selection.joint_mrad = 0.94
    for sign in (-1, 1):
        x = np.array(jitter.CENTER) + [0, sign * 0.001]
        delta = jitter.adjust_grip(state, x) - x
        ratio = jitter.GRIP_SHRINK
        if sign == 1:
            ratio += jitter.FORWARD_SHRINK * (1.0 - ratio)
        np.testing.assert_allclose(delta, [-sign * 0.00064 * ratio, 0])
    state.off_axis = None
    np.testing.assert_array_equal(jitter.adjust_grip(state, x), x)


def test_reach_forecast_requires_v2_and_matching_inputs():
    a = np.zeros((jitter.REACH_WIDTH + 1, 2))
    weights = replace(_near(), reach_weights=a)
    parent = dict(wrist=dict(sha256="hold"))
    loaded = jitter.Jitter.load(weights.payload(parent), parent)
    assert loaded.adaptive and not loaded.reach_weights.flags.writeable
    assert jitter.contract(True, True)["kind"] == "g1-overhead-jitter-v3"
    assert "reach_forecast" not in jitter.contract(True)
    with pytest.raises(ValueError, match="near-range"):
        replace(_calibration(), reach_weights=a)
    with pytest.raises(ValueError, match="near-range"):
        jitter.contract(False, True)
    for bad in [a[:2], a + np.nan, a.astype(np.float32)]:
        with pytest.raises(ValueError, match="data"):
            replace(weights, reach_weights=bad)


@pytest.mark.parametrize("phase", [4, 7, 10])
def test_reach_forecast_cannot_read_angles_after_166(phase):
    state, _, _ = _memory(phase)
    x = range_guard.features(np.zeros((1, range_guard.SIZE)))[0]
    obs = jitter.reach_readings(x, state.angles, phase)
    state.angles[166:] = np.nan
    other = jitter.reach_readings(x, state.angles, phase)
    assert obs.shape == (jitter.REACH_WIDTH,) and np.isfinite(obs).all()
    np.testing.assert_array_equal(obs, other)
    np.testing.assert_array_equal(obs[: len(x)], x)


def test_reach_scaling_never_extrapolates_past_the_trained_pulse():
    for forecast in ([0.01, 0.02], [-0.25, 0.40], [-2.0, -2.0], [-0.055, -0.033]):
        assert jitter.reach_scale(np.array(forecast), 0) == 0
        assert 0 <= jitter.reach_scale(np.array(forecast), 1) <= 1
    assert jitter.reach_scale(np.array([-1.0, 0.0]), jitter.REACH_RAMP / 2) == 0.5
    assert jitter.reach_scale(np.array([0.12, -0.04]), 1) == 0


@pytest.mark.parametrize("distance,mix", [(2.5, 1.0), (2.995, 0.5), (3.1, 0.0)])
def test_near_interpolates_complete_pulses_only_off_axis(distance, mix):
    state, _, u = _memory()
    model = _near()
    state.measured = distance * np.array([np.cos(0.06), np.sin(0.06)])
    base = _calibration()
    np.testing.assert_array_equal(
        model.choose(state, u).delta, base.choose(state, u).delta
    )
    state.off_axis = object()
    pulse = model.choose(state, u)
    original = base.choose(state, u)
    near = model.correction(state.measured, np.array([-0.018, 0.012]), 1, near=True)
    assert pulse.near_weight == pytest.approx(mix)
    np.testing.assert_allclose(
        pulse.estimate, (1 - mix) * original.estimate + mix * np.array([-0.018, 0.012])
    )
    np.testing.assert_allclose(pulse.delta, (1 - mix) * original.delta + mix * near)
    assert np.max(np.abs(np.diff(pulse.delta, axis=0))) <= jitter.MAX_STEP + 1e-14
    assert np.max(np.abs(pulse.delta)) <= jitter.MAX_CHANGE + 1e-14


@pytest.mark.parametrize("tick,joint", [(0, 22), (-1, 23), (2, 4), (3, 26)])
def test_invalid_pulse_channels_and_edges(tick, joint):
    policy = _calibration()
    d = policy.directions.copy()
    d[1, 3, tick, joint] = 0.01
    with pytest.raises(ValueError, match="support"):
        replace(policy, directions=d)


def test_shape_type_and_finiteness_checked_before_inference():
    policy = _calibration()
    for value in (
        policy.products[:, :19],
        policy.products.astype(np.float32),
        policy.products + np.nan,
    ):
        with pytest.raises(ValueError, match="compensation data"):
            replace(policy, products=value)


@pytest.mark.parametrize("phase", [0, 3, 4, 10])
def test_only_delayed_observations_and_queued_commands(phase):
    state, _, u = _memory(phase)
    model = state.policy.jitter
    assert jitter.phase_index(state) == phase
    pulse = model.choose(state, u)
    if phase < 4:
        assert pulse is None
        return
    assert pulse.phase == phase
    x = jitter.readings(state, u, phase)
    assert x.shape == (jitter.WIDTH,) and np.isfinite(x).all()
    state.angles[173:] = 42
    u[196:] = 123
    np.testing.assert_array_equal(x, jitter.readings(state, u, phase))
    # Only the nonlinear factors are clipped. 6^2 becomes 4^2.
    np.testing.assert_allclose(pulse.estimate, [-0.03, 0.016])
    state.off_axis = object()
    np.testing.assert_allclose(model.choose(state, u).estimate, [-0.045, 0.016])


@pytest.mark.parametrize(
    "rms,target,noisy",
    [
        (0.12, [2.3, 0], True),
        (1.2, [3.0, 0], True),
        (0.8, [2.4, 0.5], True),
        (0.8, [3.23, 0], True),
        (0.8, [2.5, 0], False),
    ],
)
def test_outside_calibration_does_not_change_the_plan(rms, target, noisy):
    state, model, commands = _memory()
    state.selection.joint_mrad = rms
    state.measured = np.array(target)
    state.noisy = noisy
    state.update(model, commands, 173)
    assert state.pulse is None and not commands.any()


@pytest.mark.parametrize("split", [False, True])
def test_virtual_forecast_preserves_sent_commands_and_merges_the_tail(split):
    state, model, commands = _memory()
    original = commands.copy()
    state.update(model, commands, 173)
    assert state.metrics()["jitter_active"]
    assert not commands[:174].any()
    assert commands[174:179].any() and not commands[179:].any()
    issued = commands[:179].copy()

    # The last graph is frozen at tick 178 under either CPU schedule.
    def last_graph(m, u, tick):
        assert m is model
        np.testing.assert_array_equal(u[:179], original[:179])
        if tick == (179 if split else 178):
            u[179:END, 22] += 0.012
        if tick == 179:
            np.testing.assert_allclose(u[179:END, 22], 0.012)

    state._update = last_graph
    for tick in (178, 179):
        state.update(model, commands, tick)
        np.testing.assert_array_equal(issued, commands[:179])
    np.testing.assert_array_equal(commands[173:193, 25], state.pulse.delta[:, 25])
    np.testing.assert_allclose(commands[179:END, 22], 0.012)
    assert not commands[193:, 25].any()


def test_near_limit_scale_is_propagated_to_late_window():
    state, model, commands = _memory()
    commands[178, 25] = 0.999
    pulse = state.policy.jitter.choose(state, commands)
    pulse.start(model, commands)
    assert 0 < pulse.scale < 1
    before = pulse.scale
    pulse.finish(model, commands)
    assert pulse.scale == before
    assert commands.max() <= 1.0
    np.testing.assert_allclose(commands[179:193], before * pulse.delta[6:])


def test_direction_limits_side_effects_and_backward_request():
    model = _calibration()
    for e in (1.0, -1.0):
        u = model.correction(np.array([2.9, 0.1]), np.array([e, -1.0]), 0)
        assert np.abs(u).max() <= jitter.MAX_CHANGE + 1e-14
        assert np.abs(np.diff(u, axis=0)).max() <= jitter.MAX_STEP + 1e-14
        assert not u[:, :14].any() and not u[:, 26].any()
        if e > 0:
            assert np.abs(u).max() <= 0.021
        assert not u[[0, -1]].any()


def test_camera_fallback_only_reconsiders_noisy_off_axis_roll():
    state, _, _ = _memory()
    state.camera_lost()
    assert not state.independent_roll
    state.off_axis = object()
    state.selection.joint_mrad = 0.35
    state.camera_lost()
    assert not state.independent_roll
    state.selection.joint_mrad = 0.8
    state.camera_lost()
    assert state.independent_roll and state.fallback_roll
    other, _, _ = _memory()
    other.policy = replace(other.policy, jitter=None)
    other.off_axis = object()
    other.camera_lost()
    assert not other.independent_roll
    assert "jitter_active" not in other.metrics()


@pytest.mark.parametrize(
    "target,rms,noisy",
    [
        ([3.25, 0.0], 0.8, True),
        ([3.15, -0.4], 0.8, True),
        ([3.15, 0.1], 1.16, True),
        ([3.15, 0.1], 0.9, False),
    ],
)
def test_reject_roll_outside_jitter_domain(target, rms, noisy):
    state, _, _ = _memory()
    state.off_axis = object()
    state.noisy = noisy
    state.selection.joint_mrad = rms
    state.measured = np.array(target)
    state.camera_lost()
    assert not state.independent_roll and not state.fallback_roll


def test_opposite_reach_requires_sustained_requests_and_short_forecast():
    state, _, commands = _memory()
    state.tracked[[314, 388]] = (0.12, 0.10)
    state.request = np.array([0.12, 0.074])
    state.off_axis = SimpleNamespace(commands=np.zeros((END - 166, 29)))
    state.measured = np.array([3.10, -0.22])
    ncols = range_guard.features(np.zeros((1, range_guard.SIZE))).shape[1]
    forecast = np.zeros((ncols + 1, 3))
    forecast[0] = [-0.07, -0.017, -0.04]
    pulse = np.zeros((END - range_guard.START, 29))
    pulse[3:15, 25] = 0.02
    state.policy = replace(state.policy, reach=range_guard.RangeGuard(forecast, pulse))
    np.testing.assert_allclose(jitter.opposite_reach(state, commands), 0.91 * pulse)
    state.tracked[314] = 0.10
    assert jitter.opposite_reach(state, commands) is None
    state.tracked[314] = 0.12
    state.measured[1] *= -1
    assert jitter.opposite_reach(state, commands) is None
    state.measured[1] *= -1
    state.selection.joint_mrad = 1.25
    assert jitter.opposite_reach(state, commands) is None
    state.selection.joint_mrad = 0.84
    forecast[0] = 0
    assert jitter.opposite_reach(state, commands) is None
