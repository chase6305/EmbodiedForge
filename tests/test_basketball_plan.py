"""Causality, calibration and version binding of off-axis effort feedback."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")

from embodiedforge.basketball import plan_guard
from embodiedforge.basketball.plan_guard import SCHEDULE, PlanGuard
from embodiedforge.basketball.steering import (
    END,
    LOAD_INPUT,
    Steering,
    SteeringState,
    contract,
)


def calibrated(peak):
    weights = []
    for _, start, stop in SCHEDULE:
        features = plan_guard.features(
            np.zeros((1, LOAD_INPUT)),
            np.zeros((1, END - plan_guard.FIRST, 29)),
            start,
            stop,
        )
        matrix = np.zeros((features.shape[1] + 1, (stop - start) * 7))
        matrix[0, 5] = peak
        matrix[0, 6] = -peak
        weights.append(matrix)
    return PlanGuard(tuple(weights), np.full(7, 0.2))


def test_plan_forecast_binding_and_version():
    actor = calibrated(1.0)
    packed = actor.payload("bearing-a")
    result = PlanGuard.load(packed, "bearing-a")
    assert not result.scale.flags.writeable
    for x, y in zip(result.weights, actor.weights, strict=True):
        assert not x.flags.writeable
        np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="original bearing"):
        PlanGuard.load(packed, "bearing-b")
    with pytest.raises(ValueError, match="shape"):
        PlanGuard((actor.weights[0][1:], *actor.weights[1:]), actor.scale)
    with pytest.raises(ValueError, match="calibration"):
        PlanGuard(actor.weights, np.full(7, np.nan))
    with pytest.raises(ValueError, match="off-axis"):
        contract(guarded_plan=True)
    spec = contract(
        final=True,
        tracking=True,
        guarded=True,
        adaptive_inputs=True,
        wide_aim=True,
        guarded_plan=True,
    )
    assert spec["kind"] == "g1-overhead-steering-v6"
    assert spec["plan_guard"] == plan_guard.contract()


@pytest.mark.parametrize("index", range(len(SCHEDULE)))
def test_plan_windows_and_sign(index):
    tick, start, stop = SCHEDULE[index]
    guard = calibrated(1.0)
    history = np.zeros(LOAD_INPUT)
    commands = np.zeros((950, 29))
    commands[stop:] = np.nan
    commands[: plan_guard.FIRST] = np.nan
    # A later plan window cannot affect the current forecast.
    assert calibrated(plan_guard.LOW).correction(index, history, commands) is None
    delta = guard.correction(index, history, commands)
    assert np.isfinite(delta).all() and delta.shape == (END - start, 29)
    np.testing.assert_array_equal(delta[:, :27], 0)
    expected = (1 - plan_guard.BOUND) * 0.2
    np.testing.assert_allclose(delta[0, 27:], [-expected, expected])
    np.testing.assert_array_equal(delta[len(plan_guard.TAIL) :], 0)
    assert tick < start < stop <= END


def test_plan_forecast_never_reads_future_encoders_and_preserves_central_policy():
    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    steering = Steering(load=None, aim=None, guard=calibrated(1.0))
    state = SteeringState(steering)
    state.angles.fill(np.nan)
    state.previous = np.zeros(LOAD_INPUT)
    plan = np.zeros((950, 29))
    # Tick 167 has no other active graph in this minimal controller.
    state.update(model, plan, 167)
    assert not plan.any()
    state.off_axis = SimpleNamespace()
    plan[168, 27] = -0.99
    state.update(model, plan, 167)
    assert not plan[:168].any()
    assert -1 <= plan[168, 27] < -0.99
    assert state.metrics()["max_plan_correction_rad"] == pytest.approx(0.01)
    assert state.scale == pytest.approx(0.4)


def test_streaming_fit_matches_centered_ridge():
    pytest.importorskip("torch")
    from embodiedforge.basketball.plan_training import _Fit

    rng = np.random.default_rng(212)
    x = rng.normal(size=(128, 15)) + np.arange(15)
    x[:, 0] = 7
    labels = rng.normal(size=(128, 6))
    fit = _Fit()
    for rows in np.array_split(np.arange(len(x)), 7):
        fit.add(x[rows], labels[rows])
    weights = fit.solve()
    centered = x - x.mean(0)
    penalty = 1e-5 * (x.std(0) + 0.002) ** 2
    expected = np.linalg.solve(
        centered.T @ centered / len(x) + np.diag(penalty),
        centered.T @ (labels - labels.mean(0)) / len(x),
    )
    np.testing.assert_allclose(weights[1:], expected, atol=1e-11)
    np.testing.assert_allclose(
        x.mean(0) @ expected + weights[0], labels.mean(0), atol=1e-11
    )
