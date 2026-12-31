"""Long-range steering works from the hold, tracking history and queued targets."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")

from embodiedforge.basketball import range_guard as reach
from embodiedforge.basketball import trim
from embodiedforge.basketball.bearing import LENGTH
from embodiedforge.basketball.grip import CENTER
from embodiedforge.basketball.sensing import Selection
from embodiedforge.basketball.steering import (
    END,
    TRACK_WIDTHS,
    Steering,
    SteeringState,
    contract,
)


def calibration():
    width = reach.features(np.zeros((1, reach.SIZE))).shape[1]
    forecast = np.zeros((width + 1, 3))
    forecast[0] = (0.0, -0.09, -0.14)
    pulse = np.zeros((END - reach.START, 29))
    pulse[5, 23] = 0.1
    return reach.RangeGuard(forecast, pulse)


def test_range_contract_and_parent():
    policy = calibration()
    payload = policy.payload("trim")
    loaded = reach.RangeGuard.load(payload, "trim")
    for field in ("pulse", "forecast"):
        array = getattr(loaded, field)
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, getattr(policy, field))
    with pytest.raises(ValueError, match="original trim"):
        reach.RangeGuard.load(payload, "unrelated")
    with pytest.raises(ValueError, match="requires off-axis trim"):
        contract(range_feedback=True)
    spec = contract(
        final=True,
        tracking=True,
        guarded=True,
        adaptive_inputs=True,
        wide_aim=True,
        guarded_plan=True,
        trimmed=True,
        range_feedback=True,
    )
    assert spec["kind"] == "g1-overhead-steering-v8"
    assert spec["range_guard"]["observed_through"] == 166
    assert spec["range_guard"]["arm_window"] == [168, END]
    assert spec["range_guard"]["independent_roll_from"] == trim.APPLY


@pytest.mark.parametrize(
    "name,pos,value",
    [
        ("pulse", (1, trim.ROLL), 1e-6),
        ("pulse", (2, 5), 1e-6),
        ("pulse", (-1, 25), 1e-6),
        ("pulse", (0, 24), np.nan),
        ("forecast", (0, 0), np.inf),
    ],
)
def test_range_rejects_invalid_calibration(name, pos, value):
    policy = calibration()
    changed = getattr(policy, name).copy()
    changed[pos] = value
    with pytest.raises(ValueError, match="long-range"):
        replace(policy, **{name: changed})


def test_hold_uses_only_noisy_joints_or_rejected_camera():
    observed = np.array(CENTER)
    state = SteeringState(Steering(None, None, reach=calibration()))
    state.measured = np.array([3.13, -0.26])
    pure = Selection(0.8, None, 0, False, None, True)
    camera = replace(pure, count=9, residual_mm=1.1)
    for state.selection in (
        None,
        camera,
        replace(pure, off_axis=False),
        replace(pure, joint_mrad=0.1),
    ):
        assert state.adjust_hold(observed) is observed
        assert not state.independent_roll
    for state.selection in (pure, replace(camera, rejected=True)):
        delta = state.adjust_hold(observed) - observed
        np.testing.assert_allclose(delta, [-reach.BIAS, 0])
        assert state.independent_roll
        assert state.metrics()["hold_offset_m"] == pytest.approx(-reach.BIAS)
    np.testing.assert_array_equal(observed, CENTER)
    for target in ([3.1, 0.25], [2.35, -0.21], [3.1, -0.1]):
        assert reach.hold(target, observed) is observed
    assert 0 < observed[0] - reach.hold([2.9, -0.18], observed)[0] < reach.BIAS


def test_separate_roll_does_not_disable_other_joint_limits():
    state = SteeringState(Steering(None, None, reach=calibration()))
    state.independent_roll = True
    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    plan = np.zeros((END, 29))
    plan[:, trim.ROLL] = -1
    delta = np.zeros((END - trim.APPLY, 29))
    delta[:, trim.ROLL] = -0.1
    delta[:, 24] = 0.7
    assert state._apply(model, plan, trim.APPLY - 1, np.vstack([delta, delta[0]])) == 0
    assert state._apply(model, plan, trim.APPLY, delta) == 1
    np.testing.assert_array_equal(plan[: trim.APPLY, 24], 0)
    np.testing.assert_array_equal(delta[:, trim.ROLL], -0.1)
    np.testing.assert_allclose(plan[trim.APPLY :, 24], 0.7)
    assert 0 < state._apply(model, plan, trim.APPLY, delta) < 0.5
    np.testing.assert_array_equal(plan[:, trim.ROLL], -1)
    assert plan.max() <= 1
    delta[0, trim.ROLL] = np.inf
    with pytest.raises(ValueError, match="wrist roll"):
        state._apply(model, plan, trim.APPLY, delta)


def test_range_arm_uses_frozen_request_and_reads_only_the_plan():
    policy = calibration()
    state = SteeringState(Steering(None, None, reach=policy))
    state.angles.fill(np.nan)
    state.measured = np.array([3.11, 0.256])
    state.off_axis = SimpleNamespace(commands=np.zeros((LENGTH, 29)))
    state.request = np.array([0.05, 0.07])
    state.tracked = np.zeros(TRACK_WIDTHS[2])
    plan = np.full((END, 29), np.nan)
    plan[148:190, 22:] = 0
    assert policy.correction(state, plan) is None
    state.tracked[[314, 388]] = [0.118, 0.083]
    x = reach.readings(state, plan)[None]
    assert x.shape == (1, reach.SIZE)
    np.testing.assert_array_equal(x[0, reach.TARGET : reach.SCALES], state.measured)
    assert reach.selected(x)[0] and reach.confidence(x)[0] == 1
    change = policy.correction(state, plan)
    np.testing.assert_allclose(change, policy.pulse * 1.23)
    assert 1 < policy.lateral_gain(state.request) <= 2.5
    state.request[1] = -0.01
    assert policy.correction(state, plan) is None
    assert policy.lateral_gain(state.request) == 1
    state.request[1] = 0.07
    state.measured[1] *= -1
    assert policy.correction(state, plan) is None
    state.bearing_scale = 0.65
    assert reach.selected(reach.readings(state, plan)[None])[0]
