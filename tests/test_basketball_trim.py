"""Causal off-axis release, motor forecast and support calibration."""

from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")

from embodiedforge.basketball import trim
from embodiedforge.basketball.recovery import FOLLOW, START, Recovery
from embodiedforge.basketball.steering import (
    END,
    LOAD_INPUT,
    TRACK_WIDTHS,
    Steering,
    SteeringState,
    contract,
)


def calibrated():
    history = np.zeros((1, LOAD_INPUT))
    plan = np.zeros((1, START, 29))
    x = np.zeros((1, trim.SIZE))
    bridge = np.zeros((1 + trim.handoff_inputs(history, plan).shape[1], 14))
    forecast = np.zeros((1 + trim.features(x).shape[1], 2))
    count = trim.factors(x, x[:, :2]).shape[1]
    directions = np.zeros((count, END - trim.APPLY, 29))
    loads = np.zeros((1 + trim.load_inputs(x, plan).shape[1], trim.HORIZON * 15))
    support = np.zeros((START - FOLLOW, 29))
    bridge[0, [0, 13]] = (1, -1)
    forecast[0] = (-1, 1)
    directions[0, :2, 25] = 1
    loads[0, -1] = -1
    support[1, 4] = 0.01
    return trim.Trim(bridge, forecast, directions, loads, np.full(15, 0.2), support)


def test_trim_contract_and_binding():
    actor = calibrated()
    packed = actor.payload("guard-a")
    loaded = trim.Trim.load(packed, "guard-a")
    for field in fields(actor):
        array = getattr(loaded, field.name)
        assert not array.flags.writeable
        np.testing.assert_array_equal(array, getattr(actor, field.name))
    with pytest.raises(ValueError, match="original plan guard"):
        trim.Trim.load(packed, "guard-b")
    with pytest.raises(ValueError, match="plan guard"):
        contract(trimmed=True)
    spec = contract(
        final=True,
        tracking=True,
        guarded=True,
        adaptive_inputs=True,
        wide_aim=True,
        guarded_plan=True,
        trimmed=True,
    )
    assert spec["kind"] == "g1-overhead-steering-v7"
    assert spec["trim"]["observed_through"] == 178
    assert spec["trim"]["controls"] == [179, END]


@pytest.mark.parametrize(
    "name,index,value",
    [
        ("directions", (0, 1, 26), 1e-3),
        ("directions", (1, 4, 0), 1e-3),
        ("directions", (1, -1, 27), 1e-3),
        ("support", (2, 28), 1e-3),
        ("support", (0, 0), 1e-3),
        ("support", (-1, 0), 1e-3),
        ("loads", (0, 0), np.nan),
        ("scale", 0, 0),
        ("bridge", (0, 0), np.inf),
    ],
)
def test_trim_rejects_invalid_interventions(name, index, value):
    actor = calibrated()
    changed = getattr(actor, name).copy()
    changed[index] = value
    with pytest.raises(ValueError, match="trim"):
        replace(actor, **{name: changed})


def test_two_command_handoff_does_not_read_the_later_plan():
    actor = calibrated()
    commands = np.full((950, 29), np.nan)
    commands[134:168, 14:] = 0
    delta = trim.handoff(np.zeros(LOAD_INPUT), commands, actor.bridge, actor.scale[-7:])
    assert delta.shape == (END - 166, 29) and np.isfinite(delta).all()
    assert delta[0, 22] < 0 < delta[1, 28]
    np.testing.assert_array_equal(delta[:, :22], 0)
    np.testing.assert_array_equal(delta[9:], 0)


def test_trim_preserves_central_throw_and_uses_frozen_history():
    actor = calibrated()
    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    guard = SimpleNamespace()
    state = SteeringState(Steering(None, None, guard=guard, trim=actor))
    state.angles.fill(np.nan)
    plan = np.zeros((950, 29))
    assert state.last_update == 179
    state.update(model, plan, state.last_update)
    assert not plan.any() and state.support is None
    state.off_axis = SimpleNamespace()
    state.tracked = np.zeros(TRACK_WIDTHS[-1])
    state.request = np.zeros(2)
    state.measured = np.array([3.0, 0.20])
    state.update(model, plan, state.last_update)
    np.testing.assert_array_equal(plan[:179], 0)
    np.testing.assert_array_equal(plan[END:], 0)
    assert plan[179, 25] == pytest.approx(trim.LIMIT[0] * trim.GAIN)
    assert plan[179 + trim.HORIZON - 1, 28] > 0
    assert plan[:, 26].max() == 0
    np.testing.assert_allclose(state.trim_request, [0.083 * 0.95, -0.045 * 0.95])
    recovery = Recovery(None, None, follow=np.zeros_like(actor.support))
    before = plan.copy()
    recovery.apply_follow(model, plan, support=state.support)
    np.testing.assert_array_equal(plan[:FOLLOW], before[:FOLLOW])
    np.testing.assert_array_equal(
        plan[FOLLOW:START] - before[FOLLOW:START], actor.support
    )
    np.testing.assert_array_equal(recovery.follow, 0)
