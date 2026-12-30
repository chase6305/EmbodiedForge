"""Splitting the final ONNX graph must preserve causality and applied commands."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")

from embodiedforge.basketball import split_feedback as split
from embodiedforge.basketball.steering import (
    END,
    GUARDED,
    TRACK_WIDTHS,
    Adjustment,
    SplitAdjustment,
    Steering,
    SteeringState,
)

FIRST = GUARDED.steps[-1]
LAST = GUARDED.ticks[-1]
MODEL = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))


def _graph():
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h, t = onnx.helper, onnx.TensorProto
    shape = [1, END - FIRST, 29]
    mask = np.zeros(shape)
    mask[0, 0, 23] = 1
    graph = h.make_graph(
        [
            h.make_node("Gather", ["history", "both"], ["request"], axis=1),
            h.make_node("Gather", ["history", "first"], ["x"], axis=1),
            h.make_node("Mul", ["x", "mask"], ["lead"]),
            h.make_node("Gather", ["request", "second"], ["y"], axis=1),
            h.make_node("Mul", ["y", "mask"], ["effort"]),
            h.make_node("Add", ["lead", "effort"], ["joint_delta"]),
        ],
        "guard",
        [h.make_tensor_value_info("history", t.DOUBLE, [1, TRACK_WIDTHS[-1]])],
        [
            h.make_tensor_value_info("joint_delta", t.DOUBLE, shape),
            h.make_tensor_value_info("request", t.DOUBLE, [1, 2]),
        ],
        initializer=[
            h.make_tensor("both", t.INT64, [2], [0, 1]),
            h.make_tensor("first", t.INT64, [1], [0]),
            h.make_tensor("second", t.INT64, [1], [1]),
            onnx.numpy_helper.from_array(mask, "mask"),
        ],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)
    return onnx.shape_inference.infer_shapes(model).SerializeToString()


def test_split_export_matches_and_binds_both_parts(tmp_path):
    source = _graph()
    graphs = {split.SOURCE: source, "trim.npz": b""}
    spec = split.publish(tmp_path, graphs)
    assert (spec["observed_through"], spec["apply_from"]) == (178, 179)
    actor = split.load(tmp_path, graphs, spec)
    full = Adjustment(source, GUARDED.stages[-1])
    for history in np.random.default_rng(532).normal(size=(7, TRACK_WIDTHS[-1])):
        for a, b in zip(actor(history), full(history), strict=True):
            np.testing.assert_array_equal(a, b)
    for key in ("aim_sha256", "effort_sha256", "source_sha256", "apply_from"):
        with pytest.raises(ValueError, match="Incompatible split"):
            split.load(tmp_path, graphs, {**spec, key: None})
    with pytest.raises(ValueError, match="guarded final trim"):
        split.publish(tmp_path, {split.SOURCE: source})


def _state(graph, value):
    policy = Steering(
        None,
        None,
        tracking=(None, None, None, graph),
        effort=SimpleNamespace(),
        trim=SimpleNamespace(),
        guard=SimpleNamespace(),
    )
    state = SteeringState(policy)
    state.angles.fill(0)
    state.noisy = True
    state.tracked = np.zeros(TRACK_WIDTHS[-2])
    state.tracked[:2] = [value, 0.125]
    state.previous = np.zeros(237)
    state.request = np.zeros(2)
    return state, np.zeros((950, 29))


def test_interleaved_shots_keep_frozen_input_and_apply_by_deadline(tmp_path):
    graphs = {split.SOURCE: _graph(), "trim.npz": b""}
    shared = split.load(tmp_path, graphs, split.publish(tmp_path, graphs))
    first, second = _state(shared, 0.25), _state(shared, -0.50)
    for state, commands in (first, second):
        state.update(MODEL, commands, LAST)
        assert not commands.any() and state.pending is not None
        state.angles.fill(np.nan)
    for (state, commands), expected in ((first, 0.375), (second, -0.375)):
        state.update(MODEL, commands, FIRST)
        assert state.pending is None
        assert commands[FIRST, 23] == expected
        assert np.count_nonzero(commands) == 1
        assert state.request[0] == expected - 0.125


class _Split(SplitAdjustment):
    def __init__(self):
        pass

    def begin(self, history):
        return np.zeros((END - FIRST, 29)), history[:2].copy()

    def finish(self, history, proposal, request):
        proposal[0, 23] = request[0]
        return proposal, request


def test_plan_forecast_precedes_trim_and_sees_finished_proposal():
    state, commands = _state(_Split(), 0.3)
    state.off_axis = SimpleNamespace(compensate=lambda recent, previous, scale: recent)
    order = []

    def predict(index, previous, plan):
        assert index == 2 and plan[FIRST, 23] == 0.3
        order.append("forecast")
        delta = np.zeros((END - FIRST, 29))
        delta[0, 23] = -0.1
        return delta

    state.policy.guard.correction = predict

    def trim(model, plan):
        assert plan[FIRST, 23] == pytest.approx(0.2)
        order.append("trim")

    state._trim = trim
    state.update(MODEL, commands, LAST)
    assert not order
    state.update(MODEL, commands, FIRST)
    assert order == ["forecast", "trim"]
    assert not commands[:FIRST].any()


def test_pending_result_cannot_be_applied_to_a_later_tick():
    state, commands = _state(_Split(), 0.2)
    state.update(MODEL, commands, LAST)
    with pytest.raises(RuntimeError, match="deadline"):
        state.update(MODEL, commands, FIRST + 1)
    assert not commands.any()
