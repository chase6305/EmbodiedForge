"""Off-axis commands, encoder response and calibration provenance."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mujoco", minversion="3.10")

from embodiedforge.basketball import bearing
from embodiedforge.basketball.arm_sensors import KNEES
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.steering import (
    END,
    GUARDED,
    TRACK_WIDTHS,
    Steering,
    SteeringState,
    contract,
)


def _policy():
    directions = np.zeros((bearing.FEATURES, bearing.LENGTH, 29))
    response = np.zeros((bearing.FEATURES, bearing.LAST - bearing.START, 29))
    directions[0, 1:-1, 24] = 0.8
    response[0, :, 24] = np.linspace(0, 0.05, response.shape[1])
    return bearing.Bearing(directions, response)


@pytest.mark.parametrize("sign", [-1, 1])
def test_split_preserves_range_and_never_mutates_the_measured_target(sign):
    policy = _policy()
    centre = Spot("inside", 2.94, 50, sign * bearing.BASE_DEG)
    target = centre.target
    proxy, change = policy.plan(target)
    assert proxy is target and change is None
    spot = Spot("wide", centre.distance, -17, sign * bearing.MAX_DEG)
    target = spot.target
    proxy, command = policy.plan(target)
    np.testing.assert_array_equal(target, spot.target)
    np.testing.assert_allclose(proxy, centre.target, rtol=0, atol=1e-14)
    expected = 0.8 * (target - proxy)[1]
    assert command.commands[1, 24] == pytest.approx(expected)
    assert not command.limited
    other = Spot("beyond", centre.distance, -7, sign * (bearing.MAX_DEG + 3))
    _, limited = policy.plan(other.target)
    assert limited.limited
    np.testing.assert_allclose(limited.commands, command.commands, rtol=0, atol=1e-14)


@pytest.mark.parametrize("lag", [0, 3, 10])
def test_known_motion_is_removed_only_from_the_final_predictor(lag):
    policy = _policy()
    measured = Spot("shot", 3.2, 4, 4).target
    proxy, command = policy.plan(measured)
    model = SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1)))
    events = []
    history = []

    def tracking(i):
        def predict(values):
            assert values.shape == (TRACK_WIDTHS[i],)
            assert np.isfinite(values).all()
            events.append(tick)
            history.append(values.copy())
            return np.zeros((END - GUARDED.steps[i], 29)), np.array([0.01, -0.02])

        return predict

    def early(values):
        events.append(tick)
        np.testing.assert_array_equal(values[:-2], history[0])
        np.testing.assert_array_equal(values[-2:], [0.01, -0.02])
        delta = np.zeros((END - 134, 29))
        delta[3, 20] = -0.025
        return (delta,)

    steering = Steering(
        load=lambda x: (np.zeros((END - 134, 29)), np.zeros(19)),
        aim=None,
        tracking=tuple(tracking(i) for i in range(4)),
        effort=lambda x: (np.zeros((END - 170, 29)),),
        lift_effort=early,
        wide=policy,
    )
    state = SteeringState(steering)
    np.testing.assert_array_equal(proxy, state.target(measured))
    controls = np.zeros((950, 29))
    # A later queued command leaves room for half the new adjustment.
    controls[180, 24] = 1 - command.commands[14, 24] * 0.5
    state.angles.fill(np.nan)
    for tick in range(1, 179):
        q = np.zeros(29)
        q[[3, 9]] = KNEES[lag]
        elapsed = tick - bearing.START - lag
        if elapsed > 0:
            q += command.response[elapsed - 1] * 0.5
        state.angles[tick - 1] = q
        if tick == 90:
            state.observe_hold()
        if tick == 130:
            state.redistribute(model, controls, np.r_[proxy, np.zeros(28)])
        snapshot = controls[: tick + 1].copy()
        state.update(model, controls, tick)
        np.testing.assert_array_equal(controls[: tick + 1], snapshot)
        np.testing.assert_array_equal(state.angles[tick - 1], q)
    assert events == [132, 133, 146, 166, 178]
    assert controls[137, 20] == -0.025
    assert controls[167, 24] == pytest.approx(command.commands[1, 24] / 2)
    assert state.metrics()["bearing_scale"] == pytest.approx(0.5)
    assert state.metrics()["max_lift_effort_correction_rad"] == pytest.approx(0.025)
    assert not controls[END:].any()
    assert state.angles[-1, 24] > 0
    # At 178 both windows should see the nominal upper-arm history.
    row = history[-1][TRACK_WIDTHS[2] :]
    np.testing.assert_allclose(row[:15], 0, atol=1e-11)
    np.testing.assert_allclose(row[21:36], 0, atol=1e-11)


def test_bearing_payload_is_bound_to_the_actual_v4_feedback(tmp_path):
    from embodiedforge.basketball.deploy import _bearing_parent, _sha, _steering_files
    from embodiedforge.basketball.steering import parent_identity

    manifest = {
        "phase": {},
        "policy_sha256": "p",
        "court_sha256": "c",
        "correction": {"sha256": "l", "bias_estimator_sha256": "e"},
        "encoders": {"sha256": "q", "correction_sha256": "j"},
        "recovery": {"sha256": "r"},
    }
    flags = dict(final=True, tracking=True, guarded=True, adaptive_inputs=True)
    spec = dict(
        contract=contract(**flags, wide_aim=True),
        parent=parent_identity(manifest),
        recovery_sha256="r",
    )
    for name in (
        "load",
        "aim",
        "final",
        "grip",
        "effort130",
        "effort166",
        *GUARDED.stages,
    ):
        path = tmp_path / (name + (".npz" if name == "grip" else ".onnx"))
        path.write_bytes(name.encode())
        spec[name + "_sha256"] = _sha(path.read_bytes())
    content = _policy().payload(_bearing_parent(spec))
    (tmp_path / "bearing.npz").write_bytes(content)
    spec["bearing_sha256"] = _sha(content)
    files = _steering_files(tmp_path, spec, manifest)
    assert files["bearing.npz"] == content and "effort130.onnx" in files
    with pytest.raises(ValueError, match="original steering"):
        _steering_files(tmp_path, dict(spec, load_parity={}), manifest)
    with pytest.raises(ValueError, match="calibration"):
        _steering_files(tmp_path, dict(spec, contract=contract(**flags)), manifest)
    with pytest.raises(ValueError, match="adaptive inputs"):
        contract(wide_aim=True)
    (tmp_path / "bearing.npz").write_bytes(content + b"extra")
    with pytest.raises(ValueError, match="bearing calibration"):
        _steering_files(tmp_path, spec, manifest)


def test_bearing_cannot_alter_the_legs_or_the_first_command():
    policy = _policy()
    for index, value in (((0, 4, 5), 1.0), ((0, 0, 19), 0.1), ((1, 4, 15), np.nan)):
        directions = policy.directions.copy()
        directions[index] = value
        with pytest.raises(ValueError, match="bearing"):
            bearing.Bearing(directions, policy.response)
