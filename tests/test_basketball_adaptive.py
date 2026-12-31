"""Causality, contact, differentiation and deployment of the encoder shot."""

import os
from importlib.util import find_spec

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


@pytest.fixture(scope="module")
def model():
    from embodiedforge.basketball.scene import build_scene

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires a local G1 asset")
    return build_scene(form="adaptive")


def test_sensor_clock_and_window_rounding():
    from embodiedforge.basketball import grip_history as grip

    joints = np.zeros((2, 239, 29))
    # Only these 208 x 15 samples should affect the actor, including both
    # boundaries. Tick 0 is absent in the training rollout.
    joints[:, :5] = np.nan
    joints[:, 213:] = np.nan
    joints[:, :, :14] = np.nan
    joints[:, 5, 14] = 16 * 1.49e-6
    joints[1, 20, 14] = 16 * 0.02e-6
    joints[:, 21, 17] = 0.16
    joints[:, 212, -1] = -16 * 0.001
    actual = grip.measure(joints, first_step=0)
    assert actual.shape == (2, 195)
    expected = np.zeros_like(actual)
    expected[:, 0] = [1e-6, 2e-6]
    expected[:, 18] = 0.01
    expected[:, -1] = -0.001
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-16)
    for noise in (0, 0.0004):
        np.testing.assert_array_equal(
            grip.measure(joints[:, 1:], first_step=1, sigma=noise, seed=75),
            grip.measure(joints, first_step=0, sigma=noise, seed=75),
        )
    with pytest.raises(ValueError, match="Incomplete"):
        grip.measure(joints[:, :212], first_step=0)
    with pytest.raises(ValueError, match="G1 encoders"):
        grip.measure(joints[:, 6:], first_step=6)


def test_observation_and_application_are_distinct(model):
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.grip_history import measure
    from embodiedforge.basketball.motion import STEPS, contract, reference

    meta = contract(model)
    assert meta["observation_steps"] == [5, 212]
    assert meta["encoder_history"]["window_ends"] == list(range(20, 213, 16))
    assert (meta["decision_step"], meta["window_steps"]) == (220, 84)
    assert meta["encoder_history"]["mean_resolution_rad"] == 1e-6
    _, base = reference(model)
    modified = base.copy()
    modified[220:304, 23] += 0.001
    target = [2.58, 0.013]
    calls = []

    def policy(obs):
        calls.append((tick, obs.copy()))
        return modified[220:304]

    actor = ShotController(model, target, policy)
    assert actor.encoder_only
    with pytest.raises(ValueError, match="only joint"):
        actor.step(0, [0.13, 0.47])
    data = np.random.default_rng(8642).normal(size=(STEPS, 29))
    for tick in range(STEPS):
        if tick == 5:
            with pytest.raises(ValueError, match="finite"):
                actor.step(tick)
            with pytest.raises(ValueError, match="finite"):
                actor.step(tick, joints=np.full(29, np.nan))
        obs = data[tick] if 5 <= tick <= 212 else None
        np.testing.assert_array_equal(actor.step(tick, joints=obs), modified[tick])
    assert actor.finished
    assert len(calls) == 1 and calls[0][0] == 212
    np.testing.assert_array_equal(
        calls[0][1], np.r_[target, measure(data, first_step=0)]
    )
    with pytest.raises(ValueError, match="integrated"):
        ShotController(model, target, policy, encoders=object())


def test_readout_checks_new_targets_before_queue_write(model, monkeypatch):
    from embodiedforge.basketball import control, grip_history
    from embodiedforge.basketball.motion import reference

    _, base = reference(model)
    actions = base[220:304].copy()
    actor = control.ShotController(model, [2.5, 0.0], lambda _: actions)
    monkeypatch.setattr(control, "shot_form", lambda _: pytest.fail("Late shape scan"))
    for tick in range(grip_history.READOUT):
        actor.step(tick, joints=base[tick])
    tick = grip_history.READOUT
    for value, message in [(np.inf, "invalid"), (100.0, "joint range")]:
        actions[-1, -1] = value
        with pytest.raises(ValueError, match=message):
            actor.step(tick, joints=base[tick])
        np.testing.assert_array_equal(actor._commands, base)
    actions[:] = base[220:304]
    np.testing.assert_array_equal(actor.step(tick, joints=base[tick]), base[tick])


@pytest.mark.parametrize(
    ("mass", "friction"), [(0.605, 0.75), (0.63, 0.78), (0.58, 1.1)]
)
def test_three_finger_hold_and_continuous_support(model, mass, friction):
    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import build_scene

    world = build_scene(form="adaptive", mass=mass, friction=friction)
    assert world.neq == 0
    shot = replay(world, Spot("center", 2.6, 0))
    loads = shot.hand_region_loads_n
    np.testing.assert_array_equal(loads[0] >= 0.1, [[True] * 3 + [False] * 3] * 2)
    np.testing.assert_allclose(loads.sum(2), shot.hand_loads_n, atol=1e-10)
    assert np.all(shot.hand_loads_n[:220] > 0)
    assert not shot.hand_loads_n[280:].any()
    for side in ("left", "right"):
        hand = shot.metrics["hands"][side]
        assert hand["contact_breaks"] == hand["guard_contact_steps"] == 0
        assert hand["backside_steps"] == 0
    assert shot.metrics["motion_valid"]


def test_loaded_history_matches_delayed_stream(model):
    from embodiedforge.basketball.control import ShotController
    from embodiedforge.basketball.motion import SPOTS, STEPS, reference
    from embodiedforge.basketball.replay import replay

    spot = SPOTS[3]
    records = []
    _, base = reference(model)

    def policy(obs):
        records.append(obs.copy())
        actions = base[220:304].copy()
        actions[:, 17] += 0.002 * np.tanh(obs[-1])
        return actions

    offset = (0.003, -0.001, 0.002)
    delayed = replay(model, spot, policy, delay=10, offset=offset)
    controller = ShotController(model, spot.target, policy)
    issued = np.stack(
        [controller.step(t, joints=delayed.states[t, 7:36]) for t in range(STEPS)]
    )
    assert len(records) == 2
    np.testing.assert_array_equal(*records)
    np.testing.assert_array_equal(
        issued[np.maximum(0, np.arange(STEPS) - 10)], delayed.commands
    )
    checked = replay(model, spot, applied_controls=delayed.commands, offset=offset)
    np.testing.assert_allclose(checked.states, delayed.states, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="joint measurements"):
        replay(model, spot, policy, camera_sigma=0.001)


def test_encoder_gradient_and_checkpoint_compatibility(model, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy
    from embodiedforge.runtime.artifacts import write_json

    policy = make_policy(model)
    with torch.no_grad():
        policy.direction[0, 3] = 0.04
        policy.projection[-1, 0] = 20
        policy.feedback[9, 0] = 0.01
    obs = torch.cat((policy.base.new_tensor([[2.7, 0.02]]), policy.center), dim=1)
    obs.requires_grad_(True)
    output = policy(obs)
    assert output.shape == (1, 84, 29)
    torch.testing.assert_close(output[0, :, :12], policy.base[:, :12], rtol=0, atol=0)
    (grad,) = torch.autograd.grad(output.sum(), obs)
    assert torch.isfinite(grad).all() and grad[0, -1].abs() > 1e-4
    dx = torch.zeros_like(obs)
    dx[0, -1] = 1e-5
    finite = (policy(obs + dx) - policy(obs - dx)).sum() / 2e-5
    torch.testing.assert_close(grad[0, -1], finite, rtol=1e-6, atol=1e-9)
    path = tmp_path / "checkpoint.json"
    record = checkpoint(policy, model)
    write_json(path, record)
    copy = read_policy(model, path)
    torch.testing.assert_close(copy(obs), output, rtol=0, atol=0)
    record["contract"]["encoder_history"]["window_ends"][-1] += 1
    write_json(tmp_path / "changed.json", record)
    with pytest.raises(ValueError, match="Incompatible"):
        read_policy(model, tmp_path / "changed.json")


@pytest.mark.parametrize("damping", [0.0, 0.024])
def test_contact_feedback_jacobian_matches_perturbed_launch(model, damping):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adaptive_fit import _errors, _linearize
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.policy import make_policy, prefix
    from embodiedforge.basketball.scene import ArmDynamics, build_scene

    actor = make_policy(model)
    if damping:
        model = build_scene(
            form="adaptive",
            dynamics=ArmDynamics(
                kp_scale=1.023,
                kv_scale=0.974,
                armature_scale=1.02,
                mass_scale=0.99,
                damping=damping,
            ),
        )
    sim = LaunchAdjoint(model)
    with torch.no_grad():
        actor.direction[0, 4] = 0.025
        actor.direction[6, 8] = -0.03
    start, obs = prefix(model, np.array([[0, 0, 0], [0.0005, 0, -0.0002]]))
    target = torch.tensor([[2.60, 0.0], [2.63, -0.01]], dtype=torch.float64)
    x = actor.features(target, obs).detach()
    fixed = torch.full_like(target, 0.001 if damping else 0)
    batches = [(sim, start, target, x, fixed)]
    jac, err = _linearize(actor, batches)
    torch.testing.assert_close(
        err, _errors(actor, batches, actor.feedback), rtol=0, atol=1e-10
    )
    # A two-axis readout increment also checks the flattening order.
    direction = torch.zeros_like(actor.feedback)
    direction[0, 0] = 0.62
    direction[0, 1] = -0.73
    direction[1, 0] = 0.22
    step = 1e-5
    plus = _errors(actor, batches, actor.feedback + step * direction)
    minus = _errors(actor, batches, actor.feedback - step * direction)
    finite = ((plus - minus) / (2 * step)).reshape(-1)
    assert torch.linalg.vector_norm(finite) > 1e-4
    torch.testing.assert_close(jac @ direction.flatten(), finite, rtol=1e-3, atol=1e-5)


def test_deployed_grip_needs_only_encoders(model, tmp_path):
    torch = pytest.importorskip("torch")
    for tool in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(tool)
    from embodiedforge.basketball.deploy import Deployment, export
    from embodiedforge.basketball.policy import checkpoint, make_policy
    from embodiedforge.runtime.artifacts import write_json

    actor = make_policy(model)
    with torch.no_grad():
        actor.direction[0, 2] = 0.04
        actor.projection[1, 0] = 100
        actor.feedback[9, 0] = 0.04
    path = tmp_path / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    output = tmp_path / "deploy"
    export(path, output)
    onnx = Deployment(output)
    assert onnx.controller([2.6, 0]).encoder_only
    bad = np.r_[2.6, 0, 0.1, 0.2]
    with pytest.raises(ValueError, match="197"):
        onnx(bad)
    obs = np.r_[2.6, 0, actor.center[0].numpy()]
    shifted = obs.copy()
    shifted[3] += 0.005
    assert np.max(np.abs(onnx(obs) - onnx(shifted))) > 1e-6
    for sample in (obs, shifted):
        np.testing.assert_allclose(onnx(sample), actor.act(sample), rtol=0, atol=2e-5)
