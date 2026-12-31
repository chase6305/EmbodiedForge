"""Both G1 decisions must be reproducible from only the measured prefix."""

import json
import os
import xml.etree.ElementTree as ET
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

from embodiedforge.basketball import grip_history as grip


@pytest.fixture
def court(tmp_path, monkeypatch, request):
    pytest.importorskip("mujoco", minversion="3.10")
    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires the local G1 XML")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from embodiedforge.basketball.scene import build_scene, scene_xml

    source = tmp_path / "court.xml"
    scene = scene_xml(
        form="adaptive", cradle=True, middle_capsule=getattr(request, "param", False)
    )
    source.write_bytes(ET.tostring(scene))
    return source, build_scene(source, form="adaptive")


def test_early_measurement_uses_no_later_states_even_in_noisy_batches():
    rng = np.random.default_rng(945)
    history = rng.normal(size=(2, 3, grip.READOUT + 1, 29))
    kwargs = dict(sigma=0.0002, seed=3451)
    assert (grip.FIRST, grip.EARLY_READOUT, grip.EARLY_START) == (5, 132, 140)
    assert (grip.EARLY_WIDTH, grip.EARLY_STEPS) == (120, 80)
    early = history[:, :, 1 : grip.EARLY_READOUT + 1]
    expected = grip.measure(history, first_step=0, **kwargs)[..., : grip.EARLY_WIDTH]
    history[..., grip.EARLY_READOUT + 1 :, :] = np.nan
    for x, first_step in ((early, 1), (history, 0)):
        actual = grip.measure(
            x, first_step=first_step, windows=grip.EARLY_WINDOWS, **kwargs
        )
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="Incomplete"):
        grip.measure(early[..., :-1, :], first_step=1, windows=grip.EARLY_WINDOWS)
    with pytest.raises(ValueError, match="Incomplete"):
        grip.measure(early, first_step=1)


@pytest.mark.parametrize("court", [False, True], indirect=True)
def test_fingertip_normal_motion_matches_contacts_and_open_gaps(court):
    import mujoco as mj
    from g1_distal_motion import motion

    from embodiedforge.basketball.hand_geometry import contact_name
    from embodiedforge.basketball.motion import reference

    _, model = court
    initial, commands = reference(model)
    data = mj.MjData(model)
    data.qpos[:] = initial
    rows = [np.r_[data.qpos, data.qvel]]
    for u in commands[:48]:
        data.ctrl[:] = u
        mj.mj_step(model, data)
        rows.append(np.r_[data.qpos, data.qvel])
    states = np.stack(rows)
    gap, speed, force, sampled = motion(model, states, commands[:48])
    assert np.any(sampled) and np.all(sampled[force > 0.1])
    assert np.isfinite(speed).all() and np.all(gap[force > 0.1] < 0)
    # Check the velocity on approach independently, before a contact row exists.
    k = int(np.argmax((~sampled[:, 1, 0]) & (speed[:, 1, 0] < -5)))
    assert not sampled[k, 1, 0] and speed[k, 1, 0] < -5
    values = []
    h = 1e-6
    for dt in (-h, h):
        data.qpos[:] = states[k, : model.nq]
        mj.mj_integratePos(model, data.qpos, states[k, model.nq :], dt)
        mj.mj_fwdPosition(model, data)
        values.append(
            mj.mj_geomDistance(
                model,
                data,
                model.geom("ball").id,
                model.geom(contact_name("right", "middle")).id,
                1.0,
                None,
            )
        )
    assert speed[k, 1, 0] == pytest.approx(
        1000 * (values[1] - values[0]) / (2 * h), abs=1e-5
    )
    states[2, 0] += 0.001
    with pytest.raises(ValueError, match="diverged"):
        motion(model, states, commands[:48])


def test_invalid_early_update_does_not_modify_the_queue(court):
    from embodiedforge.basketball.control import update_pickup
    from embodiedforge.basketball.motion import reference

    _, model = court
    _, commands = reference(model)
    saved = commands.copy()
    for index, value in ((0, 0.001), (13, np.nan), (28, 10.0)):
        delta = np.zeros((grip.EARLY_STEPS, 29))
        delta[-1, index] = value
        with pytest.raises(ValueError):
            update_pickup(
                model, commands, lambda _, d=delta: d, np.zeros(grip.EARLY_WIDTH)
            )
        np.testing.assert_array_equal(commands, saved)


def _actor(model):
    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.policy import make_policy

    actor = make_policy(model)
    actor.reset_feedback(DRIVE_MODES)
    actor.enable_stance_feedback()
    actor.enable_finger_feedback()
    actor.enable_transition()
    actor.enable_residual()
    with pytest.raises(ValueError, match="matched"):
        actor.enable_lift_feedback()
    actor.enable_ball_response()
    actor.enable_lift_feedback()
    actor.requires_grad_(False)
    actor.lift_feedback.projection[0, 0] = 1.3
    actor.lift_feedback.waves[0, :42, 12] = 0.0007
    return actor


def test_wrist_packet_never_uses_later_windows_or_the_target(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.control import pickup_actions, update_pickup
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.basketball.wrist_feedback import LIMIT_RAD

    _, m = court
    policy = _actor(m)
    with pytest.raises(ValueError, match="prepared"):
        policy.enable_wrist_feedback()
    policy.enable_support_feedback(grip.PREPARED_SUPPORT)
    policy.requires_grad_(False)
    original = policy(torch.tensor(np.stack(policy.probes(m))[:2])).detach()
    policy.enable_wrist_feedback()
    policy.requires_grad_(False)
    wrist = grip.WRIST
    assert (wrist.width, wrist.readout, wrist.start, wrist.stop, wrist.steps) == (
        45,
        52,
        60,
        140,
        80,
    )
    assert list(pickup_actions(policy.act)) == [36, 52, 132]
    module = policy.wrist_feedback
    module.wave[:, 0] = 0.003
    module.launch[0] = 0.1
    module.early[0] = -0.12
    module.predictor[-1][0] = 2.0
    inactive = policy(torch.tensor(np.stack(policy.probes(m))[:2]))
    torch.testing.assert_close(original, inactive, atol=0, rtol=0)
    module.predictor[-1][0] = -0.25
    for w, early in ((grip.EARLY_WIDTH, True), (grip.WIDTH, False)):
        x = torch.zeros((2, w), dtype=torch.float64)
        restored = module.restore(x, policy.support_feedback, launch=not early)
        assert (restored[:, : wrist.width] == 0).all()
        torch.testing.assert_close(
            restored[:, wrist.width :],
            torch.full_like(restored[:, wrist.width :], 0.00012 if early else -0.0001),
        )
    _, u = reference(m)
    base = u.copy()
    first = np.zeros(wrist.width)
    update_pickup(m, u, policy.wrist_action, first, window=wrist)
    expected = base.copy()
    expected[60:140, 15] += 0.003
    np.testing.assert_array_equal(u, expected)
    for bad in (first[:-1], first * np.nan):
        with pytest.raises(ValueError, match="finite"):
            policy.wrist_action(bad)
    malformed = np.zeros((80, 29))
    malformed[0, 14] = 0.001
    with pytest.raises(ValueError):
        update_pickup(m, u, lambda x: malformed, first, window=wrist)
    np.testing.assert_array_equal(u, expected)
    record = checkpoint(policy, m)
    target = tmp_path / "wrist.json"
    target.write_text(json.dumps(record))
    stored = read_policy(m, target)
    np.testing.assert_array_equal(
        stored.wrist_action(first), policy.wrist_action(first)
    )
    record["wrist_feedback.wave"][0][0] = LIMIT_RAD + 0.00001
    target.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="wrist clearance pulse"):
        read_policy(m, target)


def test_wrist_aim_uses_only_the_launch_readout_and_keeps_the_inactive_throw(
    court, tmp_path
):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.basketball.wrist_feedback import (
        AIM_LIMIT_CM,
        OFF_MM,
        bounded_aim_cm,
    )

    _, m = court
    actor = _actor(m)
    actor.ball_response.enable_pressure()
    actor.enable_support_feedback(grip.PREPARED_SUPPORT)
    actor.enable_wrist_feedback()
    w = actor.wrist_feedback
    with pytest.raises(ValueError, match="clearance"):
        w.enable_aim(actor)
    actor.ball_response.enable_clearance()
    actor.requires_grad_(False)
    w.wave[15:29, 4] = 0.002
    obs = torch.from_numpy(np.stack(actor.probes(m)[5:9]))
    w.predictor[-1][0, 0] = OFF_MM + 0.1
    ref = actor(obs)
    initial = actor.command_margin(m)
    state = torch.random.get_rng_state()
    w.enable_aim(actor)
    assert torch.equal(state, torch.random.get_rng_state())
    assert torch.equal(actor(obs), ref)
    w.compact[-1].bias.fill_(1.0e5)
    w.full[-1].bias.fill_(1.0e5)
    assert torch.equal(actor(obs), ref)
    w.predictor[-1][0, 0] = -0.15
    aligned = actor.launch_observation(obs)
    raw = obs[:, 2:] - actor.center
    guess = actor.corrected_aim(aligned)
    adjusted = w.adjust_aim(actor, raw, aligned, guess)
    assert (adjusted - guess).norm(dim=1).max() <= 0.78 * AIM_LIMIT_CM * 0.01 + 1.0e-12
    assert (adjusted - guess).abs().max() > 0.001
    # A later encoder affects the launch head but never the sensor used for pickup.
    x = raw.clone()
    x[:, -1] += 0.002
    assert torch.equal(w(raw, actor.support_feedback), w(x, actor.support_feedback))
    assert torch.equal(actor(obs), actor.commands_for_aim(aligned, adjusted))
    assert actor.command_margin(m) == initial
    gain = torch.tensor([[0.0], [0.1], [0.5], [1.0]], dtype=torch.double)
    norm = bounded_aim_cm(torch.full((4, 2), 103.0, dtype=torch.double), gain).norm(
        dim=1
    )
    assert norm[0] == 0 and torch.all(norm.diff() > 0) and norm[-1] < AIM_LIMIT_CM
    path = tmp_path / "wrist-aim.json"
    record = checkpoint(actor, m)
    path.write_text(json.dumps(record))
    again = read_policy(m, path)
    assert torch.equal(again(obs), actor(obs))
    del record["wrist_feedback.full.0.weight"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unexpected adaptive policy fields"):
        read_policy(m, path)


def _hold_actor(model):
    """Create the four-decision controller without relying on trained assets."""
    from embodiedforge.basketball.adaptive import HANDOFF_STEPS

    a = _actor(model)
    a.enable_support_feedback(grip.PREPARED_SUPPORT)
    a.enable_wrist_feedback()
    b = a.ball_response
    b.enable_pressure()
    b.enable_material()
    b.enable_forecast()
    b.enable_pressure_inverse()
    b.enable_clearance()
    a.install_entry_wave(np.zeros((len(a.base), 7)))
    a.install_handoff_wave(np.zeros((HANDOFF_STEPS, 14)))
    a.enable_hold_feedback()
    return a.eval().requires_grad_(False)


def test_hold_feedback_separates_wrist_and_catch_and_keeps_the_queued_prefix(court):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.control import pickup_actions
    from embodiedforge.basketball.hold_feedback import catch_strength

    _, model = court
    policy = _hold_actor(model)
    wrist, catch = policy.wrist_feedback, policy.hold_feedback
    gaps = torch.linspace(-1, 2, 4096, dtype=torch.float64)
    strength = catch_strength(gaps.new_zeros(gaps.shape), gaps)
    assert torch.max(wrist.strength(gaps) * strength) == 0.0
    assert torch.all(strength.diff() >= 0)
    assert list(pickup_actions(policy.act)) == [36, 52, 132]
    assert grip.READOUT == 212 and grip.START == 220
    q = torch.zeros((2, grip.WIDTH), dtype=torch.float64)
    q[1, grip.WRIST.width :] = torch.nan
    wrist.wave[:, 0] = -0.004
    catch.wave[:, 1] = 0.006
    for gap, load, plate, amount in (
        (-0.2, 0.1, 1.0, 0.0),
        (0.8, 0.1, 0.0, 0.0),
        (0.85, 0.2, 0.0, 0.0),
        (1.725, 0.2, 0.0, 0.5),
        (1.725, 0.36, 0.0, 0.25),
        (2.6, 0.36, 0.0, 0.5),
        (2.8, 0.24, 0.0, 1.0),
        (2.8, 0.46, 0.0, 0.0),
    ):
        wrist.predictor[-1][0, 0] = gap
        catch.predictor[-1][0, 0] = load
        x, y = catch.gains(policy, q)
        torch.testing.assert_close(x, torch.full_like(x, plate))
        torch.testing.assert_close(y, torch.full_like(y, amount))
        action = catch.command(policy, q)
        expected = plate * wrist.targets() + amount * catch.targets()
        torch.testing.assert_close(action, expected.expand(2, -1, -1))
        assert torch.count_nonzero(action[:, :, :15]) == 0
        torch.testing.assert_close(
            action, policy.wrist_delta(policy.center[:, :45].expand(2, -1))
        )


def test_hold_corner_estimate_and_centered_aim_use_only_measured_windows(court):
    torch = pytest.importorskip("torch")
    _, model = court
    actor = _hold_actor(model)
    h = actor.hold_feedback
    h.enable_corner()
    h.enable_centered()
    actor.requires_grad_(False)
    h.corner[0] = actor.center.new_tensor([3.0, -2.0, -1.0])
    actor.wrist_feedback.predictor[-1][0, 0] = 3.0
    q = torch.zeros((3, grip.WIDTH), dtype=actor.center.dtype)
    # Dirty the later windows. The earlier gate must see exactly the same inputs.
    q[1, 45:] = torch.nan
    for load in (0.14, 0.53):
        h.predictor[-1][0, 0] = load
        plate, catch = h.gains(actor, q)
        assert not plate.any()
        torch.testing.assert_close(catch, torch.full_like(catch, 0.382))
    actor.wrist_feedback.predictor[-1][0, 0] = -0.09
    plate, catch = h.gains(actor, q)
    assert not catch.any() and torch.all(plate == 1)
    anchor = h.centered
    target = actor.center.new_tensor([[2.0, 0.08], [2.62, -0.087], [3.2, 0.0]])
    raw = torch.zeros_like(q)
    raw[1, :] = anchor.SPREAD_MRAD * 0.0005
    raw[2, :] = anchor.SPREAD_MRAD * 0.0011
    basis = anchor.features(target).reshape(3, anchor.KNOTS, anchor.ORDER)
    torch.testing.assert_close(basis[:, :, 0].sum(1), torch.ones_like(target[:, 0]))
    assert not anchor(raw, target).any()
    anchor.weights[:: anchor.ORDER, 0] = 3.0
    anchor.weights[:: anchor.ORDER, 1] = -80.0
    taper = raw.new_tensor([1.0, 0.75**2, 0.0])
    correction = anchor(raw, target)
    torch.testing.assert_close(correction[:, 0], 0.003 * taper)
    torch.testing.assert_close(correction[:, 1], -0.001 * anchor.LIMIT_MM * taper)
    assert np.isfinite(actor.command_margin(model)["min_margin_rad"])


def test_hold_feedback_alignment_keeps_fractional_launch_corrections(court):
    torch = pytest.importorskip("torch")
    _, model = court
    policy = _hold_actor(model)
    wrist, hold = policy.wrist_feedback, policy.hold_feedback
    raw = torch.zeros_like(policy.center)
    lift = grip.EARLY_WIDTH
    wrist.predictor[-1][0, 0] = 2.8
    hold.predictor[-1][0, 0] = 0.06
    # Pose 132 still uses the ordinary microradian sensor grid.
    hold.early[0, :] = 0.00164
    early = hold.align(policy, raw[:, :lift], launch=False)
    torch.testing.assert_close(early[:, :45], raw[:, :45])
    torch.testing.assert_close(
        early[:, 45:], torch.full_like(early[:, 45:], -2e-6), atol=1e-14, rtol=0
    )
    hold.rise[0, :] = 0.00041
    hold.launch[0, :] = 0.00042
    hold.plate[0, :] = 0.00047
    wrist.launch[0, :] = 0.00028
    for gap, catch, after in [(2.8, 0.42, 0.83), (0.8, 0.0, 0.41), (-0.1, 0.75, 1.16)]:
        wrist.predictor[-1][0, 0] = gap
        got = hold.align(policy, raw, launch=True)
        torch.testing.assert_close(got[:, :45], raw[:, :45])
        for part, amount in ((got[:, 45:lift], catch), (got[:, lift:], after)):
            torch.testing.assert_close(
                part, torch.full_like(part, -amount * 1.0e-6), atol=1.0e-14, rtol=0
            )
    # The continuous part remains differentiable within each branch.
    wrist.predictor[-1][0, 0] = 2.8
    hold.rise.requires_grad_(True)
    val = hold.align(policy, raw, launch=True)
    grad = torch.autograd.grad(val.sum(), hold.rise)[0]
    torch.testing.assert_close(grad[0], torch.full_like(grad[0], -0.001))
    assert grad[1:].abs().max() == 0


def test_hold_feedback_checkpoint_validates_both_pulses_and_the_launch_heads(
    court, tmp_path
):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.hold_feedback import AIM_CM, aim_cm
    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.basketball.wrist_feedback import LIMIT_RAD

    _, m = court
    model = _actor(m)
    model.enable_support_feedback(grip.PREPARED_SUPPORT)
    with pytest.raises(ValueError, match="calibrated handoff"):
        model.enable_hold_feedback()
    actor = _hold_actor(m)
    branch = actor.hold_feedback
    branch.enable_corner()
    branch.enable_centered()
    actor.requires_grad_(False)
    branch.centered.weights[:: branch.centered.ORDER, 0] = 1.5
    branch.corner[0] = actor.center.new_tensor([3.0, -1.92, -1.2])
    actor.wrist_feedback.predictor[-1][0, 0] = 1.55
    branch.predictor[-1][0, 0] = 0.12
    branch.wave[4:15, 6] = 0.003
    branch.early[0, 4] = 0.0054
    branch.launch[0, 31] = 0.0027
    branch.rise[0, 5] = 0.041
    branch.compact[-1].bias[0] = 1.2
    branch.full[-1].bias[1] = -0.92
    observation = torch.cat(
        (torch.tensor([[2.5, 0.03]], dtype=actor.center.dtype), actor.center), 1
    )
    aligned = actor.launch_observation(observation)
    guess = actor.corrected_aim(aligned)
    raw = observation[:, 2:] - actor.center
    common, inverse, history = branch.aim_features(actor, raw, aligned, guess)
    assert common.shape == (1, 13)
    torch.testing.assert_close(
        history[:, :120], (aligned[:, 2:] - actor.center)[:, :120]
    )
    torch.testing.assert_close(history[:, 120:], raw[:, 120:])
    adjusted = branch.adjust_aim(actor, raw, aligned, guess)
    torch.testing.assert_close(
        actor(observation), actor.commands_for_aim(aligned, adjusted)
    )
    short = torch.cat((common, inverse), dim=1)
    assert 0 < aim_cm(branch.compact, short).norm() < AIM_CM
    record = checkpoint(actor, m)
    path = tmp_path / "hold.json"
    path.write_text(json.dumps(record))
    decoded = read_policy(m, path)
    torch.testing.assert_close(decoded(observation), actor(observation), rtol=0, atol=0)
    for name in ("hold_feedback.wave", "wrist_feedback.wave"):
        old = record[name][0][0]
        record[name][0][0] = LIMIT_RAD + 0.00001
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="wrist clearance pulse"):
            read_policy(m, path)
        record[name][0][0] = old
    del record["hold_feedback.full.0.weight"]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unexpected adaptive policy fields"):
        read_policy(m, path)


@pytest.mark.parametrize("hold", [False, True])
def test_wrist_stream_matches_pruned_and_batched_graphs(court, tmp_path, hold):
    for name in ("torch", "onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(name)
    from evaluate_g1_ball_transfer import rollout
    from g1_ball_trials import deployed_lift

    from embodiedforge.basketball.adaptive_fit import _initial
    from embodiedforge.basketball.deploy import (
        Deployment,
        _convert,
        _export_pickup_graphs,
    )
    from embodiedforge.basketball.motion import SPOTS, contract
    from embodiedforge.basketball.replay import replay

    source, m = court
    if hold:
        policy = _hold_actor(m)
        branch = policy.hold_feedback
        branch.enable_corner()
        branch.enable_centered()
        policy.requires_grad_(False)
        branch.corner[0] = policy.center.new_tensor([2.6, -1.82, -0.8])
        branch.centered.weights[:: branch.centered.ORDER, 1] = 0.62
        policy.wrist_feedback.predictor[-1][0, 0] = 2.31
        branch.rise[0, 5] = 0.037
        branch.full[-1].weight[1, 2] = 0.17
        branch.compact[-1].weight[0, 1] = -0.21
    else:
        policy = _actor(m)
        policy.ball_response.enable_pressure()
        policy.enable_support_feedback(grip.PREPARED_SUPPORT)
        policy.enable_wrist_feedback()
        branch = policy.wrist_feedback
        policy.ball_response.enable_clearance()
        branch.enable_aim(policy)
        policy.requires_grad_(False)
    policy.support_feedback.waves[0, 6:39, 11] = 0.0001
    branch.compact[-1].bias[0] = 0.3
    branch.full[-1].bias[1] = -0.19
    for w in branch.predictor:
        w[0, 0] = 0.037
        w[1, 0] = 0.7
    branch.wave[5:50, 9] = 0.0012
    branch.early[0, 5] = 0.026
    branch.launch[0, 18] = 0.036
    from embodiedforge.basketball.policy import prefix

    offsets = np.array([[-0.003, 0.0007, -0.002]])
    state, readings = prefix(
        m,
        offsets,
        delay=10,
        lift=policy.lift_delta,
        support=policy.support_delta,
        wrist=policy.wrist_delta,
    )
    run = replay(m, SPOTS[0], policy.act, delay=10, offset=offsets[0])
    np.testing.assert_array_equal(readings[0].numpy(), run.observation[2:])
    # The spot only translates the two free bodies into court coordinates.
    np.testing.assert_allclose(
        state[0, 7:36].numpy(), run.states[grip.START + 10, 7:36], rtol=0, atol=1.0e-10
    )
    with pytest.raises(ValueError, match="motor delay"):
        prefix(m, offsets, delay=11)
    x = policy.probes(m)[:3]
    graph, stats = _convert(policy, x, form=policy.form)
    if hold:
        import onnx

        # Keep mixed precision local to the launch. All three pruned
        # graphs keep the same four-byte inference interface as before.
        model = onnx.load_from_string(graph)
        assert any(
            w.data_type == onnx.TensorProto.DOUBLE for w in model.graph.initializer
        )
        for tensor in [*model.graph.input, *model.graph.output]:
            assert tensor.type.tensor_type.elem_type == onnx.TensorProto.FLOAT
        assert stats["max_delta_rad"] < 1.0e-6
    assert stats["active_wrist_probes"] == len(x)
    assert stats["max_wrist_delta_rad"] < 2.0e-5
    assert stats["wrist_feedback"] == grip.WRIST.contract()
    (tmp_path / "policy.onnx").write_bytes(graph)
    meta = dict(
        kind="g1-basketball-onnx",
        contract=contract(m),
        court_sha256=sha256(source.read_bytes()).hexdigest(),
        policy_sha256=sha256(graph).hexdigest(),
        **stats,
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(meta))
    full = Deployment(tmp_path)
    meta["pickup_graphs"] = _export_pickup_graphs(
        tmp_path, graph, x, policy.support_window, wrist=True
    )
    path.write_text(json.dumps(meta))
    actor = Deployment(tmp_path)
    assert list(meta["pickup_graphs"]["outputs"]) == [
        "support_delta",
        "wrist_delta",
        "lift_delta",
    ]
    measured = x[0][2:47]
    change = actor.wrist_action(measured)
    assert np.max(abs(change)) > 1.0e-4
    for v in (0.0, 2.0):
        obs = np.full((1, 197), v, dtype=np.float32)
        obs[0, 2:47] = measured
        expected = full.actor.session.run(["wrist_delta"], {"observation": obs})[0]
        np.testing.assert_array_equal(expected[0], change)
    kwargs = dict(
        delay=8, offset=[-0.002, 0.001, -0.001], encoder_sigma=0.00015, noise_seed=23
    )
    physical = dict(mass=0.605, friction=0.9)
    m = actor.model(**physical)
    streamed, delta = rollout(actor, SPOTS[0], **physical, **kwargs)
    direct = replay(m, SPOTS[0], full, **kwargs)
    assert delta < 1.0e-9
    np.testing.assert_array_equal(streamed.commands, direct.commands)
    np.testing.assert_array_equal(streamed.states, direct.states)
    initial, base = _initial(m, np.asarray([kwargs["offset"]]))
    means, state = deployed_lift(
        m,
        initial,
        base,
        np.array([8]),
        actor,
        sigma=kwargs["encoder_sigma"],
        seed=kwargs["noise_seed"],
    )
    np.testing.assert_array_equal(means[0], direct.observation[2:])
    np.testing.assert_allclose(
        state[0, 8:37], direct.states[grip.START + 8, 7:36], rtol=0, atol=1e-11
    )
    meta["wrist_feedback"]["encoder_steps"][-1] += 1
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="wrist clearance contract"):
        Deployment(tmp_path)
    del meta["wrist_feedback"]
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="output contract"):
        Deployment(tmp_path)


def test_early_response_roundtrip_causality_and_bounds(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.motion import SPOTS, reference
    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.basketball.replay import replay

    _, model = court
    actor = _actor(model)
    lift = actor.lift_feedback
    lift.projection[10, 0] = 0.1
    generator = torch.Generator().manual_seed(543)
    lift.projection[1:].normal_(generator=generator)
    lift.waves[:, :-1].normal_(std=0.0001, generator=generator)
    offsets = torch.randn(
        16, grip.EARLY_WIDTH, dtype=actor.base.dtype, generator=generator
    )
    delta = lift(offsets)
    assert delta[:, :, :12].count_nonzero() == 0
    assert delta[..., -1, :].count_nonzero() == 0
    assert torch.all(delta.abs() <= lift.spread() + 1e-12)
    lift.projection[0, 0] = 0.12
    assert not torch.any(lift(torch.zeros_like(offsets)))
    lift.projection[0, 0] = 1.3
    assert actor.command_margin(model)["min_margin_rad"] > 0
    path = tmp_path / "actor.json"
    record = checkpoint(actor, model)
    path.write_text(json.dumps(record))
    restored = read_policy(model, path).requires_grad_(False)
    torch.testing.assert_close(restored.lift_feedback(offsets), delta, rtol=0, atol=0)
    shot = replay(
        model, SPOTS[0], restored.act, delay=7, encoder_sigma=0.0002, noise_seed=281
    )
    early = shot.observation[2 : 2 + grip.EARLY_WIDTH]
    _, base = reference(model)
    commands = base.copy()
    commands[grip.EARLY_START : grip.START] += restored.early_action(early)
    np.testing.assert_array_equal(
        shot.commands[: grip.START + 7],
        commands[np.maximum(0, np.arange(grip.START + 7) - 7)],
    )
    record["lift_feedback.waves"][0][0][0] = float("nan")
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="lift_feedback"):
        read_policy(model, path)


def test_pressure_banks_are_disjoint_and_enclose_every_command(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.ball_response import MAX_MM
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    r = actor.ball_response
    assert r.pressure is None
    r.enable_pressure()
    generator = torch.Generator().manual_seed(202612)
    r.pressure.normal_(std=2.0, generator=generator)
    r.arm.normal_(std=0.0009, generator=generator)
    x = torch.randn((65, grip.WIDTH), generator=generator, dtype=actor.base.dtype)
    mm = torch.linspace(-2 * MAX_MM, 2 * MAX_MM, 65, dtype=x.dtype)[:, None]
    s = r.features(mm, mm, mm, x, mm)
    assert not s[:33, 7:].any() and not s[32:, :7].any()
    assert s.abs().max() == 1
    waves = r.waves(actor.pulses)
    spread = r.spread(actor.pulses, 1.2, 0.6)
    torch.testing.assert_close(
        spread, torch.maximum(waves[:7].abs().sum(0), waves[7:].abs().sum(0))
    )
    assert torch.all((s @ waves.flatten(1)).abs() <= spread.flatten() + 1.0e-14)
    r.radius[1, 0] = 1.0
    cmd = actor.aimed(x[:, :2] * 5, x + actor.center)
    lo, hi = actor.command_bounds()
    assert torch.all((lo - 1e-12 <= cmd) & (cmd <= hi + 1e-12))
    path = tmp_path / "pressure.json"
    record = checkpoint(actor, model)
    path.write_text(json.dumps(record))
    restored = read_policy(model, path)
    torch.testing.assert_close(restored.ball_response.pressure, r.pressure)
    record["ball_response.pressure"].pop()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="pressure"):
        read_policy(model, path)


@pytest.mark.parametrize(
    "forecast, support",
    [(False, None), (True, None), *((True, w) for w in grip.SUPPORT_WINDOWS)],
)
def test_onnx_pickup_decisions_match_stream_and_reject_tampered_clock(
    court, tmp_path, forecast, support
):
    for name in ("torch", "onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(name)
    from evaluate_g1_ball_transfer import rollout

    from embodiedforge.basketball.deploy import (
        Deployment,
        _convert,
        _export_pickup_graphs,
    )
    from embodiedforge.basketball.motion import SPOTS, contract
    from embodiedforge.basketball.replay import replay

    source, model = court
    actor = _actor(model)
    actor.ball_response.enable_pressure()
    if forecast:
        actor.ball_response.enable_forecast()
        actor.ball_response.enable_clearance()
        actor.ball_response.clearance[-1].bias.fill_(17.5)
    else:
        actor.ball_response.enable_material()
    if support:
        actor.enable_support_feedback(support)
        actor.ball_response.enable_material()
        actor.ball_response.enable_pressure_inverse()
    actor.requires_grad_(False)
    if support:
        branch = actor.support_feedback
        if support.windows == grip.QUICK_SUPPORT.windows:
            for layer in branch.correction:
                layer[0, 0] = 0.022
                layer[1, 0] = 0.92
        branch.projection[0, 0] = 0.53
        branch.projection[1, 0] = 2.5
        branch.waves[0, 4:89, 10] = -0.00022
        branch.waves[1, 3:120, 12] = 0.0006
        # The exported graph must ignore observation-dependent coefficients
        # in fixed rows, even if these trainable entries are nonzero.
    actor.ball_response.pressure[:, 0, :] = 0.5
    actor.ball_response.arm[:, 5] = 0.001
    actor.ball_response.radius[1, 0] = 3.5
    obs = actor.probes(model)[:3]
    graph, stats = _convert(actor, obs, form=actor.form)
    assert stats["max_lift_delta_rad"] < 2e-5
    assert stats["lift_feedback"] == grip.lift_contract()
    (tmp_path / "policy.onnx").write_bytes(graph)
    manifest = dict(
        kind="g1-basketball-onnx",
        contract=contract(model),
        court_sha256=sha256(source.read_bytes()).hexdigest(),
        policy_sha256=sha256(graph).hexdigest(),
        **stats,
    )
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps(manifest))
    original = Deployment(tmp_path)
    assert original.actor.pickup_sessions == {}
    manifest["pickup_graphs"] = _export_pickup_graphs(tmp_path, graph, obs, support)
    file.write_text(json.dumps(manifest))
    shot = Deployment(tmp_path)
    outputs = {"lift_delta", "support_delta"} if support else {"lift_delta"}
    assert set(shot.actor.pickup_sessions) == outputs
    for z in obs:
        x = z[2 : 2 + grip.EARLY_WIDTH]
        np.testing.assert_array_equal(shot.early_action(x), original.early_action(x))
        if support:
            np.testing.assert_array_equal(
                shot.support_action(x[: support.width]),
                original.support_action(x[: support.width]),
            )
    damaged = tmp_path / "lift_delta.onnx"
    backup = damaged.read_bytes()
    damaged.write_bytes(backup + b"extra")
    with pytest.raises(ValueError, match="Modified pickup graph"):
        Deployment(tmp_path)
    damaged.write_bytes(backup)
    different = dict(manifest["pickup_graphs"], policy_sha256="incorrect")
    file.write_text(json.dumps(dict(manifest, pickup_graphs=different)))
    with pytest.raises(ValueError, match="Incompatible pickup graphs"):
        Deployment(tmp_path)
    file.write_text(json.dumps(manifest))
    prefix = obs[0][2 : 2 + grip.EARLY_WIDTH]
    np.testing.assert_allclose(
        shot.early_action(prefix), actor.early_action(prefix), atol=1e-8
    )
    for bad in (prefix[:-1], np.full_like(prefix, np.nan)):
        with pytest.raises(ValueError, match="finite"):
            shot.early_action(bad)
    if support:
        assert stats["max_support_delta_rad"] < 2e-5
        assert stats["support_feedback"] == support.contract()
        assert shot.support_window == actor.support_window == support
        assert actor.command_margin(model)["min_margin_rad"] > 0
        first = prefix[: support.width]
        if support.preset:
            plan = shot.support_action(first)[: support.preset]
            assert np.any(plan)
            assert support.start == 36 and support.feedback_start == 44
            np.testing.assert_array_equal(
                plan, shot.support_action(np.zeros_like(first))[: support.preset]
            )
            np.testing.assert_array_equal(
                plan, shot.support_action(np.ones_like(first))[: support.preset]
            )
        np.testing.assert_allclose(
            shot.support_action(first), actor.support_action(first), atol=1e-8
        )
        with pytest.raises(ValueError, match="finite"):
            shot.support_action(prefix)
        for v in (0, 12):
            altered = np.full((1, 2 + grip.WIDTH), v, dtype=np.float32)
            altered[:, 2 : 2 + support.width] = first
            actual = shot.actor.session.run(
                ["support_delta"], {"observation": altered}
            )[0]
            np.testing.assert_array_equal(actual[0], shot.support_action(first))
    else:
        with pytest.raises(ValueError, match="no support"):
            shot.support_action(prefix)
    # The auxiliary output must also be invariant if directly asked for both.
    for v in (0, 12):
        altered = np.full((1, 2 + grip.WIDTH), v, dtype=np.float32)
        altered[:, 2 : 2 + grip.EARLY_WIDTH] = prefix
        actual = shot.actor.session.run(["lift_delta"], {"observation": altered})[0]
        np.testing.assert_array_equal(actual[0], shot.early_action(prefix))

    settings = dict(
        delay=10, offset=[0.003, -0.002, 0.002], encoder_sigma=0.0002, noise_seed=73
    )
    world = dict(mass=0.63, friction=0.75, radius=0.1186)
    streaming, delta = rollout(shot, SPOTS[0], **world, **settings)
    direct = replay(shot.model(**world), SPOTS[0], original, **settings)
    assert delta < 1e-9
    np.testing.assert_array_equal(streaming.commands, direct.commands)
    np.testing.assert_array_equal(streaming.states, direct.states)
    if support:
        from embodiedforge.basketball.motion import reference

        _, base = reference(model)
        angles = direct.observation[2:]
        base[support.start : grip.START] += shot.support_action(angles[: support.width])
        base[grip.LIFT.start : grip.START] += shot.early_action(
            angles[: grip.LIFT.width]
        )
        ticks = np.maximum(
            np.arange(grip.START + settings["delay"]) - settings["delay"], 0
        )
        np.testing.assert_array_equal(streaming.commands[: len(ticks)], base[ticks])
        manifest["support_feedback"]["encoder_steps"][1] += 1
        file.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="support contract"):
            Deployment(tmp_path)
        del manifest["support_feedback"]
        file.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="output contract"):
            Deployment(tmp_path)
    manifest["lift_feedback"]["encoder_steps"][1] += 1
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="pickup contract"):
        Deployment(tmp_path)
    del manifest["lift_feedback"]
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="output contract"):
        Deployment(tmp_path)


def test_rendered_ball_and_marker_match_perturbed_collision_radius(court):
    from embodiedforge.basketball.arena import visual_model
    from embodiedforge.basketball.view import ball_mark

    radius = 0.11855
    model = visual_model(
        None, 84, 64, form="adaptive", inscribed=True, ball_radius=radius
    )
    assert model.geom("ball").size[0] == pytest.approx(radius)
    assert model.geom_rbound[model.geom("ball").id] == pytest.approx(radius)
    center = model.qpos0[36:39]
    assert np.linalg.norm(ball_mark(model.qpos0, radius) - center) == pytest.approx(
        radius
    )


def test_pickup_projection_and_replayed_pairs_match_torch(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from g1_ball_readout import install_lift
    from g1_ball_trials import adjusted, paired
    from g1_lift_readout import NODES, UPPER, encode, expand, fit_readout, load_weights

    from embodiedforge.runtime.hashing import file_sha256

    source, model = court
    policy = _actor(model)
    data = np.array([paired(source, i) for i in (2, 4, 5, 7)])
    train = data[:3]
    readout = fit_readout(train)
    train["angles"][:, :, grip.EARLY_WIDTH :] = np.nan
    other = fit_readout(train)
    for key in readout:
        np.testing.assert_array_equal(readout[key], other[key])
    rng = np.random.default_rng(331)
    nodes = rng.normal(scale=1.0e-4, size=(7, NODES * UPPER))
    weights = expand(nodes, readout)
    path = tmp_path / "lift.npz"
    np.savez(path, **weights)
    with pytest.raises(ValueError, match="calibration"):
        install_lift(policy, tmp_path, "incorrect")
    install_lift(policy, tmp_path, file_sha256(path))
    test = data[-1]
    means = test["angles"][:, : grip.EARLY_WIDTH].copy()
    expected = np.einsum("nm,mtj->ntj", encode(means, weights), weights["waves"])
    actual = policy.lift_delta(torch.from_numpy(means)).numpy()
    np.testing.assert_allclose(actual[:, :, 12:], expected, atol=1e-11)
    assert not actual[:, :, :12].any()
    replayed = adjusted(source, 7, test, load_weights(path))
    np.testing.assert_array_equal(replayed["angles"][:, : grip.EARLY_WIDTH], means)
    assert np.max(abs(replayed["state"] - test["state"])) > 1e-7
    with pytest.raises(ValueError, match="Reset distribution"):
        adjusted(source, 8, test, weights)
    with pytest.raises(ValueError, match="eight closed"):
        encode(test["angles"], weights)
    weights["waves"][0, -1, 0] = 0.1
    np.savez(path, **weights)
    with pytest.raises(ValueError, match="calibration"):
        load_weights(path)


def test_pickup_derivative_matches_native_contact_rollouts(court):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from fit_g1_lift_feedback import domains, system
    from g1_lift_loss import WIDTH, MatchedPickup

    from embodiedforge.basketball.lift_feedback import CHANNELS

    source, _ = court
    profile, index, radius, resets = next(domains(0))
    w = np.zeros((grip.EARLY_WIDTH + 1, len(CHANNELS)))
    w[0, 0] = radius
    readout = dict(center=np.zeros(grip.EARLY_WIDTH), projection=w)
    problem = MatchedPickup(source, profile, index, radius, resets[:1], readout)
    rng = np.random.default_rng(983)

    def score(x, linearize=False):
        return system(x, problem.evaluate(x, linearize), linearize)

    nodes = rng.normal(scale=0.0002, size=(1, WIDTH))
    vector = rng.normal(size=nodes.shape)
    vector /= np.linalg.norm(vector)
    _, gram, grad, _ = score(nodes, True)
    h = 3e-7
    measured = (score(nodes + h * vector)[0] - score(nodes - h * vector)[0]) / (2 * h)
    assert 2 * grad @ vector.ravel() == pytest.approx(measured, rel=2e-3, abs=1e-3)
    np.testing.assert_allclose(gram, gram.T, atol=1e-7)


def test_material_gate_roundtrip_and_disjoint_training_split(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from fit_g1_ball_inverse import fit_material

    from embodiedforge.basketball.deploy import _adaptive_probes
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    response = actor.ball_response
    width = response.inverse[0].in_features
    k = actor.residual[0].in_features
    rng = torch.Generator().manual_seed(267)
    data = torch.randn(9, 2, 6, width + 2, generator=rng)
    data[..., k + 1] = 0.0
    shifts = np.zeros((9, 6, 5))
    shifts[:, :, 2] = 0.03
    x = data[:, 0, 0, :-2].double()
    raw = x[:, k + 1 : k + 2]
    assert not response.blend(raw, x).any()
    with pytest.raises(ValueError, match="Insufficient"):
        fit_material(actor, data, np.zeros_like(shifts), 6, epochs=1)
    state = torch.get_rng_state().clone()
    info = fit_material(actor, data, shifts, 6, epochs=2)
    torch.testing.assert_close(torch.get_rng_state(), state)
    assert info["training_examples"] == 72
    assert info["validation_examples"] == 36
    prob = response.blend(raw, x)
    assert torch.all((prob > 0) & (prob < 1))
    assert torch.all(response.blend(raw + 0.1, x) == 1)
    # Neither target, residual, test rows nor test labels can train the gate.
    other = _actor(model)
    data[6:] += 0.001
    data[..., :k] = 17
    data[..., -2:] = -3
    shifts[6:] = 0
    fit_material(other, data, shifts, 6, epochs=2)
    torch.testing.assert_close(other.ball_response.blend(raw, x), prob, rtol=0, atol=0)

    nominal = np.asarray(actor.probes(model))
    probes = np.asarray(_adaptive_probes(actor, model, court[0].read_bytes())).reshape(
        7, *nominal.shape
    )
    for variation in probes[-2:]:
        np.testing.assert_array_equal(variation[:, :2], nominal[:, :2])
        assert np.max(abs(variation[:, 2:] - nominal[:, 2:])) > 1e-6
    np.testing.assert_array_equal(actor.probes(model), nominal)

    path = tmp_path / "gated.json"
    saved = checkpoint(actor, model)
    path.write_text(json.dumps(saved))
    restored = read_policy(model, path).requires_grad_(False)
    torch.testing.assert_close(
        restored.ball_response.blend(raw, x), prob, rtol=0, atol=0
    )
    del saved["ball_response.material.2.bias"]
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        read_policy(model, path)


def test_supplement_preserves_early_observations_and_is_bound_to_its_pickup(
    court, tmp_path
):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    from g1_pad_trials import generate, load, simulate

    from embodiedforge.basketball.lift_feedback import CHANNELS, FEATURE_LIMITS
    from embodiedforge.runtime.hashing import file_sha256

    source, _ = court
    weights = dict(
        center=np.zeros(grip.EARLY_WIDTH),
        projection=np.zeros((grip.EARLY_WIDTH + 1, len(CHANNELS))),
        waves=np.zeros((len(FEATURE_LIMITS), grip.EARLY_STEPS, 17)),
    )
    weights["projection"][0, 0] = 1.25
    baseline = simulate(source, weights, 0)
    weights["waves"][0, :40, 7] = 0.00012
    np.savez(tmp_path / "lift.npz", **weights)
    info = dict(
        lift_sha256=file_sha256(tmp_path / "lift.npz"), court_sha256=file_sha256(source)
    )
    (tmp_path / "run.json").write_text(json.dumps(info))
    dest = tmp_path / "supplement"
    generate(source, tmp_path, dest, profiles=2, workers=1)
    rows, meta = load(source, info, dest)
    assert meta["profiles"] == 2
    assert "nominal_angles" not in rows.dtype.names
    np.testing.assert_array_equal(
        rows[0]["angles"][:, : grip.EARLY_WIDTH],
        baseline["angles"][:, : grip.EARLY_WIDTH],
    )
    assert np.max(abs(rows[0]["state"] - baseline["state"])) > 1e-9
    with pytest.raises(ValueError, match="Incompatible"):
        load(source, {**info, "lift_sha256": "different"}, dest)
    with pytest.raises(ValueError, match="positive"):
        generate(source, tmp_path, dest, profiles=0, workers=1)


def test_cached_nominal_launch_uses_no_perturbed_data(court):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from fit_g1_nominal_inverse import examples
    from g1_ball_trials import paired

    from embodiedforge.basketball import adaptive_residual

    source, model = court
    actor = _actor(model)
    actor.ball_response = None
    actor.lift_feedback = None
    # Pick a delayed case near a corner. The nominal calculation must have
    # no access to the perturbed twin, even through its sensor windows.
    rows = paired(source, 7)
    rows["angles"][:] = np.nan
    rows["state"][:] = np.nan
    rows["shift"][:] = np.nan
    actual = examples(actor, source, rows)
    torch.testing.assert_close(
        actual, adaptive_residual._example(actor, source, 7), rtol=0, atol=0
    )


def test_forecast_and_clearance_enclose_actions_and_roundtrip(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.ball_response import MAX_LEAD_MM, MODES
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    response = actor.ball_response
    with pytest.raises(ValueError, match="pressure"):
        response.enable_forecast()
    with pytest.raises(ValueError, match="pressure"):
        response.enable_clearance()
    response.enable_pressure()
    response.enable_forecast()
    response.enable_clearance()
    actor.requires_grad_(False)
    generator = torch.Generator().manual_seed(8894)
    x = torch.randn((32, grip.WIDTH), generator=generator, dtype=actor.base.dtype)
    target = x[:, :2] + x.new_tensor([2.6, 0.0])
    response.pressure.normal_(std=0.3, generator=generator)
    response.arm.normal_(std=0.001, generator=generator)
    response.forecast[-1].weight.mul_(200)
    raw, mm, _ = response.observe(x)
    signals = response.pressure_features(x, mm, target)
    assert signals.shape == (len(x), MODES)
    assert (signals[:, 0] == 1).all() and signals.abs().max() == 1
    assert not torch.equal(signals, response.pressure_features(x, mm, -target))
    with pytest.raises(ValueError, match="target"):
        response.pressure_features(x, mm)
    weights = response.waves(actor.pulses)
    bounds = response.spread(actor.pulses, 1.2, 0.6)
    assert ((signals @ weights.flatten(1)).abs() <= bounds.flatten() + 1e-14).all()
    observation = torch.cat((target, actor.center + x), 1)
    aims = torch.full_like(target, 10.0)
    lo, hi = actor.command_bounds()
    commanded = actor.commands_for_aim(observation, aims)
    assert ((commanded >= lo - 1e-12) & (commanded <= hi + 1e-12)).all()
    # Hold the actual aim fixed. The forecast still sees the requested shot.
    assert not torch.equal(
        commanded,
        actor.commands_for_aim(torch.cat((-target, actor.center + x), 1), aims),
    )
    response.clearance[-1].weight.zero_()
    response.clearance[-1].bias.fill_(100)
    before = response.correction(actor, target, x, actor.center + x, raw, mm)
    response.clearance[-1].bias.fill_(-100)
    after = response.correction(actor, target, x, actor.center + x, raw, mm)
    torch.testing.assert_close(
        (after - before) * 1000, target.new_tensor([MAX_LEAD_MM, 0]).expand_as(target)
    )
    path = tmp_path / "forecast.json"
    path.write_text(json.dumps(checkpoint(actor, model)))
    restored = read_policy(model, path)
    torch.testing.assert_close(
        actor(observation), restored(observation), rtol=0, atol=0
    )


def test_clearance_fit_does_not_see_validation_or_inverse_labels(court):
    torch = pytest.importorskip("torch")
    from g1_front_clearance import fit, margin_mm

    _, model = court
    a, b = (_actor(model).ball_response for _ in range(2))
    for response in [a, b]:
        response.enable_pressure()
    width = a.inverse[0].in_features
    gen = torch.Generator().manual_seed(110338)
    data = torch.randn((15, 2, 8, width + 3), generator=gen)
    data[..., -1] = data[..., -1] * 10 + 33
    extra = torch.randn((4, 1, 8, width + 3), generator=gen)
    extra[..., -1] = extra[..., -1] * 10 + 33
    state = torch.get_rng_state().clone()
    info = fit(a, data, 10, extra, epochs=2)
    torch.testing.assert_close(torch.get_rng_state(), state)
    assert info["training_examples"] == 192
    assert info["validation_examples"] == 80
    data[10:] += 13
    data[..., -3:-1] *= 100
    extra[..., -3:-1] += 52
    fit(b, data, 10, extra, epochs=2)
    for p, q in zip(a.clearance.parameters(), b.clearance.parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=0, rtol=0)
    final = torch.zeros(4, 84, dtype=torch.float64)
    final[:, 78] = 3
    h = torch.full((4,), 4.0, dtype=torch.float64)
    diff = margin_mm(h, final, 0.0) - margin_mm(h, final, 1.5)
    torch.testing.assert_close(diff, torch.full_like(diff, 1.5))


@pytest.mark.parametrize("window", grip.SUPPORT_WINDOWS)
def test_support_causality_and_recalibration(court, tmp_path, window):
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from calibrate_g1_support import observe
    from g1_ball_readout import install_lift
    from g1_ball_trials import actor_lift, adjusted, measured_lift, paired
    from g1_lift_readout import (
        NODES,
        SUPPORT_MODES,
        SUPPORT_NODES,
        UPPER,
        expand,
        fit_readout,
        load_weights,
        support_delta,
        support_waves,
    )
    from g1_pad_trials import simulate

    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.runtime.hashing import file_sha256

    source, model = court
    rng = np.random.default_rng(7343985)
    data = np.array([paired(source, i) for i in (0, 1, 2, 3)])
    support = fit_readout(data[:3], window)
    poisoned = data[:3].copy()
    for name in ("angles", "nominal_angles"):
        poisoned[name][:, :, window.width :] = np.nan
    for key, value in fit_readout(poisoned, window).items():
        np.testing.assert_array_equal(value, support[key])
    nodes = rng.normal(scale=0.0002, size=(SUPPORT_MODES, SUPPORT_NODES * UPPER))
    if window.windows == grip.QUICK_SUPPORT.windows:
        from g1_support_encoder import fit as fit_encoder

        support, info = fit_encoder(data[:3], data[3:], epochs=2)
        changed = data[3:].copy()
        changed["shift"][:, :, 0] *= -1
        other, _ = fit_encoder(poisoned, changed, epochs=2)
        for key, value in support.items():
            np.testing.assert_array_equal(value, other[key])
        assert info["training_pairs"] == data[:3].size
        assert info["validation_pairs"] == data[3:].size
        assert info["max_signal_error"] < 2e-5
    support["support_waves"] = support_waves(nodes, window)
    if window.preset:
        support["support_waves"][0, : window.preset, 9] = np.linspace(
            -0.0001, 0.0001, window.preset
        )
        invalid = support["support_waves"].copy()
        invalid[1, 0, 0] = 1e-6
        with pytest.raises(ValueError, match="prequeued"):
            support_delta(
                data[0]["angles"][:, : window.width],
                dict(support, support_waves=invalid),
            )
    measured = np.array(
        [observe(source, i, row, support) for i, row in enumerate(data)]
    )
    pickup = fit_readout(measured[:3])
    later = rng.normal(scale=0.0002, size=(7, NODES * UPPER))
    weights = {**expand(later, pickup), **support}
    path = tmp_path / "lift.npz"
    np.savez(path, **weights)
    policy = _actor(model)
    install_lift(policy, tmp_path, file_sha256(path))
    saved = tmp_path / "policy.json"
    saved.write_text(json.dumps(checkpoint(policy, model)))
    policy = read_policy(model, saved).requires_grad_(False)
    test = data[3]
    assert policy.support_window == window
    first = test["angles"][:, : window.width]
    with pytest.raises(ValueError, match="closed"):
        support_delta(test["angles"], weights)
    delta = policy.support_delta(torch.from_numpy(first)).numpy()
    assert not delta[:, :, :12].any()
    np.testing.assert_allclose(
        support_delta(first, weights), delta[:, :, 12:], atol=1e-11
    )
    lo, hi = policy.support_feedback.interval()
    assert np.all(delta >= lo.numpy() - 1e-12)
    assert np.all(delta <= hi.numpy() + 1e-12)
    assert policy.command_margin(model)["min_margin_rad"] > 0
    from embodiedforge.basketball.adaptive_fit import _initial

    lag = np.array([0, 4, 7, 10])
    initial, reference = _initial(model, test["offset"][: len(lag)])
    inputs = model, initial, reference, lag
    noise = dict(sigma=0.00019, seed=23134)
    angles, states = actor_lift(*inputs, policy, **noise)
    expected, replayed = measured_lift(*inputs, weights, **noise)
    np.testing.assert_array_equal(angles, expected)
    np.testing.assert_allclose(states, replayed, atol=1e-10, rtol=1e-9)
    actual = adjusted(source, 3, test, load_weights(path))
    for name in ("angles", "nominal_angles"):
        np.testing.assert_array_equal(
            actual[name][:, : grip.EARLY_WIDTH], measured[3][name]
        )
        assert np.max(abs(measured[3][name] - test[name][:, : grip.EARLY_WIDTH])) > 1e-6
    # Only the original decision prefix can be reused, even when later
    # samples in the cache are finite but inconsistent.
    modified = test.copy()
    for name in ("angles", "nominal_angles"):
        modified[name][:, window.width :] += 0.015
    np.testing.assert_array_equal(actual, adjusted(source, 3, modified, weights))
    from g1_ball_trials import open_readings, save_readings

    digest = save_readings(tmp_path, measured)
    data = open_readings(tmp_path, digest, len(measured))
    np.testing.assert_array_equal(
        actual, adjusted(source, 3, modified, weights, readings=data[3])
    )
    stale = data[3].copy()
    stale["nominal_angles"][1, -1] += 1
    with pytest.raises(ArithmeticError, match="changed its own input"):
        adjusted(source, 3, modified, weights, readings=stale)
    with pytest.raises(ValueError, match="changed since"):
        open_readings(tmp_path, "0" * 64, len(measured))
    extra = simulate(source, weights, 7, boundary=True)
    assert np.isfinite(extra["angles"]).all()
    weights["support_waves"][0, -1, 1] = 1e-6
    np.savez(path, **weights)
    with pytest.raises(ValueError, match="calibration"):
        load_weights(path)


def test_prepared_support_cannot_overwrite_prequeued_commands(court):
    from embodiedforge.basketball.control import prepare_pickup, update_pickup
    from embodiedforge.basketball.motion import reference

    _, model = court
    w = grip.PREPARED_SUPPORT
    assert grip.support_from_contract(w.contract()) == w
    with pytest.raises(ValueError, match="support contract"):
        grip.support_from_contract(dict(w.contract(), prequeued_ticks=[36, 44]))
    _, commands = reference(model)
    original = commands.copy()

    def action(a):
        out = np.zeros((w.steps, 29))
        out[: w.preset, 18] = 0.001 + a[0]
        out[w.preset :, 19] = a[1]
        return out

    fixed = prepare_pickup(model, commands, {w.readout: (w, action)})[w]
    np.testing.assert_array_equal(commands[36:44], original[36:44] + fixed)
    np.testing.assert_array_equal(commands[44:], original[44:])
    before = commands.copy()
    reading = np.zeros(w.width)
    reading[:2] = [0.001, 0.002]
    with pytest.raises(ValueError, match="Missing prequeued"):
        update_pickup(model, commands, action, reading, window=w)
    np.testing.assert_array_equal(commands, before)
    with pytest.raises(ArithmeticError, match="prequeued"):
        update_pickup(model, commands, action, reading, window=w, queued=fixed)
    np.testing.assert_array_equal(commands, before)
    reading[0] = 0
    update_pickup(model, commands, action, reading, window=w, queued=fixed)
    np.testing.assert_array_equal(commands[:44], before[:44])
    np.testing.assert_array_equal(commands[44:220, 19], original[44:220, 19] + 0.002)


@pytest.mark.parametrize("window", (grip.SUPPORT, grip.QUICK_SUPPORT))
def test_support_contact_objective_has_measured_gradient(court, window):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from audit_g1_support_gradient import compare
    from fit_g1_support import domains, shot_count
    from g1_lift_readout import SUPPORT_MODES
    from g1_support_loss import WIDTH, Support

    source, _ = court
    assert [sum(len(g[0][2]) for g in domains(stage)) for stage in range(7)] == [
        72,
        96,
        128,
        224,
        256,
        288,
        288,
    ]
    assert [
        shot_count(s, grip.QUICK_SUPPORT, domains(s, grip.QUICK_SUPPORT))
        for s in range(8)
    ] == [140, 306, 314, 314, 106, 157, 480, 696]
    (index, radius, resets), pads = list(domains(0, window))[1]
    weights = {
        "support_center": np.zeros(window.width),
        "support_projection": np.zeros((window.width + 1, SUPPORT_MODES - 1)),
    }
    if window == grip.QUICK_SUPPORT:
        for i, dims in enumerate(((window.width + 1, 64), (65, 64), (65, 9))):
            weights[f"support_residual_{i}"] = np.zeros(dims)
    problem = Support(source, index, radius, resets[:1], weights, stage=0, rubber=pads)
    nodes = np.random.default_rng(18642).normal(
        scale=0.0002, size=(SUPPORT_MODES, WIDTH)
    )
    for stage in (0, 4, 6) if window == grip.SUPPORT else (0, 1, 2):
        problem.stage = stage
        assert max(p["scaled_error"] for p in compare(problem, nodes, 77892)) < 2e-3
    if window == grip.QUICK_SUPPORT:
        problem = Support(
            source, index, radius, resets[:1], weights, stage=3, rubber=pads
        )
        with pytest.raises(ValueError, match="preceding"):
            compare(problem, nodes, 77892)
        assert (
            max(
                p["scaled_error"]
                for p in compare(problem, nodes, 77892, np.zeros_like(nodes))
            )
            < 2e-3
        )

        (i, radius, resets), pads = next(domains(7, window))
        with pytest.raises(ValueError, match="previous support pulse"):
            Support(source, i, radius, resets[:1], weights, stage=7, rubber=pads)
        selected = Support(
            source, i, radius, resets[:2], weights, stage=7, rubber=pads, previous=nodes
        )
        assert len(selected.shots) == 3
        assert selected.shots[-1][0] is selected.shots[1][0]
        assert (
            max(p["scaled_error"] for p in compare(selected, nodes, 19520, nodes))
            < 2e-3
        )


def test_support_noise_selector_uses_weakest_tip():
    from g1_support_robust import hardest

    force = np.full((4, 80, 2, 3), 1.0)
    force[0, 1, 0, 1] = 0.04
    force[1, 2, 1, 2] = 0.0
    force[2, :, 1, 0] = 0.49
    assert hardest(force) == 1
    force[3, 3:11, 1, 1] = 0.105
    assert hardest(force) == 3
    force[3, 6, 1, 2] = np.nan
    with pytest.raises(ArithmeticError):
        hardest(force)


def test_specialized_launch_bound_and_training_partition(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from fit_g1_ball_inverse import restore_inverse, save_inverse
    from g1_pressure_inverse import train

    from embodiedforge.basketball.ball_response import AGREEMENT_CM
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    r = actor.ball_response
    r.enable_pressure()
    r.enable_forecast()
    r.enable_material()
    r.enable_pressure_inverse()
    actor.requires_grad_(False)
    size = torch.tensor(
        [0.0, AGREEMENT_CM / 3**0.25, 12.0, 80.0], dtype=actor.base.dtype
    )
    a = torch.stack((size, torch.zeros_like(size)), dim=1)
    b = torch.zeros_like(a)
    mixed = r.combine(a, b, torch.zeros_like(size[:, None]))
    assert mixed.norm(dim=-1).max().item() == pytest.approx(
        0.75 * AGREEMENT_CM / 3**0.25
    )
    torch.testing.assert_close(r.combine(a, b, torch.ones_like(size[:, None])), b)
    x = torch.randn(
        (8, 2, 5, r.inverse[0].in_features + 2),
        generator=torch.Generator().manual_seed(12668),
    )
    data = list(train(actor, x, 6, 2, nominal_epochs=2))
    assert data[0]["nominal_fit"]["examples"] == 30 and data[-1]["epoch"] == 2
    initial = {key: v.clone() for key, v in r.state_dict().items()}
    last = data[-1]
    last["inverse_sha256"] = save_inverse(actor, tmp_path, last["epoch"])
    x[6:] *= 2
    list(train(actor, x, 6, 2, nominal_epochs=2))
    for key, value in r.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)
    r.inverse[0].weight.zero_()
    restore_inverse(actor, tmp_path, last)
    path = tmp_path / "paired.json"
    path.write_text(json.dumps(checkpoint(actor, model)))
    recovered = read_policy(model, path)
    for key, value in recovered.ball_response.state_dict().items():
        torch.testing.assert_close(value, initial[key], rtol=0, atol=0)


def _failing_initialization(path, mode, readout, **kwargs):
    # Spawned worker records each real process creation, without constructing
    # a large symbolic derivative or injecting faults into the native library.
    with path.open("a", encoding="ascii") as log:
        log.write(f"{os.getpid()}\n")
    if mode == "other":
        raise RuntimeError("Unrelated simulation failure")
    if mode == "always" or len(path.read_text().splitlines()) == 1:
        raise RuntimeError("contact_linearization [SXFunction] vector::_M_range_check")
    return mode


@pytest.mark.parametrize("mode,attempts", [("once", 2), ("always", 2), ("other", 1)])
def test_retry_only_transient_contact_compilation(court, tmp_path, mode, attempts):
    from contextlib import ExitStack

    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from fit_g1_lift_feedback import _initialize
    from g1_contact_workers import start_worlds

    path = tmp_path / "starts.txt"
    args = (path, [(0, ((mode,), None))], {}, 0, None, _failing_initialization)
    with ExitStack() as stack:
        if mode == "once":
            (pool,) = start_worlds(stack, _initialize, [args])
            assert pool.submit(os.getpid).result() == int(
                path.read_text().splitlines()[-1]
            )
        else:
            with pytest.raises(
                RuntimeError, match="Unrelated" if mode == "other" else "SXFunction"
            ):
                start_worlds(stack, _initialize, [args])
    assert len(set(path.read_text().splitlines())) == attempts


def test_compact_tangent_reverts_on_real_phalanx_contact(court):
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contact_tangent import ContactTangent
    from embodiedforge.basketball.motion import reference

    _, model = court
    sim = LaunchAdjoint(model)
    q, base = reference(model)
    initial = np.r_[q, np.zeros(model.nv)]
    full = ContactTangent(sim, sliding=True)
    compact = ContactTangent(sim, sliding=True, compact=True)
    directions = np.random.default_rng(72143).standard_normal((12, 29, 2))
    for shift in (0.0, -0.011, 0.0):
        x = initial.copy()
        x[36] += shift
        trace = sim.forward(x, base[: len(directions)])
        assert bool(compact._needs_full(trace)) == bool(shift)
        dx, dt = compact.push(trace, directions)
        du, dd = full.push(trace, directions)
        np.testing.assert_allclose(dx, du, rtol=1e-11, atol=1e-11)
        for a, b in ((compact.measure(trace), full.measure(trace)), (dt, dd)):
            for key, value in vars(a).items():
                np.testing.assert_allclose(
                    value, getattr(b, key), rtol=1e-11, atol=1e-11
                )


@pytest.mark.parametrize(
    "court", [False, True], indirect=True, ids=["sphere", "capsule"]
)
def test_sliding_derivative_at_solver_point_matches_mujoco(court):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contact_tangent import GRIP_TIPS, ContactTangent
    from embodiedforge.basketball.hand_geometry import contact_name
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import SIDES

    _, model = court
    initial, base = reference(model)
    sim = LaunchAdjoint(model)
    tangent = ContactTangent(sim, sliding=True)
    state = np.r_[initial, np.zeros(model.nv)]
    start = sim.forward(state, base[:69]).states[-1]
    commands = base[69:92]
    trace = sim.forward(start, commands)
    reading = tangent.measure(trace)
    assert reading.tips_m.shape == (len(commands), 2, 5)
    assert reading.slip_m_s.shape == (len(commands), 2, 3, 3)
    ids = {
        model.geom(contact_name(side, digit)).id: (h, i)
        for h, side in enumerate(SIDES)
        for i, digit in enumerate(GRIP_TIPS)
    }
    ball = model.geom("ball").id
    data = mj.MjData(model)
    data.qpos[:] = start[: model.nq]
    data.qvel[:] = start[model.nq :]
    measured = []
    expected = []
    for tick, command in enumerate(commands):
        data.ctrl[:] = command
        mj.mj_step(model, data)
        for contact in data.contact:
            first, second = contact.geom
            pad = first + second - ball
            row = contact.efc_address
            if ball not in contact.geom or pad not in ids or row < 0:
                continue
            h, i = ids[pad]
            a = contact.frame.reshape(3, 3)
            velocity = a[1:].T @ data.efc_vel[row + 1 : row + 3]
            expected.append(velocity if second == ball else -velocity)
            measured.append(reading.slip_m_s[tick, h, i])
    assert len(measured) > 3 * len(commands)
    np.testing.assert_allclose(measured, expected, rtol=1e-6, atol=5e-8)

    # This perturbation changes the state, contact normal and moment arms.
    rng = np.random.default_rng(950515)
    axis = rng.normal(size=(*commands.shape, 2))
    axis[:, :12] = 0
    axis /= np.linalg.norm(axis, axis=(0, 1), keepdims=True)
    _, dc = tangent.push(trace, axis)
    assert dc.slip_m_s.shape == (*reading.slip_m_s.shape, 2)
    for i in range(2):
        h = 2e-7
        hi, lo = [
            tangent.measure(sim.forward(start, commands + s * h * axis[..., i]))
            for s in (1, -1)
        ]
        derivative = (hi.slip_m_s - lo.slip_m_s) / (2 * h)
        np.testing.assert_allclose(
            dc.slip_m_s[..., i], derivative, rtol=2e-4, atol=1e-5
        )


@pytest.mark.parametrize(
    "court", [False, True], indirect=True, ids=["sphere", "capsule"]
)
def test_instrumented_rollout_tracks_loaded_slip_without_solver_graph(court):
    import mujoco as mj
    from g1_support_sensors import TIPS, instrumented, patch_forces, tip_velocity
    from mujoco import rollout

    from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import SIDES

    source, _ = court
    model = instrumented(source, 37, 1.5, [0.04, -0.04, -0.04, 0.04], motion=True)
    q, u = reference(model)
    data = mj.MjData(model)
    initial = np.r_[0.0, q, np.zeros(model.nv)]
    _, sensors = rollout.rollout(model, data, initial, u[:160])
    estimate = tip_velocity(model, sensors)[0]
    measured = patch_forces(sensors)[0][:, :, TIPS]
    ids = {
        model.geom(contact_name(s, list(PATCHES)[k])).id: (i, j)
        for i, s in enumerate(SIDES)
        for j, k in enumerate(TIPS)
    }
    ball = model.geom("ball").id
    mj.mj_resetData(model, data)
    data.qpos[:] = q
    target = np.zeros_like(estimate)
    loads = np.zeros(target.shape[:-1])
    for t, command in enumerate(u[:160]):
        data.ctrl[:] = command
        mj.mj_step(model, data)
        for c in data.contact:
            pad = c.geom.sum() - ball
            if c.efc_address < 0 or ball not in c.geom or pad not in ids:
                continue
            i, j = ids[pad]
            row = c.efc_address
            sign = 1 if ball == c.geom[1] else -1
            target[t, i, j] = (
                sign * c.frame.reshape(3, 3)[1:].T @ data.efc_vel[row + 1 : row + 3]
            )
            loads[t, i, j] = data.efc_force[row]
    active = loads > 0.10
    assert active.sum() > 300
    np.testing.assert_allclose(measured, loads, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(estimate[active], target[active], atol=1e-9, rtol=1e-9)


def test_tip_path_counts_motion_only_while_loaded():
    pytest.importorskip("mujoco", minversion="3.10")
    from embodiedforge.basketball.tip_motion import metrics, path_stats

    n = np.ones((135, 2, 3))
    v = np.zeros((*n.shape, 3))
    n[100:, 1, 0] = 0.1
    # Same start and end, with an out-and-back slide along the tangent.
    v[:50, 1, 0, 0] = 0.05
    v[50:100, 1, 0, 0] = -0.05
    v[100:, 1, 0, 0] = 8
    stats = metrics(n, v, n * 0.5)
    assert stats["six_longest_ms"] == 200
    assert stats["fingers"]["right_index"]["path_mm"] == pytest.approx(10)
    assert stats["fingers"]["right_index"]["mean_mm_s"] == pytest.approx(50)
    assert stats["fingers"]["right_middle"]["path_mm"] == 0.0
    multi = path_stats(np.stack((n, n)), np.stack((v, v)))
    assert np.all(multi["loaded_tip_samples"] == 775)
    np.testing.assert_allclose(multi["longest_tip_path_mm"], 10)
    np.testing.assert_allclose(
        multi["sliding_mean_mm_s"], stats["combined"]["mean_mm_s"]
    )
    np.testing.assert_allclose(
        multi["sliding_weighted_mm_s"], stats["combined"]["weighted_mm_s"]
    )
    with pytest.raises(ValueError, match="loaded"):
        path_stats(n * 0, v)


def test_sliding_grid_counts_time_only_at_loaded_finger():
    pytest.importorskip("mujoco")
    from g1_slide_progress import FIELDS, measures

    n = np.ones((2, 135, 2, 3)) * 2
    v = np.zeros((*n.shape, 3))
    n[0, 66, 1, 0] = 0.1
    v[..., 1, 0, 0] = 0.1
    v[0, 66, 1, 0] = 50
    v[0, 67:, 1, 0, 0] = -0.1
    s = dict(zip(FIELDS, measures(n, v).T, strict=True))
    np.testing.assert_array_equal(s["loaded_tip_samples"], [809, 810])
    np.testing.assert_allclose(s["sliding_peak_mm_s"], [100, 100])
    np.testing.assert_allclose(s["right_index_path_mm"], [26.8, 27.0])
    np.testing.assert_allclose(s["longest_tip_path_mm"], [26.8, 27.0])
    np.testing.assert_array_equal(s["longest_over_half_n_ms"], [136, 270])
    np.testing.assert_array_equal(s["best_150ms_floor_n"], [0.1, 2])
    np.testing.assert_allclose(s["sliding_weighted_mm_s"], [13400 / 809, 13500 / 810])


def test_prepared_spline_respects_queue_and_inherits_earlier_stages(court):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    import g1_catch_cases as cases
    import g1_catch_loss as catch
    from audit_g1_support_gradient import CATCH_START, stage_waves
    from g1_lift_readout import SUPPORT_MODES, support_waves
    from g1_support_loss import WIDTH

    assert [
        cases.shot_count(i, cases.domains(i)) for i in range(len(catch.STAGES))
    ] == [216, 750, 838, 838, 1166, 1402, 1598, 360, 392, 528, 684]
    assert catch.levels(9, True, True) == (0, 1, 2, 3, 4, 5, 7, 8, 9)
    with pytest.raises(ValueError, match="nine"):
        catch.levels(7, True, True)
    with pytest.raises(ValueError, match="sustained"):
        catch.levels(9, False)
    assert catch.levels(7, True) == (0, 1, 2, 3, 4, 5, 7)
    assert catch.levels(7, False) == tuple(range(7))
    with pytest.raises(ValueError, match="seven"):
        catch.levels(5, True)
    rng = np.random.default_rng(3156)
    history = [rng.normal(size=(SUPPORT_MODES, WIDTH)) for _ in range(CATCH_START)]
    last = support_waves(history[-1], grip.QUICK_SUPPORT)
    for i, nodes in enumerate(history):
        w = stage_waves(history, i, catch.WINDOW)
        np.testing.assert_array_equal(w[:, :8], 0.0)
        np.testing.assert_array_equal(
            w[:, 8:], support_waves(nodes, grip.QUICK_SUPPORT)
        )
    params = rng.normal(size=catch.SHAPE)
    params[catch.FROZEN] = 0.0
    basis = catch.directions()
    np.testing.assert_array_equal(basis[:8, :, ~catch.FROZEN[1]], 0.0)
    w = stage_waves([*history, params], CATCH_START, catch.WINDOW)
    assert w[0, :8].any() and not w[1:, :8].any()
    # Each individual simulated pulse agrees with the exported table.
    for _ in range(2):
        f = np.r_[1.0, rng.uniform(-1.0, 1.0, 9)]
        u = basis @ (f @ params)
        u[8:, 12:] += (f @ last.reshape(len(f), -1)).reshape(-1, 17)
        np.testing.assert_allclose(
            u[:, 12:], (f @ w.reshape(len(f), -1)).reshape(-1, 17), atol=1e-14
        )
    params[1, 0] = 1e-20
    with pytest.raises(ValueError, match="prequeued"):
        catch.combine(last, params)


def test_prepared_noise_preserves_bias_and_rechecks_extremes(court):
    import g1_catch_cases as cases

    # Measurement cannot use the pose following the preset, even with
    # many hypothetical sensor histories. Bias is shared across windows.
    joints = np.zeros((60, 29))
    joints[cases.WINDOW.readout :] = np.nan
    noise = cases.readings(joints, 2000, [17, 3, 1], 0.00023)
    assert noise.shape == (2000, cases.WINDOW.width) and np.isfinite(noise).all()
    x, y = np.split(noise, 2, axis=1)
    assert abs(np.corrcoef(x.ravel(), y.ravel())[0, 1] - 0.5) < 0.025
    np.testing.assert_allclose(np.std(noise), 0.00023 * np.sqrt(2) / 4, rtol=0.02)
    # Both high and zero lag must include all eight offsets.
    for (index, _, resets), _ in cases.domains(1):
        if index == 128:
            continue
        for lag in (0, 10):
            assert len({tuple(r[1:]) for r in resets if r[0] == lag}) == 8

    f = np.column_stack(
        (np.ones(1024), np.random.default_rng(41).uniform(-1, 1, (1024, 9)))
    )
    values = np.ones((cases.INITIAL, 42))
    values[:, 0] = 2.0 + f[: cases.INITIAL, 1]
    values[:, 1] = 0.65 + 0.23 * f[: cases.INITIAL, 2]
    values[:, 8] = 1.0 + f[: cases.INITIAL, 3]
    chosen = cases.shortlist(f, values)
    assert len(np.unique(chosen)) == cases.EXTRA and min(chosen) >= cases.INITIAL
    held = f[cases.INITIAL :]
    for col in (1, 3):
        assert held[:, col].argmin() + cases.INITIAL in chosen
    assert held[:, 2].argmax() + cases.INITIAL in chosen
    # A direct rollout with a competent grip still scores poorly if the
    # hard backing of the hand touches the ball.
    readings = np.tile([2.0, 0.7, 15.0, 1.0, 190.0, 0.0], (3, 1))
    readings[1, 3] = 0.01
    readings[2, 0] = -0.1
    assert np.array_equal(cases.score(readings).argsort(), [0, 1, 2])


def test_prepared_catch_matches_contact_gradient(court):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    import g1_catch_cases as cases
    import g1_catch_loss as catch
    from audit_g1_support_gradient import compare

    source, _ = court
    w = grip.QUICK_SUPPORT
    weights = dict(
        support_center=np.zeros(w.width),
        support_projection=np.zeros((w.width + 1, 9)),
        support_waves=np.zeros((10, w.steps, 17)),
    )
    for i, dims in enumerate(((w.width + 1, 64), (65, 64), (65, 9))):
        weights[f"support_residual_{i}"] = np.zeros(dims)
    rng = np.random.default_rng(18642)
    previous = np.zeros(catch.SHAPE)
    for level in range(len(catch.STAGES)):
        (i, r, resets), rubber = next(cases.domains(level))
        weights["candidate"] = catch.combine(weights["support_waves"], previous)
        weights["anchor"] = previous
        obj = catch.Catch(source, i, r, resets[:1], weights, stage=level, rubber=rubber)
        nodes = rng.normal(scale=1e-4, size=catch.SHAPE)
        nodes[catch.FROZEN] = 0.0
        assert (
            max(p["scaled_error"] for p in compare(obj, nodes, 8721, previous)) < 2e-3
        )
        obj.close()
        obj.close()
        assert obj.sim is obj.contact is obj.arm is None and not obj.shots
        previous = nodes


def test_profile_stream_matches_dense_lift_reduction(monkeypatch):
    from concurrent.futures import Future
    from copy import deepcopy

    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fit_g1_lift_feedback as fit
    from g1_cradle_loss import Terms

    rng = np.random.default_rng(42731)
    nodes = rng.normal(size=(3, 34))
    profiles = []
    for i in range(5):
        rows = []
        for j in range(i + 1):
            term = Terms(34)
            term.add("test", rng.normal(size=6), 0.3, rng.normal(size=(6, 34)))
            rows.append((term, rng.normal(size=3), dict(min_mm=i, end_mm=j)))
        profiles.append(rows)

    class Worker:
        def __init__(self, indices):
            self.indices = indices

        def submit(self, function, slot, params):
            assert function is fit._profile and params is nodes
            i = self.indices[slot]
            future = Future()
            future.set_result((i, deepcopy(profiles[i])))
            return future

    rows = [term for group in profiles for term in group]
    expected = fit.system(nodes, rows, True)
    for workers in (1, 2, 4, len(profiles)):
        pools = [Worker(range(i, len(profiles), workers)) for i in range(workers)]
        terms, blocks = fit._linearized(pools, len(profiles), nodes, len(rows))
        assert all(np.shares_memory(t.gram, blocks) for t, _, _ in terms)
        actual = fit.system(nodes, terms, True, blocks=blocks)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_equal(a, b)
    for mismatch in (-1, 1):
        with pytest.raises(ValueError, match="shot count"):
            fit._linearized(pools, len(profiles), nodes, len(rows) + mismatch)


def test_catch_resume_requires_same_sensors_stages_and_schedule(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fit_g1_catch as fit

    n = fit.CATCH_START
    steps = fit.catch.UPDATES
    sensor = dict(support_center=np.arange(30), support_waves=np.ones(10))
    initial = dict(support_sha256="source", stages=[dict(stage=i) for i in range(n)])
    parents = [*initial["stages"]]
    for i, count in enumerate(steps[:2]):
        parents.append(
            dict(stage=n + i, history=[dict(step=j) for j in range(count + 1)])
        )
    info = dict(
        timing=fit.catch.WINDOW.contract(),
        initial_support_sha256="source",
        stages=parents,
    )
    params = dict(sensor, support_waves=np.ones(11))
    values = [np.zeros(1) for _ in parents]
    monkeypatch.setattr(fit, "snapshots", lambda *_: (info, params, values))
    restored, saved = fit.resume(None, None, initial, sensor, steps)
    assert restored == parents and saved is values
    for other, observations, schedule in [
        (dict(initial, support_sha256="different"), sensor, steps),
        (dict(initial, stages=parents[1:n]), sensor, steps),
        (initial, dict(sensor, support_center=np.ones(30)), steps),
        (initial, sensor, steps[:2]),
        (initial, sensor, (1, *steps[1:])),
    ]:
        with pytest.raises(ValueError, match="earlier catch fit|update counts"):
            fit.resume(None, None, other, observations, schedule)
    info["stages"][-1]["history"][1]["step"] = 0
    with pytest.raises(ValueError, match="update counts"):
        fit.resume(None, None, initial, sensor, steps)


@pytest.mark.parametrize(
    "court", [False, True], indirect=True, ids=["sphere", "capsule"]
)
def test_deployed_tip_motion_matches_delayed_contact_history(court):
    from embodiedforge.basketball.finger_loads import LIFT, lift_loads
    from embodiedforge.basketball.motion import SPOTS, reference
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.tip_motion import metrics, velocities

    _, model = court
    delay = 7
    _, base = reference(model)
    applied = base[np.maximum(0, np.arange(len(base)) - delay)]
    shot = replay(model, SPOTS[5], applied_controls=applied)
    loads, patches = shot.hand_region_loads_n, shot.hand_patch_loads_n
    normal, slide, ratio, worst = velocities(
        model, shot.states, applied, loads, delay=delay, patches=patches
    )
    assert worst < 1e-10
    report = metrics(normal[LIFT], slide[LIFT], ratio[LIFT])
    expected = lift_loads(loads, delay, patches=patches)
    assert report["six_longest_ms"] == expected["tips"]["longest_ms"]
    assert report["combined"]["path_mm"] > 0
    broken = patches.copy()
    broken[LIFT.start + delay, 0, 0] += 0.01
    with pytest.raises(AssertionError):
        velocities(model, shot.states, applied, loads, delay=delay, patches=broken)


def test_lift_transition_preserves_readout_and_queued_entry(court, tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    import fit_g1_transition as trans
    import mujoco as mj
    from g1_ball_trials import delayed_lift
    from g1_lift_readout import encode, support_delta
    from g1_support_cases import OFFSETS
    from mujoco import rollout

    from embodiedforge.basketball.motion import reference
    from embodiedforge.runtime.hashing import file_sha256

    _, model = court
    win = grip.PREPARED_SUPPORT
    rng = np.random.default_rng(123468)
    weights = dict(
        support_center=np.zeros(win.width),
        support_projection=np.zeros((win.width + 1, 9)),
        support_waves=np.zeros((10, win.steps, 17)),
        support_residual_0=np.zeros((win.width + 1, 64)),
        support_residual_1=np.zeros((65, 64)),
        support_residual_2=np.zeros((65, 9)),
        center=np.zeros(grip.LIFT.width),
        projection=rng.normal(scale=0.004, size=(grip.LIFT.width + 1, 7)),
        waves=rng.normal(scale=0.0002, size=(10, grip.LIFT.steps, 17)),
    )
    weights["projection"][0] = [-1.4, 0.61, 0.90, 4, 1, 1, 1]
    weights["waves"][:, -1] = 0
    weights["support_waves"][0, : win.preset, 9] = 0.0006
    nodes = rng.normal(scale=0.0002, size=trans.SHAPE)
    new = dict(weights, waves=trans.transition(weights["waves"], nodes))
    assert not new["waves"][:, [0, -1]].any()
    assert not trans.directions()[: trans.ON].any()
    assert not trans.directions()[:, :12].any()
    with pytest.raises(ValueError, match="Incompatible"):
        trans.transition(weights["waves"], nodes[:, :-1])
    resets = [(0, 3), (4, 1), (7, 7), (10, 2)]
    lag, slot = np.array(resets).T
    q, base = reference(model)
    init = np.tile(np.r_[0.0, q, np.zeros(model.nv)], (len(lag), 1))
    init[:, 37:40] += OFFSETS[slot]
    data = mj.MjData(model)
    support = support_delta(np.zeros((len(lag), win.width)), weights)
    plain = delayed_lift(base, lag, None, support=support)
    xx = rollout.rollout(model, data, init, plain)[0]
    readings = grip.measure(
        xx[:, :, 8:37],
        first_step=1,
        sigma=trans.SIGMA,
        seed=[trans.SEED, 51],
        windows=grip.LIFT.windows,
    )
    expected = encode(readings, weights)
    assert np.max(abs(expected)) > 0.8
    delta = (expected @ new["waves"].reshape(10, -1)).reshape(len(lag), -1, 17)
    commands = delayed_lift(base, lag, delta, support=support)
    for j, (entry, u, signal) in enumerate(trans.starts(model, 51, resets, weights)):
        start = grip.LIFT.start + lag[j]
        np.testing.assert_array_equal(entry, xx[j, start - 1, 1:])
        np.testing.assert_array_equal(signal, expected[j])
        np.testing.assert_array_equal(commands[j, : start + 1], plain[j, : start + 1])
        target = (signal @ weights["waves"].reshape(10, -1)).reshape(-1, 17)
        u[:, 12:] += target * trans.gate()[:, None]
        u += trans.directions() @ (signal @ nodes)
        np.testing.assert_allclose(
            commands[j, start : start + grip.LIFT.steps], u, atol=2e-15, rtol=0
        )

    np.savez(tmp_path / "original.npz", **weights)
    np.save(tmp_path / "transition.npy", nodes)
    meta = dict(
        transition=dict(
            initial_lift_sha256=file_sha256(tmp_path / "original.npz"),
            nodes_sha256=file_sha256(tmp_path / "transition.npy"),
            ramp_steps=trans.RAMP,
            correction_step=trans.ON,
            gradient={"passed": True},
        )
    )
    trans.verify(tmp_path, meta, new)
    with pytest.raises(AssertionError):
        trans.verify(tmp_path, meta, dict(new, center=new["center"] + 1))
    with pytest.raises(AssertionError):
        trans.verify(tmp_path, meta, weights)
    np.save(tmp_path / "transition.npy", -nodes)
    with pytest.raises(ValueError, match="Incompatible"):
        trans.verify(tmp_path, meta, new)


def test_native_support_derivative_rejects_contact_switch_and_small_step_noise(
    monkeypatch,
):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_support_gradient import _native_derivative

    def slope(h):
        # Only the positive branch of the largest step changes contact.
        speed = {1e-6: 16.0, 3e-7: 4.0, 1e-7: 5.0, 3e-8: -42.0}[abs(h)]
        return h * speed, np.array([[int(h < 1e-6)]])

    center = np.ones((1, 1), dtype=int)
    result = _native_derivative(slope, center)
    assert result["step"] == 3e-7
    assert result["native"] == pytest.approx(4.0)
    assert [x["same_contacts"] for x in result["trials"]] == [False, True, True, True]
    with pytest.raises(ArithmeticError, match="contacts fixed"):
        _native_derivative(lambda h: (h, center - 1), center)
    with pytest.raises(ArithmeticError, match="Non-finite"):
        _native_derivative(lambda h: (np.nan, center), center)


def test_arm_pass_uses_feasible_midpoint_and_original_contact_limits(court):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    import g1_catch_cases as cases
    import g1_catch_loss as catch
    import mujoco as mj
    from g1_support_sensors import arm_gaps_mm, instrumented, tip_velocity
    from mujoco import rollout

    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import ARM_CAPSULES

    history = [np.zeros(catch.SHAPE) for _ in catch.FIRM_UPDATES]
    history[-1][~catch.FROZEN] = 0.001
    anchor = catch.anchor(len(history), history)
    np.testing.assert_array_equal(anchor, history[-1] * 0.5)
    # Once the arm constraint is active the next fit starts from it.
    assert catch.anchor(len(history) + 1, [*history, anchor]) is anchor
    with pytest.raises(ValueError, match="history"):
        catch.anchor(5, history[:-1])
    signals = np.array([[0.5, 0.7, 16, 1, 166, 0], [1.7, 0.7, 16, 0.2, 110, 0]])
    assert cases.score(signals, "housing").argmax() == 0
    assert cases.score(signals, "load").argmax() == 1

    source, _ = court
    (index, radius, resets), pads = list(cases.domains(len(history)))[27]
    assert index == 53 and radius == 1.5 and resets[10] == (10, -3, 2, -2)
    model = instrumented(source, index, radius, pads, motion=True, arms=True)
    q, u = reference(model)
    data = mj.MjData(model)
    initial = np.r_[0.0, q, np.zeros(model.nv)]
    states, sensor = rollout.rollout(model, data, initial, u[:220])
    gaps = arm_gaps_mm(sensor)[0]
    assert gaps.shape == (220, len(ARM_CAPSULES))
    assert tip_velocity(model, sensor).shape == (1, 220, 2, 3, 3)
    with pytest.raises(ValueError, match="Missing arm"):
        arm_gaps_mm(sensor[..., :-1])
    for tick in (0, 94, 169, 219):
        data.qpos[:] = states[0, tick - 1, 1 : 1 + model.nq] if tick else q
        mj.mj_fwdPosition(model, data)
        torso = model.geom("torso_collision").id
        distance = [
            mj.mj_geomDistance(model, data, torso, model.geom(name).id, 1.0, None)
            for name in ARM_CAPSULES
        ]
        np.testing.assert_allclose(
            gaps[tick], np.array(distance) * 1000, atol=1e-8, rtol=0
        )


@pytest.mark.parametrize("steps", [1, 5, 16])
def test_mapped_step_sparse_layout_and_numeric_zeros_on_reuse(steps):
    """Tangents change active set without changing their structural pattern."""
    ca = pytest.importorskip("casadi")
    pytest.importorskip("mujoco", minversion="3.10")
    from embodiedforge.basketball.contact_tangent import _StepMap

    x = ca.SX.sym("state", 5)
    ys = [
        ca.vertcat(x[2] * x[4], x[0] * x[1]),
        ca.vertcat(x[3] ** 2, x[1] * x[2], x[4]),
        ca.fmax(x[3], 0) ** 2,
    ]
    jacobians = [ca.jacobian(y, x) for y in ys]
    fn = ca.Function("sparse_steps", [x], [*jacobians, ca.vertcat(0, 0)])
    work = _StepMap(fn, (steps, 5), [2, 3, 1])
    rng = np.random.default_rng(4488)
    states = rng.normal(size=(steps, 5))
    states[:, 3] = np.abs(states[:, 3])
    # Preserve the destination and alternate nonzero, zero and negative entries.
    for values in (states, np.zeros_like(states), -states, states[::-1]):
        outputs = work.linearize(values)
        expected = [fn(row) for row in values]
        for j, result in enumerate(outputs):
            np.testing.assert_array_equal(
                result, np.stack([e[j].full() for e in expected])
            )
    inconsistent = ca.Function("bad_residual", [x], [*jacobians, ca.vertcat(0, 1)])
    with pytest.raises(ArithmeticError, match="equilibrium"):
        _StepMap(inconsistent, (steps, 5), (2, 3, 1)).linearize(states)


@pytest.mark.parametrize("damping", [0.0, 0.018])
def test_shared_contact_programs_bind_each_domain_at_execution(court, damping):
    """Alternate dynamics and active sets on one cached symbolic program."""
    pytest.importorskip("casadi")
    from g1_contact_trials import spec, trial_model
    from g1_contact_workers import local_factory
    from g1_support_cases import CORNERS

    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contact_tangent import ContactTangent
    from embodiedforge.basketball.motion import reference

    source, _ = court
    assert local_factory(ContactTangent, False) is ContactTangent
    make = local_factory(ContactTangent, True)
    checks = []
    for k, j in enumerate((10, 20)):
        sign = 1 - 2 * k
        shift = (sign * 1.48, 0.039 * sign, -0.037 * sign, 0.04 * sign, -0.035 * sign)
        profile = (*CORNERS[j][:-1], damping)
        model = trial_model(source, spec(profile), shift)
        sim = LaunchAdjoint(model)
        shared = make(sim, sliding=True, compact=True)
        single = ContactTangent(sim, sliding=True, compact=True)
        q, u = reference(model)
        if k == 0:
            q[36] -= 0.011
        trace = sim.forward(np.r_[q, np.zeros(model.nv)], u[:21])
        assert shared._needs_full(trace) == (k == 0)
        dx = np.random.default_rng(j).normal(size=(21, 29, 2))
        checks.append((shared, single, trace, dx))
    a, b = checks[0][0], checks[1][0]
    assert a._jacobian is b._jacobian
    for i in (0, 1, 0):
        shared, single, trace, u = checks[i]
        x, c = shared.push(trace, u)
        y, d = single.push(trace, u)
        np.testing.assert_allclose(x, y, atol=3e-8, rtol=3e-8)
        for one, other in ((c, d), (shared.measure(trace), single.measure(trace))):
            for key, value in vars(one).items():
                np.testing.assert_allclose(
                    value, getattr(other, key), atol=3e-8, rtol=3e-8
                )
    # Changes in rigid geometry must invalidate the program even when the
    # number of degrees of freedom and both contact pair lists stay equal.
    model.body("right_wrist_roll_link").pos[2] += 0.00025
    new = make(LaunchAdjoint(model), sliding=True, compact=True)
    assert new._jacobian is not b._jacobian


def test_recovery_uses_only_unfrozen_pitch_pulses_and_restores_inverse(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from g1_foot_load import END, FIELDS, START, WINDOW, summarize
    from g1_foot_loss import apply, controls
    from record_g1_response import inverse_policy

    from embodiedforge.basketball.motion import CUP_END
    from embodiedforge.basketball.policy import checkpoint
    from embodiedforge.basketball.recovery import PITCH
    from embodiedforge.runtime.hashing import file_sha256

    _, model = court
    actor = _actor(model)
    actor.enable_near_stance()
    actor.requires_grad_(False)
    actor.stance.fill_(0.4)
    actor.stance_near.fill_(0.7)
    actor.stance_sensor[0] = 0.55
    ref = tmp_path / "before-stance.json"
    ref.write_text(json.dumps(checkpoint(actor, model)))
    basis = controls(actor)
    assert basis.shape == (END - START, 29, 30)
    assert not basis[CUP_END - START :].any()
    weights = np.random.default_rng(39).normal(size=(4, 30))
    obs = torch.cat(
        (
            actor.base.new_tensor([[2.05, 0], [2.83, 0.03], [3.19, -0.07]]),
            actor.center.expand(3, -1),
        ),
        dim=1,
    )
    before = actor(obs)
    gain = actor.stance_factors(obs).numpy()
    apply(actor, weights)
    after = actor(obs)
    assert torch.equal(before[:, :WINDOW], after[:, :WINDOW])
    diff = (after - before).numpy()
    np.testing.assert_array_equal(np.flatnonzero(diff.any((0, 1))), PITCH)
    expected = np.einsum("tud,nd->ntu", basis, gain @ weights)
    np.testing.assert_allclose(
        diff[:, WINDOW:], expected[:, : CUP_END - START], atol=1e-14
    )
    with pytest.raises(ValueError, match="pulse"):
        apply(actor, weights[:, :-1])

    log = tmp_path / "foot-load.npz"
    table = np.zeros((2, 4, len(FIELDS)))
    np.savez(log, before=table, after=table, weights=np.stack((weights * 0, weights)))
    meta = dict(
        foot_load=dict(
            initial_sha256=file_sha256(ref),
            measurements_sha256=file_sha256(log),
            start_tick=START,
            fields=list(FIELDS),
            history=[{}, {}],
            before=summarize(table),
            after=summarize(table),
        )
    )
    restored = inverse_policy(model, tmp_path, actor, meta)
    assert torch.equal(before, restored(obs))
    actor.stance[0, 0] += 0.01
    with pytest.raises(ValueError, match="outside"):
        inverse_policy(model, tmp_path, actor, meta)


def test_foot_calibration_profiles_are_separate_and_keep_sole_extrema(court):
    pytest.importorskip("torch")
    from g1_foot_load import FIELDS, cases, domains, select, summarize

    assert len(domains()) == 96 and len(domains(full=True)) == 384
    offsets, lag, targets = cases(6)
    other, delays, extended = cases(6, full=True)
    assert not np.array_equal(offsets, other[: len(offsets)])
    assert set(lag) == {0, 10} and set(delays) == {0, 4, 7, 10}
    assert len(targets) == 64 and len(extended) == 160
    scores = np.ones((36, 15, len(FIELDS)))
    scores[35, 12, 0] = 0
    scores[23, 9, 1] = 0.25
    scores[14, 6, 4] = 2.0
    scores[2, 8, 10] = 4.5
    original = scores.copy()
    chosen = select(scores)
    assert 12 in chosen[35] and 9 in chosen[23] and 6 in chosen[14] and 8 in chosen[2]
    assert all(len(set(ids)) == 7 for ids in chosen.values())
    assert summarize(scores)["unloaded"] == 1
    np.testing.assert_array_equal(scores, original)
    for invalid in (scores[..., :-1], scores * np.nan):
        with pytest.raises(ValueError, match="stance"):
            select(invalid)


def test_recheck_adds_late_support_failures_without_forgetting_prior_ones(court):
    pytest.importorskip("torch")
    from g1_foot_load import FIELDS, START, extend_selection, recovery_rank, summarize

    scores = np.full((6, 9, len(FIELDS)), 25.0)
    scores[..., 2:4] = scores[..., 13:15] = START + 25
    scores[..., 4:6] = -0.1
    scores[0, 2, 4] = -0.005
    scores[1, 3, 5] = -0.012
    scores[1, 5, 1] = 8.0
    scores[3, 6, 0] = 0.0
    scores[3, 6, 4] = 0.008
    scores[4, 8, 1] = 0
    scores[4, 8, 3] = scores[4, 8, 14] = START
    scores[4, 8, 5] = 0.017
    choices = {0: [2], 1: [8], 5: [4]}
    prior = scores.copy()
    extended = extend_selection(choices, scores)
    assert extended == {0: [2], 1: [8, 3, 5], 5: [4], 3: [6]}
    assert extend_selection(choices, scores, 1) == {**choices, 3: [6]}
    assert extend_selection(extended, scores) == extended
    assert choices == {0: [2], 1: [8], 5: [4]}
    np.testing.assert_array_equal(scores, prior)
    before = summarize(scores)
    scores[3, 6, 0] = 21.0
    assert recovery_rank(summarize(scores)) < recovery_rank(before)
    scores[5, 7, 6] = 0.0
    assert recovery_rank(summarize(scores)) > recovery_rank(before)
    for invalid in (scores[:, :, :4], scores + np.nan):
        with pytest.raises(ValueError, match="recovery"):
            extend_selection(choices, invalid)


def test_foot_grid_keeps_early_and_late_unloads_and_delayed_clock(court):
    pytest.importorskip("torch")
    from evaluate_g1_foot_load import details
    from g1_foot_load import FIELDS, START, cases, domains

    from embodiedforge.basketball.scene import DT

    scores = np.full((384, 160, len(FIELDS)), 22.0)
    scores[340, 62, 0] = scores[340, 62, 1] = scores[8, 83, 1] = 0
    scores[340, 62, 2:4] = [269, START]
    scores[8, 83, 3] = START + 2
    scores[13, 19, 6] = 0
    scores[87, 19, 0] = 5
    summary = details(scores, START)
    assert summary["launches"] == 61440
    assert summary["unloaded"] == 2
    assert summary["before_adjustment"] == summary["early_unloaded"] == 1
    assert summary["under_10_n"] == 3
    right, left, both = summary["failures"]
    assert left["foot"] == "left" and right["foot"] == both["foot"] == "right"
    i, radius = domains(full=True)[340]
    offsets, lag, targets = cases(i, full=True)
    assert left["radius_offset_mm"] == radius and left["profile"] == i
    assert left["target_m"] == targets[62].tolist()
    assert left["offset_m"] == offsets[30].tolist()
    assert left["delay"] == lag[30] == 10
    assert left["time_s"] == pytest.approx((269 + 10) * DT)
    with pytest.raises(ValueError, match="complete native"):
        details(scores[:, :-1], START)
    scores[89, 117, 6] = np.nan
    with pytest.raises(ValueError, match="complete native"):
        details(scores, START)


def test_encoder_trim_folding_bounds_and_exact_earlier_snapshot(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from fit_g1_ball_inverse import restore_inverse, save_inverse
    from fit_g1_encoder_trim import CM_SCALE, install, prepare, train
    from g1_ball_trials import TRIAL

    from embodiedforge.basketball.ball_response import TRIM_CM, TRIM_GAIN
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    response = actor.ball_response
    with pytest.raises(ValueError, match="paired"):
        response.enable_encoder_trim()
    response.enable_pressure()
    response.enable_material()
    response.enable_forecast()
    response.enable_pressure_inverse()
    frozen = {name: x.clone() for name, x in actor.state_dict().items()}
    first = dict(epoch=2, inverse_sha256=save_inverse(actor, tmp_path, 2))
    rng = np.random.default_rng(845)
    rows = np.zeros((80, 4), dtype=TRIAL)
    rows["angles"] = actor.center.numpy() + rng.normal(0, 0.002, rows["angles"].shape)
    rows["nominal_angles"] = np.nan
    rows["shift"] = rng.normal(size=rows["shift"].shape)
    width = response.inverse[0].in_features
    labels = rng.normal(size=(*rows.shape, width + 2)).astype(np.float32)
    x, y, transforms = prepare(
        response, [(rows[:52], labels[:52]), (rows[52:], labels[52:])]
    )
    assert x.shape[0] == rows.size
    # The physical shift is an auxiliary target, never a sensor input.
    rows["shift"] *= -3
    other, changed, _ = prepare(response, [(rows, labels)])
    torch.testing.assert_close(x, other, atol=1e-5, rtol=1e-5)
    assert not torch.equal(y[:, -5:], changed[:, -5:])
    _, head = next(train(x, y, 1))
    install(actor, head, transforms)
    inputs = torch.from_numpy(labels.reshape(-1, width + 2)[:, :width]).double()
    offsets = torch.from_numpy(rows["angles"].reshape(-1, grip.WIDTH)) - actor.center
    expected = head(x)[:, :2].double() / CM_SCALE
    actual = response.trim(torch.cat((inputs, offsets), -1))
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-6)
    amount = torch.ones_like(inputs[:, :1])
    shift = response.trim_cm(inputs, offsets * 1e6, amount)
    assert shift.norm(dim=1).max() <= TRIM_GAIN * TRIM_CM
    assert not response.trim_cm(inputs, offsets, amount * 0).count_nonzero()
    for name, value in frozen.items():
        torch.testing.assert_close(actor.state_dict()[name], value, atol=0, rtol=0)
    last = dict(epoch=3, trim_epoch=1, inverse_sha256=save_inverse(actor, tmp_path, 3))
    path = tmp_path / "calibrated.json"
    path.write_text(json.dumps(checkpoint(actor, model)))
    restored = read_policy(model, path)
    for key, value in actor.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
    with pytest.raises(ValueError, match="trim snapshot"):
        restore_inverse(restored, tmp_path, {**first, "trim_epoch": 1})
    restore_inverse(restored, tmp_path, first)
    assert restored.ball_response.trim is None
    assert restored.state_dict().keys() == frozen.keys()
    restore_inverse(restored, tmp_path, last)
    for key, value in actor.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)


@pytest.mark.parametrize("court", [True], indirect=True, ids=["capsule"])
def test_middle_capsule_barrel_and_caps_have_native_force_and_slip_derivatives(court):
    """Exercise the short straight region even if the rollout skips it in 2 ms."""
    pytest.importorskip("casadi")
    from g1_contact_trials import NOMINAL
    from g1_pad_pressure import pressure_gaps
    from g1_support_sensors import arm_gaps_mm, instrumented_profile, tip_velocity

    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contact_tangent import GRIP_TIPS, ContactTangent
    from embodiedforge.basketball.hand_geometry import TIPS, contact_name
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import BALL_RADIUS

    source, _ = court
    model = instrumented_profile(
        source, NOMINAL, 0.0, np.zeros(4), motion=True, arms=True
    )
    initial, base = reference(model)
    sim = LaunchAdjoint(model)
    contact = ContactTangent(sim, sliding=True)
    g = model.geom(contact_name("right", "middle")).id
    b = model.geom("ball").id
    pad = list(TIPS).index("middle")
    grip_tip = GRIP_TIPS.index("middle")
    cmd = base[232:233]
    x = sim.forward(np.r_[initial, np.zeros(model.nv)], base[:233]).states[-2].copy()
    data = sim.data
    axis = data.geom_xmat[g].reshape(3, 3)[:, 2].copy()
    center = data.geom_xpos[g].copy()
    normal = x[36:39] - center
    normal -= axis * (normal @ axis)
    normal /= np.linalg.norm(normal)
    offsets = np.zeros((len(x), 2))
    offsets[36:39] = np.stack((axis, normal), axis=1)
    for distance in (-0.001, 0.00008, 0.001):
        x[36:39] = (
            center
            + (BALL_RADIUS + model.geom_size[g, 0] - 0.00042) * normal
            + distance * axis
        )
        trace = sim.forward(x, cmd)
        measured = contact.measure(trace)
        sensor = tip_velocity(model, data.sensordata)[1, grip_tip]
        assert np.isfinite(arm_gaps_mm(data.sensordata)).all()
        matched = [
            c
            for c in data.contact
            if g in c.geom and b in c.geom and c.efc_address >= 0
        ]
        assert len(matched) == 1
        pair = matched[0]
        row = pair.efc_address
        assert data.efc_force[row] > 1.0
        expected = (
            (1 if pair.geom[1] == b else -1)
            * pair.frame.reshape(3, 3)[1:].T
            @ data.efc_vel[row + 1 : row + 3]
        )
        np.testing.assert_allclose(sensor, expected, atol=1e-10)
        np.testing.assert_allclose(
            measured.slip_m_s[0, 1, grip_tip], expected, atol=1e-9
        )
        np.testing.assert_allclose(measured.tips_m[0, 1, pad], pair.dist, atol=1e-12)
        names = [
            contact_name("right", "index"),
            contact_name("right", "middle"),
            contact_name("left", "little"),
        ]
        positions = data.geom_xpos[[model.geom(n).id for n in names]]
        ball = data.geom_xpos[b]
        with pytest.raises(ValueError, match="middle axis"):
            pressure_gaps(model, names, positions, ball)
        gaps = pressure_gaps(model, names, positions, ball, middle_axis=axis)
        np.testing.assert_allclose(gaps[1], 1000 * pair.dist, atol=1e-9)
        for j in (0, 2):
            r = BALL_RADIUS + model.geom(names[j]).size[0]
            expected_mm = 1000 * (np.linalg.norm(positions[j] - ball) - r)
            np.testing.assert_allclose(gaps[j], expected_mm, atol=1e-9)
        np.testing.assert_allclose(
            measured.region_n[0, 1, pad], data.efc_force[row], rtol=1e-6
        )
        dx, di = contact.push(trace, np.zeros((*cmd.shape, 2)), initial=offsets)
        if abs(distance) < model.geom_size[g, 1]:
            assert abs(di.tips_m[0, 1, pad, 0]) < 1e-10
        else:
            assert abs(di.tips_m[0, 1, pad, 0]) > 1e-3
        for j in range(2):
            h = 2.0e-8
            a, c = [sim.forward(x + sign * h * offsets[:, j], cmd) for sign in (1, -1)]
            np.testing.assert_allclose(
                dx[-1, :, j],
                (a.states[-1] - c.states[-1]) / (2 * h),
                rtol=1e-4,
                atol=2e-5,
            )
            hi, lo = map(contact.measure, (a, c))
            for name, k in (("tips_m", pad), ("region_n", pad), ("slip_m_s", grip_tip)):
                actual = (getattr(hi, name) - getattr(lo, name)) / (2 * h)
                np.testing.assert_allclose(
                    getattr(di, name)[0, 1, k, ..., j],
                    actual[0, 1, k],
                    rtol=1e-4,
                    atol=2e-5,
                )


def test_interval_catch_preserves_the_accepted_onset_and_uses_one_span(court):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    import g1_catch_loss as catch

    levels = catch.levels(10, True, True, True)
    assert levels[:-1] == catch.levels(9, True, True)
    assert levels[-1] == catch.INTERVAL_LEVEL
    with pytest.raises(ValueError, match="ten"):
        catch.levels(10, True, False, True)
    assert catch.frozen(levels[-1])[:, : 7 * catch.UPPER].all()
    assert catch.SPAN == 75
    weak = np.ones(140)
    assert catch.shared_interval(weak) == 31
    weak[38] = 0.0
    assert catch.shared_interval(weak) == 39
    with pytest.raises(ValueError, match="Incomplete"):
        catch.shared_interval(weak[:113])
    weak[64] = np.nan
    with pytest.raises(ValueError, match="Incomplete"):
        catch.shared_interval(weak)


def test_wrist_pair_remeasures_the_incoming_state_and_chooses_peak(court):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from dataclasses import replace

    from audit_g1_wrist_clearance import (
        CASES,
        CLOCK_CASES,
        DELAY,
        WINDOW,
        replay,
        replay_clock,
    )

    source, _ = court
    w = WINDOW.width
    weights = dict(
        support_center=np.zeros(w),
        support_projection=np.zeros((w + 1, 9)),
        support_waves=np.zeros((10, WINDOW.steps, 17)),
    )
    for i, dims in enumerate(((w + 1, 64), (65, 64), (65, 9))):
        weights[f"support_residual_{i}"] = np.zeros(dims)
    trace, info = replay(source, [weights, weights], CASES[0])
    assert info["first_tick"] == WINDOW.start + DELAY
    assert info["stop_exclusive"] == grip.LIFT.start + DELAY
    for table in (trace.poses, trace.gap, trace.normal, trace.tips):
        np.testing.assert_array_equal(table[0], table[1])
        assert table.shape[1] == grip.LIFT.start - WINDOW.start
    normal = np.zeros_like(trace.normal)
    gap = np.ones_like(trace.gap)
    gap[1, 23] = 0.12
    pair = replace(trace, normal=normal, gap=gap)
    assert pair.focus == 23
    normal[0, 12] = 0.45
    normal[1, 6] = 1.6
    assert pair.focus == 6
    normal[0, 14] = 1.8
    assert pair.focus == 14
    assert pair.time_ms(14) == 2 * (pair.start + 14)
    assert replace(pair, factor=4).time_ms(14) == 0.5 * (pair.start + 14)
    with pytest.raises(ValueError, match="supported clock"):
        replay_clock(source, [weights, weights], CLOCK_CASES[0], factor=3)
    with pytest.raises(ValueError, match="right plate"):
        replay_clock(source, [weights, weights], CLOCK_CASES[0])


def test_substep_stance_roundtrip_limits_and_causal_motion(court, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from fit_g1_substep_stance import WEIGHT_LIMIT, install
    from g1_foot_load import WINDOW
    from g1_foot_loss import controls

    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.basketball.recovery import PITCH

    _, model = court
    actor = _actor(model)
    with pytest.raises(ValueError, match="detector"):
        actor.enable_substep_stance()
    actor.enable_near_stance()
    r = actor.ball_response
    r.enable_pressure()
    r.enable_material()
    r.enable_forecast()
    r.enable_pressure_inverse()
    r.enable_substep_correction()
    r.enable_substep_pulse(len(actor.base))
    actor.requires_grad_(False)
    r.substep_gate.weight.zero_()
    r.substep_gate.weight[0, 0] = 1
    r.substep_gate.bias.zero_()
    obs = torch.cat(
        (actor.base.new_tensor([[2.8, 0.01]]).repeat(2, 1), actor.center.repeat(2, 1)),
        dim=1,
    )
    obs[1, 2] += 1
    before = actor(obs)
    old_low, old_high = actor.command_bounds()
    values = np.random.default_rng(1521).uniform(-2, 2, (1, 30))
    install(actor, values)
    after = actor(obs)
    assert torch.equal(after[0], before[0])
    assert torch.equal(after[:, :WINDOW], before[:, :WINDOW])
    assert torch.count_nonzero(actor.substep_stance_delta()[:WINDOW]) == 0
    change = (after[1] - before[1]).numpy()
    np.testing.assert_array_equal(np.flatnonzero(change.any(0)), PITCH)
    basis = controls(actor)
    np.testing.assert_allclose(
        change[WINDOW:], (basis @ values[0])[: len(change) - WINDOW], atol=1e-14
    )
    lo, hi = actor.command_bounds()
    torch.testing.assert_close(lo - old_low, actor.substep_stance_delta().clamp_max(0))
    torch.testing.assert_close(hi - old_high, actor.substep_stance_delta().clamp_min(0))
    with pytest.raises(ValueError, match="pitch"):
        install(actor, np.full_like(values, WEIGHT_LIMIT + 0.01))
    dest = tmp_path / "checkpoint.json"
    dest.write_text(json.dumps(checkpoint(actor, model)))
    loaded = read_policy(model, tmp_path)
    torch.testing.assert_close(loaded(obs), after, atol=0, rtol=0)


def test_near_reach_is_bounded_causal_and_survives_checkpoint(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.adaptive import (
        _D_LIMIT,
        DRIVE_MODES,
        MAX_NEAR_REACH_M,
        RANGE,
    )
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    with pytest.raises(ValueError, match="calibrated"):
        actor.enable_near_reach(MAX_NEAR_REACH_M)
    response = actor.ball_response
    response.enable_pressure()
    response.enable_material()
    response.enable_forecast()
    response.enable_pressure_inverse()
    actor.requires_grad_(False)
    first = 2.6 - _D_LIMIT * RANGE
    last = 2.6 + _D_LIMIT * RANGE
    excess = actor.base.new_tensor([0, 0.003, 0.012, 0.022, 0.032, 0.065, 0.075, 0.21])
    proposed = torch.stack((first - excess, torch.full_like(excess, 0.019)), dim=1)
    old = actor.applied_aim(proposed)
    unchanged = actor.base.new_tensor(
        [[2.0, 0.0], [2.6, -0.03], [3.2, 0.05], [5.1, -0.005]]
    )
    normal = actor.applied_aim(unchanged)
    old_margin = actor.range_min
    actor.enable_near_reach(MAX_NEAR_REACH_M)
    assert actor.range_min == pytest.approx(old_margin - MAX_NEAR_REACH_M / RANGE)
    adjusted = actor.applied_aim(proposed)
    delta = old[:, 0] - adjusted[:, 0]
    expected = actor.base.new_tensor([0, 0, 0, 0.011, 0.032, 0.065, 0.075, 0.075])
    torch.testing.assert_close(delta, expected, atol=1.0e-13, rtol=0)
    torch.testing.assert_close(adjusted[:, 1], old[:, 1], atol=0, rtol=0)
    assert torch.equal(actor.applied_aim(unchanged), normal)
    assert normal[-1, 0] == pytest.approx(last)
    ramp = torch.linspace(first - 0.21, first + 0.05, 1024, dtype=actor.base.dtype)
    assert (actor.normalized_range(ramp).diff() >= -1e-12).all()
    # Enclose feedback and extrapolated pulses at the recovered endpoint.
    aim = torch.cat((proposed, unchanged))
    obs = torch.cat((aim, actor.center.repeat(len(aim), 1)), dim=1)
    commands = actor.commands_for_aim(obs, aim)
    low, high = actor.command_bounds()
    assert (commands >= low - 1.0e-10).all()
    assert (commands <= high + 1.0e-10).all()
    record = checkpoint(actor, model)
    dest = tmp_path / "checkpoint.json"
    dest.write_text(json.dumps(record))
    loaded = read_policy(model, tmp_path)
    assert torch.equal(loaded.applied_aim(proposed), adjusted)
    assert not loaded.near_reach.requires_grad
    for wrong in (
        [],
        [0],
        [-0.001],
        [0.076],
        [".075"],
        [True],
        [np.nan],
        [np.inf],
        [[0.03]],
    ):
        dest.write_text(json.dumps({**record, "near_reach": wrong}))
        with pytest.raises(ValueError, match="near reach"):
            read_policy(model, tmp_path)
    actor.reset_feedback(DRIVE_MODES)
    assert actor.near_reach is None
    assert actor.range_min == old_margin
    assert torch.equal(actor.applied_aim(proposed), old)


def _rise_parameters():
    from g1_lift_readout import SUPPORT_MODES

    from embodiedforge.basketball.lift_feedback import (
        CHANNELS,
        FEATURE_LIMITS,
        SUPPORT_HIDDEN,
    )

    w = grip.PREPARED_SUPPORT
    hidden = SUPPORT_HIDDEN
    return dict(
        support_center=np.zeros(w.width),
        support_projection=np.zeros((w.width + 1, SUPPORT_MODES - 1)),
        support_residual_0=np.zeros((w.width + 1, hidden)),
        support_residual_1=np.zeros((hidden + 1, hidden)),
        support_residual_2=np.zeros((hidden + 1, SUPPORT_MODES - 1)),
        support_waves=np.zeros((SUPPORT_MODES, w.steps, 17)),
        center=np.zeros(grip.EARLY_WIDTH),
        projection=np.zeros((grip.EARLY_WIDTH + 1, len(CHANNELS))),
        waves=np.zeros((len(FEATURE_LIMITS), grip.EARLY_STEPS, 17)),
    )


@pytest.mark.parametrize("court", [True], indirect=True)
def test_rise_motor_queue_and_substeps_match_from_reset(court):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from g1_rise import example, replay
    from g1_rise_design import PRE, STEPS, design, expand

    from embodiedforge.basketball.scene import DT

    source, _ = court
    model, trial = example(source, 7640)
    assert trial["delay"] == 10
    previous = _rise_parameters()
    matrix = design()
    assert matrix.shape[:2] == (88, 29)
    assert not matrix[0].any() and not matrix[-1].any()
    assert not matrix[:, :15].any()
    assert matrix[:PRE].any() and not design(early=False)[:PRE].any()
    nodes = np.random.default_rng(74).normal(0, 0.0004, (5, matrix.shape[-1]))
    updated = expand(previous, nodes)
    assert not previous["support_waves"].any()
    np.testing.assert_allclose(
        updated["support_waves"][0, -STEPS:],
        (matrix @ nodes[0])[:, 12:],
        atol=1e-15,
        rtol=0,
    )
    for factor in (1, 2, 4):
        a, b = replay(model, trial, [previous, updated], substeps=factor)
        assert model.opt.timestep == DT
        assert a.states.shape == b.states.shape == (80 * factor, 84)
        assert a.tips.shape == b.tips.shape == (80 * factor, 2, 3)
        assert np.max(abs(a.states - b.states)) > 1e-7
        assert 0 <= b.metrics["right_single_ms"] <= 160
    with pytest.raises(ValueError):
        expand(previous, nodes[:, :-1])


@pytest.mark.parametrize("court", [True], indirect=True)
def test_rise_cache_checks_initial_readings_and_uses_fresh_motion(court, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import mujoco as mj
    from g1_ball_trials import READINGS, adjusted, cached_readings, paired
    from g1_pad_trials import simulate
    from g1_rise import load_update
    from g1_rise_design import design, expand

    from embodiedforge.runtime.hashing import file_sha256

    source, _ = court
    previous = _rise_parameters()
    nodes = np.zeros((2, 5, design().shape[-1]))
    nodes[1, 0, 45] = 0.001
    updated = expand(previous, nodes[-1])
    initial = paired(source, 11, lift=previous)
    cache = {key: cached_readings(initial[key]) for key in READINGS.names}
    fresh = paired(source, 11, lift=updated)
    replay = adjusted(source, 11, initial, updated, readings=cache)
    np.testing.assert_array_equal(replay, fresh)
    for name in READINGS.names:
        assert np.max(np.abs(fresh[name] - initial[name])) > 0
    cache["angles"][1, -1] += 1
    with pytest.raises(ArithmeticError, match="own input"):
        adjusted(source, 11, initial, updated, readings=cache)
    extra = simulate(source, previous, 7, boundary=True)
    np.testing.assert_array_equal(
        simulate(source, updated, 7, boundary=True),
        simulate(source, updated, 7, boundary=True, previous=extra),
    )
    with pytest.raises(ValueError, match="reset"):
        simulate(source, updated, 8, boundary=True, previous=extra)
    np.savez(tmp_path / "previous.npz", **previous)
    np.savez(tmp_path / "lift.npz", **updated)
    np.save(tmp_path / "nodes.npy", nodes)
    info = dict(
        kind="g1-rise-experiment",
        deployment=False,
        court_sha256=file_sha256(source),
        mujoco=mj.__version__,
        support_timing=grip.PREPARED_SUPPORT.contract(),
        timing=grip.lift_contract(),
        before_sha256=file_sha256(tmp_path / "previous.npz"),
        lift_sha256=file_sha256(tmp_path / "lift.npz"),
        nodes_sha256=file_sha256(tmp_path / "nodes.npy"),
        history=[dict(update=1)],
    )
    path = tmp_path / "run.json"
    path.write_text(json.dumps(info))
    load_update(tmp_path, source, info["before_sha256"])
    nodes[1, 0, 45] = 0.0004
    np.save(tmp_path / "nodes.npy", nodes)
    info["nodes_sha256"] = file_sha256(tmp_path / "nodes.npy")
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="last saved update"):
        load_update(tmp_path, source, info["before_sha256"])


@pytest.mark.parametrize("court", [True], indirect=True)
@pytest.mark.parametrize("factor", [1, 4])
def test_rise_audit_uses_pre_step_loads_and_the_delayed_motor_window(court, factor):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import audit_g1_rise as audit
    import g1_rise_cases as cases
    from g1_rise_design import design, expand
    from g1_support_sensors import GROUPS, TIPS, patch_forces, tip_motion

    from embodiedforge.basketball.finger_loads import LIFT, RISE, rise_loads
    from embodiedforge.basketball.hand_geometry import PATCHES
    from embodiedforge.basketball.scene import DT

    source, _ = court
    previous = _rise_parameters()
    nodes = np.random.default_rng(75).normal(0, 0.0006, (5, design().shape[-1]))
    updated = expand(previous, nodes)
    trial = cases.corner(5, 1.5)
    before, after = audit.paired(source, trial, [previous, updated], factor)
    model, init, base, first = cases.setup(
        source, trial, previous, factor, sensors=True
    )
    assert len(np.unique(trial.delay)) > 1
    for weights, measured in ((previous, before), (updated, after)):
        _, _, sensors, _ = cases.run(model, init, base, trial, first, weights, factor)
        forces = patch_forces(sensors)
        for j in (0, len(trial.delay) - 1):
            lag = int(trial.delay[j])
            digits = forces[j, ..., : len(PATCHES)] @ GROUPS
            expected = rise_loads(digits, lag, substeps=factor)
            assert expected == {name: measured[name][j] for name in expected}
            tip = forces[j, (LIFT.start + lag) * factor : (LIFT.stop + lag) * factor][
                ..., TIPS
            ]
            scores = [
                np.min(tip[i : i + 75 * factor])
                for i in range(len(tip) - 75 * factor + 1)
            ]
            assert measured["best_150ms_floor_n"][j] == max(scores)
            interval = slice((RISE.start + lag) * factor, (RISE.stop + lag) * factor)
            velocity_m_s, _ = tip_motion(model, sensors[j, interval])
            distance_m = np.linalg.norm(velocity_m_s, axis=-1) * (DT / factor)
            loaded = forces[j, interval][..., TIPS] > 0.1
            path_mm = np.sum(distance_m * loaded, axis=0) * 1000
            assert measured["max_loaded_travel_mm"][j] == pytest.approx(path_mm.max())
    assert np.max(abs(after["peak_demand"] - before["peak_demand"])) > 0
    with pytest.raises(ValueError, match="groups"):
        list(audit.groups([], "varied", count=2))


@pytest.mark.parametrize("court", [True], indirect=True)
def test_rise_progress_replays_native_steps_and_rejects_stale_epochs(court):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import audit_g1_rise as audit
    import g1_rise_cases as cases
    import record_g1_rise as progress
    from g1_rise_design import design, expand

    source, _ = court
    previous = _rise_parameters()
    n = design().shape[-1]
    nodes = np.random.default_rng(128).normal(0, 0.0008, (5, n))
    updated = expand(previous, nodes)
    trial = cases.corner(44, -1.5)
    slots = [len(trial.delay) - 1, 0]
    factor = progress.substeps({"substeps": 1}, {"substeps": 2})
    assert factor == 2 and progress.substeps({"substeps": 4}, {}) == 4
    for bad in (False, True, 0, 3, 1.0, "4", None):
        with pytest.raises(ValueError, match="clock"):
            progress.substeps({}, {"substeps": bad})
    for selection in ([], [0, 0], [False], [-1], [len(trial.delay)]):
        with pytest.raises(ValueError, match="slots"):
            next(progress.replay(source, trial, selection, [previous]))
    weights = [previous, expand(previous, nodes * 0.5), updated]
    frames = progress.measure(source, trial, slots, weights, factor=factor)
    assert frames.shape == (len(weights), len(slots))
    expected = audit.paired(source, trial, [previous, updated], factor)
    for i, readings in zip((0, -1), expected, strict=True):
        for name, value in readings.items():
            np.testing.assert_allclose(frames[name][i], value[slots], atol=1e-9)
    stats = dict(
        update=1,
        min_guard_mm=frames["min_guard_mm"][-1].min(),
        max_rise_demand=frames["peak_demand"][-1].max(),
        mean_right_single_ms=frames["right_single_ms"][-1].mean(),
    )
    fit = dict(shots=len(slots), history=[stats])
    assert [s["update"] for s in progress.epochs(frames, fit)] == [None, 0, 1]
    with pytest.raises(ValueError, match="Incomplete"):
        progress.epochs(frames[:-1], fit)
    with pytest.raises(ValueError, match="Incomplete"):
        progress.epochs(frames, dict(fit, history=[dict(stats, update=2)]))
    stale = frames.copy()
    stale["right_single_ms"][-1, 0] += 1.0
    with pytest.raises(AssertionError):
        progress.epochs(stale, fit)
    stale["right_single_ms"][0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        progress.epochs(stale, fit)


@pytest.mark.parametrize("court", [True], indirect=True)
def test_rise_timeline_holds_the_same_two_poses_for_each_update(court):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("PIL")
    from types import SimpleNamespace

    from g1_rise_design import PRE, STEPS
    from render_g1_rise_progress import schedule, timeline

    wrist, finger = 4, PRE + 17
    clips = dict(
        wrist=SimpleNamespace(focus=wrist), finger=SimpleNamespace(focus=finger)
    )
    for count in (3, 7, 21):
        stream = list(schedule(count, wrist, finger))
        chapters, length = timeline(count, clips)
        assert length == sum(x[-1] for x in stream)
        assert all(0 <= c["frame"] < length for c in chapters)
        assert {c["index"] for c in chapters} == set(range(count))
        for j in range(count):
            steps = [(a, b, mode) for i, a, b, mode, _ in stream if i == j]
            if j in (0, 1, count - 1):
                assert [(a, b) for a, b, mode in steps if mode == 0] == [
                    (k, k) for k in range(STEPS)
                ]
            else:
                assert steps == [(wrist, finger, 2)]
    for args in ((2, wrist, finger), (3, STEPS, finger), (3, 4, PRE - 1)):
        with pytest.raises(ValueError, match="schedule"):
            list(schedule(*args))


@pytest.mark.parametrize("court", [True], indirect=True)
def test_handoff_is_fixed_at_the_queue_and_preserves_pickup(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.adaptive import HANDOFF_LIMIT_RAD, HANDOFF_STEPS
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    wave = np.zeros((HANDOFF_STEPS, 14))
    wave[0, 2] = -HANDOFF_LIMIT_RAD
    wave[-1, 9] = HANDOFF_LIMIT_RAD
    with pytest.raises(ValueError, match="support"):
        actor.install_handoff_wave(wave)
    actor.enable_support_feedback(grip.PREPARED_SUPPORT)
    actor.requires_grad_(False)
    targets = actor.base.new_tensor([[2.0, 0.03], [3.2, -0.04]])
    encoders = torch.cat((actor.center, actor.center + 0.002), dim=0)
    obs = torch.cat((targets, encoders), dim=1)
    before = actor(obs)
    pickup = actor.support_delta(encoders[:, : actor.support_window.width])
    lo, hi = actor.command_bounds()
    old = checkpoint(actor, model)
    assert "handoff_wave" not in old
    actor.install_handoff_wave(wave)
    delta = torch.zeros_like(actor.base)
    delta[:HANDOFF_STEPS, 15:] = torch.from_numpy(wave)
    torch.testing.assert_close(actor(obs), before + delta, rtol=0, atol=1e-14)
    assert torch.equal(
        actor.support_delta(encoders[:, : actor.support_window.width]), pickup
    )
    new_lo, new_hi = actor.command_bounds()
    torch.testing.assert_close(new_lo, lo + delta)
    torch.testing.assert_close(new_hi, hi + delta)
    record = checkpoint(actor, model)
    dest = tmp_path / "checkpoint.json"
    dest.write_text(json.dumps(record))
    loaded = read_policy(model, tmp_path)
    assert not loaded.handoff_wave.requires_grad
    assert torch.equal(loaded(obs), actor(obs))
    for value in (np.nan, np.inf, HANDOFF_LIMIT_RAD + 1e-6, -HANDOFF_LIMIT_RAD - 1e-6):
        error = wave.copy()
        error[5, 5] = value
        dest.write_text(json.dumps(dict(record, handoff_wave=error.tolist())))
        with pytest.raises(ValueError, match="handoff pulse"):
            read_policy(model, tmp_path)
    with pytest.raises(ValueError, match="handoff pulse"):
        actor.install_handoff_wave(wave[:-1])
    actor.reset_feedback(actor.origin.shape[1])
    assert actor.handoff_wave is None


@pytest.mark.parametrize("court", [True], indirect=True)
def test_entry_wave_uses_frozen_margin_and_bounds_the_release(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.adaptive import (
        ENTRY_BAND_MM,
        ENTRY_LIMIT_RAD,
        ENTRY_STOP,
        MAX_NEAR_REACH_M,
    )
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _actor(model)
    wave = np.zeros((len(actor.base), 7))
    wave[2, 0] = ENTRY_LIMIT_RAD
    wave[35, 5] = -0.03
    with pytest.raises(ValueError, match="calibrated"):
        actor.install_entry_wave(wave)
    response = actor.ball_response
    response.enable_pressure()
    response.enable_material()
    response.enable_forecast()
    response.enable_clearance()
    response.enable_pressure_inverse()
    actor.enable_near_reach(MAX_NEAR_REACH_M)
    actor.requires_grad_(False)
    low, high = ENTRY_BAND_MM
    margins = actor.base.new_tensor([high + 1, high, (low + high) * 0.5, low, low - 1])
    torch.testing.assert_close(
        actor.entry_amount(margins), actor.base.new_tensor([0, 0, 0.5, 1, 1])
    )
    obs = torch.cat((actor.base.new_tensor([[2.0, 0.03]]), actor.center), 1)
    response.clearance[-1].weight.zero_()
    before = []
    for value in margins:
        response.clearance[-1].bias.fill_(value)
        before.append((actor(obs), actor.corrected_aim(obs)))
    lo, hi = actor.command_bounds()
    actor.install_entry_wave(wave)
    new_low, new_high = actor.command_bounds()
    delta = torch.nn.functional.pad(actor.entry_wave, (22, 0))
    torch.testing.assert_close(new_low, lo + delta.clamp_max(0))
    torch.testing.assert_close(new_high, hi + delta.clamp_min(0))
    for i, value in enumerate(margins):
        response.clearance[-1].bias.fill_(value)
        assert torch.equal(actor.corrected_aim(obs), before[i][1])
        result = actor(obs)
        if value >= high:
            assert torch.equal(result, before[i][0])
        expected = before[i][0] + actor.entry_amount(value) * delta
        torch.testing.assert_close(result, expected, rtol=0, atol=1e-14)
    record = checkpoint(actor, model)
    dest = tmp_path / "checkpoint.json"
    dest.write_text(json.dumps(record))
    loaded = read_policy(model, tmp_path)
    assert not loaded.entry_wave.requires_grad
    assert torch.equal(loaded(obs), actor(obs))
    for index, joint, value in (
        (2, 4, 1e-5),
        (ENTRY_STOP, 6, 1e-5),
        (25, 0, -ENTRY_LIMIT_RAD - 1e-6),
        (0, 6, np.nan),
    ):
        bad = wave.copy()
        bad[index, joint] = value
        dest.write_text(json.dumps(dict(record, entry_wave=bad.tolist())))
        with pytest.raises(ValueError, match="entry pulse"):
            read_policy(model, tmp_path)


@pytest.mark.parametrize("court", [True], indirect=True)
def test_prepared_support_uses_fresh_second_decision_and_preserves_preset(
    court, tmp_path
):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import audit_g1_rise as audit
    import g1_prepared_support as early
    import g1_rise_cases as cases
    import mujoco as mj
    from g1_ball_trials import READINGS, adjusted, cached_readings, paired
    from g1_pad_trials import simulate
    from g1_rise import check_waves
    from g1_rise_design import design, expand

    from embodiedforge.runtime.hashing import file_sha256

    source, _ = court
    before = _rise_parameters()
    matrix = early.design()
    assert matrix.shape[:2] == (104, 29)
    assert not matrix[:8].any() and matrix[8].any()
    assert not matrix[:, :15].any()
    z = np.zeros((len(before["support_waves"]), matrix.shape[-1]))
    z[0, 21] = 0.002
    rise = np.zeros((2, 5, design().shape[-1]))
    rise[-1, 0, 22] = 0.001
    after = early.combine(before, z, rise[-1], 0.68)
    early.check_pair(before, after)
    with pytest.raises(ValueError, match="before the rise"):
        check_waves(before, after)
    for tick, joint in ((4, 6), (18, 1), (183, 15)):
        waves = after["support_waves"].copy()
        waves[0, tick, joint] = 0.01
        with pytest.raises(ValueError):
            early.check_pair(before, dict(after, support_waves=waves))
    for nodes, gain in ((z, 0), (z, 1.01), (z[:1], 0.68), (z + 0.03, 0.68)):
        with pytest.raises(ValueError):
            early.combine(before, nodes, rise[-1], gain)
    row = paired(source, 11, lift=before)
    fresh = paired(source, 11, lift=after)
    early.check_reset(fresh, row)
    subset = [len(row) - 1, 0, 12]
    for nominal in (False, True):
        probe = cases.paired_group(row, 11, nominal=nominal)
        _, _, _, measured = cases.tail_inputs(source, probe, subset, after, factor=1)
        key = "nominal_angles" if nominal else "angles"
        np.testing.assert_array_equal(measured, fresh[key][subset])
    for key in READINGS.names:
        assert np.any(
            fresh[key][:, : grip.EARLY_WIDTH] != row[key][:, : grip.EARLY_WIDTH]
        )
    cache = {key: cached_readings(row[key]) for key in READINGS.names}
    with pytest.raises(ArithmeticError, match="own input"):
        adjusted(source, 11, row, after, readings=cache)
    raw = simulate(source, before, 7, boundary=True)
    test = simulate(source, after, 7, boundary=True, prepared=True, previous=raw)
    np.testing.assert_array_equal(test, simulate(source, after, 7, boundary=True))
    raw["angles"][0, 0] += 0.1
    with pytest.raises(ValueError, match="reset"):
        early.check_reset(test, raw)
    trial = cases.corner(11, 1.5)
    with pytest.raises(ArithmeticError, match="own decision"):
        audit.paired(source, trial, [before, after], 2)
    current = audit.paired(source, trial, [before, after], 2, prepared=True)[1]
    m, initial, base, obs = cases.setup(source, trial, after, 2, sensors=True)
    ctrl, path, sensors, _ = cases.run(m, initial, base, trial, obs, after, 2)
    reference = audit.metrics(m, trial.delay, ctrl, path, sensors, 2, start=36)
    for k, v in current.items():
        np.testing.assert_array_equal(v, reference[k])
    import record_g1_prepared as progress

    slots = [len(trial.delay) - 1, 1]
    _, u, trajectory, observed = cases.tail_inputs(
        source, trial, slots, after, factor=2
    )
    np.testing.assert_array_equal(u, ctrl[slots])
    np.testing.assert_array_equal(trajectory, path[slots])
    np.testing.assert_array_equal(observed, obs[slots])
    for bad in ([], [0, 0], [True], [-1], [len(trial.delay)]):
        with pytest.raises(ValueError, match="slots"):
            next(progress.replay(source, trial, bad, [before], factor=2))
    metrics = progress.measure(source, trial, slots, [before, before, after], factor=2)
    for key, value in reference.items():
        np.testing.assert_allclose(metrics[key][-1], value[slots], atol=1e-9)
    assert metrics["early_max_drift_mm"][1].max() == 0
    assert metrics["early_max_drift_mm"][-1].max() > 0

    def stats(row):
        return {
            k.removeprefix("early_"): float(
                row[k].min() if k.startswith("early_min") else row[k].max()
            )
            for k in row.dtype.names
            if k.startswith("early_")
        }

    fit = dict(
        shots=len(slots),
        initial=stats(metrics[1]),
        history=[dict(update=1, **stats(metrics[-1]))],
    )
    assert [r["update"] for r in progress.epochs(metrics, fit)] == [None, 0, 1]
    with pytest.raises(ValueError, match="Incomplete"):
        progress.epochs(metrics[1:], fit)
    metrics["early_peak_demand"][-1] += 1
    with pytest.raises(AssertionError, match="peak_demand"):
        progress.epochs(metrics, fit)

    support = tmp_path / "support"
    late = tmp_path / "late"
    target = tmp_path / "both"
    support.mkdir()
    late.mkdir()
    np.savez(late / "previous.npz", **before)
    np.savez(late / "lift.npz", **expand(before, rise[-1]))
    np.save(late / "nodes.npy", rise)
    np.save(support / "nodes.npy", z)
    digest = file_sha256(late / "previous.npz")
    common = dict(
        deployment=False,
        mujoco=mj.__version__,
        before_sha256=digest,
        court_sha256=file_sha256(source),
        support_timing=grip.PREPARED_SUPPORT.contract(),
        history=[dict(update=1)],
    )
    (late / "run.json").write_text(
        json.dumps(
            dict(
                common,
                kind="g1-rise-experiment",
                timing=grip.lift_contract(),
                teacher_policy_sha256="a" * 64,
                pairs_sha256="b" * 64,
                nodes_sha256=file_sha256(late / "nodes.npy"),
                lift_sha256=file_sha256(late / "lift.npz"),
            )
        )
    )
    (support / "run.json").write_text(
        json.dumps(
            dict(
                common,
                kind="g1-early-support",
                nodes_sha256=file_sha256(support / "nodes.npy"),
            )
        )
    )
    fitted = json.loads((support / "run.json").read_bytes())
    for fields in (
        {"pairs_sha256": "c" * 64},
        {"rise_run_sha256": "c" * 64},
        {"updates_sha256": "c" * 64},
    ):
        (support / "run.json").write_text(json.dumps({**fitted, **fields}))
        with pytest.raises(ValueError, match="matching early"):
            early.compose(source, support, late, target, gain=0.68)
        assert not target.exists()
    (support / "run.json").write_text(json.dumps(fitted))
    early.compose(source, support, late, target, gain=0.68)
    (_, loaded), record = early.load_prepared(target, source, digest)
    np.testing.assert_array_equal(loaded["support_waves"], after["support_waves"])

    import record_g1_rise_tail as tail
    from g1_rise_design import tail_design

    fit = dict(shots=2, cases=[dict(slots=slots)], history=[dict(update=1)])
    correction = np.zeros((2, 5, tail_design().shape[-1]))
    correction[1, 0, 1] = 0.003
    refined = tmp_path / "tail"
    early.save_tail(
        target,
        refined,
        source,
        before,
        record,
        file_sha256(target / "run.json"),
        correction,
        fit,
    )
    weights, config = tail.snapshots(refined, source, digest)
    assert len(weights) == 3
    np.testing.assert_array_equal(weights[1]["support_waves"], loaded["support_waves"])
    records = tail.measure(source, trial, slots, weights, factor=2)
    np.testing.assert_array_equal(
        records[1]["best_150ms_floor_n"], records[2]["best_150ms_floor_n"]
    )
    assert records[-1]["max_ball_shift_mm"].max() > 0
    assert np.all(records["tail_peak_demand"] <= records["peak_demand"])
    assert np.all(records["wrist_demand"] <= records["tail_peak_demand"])
    assert np.all(records["shoulder_demand"] <= records["tail_peak_demand"])

    def expected(frame):
        return dict(
            tail_peak_demand=frame["tail_peak_demand"].max(),
            mean_right_single_ms=frame["right_single_ms"].mean(),
            mean_right_ring_only_ms=frame["right_ring_only_ms"].mean(),
            max_ball_shift_mm=frame["max_ball_shift_mm"].max(),
        )

    fit["initial"] = expected(records[1])
    fit["history"][0].update(expected(records[2]))
    assert [q["update"] for q in tail.epochs(records, fit)] == [None, 0, 1]
    fit["initial"]["tail_peak_demand"] -= 0.02
    with pytest.raises(AssertionError, match="tail_peak_demand"):
        tail.epochs(records, fit)
    config["tail"]["frozen_until"] -= 1
    (refined / "run.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="parent"):
        early.load_prepared(refined, source, digest)
    with pytest.raises(ValueError, match="Mismatched"):
        early.load_prepared(target, source, "wrong")
    (target / "run.json").write_text(json.dumps(dict(record, gain=0.30)))
    with pytest.raises(ValueError, match="reconstruction"):
        early.load_prepared(target, source, digest)


def test_rise_guide_profiles_include_delayed_nominal_and_variable_rubber(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from fit_g1_pad_pressure import CORNERS, rise_guide_profiles

    trials = list(rise_guide_profiles())
    assert len(trials) == 8
    assert {shift[0] for _, shift, _ in trials} == {-1.5, 0.0, 1.5}
    assert {sign for _, _, (_, sign, _) in trials} == {-1, 1}
    assert {d for _, _, (_, _, queue) in trials for d in queue} == {0, 4, 7, 10}
    assert any(
        np.array_equal(profile, CORNERS[79])
        and not any(shift)
        and goal == (3.2, 1, (0, 4))
        for profile, shift, goal in trials
    )
    assert all(max(abs(v) for v in shift[1:]) <= 0.04 for _, shift, _ in trials)


def test_prepared_film_selection_keeps_the_weakest_native_sample(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("PIL")
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from render_g1_prepared import interval, schedule

    tips = np.zeros((135 * 4, 2, 3))
    tips[111:411] = 1
    tips[266, 0, 1] = 0.42
    assert interval(tips, 4) == (111, 266, 0, 1)
    clips = {
        k: SimpleNamespace(factor=4, tips=tips[None], focus=266)
        for k in ["finger", "wrist"]
    }
    frames = list(schedule(5, clips))
    assert [j for key, j, *_ in frames if key == "train"] == list(range(5))
    assert {key for key, j, t, m, h in frames if t == 266 and m == 2} == {
        "wrist",
        "finger",
        "train",
    }
    assert all(t < 540 for _, _, t, _, _ in frames)


def test_early_support_bounded_direction_handles_coupled_limits(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from fit_g1_early_support import LIMIT, bounded_direction, bounded_trial

    rng = np.random.default_rng(93751)
    for size in (1, 3, 12, 19):
        for count in (0, 1, size // 2, size):
            a = rng.standard_normal((size, size))
            h = a.T @ a + np.eye(size) * 0.1
            z, optimum = rng.uniform(-LIMIT, LIMIT, (2, size))
            z[0] = LIMIT
            optimum[:count] = rng.choice([-LIMIT, LIMIT], size=count)
            # Choose a gradient whose known KKT solution has both free
            # coordinates and a prescribed set of binding constraints.
            g = -h @ (optimum - z)
            g[:count] -= optimum[:count] * rng.uniform(0.01, 1, count)
            direction = bounded_direction(h, g, z[None])
            trial = bounded_trial(z[None], direction)
            assert trial.shape == (1, size)
            assert np.abs(z + trial).max() <= LIMIT
            np.testing.assert_allclose((z + trial)[0], optimum, atol=2e-13, rtol=0)
    with pytest.raises(ValueError, match="initial support"):
        bounded_direction(np.eye(1), np.zeros(1), np.array([1.0]))


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_early_support_continuous_span_keeps_the_weakest_sample(monkeypatch, factor):
    pytest.importorskip("mujoco")
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_early_loss import best_floor, support_span

    # Even a single unloaded integration step matters between motor updates.
    f = np.ones((104 * factor, 2, 3))
    f[: 16 * factor, 0, 0] = 0.12
    f[79 * factor - 1, 1, 0] = 0
    assert f[support_span(f, factor)].min() == 0
    z = support_span(f, factor, continuous=True)
    assert z.stop - z.start == 75 * factor
    assert f[z].min() == best_floor(f, factor) == 0.12
    f[79 * factor - 1, 1, 0] = 0.9
    assert f[support_span(f, factor, continuous=True)].min() == 0.9


@pytest.mark.parametrize("court", [True], indirect=True)
@pytest.mark.parametrize("factor", [1, 2, 4])
def test_early_screen_preserves_full_noise_and_motor_delay(court, factor):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import g1_rise_cases as cases
    import screen_g1_prepared as screen
    from g1_pad_trials import simulate
    from g1_prepared_support import WINDOW
    from g1_support_sensors import TIPS, effort_ratio, patch_forces
    from record_g1_prepared import measure_step

    source, _ = court
    old = _rise_parameters()
    item = dict(kind="supplement", profile=8205, boundary=True, substeps=1)
    rows = simulate(source, old, 8205, boundary=True)
    trial = cases.training_trial(None, item)
    first = rows["angles"][:, : WINDOW.width]
    for field, arr in (
        ("offset", trial.positions),
        ("target", trial.targets),
        ("lag", trial.delay),
    ):
        np.testing.assert_array_equal(rows[field], arr)
    for options in ({"profile": -1}, {"boundary": 2}):
        with pytest.raises(ValueError, match="supplementary"):
            cases.training_trial(None, {**item, **options})
    stats = screen.measure(source, trial, first, old, factor=factor)
    for supplied in (first, None):
        slots = [17, 1, 26]
        subset = screen.measure(
            source, trial, supplied, old, factor=factor, slots=slots
        )
        np.testing.assert_array_equal(subset, stats[slots])
    for bad in ([28], [], [12, 12]):
        with pytest.raises(ValueError, match="slots"):
            screen.measure(source, trial, first, old, slots=bad)
    if factor == 1:
        corrupt = first.copy()
        corrupt[17, 0] += 0.00001
        with pytest.raises(AssertionError):
            screen.measure(source, trial, corrupt, old)
        with pytest.raises(ValueError, match="physics steps"):
            screen.measure(source, trial, first, old, factor=True)
    m, init, base, angles = cases.setup(source, trial, old, factor, sensors=True)
    if factor != 1:
        assert not np.array_equal(angles[:, : WINDOW.width], first)
    u, x, y, _ = cases.run(m, init, base, trial, angles, old, factor)
    fields, _, _ = measure_step(m, trial.delay, u, x, y, factor)
    from audit_g1_rise import metrics as full_metrics

    full = full_metrics(m, trial.delay, u, x, y, factor, start=WINDOW.start)
    extended = screen.measure(
        source, trial, first, old, factor=factor, through_rise=True
    )
    for key in set(full).intersection(extended.dtype.names):
        np.testing.assert_array_equal(extended[key], full[key], err_msg=key)
    np.testing.assert_array_equal(
        extended["early_tip_floor_n"], stats["early_tip_floor_n"]
    )
    subset = screen.measure(
        source, trial, None, old, factor=factor, slots=slots, through_rise=True
    )
    np.testing.assert_array_equal(extended[slots], subset)
    i = np.arange(len(rows))[:, None]
    tick = ((extended["tail_tick"] + trial.delay) * factor + extended["tail_substep"])[
        :, None
    ]
    d = effort_ratio(m, x[i, tick - 1], u[i, tick // factor])[:, 0]
    np.testing.assert_array_equal(
        d[i[:, 0], extended["tail_motor"]], extended["tail_peak_demand"]
    )
    np.testing.assert_array_equal(
        patch_forces(y[i, tick])[:, 0][..., TIPS], extended["tail_tips_n"]
    )
    for k in ("min_guard_mm", "peak_guard_n", "peak_demand", "tip_floor_n"):
        a = k if k != "tip_floor_n" else "early_" + k
        np.testing.assert_array_equal(stats[a], fields["early_" + k])
    ix = np.arange(len(rows))[:, None]
    assert np.all(stats["peak_substep"] < factor)
    t = ((stats["peak_tick"] + trial.delay) * factor + stats["peak_substep"])[:, None]
    d = effort_ratio(m, x[ix, t - 1], u[ix, t // factor])[:, 0]
    np.testing.assert_array_equal(d[ix[:, 0], stats["motor"]], stats["peak_demand"])
    np.testing.assert_array_equal(
        patch_forces(y[ix, t])[:, 0][..., TIPS], stats["tips_at_peak_n"]
    )


@pytest.mark.parametrize("court", [True], indirect=True)
@pytest.mark.parametrize("factor", [1, 2, 4])
def test_guarded_lift_recomputes_delayed_readout_and_native_metrics(court, factor):
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from concurrent.futures import ThreadPoolExecutor

    from fit_g1_early_support import World, evaluate
    from g1_early_guard import WINDOW, preserves_margin
    from g1_prepared_support import design
    from g1_rise_cases import tail_inputs, training_trial
    from record_g1_prepared import measure

    from embodiedforge.basketball.contact_tangent import ContactPrograms

    source, _ = court
    case = dict(
        kind="supplement", profile=4112, slots=[21], boundary=False, substeps=factor
    )
    trial = training_trial(None, case)
    assert trial.delay[21] == 10
    weights = _rise_parameters()
    rng = np.random.default_rng(25110)
    weights["support_waves"][0] = rng.normal(0, 1e-5, weights["support_waves"][0].shape)
    weights["waves"][:] = rng.normal(0, 1e-4, weights["waves"].shape)
    weights["projection"][0, 0] = 0.45
    weights["projection"][1:, 0] = rng.normal(0, 0.004, grip.EARLY_WIDTH)
    world = World(
        source,
        trial,
        weights,
        case,
        ContactPrograms(),
        continuous=True,
        limit_slip=True,
        retain_support=True,
        guard_lift=True,
    )
    x, _, old = world.shots[0]
    states = world.sim.forward(x, old.ctrl.repeat(factor, axis=0)).states
    angles, controls = old.lift.commands(weights, states, factor)
    _, commands, _, history = tail_inputs(source, trial, [21], weights, factor=factor)
    np.testing.assert_array_equal(angles, history[0, : grip.EARLY_WIDTH])
    expected = commands[0, WINDOW.start + 10 : WINDOW.stop + 10]
    np.testing.assert_allclose(
        controls, expected.repeat(factor, axis=0), atol=1e-13, rtol=0
    )
    states[(grip.EARLY_READOUT - 46 + 1) * factor :, 21:36] += 0.05
    np.testing.assert_array_equal(old.lift.commands(weights, states, factor)[0], angles)
    with pytest.raises(ValueError, match="poses"):
        old.lift.commands(weights, states[:5], factor)
    zeros = np.zeros((len(weights["support_waves"]), design().shape[-1]))
    with ThreadPoolExecutor(max_workers=1) as pool:
        forward, row = evaluate(pool, [world], zeros, linearize=False)
        tangent, stats = evaluate(pool, [world], zeros, linearize=True)
    assert row["shots"] == stats["shots"] == 1
    assert forward.loss == pytest.approx(tangent.loss)
    assert np.isfinite(tangent.gradient).all()
    replay = measure(
        source,
        trial,
        [21],
        [weights, weights],
        factor=factor,
        continuous=True,
        retain_support=True,
        guard_lift=True,
    )
    for key in ("min_lift_guard_mm", "peak_lift_demand", "min_retained_n"):
        assert row[key] == pytest.approx(replay[-1, 0]["early_" + key], abs=1e-5)
    assert not preserves_margin(row, dict(row, min_lift_guard_mm=-0.02))
    assert not preserves_margin(
        row, dict(row, peak_lift_demand=max(1, row["peak_lift_demand"]))
    )


def test_early_screen_ranks_native_extrema_and_deduplicates_slots(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import screen_g1_prepared as screen
    from record_g1_prepared import select

    cases = [
        dict(kind="paired", profile=94, nominal=False, substeps=1),
        dict(kind="supplement", profile=17, boundary=True, substeps=1),
    ]
    x = np.zeros((2, 4), screen.DTYPE)
    x["early_tip_floor_n"] = 1
    x["early_tip_floor_n"][1, 3] = 0.04
    x["peak_demand"][0, 0] = 1.01
    x["peak_tip_n"][1, 3] = 26
    x["min_guard_mm"][0, 1] = -0.002
    selected = screen.extreme_cases(x, cases, 1)
    assert selected == [dict(cases[1], slots=[3]), dict(cases[0], slots=[0, 1])]
    summary = screen.summarize(x)
    assert summary["weak_early"] == summary["saturations"] == 1
    late = np.zeros((2, 4), screen.RISE_DTYPE)
    late["tail_peak_demand"][0, 1] = 1.02
    late["tail_min_guard_mm"][0, 1] = -0.02
    late["right_single_impulse_mns"][1, 3] = 88
    late["min_hand_n"] = 1.0
    late["min_hand_n"][1, 3] = 0.0
    late["best_150ms_floor_n"] = 0.15
    late["best_150ms_floor_n"][1, 2] = 0.10
    assert screen.extreme_cases(late, cases, 1) == [
        dict(cases[0], slots=[1]),
        dict(cases[1], slots=[3]),
    ]
    summary = screen.summarize(late)
    assert summary["interrupted_six"] == summary["tail_saturations"] == 1
    metrics = np.ones(
        (3, 4),
        [
            (s, float)
            for s in ("early_peak_guard_n", "early_min_guard_mm", "best_150ms_floor_n")
        ],
    )
    metrics["early_peak_guard_n"] = 0
    metrics["early_min_guard_mm"][1, 2] = 0.52
    metrics["best_150ms_floor_n"][-1, 1] = 0.2
    assert select(metrics) == {"wrist": 2, "finger": 1}
    metrics["early_peak_guard_n"][1, 0] = 1.23
    assert select(metrics)["wrist"] == 0


def test_prepared_film_displays_tied_tip_loads_and_peak_motor_demand(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    pytest.importorskip("PIL")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from types import SimpleNamespace

    from record_g1_prepared import select
    from render_g1_prepared import schedule, span_stats

    fields = [
        "early_min_guard_mm",
        "early_peak_guard_n",
        "early_peak_demand",
        "best_150ms_floor_n",
    ]
    d = np.zeros((4, 5), dtype=[(k, "f8") for k in fields])
    d["early_min_guard_mm"][1, 2] = -0.051
    d["early_peak_demand"][1, 3] = 1.071
    d["best_150ms_floor_n"][1, 0] = -0.01
    d["best_150ms_floor_n"][-1, 4] = -0.01
    sel = select(d, detailed=True)
    assert sel == dict(wrist=2, motor=3, weak=0, finger=4)
    d["best_150ms_floor_n"][1, 4] = -0.03
    assert "weak" not in select(d, detailed=True)

    tips = np.ones((540, 2, 3))
    tips[239, 1, 0] = 0.1
    assert span_stats(tips, 4) == dict(
        first=240, stop=540, longest_ms=150.0, floor_n=1.0
    )
    tips[400, 1, 0] = 0.08
    interrupted = span_stats(tips, 4)
    assert interrupted["longest_ms"] == 119.5 and interrupted["floor_n"] == 0.1
    tips[:] = 0
    assert span_stats(tips, 4)["longest_ms"] == 0
    clips = {k: SimpleNamespace(focus=239, factor=4, tips=tips[None]) for k in sel}
    frames = list(schedule(4, clips))
    assert {k for k, j, t, m, h in frames if h > 1 and t == 239 and m == 0} == set(sel)
    assert {k for k, j, t, m, h in frames if h > 1 and m == 2} == {
        "train",
        "weak",
        "finger",
        "wrist",
    }


def test_prepared_film_matches_training_slots_and_native_scores(tmp_path, monkeypatch):
    for package in ("mujoco", "casadi", "PIL", "scipy", "trimesh"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import render_g1_prepared as movie
    from audit_g1_prepared import LABELS
    from audit_g1_rise import summary
    from g1_lift_storage import write_array

    folder = tmp_path / "rise_load"
    matched = folder / "matched"
    matched.mkdir(parents=True)
    (folder / "updates").mkdir()
    clock = tmp_path / "rise_clock/updates/run.json"
    clock.parent.mkdir(parents=True)
    cases = [dict(slots=[8, 9])]
    clock.write_text(json.dumps(dict(cases=cases)))
    link = {"rise_run_sha256": sha256(clock.read_bytes()).hexdigest()}
    (folder / "updates/run.json").write_text(json.dumps(link))
    data = np.zeros(
        (3, 2),
        dtype=[
            (k, "<f8")
            for k in (
                "min_guard_mm",
                "peak_guard_n",
                "peak_demand",
                "best_150ms_floor_n",
                "left_unloaded_ms",
                "right_unloaded_ms",
            )
        ],
    )
    data["peak_demand"][0, 0] = 1
    data["best_150ms_floor_n"][-1] = [0.9, movie.THRESHOLD_N]
    report = dict(
        update_sha256=movie.file_sha256(folder / "updates/run.json"),
        teacher_policy_sha256="teacher",
        pairs_sha256="pairs",
        court_sha256="court",
    )
    run = dict(
        kind="g1-matched-support",
        population="rise",
        development=True,
        shots=2,
        selection_sha256=None,
        control_dt_s=movie.DT,
        labels=list(LABELS),
        threshold_n=movie.THRESHOLD_N,
        guard_start_tick=movie.WINDOW.start,
        mujoco=movie.mj.__version__,
        cases=cases,
        metrics_sha256=write_array(matched / "metrics.npy", data),
        **report,
        **link,
        **{k: summary(values) for k, values in zip(LABELS, data, strict=True)},
    )
    path = matched / "run.json"
    path.write_text(json.dumps(run))
    rows = movie.matched_series(folder, report)["rows"]
    assert rows[0]["saturated"] == 1 and rows[-1]["interrupted"] == 1
    with pytest.raises(ValueError, match="evaluation"):
        movie.matched_series(folder, dict(report, teacher_policy_sha256="another"))
    path.write_text(json.dumps(dict(run, cases=[dict(slots=[9, 8])])))
    with pytest.raises(ValueError, match="rise cases"):
        movie.matched_series(folder, report)
    run["combined"]["interrupted_six"] = 0
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="scores"):
        movie.matched_series(folder, report)


def test_pickup_mining_keeps_failures_and_native_clocks(monkeypatch):
    for package in ("mujoco", "casadi", "torch", "scipy"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mine_g1_prepared import merge, worst
    from screen_g1_prepared import DTYPE

    m = np.zeros((2, 8), DTYPE)
    m["early_tip_floor_n"] = 1
    m["min_guard_mm"] = 2
    m["peak_demand"][0, 0] = 1
    m["min_guard_mm"][1, 3] = -0.001
    m["early_tip_floor_n"][0, 1:4] = [0.10, 0.05, 0.04]
    groups = [
        dict(kind="paired", profile=91, substeps=f, nominal=False) for f in [1, 4]
    ]
    failures, n = worst(m, groups, keep=0, early=True)
    assert n == 5 and failures == [
        dict(groups[0], slots=[0, 1, 2, 3]),
        dict(groups[1], slots=[3]),
    ]
    repeated, count = worst(m, groups, keep=0, early=True, repeat_failures=True)
    assert count == n
    assert len(repeated) == 3
    assert {case["substeps"] for case in repeated} == {1, 2, 4}
    assert all(sorted(case["slots"]) == [0, 1, 2, 3] for case in repeated)
    prior = [dict(groups[0], slots=[1, 4])]
    selected = merge(prior, failures, failures)
    assert selected[0]["slots"] == [1, 4, 0, 2, 3]
    assert selected[1]["slots"] == [3]
    assert prior[0]["slots"] == [1, 4]
    with pytest.raises(ValueError, match="budget"):
        worst(m, groups, keep=-1, early=True)
    m["peak_demand"][0, 3] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        worst(m, groups, keep=1, early=True)


def test_early_support_requires_a_matching_warm_start(monkeypatch):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_prepared_support import WINDOW, check_lineage

    late = dict(court_sha256="court", before_sha256="base", pairs_sha256="training")
    legacy = dict(
        kind="g1-early-support",
        mujoco=mj.__version__,
        court_sha256="court",
        before_sha256="base",
        support_timing=WINDOW.contract(),
        history=[{"update": 1}],
    )
    check_lineage(legacy, late, "rise")
    current = dict(legacy, cases=[{}], rise_run_sha256="rise", pairs_sha256="training")
    check_lineage(current, late, "rise")
    for key in ("pairs_sha256", "rise_run_sha256", "court_sha256", "before_sha256"):
        with pytest.raises(ValueError, match="matching early support"):
            check_lineage(dict(current, **{key: "changed"}), late, "rise")
        with pytest.raises(ValueError, match="matching early support"):
            check_lineage({k: v for k, v in current.items() if k != key}, late, "rise")


def test_prepared_tail_preserves_every_six_tip_sample(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_rise_design import START, design, expand, tail_design, tail_nodes

    from embodiedforge.basketball.finger_loads import LIFT

    basis = tail_design()
    assert 0 < basis.shape[-1] < design().shape[-1]
    assert not basis[: LIFT.stop - START].any()
    assert basis[LIFT.stop - START :].any()
    assert not basis[-1].any()
    rng = np.random.default_rng(676744)
    original = _rise_parameters()
    x = rng.normal(0, 0.01, size=(5, design().shape[-1]))
    step = rng.normal(0, 0.002, size=(len(x), basis.shape[-1]))
    y = tail_nodes(x, step)
    a, b = (expand(original, p)["support_waves"] for p in (x, y))
    stop = LIFT.stop - grip.PREPARED_SUPPORT.start
    np.testing.assert_array_equal(a[:, :stop], b[:, :stop])
    assert np.max(np.abs(a[:, stop:] - b[:, stop:])) > 0
    for i, z in enumerate(step):
        np.testing.assert_allclose(design() @ (y[i] - x[i]), basis @ z, atol=1e-16)
    with pytest.raises(ValueError, match="tail"):
        tail_nodes(x, step[:1])
    with pytest.raises(ValueError, match="tail"):
        tail_nodes(x, step * np.nan)


def test_prepared_tail_selects_late_peaks_and_preserves_all_saturations(monkeypatch):
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from fit_g1_rise_tail import extremes

    keys = (
        "peak_demand",
        "tail_peak_demand",
        "right_single_ms",
        "right_ring_only_ms",
        "left_single_ms",
        "peak_digit_n",
        "max_loaded_travel_mm",
    )
    values = np.zeros((2, 6), dtype=[(k, "<f8") for k in keys])
    rows = [dict(profile=p, substeps=4) for p in (40, 41)]
    values["peak_demand"][0, 5] = 1.22
    values["peak_demand"][1] = values["tail_peak_demand"][1] = [
        1.01,
        1.0,
        0.2,
        0.1,
        0,
        0,
    ]
    values["right_single_ms"][1, 5] = 64
    chosen = extremes(values, rows, 1)
    assert chosen == [dict(rows[1], slots=[0, 1])]
    chosen = extremes(values, rows, 3)
    assert chosen == [
        dict(rows[0], slots=[0]),
        dict(rows[1], slots=[0, 1, 2, 5]),
    ]
    legacy = values[[k for k in keys if k != "tail_peak_demand"]]
    assert extremes(legacy, rows, 1) == [
        dict(rows[0], slots=[5]),
        dict(rows[1], slots=[0, 1]),
    ]
    values["left_single_ms"][0, 1] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        extremes(values, rows, 1)


def test_prepared_support_tracks_first_force_pair_and_renewed_contact(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_catch_onset import events, verify_fall

    from embodiedforge.basketball.scene import DT, GRAVITY

    loads = np.array([[0.0, 0], [0, 0.01], [0.1, 2.5], [1.5, 3.0], [0, 2], [0.2, 0.7]])
    first, pair, steady = events(loads)
    np.testing.assert_array_equal(first, [2, 1])
    assert (pair, steady) == (3, 5)
    assert events(loads[:-1])[-1] == len(loads) - 1
    with pytest.raises(ValueError, match="free start"):
        events(loads[1:])
    with pytest.raises(ValueError, match="bilateral"):
        events(loads[:3])
    with pytest.raises(ValueError, match="nonnegative"):
        events(-loads)

    for factor in (1, 2, 4):
        dt = DT / factor
        state = np.zeros((9, 85))
        state[0, 37:40] = [2.4, 0.1, 1.3]
        for t in range(1, 8):
            state[t, 81] = state[t - 1, 81] - dt * GRAVITY
            state[t, 37:40] = state[t - 1, 37:40] + dt * state[t, 79:82]
        assert verify_fall(state, 7, dt) < 1e-12
        state[7, 39] += 1e-5
        with pytest.raises(AssertionError):
            verify_fall(state, 7, dt)
        state[7, 39] -= 1e-5
        state[6, 84] += 1e-5
        with pytest.raises(AssertionError):
            verify_fall(state, 7, dt)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_rise_tail_exchange_jacobian_and_clock(monkeypatch, factor):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_rise_exchange as exchange
    from g1_contact_loss import NormalEquations
    from g1_rise_design import START, STEPS

    from embodiedforge.basketball.finger_loads import LIFT
    from embodiedforge.basketball.hand_geometry import REGIONS

    rng = np.random.default_rng(2148 + factor)
    size = (STEPS + exchange.CONTINUATION) * factor
    window = (LIFT.stop - START) * factor
    shape = (size, 2, len(REGIONS))
    force = rng.uniform(0.14, 1.18, shape)
    force[window::12, 1, 1] = 19.3
    gap = rng.normal(-5e-5, 0.00021, shape)
    state = rng.normal(0, 0.003, (size + 1, 84))
    state[STEPS * factor, 36:39] = [0.00074, 0.00051, 0.0]
    delta = rng.normal(0, 0.00037, (*state.shape, 2))
    df = rng.normal(0, 0.21, (*shape, 2))
    dg = rng.normal(0, 0.00013, (*shape, 2))
    old = SimpleNamespace(states=np.zeros_like(state), force=force * 1.1)
    tangent = SimpleNamespace(region_n=df, tips_m=dg)

    def score(offset):
        loss = NormalEquations(2)
        poses = state + delta @ offset
        c = SimpleNamespace(region_n=force + df @ offset, tips_m=gap + dg @ offset)
        measured = exchange.boundary(loss, old, poses, delta, c, tangent, factor)
        margin = exchange.transfer(loss, c, tangent, factor)
        return loss, measured, margin

    loss, metrics, margin = score(np.zeros(2))
    assert metrics["delta_speed_mm_s"] == pytest.approx(
        1000 * np.linalg.norm(state[STEPS * factor, 78:81])
    )
    stop = (STEPS - 3) * factor
    assert margin == pytest.approx(
        1000 * np.sort(gap[window:stop, :, :3])[..., 1].max()
    )
    eps = 1e-6
    for k, step in enumerate(np.eye(2) * eps):
        estimate = (score(step)[0].loss - score(-step)[0].loss) / (2 * eps)
        assert estimate == pytest.approx(2 * loss.gradient[k], rel=2e-6)
    # Earlier contacts and even the immediately following release must
    # never contribute to the change-of-finger target.
    baseline = NormalEquations(2)
    c = SimpleNamespace(region_n=force, tips_m=gap)
    exchange.transfer(baseline, c, tangent, factor)
    for rows in (slice(None, window), slice(stop, None)):
        force[rows] = 900
        gap[rows] = 1
    other = NormalEquations(2)
    exchange.transfer(other, c, tangent, factor)
    assert other.loss == baseline.loss
    np.testing.assert_array_equal(other.gradient, baseline.gradient)
    with pytest.raises(ValueError, match="release prefix"):
        exchange.boundary(other, old, state[:-1], delta, c, tangent, factor)


def test_rise_tail_film_matches_all_fingers_and_palm(monkeypatch):
    pytest.importorskip("PIL")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from render_g1_rise_tail import contact_focus

    from embodiedforge.basketball.finger_loads import SUPPORT
    from embodiedforge.basketball.hand_geometry import REGIONS

    tips = np.zeros((3, 5, 3))
    tips[1, :, 0] = [11, 10, 9, 8, 7]
    tips[-1, :, 0] = [18, 13, 7, 6, 5]
    tips[-1, 2:, 1] = [3, 2, 1]
    gaps = np.zeros_like(tips)
    gaps[:, :, 1:] = [1.8, 0.3]
    regions = np.zeros((*tips.shape[:2], len(REGIONS)))
    for i, key in enumerate(SUPPORT):
        regions[..., REGIONS.index(key)] = tips[..., i]
    regions[-1, 0, REGIONS.index("palm")] = 1.2
    regions[1, 2, REGIONS.index("thumb")] = 2
    # The first candidate carries a palm load, the third still has a
    # supporting thumb. The index is not the first entry in REGIONS.
    assert contact_focus(tips, gaps, "remaining", regions) == (1, 2)
    assert contact_focus(tips, gaps, "sharing", regions) == (3, 1)
    assert contact_focus(tips, gaps, "right_share", regions) == (3, 1)
    regions[-1, 1, REGIONS.index("little")] = 0.06
    regions[-1, 1, REGIONS.index("palm")] = 0.06
    with pytest.raises(ValueError, match="single supporting digit"):
        contact_focus(tips, gaps, "remaining", regions)


def test_early_screen_uses_current_demand_on_both_wrists(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import rescreen_g1_prepared as replay
    from screen_g1_prepared import DTYPE

    groups = [
        dict(kind="paired", nominal=False, profile=76, substeps=1),
        dict(kind="supplement", boundary=True, profile=40, substeps=4),
    ]
    past = np.zeros((2, 6), DTYPE)
    past["min_guard_mm"] = past["early_tip_floor_n"] = 0.5
    past["peak_demand"] = 0.91
    past["peak_demand"][0] = [1.01, 0.99, 0.98, 0.97, 0.96, 0.95]
    past["motor"][0] = [21, 21, 28, 28, 21, 28]
    past["peak_tick"][0] = [62, 62, 62, 125, 133, 134]
    past["early_tip_floor_n"][1, 3] = 0.02
    groups_after = replay.wrists(past, groups, profiles=1, peaks=1, failures=True)
    assert groups_after == [
        dict(groups[0], slots=[0, 2, 3, 4, 5]),
        dict(groups[1], slots=[3]),
    ]
    # Margin checks include profiles beyond the wrist-ranking prefix.
    contact = past.copy()
    contact["min_guard_mm"][0, 2] = 0.24
    contact["early_tip_floor_n"][1, 4] = 0.22
    edges = replay.wrists(
        contact, groups, profiles=1, peaks=0, clearance_mm=0.24, support_n=0.22
    )
    assert edges == [dict(groups[0], slots=[2]), dict(groups[1], slots=[3, 4])]
    safe = contact[[0, 1, 1], [2, 3, 4]].copy()
    safe["peak_demand"] = 0.85
    safe["early_tip_floor_n"][1] = 0.4
    assert replay.extend(
        [], edges, safe, near=0.967, repeat=0.995, clearance_mm=0.24, support_n=0.22
    ) == [dict(groups[0], slots=[2]), dict(groups[1], slots=[4])]
    with pytest.raises(ValueError, match="contact margin"):
        replay.wrists(past, groups, profiles=1, peaks=0, clearance_mm=np.nan)
    # The old saturation at 0 is gone. The new motor peak at 4 and
    # a weak finger in the second profile need all three solver clocks.
    current = past[0].copy()
    current["peak_demand"] = [0.66, 0.97, 0.967, 0.995, 0.91, 0.75]
    current["early_tip_floor_n"][-1] = 0.04
    initial = [dict(groups[0], slots=[2])]
    actual = replay.extend(initial, groups_after, current, near=0.967, repeat=0.995)
    assert len(actual) == 6
    assert actual[0] == dict(groups[0], slots=[2, 4])
    assert {(a["profile"], a["substeps"], tuple(a["slots"])) for a in actual[1:]} == {
        (76, 2, (4,)),
        (76, 4, (4,)),
        (40, 1, (3,)),
        (40, 2, (3,)),
        (40, 4, (3,)),
    }
    with pytest.raises(ValueError, match="measurements"):
        replay.extend(initial, groups_after, current[:-1], near=0.967, repeat=0.995)


def test_rise_tail_player_respects_native_holds_and_solo_load(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("PIL")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import render_g1_rise_tail as film

    from embodiedforge.basketball.hand_geometry import REGIONS

    # The motor frame and the two held views of a half-millisecond step
    # have different film lengths. Report only the actual sampled poses.
    cue = [
        ("wrist", 3, 0, 0, 17, ""),
        ("remaining", 3, 0, 1, 1, ""),
        ("remaining", 3, 3, 1, 102, ""),
        ("remaining", 3, 3, 2, 116, ""),
        ("remaining", 3, 4, 1, 1, ""),
        ("summary", 3, 0, 0, 22, ""),
    ]
    monkeypatch.setattr(film, "schedule", lambda *_: iter(cue))
    tips = np.zeros((4, 5, 2, 3))
    tips[1, 3, 1] = [0.1, 8.0, 0]
    tips[3, 3, 1] = [0, 6.0, 0]
    regions = np.zeros((4, 5, len(REGIONS)))
    regions[:, :, REGIONS.index("index")] = tips[:, :, 1, 0]
    regions[:, :, REGIONS.index("middle")] = tips[:, :, 1, 1]
    regions[3, 3, REGIONS.index("palm")] = 0.06
    regions[3, 3, REGIONS.index("little")] = 0.06
    clip = SimpleNamespace(
        start=700,
        factor=4,
        focus=3,
        side=1,
        label="case",
        digit=0,
        tips=tips,
        regions=regions,
        profiles=[SimpleNamespace(gap=x) for x in (0, 1.2, 2, 3.4)],
        gaps=np.full((4, 5, 3), 0.025),
        speed=np.full((4, 5, 3), 50.0),
    )
    (out,) = film.transfer_review({}, {"remaining": clip})
    assert out["mesh"] == [1.2, 3.4]
    assert (out["focus"], out["section"], out["end"]) == (1, 120, 237)
    assert [r["frame"] for r in out["rows"]] == [17, 18, 236]
    assert [r["ms"] for r in out["rows"]] == pytest.approx([350, 351.5, 352])
    before, after = out["rows"][1]["readings"]
    assert before["solo"] and not after["solo"]
    assert after["hand"] == pytest.approx(6.12)
    assert before["tips"][0] == [0.1, 0.025, None]
    assert after["tips"][1] == [6.0, 0.025, 50.0]
    cue[3] = ("remaining", 3, 4, 2, 116, "")
    with pytest.raises(ValueError, match="Section must follow"):
        film.transfer_review({}, {"remaining": clip})


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_rise_tail_loaded_speed_and_distance_derivatives(monkeypatch, factor):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_rise_sliding as roll
    from g1_contact_loss import NormalEquations
    from g1_rise_design import PRE, STEPS

    rng = np.random.default_rng(280015 + factor)
    shape = (STEPS * factor, 2, 6)
    force = rng.uniform(0.02, 1.2, shape)
    force[::3, 1, 0] = 17.2
    gap = rng.uniform(-0.00028, 0.0028, shape)
    velocity = rng.normal(0, 0.051, (*shape[:2], 3, 3))
    velocity[::5, :, 2] = 0.0
    old = SimpleNamespace(force=force * 0.93, travel=np.full((2, 3), 7.8))
    df = rng.normal(0, 0.095, (*shape, 2))
    dg = rng.normal(0, 0.00013, (*shape, 2))
    dv = rng.normal(0, 0.018, (*velocity.shape, 2))
    w = slice(PRE * factor, STEPS * factor)

    def cost(offset, kind):
        loss = NormalEquations(2)
        f = force + df @ offset
        if kind == "slide":
            c = SimpleNamespace(region_n=f[w], slip_m_s=(velocity + dv @ offset)[w])
            tangent = SimpleNamespace(region_n=df[w], slip_m_s=dv[w])
            roll.slip_terms(loss, old, c, tangent, factor)
        else:
            c = SimpleNamespace(region_n=f, tips_m=gap + dg @ offset)
            tangent = SimpleNamespace(region_n=df, tips_m=dg)
            roll.approach(loss, c, tangent, factor)
        return loss

    for kind in ("slide", "approach"):
        base = cost(np.zeros(2), kind)
        assert 0 < base.loss and np.isfinite(base.gram).all()
        eps = 1.0e-6
        for i, d in enumerate(eps * np.eye(2)):
            numerical = (cost(d, kind).loss - cost(-d, kind).loss) / (2 * eps)
            assert numerical == pytest.approx(2 * base.gradient[i], rel=3.0e-6)

    # No contact and no reported movement must have zero cost, even
    # though the load-normalised speed is formally a ratio of two zeros.
    velocity.fill(0)
    force.fill(0)
    zero = cost(np.zeros(2), "slide")
    assert zero.loss == 0
    assert not zero.gradient.any()

    # The teacher moves its load between fingers. A late impulse must change
    # the speed penalty at its own substep only. A single frozen time slice
    # would also pass the derivative check above.
    old.force.fill(0)
    old.travel.fill(100)
    velocity[-1, 1, roll.SLIP[0], 0] = 0.08
    free = cost(np.zeros(2), "slide").loss
    assert free > 0
    old.force[-2, 1, 0] = 5.0
    assert cost(np.zeros(2), "slide").loss == pytest.approx(free)
    old.force[-1, 1, 0] = 5.0
    assert cost(np.zeros(2), "slide").loss == pytest.approx(free * 2.1**2)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_onset_visible_shell_uses_pre_impulse_pose_and_physical_clock(
    monkeypatch, factor
):
    from types import SimpleNamespace

    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_onset_surface as surface

    from embodiedforge.basketball.hand_geometry import PATCHES

    # Left mesh is already touching before its first load. Right load starts
    # one substep earlier than visible contact to exercise the failure counter.
    gap = np.array([[2, 3], [-0.05, 1], [-0.3, 0.2], [-0.4, -0.1]])
    pads = np.zeros((4, 2, len(PATCHES) + 1))
    pads[2:, :, 0] = 0.5
    pads[:, :, -1] = 0.2  # separate wrist sensor
    hand = pads[:, :, 0]
    state = np.arange(4 * 85).reshape(4, 85)

    class Rays:
        def __init__(self, mesh, shot, index, *, ball_radius):
            assert ball_radius == 0.1185
            np.testing.assert_array_equal(shot.hand_patch_loads_n, pads[..., :-1])

        def report(self):
            return dict(
                left=dict(
                    index=dict(
                        samples=4, positive=1, minimum_mm=-0.4, maximum=dict(mm=0.2)
                    )
                )
            )

    def visible(q, *, on_loaded_step, ball_radius):
        assert ball_radius == 0.1185 and isinstance(on_loaded_step, Rays)
        np.testing.assert_array_equal(q, state[:, 1:44])
        return gap

    monkeypatch.setattr(surface, "PatchRays", Rays)
    report = surface.measure(
        SimpleNamespace(gaps=visible), state, pads, hand, factor, 0.1185
    )
    assert report["initial_mesh_mm"] == 2.0
    assert report["first_mesh_ms"] == 2 / factor
    assert report["min_mesh_lead_ms"] == -2 / factor
    assert report["max_mesh_lead_ms"] == 2 / factor
    assert report["max_free_overlap_mm"] == 0.05
    assert report["loaded_hand_samples"] == report["loaded_patch_rays"] == 4
    assert report["separated_hand_samples"] == report["separated_patch_rays"] == 1
    with pytest.raises(ValueError, match="Missing first"):
        surface.timing(np.abs(gap), hand, factor)
    with pytest.raises(ValueError, match="timed G1"):
        surface.measure(None, state[:, 1:], pads, hand, factor, 0.1185)
    with pytest.raises(ValueError, match="native clock"):
        surface.timing(gap, hand, 3)


def test_onset_movie_extremes_share_clock_and_do_not_filter_separation(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("mujoco")
    pytest.importorskip("trimesh")
    pytest.importorskip("PIL")
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import render_g1_catch_onset as film

    rows = np.array(
        [(2, 8, 0), (4, 12, 3), (4, 30, 0), (4, 18, 0), (1, 34, 0)],
        dtype=[("factor", int), ("first_ms", float), ("separated_hand_samples", int)],
    )
    assert film.select(rows) == [1, 2]
    assert film.select(rows[:1]) == [0]
    clip = SimpleNamespace(hand=np.zeros((4, 2)), touch=1, pair=1)
    titles = film.cues(clip)
    assert titles[0][0] == "初始间隙"
    assert titles[1][0] == "首次受力"
    assert sorted(titles) == [0, 1, 3]
    clip.pair = 3
    assert film.cues(clip)[3][0] == "双手承力"
    # A shared initial / just-before-load pose and a shared final / bilateral
    # pose each have a single hold. The next sample starts after the last hold.
    clip.ms = 0.5
    shots = [dict(sample=i, hands_n=clip.hand.tolist()) for i in (87, 13)]
    clips = dict.fromkeys((87, 13), clip)
    a, b = film.catch_review(clips, shots)
    assert a["frames"] == [0, 39, 106, 107]
    assert a["end"] == b["frames"][0] == 156
    assert b["ms"] == 0.5 and b["end"] == 312
    with pytest.raises(ValueError, match="Misaligned"):
        film.catch_review(clips, reversed(shots))
    rows[0]["factor"] = 3
    with pytest.raises(ValueError, match="clocks"):
        film.select(rows)


def test_rise_tail_encoder_modes_preserve_the_prefix_and_check_energy(
    monkeypatch, tmp_path
):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_lift_storage import write_array
    from g1_prepared_support import tail_history
    from g1_rise_design import GAINS, MODES, design, expand, tail_design, tail_parent

    from embodiedforge.basketball.finger_loads import LIFT
    from embodiedforge.runtime.artifacts import write_json
    from embodiedforge.runtime.hashing import file_sha256

    rng = np.random.default_rng(61228)
    original = _rise_parameters()
    x = rng.normal(0, 0.008, size=(GAINS, design().shape[-1]))
    assert tail_parent(x) is x
    for bad in (0, -1, False, np.nan, np.inf):
        with pytest.raises(ValueError, match="positive finite"):
            tail_parent(x, bad)
    with pytest.raises(ValueError, match="mixed-clock"):
        tail_parent(x[:-1], 1.0)
    parent = dict(late_sha256=write_array(tmp_path / "parent_late.npy", x))
    write_json(tmp_path / "parent.json", parent)
    step = np.zeros((2, len(MODES), tail_design().shape[-1]))
    step[1, GAINS:] = rng.normal(0, 0.001, size=step[1, GAINS:].shape)
    penalty = 52e6
    fit = dict(
        parent_run_sha256=file_sha256(tmp_path / "parent.json"),
        corrections_sha256=write_array(tmp_path / "corrections.npy", step),
        frozen_until=LIFT.stop,
        rolling=True,
        tail_ridge=penalty,
        initial=dict(ridge=0.0),
        history=[dict(update=1, ridge=penalty * np.square(step[1]).sum())],
        cases=[dict(slots=[0])],
        shots=1,
    )
    start, end = tail_history(tmp_path, dict(tail=fit))
    a, b, c = (expand(original, p)["support_waves"] for p in (x, start, end))
    np.testing.assert_array_equal(a, b)
    stop = LIFT.stop - grip.PREPARED_SUPPORT.start
    np.testing.assert_array_equal(b[:, :stop], c[:, :stop])
    np.testing.assert_array_equal(b[list(MODES[:GAINS])], c[list(MODES[:GAINS])])
    assert (b != c).any(axis=(1, 2)).sum() == len(MODES) - GAINS
    fit["tail_ridge"] *= 2
    with pytest.raises(ValueError, match="regularization"):
        tail_history(tmp_path, dict(tail=fit))
    del fit["tail_ridge"]
    with pytest.raises(ValueError, match="tail correction"):
        tail_history(tmp_path, dict(tail=fit))


def test_rise_tail_extra_encoder_penalty_derivatives(monkeypatch):
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from fit_g1_rise_tail import regularize
    from g1_contact_loss import NormalEquations
    from g1_rise_design import GAINS, MODES

    rng = np.random.default_rng(6463)
    z, d = rng.normal(size=(2, len(MODES), 5))

    def solve(point, derivative):
        result = NormalEquations(point.size if derivative else 0)
        stats = dict(shots=7, objective=0.0)
        regularize(result, stats, point, 2200.0, linearize=derivative)
        assert stats["ridge"] == pytest.approx(stats["objective"])
        return result

    mid = solve(z, True)
    assert not mid.gradient[: z[:GAINS].size].any()
    assert not mid.gram[: z[:GAINS].size].any()
    eps = 1e-5
    a, b = (solve(z + s * eps * d, True) for s in (-1, 1))
    direct = (solve(z + eps * d, False).loss - solve(z - eps * d, False).loss) / (
        2 * eps
    )
    assert direct == pytest.approx(2 * mid.gradient @ d.ravel(), rel=1e-8)
    np.testing.assert_allclose(
        (b.gradient - a.gradient) / (2 * eps), mid.gram @ d.ravel(), atol=1e-6
    )


@pytest.mark.parametrize("factor", [1, 2, 4])
@pytest.mark.parametrize("limit_slip", [False, True])
def test_early_support_tip_balance_derivatives_and_clock(
    monkeypatch, factor, limit_slip
):
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_loss import NormalEquations
    from g1_early_loss import resist_slide, tip_balance

    rng = np.random.default_rng(93789)
    f = rng.uniform(1.5, 17.0, (104, 2, 3))
    f[9, 0, 2] = 25.6
    f[19, 1, 1] = 0.142
    f[66, 1, 0] = 22.5
    speed = rng.uniform(0.03, 0.10, (75, 2, 3))
    if limit_slip:
        speed[36, 0, 2] = 0.175
        speed[:, 1, 0] += 0.057
    df = rng.normal(size=(*f.shape, 2))
    ds = rng.normal(size=(*speed.shape, 2))

    def run(x, n=factor, *, linear=True):
        span = slice(18 * n, 93 * n)
        loss = NormalEquations(2 if linear else 0)
        residual = resist_slide if limit_slip else tip_balance
        residual(
            loss,
            (f + df @ x).repeat(n, axis=0),
            df[..., : len(loss.gradient)].repeat(n, axis=0),
            span,
            (speed + ds @ x).repeat(n, axis=0),
            ds[..., : len(loss.gradient)].repeat(n, axis=0),
            n,
        )
        return loss

    zero = np.zeros(2)
    a, b = run(zero, 1), run(zero)
    np.testing.assert_allclose(a.loss, b.loss / factor)
    np.testing.assert_allclose(a.gradient, b.gradient / factor)
    np.testing.assert_allclose(a.gram, b.gram / factor)
    for i, d in enumerate(np.eye(2) * 1e-6):
        estimate = (run(d, linear=False).loss - run(-d, linear=False).loss) / 2e-6
        assert estimate == pytest.approx(2 * b.gradient[i], rel=2e-6)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_retained_support_covers_every_qualified_interval(monkeypatch, factor):
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_early_loss import retained_span

    force = np.full((104 * factor, 2, 3), 0.15)
    force[: 6 * factor, 1, 0] = 0.149
    force[96 * factor + 1 :, 0, 2] = 0.0
    span = slice(14 * factor, 89 * factor)
    combined = retained_span(force, factor, span)
    assert combined == slice(6 * factor, 96 * factor + 1)
    force[45 * factor, 0, 1] = 0.14
    assert retained_span(force, factor, span) == span
    with pytest.raises(ValueError, match="150 ms"):
        retained_span(force, factor, slice(span.start, span.stop + 1))


def test_slip_updates_retain_fixed_support_and_clearance(monkeypatch):
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_early_loss import preserves_grip

    initial = dict(
        min_support_n=0.18,
        min_guard_mm=0.2,
        peak_span_travel_mm=12.0,
        peak_span_speed_mm_s=180.0,
    )
    improved = dict(
        min_support_n=0.15,
        min_guard_mm=0.16,
        peak_span_travel_mm=10.5,
        peak_span_speed_mm_s=155.0,
    )
    assert preserves_grip(initial, improved)
    baseline = dict(initial, min_retained_n=0.15)
    assert preserves_grip(baseline, dict(improved, min_retained_n=0.13))
    assert not preserves_grip(baseline, dict(improved, min_retained_n=0.11))
    for key, bad in (
        ("min_support_n", 0.1),
        ("min_guard_mm", 0.08),
        ("peak_span_travel_mm", 12.01),
        ("peak_span_speed_mm_s", 180.1),
    ):
        assert not preserves_grip(initial, dict(improved, **{key: bad}))
    weak = dict(initial, min_support_n=0.06, min_guard_mm=-0.1)
    assert preserves_grip(weak, dict(improved, min_support_n=0.09, min_guard_mm=-0.02))
    assert not preserves_grip(weak, dict(improved, min_support_n=0.05))


def test_rise_tail_right_transfer_compares_the_actual_warm_start(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from record_g1_rise_tail import right_durations, select

    keys = (
        "left_single_ms",
        "right_single_ms",
        "tail_right_single_impulse_mns",
        "wrist_demand",
        "shoulder_demand",
        "tail_peak_demand",
        "max_ball_shift_mm",
        "delta_speed_mm_s",
    )
    data = np.zeros((4, 5), dtype=[(k, "<f8") for k in keys])
    data["right_single_ms"][0, 0] = 150.0
    data["left_single_ms"][1, 3] = 70.0
    data["right_single_ms"][1] = [12, 16.5, 66, 7, 8]
    data["right_single_ms"][-1] = [12, 16, 18, 9, 8]
    data["tail_right_single_impulse_mns"][-1, 1] = 83
    assert right_durations(data) == dict(shorter=2, equal=2, longer=1)
    assert "right_share" not in select(data)
    selected = select(data, right_transfer=True)
    assert selected["right_share"] == 2
    assert selected["sharing"] == 3
    assert selected["remaining"] == 1
    data["right_single_ms"][-1] = data["right_single_ms"][1]
    assert "right_share" not in select(data, right_transfer=True)
    with pytest.raises(ValueError, match="durations"):
        right_durations(data[:2])


def test_rise_tail_centered_throws_vary_one_reset_at_a_time(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_rise_cases as cases

    from embodiedforge.basketball.scene import BALL_MASS

    grid = cases.centered_cases()
    assert len(grid) == 63
    assert sum(len(case["slots"]) for case in grid) == 69
    assert {(g["profile"], g["substeps"]) for g in grid} == {
        (i, f) for i in range(21) for f in (1, 2, 4)
    }
    anchor = cases.training_trial(None, grid[0])
    assert not anchor.positions.any() and not anchor.delay.any() and not anchor.sigma
    assert not anchor.shift.any() and anchor.previous is None
    np.testing.assert_array_equal(anchor.dynamics, [BALL_MASS, 0.9, 1, 1, 1, 1, 0])
    for case in grid:
        t = cases.training_trial(None, case)
        assert max(case["slots"]) < len(t.targets)
        assert t.previous is None
        np.testing.assert_array_equal(t.targets, anchor.targets)
        changed = (
            np.count_nonzero(t.positions[0])
            + int(t.delay[0] > 0)
            + int(t.sigma > 0)
            + np.count_nonzero(t.dynamics != anchor.dynamics)
            + np.count_nonzero(t.shift)
        )
        assert changed == int(case["profile"] > 0)
        assert t.seed == cases.centered(case["profile"]).seed
    for invalid in (-1, 21, True, 0.0):
        with pytest.raises(ValueError, match="centered"):
            cases.centered(invalid)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_rise_tail_load_sharing_derivatives_and_clock(monkeypatch, factor):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_rise_sharing as share
    from g1_contact_loss import NormalEquations
    from g1_rise_design import START, STEPS

    from embodiedforge.basketball.finger_loads import LIFT

    rng = np.random.default_rng(284037 + factor)
    shape = ((STEPS + 8) * factor, 2, 6)
    force = rng.uniform(0.005, 0.053, shape)
    force[..., 0] = rng.uniform(14.0, 19.0, shape[:2])
    force[1::4, 1, :2] = force[1::4, 1, 1::-1].copy()
    # Vary the whole-hand margin too, including the steepest band
    # before the 1.5 N rejection limit.
    force[(STEPS - 5) * factor : STEPS * factor, 0] = 0
    force[(STEPS - 5) * factor : STEPS * factor, 0, 0] = np.repeat(
        [1.52, 1.67, 1.79, 1.95, 2.57], factor
    )
    gap = rng.normal(0.0006, 0.00057, (*shape[:2], 5))
    df = rng.normal(0, 0.012, (*force.shape, 2))
    dg = rng.normal(0, 0.00013, (*gap.shape, 2))
    tangent = SimpleNamespace(region_n=df, tips_m=dg)
    old = SimpleNamespace(force=force * 3)
    palm = np.array([[0.0, 0.12, 0.0, 0.0, 0.0, 0.34]])
    assert share.other_load_gate(palm)[0] == pytest.approx(
        0.255**2 / (0.255**2 + 0.34**2)
    )
    near, slope = share.nearer_gap(np.array([[0.3, -0.4]]), np.eye(2)[None])
    assert near[0] == pytest.approx(-0.4)
    np.testing.assert_allclose(slope, [[0, 1]])

    def cost(offset, term):
        loss = NormalEquations(2)
        c = SimpleNamespace(region_n=force + df @ offset, tips_m=gap + dg @ offset)
        if term == "duration":
            share.duration(loss, old, c, tangent, factor)
        elif term == "approach":
            share.approach(loss, c, tangent, factor)
        else:
            share.transfer(loss, c, tangent, factor)
        return loss

    for term in ("duration", "approach", "transfer"):
        loss = cost(np.zeros(2), term)
        assert loss.loss > 0 and np.isfinite(loss.gram).all()
        eps = 1e-6
        for i, delta in enumerate(np.eye(2) * eps):
            left, right = cost(-delta, term), cost(delta, term)
            difference = (right.loss - left.loss) / (2 * eps)
            assert difference == pytest.approx(2 * loss.gradient[i], rel=3.0e-6)

        # Neither the frozen six-tip interval nor the release prefix
        # contributes to these three late hand-contact losses.
        for outside in (
            slice(None, (LIFT.stop - START) * factor),
            slice(STEPS * factor, None),
        ):
            force[outside] = 100
            gap[outside] = 0.3
        other = cost(np.zeros(2), term)
        assert loss.loss == other.loss
        np.testing.assert_array_equal(loss.gradient, other.gradient)


def test_rise_tail_load_sharing_preserves_teacher_and_checks_width(monkeypatch):
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_rise_design import (
        GAINS,
        MODES,
        START,
        STEPS,
        design,
        expand,
        tail_design,
        tail_nodes,
        tail_parent,
    )

    from embodiedforge.basketball.finger_loads import LIFT

    rng = np.random.default_rng(23618)
    original = _rise_parameters()
    teacher = rng.normal(0, 0.005, (GAINS, design().shape[-1]))
    basis = tail_design(share_load=True)
    assert not basis[: LIFT.stop - START + 1].any()
    assert not basis[:, :15].any() and not basis[-1].any()
    assert not basis.flags.writeable
    prepared = tail_parent(teacher, 62e6)
    step = rng.normal(0, 0.008, (len(MODES), basis.shape[-1]))
    updated = tail_nodes(prepared, step, share_load=True)
    before = expand(original, teacher)["support_waves"]
    after = expand(original, updated)["support_waves"]
    np.testing.assert_array_equal(
        before[:, : LIFT.stop - grip.QUICK_SUPPORT.start],
        after[:, : LIFT.stop - grip.QUICK_SUPPORT.start],
    )
    np.testing.assert_array_equal(before[:, -1], after[:, -1])
    for i, row in zip(MODES, step, strict=True):
        np.testing.assert_allclose(
            after[i, -STEPS:] - before[i, -STEPS:],
            (basis @ row)[:, 12:],
            atol=1e-15,
            rtol=0,
        )
    with pytest.raises(ValueError, match="width"):
        expand(original, updated[:, :-1])
    with pytest.raises(ValueError, match="correction"):
        tail_nodes(prepared, step)
    with pytest.raises(ValueError, match="bound"):
        tail_nodes(prepared, np.full_like(step, 0.2), share_load=True)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_prepared_fixed_span_slide_uses_load_and_each_native_step(monkeypatch, factor):
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from record_g1_prepared import sliding_stats

    force = np.zeros((2, 79 * factor, 2, 3))
    speeds = np.zeros_like(force)
    spans = [slice(2 * factor, 77 * factor), slice(0, 75 * factor)]
    force[0] = 1
    speeds[0, :, 1, 2] = 60
    speeds[0, : 2 * factor] = 500
    speeds[0, 77 * factor :] = 500
    speeds[1] = 99
    force[0, 30 * factor, 1, 2] = 0.1
    speeds[0, 30 * factor, 1, 2] = 112

    got = sliding_stats(force, speeds, spans, factor)
    np.testing.assert_allclose(got["early_span_floor_n"], [0.1, 0])
    np.testing.assert_allclose(got["early_span_six_ms"], [150 - 2 / factor, 0])
    np.testing.assert_allclose(
        got["early_span_loaded_travel_mm"], [60 * (0.15 - 0.002 / factor), 0]
    )
    np.testing.assert_allclose(got["early_span_loaded_speed_mm_s"], [60, 0])
    steps = 75 * factor
    np.testing.assert_allclose(
        got["early_span_weighted_mm_s"], [60 * (steps - 1) / (steps * 6 - 1), 0]
    )
    np.testing.assert_allclose(
        got["early_peak_span_speed_mm_s"], np.hypot([112, 99], 2)
    )
    np.testing.assert_allclose(
        got["early_peak_span_travel_mm"][0],
        (np.hypot(60, 2) * (steps - 1) + np.hypot(112, 2)) * 0.002 / factor,
    )
    with pytest.raises(ValueError, match="150 ms"):
        sliding_stats(force, speeds, [slice(1, steps), spans[1]], factor)
    speeds[1, 0] = np.nan
    with pytest.raises(ValueError, match="150 ms"):
        sliding_stats(force, speeds, spans, factor)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_steady_transfer_is_on_the_motor_clock_with_measured_tangents(
    monkeypatch, factor
):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_rise_sharing as share
    from g1_contact_loss import NormalEquations
    from g1_rise_design import START, STEPS
    from g1_rise_exchange import CONTINUATION, displacement_margin

    from embodiedforge.basketball.finger_loads import LIFT
    from embodiedforge.basketball.hand_geometry import REGIONS

    rng = np.random.default_rng(20657 + factor)
    n = (STEPS + CONTINUATION) * factor
    onset, end = (LIFT.stop - START) * factor, STEPS * factor
    state = np.zeros((n + 1, 84))
    dx = rng.normal(0, 0.00035, (*state.shape, 2))
    force = rng.uniform(0.15, 0.4, (n, 2, 6))
    gap = rng.normal(0.00034, 0.00027, (n, 2, 5))
    df = rng.normal(0, 0.018, (*force.shape, 2))
    dg = rng.normal(0, 0.00018, (*gap.shape, 2))
    old = SimpleNamespace(force=force * 3, states=state.copy())
    state[end, 36:39] = [0.00021, 0.00161, -0.00029]
    tangent = SimpleNamespace(region_n=df, tips_m=dg)

    def evaluate(delta, term):
        c = SimpleNamespace(region_n=force + df @ delta, tips_m=gap + dg @ delta)
        loss = NormalEquations(2)
        if term == "reserve":
            share.reserve(loss, old, c, tangent, factor)
        elif term == "index":
            share.index_approach(loss, c, tangent, factor)
        else:
            displacement_margin(loss, old, state + dx @ delta, dx, factor)
        return loss

    baseline = {}
    for term in ("reserve", "index", "shift"):
        base = evaluate(np.zeros(2), term)
        baseline[term] = base.loss
        assert base.loss > 0 and np.isfinite(base.gram).all()
        for i, delta in enumerate(np.eye(2) * 1e-6):
            diff = evaluate(delta, term).loss - evaluate(-delta, term).loss
            assert diff / 2e-6 == pytest.approx(2 * base.gradient[i], rel=4e-6)

    force[:onset] = 30
    force[end:] = 0
    gap[: (211 - START) * factor] = 0.031
    state[:end] = state[end + 1 :] = 0.05
    assert evaluate(np.zeros(2), "reserve").loss == baseline["reserve"]
    assert evaluate(np.zeros(2), "shift").loss == baseline["shift"]
    # The final gap belongs to the right index, including continuation.
    before = evaluate(np.zeros(2), "index").loss
    gap[-1, 0] += 0.04
    gap[-1, 1, REGIONS.index("middle")] += 0.04
    assert evaluate(np.zeros(2), "index").loss == before
    gap[-1, 1, REGIONS.index("index")] += 0.04
    assert evaluate(np.zeros(2), "index").loss > before


def test_late_transfer_mining_repeats_short_dips_without_copying_other_trials(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from mine_g1_rise_tail import select

    scores = np.zeros(
        (2, 6),
        dtype=[
            (k, "<f8")
            for k in (
                "min_hand_n",
                "tail_peak_demand",
                "right_single_ms",
                "right_single_impulse_mns",
                "both_single_ms",
                "left_single_ms",
            )
        ],
    )
    scores["min_hand_n"][:] = 3
    scores["min_hand_n"][0, 2:4] = [1.49, 1.5]
    scores["tail_peak_demand"][1, 4] = 1
    scores["tail_peak_demand"][1, 5] = 0.999
    groups = [
        dict(kind="corner", profile=i, radius_mm=1.5, substeps=4) for i in range(2)
    ]
    selection, low, high = select(scores, groups, 0)
    assert (low, high) == (1, 1)
    assert sorted((c["profile"], c["substeps"], c["slots"]) for c in selection) == [
        (p, f, [slot]) for p, slot in enumerate((2, 4)) for f in (1, 2, 4)
    ]
    with_extra, *_ = select(scores, groups, 2)
    assert any(c["profile"] == 1 and 5 in c["slots"] for c in with_extra)
    assert all(5 not in c["slots"] for c in with_extra if c["substeps"] != 4)
    scores["min_hand_n"][1, 5] = np.nan
    with pytest.raises(ValueError, match="Nonfinite handoff"):
        select(scores, groups, 2)


@pytest.mark.parametrize("court", [True], indirect=True)
def test_wrist_mesh_minimum_and_active_jacobian(court):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    from g1_shell_loss import gap_row, library
    from g1_wrist_mesh import from_poses

    model = court[1]
    rng = np.random.default_rng(719312)
    data = mj.MjData(model)
    rotation = np.array([0.72, -0.36, 0.15, 0.49])
    data.qpos[3:7] = rotation / np.linalg.norm(rotation)
    data.qpos[7:36] = rng.normal(0, 0.15, 29)
    radius = float(model.geom("ball").size[0])
    for j, mesh in enumerate(library()):
        body = model.body(mesh.side + "_wrist_yaw_link").id
        mj.mj_kinematics(model, data)
        p = np.array([0.087, 0.132 if j else -0.132, 0.002])
        data.qpos[36:39] = data.xpos[body] + data.xmat[body].reshape(3, 3) @ p
        q = data.qpos.copy()
        pos = from_poses(model, q[None, None])
        np.testing.assert_allclose(pos[0, 0, j], p, atol=1e-12)
        batch = p + rng.normal(0, 0.0017, (4, 63, 3))
        gap, nearest = mesh.nearest(batch, radius, margin=0.00044)
        exact, expected = mesh.nearest(batch, radius, full=True)
        active = exact <= 0.44
        assert active.any() and not active.all()
        np.testing.assert_allclose(np.nanmin(gap, 1), exact.min(1), atol=1e-9, rtol=0)
        np.testing.assert_allclose(gap[active], exact[active], atol=1e-9, rtol=0)
        np.testing.assert_allclose(nearest[active], expected[active], atol=1e-12)
        _, near = mesh.nearest(p[None, None], radius)
        row = gap_row(model, data, body, near[0, 0])
        base = rng.normal(size=model.nv)

        def at(t, q=q, base=base, j=j, mesh=mesh):
            other = q.copy()
            mj.mj_integratePos(model, other, base, t)
            x = from_poses(model, other[None, None])[:, :, j]
            return other, mesh.nearest(x, radius, full=True)[0][0, 0] * 0.001

        h = 1e-7
        up, a = at(h)
        low, b = at(-h)
        np.testing.assert_allclose(
            row @ (up - low) / (2 * h), (a - b) / (2 * h), rtol=3e-7, atol=2e-9
        )
        np.testing.assert_allclose(row[:3], -row[36:39], atol=1e-12)


@pytest.mark.parametrize("court", [True], indirect=True)
def test_wrist_window_selects_a_plate_and_keeps_peak_and_closest_separate(court):
    pytest.importorskip("trimesh")
    from audit_g1_wrist_clearance import WristTrace
    from g1_support_sensors import GUARDS
    from render_g1_guard_window import choose, timeline

    records = np.array(
        [
            (138, -1.0, 5),
            (143, -0.2, GUARDS.index("right_plate_guard_contact")),
            (144, -0.5, GUARDS.index("left_rim_guard_contact")),
            (165, -0.7, 1),
        ],
        dtype=[
            ("nearest_guard_tick", float),
            ("min_guard_mm", float),
            ("nearest_guard_id", float),
        ],
    )
    assert choose(records) == (1, "right")
    with pytest.raises(ValueError, match="No plate"):
        choose(records[[0, 2, 3]])
    gap = np.array([[0.6, 0.3, 0.1, 0.2], [0.6, 0.3, 0.1, 0.2], [0.6, 0.2, -0.1, -0.2]])
    force = np.zeros_like(gap)
    force[-1, 2:] = [5, 3]
    clip = WristTrace(
        600,
        "right",
        np.empty((3, 4, 43)),
        gap,
        force,
        np.ones((3, 4, 2, 3)),
        gap.min(1),
        force.max(1),
        factor=4,
    )
    rows, chapters, count, focus = timeline(clip, False)
    assert focus == 3 and clip.time_ms(focus) == 301.5
    assert [r["tick"] for r in rows if r["mode"] == 1 and r["hold"] > 1] == [2, 3]
    assert [r["tick"] for r in rows if r["mode"] == 3] == [2, 3]
    assert [r["frame"] for r in rows] == list(
        np.cumsum([0] + [r["hold"] for r in rows[:-1]])
    )
    assert count == sum(r["hold"] for r in rows)
    assert all(0 <= c["frame"] < count for c in chapters)


@pytest.mark.parametrize("court", [True], indirect=True)
@pytest.mark.parametrize("factor", [1, 2, 4])
def test_refresh_release_uses_native_clock_noise_and_only_closed_poses(court, factor):
    pytest.importorskip("scipy")
    from g1_rise_cases import tail_inputs, training_trial
    from g1_rise_design import START
    from g1_rise_exchange import CONTINUATION
    from g1_rise_handoff import readouts

    source, _ = court
    slots = [21, 3]
    case = dict(
        kind="supplement", profile=4112, slots=slots, boundary=False, substeps=factor
    )
    trial = training_trial(None, case)
    w = _rise_parameters()
    _, _, path, history = tail_inputs(source, trial, slots, w, factor=factor)

    def teacher(sample):
        return np.tile(sample[-29:], (CONTINUATION + 1, 1))

    readings = readouts(teacher, trial, slots, path, history, factor)
    for i, j in enumerate(slots):
        tick = START + int(trial.delay[j])
        end = (grip.READOUT - tick) * factor
        states = path[i, tick * factor - 1 :, 1:].copy()
        a, u = readings[i].commands(states, factor)
        np.testing.assert_array_equal(a, history[i])
        np.testing.assert_array_equal(
            u, teacher(np.r_[trial.targets[j], a])[:CONTINUATION]
        )
        full = teacher(np.r_[trial.targets[j], a])
        complete, commands = readings[i].commands(states, factor, horizon=len(full))
        np.testing.assert_array_equal(complete, a)
        np.testing.assert_array_equal(commands, full)
        for bad in (0, -1, True, 1.0, len(full) + 1):
            with pytest.raises(ValueError, match="horizon"):
                readings[i].commands(states, factor, horizon=bad)
        # The release cannot use future poses or any of the integration substeps.
        states[end + 1 :, 21:36] += 0.05
        states[np.arange(len(states)) % factor != 0, 21:36] -= 0.03
        np.testing.assert_array_equal(readings[i].commands(states, factor)[1], u)
        states[end, 21:36] += grip.SAMPLES * 32 * grip.RESOLUTION_RAD
        changed, v = readings[i].commands(states, factor)
        np.testing.assert_array_equal(changed[: -grip.CHANNELS], a[: -grip.CHANNELS])
        np.testing.assert_allclose(
            changed[-grip.CHANNELS :] - a[-grip.CHANNELS :],
            32 * grip.RESOLUTION_RAD,
            rtol=0,
            atol=1e-12,
        )
        assert not np.array_equal(u, v)
        with pytest.raises(ValueError, match="Incomplete"):
            readings[i].commands(states[:end], factor)


@pytest.mark.parametrize("factor,lag", [(1, 0), (2, 4), (4, 10)])
def test_release_guide_accounts_for_the_exact_readout_deadline(
    monkeypatch, factor, lag
):
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_release_guide import means_jacobian

    prefix = grip.EARLY_WINDOWS * grip.SAMPLES + lag
    total = grip.WINDOWS * grip.SAMPLES
    count = total - prefix
    rng = np.random.default_rng(91533)
    dx = rng.normal(size=((count + 6) * factor + 1, 84, 3))
    truth = np.zeros((grip.WINDOWS - grip.EARLY_WINDOWS, grip.CHANNELS, 3))
    for i in range(count):
        truth[(i + lag) // grip.SAMPLES] += dx[(i + 1) * factor, 21:36] / grip.SAMPLES
    # The initial state, future commands, non-encoder positions, and all
    # intermediate substeps are outside these closed observation windows.
    dx[0] = np.nan
    dx[count * factor + 1 :] = np.nan
    dx[np.arange(len(dx)) % factor != 0] = np.nan
    dx[:, :21] = np.nan
    dx[:, 36:] = np.nan
    np.testing.assert_allclose(
        means_jacobian(dx, prefix, factor), truth.reshape(-1, 3), rtol=0, atol=1e-14
    )
    with pytest.raises(ValueError, match="delayed"):
        means_jacobian(dx[: count * factor], prefix, factor)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_fixed_grip_counts_interrupted_samples_once_per_clock(monkeypatch, factor):
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_fixed_grip import compare, weakest

    from embodiedforge.basketball.finger_loads import THRESHOLD_N

    force = np.ones((75 * factor, 2, 3))
    force[1, 1, 2] = 0.021
    force[1, 0, 1] = 0.041
    force[-1, 1, 1] = THRESHOLD_N
    assert weakest(force, 115, factor) == (
        115,
        115 + 2 / factor,
        1,
        2,
        0.021,
        4 / factor,
    )
    with pytest.raises(ValueError, match="150 ms"):
        weakest(force[:-1], 115, factor)
    scores = np.zeros(
        4,
        [
            (key, "<f8")
            for key in (
                "early_span_floor_n",
                "early_span_loaded_travel_mm",
                "early_span_weighted_mm_s",
                "peak_guard_n",
                "peak_demand",
                "best_150ms_floor_n",
                "left_unloaded_ms",
                "right_unloaded_ms",
            )
        ],
    )
    scores["early_span_floor_n"] = [0.13, 0.12, 0.03, 0.11]
    current = scores.copy()
    current["early_span_floor_n"] = [THRESHOLD_N, 0.06, 0.03, 0.3]
    current["best_150ms_floor_n"] = [0.3, 0.08, 0.03, 0.35]
    result = compare(current, scores)
    assert result["lost_fixed"] == [0, 1]
    assert result["lost_but_other_span"] == 1
    assert result["interrupted_fixed"] == 3
    assert result["interrupted_six"] == 2


def test_fixed_grip_replay_keeps_new_losses_and_every_native_frame(
    monkeypatch, tmp_path
):
    from types import SimpleNamespace

    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    pytest.importorskip("PIL")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_fixed_grip_replay import order
    from render_g1_fixed_grip import movie_info

    data = np.zeros((4, 5), dtype=[("floor_n", "<f8"), ("tip", "<i4")])
    data[1]["floor_n"] = [0.18, 0.25, 0.08, 0.22, 0.29]
    data[2]["floor_n"] = [0.07, 0.08, 0.03, 0.09, 0.22]
    data[2]["tip"] = [0, 0, 1, 1, 1]
    assert order(data) == [0, 3, 1]
    data[2]["floor_n"] = 0.33
    with pytest.raises(ValueError, match="No loss"):
        order(data)
    (tmp_path / "run.json").write_text("{}")
    audit = dict(
        shots=5,
        update_hashes=["u", "v", "w"],
        teacher_policy_sha256="a",
        court_sha256="b",
        span_ms=150,
        scores=[{}, {}, dict(lost_fixed=[0, 1, 3]), dict(lost_fixed=[1, 4])],
    )
    clips = []
    for i, factor in zip([0, 3, 1], [1, 4, 2], strict=True):
        ticks = 15 * factor + 1
        force = np.full((3, ticks), 0.35)
        force[1, 6 * factor] = 0.06
        c = SimpleNamespace(
            index=i,
            name=str(i),
            finger="右食指",
            clock=np.arange(ticks) * 2 / factor + 100,
            start=112,
            step_ms=2 / factor,
            focus=6 * factor,
            force=force,
            tips=force[:, :, None, None],
            mesh_mm=force * -0.2,
            gap_mm=force * -0.15,
            velocity=np.zeros((3, ticks, 3)),
            radius=0.12,
            lost_ms=[2 / factor, 0],
            floor_n=[0.06, 0.35],
            displacement_mm=[3.0, 3.3],
            max_error=1e-9,
        )
        clips.append(c)
    info = movie_info(tmp_path, audit, clips)
    assert info["recovered"] == [0, 3]
    assert info["still_weak"] == [1]
    assert info["new_losses"] == [4]
    spans = [
        (row["frame"], row["hold"]) for shot in info["samples"] for row in shot["rows"]
    ]
    spans += [
        (ch["frame"], ch["hold"]) for ch in info["chapters"] if ch["kind"] != "motion"
    ]
    end = 0
    for frame, hold in sorted(spans):
        assert frame == end
        end += hold
    assert end == info["frames"]
    assert [r["rows"][1]["hold"] for r in info["samples"]] == [8, 2, 4]


@pytest.mark.parametrize("court", [True], indirect=True)
def test_friction_trial_matches_both_native_cone_branches_and_derivatives(court):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adjoint import LaunchAdjoint
    from embodiedforge.basketball.contact_tangent import (
        GRIP_TIPS,
        ContactPrograms,
        ContactTangent,
    )
    from embodiedforge.basketball.hand_geometry import contact_name
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import SIDES

    _, model = court
    sim = LaunchAdjoint(model)
    initial, base = reference(model)
    x = np.r_[initial, np.zeros(model.nv)]
    start = sim.forward(x, base[:69]).states[-1]
    control = base[69:92]
    trace = sim.forward(start, control)
    programs = ContactPrograms()
    original = ContactTangent(sim, sliding=True, compact=True, programs=programs)
    friction = ContactTangent(sim, friction=True, compact=True, programs=programs)
    result = friction.measure(trace)
    for name, array in vars(original.measure(trace)).items():
        np.testing.assert_allclose(getattr(result, name), array, rtol=1e-10, atol=1e-10)
    pads = {
        model.geom(contact_name(side, digit)).id: (h, i)
        for h, side in enumerate(SIDES)
        for i, digit in enumerate(GRIP_TIPS)
    }
    ball = model.geom("ball").id
    data = mj.MjData(model)
    data.qpos[:] = start[: model.nq]
    data.qvel[:] = start[model.nq :]
    rows = []
    for t, command in enumerate(control):
        data.ctrl[:] = command
        mj.mj_step(model, data)
        accel = np.empty(data.nefc)
        mj.mj_mulJacVec(model, data, accel, data.qacc)
        trial = (data.efc_aref - accel) * data.efc_D
        for k, c in enumerate(data.contact):
            pad = sum(c.geom) - ball
            at = c.efc_address
            if at < 0 or ball not in c.geom or pad not in pads:
                continue
            key = (t, *pads[pad])
            wrench = np.empty(6)
            mj.mj_contactForce(model, data, k, wrench)
            need = np.linalg.norm(trial[at + 1 : at + 3] / c.friction[:2])
            shear = np.linalg.norm(wrench[1:3] / c.friction[:2])
            rows.append(
                (
                    result.tip_normal_n[key],
                    wrench[0],
                    result.stick_normal_n[key],
                    trial[at],
                    result.stick_required_n[key],
                    need,
                    min(result.tip_normal_n[key], result.stick_required_n[key]),
                    shear,
                )
            )
    data = np.array(rows)
    np.testing.assert_allclose(data[:, ::2], data[:, 1::2], atol=1e-5, rtol=2e-6)
    loaded = data[:, 1] > 0.1
    assert np.any(loaded & (data[:, 3] > data[:, 5]))
    assert np.any(loaded & (data[:, 3] < data[:, 5]))
    direction = np.random.default_rng(665823).normal(size=control.shape)
    direction[:, :12] = 0
    direction /= np.linalg.norm(direction)
    _, d = friction.push(trace, direction[..., None])
    h = 1e-7
    plus, minus = [
        friction.measure(sim.forward(start, control + s * h * direction))
        for s in (1, -1)
    ]
    for key in ("tip_normal_n", "stick_normal_n", "stick_required_n"):
        native = (getattr(plus, key) - getattr(minus, key)) / (2 * h)
        np.testing.assert_allclose(
            getattr(d, key)[..., 0], native, rtol=3e-4, atol=2e-4
        )


def test_friction_cone_utilization_and_work_keep_signs(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_pad_friction import DTYPE, metrics, resolve

    mu = np.array([0.6, 0.9])
    shear = np.array([0.36, -0.72])
    v = np.array([-0.03, 0.04])
    assert resolve(1.0, shear, mu, v) == pytest.approx((1.0, 50.0, -0.0396))
    with pytest.raises(ArithmeticError, match="outside"):
        resolve(0.9, shear, mu, v)
    with pytest.raises(ValueError, match="positive"):
        resolve(1.0, shear, mu * 0, v)
    batch = np.zeros(3, dtype=DTYPE)
    batch["normal_n"] = [0.1, 1.0, 3.0]
    batch["utilization"] = [1.0, 1.0, 0.4]
    batch["speed_mm_s"] = [200.0, 50.0, 10.0]
    batch["signed_power_w"] = [2.0, -0.04, 0.02]
    m = metrics(batch)
    assert m["samples"] == 2 and m["near_limit"] == 1
    assert m["near_load_fraction"] == 0.25
    assert m["weighted_speed_mm_s"] == 20.0
    assert m["near_travel_mm"] == 0.1
    assert m["opposing_mj"] == pytest.approx(0.08)
    assert m["assisting_mj"] == pytest.approx(0.04)


def test_rise_friction_summary_keeps_variants_separate_and_counts_ms(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_rise_friction import TYPE, summary

    groups = []
    for f in (1, 2, 4):
        v = np.zeros((55 * f, 3, 2, 3), dtype=TYPE)
        v["normal_n"][:, :, 0, 0] = 1
        v["normal_n"][:, 2, 1, 2] = 2
        v["utilization"][:, 2, 1, 2] = 1
        v["speed_mm_s"][:, 2, 1, 2] = 80
        v["speed_mm_s"][25 * f :, 2, 1, 2] = 20
        groups.append((v, f))
    early = summary(groups)
    assert len(early) == 3 and early[0]["near_load_fraction"] == 0
    last = early[-1]
    assert last["nominal"]["travel_mm"][1][2] == pytest.approx(4)
    assert last["mean"]["limited_ms"][1][2] == 50
    assert last["always_limited"][1][2] == 3
    assert last["no_support"][0][2] == 3
    assert last["near_load_fraction"] == pytest.approx(2 / 3)
    assert summary(groups, full=True)[-1]["mean"]["travel_mm"][1][2] == pytest.approx(
        5.2
    )


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_rise_friction_gradient_on_saturated_and_sticking_contacts(monkeypatch, factor):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_loss import NormalEquations
    from g1_rise_design import START, STEPS
    from g1_rise_friction import penalty

    n = STEPS * factor
    shape = (n, 2, 3)
    rng = np.random.default_rng(773326)
    old = SimpleNamespace(force=rng.uniform(1.0, 8.0, size=shape))
    fields = dict(
        tip_normal_n=rng.uniform(0.2, 0.75, size=shape),
        stick_normal_n=rng.uniform(-1, 3, size=shape),
        stick_required_n=rng.uniform(0.1, 6.0, size=shape),
        slip_m_s=rng.normal(0, 0.07, size=(*shape, 3)),
    )
    jac = {k: rng.normal(0, 0.05, size=(*v.shape, 2)) for k, v in fields.items()}

    def score(z):
        c = SimpleNamespace(**{k: v + jac[k] @ z for k, v in fields.items()})
        loss = NormalEquations(2)
        report = penalty(loss, old, c, SimpleNamespace(**jac), factor)
        return loss, report

    ref, measured = score(np.zeros(2))
    assert 0 < measured["near_limit_load_fraction"] < 1 and np.isfinite(ref.gram).all()
    for j, delta in enumerate(np.eye(2) * 2e-6):
        diff = score(delta)[0].loss - score(-delta)[0].loss
        assert diff / 4e-6 == pytest.approx(2 * ref.gradient[j], rel=1e-5)
    for v in fields.values():
        v[: (165 - START) * factor] = np.nan
    assert score(np.zeros(2))[0].loss == ref.loss


@pytest.mark.parametrize("court", [True], indirect=True)
@pytest.mark.parametrize("factor,through_rise", [(1, False), (2, True), (4, True)])
def test_wrist_screen_matches_all_physical_poses(court, factor, through_rise):
    pytest.importorskip("torch")
    pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    import g1_rise_cases as cases
    import screen_g1_prepared as screen
    from g1_shell_loss import library
    from g1_tip_sharing import distribution
    from g1_wrist_mesh import from_poses

    from embodiedforge.basketball.finger_loads import LIFT

    source, _ = court
    case = dict(
        kind="supplement", profile=4112, slots=[21], boundary=False, substeps=factor
    )
    trial = cases.training_trial(None, case)
    weights = _rise_parameters()
    rng = np.random.default_rng(5103)
    weights["support_waves"][0] = rng.normal(0, 1e-5, weights["support_waves"][0].shape)
    weights["waves"][0] = rng.normal(0, 1e-4, weights["waves"][0].shape)
    options = dict(factor=factor, slots=case["slots"], through_rise=through_rise)
    base = screen.measure(source, trial, None, weights, **options)
    meshes = library()
    record = screen.measure(
        source, trial, None, weights, meshes=meshes, tip_shares=True, **options
    )
    for name in base.dtype.names:
        np.testing.assert_array_equal(record[name], base[name])
    m, lag, _, x, raw = next(
        cases.replay_prepared(source, trial, case["slots"], [weights], factor=factor)
    )
    assert lag[0] == 10
    start = grip.PREPARED_SUPPORT.start
    last = grip.START if through_rise else grip.LIFT.start
    clock = np.arange(start * factor, last * factor)
    poses = x[:, clock + lag[0] * factor - 1, 1 : 1 + m.nq]
    centers = from_poses(m, poses)
    radius = float(m.geom("ball").size[0])
    gaps = np.stack(
        [
            mesh.nearest(centers[:, :, i], radius, full=True)[0][0]
            for i, mesh in enumerate(meshes)
        ],
        axis=1,
    )
    tick, side = np.unravel_index(np.argmin(gaps), gaps.shape)
    row = record[0]
    assert row["shell_side"] == side
    assert row["shell_tick"] * factor + row["shell_substep"] == clock[tick]
    assert row["min_shell_mm"] == pytest.approx(gaps.min(), abs=1e-9)
    assert row["shell_overlaps"] == (gaps < 0).sum()
    shares_start = (row["share_tick"] + lag[0]) * factor + row["share_substep"]
    pads = screen.patch_forces(raw[0, shares_start : shares_start + 75 * factor])
    tips = pads[..., screen.TIPS]
    assert tips.min() == pytest.approx(row["early_tip_floor_n"])
    h = distribution(tips, shares_start * 2 / factor, factor)
    for j, name in enumerate(screen.SIDES):
        assert row[f"{name}_dominant_ms"] == h["dominant_ms"][j]
        assert row[f"{name}_peak_fraction"] == pytest.approx(h["peak_fraction"][j])
        assert row[f"{name}_strongest_fraction"] == pytest.approx(
            h["dominant_impulse_ns"][j] / h["impulse_ns"][j].sum()
        )
    if through_rise:
        late = gaps[clock >= LIFT.stop * factor]
        assert row["tail_min_shell_mm"] == pytest.approx(late.min(), abs=1e-9)


def test_wrist_screen_selects_unloaded_penetration_on_the_correct_interval(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import screen_g1_prepared as screen
    from mine_g1_prepared import worst
    from mine_g1_rise_tail import select

    groups = [dict(kind="supplement", profile=17, boundary=True, substeps=1)]
    arr = np.zeros((1, 4), screen.record_type(True, ()))
    arr["min_hand_n"] = 3.0
    arr["early_tip_floor_n"] = 0.24
    arr["min_guard_mm"] = 0.22
    arr["min_shell_mm"] = [[0.15, -0.07, 0.11, -0.013]]
    arr["tail_min_shell_mm"] = [[0.18, 0.2, 0.11, -0.013]]
    arr["shell_overlaps"] = arr["unloaded_overlaps"] = [[0, 4, 0, 2]]
    summary = screen.summarize(arr)
    assert summary["guard_contacts"] == 0
    assert summary["shell_overlap_shots"] == 2
    assert summary["shell_overlap_ticks"] == summary["unloaded_overlap_ticks"] == 6
    assert screen.extreme_cases(arr, groups, 1)[0]["slots"] == [0, 1, 3]
    all_cases, failed = worst(arr, groups, keep=0, early=True, repeat_failures=True)
    assert failed == 2
    assert [c["slots"] for c in all_cases] == [[1, 3]] * 3
    late, weak, saturated = select(arr, groups, 0)
    assert weak == saturated == 0
    assert [c["slots"] for c in late] == [[3]] * 3
    assert [c["substeps"] for c in late] == [1, 2, 4]


def test_grip_challenge_excludes_whole_profiles_and_never_reuses_one(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_grip_challenge import choose, profile
    from screen_g1_prepared import DTYPE

    groups = [
        dict(kind="paired", profile=i, nominal=bool(i % 2), substeps=4)
        for i in range(10)
    ]
    x = np.zeros((10, 4), dtype=DTYPE)
    x["min_guard_mm"] = x["early_tip_floor_n"] = 0.5
    x["min_guard_mm"][:3, 1] = [-0.11, -0.083, -0.015]
    x["early_tip_floor_n"][:4, 3] = [0.01, 0.02, 0.03, 0.04]
    x["peak_demand"][:5, 2] = 1.04
    x["peak_tip_n"][:, 1] = np.arange(10)
    used = {profile(dict(groups[0], nominal=True, substeps=2)), ("supplement", 1)}
    first = choose(x, groups, used, keep=1)
    assert [(item["case"]["profile"], item["case"]["slots"]) for item in first] == [
        (1, [1]),
        (2, [3]),
        (3, [2]),
        (9, [1]),
    ]
    second = choose(
        x, [dict(g, substeps=1, nominal=False) for g in groups], used, keep=1
    )
    assert len({profile(entry["case"]) for entry in first + second}) == 8
    with pytest.raises(ValueError, match="Not enough new"):
        choose(x, groups, used.copy(), keep=1)
    x["peak_tip_n"][1, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        choose(x, groups, set(), keep=1)


def test_quantized_contact_check_rejects_both_kinds_of_branch_change(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_check import native_derivative

    mask = (1 << 73) + 3
    center = np.array([[mask, 3, 17, -4]], dtype=object)

    def local(h):
        key = center.copy()
        if h > 2e-8:
            key[0, -1] += 1
        if h < -1e-7:
            key[0, 0] += 1
        return 13 * h if np.array_equal(key, center) else 1e6, key

    result = native_derivative(local, center, encoder_width=2)
    trials = result["trials"]
    assert result["native"] == pytest.approx(13)
    assert trials[-1]["step"] == 1e-9
    assert not trials[0]["same_contacts"] and not trials[0]["same_encoders"]
    assert trials[3]["same_contacts"] and not trials[3]["same_encoders"]
    assert sum(t["same_contacts"] and t["same_encoders"] for t in trials) == 3
    with pytest.raises(ArithmeticError, match="encoder changes in 9"):
        native_derivative(
            lambda h: (13 * h, center + [0, 0, 0, 1]), center, encoder_width=2
        )
    with pytest.raises(
        ArithmeticError, match="Contact changes in 9, encoder changes in 0"
    ):
        native_derivative(
            lambda h: (13 * h, center + [1, 0, 0, 0]), center, encoder_width=2
        )
    with pytest.raises(ValueError, match="signature"):
        native_derivative(local, center, encoder_width=center.shape[-1])
    with pytest.raises(ValueError, match="lengths"):
        native_derivative(lambda h: (h, center[0]), center, encoder_width=2)


def test_surface_speed_residual_scales_with_clock_and_includes_new_contacts(
    monkeypatch,
):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_loss import NormalEquations
    from g1_rise_design import PRE, START, STEPS
    from g1_rise_friction import receive

    rng = np.random.default_rng(81922)
    shape = (STEPS, 2, 3)
    forces = rng.uniform(0.025, 0.3, size=shape)
    velocities = rng.normal(0, 0.065, size=(*shape, 3))
    # Mark a newly loaded right index and include exactly the threshold.
    j = (slice(190 - START, None), 1, 0)
    forces[j] = 0.5
    velocities[j] = [0.084, 0.063, 0]
    forces[190 - START, 1, 0] = 0.1
    fields = dict(tip_normal_n=forces, slip_m_s=velocities)
    jac = {k: rng.normal(0, 0.03, size=(*v.shape, 2)) for k, v in fields.items()}
    old = SimpleNamespace(pad_travel_mm=np.full((2, 3), 4.0))
    active = forces[PRE:] > 0.1
    truth = (np.linalg.norm(velocities[PRE:], axis=-1) * active).sum(0) * 2
    expected = truth.max() - 4.0

    def score(z, factor):
        values = {k: (v + jac[k] @ z).repeat(factor, 0) for k, v in fields.items()}
        columns = {k: v.repeat(factor, 0) for k, v in jac.items()}
        loss = NormalEquations(2)
        report = receive(
            loss, old, SimpleNamespace(**values), SimpleNamespace(**columns), factor
        )
        return loss, report

    ref, info = score(np.zeros(2), 1)
    assert info["right_index_travel_mm"] == pytest.approx(29 * 2 * 0.105)
    assert info["max_extra_travel_mm"] == pytest.approx(expected)
    for f in (1, 2, 4):
        loss, live = score(np.zeros(2), f)
        assert live == pytest.approx(info)
        assert loss.loss / f == pytest.approx(ref.loss)
        np.testing.assert_allclose(loss.gram / f, ref.gram, rtol=1e-11)
        for i, dx in enumerate(1e-6 * np.eye(2)):
            diff = (score(dx, f)[0].loss - score(-dx, f)[0].loss) / 2e-6
            assert diff == pytest.approx(2 * loss.gradient[i], rel=1e-6)
    old.pad_travel_mm = None
    with pytest.raises(ValueError, match="reference travel"):
        score(np.zeros(2), 1)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_fixed_tip_impulse_distinguishes_three_light_contacts(monkeypatch, factor):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_tip_sharing import distribution, summary

    force = np.ones((75, 2, 3))
    force[:25, 1] = (1.0, 18.0, 1.0)
    force[25:50, 1] = (19.0, 0.05, 0.95)
    force[:, 0] = 0.0
    force = force.repeat(factor, axis=0)
    a = distribution(force, 116.0, factor)
    assert a["dominant_ms"].tolist() == [0.0, 100.0]
    assert a["dominant_with_three_ms"].tolist() == [0.0, 50.0]
    assert a["unloaded_ms"].tolist() == [150.0, 0.0]
    assert a["peak_at_ms"].tolist() == [-1.0, 166.0]
    assert a["peak_fraction"][1] == pytest.approx(0.95)
    np.testing.assert_array_equal(a["peak_force_n"][1], force[25 * factor, 1])
    np.testing.assert_allclose(a["impulse_ns"][1], np.array([21, 19.05, 2.95]) * 0.05)
    assert a["dominant_impulse_ns"][1] == pytest.approx(38 * 0.05)
    result = summary(np.stack([a, a]))
    assert result["right"]["strongest_fraction"] == pytest.approx(38 / 43)
    assert result["right"]["fractions"]["middle"] == pytest.approx(19.05 / 43)
    assert result["right"]["dominant_shots"] == 2
    assert result["left"]["strongest_fraction"] is None
    assert result["left"]["fractions"]["middle"] is None
    force[0, 1, 0] = np.nan
    with pytest.raises(ValueError, match="150 ms"):
        distribution(force, 116.0, factor)


def test_release_guide_recomputes_local_actor_slope_at_changed_readout(
    monkeypatch, tmp_path
):
    from concurrent.futures import ThreadPoolExecutor

    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_release_guide as guided
    from g1_rise_exchange import CONTINUATION

    from embodiedforge.basketball import policy

    class Curve(torch.nn.Module):
        source_sha256 = "guide-check"

        def __init__(self):
            super().__init__()
            self.register_buffer("center", torch.zeros(1))

        def forward(self, x):
            return torch.sin(x[:, None, -29:]).expand(-1, CONTINUATION, -1)

    with monkeypatch.context() as patch:

        class Model:
            @staticmethod
            def from_xml_path(path):
                return object()

        patch.setattr(guided.mj, "MjModel", Model)
        patch.setattr(policy, "read_checkpoint", lambda *args: (Curve(), None))
        patch.setattr(torch, "set_num_threads", lambda _: None)
        guide = guided.LaunchGuide(tmp_path, {"checkpoint_sha256": "guide-check"})

    def compute(angle):
        current = np.full(grip.WIDTH, angle)
        command = np.full((CONTINUATION, 29), np.sin(angle))
        return guide.jacobian(np.zeros(2), current, command, 2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(compute, (0.0, 0.71))
    np.testing.assert_allclose(
        first[:, :, -29:], np.tile(np.eye(29), (CONTINUATION, 1, 1))
    )
    np.testing.assert_allclose(second, first * np.cos(0.71))
    assert guide.report()["linearizations"] == 2
    assert len(guide.report()["checks"]) == 1
    with pytest.raises(AssertionError):
        guide.jacobian(
            np.zeros(2), np.zeros(grip.WIDTH), np.ones((CONTINUATION, 29)), 1
        )
    assert guide.report()["linearizations"] == 2


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_pickup_load_distribution_limits_peak_and_terminal_shift(monkeypatch, factor):
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_loss import NormalEquations
    from g1_early_loss import spread_load

    force = np.full((100, 2, 3), 4.0)
    force[14, 0] = (0.31, 20.65, 0.71)
    force[19, 1] = (22.98, 0.63, 0.23)
    force[51, 0] = (0.28, 1.1, 18.32)
    rng = np.random.default_rng(17998)
    df = rng.normal(size=(*force.shape, 4))
    pos = np.array([0.0015, 0.00049, -0.00028])
    dx = rng.normal(0, 0.0002, (3, 4))

    def compute(z, n, *, width=4):
        loss = NormalEquations(width)
        spread_load(
            loss,
            (force + df @ z).repeat(n, axis=0),
            df[..., :width].repeat(n, axis=0),
            slice(10 * n, 85 * n),
            pos + dx @ z,
            dx[:, :width],
            n,
        )
        return loss

    z = np.zeros(4)
    old = compute(z, 1)
    new = compute(z, factor)
    assert old.loss > 0
    assert new.loss / factor == pytest.approx(old.loss)
    np.testing.assert_allclose(new.gradient / factor, old.gradient)
    np.testing.assert_allclose(new.gram / factor, old.gram)
    for direction in np.eye(len(z)):
        step = 2e-7
        plus, minus = (compute(d * step * direction, factor, width=0) for d in (1, -1))
        native = (plus.loss - minus.loss) / (2 * step)
        assert native == pytest.approx(2 * new.gradient @ direction, rel=2e-7)

    # Merely closing the grip harder cannot remove the share residual.
    for scale in (1, 1.2):
        force[:] = scale * np.array([1.0, 17.0, 1.0])
        pos[:] = 0
        value = compute(z, factor)
        if scale == 1:
            first = value.loss
        else:
            assert value.loss == pytest.approx(first * scale**2)
    force[:] = (2.0, 15.0, 2.0)
    assert compute(z, factor).loss == 0


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_spreading_force_accounts_for_slip_on_every_pad(monkeypatch, factor):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_loss import NormalEquations
    from g1_early_loss import preserve_paths, reference
    from g1_rise_loss import SLIP

    rng = np.random.default_rng(19012)
    force = rng.uniform(1, 8, size=(104, 2, 3))
    velocity = rng.uniform(0.01, 0.03, size=(*force.shape, 3))
    contacts = SimpleNamespace(region_n=force, slip_m_s=velocity)
    old = reference(None, None, contacts, 1, continuous=True)
    f0 = force[old.span]
    v = velocity[old.span, :, SLIP]
    speeds = np.sqrt((v * v).sum(-1) + 0.002**2)
    assert old.path_limit_mm == pytest.approx(speeds.sum(0).max() * 2)
    f0[33, 1, 1] = 0
    dv = rng.uniform(-0.04, 0.04, size=(*speeds.shape, 2))
    df = rng.normal(size=(*f0.shape, 2))

    def compute(x, n):
        loss = NormalEquations(2)
        preserve_paths(
            loss,
            old,
            (f0 + df @ x).repeat(n, axis=0),
            df.repeat(n, axis=0),
            (speeds + 0.005 + dv @ x).repeat(n, axis=0),
            dv.repeat(n, axis=0),
            n,
        )
        return loss

    z = np.zeros(2)
    first, current = (compute(z, n) for n in (1, factor))
    assert current.loss / factor == pytest.approx(first.loss)
    np.testing.assert_allclose(current.gradient / factor, first.gradient)
    np.testing.assert_allclose(current.gram / factor, first.gram)
    for d in np.eye(2):
        eps = 1e-6
        diff = (compute(d * eps, factor).loss - compute(-d * eps, factor).loss) / (
            2 * eps
        )
        assert diff == pytest.approx(2 * current.gradient @ d, rel=1e-7)


def test_transfer_balance_keeps_derivatives_between_separated_pads(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    pytest.importorskip("mujoco")
    pytest.importorskip("scipy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_loss import NormalEquations
    from g1_rise_design import PRE, START, STEPS
    from g1_rise_friction import receive
    from g1_rise_sharing import balance, second_clearance

    # Every finger is equally far from the ball at a crossing.
    v, slope = second_clearance(np.full((1, 3), 0.00031), np.eye(3)[None])
    np.testing.assert_allclose(v, 0.00031)
    np.testing.assert_allclose(slope, np.full((1, 3), 1 / 3))
    v, slope = second_clearance(np.array([1.0, -1.0, 0.0015]), np.eye(3))
    np.testing.assert_allclose(v, 0.0015)
    np.testing.assert_allclose(slope, [0, 0, 1])
    with pytest.raises(ValueError, match="three fingertips"):
        second_clearance(np.ones(2), np.eye(2))

    rng = np.random.default_rng(89374)
    shape = (STEPS, 2, 3)
    force = np.zeros((STEPS, 2, 6))
    force[:, :, 0] = 6.0
    force[:, 0, 1] = rng.uniform(0.06, 0.2, STEPS)
    gaps = rng.uniform(0.00013, 0.0014, shape)
    gaps[:, :, 0] = -0.00065
    velocity = rng.normal(0, 0.04, size=(*shape, 3))
    normal = rng.uniform(0.08, 0.22, size=shape)
    # Contact-series order and velocity order differ. The final right
    # middle travels 6 mm. Neither the 280–380 ms segment nor the last
    # substep at exactly 0.1 N should enter its 380–440 ms comparison.
    normal[190 - START :, 1, 1] = 1.0
    normal[-1, 1, 1] = 0.1
    velocity[190 - START :, 1, 1] = [0.08, 0.06, 0.0]
    measures = dict(tips_m=gaps, region_n=force, slip_m_s=velocity, tip_normal_n=normal)
    jac = {
        key: rng.normal(0, scale, size=(*value.shape, 3))
        for (key, value), scale in zip(
            measures.items(), (0.0004, 0.16, 0.04, 0.06), strict=True
        )
    }
    jac["region_n"][:, 1] = 0
    # One column changes a separated pad alone.
    for key in jac:
        if key != "tips_m":
            jac[key][..., 2] = 0
    jac["tips_m"][:, 0, :, 2] = 0
    jac["tips_m"][:, 1, :, 2] = [0, 0.0004, 0.0004]

    def score(delta, f):
        live = {k: (x + jac[k] @ delta).repeat(f, 0) for k, x in measures.items()}
        columns = {k: v.repeat(f, 0) for k, v in jac.items()}
        old = SimpleNamespace(
            force=force.repeat(f, 0),
            pad_travel_mm=np.full((2, 3), 15.0),
            finish_travel_mm=np.full((2, 3), 4.0),
        )
        assert PRE + START < 190
        args = (old, SimpleNamespace(**live), SimpleNamespace(**columns), f)
        loss = NormalEquations(3)
        balance(loss, *args)
        report = receive(loss, *args, balance=True)
        return loss, report

    base, info = score(np.zeros(3), 1)
    assert info["max_extra_middle_mm"] == pytest.approx(29 * 2 * 0.10 - 4)
    assert base.gradient[2] > 0
    for f in (1, 2, 4):
        current, report = score(np.zeros(3), f)
        assert report == pytest.approx(info)
        assert current.loss / f == pytest.approx(base.loss)
        np.testing.assert_allclose(current.gram / f, base.gram, rtol=2e-11)
        for i, dx in enumerate(1e-6 * np.eye(3)):
            diff = (score(dx, f)[0].loss - score(-dx, f)[0].loss) / 2e-6
            assert diff == pytest.approx(2 * current.gradient[i], rel=1e-6)


def test_cadence_feedback_preserves_timing_and_bounds(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, m = court
    actor = _hold_actor(m)
    hold = actor.hold_feedback
    with pytest.raises(ValueError, match="corner"):
        hold.enable_cadence()
    hold.enable_corner()
    actor.requires_grad_(False)
    target = actor.center.new_tensor([[2.6, 0.0]])
    observation = torch.cat((target, actor.center), dim=1)
    original = actor(observation)
    original_early = actor.lift_delta(actor.center[:, :120])
    original_support = actor.support_delta(actor.center[:, :30])
    hold.enable_cadence()
    actor.requires_grad_(False)
    c = actor.cadence_feedback
    c.restore[0] = 0.01
    c.plate[:, 0] = -0.01
    c.catch[:, 1] = 0.003
    c.drive[:, 2] = 0.005
    # All inactive changes must remain exactly zero on the reference input.
    assert torch.equal(original, actor(observation))
    assert torch.equal(original_early, actor.lift_delta(actor.center[:, :120]))
    assert torch.equal(original_support, actor.support_delta(actor.center[:, :30]))
    c.support[0] = c.support.new_tensor([1.0, -2.0, -1.0, 0.0, -1.0, 0.0])
    c.wrist[0] = c.support[0]
    c.lift[0] = 1.0
    actor.wrist_feedback.predictor[-1][0, 0] = 1.0
    offsets = actor.center.new_zeros((2, grip.WIDTH))
    offsets[1, 30:] = torch.nan
    torch.testing.assert_close(c.preparation(offsets), offsets.new_full((2, 1), 0.978))
    support = actor.support_delta(actor.center[:, :30]) - original_support
    index = grip.WRIST.readout - grip.PREPARED_SUPPORT.start
    assert torch.count_nonzero(support[:, :index]) == 0
    assert torch.count_nonzero(support[:, index + 8 :]) == 0
    assert torch.count_nonzero(support) == 8
    torch.testing.assert_close(
        support[0, index : index + 8, 15], support.new_full((8,), -0.00978)
    )
    offsets[1, 30:45] = 0.0
    pulse = c.wrist_delta(actor, offsets)
    assert torch.equal(pulse[0], pulse[1])
    assert torch.count_nonzero(pulse[:, :, :15]) == 0
    lower, upper = c.wrist_bounds(actor)
    assert torch.all((pulse >= lower) & (pulse <= upper))
    offsets[1, 45:120] = 0.0
    assert torch.equal(c.response(offsets)[0], c.response(offsets)[1])
    adjusted, gain = c.calibrated(actor, observation)
    assert gain.item() == 1.0
    assert torch.equal(adjusted[:, :47], observation[:, :47])
    torch.testing.assert_close(
        observation[:, 47:] - adjusted[:, 47:], adjusted.new_full((1, 150), 0.00001)
    )
    assert tuple(c.release_wave().shape) == tuple(actor.base.shape)
    assert torch.count_nonzero(c.release_wave()[66:]) == 0
    assert torch.count_nonzero(c.lift_wave()) == 80
    assert actor.command_margin(m)["min_margin_rad"] > 0
    path = tmp_path / "cadence.json"
    r = checkpoint(actor, m)
    path.write_text(json.dumps(r))
    restored = read_policy(m, path)
    assert torch.equal(restored(observation), actor(observation))
    r["hold_feedback.cadence.drive"][0][0] = 0.051
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="cadence pulse"):
        read_policy(m, path)


def test_palm_feedback_bound_causality_and_checkpoint(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.control import pickup_actions
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, m = court
    a = _hold_actor(m)
    h = a.hold_feedback
    with pytest.raises(ValueError, match="continuous hold"):
        h.enable_palm(a)
    h.enable_corner()
    h.enable_centered()
    a.requires_grad_(False)
    obs = torch.cat((a.center.new_tensor([[2.6, 0.0]]), a.center), 1)
    base = a(obs)
    support = a.support_delta(a.center[:, :30])
    h.enable_palm(a)
    p = a.palm_feedback
    with pytest.raises(ValueError, match="both change"):
        h.enable_cadence()
    p.enable_centered()
    a.requires_grad_(False)
    assert list(pickup_actions(a.act)) == [36, 52, 132]
    torch.testing.assert_close(a(obs), base, rtol=0.0, atol=1e-12)
    assert torch.equal(support, a.support_delta(a.center[:, :30]))
    a.wrist_feedback.predictor[-1][0, 0] = 3.0
    h.predictor[-1][0, 0] = 1.4
    p.palm[:, 0] = 0.01
    p.high[:, 0] = -0.017
    p.lift[:, 1] = 0.018
    p.push[:, 0] = 0.013
    p.reach[:, 1] = -0.011
    q = a.center.new_zeros(2, grip.WIDTH)
    q[1, 45:] = torch.nan
    gains = p.gains(a, q)
    torch.testing.assert_close(
        torch.cat(gains, 1), q.new_tensor([[1, 0, 0], [1, 0, 0]])
    )
    v = a.wrist_delta(a.center[:, :45].expand(2, -1))
    assert not torch.count_nonzero(v[:, :, :15])
    assert torch.count_nonzero(v) == 160
    low, high = p.wrist_bounds(a)
    assert torch.all((v >= low) & (v <= high))
    p.early[0] = 0.011
    p.restore[0] = 0.014
    q[1, 45:120] = 0.0
    early = p.lift_reading(a, q[:, :120])
    assert torch.equal(early[0], early[1])
    assert torch.equal(early[:, :45], q[:, :45])
    torch.testing.assert_close(early[:, 45:], q.new_full((2, 75), -11.0e-6))
    q[1, 120:] = 0.0
    restored = p.launch_reading(q, gains)
    assert torch.equal(restored[:, :45], q[:, :45])
    torch.testing.assert_close(restored[:, 45:], q.new_full((2, 150), -14.0e-6))
    lo, hi = p.release_bounds()
    assert tuple(lo.shape) == tuple(a.base.shape)
    assert torch.count_nonzero(lo[66:]) == 0 and torch.count_nonzero(hi[66:]) == 0
    assert not torch.count_nonzero(lo[:, :22])
    assert not torch.count_nonzero(hi[:, :22])
    before = a(obs)
    p.guide[:, 0] = 0.019
    left, right = p.release_bounds()
    delta = a(obs) - before
    assert torch.count_nonzero(delta) == 44
    torch.testing.assert_close(delta[0, 22:66, 15], p.guide[:, 0])
    torch.testing.assert_close(left[22:66, 15], p.guide[:, 0])
    torch.testing.assert_close(right[22:66, 15], p.guide[:, 0])
    p.arc[:, 0] = -0.008
    p.arc[:, 1] = -0.009
    lo, hi = p.release_bounds()
    torch.testing.assert_close(lo[:66, 22], p.push[:, 0] + p.arc[:, 0])
    torch.testing.assert_close(hi[:66, 22], p.push[:, 0])
    torch.testing.assert_close(lo[:66, 23], p.reach[:, 1] + p.arc[:, 1])
    assert torch.count_nonzero(hi[:66, 23]) == 0
    idle = a(obs)
    p.clearance[-1].bias.fill_(8.0)
    actual = a(obs) - idle
    assert torch.count_nonzero(actual[:, :, :22]) == 0
    torch.testing.assert_close(actual[0, :66, 22:], p.arc)
    assert not torch.count_nonzero(actual[0, 66:])
    assert torch.count_nonzero(p.lift_wave()) == 80
    assert a.command_margin(m)["min_margin_rad"] > 0.0
    p.enable_direct()
    a.requires_grad_(False)
    for head in (p.direct, p.compact, p.full):
        head[-1].weight.zero_()
        head[-1].bias.zero_()
    p.direct[-1].bias.copy_(a.center.new_tensor([27.0, 36.0]))
    p.full[-1].bias[0] = 3.0
    prior = a.center.new_tensor([[2.65, 0.01]])
    target = a.center.new_tensor([[2.60, 0.0]])
    short = a.center.new_zeros(1, p.compact[0].in_features)
    full = a.center.new_zeros(1, p.full[0].in_features)
    expected = target.new_tensor([[25.0, 35.0]]) * 0.375
    torch.testing.assert_close(p.correction_cm(short, full, target, prior), expected)
    p.direct[-1].bias.mul_(2.0)
    torch.testing.assert_close(p.correction_cm(short, full, target, prior), expected)
    path = tmp_path / "palm.json"
    r = checkpoint(a, m)
    path.write_text(json.dumps(r))
    restored = read_policy(m, path)
    assert torch.equal(a(obs), restored(obs))
    r["hold_feedback.palm.reach"][0][0] = 0.039
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="palm motor pulse"):
        read_policy(m, path)


def test_prepared_clearance_uses_two_prefixes_and_roundtrips(court, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.policy import checkpoint, read_policy

    _, model = court
    actor = _hold_actor(model)
    actor.hold_feedback.enable_corner()
    actor.hold_feedback.enable_palm(actor)
    palm = actor.palm_feedback
    with pytest.raises(ValueError, match="fingertip loads"):
        palm.enable_avoidance(actor)
    palm.enable_load()
    actor.requires_grad_(False)
    q = actor.center
    support = actor.support_delta(q[:, :30])
    wrist = actor.wrist_delta(q[:, :45])
    early = actor.lift_delta(q[:, :120])
    palm.enable_avoidance(actor)
    actor.requires_grad_(False)
    gate = palm.avoidance
    raw = torch.full_like(q, 1.2345e-7)
    assert torch.equal(gate.launch_reading(palm, raw), raw)
    gate.queue[0] = 10.0
    for head, bias in [(gate.initial, 0.295), (gate.refined, -0.3)]:
        head[-1].weight.zero_()
        head[-1].bias.fill_(bias)
    gate.pulse[1:-1, 3] = 0.024
    gate.alignment[0, 0] = 1.0
    prefix = torch.zeros_like(q)
    prefix[:, 30:] = torch.nan
    assert torch.isfinite(gate.support_delta(prefix)).all()
    prefix[:, 30:45] = 0.0
    assert torch.isfinite(gate.wrist_delta(prefix)).all()
    mid = actor.support_delta(q[:, :30]) - support
    late = actor.wrist_delta(q[:, :45]) - wrist
    assert torch.count_nonzero(mid[:, :11]) == 0
    assert torch.count_nonzero(mid[:, 104:]) == 0
    assert torch.count_nonzero(mid[:, :, :15]) == 0
    assert torch.count_nonzero(late[:, 0]) == 0
    assert torch.count_nonzero(late[:, :, :15]) == 0
    torch.testing.assert_close(mid[0, 24, 18], q.new_tensor(0.012))
    torch.testing.assert_close(late[0, 9, 18], q.new_tensor(0.012))
    both = mid[:, 24:104] + late
    torch.testing.assert_close(both[0, 9:-1, 18], q.new_full((70,), 0.024))
    assert torch.equal(early, actor.lift_delta(q[:, :120]))
    aligned = gate.launch_reading(palm, torch.zeros_like(q))
    assert torch.count_nonzero(aligned[:, :45]) == 0
    torch.testing.assert_close(aligned[0, 45], q.new_tensor(-0.005))
    gate.enable_aim()
    gate.enable_retreat_limit()
    gate.enable_release()
    gate.requires_grad_(False)
    target = q.new_tensor([[2.6, 0.0]])
    obs = torch.cat([target, q], dim=1)
    before = actor(obs)
    gate.release.pulses[0, :, 0] = -0.001
    gate.release.pulses[1, :, 0] = 0.002
    gate.release.estimate[-1, 0] = 1.0
    values = torch.zeros_like(q).expand(3, -1).clone()
    values[:, -1] = q.new_tensor([-0.002, 0.000275, 0.002])
    change = gate.release(values)
    torch.testing.assert_close(change[:, 0, 22], q.new_tensor([-0.001, 0.0005, 0.002]))
    assert torch.count_nonzero(change[:, :, :22]) == 0
    assert torch.count_nonzero(change[:, 20:]) == 0
    low, high = gate.release.bounds()
    assert (change >= low - 1.0e-14).all() and (change <= high + 1.0e-14).all()
    torch.testing.assert_close(
        actor(obs) - before, gate.release(torch.zeros_like(q)), rtol=0, atol=2.0e-7
    )
    gate.aim[-1].bias.copy_(q.new_tensor([100.0, -100.0]))
    torch.testing.assert_close(
        gate.aim_delta(palm, torch.zeros_like(q), target),
        q.new_tensor([[0.069, -0.028]]),
    )
    assert torch.equal(early, actor.lift_delta(q[:, :120]))
    # Give the sensor a known nonzero wrist gain. Only motor ticks after
    # the observation closes at 212 may change.
    palm.load.sense[0] = q.new_tensor([0.0, 1.8, 1.6, 1.6, 5.0])
    original = actor.lift_delta(q[:, :120])
    baseline = actor(obs)
    gate.enable_overlap()
    gate.requires_grad_(False)
    gate.overlap[:, 1] = -0.012
    gate.overlap[:, 5] = 0.004
    delta = actor.lift_delta(q[:, :120]) - original
    start = grip.READOUT + 1 - grip.LIFT.start
    assert start == 73 and gate.overlap.shape == (6, 7)
    expected = torch.zeros_like(original)
    expected[:, start:-1, 23] = -0.006
    expected[:, start:-1, 27] = 0.002
    torch.testing.assert_close(delta, expected, rtol=0.0, atol=1e-13)
    assert torch.equal(baseline, actor(obs))
    raw = torch.zeros_like(q)
    raw[:, grip.WRIST.width :] = torch.nan
    local = palm.lift_delta(raw, torch.zeros_like(original))
    lo, hi = palm.lift_bounds()
    assert (lo <= local).all() and (local <= hi).all()
    values = q.new_tensor([[-0.2], [0.18], [0.55], [0.75], [1.3]])
    prior = ((0.55 - values) / 0.51).clamp(0.0, 1.0)
    assert torch.equal(gate.protection(values, prior), prior)
    gate.enable_margin()
    protect = gate.protection(values, prior)
    assert (protect >= prior).all() and (protect <= 1).all()
    torch.testing.assert_close(protect[2:, 0], q.new_tensor([0.35, 0.15, 0.0]))
    prefix[:, 30:] = torch.nan
    assert torch.isfinite(gate.support_delta(prefix)).all()
    prefix[:, 30:45] = 0.0
    assert torch.isfinite(gate.wrist_delta(prefix)).all()
    data = checkpoint(actor, model)
    saved = tmp_path / "gate.json"
    saved.write_text(json.dumps(data))
    restored = read_policy(model, saved)
    assert torch.equal(
        restored.support_delta(q[:, :30]), actor.support_delta(q[:, :30])
    )
    assert torch.equal(restored.wrist_delta(q[:, :45]), actor.wrist_delta(q[:, :45]))
    torch.testing.assert_close(restored(obs), actor(obs))
    assert torch.equal(restored.lift_delta(q[:, :120]), actor.lift_delta(q[:, :120]))
    margin_key = "hold_feedback.palm.avoidance.margin_mm"
    assert data[margin_key] == [0.9]
    saved.write_text(json.dumps({**data, margin_key: [1.101]}))
    with pytest.raises(ValueError, match="clearance margin"):
        read_policy(model, saved)
    overlap_key = "hold_feedback.palm.avoidance.overlap"
    for index, bad in [(2, 0.0001), (4, -0.0001), (0, 0.02401)]:
        data[overlap_key][1][index] = bad
        saved.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="lift handoff"):
            read_policy(model, saved)
        data[overlap_key][1][index] = 0.0
    limit_key = "hold_feedback.palm.avoidance.retreat_cm"
    assert data[limit_key] == [12.0]
    saved.write_text(json.dumps({**data, limit_key: [-1.0]}))
    with pytest.raises(ValueError, match="retreat limit"):
        read_policy(model, saved)
    load_key = "hold_feedback.palm.avoidance.release.pulses"
    data[load_key][1][0][4] = 0.001
    saved.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="release pulse"):
        read_policy(model, saved)
    data[load_key][1][0][4] = 0.0
    data["hold_feedback.palm.avoidance.pulse"][0][0] = 0.01
    saved.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="clearance pulse"):
        read_policy(model, saved)


def test_palm_wrist_bounds_cover_plate_catch_and_high_gains(court):
    torch = pytest.importorskip("torch")
    _, m = court
    actor = _hold_actor(m)
    h = actor.hold_feedback
    h.enable_corner()
    h.enable_palm(actor)
    actor.requires_grad_(False)
    p = h.palm
    p.high[:, 2] = 0.021
    p.palm[:, 2] = -0.026
    h.wave[:, 5] = 0.008
    w = actor.wrist_feedback
    w.wave[:, 5] = -0.02
    lo, hi = p.wrist_bounds(actor)
    offsets = actor.center.new_zeros(1, 45)
    for gap in (-0.092, 0.4, 0.71, 0.79, 0.844, 0.85, 1.51, 2.0, 2.85, 3.2):
        w.predictor[-1][0, 0] = gap
        for floor, radius in (
            (0.0, 0.0),
            (0.30, 1.25),
            (0.65, 1.05),
            (0.95, 0.61),
            (1.25, 1.41),
        ):
            p.sense[0, 1] = radius
            h.predictor[-1][0, 0] = floor
            close, high, extra = p.gains(actor, offsets)
            assert 0.0 <= float(close + high) <= 1.0 + 1e-12
            plate, catch = h.gains(actor, offsets)
            assert (plate + extra) * catch == 0.0
            v = actor.wrist_delta(actor.center[:, :45])
            assert torch.all((v >= lo - 1.0e-14) & (v <= hi + 1.0e-14))


def test_hand_load_feedback_separates_lift_and_overlapping_leg_and_arm_pulses(
    court, tmp_path
):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.basketball.recovery import PITCH

    _, model = court
    actor = _hold_actor(model)
    h = actor.hold_feedback
    h.enable_corner()
    h.enable_palm(actor)
    palm = h.palm
    palm.enable_load()
    actor.requires_grad_(False)
    load = palm.load
    load.sense[1:6] = torch.eye(5)
    rows = actor.center.new_zeros(5, grip.WIDTH)
    rows[:, :5] = 1e-3 * rows.new_tensor(
        [
            [0.0, 2.0, 2.0, 1.5, 0.0],
            [-2.0, 1.0, 0.0, -1.0, 10.0],
            [2.7, -1.4, 0.0, 1.5, 0.0],
            [-2.4, -1.5, 0.0, -1.0, 10.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    target = rows.new_tensor([[2.6, 0.0]]).expand(len(rows), -1)

    def gains(t):
        return torch.cat(
            (load.wrist_gain(t), *load.lift_gains(t), load.release_gain(t, target)),
            dim=1,
        )

    torch.testing.assert_close(gains(rows), torch.eye(5, 4, dtype=rows.dtype))
    rows[:, 45:] = 0.015
    torch.testing.assert_close(gains(rows), gains(rows[:, :45]))
    assert not load.release_gain(rows, target + 1.0).any()
    random = rows.new_tensor(
        np.random.default_rng(3384).uniform(-0.014, 0.014, (731, 45))
    )
    sample = torch.cat(
        (
            load.wrist_gain(random),
            *load.lift_gains(random),
            load.release_gain(random, target[:1].expand(len(random), -1)),
        ),
        dim=1,
    )
    assert ((sample > 0).sum(1) <= 1).all()
    load.wrist[:, 0] = 0.003
    load.middle[:, 1] = 0.002
    load.index[:, 1] = -0.003
    load.push[:, 0] = 0.004
    load.stance[:, 0] = -0.002
    raw = rows[:, :45]
    pulse = palm.lift_delta(raw, rows.new_zeros(5, grip.LIFT.steps, 29))
    lo, hi = palm.lift_bounds()
    assert torch.all((pulse >= lo) & (pulse <= hi))
    assert torch.count_nonzero(pulse) == 2 * grip.LIFT.steps
    torch.testing.assert_close(pulse[1, :, 16], load.middle[:, 1])
    torch.testing.assert_close(pulse[2, :, 16], load.index[:, 1])
    wrist = palm.wrist_delta(actor, raw, rows.new_zeros(5, grip.WRIST.steps, 29))
    lo, hi = palm.wrist_bounds(actor)
    assert torch.all((wrist >= lo) & (wrist <= hi))
    assert torch.count_nonzero(wrist) == grip.WRIST.steps
    wave = load.release_wave()
    first = grip.RECOVERY - grip.START
    assert torch.count_nonzero(wave[:first, :22]) == 0
    torch.testing.assert_close(wave[first:, PITCH[0]], load.stance[:, 0])
    torch.testing.assert_close(wave[:66, 22], load.push[:, 0])
    assert not wave[66:, 22:].any()
    lo, hi = palm.release_bounds()
    assert torch.all((wave >= lo) & (wave <= hi))
    assert torch.all((lo <= 0) & (hi >= 0))
    assert actor.command_margin(model)["min_margin_rad"] > 0
    observation = torch.cat((target, rows + actor.center), dim=1)
    action = actor(observation)
    assert torch.isfinite(action).all()
    path = tmp_path / "loads.json"
    state = checkpoint(actor, model)
    path.write_text(json.dumps(state))
    copy = read_policy(model, path)
    torch.testing.assert_close(action, copy(observation), atol=0.0, rtol=0.0)
    state["hold_feedback.palm.load.push"][3][0] = 0.06
    path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="hand load motor pulse"):
        read_policy(model, path)


def test_hand_load_feedback_corrects_only_wrist_history_and_bounds_recovery(court):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.recovery import PITCH

    _, model = court
    actor = _hold_actor(model)
    h = actor.hold_feedback
    h.enable_corner()
    h.enable_palm(actor)
    palm = h.palm
    palm.enable_load()
    actor.requires_grad_(False)
    load = palm.load
    load.sense[1:6] = torch.eye(5)
    rows = actor.center.new_zeros(4, grip.WIDTH)
    rows[:, :5] = 1e-3 * rows.new_tensor(
        [
            [-2.7, 1.1, 0.0, 1.5, 10.0],
            [-2.4, -1.5, -2.3, -1.6, 10.0],
            [-2.4, 1.1, 0.0, 1.5, 7.595],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    target = rows.new_tensor([[2.6, 0.0]]).expand(len(rows), 2)
    load.align[0, 0] = 0.35
    load.align[1, 0] = 0.12
    load.align[2 + 45, 0] = 0.05
    rows[:, 45] = 0.001
    rows[:, 120:] = 0.00002133
    expected = rows.clone()
    expected[0, 45] = 0.00048
    restored = load.early_reading(palm, rows)
    torch.testing.assert_close(restored, expected, atol=1.0e-12, rtol=0.0)
    torch.testing.assert_close(
        palm.lift_reading(actor, rows[:, :120]),
        expected[:, :120],
        atol=1.0e-12,
        rtol=0.0,
    )
    torch.testing.assert_close(
        load.lift_gains(rows)[0].flatten(), rows.new_tensor([1.0, 0.0, 0.5, 0.0])
    )
    load.guard[:, 3] = -0.003
    load.high_stance[:, 2] = -0.004
    load.stance[:, 2] = 0.002
    load.push[:, 3] = 0.002
    load.loft[:, 3] = 0.003
    lower, upper = palm.wrist_bounds(actor)
    w = palm.wrist_delta(actor, rows[:, :45], rows.new_zeros(4, grip.WRIST.steps, 29))
    torch.testing.assert_close(w[0, :, 18], load.guard[:, 3])
    assert torch.all((lower <= w) & (w <= upper))
    d = load.release_delta(rows, target)
    i = grip.RECOVERY - grip.START
    assert not d[:, :i, :22].any()
    torch.testing.assert_close(d[0, i:, PITCH[2]], load.high_stance[:, 2])
    torch.testing.assert_close(d[1, i:, PITCH[2]], load.stance[:, 2])
    torch.testing.assert_close(d[1, :66, 25], load.push[:, 3] + 0.55 * load.loft[:, 3])
    distances = rows.new_tensor(
        [[2.24, 0.0], [2.36, 0.0], [2.90, 0.0], [3.01, 0.0], [3.12, 0.0], [3.21, 0.0]]
    )
    torch.testing.assert_close(
        load.loft_gain(rows[1:2], distances).flatten(),
        rows.new_tensor([1.0, 0.775, 0.55, 0.275, 0.0, 0.0]),
    )
    lower, upper = palm.release_bounds()
    assert torch.all((lower <= d) & (d <= upper))
    torch.testing.assert_close(d[1], load.release_delta(rows[:, :45], target)[1])
    load.validate(palm)
    load.loft[:, 3] = 0.049
    with pytest.raises(ValueError, match="hand load motor pulse"):
        load.validate(palm)
