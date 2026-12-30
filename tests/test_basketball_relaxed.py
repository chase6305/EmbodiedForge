"""Physical and causal invariants for the optional relaxed G1 shot."""

import json
import os
import xml.etree.ElementTree as ET
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco", minversion="3.10")


@pytest.fixture(scope="module")
def model():
    from embodiedforge.basketball.scene import build_scene

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires the local G1 XML")
    return build_scene(form="adaptive", relaxed=True)


def test_relaxed_court_has_the_same_contact_geometry(model, tmp_path):
    from embodiedforge.basketball import relaxed_lift
    from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
    from embodiedforge.basketball.motion import contract
    from embodiedforge.basketball.scene import (
        RELAXED_COURT_SHA256,
        SIDES,
        build_scene,
        scene_xml,
    )

    old = build_scene(form="adaptive", free_start=True)
    assert not relaxed_lift.enabled(old)
    assert relaxed_lift.enabled(model)
    assert contract(model) == {**contract(old), **relaxed_lift.contract(model)}
    assert model.neq == old.neq == model.nmocap == 0
    for name in (
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "geom_margin",
        "geom_gap",
        "geom_contype",
        "geom_conaffinity",
        "body_mass",
        "body_inertia",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
    ):
        np.testing.assert_array_equal(getattr(old, name), getattr(model, name))
    rubber = {model.geom(contact_name(s, p)).id for s in SIDES for p in PATCHES}
    for field in ("geom_solref", "geom_solimp", "geom_solmix"):
        changes = (getattr(old, field) != getattr(model, field)).reshape(
            model.ngeom, -1
        )
        assert set(np.flatnonzero(changes.any(axis=1))) == rubber
    xml = ET.tostring(scene_xml(form="adaptive", relaxed=True), encoding="utf-8")
    assert sha256(xml).hexdigest() == RELAXED_COURT_SHA256
    file = tmp_path / "court.xml"
    file.write_bytes(xml)
    assert (
        ET.tostring(scene_xml(file, form="adaptive", relaxed=True), encoding="utf-8")
        == xml
    )
    clone = build_scene(file, form="adaptive")
    assert contract(clone) == contract(model)
    clone.numeric_data[-1] = 0
    with pytest.raises(ValueError, match="relaxed-lift"):
        contract(clone)
    with pytest.raises(ValueError, match="adaptive"):
        scene_xml(form="cupped", relaxed=True)


def test_smooth_rubber_changes_only_the_pad_response(model, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import _check_lifts

    from embodiedforge.basketball import relaxed_lift
    from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
    from embodiedforge.basketball.motion import contract, reference
    from embodiedforge.basketball.scene import (
        RELAXED_COURT_SHA256,
        SIDES,
        SMOOTH_COURT_SHA256,
        build_scene,
        scene_xml,
    )

    xml = ET.tostring(scene_xml(form="adaptive", smooth=True), encoding="utf-8")
    assert sha256(xml).hexdigest() == SMOOTH_COURT_SHA256
    court = tmp_path / "court.xml"
    court.write_bytes(xml)
    newer = build_scene(court, form="adaptive")
    assert relaxed_lift.enabled(newer) and relaxed_lift.smooth(newer)
    assert not relaxed_lift.smooth(model)
    assert newer.neq == newer.nmocap == 0
    assert (
        ET.tostring(scene_xml(court, form="adaptive", relaxed=True), encoding="utf-8")
        == xml
    )
    for x, y in zip(reference(model), reference(newer), strict=True):
        np.testing.assert_array_equal(x, y)
    for name in (
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_friction",
        "geom_margin",
        "geom_gap",
        "geom_contype",
        "geom_conaffinity",
        "body_mass",
        "body_inertia",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_forcerange",
    ):
        np.testing.assert_array_equal(getattr(newer, name), getattr(model, name))
    rubber = {model.geom(contact_name(s, p)).id for s in SIDES for p in PATCHES}
    for name in ("geom_solimp", "geom_solmix", "geom_solref"):
        different = getattr(newer, name) != getattr(model, name)
        assert (
            set(np.flatnonzero(different.reshape(model.ngeom, -1).any(axis=1)))
            == rubber
        )
    for tip in rubber:
        pair = [newer.geom("ball").id, tip]
        start, end, width, mid, power = np.average(
            newer.geom_solimp[pair], axis=0, weights=newer.geom_solmix[pair]
        )
        assert 0 < start < 0.002 and 0.76 < end < 0.78
        assert width == pytest.approx(0.001)
        assert 0.16 < mid < 0.17 and power == 2
    old = dict(contract=contract(model), court_sha256=RELAXED_COURT_SHA256)
    new = dict(contract=contract(newer), court_sha256=SMOOTH_COURT_SHA256)
    _check_lifts(old, new)
    new["contract"]["relaxed_lift"]["ticks"] -= 1
    with pytest.raises(ValueError, match="lift motions"):
        _check_lifts(old, new)


def test_ball_size_rebuilds_shell_and_collision_bounds(model, tmp_path):
    from embodiedforge.basketball.deploy import Deployment
    from embodiedforge.basketball.replay import score, swept_clearance
    from embodiedforge.basketball.scene import (
        BALL_RADIUS,
        RIM_HEIGHT,
        TUBE_RADIUS,
        build_scene,
        scene_xml,
    )

    source = tmp_path / "court.xml"
    source.write_bytes(ET.tostring(scene_xml(form="adaptive", smooth=True)))
    deployment = Deployment.__new__(Deployment)
    deployment._xml = source.read_bytes()
    mass = 0.603
    for radius in (0.1185, 0.1215):
        direct = build_scene(source, form="adaptive", mass=mass, radius=radius)
        arena = deployment.model(mass=mass, radius=radius, court="arena")
        for world in (direct, arena):
            g = world.geom("ball")
            assert g.size[0] == radius
            np.testing.assert_allclose(
                world.geom_aabb[g.id, 3:], radius, rtol=0, atol=1e-15
            )
            np.testing.assert_allclose(
                world.body("basketball").inertia, 2 / 3 * mass * radius**2
            )
    assert deployment.model().geom("ball").size[0] == BALL_RADIUS
    for bad in (float("nan"), np.inf, 0, -0.001):
        with pytest.raises(ValueError, match="radius"):
            deployment.model(radius=bad)

    # A narrow crossing with just enough height for the smaller ball.
    extent = BALL_RADIUS + TUBE_RADIUS
    path = np.array([[0, 0, RIM_HEIGHT + extent], [0, 0, RIM_HEIGHT - 0.20]])
    low, high = (
        score(path, hit_rim=False, hit_board=False, ball_radius=r)
        for r in (0.1185, 0.1215)
    )
    assert low["swish"] and not high["made"]
    assert low["clearance_lower_mm"] - high["clearance_lower_mm"] == pytest.approx(3)
    assert swept_clearance(path) == pytest.approx(
        swept_clearance(path, ball_radius=0.1185) - 0.0015
    )


def test_lift_is_bounded_and_the_ball_is_free(model):
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import DT, GRAVITY, build_scene

    before = build_scene(form="adaptive", free_start=True)
    q0, u0 = reference(before)
    q, u = reference(model)
    np.testing.assert_array_equal(q[:22], q0[:22])
    np.testing.assert_array_equal(q[36:], q0[36:])
    np.testing.assert_array_equal(u[:, :12], u0[:, :12])
    np.testing.assert_array_equal(u[grip.START :], u0[grip.START :])
    angles = np.vstack((q[7:36], u[: grip.START]))
    assert (angles >= model.jnt_range[1:30, 0]).all()
    assert (angles <= model.jnt_range[1:30, 1]).all()
    data = mj.MjData(model)
    data.qpos[:] = q
    bends = []
    for t, command in enumerate(u[: grip.START]):
        positions = data.qpos[22:36].reshape(2, 7)
        bends.append(np.rad2deg(np.arccos(np.prod(np.cos(positions[:, 5:]), axis=1))))
        data.ctrl[:] = command
        mj.mj_step(model, data)
        if t == 0:
            np.testing.assert_allclose(
                data.qvel[35:38], [0, 0, -GRAVITY * DT], atol=1e-13
            )
    assert np.max(bends) < 65.0


@pytest.mark.parametrize("capsule", [False, True])
def test_normal_section_follows_the_ball_and_measured_mesh(model, monkeypatch, capsule):
    pytest.importorskip("trimesh")
    pytest.importorskip("scipy")
    pytest.importorskip("PIL")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_hands import Surface
    from render_g1_contact_section import capsule_outline_mm, section

    from embodiedforge.basketball.arena import visual_model
    from embodiedforge.basketball.hand_geometry import contact_name
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import g1_path

    if not (g1_path().parent / "assets").is_dir():
        pytest.skip("Requires original G1 meshes")
    shown = visual_model(
        None, 80, 60, form="adaptive", inscribed=True, middle_capsule=capsule
    )
    rubber = Surface(shown, "right")
    tip = shown.geom(contact_name("right", "middle")).id
    physical, view = mj.MjData(model), mj.MjData(shown)
    q, commands = reference(model)
    physical.qpos[:] = q
    for k in range(16):
        if k in (0, 15):
            view.qpos[:] = physical.qpos
            mj.mj_fwdPosition(shown, view)
            sample = section(shown, view, rubber, tip)
            assert sample.gap <= sample.collider_gap
            if k == 0:
                assert sample.gap > 7
            else:
                assert sample.collider_gap < 0
            # A millimetre of extra ball separation changes both gaps equally.
            if capsule:
                ends = sample.centerline_mm
                assert np.linalg.norm(ends[0] - ends[1]) == pytest.approx(
                    np.hypot(0.08, 0.65)
                )
                contour = capsule_outline_mm(ends, sample.radius)
                from scipy.spatial.distance import cdist

                np.testing.assert_allclose(cdist(contour, ends).min(1), 2.4, atol=1e-12)
            else:
                assert sample.centerline_mm is None
            n = view.qpos[36:39] - sample.point
            view.qpos[36:39] += n * (0.001 / np.linalg.norm(n))
            mj.mj_fwdPosition(shown, view)
            moved = section(shown, view, rubber, tip)
            assert moved.gap - sample.gap == pytest.approx(1, abs=1e-8)
            np.testing.assert_allclose(sample.point, moved.point, atol=1e-12)
        physical.ctrl[:] = commands[k]
        mj.mj_step(model, physical)
    with pytest.raises(ValueError, match="spherical"):
        section(shown, view, rubber, shown.geom(contact_name("right", "palm")).id)


@pytest.mark.parametrize(
    "damping,smooth", [(0.0, False), (0.018, False), (0.018, True)]
)
def test_contact_push_matches_native_differences_and_adjoint(model, damping, smooth):
    pytest.importorskip("casadi")
    from embodiedforge.basketball.adjoint import LaunchAdjoint, Trace
    from embodiedforge.basketball.contact_tangent import ContactTangent
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import ArmDynamics, build_scene

    if damping or smooth:
        model = build_scene(
            form="adaptive",
            relaxed=True,
            smooth=smooth,
            dynamics=ArmDynamics(damping=damping),
        )
    sim = LaunchAdjoint(model)
    tangent = ContactTangent(sim)
    q, u = reference(model)
    start = sim.forward(np.r_[q, np.zeros(model.nv)], u[:170]).states[-1]
    plan = u[170:205].copy()
    trace = sim.forward(start, plan)
    rng = np.random.default_rng(63712)
    controls = rng.normal(0, 0.1, (*plan.shape, 2))
    initial = np.zeros((len(start), 2))
    initial[23:26, 1] = (0.02, -0.01, 0.005)
    states, contacts = tangent.push(trace, controls, initial=initial)
    assert (tangent.measure(trace).hand_n > 0).all()
    gradient = rng.normal(size=trace.states.shape)
    batch = Trace(trace.states[None], trace.steps[None], trace.contacts[None])
    dx, du = sim.backward_batch(batch, gradient[None])
    expected = dx[0] @ initial + np.einsum("ij,ijk->k", du[0], controls)
    np.testing.assert_allclose(
        np.einsum("ij,ijk->k", gradient, states), expected, rtol=1e-8, atol=1e-8
    )
    for i in range(2):
        step = 1e-7
        up, down = [
            sim.forward(start + s * initial[:, i], plan + s * controls[:, :, i])
            for s in (step, -step)
        ]
        for other in (up, down):
            np.testing.assert_array_equal(trace.contacts, other.contacts)
        high, low = tangent.measure(up), tangent.measure(down)
        for field in ("foot_n", "region_n", "sole_m", "tips_m", "housing_m"):
            finite = (getattr(high, field) - getattr(low, field)) / (2 * step)
            observed = getattr(contacts, field)[..., i]
            assert np.linalg.norm(observed - finite) < 1e-4 * max(
                1, np.linalg.norm(finite)
            )
    with pytest.raises(ValueError, match="directions"):
        tangent.push(trace, controls[:-1])


def test_finger_feedback_roundtrip_and_bounds(model, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy

    policy = make_policy(model)
    policy.enable_finger_feedback()
    rng = np.random.default_rng(718)
    with torch.no_grad():
        for part in (policy.finger_response, policy.direction):
            part.copy_(torch.tensor(rng.normal(0, 0.04, part.shape)))
        policy.finger_sensor[1:5] = torch.eye(4)
    history = torch.tensor(rng.normal(0, 3, (100, grip.WIDTH))) + policy.center
    targets = torch.tensor(rng.uniform([-10, -4], [10, 4], (100, 2)))
    observations = torch.cat((targets, history), dim=1)
    lo, hi = policy.command_bounds()
    actual = policy(observations)
    assert ((lo - 1e-12 <= actual) & (actual <= hi + 1e-12)).all()
    assert policy.finger_signal(history).abs().max() == 1
    torch.testing.assert_close(
        actual[:, :, :12], policy.base[None, :, :12].expand(100, -1, -1)
    )
    with pytest.raises(ValueError, match="measured"):
        policy.aimed(targets)
    path = tmp_path / "saved.json"
    data = checkpoint(policy, model)
    path.write_text(json.dumps(data))
    restored = read_policy(model, path)
    torch.testing.assert_close(restored(observations), actual, rtol=0, atol=0)
    del data["finger_response"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fields"):
        read_policy(model, path)


def test_queued_inverse_uses_only_pre_launch_means(model, monkeypatch):
    torch = pytest.importorskip("torch")
    from mujoco import rollout

    from embodiedforge.basketball import adaptive_fit
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.motion import CUP_END
    from embodiedforge.basketball.policy import make_policy

    actor = make_policy(model)
    actor.enable_finger_feedback()
    actor.requires_grad_(False)
    actor.finger_sensor[1, 0] = 500
    actor.finger_response[0, 0, 5] = 0.2
    lag = np.array([0, 3, 10])
    offsets = np.array([[0.0, 0, 0], [0.002, -0.001, 0], [-0.003, 0.002, -0.002]])
    targets = np.array([[2.5, 0], [2.0, -0.05], [3.2, 0.06]])
    initial, u = adaptive_fit._initial(model, offsets)
    observations, last = [], []
    for delay, reset, target in zip(lag, initial, targets, strict=True):
        data = mj.MjData(model)
        commands = u[np.maximum(0, np.arange(CUP_END + delay) - delay)]
        prefix = rollout.rollout(model, data, reset, commands[: grip.READOUT])[0]
        angles = grip.measure(prefix[0, :, 8:37], first_step=1)
        observations.append(angles)
        commands[grip.START + delay :] = actor.act(np.r_[target, angles])
        last.append(rollout.rollout(model, data, reset, commands)[0][0, -1, 1:])

    def inspect(actual):
        np.testing.assert_allclose(actual.numpy(), last, rtol=0, atol=1e-9)
        return torch.from_numpy(targets), torch.full((len(lag),), 3.5)

    monkeypatch.setattr(adaptive_fit, "crossing", inspect)
    batch = adaptive_fit._inverse_batch(actor, model, targets, offsets, lag)
    np.testing.assert_array_equal(batch[:, : grip.WIDTH], observations)


def test_finger_projection_never_fits_held_out_profiles():
    pytest.importorskip("torch")
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.finger_fit import _projection

    rng = np.random.default_rng(1102)
    x = rng.normal(0, 0.002, size=(800, grip.WIDTH))
    target = rng.uniform([2.0, -0.06], [3.2, 0.06], size=(len(x), 2))
    y = x[:, :4] @ rng.normal(0, 900, (4, 29))
    data = np.column_stack((x, target, y))
    readout, metrics = _projection(data, 600)
    assert metrics["encoder_rms_n"] < metrics["aim_only_rms_n"] * 0.2
    data[600:] += 1.0
    changed, _ = _projection(data, 600)
    np.testing.assert_array_equal(readout, changed)


@pytest.mark.parametrize("transition", [False, True])
def test_pulse_fit_reproduces_actor_and_chain_rule(model, monkeypatch, transition):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from fit_g1_contact import Adjustment, _accumulate, _features
    from g1_contact_loss import WINDOW, NormalEquations, pulse_derivative

    from embodiedforge.basketball.policy import make_policy

    actor = make_policy(model)
    actor.enable_finger_feedback()
    actor.requires_grad_(False)
    actor.finger_sensor[1:5] = torch.eye(4)
    if transition:
        actor.enable_transition()
    adjust = Adjustment(actor, model, 3)
    rng = np.random.default_rng(762)
    signals = rng.uniform(-1, 1, (3, 4))
    targets = torch.tensor([[2.0, 0.0], [2.4, 0.06], [3.2, -0.06]], dtype=torch.float64)
    history = actor.center.repeat(3, 1)
    history[:, :4] += torch.tensor(signals)
    obs = torch.cat((targets, history), dim=1)
    features = _features(actor, obs, targets)
    w = rng.normal(0, 0.0007, adjust.shape)
    plan = actor(obs).numpy()
    adjust.apply(w)
    change = np.einsum(
        "tjk,bk->btj", pulse_derivative(actor.pulses.numpy()), features @ w
    )
    np.testing.assert_allclose(
        plan + change[:, :WINDOW], actor(obs).numpy(), atol=1e-13, rtol=0
    )

    rows = []
    residual = rng.normal(size=(3, 5))
    local = rng.normal(size=(3, 5, 4))
    for error, jac in zip(residual, local, strict=True):
        eq = NormalEquations(4)
        eq.add(error, 1.0, jac)
        rows.append((eq, {}))
    system = NormalEquations(features.shape[1] * 4)
    _accumulate(rows, features, system)
    full = np.einsum("bf,brk->brfk", features, local).reshape(15, -1)
    np.testing.assert_allclose(system.gradient, full.T @ residual.ravel(), atol=1e-13)
    np.testing.assert_allclose(system.gram, full.T @ full, atol=1e-13)


@pytest.mark.parametrize("smooth", [False, True])
def test_transition_residual_matches_refinement_and_checkpoint(model, tmp_path, smooth):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.adaptive_fit import _refined_aim
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy

    if smooth:
        from embodiedforge.basketball.scene import build_scene

        model = build_scene(form="adaptive", smooth=True)
    actor = make_policy(model)
    with pytest.raises(ValueError, match="finger feedback"):
        actor.enable_transition()
    actor.reset_feedback(DRIVE_MODES)
    actor.enable_stance_feedback()
    actor.enable_finger_feedback()
    actor.requires_grad_(False)
    actor.finger_sensor[0] = torch.tensor([0.4, -0.8, 0.5, 0.1])
    actor.direction[0] = 0.05
    actor.finger_response[1, 0] = -0.17
    history = actor.center.repeat(2, 1)
    x = torch.cat((history.new_tensor([[2.02, 0.04], [3.12, -0.07]]), history), dim=1)
    old = actor(x)
    actor.enable_transition()
    actor.enable_transition()
    torch.testing.assert_close(old, actor(x), rtol=0, atol=1e-14)
    actor.finger_response[0, 0, -17:] = 0.1
    assert not torch.equal(old[:, 0], actor(x)[:, 0])
    torch.testing.assert_close(old[:, 7:], actor(x)[:, 7:], rtol=0, atol=1e-14)
    assert not actor.calibrated_rubber
    actor.enable_residual()
    actor.requires_grad_(False)
    assert actor.calibrated_rubber == smooth
    correction = actor.apply_correction(x[:, :2], torch.full_like(x[:, :2], 0.32))
    expected = x[:, :2] + (0.32 if smooth else 0.25)
    torch.testing.assert_close(correction, expected)
    assert actor.lateral_limit == (0.59 if smooth else 0.39)
    estimate = (actor.features(x[:, :2], history) @ actor.feedback).requires_grad_(True)

    def aim(z):
        return _refined_aim(actor, x[:, :2], z, None, [history])

    torch.testing.assert_close(aim(estimate), actor.corrected_aim(x))
    assert torch.autograd.gradcheck(aim, (estimate,))
    low, high = actor.command_bounds()
    commands = actor(x)
    assert ((commands >= low - 1e-12) & (commands <= high + 1e-12)).all()
    file = tmp_path / "transition.json"
    file.write_text(json.dumps(checkpoint(actor, model)))
    loaded = read_policy(model, file)
    assert loaded.transition
    torch.testing.assert_close(loaded(x), commands, rtol=0, atol=0)


def test_progressive_corner_profiles_are_local_and_cover_all_signs():
    pytest.importorskip("torch")
    from embodiedforge.basketball import adaptive_residual as r

    signs = set()
    for i in range(64):
        for group in (5, 6):
            profile = r._contact_profile(10 * i + group, smooth=True)
            arm = profile["dynamics"]
            values = [
                profile["mass"] - 0.605,
                profile["friction"] - 0.925,
                arm.kp_scale - 1,
                arm.kv_scale - 1,
                arm.mass_scale - 1,
                arm.armature_scale - 1,
                arm.damping - 0.01,
            ]
            signs.add(tuple(np.sign(values)))
    assert len(signs) == 128
    for group in (5, 6, 7, 9):
        (offset, lag, xy, noise, rng) = r._contact_reset(group, smooth=True)
        repeated = r._contact_reset(group, smooth=True)
        for first, second in zip((offset, lag, xy, noise), repeated[:4], strict=True):
            np.testing.assert_array_equal(first, second)
        assert rng.normal() == repeated[4].normal()
        assert noise in r.CORNER_SIGMAS
        assert set(lag[3:21]).issubset({0, 4, 7, 10})
        np.testing.assert_array_equal(offset[:3], 0)
        normalized = np.abs(offset[3:21]) / [0.003, 0.002, 0.002]
        assert normalized.min() >= 0.96 and normalized.max() <= 1.004
        for distance in (2.0, 2.6, 3.2):
            chunk = xy[3:21]
            selected = chunk[np.abs(chunk[:, 0] - distance) < 0.023]
            assert len(selected) == 6
            assert (selected[:, 1] < 0).sum() == 3
    assert r.settings(64, transition=True, smooth=True)["max_forward_bias_m"] == 0.0


def test_range_sweep_reports_2d_motion_and_keeps_the_moving_target_out_of_the_world(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_release_step import crossing_mm, review, statistics

    from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT

    state = np.zeros((2, 84))
    state[:, 38] = RIM_HEIGHT
    state[:, -6:-4] = [[0.03, -0.04], [0.08, 0]]
    state[:, -4] = 0.5 * GRAVITY * (1 + DT)
    np.testing.assert_allclose(crossing_mm(state), [[30, -40], [80, 0]], atol=1e-12)
    offsets = np.arange(-1, 2)
    xy = np.array([[[-1.0, 0.0], [0.0, 0.0], [3.0, -4.0]]])
    steps = np.array([[263, 263, 264]])
    load = np.array([[0.05, 0.08, 4.9]])
    stats = statistics(xy, steps, load, [0.0], offsets)
    assert stats["max_movement_mm"] == 5
    assert stats["more_than_5_mm"] == 0
    assert stats["max_error_from_one_mm"] == pytest.approx(np.sqrt(20))
    assert stats["largest_movement"]["last_loaded_ticks"] == [263, 264]
    arrays = {}
    for label in ("previous", "current"):
        arrays[label + "_crossing_mm"] = xy
        arrays[label + "_last_tick"] = steps
        arrays[label + "_last_load_n"] = load
    data = tmp_path / "sweeps.npz"
    np.savez_compressed(data, **arrays)
    record = dict(
        kind="g1-range-sensitivity",
        data_sha256=sha256(data.read_bytes()).hexdigest(),
        count=1,
        offsets_mm=offsets.tolist(),
        trials=[{"spot": {"distance": 2.1}}],
        previous=stats,
        current=stats,
    )
    (tmp_path / "summary.json").write_text(json.dumps(record))
    review(tmp_path)
    assert "__SWEEPS__" not in (tmp_path / "index.html").read_text()
    data.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unverified"):
        review(tmp_path)


def test_transfer_rejects_changes_outside_the_lift(model, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import _check_lifts, cases

    from embodiedforge.basketball.motion import contract
    from embodiedforge.basketball.scene import (
        FREE_START_COURT_SHA256,
        RELAXED_COURT_SHA256,
        build_scene,
    )

    old = build_scene(form="adaptive", free_start=True)
    before = dict(contract=contract(old), court_sha256=FREE_START_COURT_SHA256)
    after = dict(contract=contract(model), court_sha256=RELAXED_COURT_SHA256)
    _check_lifts(before, after)
    with pytest.raises(ValueError, match="free-start"):
        _check_lifts(after, before)
    after["contract"]["control_period_s"] = 0.005
    with pytest.raises(ValueError, match="outside the lift"):
        _check_lifts(before, after)
    sample = list(cases(358, 16, response="boundary"))
    assert sample == list(cases(358, 16, response="boundary"))
    for task in sample:
        np.testing.assert_allclose(np.abs(task["offset"]), [0.003, 0.002, 0.002])
        assert task["mass"] in (0.58, 0.63) and task["friction"] in (0.75, 1.10)
        assert task["dynamics"]["kp_scale"] in (0.97, 1.03)
        assert abs(task["spot"]["aim_error"]) == 1.35


def test_free_entry_is_measured_at_the_descending_root():
    from embodiedforge.basketball.motion import Spot
    from embodiedforge.basketball.replay import _release
    from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT

    # Arrange an exact 3-4-5 triangle on the descent. The vertical speed
    # at release is deliberately different from the one at the hoop.
    state = np.zeros(84)
    state[39] = 1.0
    state[38] = RIM_HEIGHT - (6.0**2 - 3.0**2) / (2 * GRAVITY)
    state[36] = -4.0 * (6.0 + 3.0) / GRAVITY
    state[-6:-3] = (4.0, 0.0, 6.0 + 0.5 * DT * GRAVITY)
    spot = Spot("test", 2.6, 0)
    metrics = _release(state, spot)
    assert metrics["free_entry_deg"] == pytest.approx(np.rad2deg(np.arctan(0.75)))
    assert metrics["free_radial_cm"] == pytest.approx(0, abs=1e-10)
    state[-4] = 0.5
    assert _release(state, spot)["free_entry_deg"] is None


def test_entry_penalty_tracks_both_apex_and_horizontal_speed(monkeypatch):
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_contact_loss import _flight, entry_deficit

    from embodiedforge.basketball.scene import GRAVITY, RIM_HEIGHT

    arc = _flight()
    x = np.zeros(84)
    x[39] = 1
    x[38] = 2.04
    x[78:81] = [2.94, -0.83, 5.31]
    slope = 1.09

    def residual(state):
        values, deriv = arc(state, [3.2, 0.0])
        return entry_deficit(
            values.full().ravel()[2:3],
            state[78:80],
            deriv.full()[2:3],
            np.eye(84)[78:80],
            slope,
        )

    value, jac = residual(x)
    assert value[0] > 0
    for k in (38, 78, 79, 80):
        step = np.eye(84)[k] * 1e-5
        fd = (residual(x + step)[0] - residual(x - step)[0]) / 2e-5
        np.testing.assert_allclose(jac[:, k], fd, rtol=1e-8)
    height = RIM_HEIGHT + (3.0 * slope) ** 2 / (2 * GRAVITY)
    edge, _ = entry_deficit(
        np.array([height]),
        np.array([0.0, -3.0]),
        np.zeros((1, 0)),
        np.zeros((2, 0)),
        slope,
    )
    assert edge.item() == pytest.approx(0, abs=1e-12)


def test_paired_logs_keep_exact_metric_versions(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import METRICS_VERSION, replay_metrics

    shot = SimpleNamespace(metrics={"free_entry_deg": 45.0, "made": True})
    old = replay_metrics(shot, 0.0, 1)
    assert old == {"made": True, "stream_max_state_error": 0.0}
    assert replay_metrics(shot, 0.0, METRICS_VERSION) == {**old, "free_entry_deg": 45.0}
    with pytest.raises(ValueError, match="version"):
        replay_metrics(shot, 0.0, METRICS_VERSION + 1)


def test_relaxed_pipeline_chains_weights_and_uses_new_court(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_relaxed import command, pipeline

    previous, output = tmp_path / "last", tmp_path / "next"
    stages = list(pipeline(output, previous, workers=3, boundary=True, videos=True))
    plan = dict(stages)
    assert len(plan) == len(stages)
    prior = previous / "train"
    court = output / "start/court.xml"
    for step, args in stages:
        cmd = command(args)
        assert all(isinstance(token, str) for token in cmd)
        if "--initial" in args:
            assert args[args.index("--initial") + 1] == prior
            prior = args[args.index("--output") + 1]
            if step == "pad":
                assert "--smooth" in args
                court = output / "pad/court.xml"
            elif step != "start":
                assert args[args.index("--g1") + 1] == court
        for flag in ("--threads", "--workers"):
            if flag in args:
                assert 1 <= args[args.index(flag) + 1] <= 3
    assert prior == output / "final/train"
    assert prior in plan["export"]
    assert "--record" in plan["arena"]
    assert plan["audit"][-1] == 1
    assert (
        dict(pipeline(output, previous, workers=20, physics="mjbatch"))["audit"][-1]
        == 16
    )
    assert "--hand-mesh" in plan["holdout"]
    assert "--compare-lifts" in plan["boundary"]
    assert "--patch-rays" in plan["phases"]
    assert court in plan["history"] and court in plan["export"]
    assert plan["taper"][plan["taper"].index("--updates") + 1] == 13
    assert "--smooth" in plan["lift"]
    assert "--clean" in plan["clean"]
    assert "--every-tick" in plan["training"]
    assert (
        plan["history"][plan["history"].index("--keep") + 1 :]
        == plan["training"][
            plan["training"].index("--indices") + 1 : plan["training"].index(
                "--precision-run"
            )
        ]
    )
    assert all(
        output / name in plan["history"]
        for name in ("touch", "ease", "steady", "taper", "attune")
    )
    assert previous / "deploy" in plan["steps"]
