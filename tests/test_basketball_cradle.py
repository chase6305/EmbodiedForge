"""A new lift must not change the ball, rubber geometry, or controller inputs."""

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
def pair():
    from embodiedforge.basketball.scene import build_scene

    if not os.environ.get("EMBODIEDFORGE_G1_XML") and find_spec("mjlab") is None:
        pytest.skip("Requires the local G1 XML")
    return (
        build_scene(form="adaptive", smooth=True),
        build_scene(form="adaptive", cradle=True),
    )


def test_only_lift_commands_change(pair, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import _check_lifts

    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.motion import contract, reference
    from embodiedforge.basketball.scene import (
        CRADLE_COURT_SHA256,
        SMOOTH_COURT_SHA256,
        scene_xml,
    )

    src = tmp_path / "court.xml"
    old = ET.tostring(scene_xml(form="adaptive", smooth=True))
    new = ET.tostring(scene_xml(form="adaptive", cradle=True))
    assert sha256(old).hexdigest() == SMOOTH_COURT_SHA256
    assert sha256(new).hexdigest() == CRADLE_COURT_SHA256
    assert (
        old.replace(b'name="relaxed_lift" data="2"', b'name="relaxed_lift" data="3"')
        == new
    )
    for payload in (old, new):
        src.write_bytes(payload)
        assert ET.tostring(scene_xml(src, form="adaptive", cradle=True)) == new
    a, b = pair
    first, left = reference(a)
    last, right = reference(b)
    np.testing.assert_array_equal(first, last)
    np.testing.assert_array_equal(left[:, :12], right[:, :12])
    np.testing.assert_array_equal(left[0], right[0])
    np.testing.assert_array_equal(left[grip.START - 1 :], right[grip.START - 1 :])
    assert np.max(np.abs(left - right)) > 0.01
    before = dict(court_sha256=SMOOTH_COURT_SHA256, contract=contract(a))
    after = dict(court_sha256=CRADLE_COURT_SHA256, contract=contract(b))
    _check_lifts(before, after)
    after["contract"]["relaxed_lift"]["rubber"]["solmix"] = "5"
    with pytest.raises(ValueError, match="material"):
        _check_lifts(before, after)


def test_three_fingers_support_a_free_ball(pair):
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.hand_geometry import (
        HOUSING,
        PATCHES,
        TIPS,
        contact_name,
    )
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import DT, GRAVITY, SIDES

    def loads(model):
        q, commands = reference(model)
        data = mj.MjData(model)
        data.qpos[:] = q
        ball = model.geom("ball").id
        digits = ("index", "middle", "ring")
        patches = {
            model.geom(contact_name(side, part)).id: (j, part)
            for j, side in enumerate(SIDES)
            for part in (*PATCHES, *HOUSING)
        }
        force = np.empty(6)
        total = np.zeros((grip.START, 2))
        fingers = np.zeros((*total.shape, 3))
        for k, command in enumerate(commands[: grip.START]):
            data.ctrl[:] = command
            mj.mj_step(model, data)
            if k == 0:
                np.testing.assert_allclose(
                    data.qvel[35:38], [0.0, 0.0, -GRAVITY * DT], atol=1e-13
                )
            for i, contact in enumerate(data.contact):
                if ball not in contact.geom:
                    continue
                hand = int(contact.geom.sum()) - ball
                j, part = patches[hand]
                assert part not in HOUSING
                mj.mj_contactForce(model, data, i, force)
                total[k, j] += force[0]
                if part in digits:
                    fingers[k, j, digits.index(part)] += force[0]
                elif part not in TIPS:
                    assert force[0] < 1e-6
        for trace in total.T:
            first = np.flatnonzero(trace > 1e-6)[0]
            assert first > 0 and (trace[first:] > 1e-6).all()
        return total, fingers

    old, new = map(loads, pair)
    assert new[0].max() < 24
    for count in (2, 3):

        def duration(log, count=count):
            active = (log[1][30:165] > 0.1).sum(-1)
            return (active >= count).sum(0) * DT

        assert (duration(new) > duration(old)).all()
        assert (duration(new) > 0.120).all()


@pytest.mark.parametrize("response", [None, "fast", "slow", "boundary"])
def test_ball_and_rubber_draws_leave_other_trials_intact(monkeypatch, response):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import cases

    nominal = list(cases(819, 18, response=response))
    changed = list(
        cases(819, 18, response=response, radius_jitter_mm=1, rubber_jitter=0.04)
    )
    radii = [item.pop("radius") for item in changed]
    pads = [list(item.pop("rubber").values()) for item in changed]
    assert nominal == changed
    assert 0.119 <= min(radii) < 0.120 < max(radii) <= 0.121
    assert 0.96 <= np.min(pads) < 1 < np.max(pads) <= 1.04
    for kw in (dict(radius_mm=0), dict(radius_jitter_mm=np.nan), dict(rubber_jitter=1)):
        with pytest.raises(ValueError):
            list(cases(1, 2, **kw))


def test_rubber_scales_are_local_and_checked_before_writing(pair):
    from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
    from embodiedforge.basketball.relaxed_lift import RubberDynamics
    from embodiedforge.basketball.scene import SIDES, build_scene

    world = build_scene(form="adaptive", cradle=True)
    old_ref = world.geom_solref.copy()
    old_imp = world.geom_solimp.copy()
    for bad in (0, -1, np.inf, np.nan, 0.1):
        with pytest.raises(ValueError):
            RubberDynamics(time_scale=bad).apply(world)
        np.testing.assert_array_equal(world.geom_solref, old_ref)
        np.testing.assert_array_equal(world.geom_solimp, old_imp)
    RubberDynamics(1.02, 0.98, 1.03, 0.97).apply(world)
    patches = [world.geom(contact_name(s, p)).id for s in SIDES for p in PATCHES]
    old_ref[patches] *= [1.02, 0.98]
    old_imp[patches, 1:3] *= [1.03, 0.97]
    np.testing.assert_array_equal(world.geom_solref, old_ref)
    np.testing.assert_array_equal(world.geom_solimp, old_imp)
    with pytest.raises(ValueError, match="progressive"):
        RubberDynamics().apply(build_scene(form="adaptive", relaxed=True))


def test_lift_loads_include_only_three_digits_and_align_queue(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from g1_finger_loads import LIFT, lift_loads

    from embodiedforge.basketball.hand_geometry import REGIONS

    loads = np.zeros((240, 2, len(REGIONS)))
    loads[:, :, REGIONS.index("palm")] = 5
    loads[LIFT, 0, REGIONS.index("middle")] = 8
    loads[LIFT, 0, REGIONS.index("index")] = 2
    loads[30:80, 0, REGIONS.index("ring")] = 0.5
    loads[80:120, 0, REGIONS.index("ring")] = 1.25
    loads[120:165, 0, REGIONS.index("ring")] = 0.1
    result = lift_loads(loads)
    assert result == lift_loads(np.roll(loads, 10, axis=0), delay=10)
    left = result["left"]
    assert left["three_ms"] == 180
    assert left["three_over_half_n_ms"] == left["three_over_one_n_ms"] == 80
    assert left["pair_or_more_ms"] == 270
    assert result["right"]["pair_or_more_ms"] == 0
    assert result["both"]["six_ms"] == result["both"]["longest_ms"] == 0
    legacy = lift_loads(loads, both=False)
    assert legacy == {side: result[side] for side in ("left", "right")}
    loads[40:100, 1] = 2.0
    loads[70, 1, REGIONS.index("ring")] = 0.1
    # Two separate holds. Exactly 0.1 N breaks a run, and 0.5 is not above 0.5.
    expected = dict(
        six_ms=118, longest_ms=60, six_over_half_n_ms=40, six_over_one_n_ms=40
    )
    assert lift_loads(loads)["both"] == expected
    assert lift_loads(np.roll(loads, 10, axis=0), delay=10)["both"] == expected
    with pytest.raises(ValueError, match="window"):
        lift_loads(loads[:164])


def test_encoder_ball_response_roundtrip_and_bounds(pair, tmp_path):
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.ball_response import MAX_MM
    from embodiedforge.basketball.policy import checkpoint, make_policy, read_policy

    model = pair[0]
    policy = make_policy(model)
    with pytest.raises(ValueError, match="calibrated"):
        policy.enable_ball_response()
    policy.reset_feedback(DRIVE_MODES)
    policy.enable_stance_feedback()
    policy.enable_finger_feedback()
    policy.enable_transition()
    policy.enable_residual()
    policy.requires_grad_(False)
    history = policy.center.repeat(5, 1)
    history[:, 1] += history.new_tensor([-5, -0.9, 0, 0.8, 6])
    targets = history.new_tensor(
        [[1.0, -2.0], [2.0, 0.1], [2.6, 0.0], [3.0, -0.1], [4.0, 2.0]]
    )
    observations = torch.cat((targets, history), dim=1)
    baseline = policy(observations)
    from embodiedforge.basketball.deploy import _adaptive_probes
    from embodiedforge.basketball.scene import scene_xml

    xml = ET.tostring(scene_xml(form="adaptive", smooth=True))
    small = np.array(_adaptive_probes(policy, model, xml))
    policy.enable_ball_response()
    policy.enable_ball_response()
    probes = np.array(_adaptive_probes(policy, model, xml)).reshape(5, *small.shape)
    np.testing.assert_array_equal(probes[0], small)
    np.testing.assert_array_equal(probes[:, :, :2], np.tile(small[:, :2], (5, 1, 1)))
    # Encoder histories vary with physical radius, the nominal model is unchanged.
    assert np.all(np.max(abs(probes[1:, :, 2:] - small[:, 2:]), axis=(1, 2)) > 1e-6)
    np.testing.assert_array_equal(np.array(policy.probes(model)), small)
    policy.requires_grad_(False)
    response = policy.ball_response
    torch.testing.assert_close(policy(observations), baseline, rtol=0, atol=1e-14)
    response.radius[2] = 1.0
    response.sensors[2] = 2.0
    response.shift[0, 0] = 1e-4
    response.arm.copy_(
        torch.linspace(-0.003, 0.003, response.arm.numel()).view_as(response.arm)
    )
    raw, mm, shift = response.observe(history - policy.center)
    assert raw[0, 0] < -MAX_MM and raw[-1, 0] > MAX_MM
    assert mm[0, 0] == -MAX_MM and mm[-1, 0] == MAX_MM
    torch.testing.assert_close(shift, (mm * 1e-4).expand_as(shift))
    low, high = policy.command_bounds()
    commands = policy(observations)
    assert torch.all((commands >= low - 1.0e-11) & (commands <= high + 1.0e-11))
    assert (commands[:2, :, 12:] != baseline[:2, :, 12:]).any()
    torch.testing.assert_close(commands[2], baseline[2], rtol=0, atol=1e-14)
    path = tmp_path / "response.json"
    data = checkpoint(policy, model)
    path.write_text(json.dumps(data))
    torch.testing.assert_close(
        read_policy(model, path)(observations), commands, rtol=0, atol=0
    )
    data.pop("ball_response.arm")
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Unexpected"):
        read_policy(model, path)


def test_forward_reserve_keeps_commands_inside_original_aim_range(pair, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from extend_g1_aim import RESERVE_MM, rebase

    from embodiedforge.basketball.adaptive import _D_LIMIT, DRIVE_MODES, RANGE
    from embodiedforge.basketball.policy import make_policy

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2397)
        policy = make_policy(pair[1])
        with pytest.raises(ValueError, match="calibrated"):
            rebase(policy)
        policy.reset_feedback(DRIVE_MODES)
        policy.enable_stance_feedback()
        policy.enable_finger_feedback()
        policy.enable_transition()
        policy.enable_residual()
        policy.requires_grad_(False)
        policy.direction.normal_(std=0.2)
        policy.finger_response.normal_(std=0.015)
        policy.finger_sensor.normal_(std=0.1)
        policy.stance_sensor.normal_(std=0.13)
        policy.stance_rate.normal_(std=0.01)
        policy.feedback[:9].normal_(std=0.003)
        x = torch.linspace(2.0, 3.2, 84, dtype=torch.double)
        y = x.new_empty(len(x)).uniform_(-0.08, 0.08)
        target = torch.stack((x, y), dim=1)
        angles = policy.center + x.new_empty(len(x), policy.center.numel()).normal_(
            std=0.01
        )
        obs = torch.cat((target, angles), dim=1)
        baseline = policy(obs)
        changed = rebase(policy)
        torch.testing.assert_close(baseline, changed(obs), rtol=0, atol=2e-12)
        torch.testing.assert_close(baseline, policy(obs), rtol=0, atol=0)
        # The top of the new normalized interval reaches beyond the old one.
        far = target.clone()
        far[:, 0] = 2.6 + RANGE * _D_LIMIT
        extension = policy.normalized_range(far[:, :1]) + RESERVE_MM * 0.001 / RANGE
        _, lateral = policy.aim_coordinates(far)
        signal = policy.finger_signal(angles)
        fixed, slope = policy.finger_response.unbind()
        expected = policy.commands(
            policy.weights(extension, lateral)
            + signal @ fixed
            + (extension * signal) @ slope
        )
        torch.testing.assert_close(
            expected, changed.aimed(far, angles), rtol=0, atol=2e-12
        )
        with pytest.raises(ValueError, match="positive"):
            rebase(policy, -1)


def test_ball_readouts_match_torch_and_restore_training_snapshot(
    pair, monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from fit_g1_ball_inverse import restore_inverse, save_inverse
    from g1_ball_readout import _size, alignment, install, readouts
    from g1_ball_trials import TRIAL

    from embodiedforge.basketball.adaptive import DRIVE_MODES
    from embodiedforge.basketball.policy import make_policy

    policy = make_policy(pair[1])
    policy.reset_feedback(DRIVE_MODES)
    policy.enable_stance_feedback()
    policy.enable_finger_feedback()
    policy.enable_transition()
    policy.enable_residual()
    rng = np.random.default_rng(195)
    # Matched pairs with a known encoder shift and a common pre-lift bias.
    data = np.zeros((21, 28), dtype=TRIAL)
    nominal = policy.center.detach().numpy()
    data["nominal_angles"] = rng.normal(nominal, 1e-4, data["angles"].shape)
    size = rng.uniform(-1.45, 1.45, size=(*data.shape, 1))
    data["shift"][..., 0:1] = size
    delta = rng.normal(0.0, 5e-4, nominal.size)
    data["angles"] = data["nominal_angles"] + size * delta
    weights = readouts(data[:-1])
    weights["shift"] = alignment(data[:-1], weights)
    install(policy, weights)
    policy.requires_grad_(False)
    response = policy.ball_response
    test = data[-1]["angles"].copy()
    raw, mm = _size(test, weights)
    offset = torch.from_numpy(test) - policy.center
    estimate, observed, shift = response.observe(offset)
    np.testing.assert_allclose(estimate, raw, atol=1e-10)
    np.testing.assert_allclose(observed, mm, atol=1e-10)
    assert abs(raw - size[-1]).mean() < 0.05
    assert abs(test - shift.numpy() - data[-1]["nominal_angles"]).mean() < 0.0001
    inverse = response.inverse[0].weight
    original = inverse.clone()
    entry = {"epoch": 4, "inverse_sha256": save_inverse(policy, tmp_path, 4)}
    inverse.zero_()
    restore_inverse(policy, tmp_path, entry)
    torch.testing.assert_close(original, inverse, rtol=0, atol=0)
    entry["inverse_sha256"] = ""
    with pytest.raises(ValueError, match="snapshot"):
        restore_inverse(policy, tmp_path, entry)


def test_cradle_recipe_keeps_the_same_parent_and_recorded_prefix(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_relaxed import command, pipeline

    old, new = tmp_path / "old", tmp_path / "new"
    plan = dict(
        pipeline(
            new,
            old,
            workers=3,
            cradle=True,
            fit_pickup=True,
            videos=True,
            boundary=True,
        )
    )
    for args in plan.values():
        assert all(isinstance(x, str) for x in command(args))
    assert old / "pad/court.xml" in plan["pickup-fit"]
    assert old / "attune" in plan["receive"]
    assert "--cradle" in plan["receive"]
    prior = new / "receive"
    for key in ("cbias", "cpress", "cfix", "ctaper", "caim", "residual"):
        args = plan[key]
        assert args[args.index("--initial") + 1] == prior
        assert args[args.index("--g1") + 1] == new / "receive/court.xml"
        prior = args[args.index("--output") + 1]
    assert prior == new / "cradle/train"
    assert prior in plan["export"]
    assert old / "final" in plan["cradle"]
    assert old / "final/deploy" in plan["boundary"]
    assert new / "fit" in plan["pickup"]
    assert new / "cradle/training" in plan["training"]
    with pytest.raises(ValueError, match="--cradle"):
        list(pipeline(new, old, fit_pickup=True))


def test_ball_balance_uses_gravity_friction_and_signed_contacts(pair, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import audit_g1_ball_balance as balance

    from embodiedforge.basketball.motion import SPOTS
    from embodiedforge.basketball.replay import replay
    from embodiedforge.basketball.scene import DT, GRAVITY

    model = pair[1]
    result = replay(model, SPOTS[0])
    n = balance.HORIZON
    data = balance.contacts(
        model,
        result.states[: n + 1],
        result.commands[:n],
        result.hand_region_loads_n[:n],
    )
    release = round(result.metrics["release_s"] / DT)
    mass = model.body("basketball").mass[0]
    row = balance.summarize(data, release, mass, model.opt.gravity)
    assert row["free_start_ms"] > 0 and row["flight_ms"] >= 200
    assert row["free_max_n"] < 1e-8
    assert np.max(np.abs(data["friction_n"][:, :, 2])) > 1.0
    z = model.nq + int(model.joint("ball_free").dofadr[0]) + 2
    np.testing.assert_allclose(result.states[1, z], -DT * GRAVITY, atol=1e-13)
    # The measured net vertical impulse includes gravity across all steps,
    # even where neither hand touches the ball.
    assert abs(row["to_release"]["net_z_ns"] - mass * result.states[release, z]) < 1e-6
    for field in ("normal_n", "friction_n", "moment_nm"):
        changed = data[field].copy()
        changed[3, 1, 2] += 0.01
        with pytest.raises(ArithmeticError, match="momentum"):
            balance.summarize(
                {**data, field: changed}, release, mass, model.opt.gravity
            )
    with pytest.raises(ValueError, match="free flight"):
        balance.summarize(data, release + 1, mass, model.opt.gravity)


def test_ball_wrench_both_solver_orders(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_ball_balance import world_wrench

    frame = np.eye(3)[[2, 0, 1]]
    wrench = np.array([4.0, -2.0, 3.0, 0.1, 0.2, 0.3])
    arm = np.array([0.0, 0.0, -0.12])
    # Swap bodies while retaining a right-handed contact frame and making
    # the tangential impulses in world coordinates act on the other body.
    for axes, local, second in (
        (frame, wrench, True),
        (
            frame * np.array([-1.0, 1.0, -1.0])[:, None],
            wrench * [1, -1, 1, 1, -1, 1],
            False,
        ),
    ):
        normal, shear, moment = world_wrench(axes, local, arm, second)
        np.testing.assert_array_equal(normal, [0, 0, 4])
        np.testing.assert_array_equal(shear, [-2, 3, 0])
        np.testing.assert_allclose(moment, [0.56, 0.54, 0.10])


def test_middle_capsule_only_extends_the_two_fitted_tips(pair, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from evaluate_g1_drive_transfer import _check_lifts

    from embodiedforge.basketball.hand_geometry import (
        contact_name,
        has_middle_capsule,
        middle_endpoints,
        nearest_cap,
        validate_hand,
    )
    from embodiedforge.basketball.motion import contract, reference
    from embodiedforge.basketball.scene import (
        CRADLE_COURT_SHA256,
        MIDDLE_CAPSULE_SHA256,
        SIDES,
        build_scene,
        scene_xml,
    )

    _, initial = pair
    source = tmp_path / "court.xml"
    raw = ET.tostring(scene_xml(form="adaptive", middle_capsule=True))
    assert sha256(raw).hexdigest() == MIDDLE_CAPSULE_SHA256
    source.write_bytes(raw)
    modified = build_scene(source, form="adaptive")
    assert has_middle_capsule(modified) and not has_middle_capsule(initial)
    assert modified.neq == modified.nmocap == 0
    for old, new in zip(reference(initial), reference(modified), strict=True):
        np.testing.assert_array_equal(old, new)
    for field in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "geom_friction",
        "geom_margin",
        "geom_gap",
        "geom_solref",
        "geom_solimp",
    ):
        np.testing.assert_array_equal(getattr(initial, field), getattr(modified, field))
    data = mj.MjData(modified)
    data.qpos[:] = reference(initial)[0]
    mj.mj_fwdPosition(modified, data)
    rest = np.ones(modified.ngeom, dtype=bool)
    for side in SIDES:
        validate_hand(modified, side)
        g = modified.geom(contact_name(side, "middle"))
        rest[g.id] = False
        assert g.size[0] == initial.geom_size[g.id, 0] == 0.0024
        body = modified.geom_bodyid[g.id]
        a, b = (
            middle_endpoints(side) @ data.xmat[body].reshape(3, 3).T + data.xpos[body]
        )
        # Project onto the segment, including both spherical caps.
        for t in (-3.0, 0.0, 0.35, 0.91, 1.0, 7.0):
            expected = a + np.clip(t, 0.0, 1.0) * (b - a)
            ball = a + t * (b - a) + 0.12 * data.xmat[body].reshape(3, 3)[:, 0]
            np.testing.assert_allclose(
                nearest_cap(modified, data, g.id, ball), expected, atol=1e-13
            )
    for field in ("geom_pos", "geom_quat", "geom_type", "geom_size"):
        np.testing.assert_array_equal(
            getattr(initial, field)[rest], getattr(modified, field)[rest]
        )
    before = dict(contract=contract(initial), court_sha256=CRADLE_COURT_SHA256)
    after = dict(contract=contract(modified), court_sha256=MIDDLE_CAPSULE_SHA256)
    _check_lifts(before, after)
    for key, value in (
        ("middle_capsule_end_mm", [170.18, 42.35, 8.3]),
        ("control_period_s", 0.004),
    ):
        with pytest.raises(ValueError, match="middle fingertip"):
            _check_lifts(
                before, dict(after, contract={**after["contract"], key: value})
            )
    modified.geom_size[g.id, 1] *= 1.02
    with pytest.raises(ValueError, match="Incompatible"):
        validate_hand(modified, side)


def test_distal_rubber_query_and_active_tip_accounting(pair, monkeypatch):
    pytest.importorskip("scipy")
    pytest.importorskip("trimesh")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from audit_g1_distal_surfaces import compare_caps, nearest_rubber, summarize
    from audit_g1_hands import DISTAL, Surface
    from trimesh.triangles import closest_point

    from embodiedforge.basketball.arena import visual_model
    from embodiedforge.basketball.hand_geometry import contact_name, nearest_cap
    from embodiedforge.basketball.motion import reference
    from embodiedforge.basketball.scene import BALL_RADIUS, SIDES, g1_path

    if not (g1_path().parent / "assets").is_dir():
        pytest.skip("Requires original G1 meshes")
    view = visual_model(None, 80, 60, form="adaptive", middle_capsule=True)
    data = mj.MjData(view)
    data.qpos[:] = reference(pair[1])[0]
    mj.mj_fwdPosition(view, data)
    for side in SIDES:
        for part in DISTAL:
            hand = Surface(view, side, distal=part)
            ball = data.qpos[36:39]
            wrist = (ball - data.xpos[hand.body]) @ data.xmat[hand.body].reshape(3, 3)
            sphere, cap, _ = compare_caps(wrist, side, part)
            g = view.geom(contact_name(side, part)).id
            point = nearest_cap(view, data, g, ball)
            actual = np.linalg.norm(ball - point) - view.geom_size[g, 0] - BALL_RADIUS
            assert cap == pytest.approx(actual * 1000, abs=1e-9)
            assert cap <= sphere + 1e-10
            gap, nearest = nearest_rubber(view, hand, wrist[None])
            local = hand.local(data, ball)
            points = closest_point(
                hand.triangles, np.broadcast_to(local, (len(hand.triangles), 3))
            )
            expected = np.linalg.norm(points - local, axis=1).min()
            assert gap[0] == pytest.approx((expected - BALL_RADIUS) * 1000, abs=1e-9)
            assert np.linalg.norm(nearest[0] - wrist) == pytest.approx(
                expected, abs=1e-12
            )

    def summary(active):
        return summarize(
            np.array([[1.0, 0.0, 0.0]]),
            np.array([[1.0, 2.0, 0.0]]),
            np.array([[active, -0.1, -0.024]]),
            np.array([[0.01, 0.04, 0.02]]),
            np.array([[-0.05, 0.02, 0.011]]),
            np.array([[1.0, 0.5, 0.2]]),
            capsule=True,
        )

    row = summary(-0.21)
    assert row["loaded_samples"] == row["other_patch_only"] == 1
    assert row["unloaded_positive_collider_gap_samples"] == 1
    assert row["coverage_error_mm"]["max"] == pytest.approx(0.16)
    assert row["axis_counts"] == [0, 0, 1]
    with pytest.raises(ValueError, match="separated"):
        summary(0.1)
