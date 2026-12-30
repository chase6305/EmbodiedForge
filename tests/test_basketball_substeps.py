"""The physical clock can change without advancing any sensor deadlines."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import audit_g1_substeps

    return audit_g1_substeps


@pytest.mark.parametrize("substeps", [1, 2, 4])
def test_substeps_preserve_hand_intervals_and_motor_delay(audit, substeps):
    s, lag = substeps, 7
    r = np.zeros((s * audit.STEPS, 2, len(audit.REGIONS)))
    r[s * (30 + lag) : s * (105 + lag), :, :3] = 0.8
    r[s * (231 + lag) : s * (260 + lag), 1, :2] = 2.3
    r[s * (220 + lag) : s * (224 + lag), 0, audit.REGIONS.index("little")] = 2.8
    result = audit.contact_metrics(r, r[..., :3], lag, s)
    assert result["six_floor_150ms_n"] == 0.8
    assert result["dual_ms"] == 58.0
    assert result["hold"]["six_n"] == result["six_floor_150ms_n"]
    assert result["hold"]["pair_n"] == 0
    assert result["hold"]["pair_missing_ms"] == 182
    assert result["weaker_n"] == 2.3
    assert result["release_ms"] == (260 + lag) * 2
    assert result["guide_little_only_ms"] == 8.0
    assert result["guide_little_impulse_mns"] == pytest.approx(22.4)
    assert result["guide_recontacts"] == 0
    r[s * (231 + lag) + 1, 1, 0] = 0
    r[s * (224 + lag) + 1, 0, 0] = 0.015
    brief = audit.contact_metrics(r, r[..., :3], lag, s)
    assert brief["guide_recontacts"] == 1
    assert brief["dual_ms"] == 58 - 2 / s
    assert brief["weaker_n"] == 0


def test_substep_samples_reuse_the_same_disturbances(audit):
    assert len(list(audit.sample(0, 1, False))) == 16
    random = list(audit.sample(8, 17, True))
    assert random == list(audit.sample(8, 17, True))
    for item in random:
        _, config = audit.parameters(item)
        assert config["delay"] == item["delay"]
        assert config["radius"] == item["radius"]
        assert config["noise_seed"] == item["noise_seed"]


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_descending_crossing_uses_the_solver_clock(audit, factor):
    from g1_substep_trials import crossing

    from embodiedforge.basketball.scene import GRAVITY, RIM_HEIGHT

    dt = audit.DT / factor
    path = np.zeros((2, 3, 85))
    path[:, -1, 37:40] = [0.14, 0.062, RIM_HEIGHT]
    path[:, :, -6:-4] = [2.1, -0.13]
    path[:, :, -4] = GRAVITY * (0.43 + dt * np.array([2.5, 1.5, 0.5]))
    expected = np.array([0.14, 0.062]) + 0.86 * np.array([2.1, -0.13])
    np.testing.assert_allclose(
        crossing(path, factor), np.tile(expected, (2, 1)), atol=1e-12, rtol=0
    )
    path[1, -1, -4] += 1e-5
    with pytest.raises(ValueError, match="detached"):
        crossing(path, factor)


def test_pickup_preserves_500hz_sample_times_and_command_queue(audit, monkeypatch):
    from types import SimpleNamespace

    import g1_ball_trials as lifts

    grip = audit.grip
    window = grip.PREPARED_SUPPORT
    steps = grip.START + 10
    base = np.broadcast_to(np.arange(steps, dtype=float)[:, None], (steps, 29)).copy()
    lag = np.array([0, 7, 10])
    readings = []
    factor = None

    def action(x, pulse, first):
        readings.append(x.copy())
        out = np.zeros((pulse.steps, 29), dtype=np.float32)
        out[:, 12:] = first
        return out

    def simulate(model, data, initial, commands):
        del model, data, initial
        for i in range(1, factor):
            np.testing.assert_array_equal(commands[:, ::factor], commands[:, i::factor])
        n = commands.shape[1]
        clocks = np.arange(1, n + 1) / factor
        path = np.zeros((len(lag), n, 85))
        path[..., 0] = clocks * audit.DT
        path[..., 8:37] = commands + clocks[None, :, None] * 0.125
        return path, None

    monkeypatch.setattr(lifts.mj, "MjData", lambda _: None)
    monkeypatch.setattr(lifts.rollout, "rollout", simulate)
    actor = SimpleNamespace(
        support_window=window,
        support_feedback=True,
        lift_feedback=True,
        support_action=lambda x: action(x, window, 0.25),
        early_action=lambda x: action(x, grip.LIFT, -0.5),
    )
    for factor in audit.FACTORS:
        readings.clear()
        model = SimpleNamespace(opt=SimpleNamespace(timestep=audit.DT / factor))
        angles, state = lifts.deployed_lift(
            model, None, base, lag, actor, sigma=0, seed=0, substeps=factor
        )
        np.testing.assert_array_equal(state[:, 0], (grip.START + lag) * audit.DT)
        np.testing.assert_array_equal(np.stack(readings[:3]), angles[:, : window.width])
        np.testing.assert_array_equal(
            np.stack(readings[3:]), angles[:, : grip.EARLY_WIDTH]
        )
        if factor == 1:
            baseline = angles, state
        else:
            np.testing.assert_array_equal(angles, baseline[0])
            np.testing.assert_array_equal(state, baseline[1])
    with pytest.raises(ValueError, match="500 Hz"):
        lifts.deployed_lift(model, None, base, lag, actor, sigma=0, seed=0)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_release_prediction_reports_signed_misses_in_body_axes(audit, factor):
    from embodiedforge.basketball.motion import rotation
    from embodiedforge.basketball.scene import GRAVITY, RIM_HEIGHT

    dt = audit.DT / factor
    spot = audit.Spot("test", 2.1, 53, 1.5)
    state = np.zeros(84)
    state[39] = 1
    heading = rotation(spot.yaw)
    state[36:38] = heading @ [-1.713, 0.041]
    state[38] = RIM_HEIGHT
    state[-6:-4] = heading @ [2.0, -0.05]
    state[-4] = GRAVITY * (0.43 + 0.5 * dt)
    info = audit._release(state, spot, dt=dt, components=True)
    assert info["free_forward_mm"] == pytest.approx(7)
    assert info["free_lateral_mm"] == pytest.approx(-2)
    assert info["free_radial_cm"] == pytest.approx(np.hypot(0.7, 0.2))
    assert info["free_entry_deg"] == pytest.approx(
        np.degrees(np.arctan2(0.43 * GRAVITY, np.hypot(2, 0.05)))
    )
    state[-4] = -1
    info = audit._release(state, spot, dt=dt, components=True)
    for key in (
        "free_entry_deg",
        "free_radial_cm",
        "free_lateral_mm",
        "free_forward_mm",
    ):
        assert info[key] is None


@pytest.fixture
def specialized(audit):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from embodiedforge.basketball.ball_response import BallResponse

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(6511)
        actor = SimpleNamespace(
            base=torch.zeros(1, dtype=torch.float64),
            direction=torch.zeros(1, 10),
            residual=[torch.nn.Linear(10, 2)],
            center=torch.randn(1, audit.grip.WIDTH, dtype=torch.float64),
        )
        response = BallResponse(actor)
        actor.ball_response = response.requires_grad_(False)
        with pytest.raises(ValueError, match="paired"):
            response.enable_substep_correction()
        response.enable_pressure()
        response.enable_material()
        response.enable_forecast()
        response.enable_pressure_inverse()
        yield actor


def test_aim_change_is_zero_on_original_history_and_radially_bounded(
    audit, specialized
):
    import torch

    from embodiedforge.basketball.ball_response import SUBSTEP_GATE, SUBSTEP_LIMIT_M

    low, high = SUBSTEP_GATE
    r = specialized.ball_response
    state = torch.get_rng_state()
    r.enable_substep_correction()
    torch.testing.assert_close(state, torch.get_rng_state())
    head = r.substep_head
    r.enable_substep_correction()
    assert head is r.substep_head
    angles = torch.zeros(5, audit.grip.WIDTH, dtype=torch.float64)
    angles[:, 0] = angles.new_tensor([-0.13, low, (high + low) / 2, high, 2])
    inputs = angles.new_zeros(5, r.inverse[0].in_features)
    aim = angles.new_zeros(5, 2)
    assert torch.count_nonzero(r.substep_delta(inputs, aim, aim, angles)) == 0
    with torch.no_grad():
        r.substep_gate.weight.zero_()
        r.substep_gate.weight[0, 0] = 1
        r.substep_gate.bias.zero_()
        head[-1].bias.copy_(angles.new_tensor([-3, 4]))
    y = r.substep_delta(inputs, aim, aim, angles)
    expected = angles.new_tensor([0, 0, 0.5, 1, 1])[:, None] * SUBSTEP_LIMIT_M
    torch.testing.assert_close(y, expected * angles.new_tensor([-0.6, 0.8]))


def test_fold_preserves_projection_but_removes_physical_labels(audit, specialized):
    import torch
    from fit_g1_substeps import basis, compare_fold, install, predict

    from embodiedforge.basketball.ball_response import trim_model

    rng = np.random.default_rng(64157)
    factors = np.tile([1, 2, 4], 80)
    angles = specialized.center.numpy() + rng.normal(
        scale=1e-4, size=(len(factors), audit.grip.WIDTH)
    )
    angles[:, -1] += np.log2(factors) * 0.002
    components = 7
    transform = basis(angles, factors, components)
    origin, sensor, matrix = transform
    sensor_data = (angles - origin) @ np.column_stack((matrix, sensor))
    assert sensor_data[factors == 1, -1].mean() == pytest.approx(0, abs=1e-9)
    assert sensor_data[factors == 2, -1].mean() == pytest.approx(1)
    with pytest.raises(ValueError, match="groups"):
        basis(angles[factors > 1], factors[factors > 1], components)
    with pytest.raises(ValueError, match="shifted"):
        basis(angles * 0, factors, components)
    r = specialized.ball_response
    width = r.inverse[0].in_features
    x = np.column_stack((rng.normal(size=(len(angles), width + 4)), sensor_data))
    mean, gain = x.mean(axis=0), rng.uniform(0.8, 1.2, x.shape[1])
    net = trim_model(x.shape[1], 18)
    expected = predict(net, torch.from_numpy((x - mean) * gain).float(), x[:, -1])
    install(specialized, net, transform, mean, gain)
    assert r.substep_head[-1].out_features == 2
    assert r.substep_head[0].in_features == width + 4 + audit.grip.WIDTH
    assert compare_fold(specialized, x, {"angles": angles}, expected, components) < 1e-7
    with pytest.raises(ValueError, match="original"):
        install(specialized, net, transform, mean, gain)


def test_substep_comparison_rejects_case_and_command_changes(audit):
    from copy import deepcopy

    from compare_g1_substeps import paired

    row = dict(
        index=0,
        trial={"delay": 3},
        factors={
            str(k): dict(
                states_sha256="3" * 64,
                commands_sha256="1" * 64,
                swish=True,
                saturated_ms=1.0,
                free_radial_cm=1.6,
            )
            for k in audit.FACTORS
        },
    )
    other = deepcopy(row)
    other["factors"]["4"].update(swish=False, saturated_ms=0, free_radial_cm=0.2)
    score = paired([row], [other])
    assert score["4"]["lost_swishes"] == [0]
    assert score["4"]["cleared_saturations"] == [0]
    assert score["4"]["mean_change_mm"] == pytest.approx(-14)
    other["factors"]["1"]["commands_sha256"] = "2" * 64
    with pytest.raises(ValueError, match="trajectory"):
        paired([row], [other])
    other["trial"]["delay"] = 4
    with pytest.raises(ValueError, match="Unpaired"):
        paired([row], [other])


def test_substep_pass_keeps_original_arena_and_pairs_each_disturbance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_response import pipeline

    base, prior = Path("training"), Path("prior")
    normal = list(
        pipeline(
            base, prior, foot_load=True, balanced_release=True, boundary=True, workers=2
        )
    )
    steps = list(
        pipeline(
            base,
            prior,
            foot_load=True,
            balanced_release=True,
            boundary=True,
            substeps=True,
            workers=2,
        )
    )
    assert steps[: len(normal)] == normal
    plan = dict(steps)
    assert len(plan) == len(steps)
    teacher = plan["export"][-1].parent
    extra = teacher.with_name(teacher.name + "_rates")
    assert plan["substep-trials"][1:3] == [
        teacher / "deploy/court.xml",
        teacher / "deploy",
    ]
    assert plan["substep-fit"][1:] == [
        teacher,
        teacher / "integration/trials",
        extra / "train",
    ]
    assert plan["substep-export"][-1] == extra / "deploy"
    for tag in ("random", "nominal", "boundary"):
        a, b = (plan[f"substep-{name}-{tag}"] for name in ("teacher", "policy"))
        assert a[1] == teacher / "deploy" and b[1] == extra / "deploy"
        assert a[3:] == b[3:]
    assert plan["substep-compare"][1:3] == [teacher, extra]
    simple = dict(pipeline(base, prior, substeps=True))
    assert "substep-teacher-boundary" not in simple
    assert "substep-fit" in simple


@pytest.mark.parametrize("factor", [2, 4])
def test_apg_free_flight_matches_measured_arc_and_direction(audit, factor):
    pytest.importorskip("scipy")
    from g1_substep_release import free_flight
    from g1_substep_trials import crossing

    from embodiedforge.basketball.scene import GRAVITY

    dt = audit.DT / factor
    x = np.zeros(84)
    x[36:39] = [0.25, -0.04, 1.975]
    x[78:81] = [3.1, -0.25, 5.15]
    dx = np.random.default_rng(417).normal(size=(len(x), 4))
    xy, dxy, apex, da = free_flight(x, dx, dt)

    def measured(state):
        path = np.tile(np.r_[0.0, state], (1, 3, 1))
        path[0, :, -4] += GRAVITY * dt * np.arange(2, -1, -1)
        up = state[80] - GRAVITY * dt / 2
        return np.r_[crossing(path, factor)[0], state[38] + up**2 / (2 * GRAVITY)]

    np.testing.assert_allclose(np.r_[xy, apex], measured(x), atol=1e-12, rtol=0)
    for direction, predicted in zip(dx.T, np.vstack((dxy, da)).T, strict=True):
        h = 1e-6 * direction
        expected = (measured(x + h) - measured(x - h)) / 2e-6
        np.testing.assert_allclose(predicted, expected, atol=2e-9, rtol=1e-9)


def test_release_basis_and_pulse_only_change_right_arm(audit, specialized):
    import torch

    pytest.importorskip("scipy")
    from fit_g1_substep_release import attach
    from g1_substep_release import JOINTS, KNOTS, WINDOW, pulse_basis

    coeff = pulse_basis()
    n = len(KNOTS) - 1
    assert coeff.shape == (WINDOW, 29, len(JOINTS) * n)
    assert np.flatnonzero(coeff.any((0, 2))).tolist() == list(JOINTS)
    for j, index in enumerate(JOINTS):
        xx = coeff[list(KNOTS[:-1]), index, j * n : (j + 1) * n]
        np.testing.assert_allclose(xx, np.eye(n), atol=1e-12)
    assert not coeff[KNOTS[-1] :].any()
    r = specialized.ball_response
    with pytest.raises(ValueError, match="detector"):
        r.enable_substep_pulse(WINDOW)
    r.enable_substep_correction()
    wave = coeff @ np.random.default_rng(58152).normal(0, 0.006, coeff.shape[-1])
    attach(specialized, wave)
    torch.testing.assert_close(r.substep_wave, torch.from_numpy(wave[:, 22:]))
    for i, j, value in (
        (1, 0, 0.0001),
        (0, 26, 0.02),
        (1, 27, 0.106),
        (2, 27, np.nan),
        (-1, 24, 0.01),
    ):
        invalid = wave.copy()
        invalid[i, j] = value
        with pytest.raises(ValueError, match="right-arm"):
            attach(specialized, invalid)
    torch.testing.assert_close(r.substep_wave, torch.from_numpy(wave[:, 22:]))


def test_arm_selection_uses_training_profiles_and_rejects_mixed_worlds(audit):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from fit_g1_substep_release import activation, select
    from g1_substep_release import native_model
    from g1_substep_trials import CYCLE, LAUNCH_FORMAT, SHOTS

    factors = np.tile(CYCLE, 5)
    data = np.zeros((len(factors), SHOTS), dtype=LAUNCH_FORMAT)
    data["angles"][..., -1] = np.log2(factors[:, None]) * 0.002
    data["apex_m"] = 3.65
    data["horizontal_velocity"][..., 0] = 2.6
    data["demand"][1, 11, 22] = 1.12
    split = 20
    wt = activation(data, split, factors)
    assert np.all(wt[factors == 1] == 0)
    assert np.all(wt[factors != 1] == 1)
    data["angles"][-1, 1, 0] = 4
    np.testing.assert_array_equal(activation(data, split, factors)[:split], wt[:split])
    selection = select(data[:split], factors[:split], 5)
    assert len(selection) == 6
    assert all(item["profile"] < split for item in selection)
    assert any(a["profile"] == 1 and 11 in a["slots"] for a in selection)
    with pytest.raises(ValueError, match="training worlds"):
        select(data[:split], factors[:split], 9)
    data["shift"][0, 1, 0] = 1.5
    with pytest.raises(ValueError, match="single physical"):
        native_model(None, data[0], 2)
    with pytest.raises(ValueError, match="refined"):
        native_model(None, data[0], 1)
    data["angles"][23, :, -1] = 0.002
    with pytest.raises(ValueError, match="original-clock"):
        activation(data, split, factors)


def test_handoff_selection_tracks_the_yaw_drive_and_support_floor(audit):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from fit_g1_substep_release import keeps_handoff, select
    from g1_substep_trials import CYCLE, LAUNCH_FORMAT, SHOTS

    factors = np.tile(CYCLE, 5)
    data = np.zeros((len(factors), SHOTS), dtype=LAUNCH_FORMAT)
    data["apex_m"] = 3.65
    data["horizontal_velocity"][..., 0] = 2.6
    data["demand"][19, 18, 28] = 1.32
    chosen = select(data[:20], factors[:20], 5, arm_handoff=True)
    assert all(item["profile"] < 20 for item in chosen)
    assert any(c["profile"] == 19 and 18 in c["slots"] for c in chosen)
    initial = dict(min_arm_mm=1.83, min_sole_n=12.0, min_push_n=0.8)
    for field, limit in (("min_arm_mm", 1.1), ("min_sole_n", 6), ("min_push_n", 0.24)):
        assert keeps_handoff(initial, {**initial, field: limit})
        weaker = {**initial, field: limit / 2}
        assert not keeps_handoff(initial, weaker)
        assert keeps_handoff(weaker, {**initial, field: limit * 0.75})


@pytest.mark.parametrize("factor", [2, 4])
def test_handoff_release_differentiates_the_aperture_and_both_tips(audit, factor):
    from types import SimpleNamespace

    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from g1_substep_release import (
        DT,
        GRAVITY,
        WINDOW,
        NormalEquations,
        objective,
        summary,
    )
    from g1_substep_trials import LAUNCH_FORMAT

    n = WINDOW * factor
    step = DT / factor
    model = SimpleNamespace(
        actuator_forcerange=np.ones((29, 2)),
        actuator_gainprm=np.ones((29, 3)),
        actuator_biasprm=np.zeros((29, 3)),
    )
    state = np.zeros((n + 1, 84))
    state[:, 38] = 2.58
    state[:, 78] = 4.6
    state[:, 80] = 3.83 + GRAVITY * step * np.arange(n, -1, -1)
    dx = np.zeros((*state.shape, 1))
    dx[:, 78, 0] = 1
    du = np.zeros((n, 29, 1))
    row = np.zeros(1, dtype=LAUNCH_FORMAT)[0]
    row["crossing"] = [2.93, 0.0]
    row["apex_m"] = 3.45
    raw = dict(
        tips_m=np.full((n, 2, 5), -0.00019),
        region_n=np.full((n, 2, 6), 2.1),
        housing_m=np.full((n, 2), 0.002),
        foot_n=np.full((n, 2), 18.0),
        sole_m=np.full((n, 2), -0.0003),
    )
    raw["sole_m"][-3, 0] = -0.000026
    raw["region_n"][8 * factor, 1, 0] = 0.15
    raw["tips_m"][8 * factor, 1, 0] = 0.00012
    dc = {k: np.zeros((*v.shape, 1)) for k, v in raw.items()}
    dc["tips_m"][8 * factor, 1, 0, 0] = 0.00035
    dc["region_n"][8 * factor, 1, 0, 0] = -0.2
    dc["sole_m"][-3, 0, 0] = 0.00095

    def clearance(x, d):
        return np.array([0.0016]), np.zeros((1, d.shape[-1]))

    def run(h):
        contact = SimpleNamespace(**{k: v + h * dc[k][..., 0] for k, v in raw.items()})
        tr = SimpleNamespace(states=state + h * dx[..., 0], steps=np.zeros((n, 113)))
        cost = NormalEquations(1)
        metrics = objective(
            cost,
            model,
            row,
            tr,
            dx,
            du,
            contact,
            SimpleNamespace(**dc),
            factor,
            arm=clearance,
        )
        return cost, summary(np.array([metrics]))

    base, info = run(0)
    assert info["min_transition_n"] == 0.15
    assert info["min_push_n"] == 2.1
    assert info["max_transition_gap_mm"] == pytest.approx(0.12)
    assert info["min_sole_n"] == 18
    assert info["max_sole_gap_mm"] == pytest.approx(-0.026)
    assert info["min_arm_mm"] == 1.6
    h = 1e-6
    diff = (run(h)[0].loss - run(-h)[0].loss) / (2 * h)
    assert 2 * base.gradient[0] == pytest.approx(diff, rel=2e-6)


def test_release_pass_preserves_teacher_and_refreshes_labels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_response import integration_pass

    final = Path("run/selected")
    plan = dict(integration_pass(final, 2, boundary=False, release=True))
    trials = final / "integration/trials"
    release = final.with_name("selected_rates") / "release"
    assert "--record-launch" in plan["substep-trials"]
    assert plan["substep-release"][1:] == [final, trials, release, "--workers", 2]
    assert plan["substep-fit"][-2:] == ["--release", release]
    assert plan["substep-export"][-1] == release.parent / "deploy"
    assert plan["substep-teacher-random"][1] == final / "deploy"
    assert plan["substep-policy-random"][1] == release.parent / "deploy"
    assert (
        "--record-launch"
        not in dict(integration_pass(final, 2, boundary=False))["substep-trials"]
    )


def test_substep_stance_plan_only_after_a_release_fit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_response import integration_pass, pipeline

    direct = dict(pipeline(Path("out"), Path("base"), substep_release=True))
    assert "substep-stance" not in direct
    plan = dict(
        pipeline(
            Path("out"), Path("base"), substep_release=True, foot_load=True, workers=3
        )
    )
    final = plan["export"][-1].parent
    extra = final.with_name(final.name + "_rates")
    assert plan["substep-fit"][3] == extra / "aim"
    assert plan["substep-stance"][1:] == [
        final,
        extra / "aim",
        extra / "train",
        "--workers",
        3,
    ]
    assert plan["substep-export"][4] == extra / "train"
    assert "substep-film" not in plan
    film = dict(
        integration_pass(
            final, 3, boundary=True, release=True, stance=True, videos=True
        )
    )
    dev = extra / "integration/development"
    assert film["substep-film"][-2:] == ["--development", dev]
    assert (
        film["substep-arm-export"][-1] == film["substep-film-arm"][1] == dev / "deploy"
    )
    for variant in ("teacher", "arm", "policy"):
        audit = film["substep-film-" + variant]
        assert audit[2] == dev / variant
        assert audit[-2] != film["substep-policy-boundary"][-2]
    with pytest.raises(ValueError, match="release"):
        list(integration_pass(final, 3, boundary=False, stance=True))


def test_substep_stance_rank_and_unchanged_release(audit):
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    from fit_g1_substep_stance import FACTORS, rank, unchanged
    from g1_contact_check import native_derivative
    from g1_foot_load import FIELDS, summarize

    scores = {s: np.ones((2, 3, len(FIELDS))) for s in FACTORS}
    for table in scores.values():
        table[..., 4:6] = -0.01
        table[..., 12] = 269.75
    changed = {s: x.copy() for s, x in scores.items()}
    changed[4][0, 0, 0] = 0
    changed[4][:, :, 4:6] = -0.2
    assert rank({s: summarize(a) for s, a in scores.items()}) < rank(
        {s: summarize(a) for s, a in changed.items()}
    )
    assert summarize(scores[4])["last_hand_tick"] == 269.75
    unchanged(scores, changed)
    changed[4][1, 2, 12] += 0.25
    with pytest.raises(AssertionError):
        unchanged(scores, changed)
    result = native_derivative(lambda h: (3 * h, [1]), [1], scale=500)
    assert result["native"] == pytest.approx(3.0)
    assert result["trials"][0]["step"] == pytest.approx(5e-4)
    with pytest.raises(ValueError, match="scale"):
        native_derivative(None, None, scale=-1)


def test_training_movie_selects_only_trained_pulses_and_matched_onsets(audit):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    pytest.importorskip("PIL")
    from types import SimpleNamespace

    from g1_substep_trials import CYCLE
    from record_g1_substep_training import peak_sample
    from render_g1_substep_training import RIM_HEIGHT, timeline

    examples = np.zeros((4, 3), dtype=[("demand", "f8", (29,))])
    examples["demand"][1, 1, 22] = 1.07
    examples["demand"][1, 2, 25] = 1.09
    examples["demand"][2, 2, 23] = 1.13
    report = {
        "teacher": {"training_profiles": 2},
        "selected": [{"profile": 1, "slots": [0, 1], "factor": CYCLE[1]}],
        "history": [{"max_demand": 1.07}],
    }
    assert peak_sample(examples, report) == (1, 1)
    report["selected"][0]["profile"] = 2
    with pytest.raises(ValueError, match="training profile"):
        peak_sample(examples, report)

    def at(tick):
        poses = np.zeros((3801, 43))
        poses[2000 : tick + 1, 38] = RIM_HEIGHT + 0.1
        effort = np.zeros(3800)
        effort[111] = 1.07
        return SimpleNamespace(effort=effort, poses=poses)

    for kind, focus in (("apg", [111]), ("swish", [2631, 2978])):
        clip = SimpleNamespace(
            kind=kind,
            ms=0.5,
            start_ms=460 if kind == "apg" else 0,
            motions=[at(2978), at(2631), at(2631)],
        )
        (first, frames), (second, _) = list(timeline([clip]))
        assert first["end"] == second["first"] == sum(f[2] for f in frames)
        assert first["focus_ms"] == clip.start_ms + focus[0] * 0.5
        assert [i for i, _, n, s in frames if not s and n > 1 and i != 3799] == focus
        assert all(0 <= f[0] < 3800 for f in frames)
        assert np.all(np.diff([f[0] for f in frames]) >= 0)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_release_corners_keep_native_peak_and_first_weak_sample(
    audit, monkeypatch, factor
):
    from types import SimpleNamespace

    import g1_substep_corners as corners

    from embodiedforge.basketball.scene import GRAVITY

    steps = 84 * factor
    n = 2
    t = (231 - audit.grip.START) * factor
    late = (264 - audit.grip.START) * factor + factor - 1
    rows = np.zeros(n, dtype=corners.LAUNCH_FORMAT)
    rows["lag"][:] = [0, 10]
    rows["state"][:, 0] = (audit.grip.START + rows["lag"]) * audit.DT
    rows["target"][:] = [2.6, 0.0]
    cmd = np.zeros((n, 84, 29))
    cmd[1, 29, 27] = 1.04
    gains = np.ones((29, 3))
    model = SimpleNamespace(
        opt=SimpleNamespace(timestep=audit.DT / factor),
        actuator_gainprm=gains,
        actuator_biasprm=np.zeros_like(gains),
        actuator_forcerange=gains,
        nu=29,
    )
    path = np.zeros((n, steps, 85))
    path[:, -1, 39] = 3.19
    path[:, -3:, -6] = 2.1
    path[:, -3:, -4] = 1.5 + np.arange(2, -1, -1) * GRAVITY * audit.DT / factor
    tip_count = len(audit.PATCHES) + len(audit.HOUSING)
    start = len(audit.SOLES) * 6
    y = np.zeros((n, steps, start + tip_count * 6))
    y[:, :, : start // 2 : 3] = 4.0
    hand = y[..., start:].reshape(n, steps, 2, tip_count, 3)
    hand[:, :, 1, :2, 0] = 2.3
    hand[1, t + 1, 1, 0, 0] = 0.04
    hand[0, late, 1, 1, 0] = 38.4
    hand[0, 0, 0, 3, 0] = 0.5
    hand[0, t, 0, 3, 0] = 0.05
    hand[0, t, 1, -1, 0] = 4.0
    monkeypatch.setattr(corners.mj, "MjData", lambda m: None)

    def advance(m, data, initial, control):
        np.testing.assert_array_equal(control, cmd.repeat(factor, axis=1))
        np.testing.assert_array_equal(initial, rows["state"])
        return path, y

    monkeypatch.setattr(corners.rollout, "rollout", advance)
    result, scores = corners.measure(model, rows, cmd, factor)
    assert not np.any(rows["crossing"])
    assert result["demand"][1, 27] == 1.04
    assert scores["peak_digit_n"][0] == 38.4
    assert scores["peak_tick"][0] == audit.grip.START + late / factor
    assert scores["min_pair_tick"][1] == 231 + 1 / factor
    assert list(scores["dual_ms"]) == [58, 58 - 2 / factor]
    assert scores["demand_tick"][1] == 249
    assert scores["min_sole_n"][0] == 16.0
    report = corners.summarize(scores[None])
    for key in ("weak", "guide_recontacts", "saturated", "over_35n", "guard"):
        assert report[key] == 1
    assert report["extrema"]["min_pair_n"]["slot"] == 1
    assert report["extrema"]["peak_digit_n"]["slot"] == 0


def test_release_corners_keep_full_check_out_of_training(audit, tmp_path):
    from types import SimpleNamespace

    import g1_substep_corners as corners

    actor = SimpleNamespace(
        manifest=dict(policy_sha256="a", checkpoint_sha256="b", court_sha256="c")
    )
    for factor, full in ((4, True), (2, False)):
        corners.write_json(tmp_path / "run.json", corners.lineage(actor, factor, full))
        with pytest.raises(ValueError, match="training corners"):
            corners.load(actor, tmp_path)


def test_near_reach_checks_constraints_before_scoring_the_average(audit):
    pytest.importorskip("torch")
    from fit_g1_near_reach import FIELDS, choose, report

    samples = np.zeros((3, 3), dtype=FIELDS)
    samples["min_pair_n"] = 1
    samples["min_sole_n"] = 2
    samples["error_mm"] = [50, 15, 10]
    samples["swept_mm"] = 1
    samples["swept_mm"][1, 0] = -1
    margins = [0.02, 0.01, 0.01]
    assert choose(samples, margins) == 2
    assert choose(samples, [0.02, 0.01, 0]) == 1
    assert report(samples[:0, 0], samples[:0, 0]) == {"count": 0}
    for key, value in (
        ("min_pair_n", 0.099),
        ("min_sole_n", 0),
        ("guard_n", 0.01),
        ("guide_recontacts", 1),
        ("max_speed", 1),
        ("max_demand", 1),
        ("swept_mm", 0),
        ("error_mm", 54),
    ):
        bad = samples.copy()
        bad[key][0, 2] = value
        assert choose(bad, margins) == 1
    # One additional collision wins no credit for a better mean.
    samples["swept_mm"][1, 2] = -1
    assert choose(samples, margins) == 1
    samples["error_mm"] = 50
    with pytest.raises(ValueError, match="No near"):
        choose(samples, margins)
    samples["max_demand"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        choose(samples, margins)


def test_near_reach_preserves_pair_members_and_supplement_split(audit):
    torch = pytest.importorskip("torch")
    from fit_g1_near_reach import examples
    from g1_ball_trials import TRIAL

    class Dummy:
        def corrected_aim(self, x):
            return x[:, :2] + x[:, 2:4]

        def applied_aim(self, aim):
            return torch.stack((aim[:, 0].clamp_min(1.75), aim[:, 1]), dim=-1)

    p = np.zeros((2, 3), dtype=TRIAL)
    p["target"] = [2, 0]
    p["shift"][:, :, 0] = 1.5
    p["angles"][0, 1, 0] = -0.3
    p["nominal_angles"][1, 2, 0] = -0.4
    p["state"][:] = 10
    p["nominal_state"][:] = 20
    data = list(examples(Dummy(), p, 1, p[:1]))
    assert [k["group"] for k, _ in data] == ["varied", "supplement", "nominal"]
    assert [k["training"] for k, _ in data] == [True, True, False]
    assert [k["slot"] for k, _ in data] == [1, 1, 2]
    assert [r["shift"][0] for _, r in data] == [1.5, 1.5, 0]
    assert [r["state"][0] for _, r in data] == [10, 10, 20]
    assert data[-1][0]["profile"] == 1


def test_near_reach_forecasts_use_the_actual_ball_radius(audit):
    pytest.importorskip("torch")
    from fit_g1_near_reach import free_gap
    from g1_substep_trials import LAUNCH_FORMAT

    from embodiedforge.basketball.scene import RIM_HEIGHT

    row = np.zeros((), dtype=LAUNCH_FORMAT)
    row["apex_m"] = RIM_HEIGHT + 0.45
    row["target"] = row["crossing"] = [2, -0.047]
    row["horizontal_velocity"] = [2.4, 0]
    gap = free_gap(row)
    assert gap > 0
    row["shift"][0] = 1.5
    assert free_gap(row) == pytest.approx(gap - 1.5)
    row["crossing"] = [2.16, -0.047]
    assert free_gap(row) < 0


def test_near_pass_pairs_the_real_court_and_preserves_base(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_response import pipeline

    base, prior = Path("training"), Path("prior")
    options = dict(
        foot_load=True, balanced_release=True, videos=True, workers=2, boundary=True
    )
    normal = list(pipeline(base, prior, **options))
    stages = list(
        pipeline(base, prior, near_reach=True, substep_corners=True, **options)
    )
    assert stages[: len(normal)] == normal
    plan = dict(stages)
    teacher = plan["export"][-1].parent
    near = teacher / "near"
    assert plan["near-fit"][1:5] == [
        teacher,
        base / "cap_observed",
        base / "supplement",
        near / "train",
    ]
    assert plan["near-export"][2] == teacher / "deploy/court.xml"
    assert plan["near-film"][1:] == [
        teacher,
        near,
        near / "comparison",
        "--from-edges",
    ]
    assert list(plan).index("near-edges") < list(plan).index("near-film")
    assert (
        "--from-edges"
        not in dict(pipeline(base, prior, near_reach=True, videos=True))["near-film"]
    )
    assert plan["near-edges"][1:4] == [
        teacher / "deploy",
        near / "deploy",
        near / "edges",
    ]
    assert plan["near-boundary-phases"][1:3] == [near / "deploy", near / "boundary"]
    for factor in (1, 2, 4):
        assert plan[f"corners-{factor}"][1:5] == [
            teacher / "deploy",
            teacher / f"integration/corners-{factor}",
            "--factor",
            factor,
        ]
    one = dict(pipeline(base, prior, near_reach=True))
    assert "--specialize" in one["inverse"]
    assert "near-film" not in one and "near-edges" not in one
    assert one["near-fit"][2] == base / "observed"


def test_near_stress_draws_stay_within_declared_envelope(audit):
    from evaluate_g1_drive_transfer import cases

    kwargs = dict(response="near-fast", radius_jitter_mm=1.5, rubber_jitter=0.04)
    draws = list(cases(14567, 128, **kwargs))
    assert draws == list(cases(14567, 128, **kwargs))
    assert draws[:2] == list(cases(14567, 2, **kwargs))
    assert {s["delay"] for s in draws} == {0, 4, 7, 10}
    assert {np.sign(s["spot"]["aim_error"]) for s in draws} == {-1, 1}
    for s in draws:
        assert 2 <= s["spot"]["distance"] <= 2.02
        assert 0.12138 <= s["radius"] <= 0.1215
        assert 0.628 <= s["mass"] <= 0.630
        assert 0.75 <= s["friction"] <= 0.76
        assert 1.0288 <= s["dynamics"]["kp_scale"] <= 1.03
        assert 0.97 <= s["dynamics"]["kv_scale"] <= 0.9712
        assert np.all(abs(np.array(s["offset"])) <= [0.003, 0.002, 0.002])
        assert all(0.96 <= z <= 1.04 for z in s["rubber"].values())
    clean = next(cases(14567, 1, response="near-fast"))
    assert "radius" not in clean and "rubber" not in clean
    assert clean == {k: v for k, v in draws[0].items() if k not in ("rubber", "radius")}


@pytest.mark.parametrize("substeps", [1, 2, 4])
def test_rise_uses_each_loaded_finger_and_palm_on_the_motor_clock(audit, substeps):
    from embodiedforge.basketball.finger_loads import RISE, rise_loads, rise_signals

    lag, s = 10, substeps
    regions = np.full((s * audit.STEPS, 2, len(audit.REGIONS)), np.nan)
    start = (RISE.start + lag) * s
    window = regions[start : (RISE.stop + lag) * s]
    window[:] = 0
    window[:, 0, audit.REGIONS.index("index")] = 6
    window[:, 1, audit.REGIONS.index("middle")] = 0.1
    # A 4 ms ring-only load, a palm assist, then one more native sample.
    ring = audit.REGIONS.index("ring")
    window[: 2 * s + 2, 1, ring] = 12
    window[2 * s, 1, audit.REGIONS.index("palm")] = 0.02
    # Another 2 ms has two supporting digits. A thumb counts as a finger.
    window[-s:, 1, [ring, audit.REGIONS.index("thumb")]] = 3.0
    row = rise_loads(regions, lag, substeps=s)
    assert row["right_ring_only_ms"] == 4 + 2 / s
    assert row["right_single_ms"] == row["both_single_ms"] == 4 + 2 / s
    assert row["right_longest_single_ms"] == 4
    assert row["right_single_impulse_mns"] == 12 * (4 + 2 / s)
    assert row["right_pair_ms"] == 2
    assert row["right_unloaded_ms"] == 160 - 4 - 4 / s - 2
    assert row["left_single_ms"] == 160
    assert row["peak_single_n"] == 12
    assert row["min_hand_n"] == 0.1
    batch = rise_signals(np.stack([window, window[::-1]]), substeps=s)
    assert set(batch) == set(row)
    for key, values in batch.items():
        np.testing.assert_array_equal(values, [row[key]] * 2)
    regions[:start] = regions[start + len(window) :] = 0
    result = audit.contact_metrics(regions, regions[..., :3], lag, s)
    assert result["rise"] == row


def test_rise_rejects_bad_loads_and_partial_clocks(audit):
    from embodiedforge.basketball.finger_loads import RISE, rise_loads

    loads = np.zeros((RISE.stop, 2, len(audit.REGIONS)))
    for lag, substeps in ((-1, 1), (1, 1), (True, 1), (0.1, 1), (0, 3), (0, 0)):
        with pytest.raises(ValueError):
            rise_loads(loads, lag, substeps=substeps)
    with pytest.raises(ValueError, match="Incomplete rise"):
        audit.summarize([dict(rise={}), {}])
    for bad in (-0.1, np.nan, np.inf):
        loads[-1, 0, 0] = bad
        with pytest.raises(ValueError):
            rise_loads(loads)


def test_rise_only_changes_a_previously_queued_tail(audit):
    from g1_lift_readout import SUPPORT_MODES
    from g1_rise import WINDOW, check_waves, grip, replay

    ctrl = np.zeros((SUPPORT_MODES, WINDOW.steps, 17))
    before = dict(
        support_center=np.zeros(WINDOW.width),
        support_waves=ctrl,
        waves=np.zeros((1, 2, 17)),
    )
    cut = grip.LIFT.readout - WINDOW.start
    candidate = ctrl.copy()
    candidate[1, cut, 0] = 0.01
    after = dict(before, support_waves=candidate)
    check_waves(before, after)
    with pytest.raises(ValueError, match="before the rise"):
        check_waves(before, dict(after, waves=before["waves"] + 0.1))
    for tick, value in [(cut - 1, 1e-12), (cut, np.nan), (-1, 1e-12)]:
        altered = candidate.copy()
        altered[1, tick, 6] = value
        with pytest.raises(ValueError):
            check_waves(before, dict(after, support_waves=altered))
    for bad in [0, True, 2.0, 3]:
        with pytest.raises(ValueError, match="integration"):
            replay(None, None, [before, after], substeps=bad)


def test_rise_film_repeats_native_instants_and_has_exact_chapters(audit):
    pytest.importorskip("trimesh")
    pytest.importorskip("PIL")
    from render_g1_rise import FPS, TICKS, schedule
    from review_g1_shot import chapters

    rows = []
    frame = 0
    for index, focus in [(8322, 44), (7640, 41)]:
        table = list(schedule(focus, sections=index == 8322))
        motions = [k for mode, k, hold in table if mode == "hands" and hold != 32]
        assert motions == list(range(TICKS))
        for kind, _k, hold in table:
            if hold > 1:
                rows.append(dict(pad_index=index, frame=frame, hold=hold, kind=kind))
            frame += hold
    assert frame == 597
    marks = chapters(dict(fps=FPS, chapters=rows), "rise/comparison")
    assert [m[0] for m in marks] == [1.38, 2.9, 9.16]
    assert "08322" in marks[1][1] and "07640" in marks[2][1]
    with pytest.raises(ValueError):
        list(schedule(TICKS))


def test_entry_derivatives_cover_front_and_back_of_the_aperture(audit):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from g1_entry_loss import aperture
    from g1_pressure_loss import FRONT, centered_clearance

    from embodiedforge.basketball.scene import (
        BALL_RADIUS,
        GRAVITY,
        RIM_HEIGHT,
        TUBE_RADIUS,
    )

    x = np.array([0.009, -0.012, 2.37, -0.36, RIM_HEIGHT + 0.218])

    def evaluate(inputs):
        return aperture(inputs[:2], inputs[2:4], inputs[4])

    gap, gx, gh, gv = evaluate(x)
    jac = np.column_stack([gx, gv, gh])
    h = 1e-6
    for k, step in enumerate(np.eye(len(x)) * h):
        numeric = (evaluate(x + step)[0] - evaluate(x - step)[0]) / (2 * h)
        np.testing.assert_allclose(numeric, jac[:, k], atol=1e-9, rtol=1e-7)
    # Dense numerical check on both sides of the descending crossing.
    fall = np.sqrt(2 * GRAVITY * (x[-1] - RIM_HEIGHT))
    for k, sign in enumerate((-1, 1)):
        t = sign * np.linspace(0, 0.12, 12001)
        horizontal = np.linalg.norm(x[:2] + t[:, None] * x[2:4], axis=-1)
        dz = -t * (fall + 0.5 * GRAVITY * t)
        expected = np.hypot(horizontal - FRONT, dz).min() - TUBE_RADIUS - BALL_RADIUS
        assert gap[k] == pytest.approx(expected, abs=1e-8)
    x[:2] = 0
    assert evaluate(x)[0][0] == pytest.approx(centered_clearance(x[4], x[2:4])[0])


def test_entry_sampling_keeps_pairs_groups_and_the_validation_split(audit):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    from fit_g1_near_reach import FIELDS
    from g1_ball_trials import TRIAL
    from g1_entry_cases import examples, groups, select
    from g1_substep_corners import METRICS

    class Dummy:
        def entry_margin(self, x):
            return x[:, 2:3]

    pairs = np.zeros((3, 53), dtype=TRIAL)
    for k in ("angles", "nominal_angles"):
        pairs[k][..., 0] = 8.0
    pairs["shift"][:, :, 0] = 1.5
    pairs["angles"][0, :, 0] = 7.9
    pairs["nominal_angles"][1, 5, 0] = -2.0
    pairs["nominal_angles"][2, 9, 0] = 0.0
    pairs["state"][:] = 10
    pairs["nominal_state"][:] = 20
    keys, rows = examples(Dummy(), pairs, 2, pairs[:1])
    assert len(keys) == 108
    assert sum(k["training"] for k in keys) == 107
    assert [keys[i]["group"] for i in [0, 53, 54, 107]] == [
        "varied",
        "nominal",
        "supplement",
        "nominal",
    ]
    assert keys[-1]["slot"] == 9 and keys[-1]["profile"] == 2
    assert list(rows["state"][[0, 53, 54, -1], 0]) == [10, 20, 10, 20]
    assert list(rows["shift"][[0, 53, 54, -1], 0]) == [1.5, 0, 1.5, 0]
    batches = list(groups(rows))
    assert max(map(len, batches)) <= 48
    assert sorted(np.concatenate(batches)) == list(range(len(rows)))
    for batch in batches:
        for field in ("dynamic", "shift"):
            assert (rows[field][batch] == rows[field][batch[0]]).all()
    scores = np.zeros(107, dtype=FIELDS)
    assert set(METRICS.names).issubset(scores.dtype.names)
    scores["swept_mm"][16] = -8
    current = scores.copy()
    current["error_mm"][31] = 2
    mm = np.array([k["prediction_mm"] for k in keys[:-1]])
    assert select(mm, scores, 24)[0] == 16
    assert select(mm, scores, 24, proposal=current)[0] == 31
    with pytest.raises(ValueError, match="count"):
        select(mm, scores, len(keys))
    pairs["angles"][0, 0, 0] = np.nan
    with pytest.raises(ArithmeticError, match="clearance"):
        examples(Dummy(), pairs, 2, pairs[:1])


def test_entry_selection_rejects_missing_foot_support_or_finger_pressure(audit):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    from fit_g1_entry import rank

    original = dict(mean_error_mm=10.6, min_swept_mm=-7.3)
    safe = dict(
        mean_error_mm=9.8,
        min_swept_mm=4.3,
        new_touches=0,
        max_demand=0.91,
        max_speed=0.88,
        min_pair_n=2.9,
        min_sole_n=14.1,
        max_guard_n=0,
        recontacts=0,
        predicted_touches=0,
        worse_by_3mm=4,
    )
    bounds = dict(min_margin_rad=0.017)
    assert rank(safe, original, bounds) is not None
    for key, value in dict(
        min_sole_n=0,
        min_pair_n=0.1,
        max_guard_n=0.1,
        recontacts=1,
        max_demand=1,
        max_speed=1,
        new_touches=1,
        mean_error_mm=11.1,
        min_swept_mm=-7.3,
    ).items():
        assert rank({**safe, key: value}, original, bounds) is None
    assert rank(safe, original, dict(min_margin_rad=-1e-4)) is None


@pytest.mark.parametrize("traction,n", [(False, 128), (True, 176)])
def test_entry_pass_reuses_near_lifts_and_audits_deployed_outputs(
    monkeypatch, traction, n
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_response import pipeline

    base, prior = Path("working"), Path("prior")
    opts = dict(
        balanced_release=True,
        pad_traction=traction,
        foot_load=True,
        physics="mjbatch",
        videos=True,
        workers=3,
        boundary=True,
    )
    near = list(pipeline(base, prior, near_reach=True, **opts))
    phases = list(pipeline(base, prior, shallow_entry=True, **opts))
    assert near[-1][0] == "release-review"
    assert phases[: len(near) - 1] == near[:-1]
    assert phases[-1] == near[-1]
    assert len(phases) == len(dict(phases))
    plan = dict(phases)
    previous = plan["near-export"][-1].parent
    target = previous / "entry"
    assert plan["entry-fit"][1:] == [
        previous,
        *plan["near-fit"][2:4],
        target / "train",
        "--workers",
        3,
        "--shots",
        n,
        "--refine",
        n + 32,
    ]
    assert plan["entry-export"][2] == previous / "deploy/court.xml"
    assert plan["entry-pickup"][1] == target / "deploy"
    assert plan["entry-audit"][6:] == ["mjbatch", "--threads", 3]
    for name in ("mixed", "boundary", "stress", "edges"):
        assert plan["entry-" + name][1:4] == [
            previous / "deploy",
            target / "deploy",
            target / name,
        ]
        assert plan["entry-" + name][4:] == plan["near-" + name][4:]
    assert "near-fast" in plan["entry-stress"]
    assert "shallow" in plan["entry-shallow"]
    assert plan["entry-shallow-phases"][-1] == "--patch-rays"
    assert plan["entry-boundary-phases"][-1] == "--patch-rays"
    assert plan["entry-clean"] == [
        "render_g1_training.py",
        target,
        target / "train",
        target / "clean",
        "--paired-hands",
    ]
    assert plan["entry-balance"] == [
        "audit_g1_ball_balance.py",
        target,
        target / "balance",
    ]
    assert plan["entry-forces"] == ["render_g1_balance.py", target, target / "forces"]
    assert plan["entry-contact"] == ["review_g1_handoff.py", previous.parent]
    assert plan["entry-points"] == [
        "audit_g1_contact_mesh.py",
        target / "arena",
        target / "points",
    ]
    assert plan["entry-distal"] == [
        "audit_g1_distal_surfaces.py",
        target,
        target / "distal",
    ]
    assert plan["entry-shapes"] == [
        "render_g1_contact_shapes.py",
        target,
        target / "shapes",
        "--spot",
        5,
        "--transfer",
    ]
    assert plan["entry-film"][1:] == [previous, target, target / "comparison"]
    assert plan["entry-challenge-film"][1:] == [
        previous,
        target,
        target / "challenge",
        "--challenge",
    ]
    assert phases[-2][0] == "entry-challenge-film"
    bare = dict(pipeline(base, prior, shallow_entry=True))
    assert "near-fit" in bare and "entry-fit" in bare
    assert "entry-film" not in bare and "entry-edges" not in bare
    assert "entry-clean" not in bare
    assert (
        not {"entry-contact", "entry-points", "entry-distal", "entry-shapes"}
        & bare.keys()
    )
    assert "entry-balance" not in bare and "entry-forces" not in bare


def test_shallow_heavy_ball_draws_keep_poses_identical_across_tolerances(audit):
    from evaluate_g1_drive_transfer import cases

    args = dict(response="shallow", radius_jitter_mm=1.5, rubber_jitter=0.04)
    draws = list(cases(18361, 128, **args))
    assert draws[:8] == list(cases(18361, 8, **args))
    clean = list(cases(18361, 128, response="shallow"))
    assert {x["delay"] for x in draws} == {0, 4, 7, 10}
    assert {np.sign(x["spot"]["aim_error"]) for x in draws} == {-1, 1}
    for i, x in enumerate(draws):
        assert {k: v for k, v in x.items() if k not in ("radius", "rubber")} == clean[i]
        low, high = (2.52, 2.82) if i % 2 else (2, 2.04)
        assert low <= x["spot"]["distance"] <= high
        assert 0.6285 <= x["mass"] <= 0.630 and 0.75 <= x["friction"] <= 0.76
        assert 0.97 <= x["dynamics"]["kp_scale"] <= 0.97075
        assert 1.02925 <= x["dynamics"]["kv_scale"] <= 1.03
        assert 0.12138 <= x["radius"] <= 0.1215
        assert np.all(abs(np.array(x["offset"])) <= [0.003, 0.002, 0.002])
        assert all(0.96 <= v <= 1.04 for v in x["rubber"].values())


def test_entry_challenge_ranks_both_distances_even_when_the_fit_regresses(audit):
    from g1_entry_challenge import summarize

    def trial(distance, previous, current):
        row = {"trial": {"spot": {"distance": distance}}, "digits": {}, "handoff": {}}
        for key, margin in (("previous", previous), ("current", current)):
            row[key] = dict(
                made=True,
                motion_valid=current != -3,
                swish=margin > 0,
                rim_contact=margin < 0,
                clearance_lower_mm=margin,
            )
            row["digits"][key] = dict(min_weaker_finger_n=4.0)
            row["handoff"][key] = dict(guide_recontacts=0)
        return row

    rows = [
        trial(2.00, 3, 1),
        trial(2.65, -4, 1),
        trial(2.03, -5, 8),
        trial(2.74, 5, -3),
    ]
    groups, indices = summarize(rows)
    assert indices == [2, 3]
    assert groups[0]["previous"]["touches"] == 1
    assert groups[0]["current"]["valid_swishes"] == 2
    assert groups[1]["current"]["touches"] == 1
    assert groups[1]["current"]["made"] == 2
    assert groups[1]["previous"]["valid_swishes"] == 0
    with pytest.raises(ValueError, match="distances"):
        summarize(rows[::2])


def test_entry_pass_rim_view_stays_in_front_of_board_on_both_wings(audit):
    pytest.importorskip("PIL")
    pytest.importorskip("torch")
    from render_g1_near_reach import rim_camera
    from render_g1_response import camera

    from embodiedforge.basketball.motion import Spot

    for angle in (-62.0, -58.915522, -18.0, 0.0, 16.0, 60.0, 62.0):
        spot = Spot("wing", 2.8, angle)
        azimuth, *_ = rim_camera(spot)
        wide = camera(None, spot, 0, "wide")
        assert -90 < azimuth < 90
        assert abs(azimuth - angle) == pytest.approx(78)
        assert abs(azimuth - wide[0]) == pytest.approx(4)


def test_near_example_uses_original_risk_and_includes_failed_updates(audit):
    from g1_entry_challenge import near_example

    def case(name, distance, before, after, changed=True):
        return dict(
            trial=dict(spot=dict(name=name, distance=distance)),
            previous=dict(free_radial_cm=2.5, clearance_lower_mm=before),
            current=dict(
                free_radial_cm=2.5 + float(changed),
                clearance_lower_mm=after,
            ),
        )

    control = case("pad-00001", 2, -3, -3, False)
    good = case("pad-00002", 2, 7, 30)
    poor = case("pad-00003", 2, 4, -5)
    far = case("pad-00004", 3, -10, 35)
    stats, shot = near_example(iter([control, good, poor, far]))
    assert shot == poor
    assert stats == dict(count=3, changed=2, lower_after=1)
    assert near_example([control, far]) == (
        dict(count=1, changed=0, lower_after=0),
        control,
    )
    with pytest.raises(ValueError, match="Missing near"):
        near_example([far])
    with pytest.raises(ValueError, match="Nonfinite"):
        near_example([case("pad-00005", 2, 1, np.nan)])


def test_final_wrist_reserve_is_yaw_only_after_release(audit):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    import fit_g1_substep_wrist as wrist

    original = np.zeros((wrist.WINDOW, 7))
    original[10, 0] = 0.005
    before = original.copy()
    delta = np.linspace(-0.02, 0.02, wrist.COUNT)
    actor = SimpleNamespace(
        ball_response=SimpleNamespace(
            substep_wave=torch.zeros_like(torch.from_numpy(original))
        )
    )
    wrist.install(actor, original, delta)
    expected = original.copy()
    assert wrist.OFFSET == 50 and wrist.COUNT == 17 and wrist.FIRST == 270
    expected[50:67, -1] += delta
    np.testing.assert_array_equal(actor.ball_response.substep_wave.numpy(), expected)
    np.testing.assert_array_equal(original, before)
    for bad in (delta[:-1], delta * 2, np.full_like(delta, np.nan)):
        with pytest.raises(ValueError, match="wrist"):
            wrist.install(actor, original, bad)
        np.testing.assert_array_equal(
            actor.ball_response.substep_wave.numpy(), expected
        )


def test_substep_wrist_comparison_rejects_changed_release_or_drive(audit):
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    import fit_g1_substep_wrist as wrist

    scores = np.zeros((2, 5, 13))
    original = dict(
        trajectory_sha256="old",
        wrist_peak=0.97,
        max_demand=0.99,
        saturated=0,
        early_unloaded=0,
        unloaded=1,
        max_speed=0.88,
    )
    last = (scores, None, original)
    improved = dict(original, wrist_peak=0.92, unloaded=0)
    wrist.unchanged(last, (scores.copy(), None, improved))
    for field, new in dict(
        trajectory_sha256="changed",
        wrist_peak=0.98,
        max_demand=0.991,
        saturated=1,
        early_unloaded=1,
        unloaded=2,
        max_speed=1.0,
    ).items():
        with pytest.raises(ArithmeticError):
            wrist.unchanged(last, (scores, None, dict(improved, **{field: new})))
    altered = scores.copy()
    altered[1, 4, 12] = 1
    with pytest.raises(AssertionError):
        wrist.unchanged(last, (altered, None, improved))


def test_arm_substep_wrist_uses_the_original_release_and_new_stance(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_arm_handoff import pipeline
    from train_g1_response import integration_pass

    previous, output, data = map(Path, ("previous", "out", "samples"))
    with pytest.raises(ValueError, match="substeps"):
        list(pipeline(previous, output, data, wrist_reserve=True))
    with pytest.raises(ValueError, match="stance"):
        list(
            integration_pass(
                output, 1, boundary=False, release=True, wrist_reserve=True
            )
        )
    steps = dict(
        pipeline(
            previous,
            output,
            data,
            workers=3,
            videos=True,
            substeps=True,
            wrist_reserve=True,
        )
    )
    parent = output / "entry_rates"
    refined = parent / "followthrough"
    assert steps["substep-wrist"] == [
        "fit_g1_substep_wrist.py",
        output / "entry",
        parent / "aim",
        refined / "aim",
        "--workers",
        3,
    ]
    assert steps["substep-stance"][2:4] == [refined / "aim", refined / "train"]
    assert steps["substep-film"][3:7] == [
        parent / "release",
        refined / "aim",
        refined,
        refined / "integration/training",
    ]
    assert steps["substep-trials"][3] == data / "integration"


@pytest.mark.parametrize("side,sign", [("left", -1), ("right", 1)])
def test_palm_pad_mirrors_and_keeps_original_collision(audit, side, sign):
    import xml.etree.ElementTree as ET

    import audit_g1_palm_pad as pad

    root = ET.fromstring(f"""<mujoco><worldbody><body>
      <geom name="{side}_palm_contact" type="capsule" size=".0035"
       fromto=".05 0 0 .103 0 0" friction=".9 .001 .0001"/>
    </body></worldbody></mujoco>""")
    before = audit.mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    geom = pad.attach(root, side, 22)
    after = audit.mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert after.ngeom == before.ngeom + 1
    np.testing.assert_array_equal(before.body_mass, after.body_mass)
    np.testing.assert_array_equal(before.body_inertia, after.body_inertia)
    np.testing.assert_array_equal(before.geom_pos[0], after.geom_pos[0])
    np.testing.assert_allclose(after.geom_pos[1], [0.0885, sign * 0.0085, 0.004])
    np.testing.assert_allclose(after.geom_solref[1], [0.022, 1])
    assert geom.get("mass") == "0"
    with pytest.raises(ValueError, match="unmodified"):
        pad.attach(root, side, 32)


def test_palm_pad_pairing_schedule(audit):
    import audit_g1_palm_pad as pad

    rows = list(pad.cases(0, 0))
    assert len(rows) == 2 * len(audit.SPOTS)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a[:2] == b[:2]
        assert (a[2], b[2]) == (2, 4)
    assert [f for _, _, f in pad.cases(3, 123)] == [2, 4, 2]
    with pytest.raises(ValueError):
        list(pad.cases(-1, 0))


def test_palm_trim_is_mirrored_bounded_and_time_limited(audit):
    from audit_g1_palm_pad import CENTERS, JOINTS, TrimController, trim_wave

    from embodiedforge.basketball.shot_styles import mirror_joints

    weights = np.linspace(-4, 4, 18).reshape(3, 6)
    wave = trim_wave(weights, left=False)
    assert not wave[:116].any() and not wave[:, :22].any()
    assert not wave[:, 26].any() and abs(wave).max() <= 0.004
    np.testing.assert_allclose(wave[list(CENTERS)][:, JOINTS], weights * 0.001)
    np.testing.assert_array_equal(trim_wave(weights, left=True), mirror_joints(wave))

    class Fixed:
        finished = True

        def step(self, tick, ball, joints):
            return np.zeros(29)

    ctrl = TrimController(Fixed(), wave, (-np.ones(29), np.ones(29)))
    assert ctrl.finished
    assert not ctrl.step(254).any()
    np.testing.assert_array_equal(ctrl.step(147), wave[147])
    ctrl.limits = (-np.zeros(29), np.zeros(29))
    with pytest.raises(ValueError, match="joint limits"):
        ctrl.step(147)
    for bad in [np.ones((6, 3)), weights * 2, weights * np.nan]:
        with pytest.raises(ValueError, match="bounded"):
            trim_wave(bad, left=False)


def test_palm_trim_fit_and_binding(audit, tmp_path):
    from audit_g1_palm_pad import load_trim
    from fit_g1_palm_trim import conditions, export

    assert len(list(conditions())) == 18
    manifest = tmp_path / "manifest.json"
    manifest.write_text("model")
    path = tmp_path / "fit.npz"
    rows = np.zeros((18, 37, 11))
    rows[:, 0, 0] = 5
    rows[:, 1, 0] = 5.45
    rows[:, 19, 0] = 4.55
    export(rows, tmp_path, path)
    weights = load_trim(path, tmp_path)
    assert weights[0, 0] < 0 and np.count_nonzero(weights) == 1
    manifest.write_text("other")
    with pytest.raises(ValueError, match="different"):
        load_trim(path, tmp_path)
    rows[1, 2, 3] = np.inf
    with pytest.raises(ValueError, match="finite"):
        export(rows, tmp_path, path)


def test_finger_wave_is_independent_and_bounded(audit):
    from audit_g1_digits import commands

    weights = np.zeros((2, 14))
    weights[:, 0] = [2, 1]
    for distance, peak in [(2, 0.001), (3.2, 0.003)]:
        targets = commands(weights, distance)
        assert targets.shape == (audit.STEPS, 2)
        assert targets[35, 0] == pytest.approx(peak)
        assert not targets[:, 1].any()
        assert not targets[69:].any()
    for invalid in (np.full((2, 14), np.nan), np.ones((2, 14)) * 25, weights.T):
        with pytest.raises(ValueError):
            commands(invalid, 2.6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_finger_split_preserves_neutral_wrist(audit, side):
    import xml.etree.ElementTree as ET

    import mujoco as mj
    from audit_g1_digits import articulate, contact_name

    xml = ET.fromstring(f"""<mujoco><compiler angle="radian"/>
    <worldbody><body name="{side}_wrist_yaw_link"><joint/>
    <inertial mass=".254" pos=".07 0 0" quat="1 0 0 0" diaginertia=".00064 .00056 .00032"/>
    </body></worldbody><actuator/></mujoco>""")
    for digit, z in [("index", 0.03), ("middle", 0.007)]:
        for suffix, x in [("_mid", 0.14), ("_end", 0.15), ("", 0.16)]:
            ET.SubElement(
                xml.find(".//body"),
                "geom",
                name=contact_name(side, digit + suffix),
                type="capsule",
                size=".003",
                fromto=f"{x} 0 {z} {x} .01 {z}",
            )

    def neutral():
        m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        mj.mj_crb(m, d)
        return m, d

    original, before = neutral()
    articulate(xml, side)
    m, d = neutral()
    assert m.body_mass.sum() == pytest.approx(original.body_mass.sum())
    np.testing.assert_allclose(d.subtree_com[1], before.subtree_com[1], atol=1e-10)
    np.testing.assert_allclose(d.crb[1], before.crb[1], atol=1e-8)
    np.testing.assert_allclose(d.geom_xpos, before.geom_xpos)
    assert m.jnt_axis[1, 2] == (1 if side == "right" else -1)
    d.ctrl[0] = 0.01
    mj.mj_step(m, d)
    np.testing.assert_allclose(d.actuator_force, [2, 0])
    assert d.qpos[1] > 0


def test_queue_correction_preserves_zero_delay_and_frozen_coefficients(audit):
    from fit_g1_digits import compensated, delay_basis

    parent = np.arange(28, dtype=float).reshape(2, 14) / 10
    before = parent.copy()
    correction = np.arange(56, dtype=float).reshape(4, 14) / 20
    for distance in (2, 2.6, 3.2):
        np.testing.assert_array_equal(
            compensated(parent, correction, distance, 0), before
        )
    np.testing.assert_allclose(delay_basis(2, 10), [1, -1, 1, -1])
    result = compensated(parent, correction, 2.6, 5)
    np.testing.assert_allclose(result[0], before[0] + 0.5 * correction[0])
    np.testing.assert_array_equal(result[1], before[1])
    np.testing.assert_array_equal(parent, before)
    for bad in (-1, 11, True, 1.5):
        with pytest.raises(ValueError):
            delay_basis(2.6, bad)
    for invalid in (correction.T, np.full((4, 14), np.nan)):
        with pytest.raises(ValueError):
            compensated(parent, invalid, 2.6, 5)


def test_queue_suites_are_reproducible(audit):
    from fit_g1_digits import delay_cases, samples

    assert len(list(delay_cases())) == 48
    sweep = list(samples("delay"))
    assert [t["delay"] for _, t, _ in sweep] == list(range(0, 11, 2))
    assert all(dict(t, delay=0) == sweep[0][1] and f == 4 for _, t, f in sweep)
    fresh = list(samples("fresh"))
    assert len(fresh) == 24 and fresh == list(samples("fresh"))
    assert {t["noise_seed"] for _, t, _ in fresh}.isdisjoint(
        t["noise_seed"] for _, _, t, _ in delay_cases()
    )


def test_delay_fit_recovers_a_queue_dependent_forward_error(audit, monkeypatch):
    import fit_g1_digits as fit

    def observations(actor, trial, f, weights):
        features = np.zeros(11)
        features[0] = 10 * trial["delay"] + 100 * weights[0, 0]
        return features

    monkeypatch.setattr(fit, "features", observations)
    actors = {(style, side): None for style, side, _, _ in fit.delay_cases()}
    weights = np.zeros((2, 14))
    correction = fit.fit_delay(actors, weights)
    for _, _, trial, f in fit.delay_cases():
        adjusted = fit.compensated(
            weights, correction, trial["spot"]["distance"], trial["delay"]
        )
        assert abs(observations(None, trial, f, adjusted)[0]) < 0.1
        assert not adjusted[:, 1:].any()
