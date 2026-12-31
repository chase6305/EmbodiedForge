"""Causality and provenance of the optional contact-trained release."""

import io
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from embodiedforge.basketball import spin, wrist
from embodiedforge.basketball.steering import (
    AIM_INPUT,
    AIM_STEP,
    AIM_TICK,
    END,
    FINAL_STEP,
    FINAL_TICK,
    LOAD_FACTORS,
    LOAD_INPUT,
    Steering,
    SteeringState,
)

ROOT = Path(__file__).resolve().parents[1]


def calibration():
    n = spin.LAST - spin.FIRST
    u = np.zeros((3, n, 29))
    u[0, 1:60, 22] = 0.025
    q = np.zeros((len(spin.GRID), spin.FINAL - spin.FIRST, 29))
    q[:, :, 22] = np.linspace(0.001, 0.03, q.shape[1])
    phase = np.arange(11)[:, None, None] * np.arange(18)[None, :, None] * 0.001
    return spin.Spin(
        u,
        q,
        np.broadcast_to(phase, (11, 18, 15)),
        np.zeros((spin.EARLY + 1, 9)),
        np.zeros((spin.LATE + 1, 2)),
        np.zeros((8, 45, 29)),
    )


def test_spin_requires_exact_base_and_hold_and_ignores_split_schedule():
    base = dict(steering={"policy": 1}, wrist={"sha256": "A"}, court_sha256="B")
    data = calibration().payload(base)
    published = {**base, "spin": {"sha256": "new"}, "split_final": {"version": 2}}
    restored = spin.Spin.load(data, published)
    assert not restored.commands.flags.writeable
    assert wrist.parent_id(base) == wrist.parent_id(published)
    for key in ("wrist", "court_sha256", "steering"):
        with pytest.raises(ValueError, match="original"):
            spin.Spin.load(data, {**published, key: "changed"})
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        d = dict(archive)
    malformed = io.BytesIO()
    np.savez(malformed, **d, unknown=np.ones(1))
    with pytest.raises(ValueError):
        spin.Spin.load(malformed.getvalue(), base)


def test_spin_rejects_unsafe_command_and_gain_shapes():
    model = calibration()
    for key, indices in (
        ("commands", (0, 0, 22)),
        ("commands", (1, -1, 24)),
        ("adjustment", (0, 2, 5)),
        ("adjustment", (1, 0, 15)),
        ("adjustment", (1, -1, 18)),
    ):
        bad = getattr(model, key).copy()
        bad[indices] = 0.1
        with pytest.raises(ValueError):
            replace(model, **{key: bad})
    with pytest.raises(ValueError):
        replace(model, response=model.response[:, :-1])
    with pytest.raises(ValueError):
        replace(model, gate=model.gate.astype(np.float32))
    with pytest.raises(ValueError):
        replace(model, aim=np.full_like(model.aim, np.nan))


def _memory(lag, *, cal=None):
    cal = cal or calibration()
    policy = Steering(
        load=None,
        aim=lambda x: (np.zeros((END - AIM_STEP, 29)),),
        final=lambda x: (np.zeros((END - FINAL_STEP, 29)),),
        joint_filter=SimpleNamespace(
            joints=lambda x: x[:, 14:],
            first=SimpleNamespace(noisy=SimpleNamespace(phases=cal.reference)),
        ),
        backspin=cal,
    )
    state = SteeringState(policy)
    state.angles.fill(np.nan)
    state.angles[:132] = 0
    state.angles[:90, 14:] = np.repeat(cal.reference[lag], 5, axis=0)
    state.selection = SimpleNamespace(rejected=False)
    state.measured = np.array([2.20, 0.0])
    state.previous = np.zeros(LOAD_INPUT)
    state.previous[:2] = state.measured
    state.factors = np.zeros(LOAD_FACTORS)
    return (
        state,
        SimpleNamespace(jnt_range=np.tile([-1.0, 1.0], (30, 1))),
        np.zeros((950, 29)),
    )


@pytest.mark.parametrize("lag", [0, 3, 10])
def test_windows_are_committed_in_order_without_rewriting_measurements(lag):
    state, m, plan = _memory(lag)
    state.update(m, plan, spin.FIRST)
    assert state.spin.active and state.spin.phase == lag
    assert not plan[:133].any() and plan[133, 22] == 0.025
    assert not plan[AIM_STEP:].any()
    signal = state.spin.response
    first = spin.FIRST + lag
    # Poison every undelivered measurement. At the aim decision a known
    # pulse moves only the already delivered subset of the arm history.
    state.angles[132:AIM_TICK] = 0
    state.angles[first:AIM_TICK] = signal[: AIM_TICK - first]
    observed = state.angles.copy()
    before = plan.copy()
    state.update(m, plan, AIM_TICK)
    np.testing.assert_array_equal(plan[:AIM_STEP], before[:AIM_STEP])
    np.testing.assert_array_equal(state.angles, observed)
    np.testing.assert_array_equal(state.applied[LOAD_INPUT : LOAD_INPUT + 30], 0)
    assert not plan[FINAL_STEP:].any()
    assert plan[FINAL_STEP - 1, 22] == 0.025
    # No sensor samples after tick 166 can influence either correction.
    state.angles[first:FINAL_TICK] = signal[: FINAL_TICK - first]
    actual = state.angles.copy()
    values = []

    def collect(x):
        values.append(x)
        return (np.zeros((END - FINAL_STEP, 29)),)

    state.policy = replace(state.policy, final=collect)
    state.update(m, plan, FINAL_TICK)
    np.testing.assert_array_equal(values[0][AIM_INPUT : AIM_INPUT + 60], 0)
    np.testing.assert_array_equal(state.angles, actual)
    np.testing.assert_array_equal(
        plan[spin.FIRST : spin.LAST], state.policy.backspin.commands[0]
    )
    assert not plan[spin.LAST :].any() and np.isfinite(plan).all()


@pytest.mark.parametrize("reason", ["range", "tracking", "hold", "forecast", "travel"])
def test_preflight_refusal_preserves_every_command(reason):
    state, m, plan = _memory(4)
    if reason == "range":
        state.measured[0] = 3.21
    elif reason == "tracking":
        state.noisy = True
    elif reason == "hold":
        state.angles[70:90, 14:] += 0.00022
    elif reason == "forecast":
        state.policy.backspin.gate[0, 1] = spin.GATE_LIMIT + 0.01
    elif reason == "travel":
        plan[139, 22] = 0.99
    original = plan.copy()
    state.update(m, plan, spin.FIRST)
    assert state.spin.reason == reason
    assert state.spin.metrics()["spin_active"] is False
    np.testing.assert_array_equal(plan, original)


def _guarded():
    width = spin.HOLD_RANK + spin.LOAD_RANK
    basis = np.eye(width, 18 * 15)
    risk = np.zeros((spin.EARLY + 1 + len(spin.QUADRATIC[0]), 10))
    risk[0, 9] = -1
    return replace(
        calibration(),
        placement=np.tile(basis, (11, 1, 1)),
        projection=np.zeros((spin.EARLY + 1, spin.RISK_RANK)),
        support=np.zeros((3, spin.START - spin.FOLLOW, 15)),
        gate=risk,
    )


def test_guarded_calibration_contract_shape_and_independent_load_basis():
    cal = _guarded()
    assert cal.guarded and spin.contract(True)["kind"] == "g1-overhead-spin-v2"
    assert not calibration().guarded
    assert spin.contract()["kind"] == "g1-overhead-spin-v1"
    model = spin.Spin.load(cal.payload({}), {})
    assert not model.projection.flags.writeable
    with pytest.raises(ValueError):
        replace(cal, placement=None)
    with pytest.raises(ValueError):
        replace(cal, projection=None)
    with pytest.raises(ValueError):
        replace(cal, gate=cal.gate[:-1])
    with pytest.raises(ValueError):
        replace(cal, placement=cal.placement[:, :-1])
    duplicated = cal.placement.copy()
    duplicated[10, -1] = duplicated[10, 0]
    with pytest.raises(ValueError, match="placement basis"):
        replace(cal, placement=duplicated)
    with pytest.raises(ValueError):
        replace(cal, support=None)
    for i in (0, 5, -1):
        bad = cal.support.copy()
        bad[1, i, 6] = 0.1
        with pytest.raises(ValueError, match="support"):
            replace(cal, support=bad)


def test_support_has_no_arm_component_and_is_active_only_after_release():
    cal = _guarded()
    cal.support[0, 1:93, 8] = 0.008
    state, model, plan = _memory(0, cal=cal)
    state.angles[132:] = 0
    for k in (spin.FIRST, AIM_TICK):
        state.update(model, plan, k)
        assert state.support is None
    state.update(model, plan, FINAL_TICK)
    assert state.spin.active
    np.testing.assert_array_equal(state.support[:, :15], cal.support[0])
    assert not state.support[:, 15:].any()
    assert not plan[:, 8].any()
    assert state.support[0, 8] == state.support[-1, 8] == 0
    refused, other, original = _memory(0, cal=cal)
    refused.angles[132:] = 0
    refused.measured[0] = 3.3
    for k in (spin.FIRST, AIM_TICK, FINAL_TICK):
        refused.update(other, original, k)
    assert not refused.spin.active and refused.support is None
    assert not original.any()


def _refined():
    projection = np.zeros((spin.REFINE_WIDTH + 1, spin.REFINE_RANK + 2))
    projection[0, 0] = 0.18
    adjustment = np.zeros((8, spin.REFINE_STOP - spin.REFINE, 29))
    adjustment[0, 2:5, 25] = 1.0
    return replace(
        _guarded(),
        refine_projection=projection,
        refine_products=np.zeros((len(spin.PRODUCTS[0]), 2)),
        refine_adjustment=adjustment,
    )


def _steady():
    tail = spin.SUPPORT_STOP - spin.FOLLOW
    support = np.zeros((3, tail, 15))
    support[0, 70:200, [4, 10]] = 0.008
    return replace(_refined(), support=support)


def test_extended_support_crosses_ankle_handoff_without_resetting_feedback(monkeypatch):
    from embodiedforge.basketball import motion
    from embodiedforge.basketball.recovery import LENGTH, Balance, Recovery

    cfg = _steady()
    fitted = spin.Spin.load(cfg.payload({}), {})
    contract = spin.contract(fitted.guarded, fitted.refined, fitted.steady)
    assert contract["kind"] == "g1-overhead-spin-v4"
    assert contract["support_ticks"] == [spin.FOLLOW, spin.SUPPORT_STOP - 1]
    with pytest.raises(ValueError):
        spin.contract(True, False, True)
    state, model, plan = _memory(0, cal=fitted)
    monkeypatch.setattr(motion, "reference", lambda m: (None, np.zeros_like(plan)))
    state.angles[132:] = 0
    for k in (spin.FIRST, AIM_TICK, FINAL_TICK):
        state.update(model, plan, k)
    rec = Recovery(
        np.zeros((LENGTH, 29)),
        np.zeros(LENGTH),
        np.zeros((spin.START - spin.FOLLOW, 29)),
    )
    fitted.check_support(model, rec)
    active, original = Balance(rec), Balance(rec)
    committed = plan.copy()
    active.apply_follow(model, plan, support=state.support)
    original.apply_follow(model, committed)
    np.testing.assert_array_equal(
        plan[spin.FOLLOW : spin.START],
        committed[spin.FOLLOW : spin.START] + state.support[: spin.START - spin.FOLLOW],
    )
    assert not plan[spin.START :].any()
    for tick in range(spin.START, spin.SUPPORT_STOP + 1):
        angles = np.full(29, (tick - spin.START) * 0.0004)
        old = original.step(tick, angles)
        new = active.step(tick, angles)
        if tick < spin.SUPPORT_STOP:
            np.testing.assert_allclose(
                new - old, state.support[tick - spin.FOLLOW], atol=1e-16
            )
        else:
            np.testing.assert_array_equal(new, old)
    assert active.peak == original.peak > 0
    assert not rec.targets.any() and not rec.follow.any()
    # The command itself fits. The positive ankle correction no longer does.
    model.jnt_range[5, 1] = spin.LIMIT + 0.0079
    with pytest.raises(ValueError, match="reserve"):
        fitted.check_support(model, rec)


def test_support_limits_include_extrema_between_distance_samples():
    # Build a vertex exactly halfway between two of the 25 distance samples.
    x = 1 / 24
    c = -0.05
    peak = 0.14002
    coeff = np.array([peak + c * (x * x + 0.5), -2 * c * x / 0.6, c / 0.48])
    assert (spin.features(spin.GRID) @ coeff).max() < 0.14
    assert spin._bounds(coeff)[1] == pytest.approx(peak)
    cal = _steady()
    u = cal.support.copy()
    u[:, :, 7] = coeff[:, None] * np.interp(
        np.arange(u.shape[1]), [0, 90, 160, 320], [0, 1, 1, 0]
    )
    with pytest.raises(ValueError, match="support"):
        replace(cal, support=u)
    with pytest.raises(ValueError, match="calibration"):
        replace(cal, support=u[:, :-1])


@pytest.mark.parametrize("fit,enabled", [(_refined, False), (_steady, True)])
def test_scaled_aim_refinement_uses_committed_request(fit, enabled):
    cal = fit()
    cal.aim[0, 0] = -0.09
    cal.adjustment[0, 2:5, 25] = 2.0
    state, model, plan = _memory(0, cal=cal)
    state.angles = np.pad(state.angles, ((0, 12), (0, 0)), constant_values=np.nan)
    state.angles[:5, 14] += 0.00068
    for k in (spin.FIRST, AIM_TICK, FINAL_TICK):
        state.angles[132:k] = 0
        state.update(model, plan, k)
    assert state.spin.active and 0 < state.spin.scale < 1
    assert state.spin.request[0] == pytest.approx(0.04)
    assert plan[spin.FINAL + 2, 25] == pytest.approx(0.08)
    state.angles[spin.FINAL : spin.REFINE] = 0
    values = state.spin.refine_inputs(plan, state.angles)
    np.testing.assert_array_equal(
        values[spin.EARLY + 4 : spin.EARLY + 6], state.spin.request
    )
    saved = plan.copy()
    state.update(model, plan, spin.REFINE)
    assert (state.spin.refinement is not None) == enabled
    np.testing.assert_array_equal(plan[: spin.REFINE + 1], saved[: spin.REFINE + 1])
    assert bool(np.any(plan != saved)) == enabled


def test_refinement_loader_checks_dependencies_arm_window_and_contract():
    cal = _refined()
    manifest = {"wrist": {"sha256": "v3"}}
    loaded = spin.Spin.load(cal.payload(manifest), manifest)
    assert loaded.guarded and loaded.refined
    assert not loaded.refine_products.flags.writeable
    version = spin.contract(loaded.guarded, loaded.refined)
    assert version["observed_through"] == [132, 166, 174]
    assert version["refine_ticks"] == [175, 190]
    with pytest.raises(ValueError):
        spin.contract(False, True)
    with pytest.raises(ValueError):
        replace(cal, refine_products=None)
    with pytest.raises(ValueError):
        replace(cal, placement=None, projection=None, support=None)
    for index in ((1, 0, 23), (2, -1, 24), (3, 4, 7)):
        bad = cal.refine_adjustment.copy()
        bad[index] = 0.2
        with pytest.raises(ValueError):
            replace(cal, refine_adjustment=bad)


@pytest.mark.parametrize("lag", [0, 5, 10])
def test_refinement_observes_only_arrivals_and_bounds_the_new_request(lag):
    cal = _refined()
    state, model, plan = _memory(lag, cal=cal)
    state.angles = np.pad(state.angles, ((0, 12), (0, 0)), constant_values=np.nan)
    state.angles[:5, 14] += 0.00068
    for k in (spin.FIRST, AIM_TICK, FINAL_TICK):
        state.angles[132:k] = 0
        state.update(model, plan, k)
    assert state.spin.active and state.spin.phase == lag
    assert state.spin.refinement is None
    state.angles[FINAL_TICK : spin.REFINE] = 0
    old = plan.copy()
    tape = state.angles.copy()
    x = state.spin.refine_inputs(plan, tape)
    assert x.shape == (spin.REFINE_WIDTH,)
    assert np.isfinite(x).all()
    state.update(model, plan, spin.REFINE)
    np.testing.assert_array_equal(tape, state.angles)
    np.testing.assert_array_equal(plan[:175], old[:175])
    np.testing.assert_array_equal(
        plan[spin.REFINE_STOP - 1 :], old[spin.REFINE_STOP - 1 :]
    )
    np.testing.assert_array_equal(plan[:, :14], old[:, :14])
    assert np.max(np.abs(plan - old)) <= spin.RAD_LIMIT
    assert np.max(np.abs(np.diff(plan - old, axis=0))) == pytest.approx(spin.DIFF_LIMIT)
    assert 0 < state.spin.metrics()["spin_refine_peak_rad"] <= spin.RAD_LIMIT
    assert np.isfinite(plan).all()


def test_nominal_reference_never_receives_a_stochastic_trim():
    state, model, plan = _memory(0, cal=_refined())
    state.angles[132:] = 0
    for k in (spin.FIRST, AIM_TICK, FINAL_TICK):
        state.update(model, plan, k)
    assert state.spin.active
    original = plan.copy()
    state.update(model, plan, spin.REFINE)
    np.testing.assert_array_equal(original, plan)
    assert state.spin.refinement is None


@pytest.mark.parametrize(
    "channel,delta,expected",
    [
        (0, 0.23, "active"),
        (10, 0.23, "dynamics"),
        (11, -0.23, "dynamics"),
        (14, 1.2, "dynamics"),
    ],
)
def test_load_guard_rejects_coherent_signals_even_below_rms_limit(
    channel, delta, expected
):
    state, model, plan = _memory(6, cal=_guarded())
    state.angles[:5, 14 + channel] += delta * 0.001
    state.update(model, plan, spin.FIRST)
    row = state.spin.metrics()
    assert row["spin_gate"] == expected
    assert row["spin_phase_ticks"] == 6
    assert row["spin_hold_mrad"] < 0.1
    if channel in (10, 11):
        assert row["spin_unexplained_mrad"] < spin.UNEXPLAINED_MRAD
        assert row["spin_load_projection_mrad"] > spin.LOAD_MRAD
    if expected != "active":
        assert not plan.any()


def test_risk_projection_matches_single_stream_and_refuses_grip_loss():
    cal = _guarded()
    rng = np.random.default_rng(748)
    samples = rng.normal(size=(6, spin.EARLY))
    weights = rng.normal(size=cal.projection.shape) / 10
    batch = spin.gate_features(samples, weights)
    for x, want in zip(samples, batch, strict=True):
        np.testing.assert_allclose(
            spin.gate_features(x, weights), want, rtol=0, atol=1e-15
        )
    state, model, plan = _memory(10, cal=cal)
    cal.gate[0, 9] = spin.CONTACT_MM + 0.001
    state.update(model, plan, spin.FIRST)
    assert state.spin.reason == "grip"
    assert not plan.any()


def test_pitch_compensation_is_bounded_and_only_uses_the_lateral_request():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball import spin_training as fit

    model = SimpleNamespace(
        actuator_gainprm=np.full((29, 1), 64.0),
        actuator_forcerange=np.tile([-10.0, 10.0], (29, 1)),
    )
    x = np.repeat(np.linspace(2.0, 3.2, 5), 2)
    targets = np.column_stack((x, np.zeros_like(x)))
    signs = np.tile([-1.0, 1.0], 5)
    requests = np.column_stack((0.025 * signs, 0.09 * signs))
    load = -0.8 + signs[:, None] * np.array([0.15, 0.175])
    base = np.zeros((8, spin.LAST - spin.FINAL, 29))
    adjusted, gain = fit._brake(model, targets, requests, load, base)
    assert not base.any()
    assert 0 < np.abs(gain).sum() <= 0.2 + 1e-12
    assert not adjusted[:4].any()
    assert not adjusted[:, : fit.BRAKE_FIRST - spin.FINAL].any()
    assert not np.delete(adjusted, fit.PITCH, axis=2).any()
    assert fit.BRAKE_FIRST > max(range(154, 186, 2))
    command = np.einsum("ni,itj->ntj", spin.directions(targets, requests), adjusted)
    first = fit.BRAKE_FIRST + 1 - spin.FINAL
    estimate = load + 6.4 * command[:, first : first + 2, fit.PITCH]
    assert np.abs(estimate).max() < np.abs(load).max()
    quiet, gain = fit._brake(model, targets, requests, load * 0.2, base)
    assert not quiet.any() and not gain.any()


def test_reserved_directions_leave_no_roll_dependency():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball import spin_training as fit

    rng = np.random.default_rng(403)
    jac = rng.normal(size=(8, 24, spin.REFINE_STOP - spin.REFINE, 15))
    target = np.column_stack((np.linspace(2.0, 3.2, 8), rng.uniform(-0.05, 0.05, 8)))
    cmd = fit._directions(jac, target, refine=True, reserve=True)
    assert cmd.any() and not cmd[..., fit.ROLL].any()
    assert not cmd[:, [0, -1]].any()
    jac[..., fit.ROLL - fit.ARM] *= 100
    np.testing.assert_array_equal(
        cmd, fit._directions(jac, target, refine=True, reserve=True)
    )
    with pytest.raises(ValueError, match="last aim"):
        fit._directions(jac, target, reserve=True)


def test_calibration_and_pulse_windows_are_consistent():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from embodiedforge.basketball.spin_balance import _basis as support_basis
    from embodiedforge.basketball.spin_fit import _basis

    assert spin.FINAL == FINAL_TICK
    f = _basis().numpy()
    assert f.shape[0] == spin.LAST - spin.FIRST
    assert not f[0].any() and not f[202 - spin.FIRST :].any()
    support = support_basis(np.arange(spin.FOLLOW, spin.START + 92))
    assert support[1 : spin.START - spin.FOLLOW - 1].sum(1).min() > 0
    assert not support[0].any() and not support[spin.START - spin.FOLLOW - 1 :].any()
    extended = support_basis(
        np.arange(spin.FOLLOW, spin.SUPPORT_STOP + 54), steady=True
    )
    assert extended[1 : spin.SUPPORT_STOP - spin.FOLLOW - 1].sum(1).min() > 0
    assert (
        not extended[0].any()
        and not extended[spin.SUPPORT_STOP - spin.FOLLOW - 1 :].any()
    )
    model = calibration()
    model.response[:, 0, 20] = spin.GRID / 10
    for d in np.linspace(2.0, 3.2, 97):
        ctrl, q = spin.pulse(d, model.commands, model.response)
        assert q[0, 20] == pytest.approx(d / 10)
        np.testing.assert_array_equal(ctrl, model.commands[0])


def test_spin_recipe_uses_matching_parent_and_evaluates_both_modes(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "examples"))
    from train_g1_arc import recipe

    args = (Path("base"), Path("out"), "mjbatch", 8)
    hold = list(recipe(*args, hold=True))
    full = list(recipe(*args, spin=True))
    assert full[: len(hold)] == hold
    steps = dict(full[len(hold) :])
    assert len(steps) == 6
    assert steps["spin"][0] == "fit-spin"
    assert Path("out/deploy-hold") in steps["spin"]
    export = steps["deploy-spin"]
    for kind in ("wrist", "spin"):
        assert export[export.index("--" + kind) + 1] == Path("out") / (
            "hold" if kind == "wrist" else "spin"
        )
    for mode in ("eval", "joints"):
        assert ("--encoder-only" in steps["spin-" + mode]) == (mode == "joints")
        assert "audit-spin-" + mode in steps


def test_stream_counts_active_and_fallback_separately(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from audit_g1_stream import spin_summary

    def row(active=True):
        return dict(
            spin_gate="active" if active else "hold",
            spin_active=active,
            made=True,
            swish=True,
            motion_valid=active,
            peak_demand_fraction=0.91,
            saturated_joints=0,
            stable_return=True,
            backspin_rad_s=21.3 if active else 11.5,
        )

    stats = spin_summary([row(), row(False), row()])
    assert stats["gate_counts"] == {"active": 2, "hold": 1}
    assert stats["active"]["valid_swishes"] == 2
    assert stats["fallback"]["made"] == 1
    assert stats["fallback"]["valid_swishes"] == 0
    assert spin_summary([row()])["fallback"] == {"shots": 0}


@pytest.mark.parametrize("angle", [-62.0, 0.0, 16.0, 44.0])
def test_ball_spin_from_orientations_is_in_the_shot_frame(monkeypatch, angle):
    mj = pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    from audit_g1_spin import DT, ball_metrics, rotation_trace

    states = np.zeros((500, 84))
    # Start the ball with a heading and apply a pure local -Y spin.
    # Neither angular velocities nor hand measurements are present here.
    yaw = np.deg2rad(angle) / 2
    q = np.array([np.cos(yaw), 0.0, 0.0, np.sin(yaw)])
    omega = np.array([0.0, -21.5, 0.0])
    for i, s in enumerate(states):
        s[39:43] = q if i % 2 else -q
        mj.mju_quatIntegrate(q, omega, DT)
    rates = rotation_trace(states, angle)
    np.testing.assert_allclose(rates[1:, 1], 21.5, atol=1e-10)
    np.testing.assert_allclose(rates[:, (0, 2)], 0.0, atol=1e-10)
    row = dict(angle=angle, release_s=183 * DT, backspin_rad_s=21.5, radial_cm=1.0)
    result = ball_metrics(states, row)
    assert result["projected_revolutions_500ms"] == pytest.approx(21.5 / (4 * np.pi))
    assert result["max_free_flight_drift_rad_s"] < 1e-10
    with pytest.raises(ValueError, match="Release rate"):
        ball_metrics(states, dict(row, backspin_rad_s=-21.5))
    states[3, 39:43] *= 0.98
    with pytest.raises(ValueError, match="quaternion"):
        rotation_trace(states, angle)


def test_spin_pair_checks_unchanged_start_and_exact_fallback(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import audit_g1_spin as audit

    def trial(backspin):
        row = dict(angle=16, aim_error=0, distance=2.2)
        if backspin:
            row.update(spin_active=False, spin_gate="hold")
        return SimpleNamespace(
            shots=[row],
            run=dict(
                form="overhead",
                steering_sha256="new" if backspin else "base",
                recovery_sha256="hold",
            ),
            commands=np.zeros((1, 950, 29)),
            states=np.zeros((1, 951, 84)),
            net=np.zeros((1, 951, 5, 3)),
        )

    monkeypatch.setattr(audit, "load_recording", lambda x: x)
    before, after = trial(False), trial(True)
    audit.paired(before, after)
    after.net[0, 600, 3, 2] += 0.001
    with pytest.raises(ValueError, match="declined"):
        audit.paired(before, after)
    after.shots[0].update(spin_active=True, spin_gate="active")
    after.commands[0, 133, 2] = 0.015
    audit.paired(before, after)
    after.states[0, 133, 2] = 1.5
    with pytest.raises(ValueError, match="same hold"):
        audit.paired(before, after)
