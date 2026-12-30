"""Independent checks on the G1 wrist-clearance training and replay paths."""

from pathlib import Path

import numpy as np
import pytest

from embodiedforge.basketball import grip_history as grip


@pytest.fixture
def wrist(monkeypatch):
    for package in ("casadi", "mujoco", "torch", "scipy"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fit_g1_wrist

    return fit_g1_wrist


def test_wrist_split_never_accepts_development_or_holdout_in_training(wrist):
    t = wrist.trials
    assert sum(len(t.profiles(k)) * t.SHOTS for k in wrist.gate.GROUPS) == 523264
    assert len(set(wrist.motion.CASES)) == len(wrist.motion.CASES)
    for k, i, j in wrist.motion.CASES:
        assert i in t.profiles(k) and 0 <= j < t.SHOTS
    for k in t.FOCUSED:
        train = set(t.profiles(k))
        dev = set(t.profiles(k, development=True))
        assert train.isdisjoint(dev)
        with pytest.raises(ValueError, match="split"):
            t.reset(k, min(dev))
        with pytest.raises(ValueError, match="split"):
            t.reset(k, min(train), development=True)
        trial = t.reset(k, min(dev), development=True)
        assert len(trial.delay) == 28
        assert 0 <= trial.delay.min() <= trial.delay.max() <= 10
    for k, i in (("regular", 4 * 512), ("stress", 11 * 256 + 150), ("extra", True)):
        with pytest.raises(ValueError, match="split"):
            t.reset(k, i)


def test_wrist_spline_is_zero_outside_the_queued_arm_segment(wrist):
    m = wrist.motion
    basis = m.design()
    rng = np.random.default_rng(4412)
    z = rng.uniform(-m.LIMIT_RAD, m.LIMIT_RAD, size=basis.shape[-1])
    raw = basis @ z
    first = grip.WRIST.start - grip.PREPARED_SUPPORT.start
    last = first + grip.WRIST.steps
    assert first == 24 and last == m.SPAN
    assert not raw[:first].any() and not raw[last:].any() and not raw[:, :15].any()
    assert abs(raw).max() <= m.LIMIT_RAD
    np.testing.assert_array_equal(m.pulse(z), raw[first:last, 15:])
    with pytest.raises(ArithmeticError):
        m.pulse(z * 100)


def test_wrist_sensor_selects_original_noise_slots_before_truncating(wrist):
    t = wrist.trials.reset("extra", 56)
    ids = np.array([22, 11, 0])
    path = np.random.default_rng(2984).normal(size=(28, grip.READOUT, 85))
    ref = grip.measure(
        path[:, :, 8:37], first_step=1, sigma=t.sigma, seed=wrist.deepcopy(t.seed)
    )
    read = wrist.sensor(t, ids)
    for w in (grip.WRIST, grip.LIFT):
        observed = read(path[ids, : w.readout], w.windows)
        np.testing.assert_array_equal(observed, ref[ids, : w.width])


@pytest.mark.parametrize("width", [grip.EARLY_WIDTH, grip.WIDTH])
def test_wrist_alignment_is_causal_and_fixes_only_active_offsets(wrist, width):
    rng = np.random.default_rng(721)
    x = rng.uniform(-0.004, 0.004, (384, width))
    strength = np.linspace(0, 1, len(x))
    y = x.copy()
    y[:, grip.WRIST.width :] += 0.00029 * strength[:, None]
    w, errors = wrist.alignment(np.zeros((1, width)), y, x, strength)
    assert w.shape == (2 + 2 * width, width - grip.WRIST.width)
    assert errors["residual_rms_urad"] < 0.04 * errors["raw_rms_urad"]
    with pytest.raises(ValueError):
        wrist.alignment(np.zeros((1, width)), y, x, strength + 1.0)
    y[0, 44] += 1.0e-6
    with pytest.raises(ValueError):
        wrist.alignment(np.zeros((1, width)), y, x, strength)


def test_wrist_projection_does_not_mix_sensor_and_support_blocks(wrist):
    g = wrist.gate
    x = np.random.default_rng(1647).normal(size=(100, 54))
    center, basis = g.normalize(x)
    assert not basis[:45, 45:].any() and not basis[45:, :45].any()
    np.testing.assert_allclose(((x - center) @ basis).mean(0), 0.0, atol=1.0e-14)
    with pytest.raises(ValueError):
        g.train(x, np.zeros(len(x)), epochs=0)
    weights, history = g.train(x, np.ones(len(x)), epochs=2)
    assert np.isfinite(history).all()
    assert [a.shape for a in weights] == [(55, 80), (81, 80), (81, 32), (33, 1)]


def test_surface_only_adds_a_degree_of_freedom_at_the_first_arm_tick(wrist):
    pytest.importorskip("trimesh")
    import g1_wrist_surface as surface

    rng = np.random.default_rng(9823)
    m = wrist.motion
    z = rng.uniform(-m.LIMIT_RAD, m.LIMIT_RAD, m.design().shape[-1])
    prior = m.pulse(z)
    end = surface.extend(z, prior)
    np.testing.assert_allclose(surface.pulse(end), prior, atol=1e-14, rtol=0)
    end[-14:] = m.LIMIT_RAD
    np.testing.assert_array_equal(surface.pulse(end)[0], m.LIMIT_RAD)
    np.testing.assert_allclose(surface.pulse(end)[1:], prior[1:], atol=1e-14, rtol=0)
    np.testing.assert_array_equal(m.pulse(z), prior)
    assert len(set(surface.CASES)) == len(surface.CASES) == 224
    for name, profile, slot in surface.EXTRA:
        assert profile in wrist.trials.profiles(name)
        assert profile not in wrist.trials.profiles(name, development=True)
        assert 0 <= slot < wrist.trials.SHOTS


def test_surface_derivative_respects_each_trajectory_branch(wrist):
    pytest.importorskip("trimesh")
    from concurrent.futures import ThreadPoolExecutor

    import g1_wrist_surface as surface

    class Trial:
        def __init__(self, limit):
            self.limit = limit
            self.offset = 0.0

        def run(self, z, linear, stage):
            part = wrist.motion.NormalEquations(len(z) if linear else 0)
            part.loss = (1 + z[0]) ** 2
            if linear:
                part.gradient[0] = 1 + z[0] + self.offset
            return (part, np.zeros(1)), np.asarray([np.linalg.norm(z) > self.limit])

    shots = [Trial(5.0e-8), Trial(2.5e-9)]
    with ThreadPoolExecutor(max_workers=1) as pool:
        checks = surface.check(pool, shots, np.zeros(1), 0)
        assert len(checks) == 2
        assert all(c["steps"] == [3.0e-8, 1.0e-9] for c in checks)
        shots[0].offset = 0.01
        with pytest.raises(ArithmeticError, match="derivative"):
            surface.check(pool, shots, np.zeros(1), 0)
        shots[0] = Trial(0.0)
        with pytest.raises(ArithmeticError, match="derivative"):
            surface.check(pool, shots, np.zeros(1), 0)


def test_surface_trace_includes_queue_and_launch_on_the_pre_impulse_clock(
    wrist, monkeypatch
):
    pytest.importorskip("trimesh")
    from types import SimpleNamespace

    import g1_wrist_mesh as geometry
    from g1_wrist_audit import surface_distance

    lag = np.array([0, 2, 10, 3, 0])
    n = grip.START + lag.max()
    steps = 7
    start = grip.START + lag
    closest = np.array([0, 1, start[2] - 1, start[3], start[4] + steps - 1])
    path = np.broadcast_to(np.arange(1, n + 1)[None, :, None], (len(lag), n, 1))
    trace = start[:, None, None] + np.arange(1, steps + 1)[None, :, None]
    initial = np.zeros((len(lag), 1))

    def sensor(model, x, r):
        np.testing.assert_array_equal(x, r)
        return np.stack([x, x], axis=2)

    monkeypatch.setattr(geometry, "from_sensors", sensor)

    class Mesh:
        def __init__(self, offset):
            self.offset = offset

        def nearest(self, c, radius):
            assert radius == 0.12
            return np.abs(c[:, :, 0] - closest[:, None]) + self.offset, None

    m = SimpleNamespace(geom=lambda key: SimpleNamespace(size=[0.12]))
    values = surface_distance(
        m, (Mesh(0.023), Mesh(-0.015)), initial, lag, path, path - 1, trace, trace - 1
    )
    np.testing.assert_array_equal(values["shell_tick"], closest)
    np.testing.assert_array_equal(values["shell_mm"], -0.015)
    np.testing.assert_array_equal(values["left_shell_mm"], 0.023)


def test_wrist_surface_selection_keeps_minima_from_both_sides(wrist):
    from audit_g1_wrist_feedback import selection
    from g1_wrist_audit import SURFACE, summary

    scores = np.ones(32, dtype=SURFACE)
    scores["active"] = False
    scores["active"][14] = True
    scores["guard_n"] = 0.0
    scores["swept_mm"] = 15.0
    scores["speed"] = 0.64
    scores["demand"] = 0.72
    scores["left_shell_mm"][11, 0] = -0.21
    scores["right_shell_mm"][23, 1] = 0.26
    scores["shell_mm"] = np.minimum(scores["left_shell_mm"], scores["right_shell_mm"])
    kept = selection(scores, [29])
    assert {11, 14, 23, 29}.issubset(kept)
    assert 31 not in kept
    result = summary(scores)
    assert result["previous"]["shell_overlaps"] == 1
    assert result["current"]["shell_overlaps"] == 0
    assert result["current"]["min_shell_mm"] == 0.26
    assert result["previous"]["housing_contacts"] == 0


def test_cross_court_encoder_readout_reports_actual_quantization(wrist):
    import g1_wrist_equivalence as equiv

    q = np.zeros((grip.READOUT + 2, 84))
    step, motor = grip.LIFT.readout, 20
    mean = -83549.5 * grip.RESOLUTION_RAD
    q[step - grip.SAMPLES + 1 : step + 1, 7 + motor] = mean - 9e-11
    local = equiv.readings(q, None)
    q[step - grip.SAMPLES + 1 : step + 1, 7 + motor] = mean + 2e-11
    q[grip.READOUT + 1] = 50.0
    translated = equiv.readings(
        q, np.zeros((grip.SAMPLES * grip.WINDOWS, grip.CHANNELS))
    )
    (change,) = equiv.changed_windows(local, translated)
    assert change["tick"] == step
    assert change["actuator"] == motor
    assert change["fixed_code"] == -83550
    assert change["arena_code"] == -83549
    assert change["fixed_mean_rad"] < mean < change["arena_mean_rad"]
    q[step - grip.SAMPLES + 1 : step + 1, 7 + motor] += grip.RESOLUTION_RAD
    with pytest.raises(ArithmeticError, match="grid cell"):
        equiv.changed_windows(local, equiv.readings(q, None))


def test_same_command_launch_check_keeps_native_threshold(wrist):
    from audit_g1_distal_policy import assert_launch_match

    from embodiedforge.basketball.court import NQ
    from embodiedforge.basketball.scene import DT

    v = np.zeros((5, 84))
    v[0, :NQ] = -9.99e-9
    v[1, NQ:] = 9.99e-9 / DT
    assert_launch_match(v)
    v[3, NQ - 1] = 2.08e-7
    with pytest.raises(AssertionError):
        assert_launch_match(v)
    v[3, NQ - 1] = 0.0
    v[2, NQ] = -1.01e-8 / DT
    with pytest.raises(AssertionError):
        assert_launch_match(v)


def test_pickup_replay_uses_only_the_available_sensor_window(wrist):
    from g1_wrist_equivalence import commands

    class Actor:
        wrist_feedback = True

        @staticmethod
        def support_action(q):
            assert len(q) == 30
            return np.zeros((grip.PREPARED_SUPPORT.steps, 29))

        @staticmethod
        def wrist_action(q):
            assert len(q) == 45
            pulse = np.zeros((grip.WRIST.steps, 29))
            pulse[:, 20] = q[-1]
            return pulse

        @staticmethod
        def early_action(q):
            assert len(q) == 120
            return np.full((grip.LIFT.steps, 29), q[-1])

    base = np.zeros((grip.START + 10, 29))
    x = np.zeros(grip.WIDTH)
    x[44] = 0.001
    x[119] = -0.003
    u = commands(Actor(), base, x, 8)
    assert u.shape == (grip.START + 8, 29)
    np.testing.assert_array_equal(u[: grip.WRIST.start + 8], 0)
    np.testing.assert_array_equal(
        u[grip.WRIST.start + 8 : grip.LIFT.start + 8, 20], x[44]
    )
    np.testing.assert_array_equal(u[grip.LIFT.start + 8 :, 12:], x[119])
    x[120:] = np.nan
    np.testing.assert_array_equal(commands(Actor(), base, x, 8), u)


def test_wrist_review_compares_only_triggered_shots(wrist):
    from g1_wrist_audit import SUMMARY
    from review_g1_wrist_feedback import changes

    scores = np.zeros(5, dtype=SUMMARY)
    assert changes(scores) is None
    scores["active"][:4] = True
    scores["error_mm"] = [[4, 7], [9, 6], [7, 2], [1, 5], [113, 4]]
    assert changes(scores) == dict(
        mean_mm=[5.25, 5.0], better=1, worse=1, max_increase_mm=4.0
    )


def test_wrist_gallery_verifies_the_parent_and_the_exact_player(
    wrist, tmp_path, monkeypatch
):
    import review_g1_distal as gallery
    import review_g1_wrist_feedback as feedback

    folder = tmp_path / "experiment/entry"
    (folder / "training").mkdir(parents=True)
    (folder / "training/run.json").write_text('{"previous_sha256":"older"}')
    payload = {"policy_sha256": "new", "title": "<training>"}
    calls = []

    def session(initial, root):
        calls.append((initial, root))
        return payload

    monkeypatch.setattr(feedback, "session", session)
    runs = [{"policy": "older", "path": "source"}]
    name = "experiment"
    assert gallery.wrist_link(tmp_path, runs, None) is None
    with pytest.raises(ValueError, match="local"):
        gallery.wrist_link(tmp_path, runs, "../experiment")
    with pytest.raises(ValueError, match="parent"):
        gallery.wrist_link(tmp_path, [], name)
    with pytest.raises(ValueError, match="parent"):
        gallery.wrist_link(tmp_path, runs + runs, name)
    assert not calls
    page = folder / "review.html"
    page.write_text(feedback.page(payload, standalone=True), encoding="utf-8")
    with pytest.raises(ValueError, match="Rebuild"):
        gallery.wrist_link(tmp_path, runs, name)
    page.write_text(feedback.page(payload), encoding="utf-8")
    link = gallery.wrist_link(tmp_path, runs, name)
    assert link == "experiment/entry/review.html"
    assert calls == [(tmp_path / "source/entry", folder.parent)] * 2
    assert link in gallery.page(runs, wrist=link)
    with pytest.raises(ValueError, match="offline"):
        gallery.page(runs, standalone=True, wrist=link)
    assert "<training>" not in page.read_text(encoding="utf-8")
    assert "standalone" not in payload


def test_wrist_package_requires_all_four_queued_decisions(wrist):
    from package_g1_wrist_feedback import check_timing

    frozen = dict(manifest_sha256="models", policy_sha256="policy")
    report = dict(
        policy_sha256="policy",
        command_ticks=[44, 60, 140, 220],
        decision_ticks=[36, 52, 132, 212],
    )
    graphs = {
        mode: {str(tick): dict(count=4) for tick in report["decision_ticks"]}
        for mode in ("original", "pruned")
    }
    parity = dict(
        **frozen,
        kind="g1-pickup-graph-parity",
        includes_physics=False,
        shots=4,
        pairs=2,
        ticks_per_shot=950,
        dt=0.002,
        identical_command_steps=3800,
        per_decision=graphs,
    )
    check_timing(report, parity, frozen)
    with pytest.raises(ValueError, match="timing"):
        check_timing(dict(report, decision_ticks=[36, 132, 212]), parity, frozen)
    with pytest.raises(ValueError, match="timing"):
        check_timing(dict(report, command_ticks=[36, 60, 140, 220]), parity, frozen)
    with pytest.raises(ValueError, match="timing"):
        check_timing(report, dict(parity, identical_command_steps=3799), frozen)
    del graphs["pruned"]["52"]
    with pytest.raises(ValueError, match="decisions"):
        check_timing(report, parity, frozen)
