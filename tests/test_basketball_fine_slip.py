"""Fine-step grip checks for the simulated G1 basketball controller."""

from pathlib import Path

import numpy as np
import pytest

from embodiedforge.basketball import grip_history as grip


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


@pytest.mark.parametrize("factor", [2, 4])
def test_sliding_counts_motion_on_each_loaded_finger_without_cancellation(factor):
    from g1_fine_slip import signals

    from embodiedforge.basketball.finger_loads import PUSH, RISE, THRESHOLD_N
    from embodiedforge.basketball.motion import CUP_END

    n = (CUP_END - RISE.start) * factor
    a = (grip.START - RISE.start) * factor
    b = (PUSH[1] - RISE.start) * factor
    force = np.zeros((2, n, 2))
    velocity = np.zeros((*force.shape, 3))
    force[0, :b] = [1.0, 3.0]
    velocity[0, :a, 0, 2] = -0.1
    velocity[0, 1:a:2, 0, 2] = 0.1
    velocity[0, a:b, 1, 0] = 0.25
    force[0, b : b + 5 * factor, 0] = 1.0
    velocity[0, b:, 0, :2] = [0.3, -0.4]
    velocity[1] = 1.0
    data = signals(force, velocity, substeps=factor)
    expected = {
        "index_mm": 16.0,
        "middle_mm": 20.0,
        "lift_mm": 16.0,
        "release_mm": 20.0,
        "pair_loaded_ms": 240.0,
        "share": 0.25,
        "pair_peak_n": 3.0,
        "speed_mm_s": (100 * 160 + 3 * 250 * 80) / 960,
        "after_push_mm": 5.0,
        "through_release_mm": 21.0,
    }
    assert set(data) == set(expected)
    for key, v in expected.items():
        np.testing.assert_allclose(data[key], [v, 0], rtol=0, atol=1e-10)
    force[0, 1, 0] = THRESHOLD_N
    data = signals(force[0], velocity[0], substeps=factor)
    assert data["index_mm"] == pytest.approx(16.0 - 0.1 * 2 / factor)
    assert data["pair_loaded_ms"] == 240.0 - 2 / factor


def test_slip_rejects_partial_or_corrupt_measurements():
    from g1_fine_slip import signals

    from embodiedforge.basketball.finger_loads import RISE
    from embodiedforge.basketball.motion import CUP_END

    n = (CUP_END - RISE.start) * 4
    force = np.ones((n, 2))
    velocity = np.zeros((*force.shape, 3))
    for f in (1, True, 2.0, 3, 0):
        with pytest.raises(ValueError, match="physics step"):
            signals(force, velocity, substeps=f)
    for x, v in [
        (force, velocity[:-1]),
        (force[:-1], velocity[:-1]),
        (-force, velocity),
        (force * np.nan, velocity),
        (force, velocity + np.inf),
        (force[:, :1], velocity[:, :1]),
    ]:
        with pytest.raises(ValueError, match="complete lift"):
            signals(x, v, substeps=4)


def test_polygonal_rim_clearance_gradient_matches_independent_replay():
    from g1_fine_flight import clearance

    from embodiedforge.basketball.replay import swept_clearance
    from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT

    times = DT * np.arange(-60, 61)

    def reference(z, r):
        fall = np.sqrt(2 * GRAVITY * (z[4] - RIM_HEIGHT))
        xy = z[:2] + times[:, None] * z[2:4]
        height = RIM_HEIGHT - times * (fall + 0.5 * GRAVITY * times)
        return swept_clearance(np.column_stack((xy, height)), ball_radius=r)

    rng = np.random.default_rng(462713)
    margin = []
    for _ in range(20):
        r = rng.uniform(0.118, 0.122)
        z = rng.uniform(
            [-0.09, -0.058, 1.9, -0.23, 3.24], [0.07, 0.043, 4.31, 0.29, 3.94]
        )
        value, derivative = clearance(z[:2], z[2:4], z[4], r)
        margin.append(value)
        assert value == pytest.approx(reference(z, r), abs=2.0e-14)
        h = 1.0e-8
        numeric = np.array(
            [
                (reference(z + h * d, r) - reference(z - h * d, r)) / (2 * h)
                for d in np.eye(5)
            ]
        )
        np.testing.assert_allclose(derivative, numeric, rtol=1.0e-6, atol=5.0e-8)
    assert min(margin) < 0 < max(margin)
    with pytest.raises(ValueError, match="descending"):
        clearance(z[:2], z[2:4], RIM_HEIGHT, r)
    with pytest.raises(ValueError, match="finite"):
        clearance(z[:2], np.array([np.inf, 0.0]), z[4], r)


def traction_module():
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import g1_fine_traction as apg

    return apg


def test_free_directions_fix_only_samples_at_the_actuator_envelope():
    apg = traction_module()
    vals = np.zeros((apg.STOP, 14))
    basis = apg.make_basis(vals)
    u = np.zeros((apg.STEPS, 29))
    assert apg.free_directions(vals, u, basis) is None
    # Same joint, two independent rows of the smooth spline.
    vals[0, 12] = 0.04995
    vals[25, 12] = -0.10496
    allowed = apg.free_directions(vals, u, basis)
    assert allowed.shape == (basis.shape[2], basis.shape[2] - 2)
    step = basis @ allowed
    assert abs(step[[0, 25], 27]).max() < 1e-12
    assert abs(step[16, 27]).max() > 0.1


def test_release_step_opens_only_for_an_improving_rim_deficit():
    allowed = traction_module().crossing_step_allowed
    before = dict(max_mm=0.0, worst_mm=-5.1, risk=1)
    step = dict(max_mm=5.4, avg_mm=1.8, worst_mm=-0.85, risk=1)
    assert allowed(before, step, finish=True)
    assert not allowed(before, step, finish=False)
    for k, value in (("max_mm", 6.2), ("avg_mm", 2.36), ("worst_mm", -5.2)):
        assert not allowed(before, {**step, k: value}, finish=True)
    retry = dict(max_mm=6.2, worst_mm=-7.3, risk=1)
    assert not allowed(retry, {**step, "max_mm": 6.6}, finish=True)
    clean = dict(max_mm=0.0, worst_mm=2.0, risk=0)
    assert not allowed(clean, step, finish=True)
    for finish in (True, False):
        assert allowed(clean, {**clean, "max_mm": 3.7, "avg_mm": 1.8}, finish=finish)


def test_finish_preserves_a_corrected_rim_crossing():
    allowed = traction_module().crossing_step_allowed
    # Both updates are inside the drift limits. The at-risk throw had failed
    # before training, so checking only new violations against the reset misses it.
    corrected = dict(max_mm=6.293, worst_mm=0.0011, risk=0)
    slipped = dict(max_mm=6.067, avg_mm=1.811, worst_mm=-0.0147, risk=1)
    assert not allowed(corrected, slipped, finish=True)
    assert allowed(corrected, slipped, finish=False)
    assert allowed(slipped, {**corrected, "avg_mm": 1.772}, finish=True)


def test_joint_pulse_respects_the_last_sensor_window_and_handoff_envelope():
    apg = traction_module()
    initial = np.zeros((apg.STOP, 14))
    B = apg.make_basis(initial)
    assert apg.FIRST == grip.READOUT + 1
    assert apg.PREFIX == 7 and B.shape[:2] == (91, 29)
    wave = B @ np.random.default_rng(77).normal(size=B.shape[-1], scale=0.001)
    apg.validate(wave, initial)
    assert wave[: apg.PREFIX].any() and wave[apg.PREFIX :].any()
    for tick, motor in [(1, 24), (58, 26), (19, 14), (0, 19), (apg.STOP - 1, 25)]:
        changed = wave.copy()
        changed[tick, motor] = 0.001
        with pytest.raises(ValueError, match="actuator"):
            apg.validate(changed, initial)
    for tick, threshold in [(0, 0.05), (apg.PREFIX, 0.105)]:
        changed = initial.copy()
        changed[tick, 7] = threshold
        bad = wave.copy()
        bad[tick, 22] = 0.004
        with pytest.raises(ValueError, match="envelope"):
            apg.validate(bad, changed)


@pytest.mark.parametrize("factor", [2, 4])
def test_sliding_loss_differentiates_impulse_and_material_velocity(factor):
    from types import SimpleNamespace

    apg = traction_module()
    rng = np.random.default_rng(749036)
    p = rng.uniform(0.04, 25.0, size=(47 * factor, 2, 3))
    v = rng.normal(scale=0.108, size=(*p.shape, 3))
    dp = rng.normal(scale=0.5, size=(*p.shape, 3))
    dv = rng.normal(scale=0.065, size=(*v.shape, 3))
    # Independent load, velocity and joint perturbations.
    dp[..., 0] = 0
    dp[..., 1] = np.linalg.norm(v, axis=-1)
    dv[..., 1] = 0
    jac = SimpleNamespace(tip_normal_n=dp, slip_m_s=dv)

    def evaluate(x):
        series = SimpleNamespace(tip_normal_n=p + dp @ x, slip_m_s=v + dv @ x)
        cost = apg.Local(3)
        apg.add_sliding(cost, series, jac, factor, slice(None), 0.94, (4.8, 0.08, 0.14))
        return cost

    h = 1.0e-5
    native = np.array(
        [(evaluate(h * d).loss - evaluate(-h * d).loss) / (2 * h) for d in np.eye(3)]
    )
    analytic = evaluate(np.zeros(3)).derivative()
    assert np.all(abs(native) > 1.0)
    np.testing.assert_allclose(analytic, native, rtol=3.0e-7, atol=0.001)


def test_zero_pulse_still_keeps_both_sides_of_a_slew_limit():
    apg = traction_module()
    model = apg.Local(2)
    apg.symmetric(model, np.zeros(2), 0.017, 0.0001, np.eye(2))
    model.add(np.array([-0.1, 0.1]), 0.01, np.eye(2))
    update, _ = model.solve(1.0e-4)
    assert 0.01699 < update[0] < 0.01702
    np.testing.assert_allclose(update[0], -update[1], rtol=1.0e-10)


def test_unloading_uses_previous_force_and_next_gap_even_at_zero_load():
    apg = traction_module()
    # Only the second-to-third sample transitions from no measured
    # guide load to overlapping rubber. A single fingertip remains close.
    force = np.array([0.23, 0.0, 0.19, 0.017])
    gaps = np.array([[0.0, 0.0], [-0.01, -0.08], [-0.05, 0.09], [0.0, 0.0]]) * 0.001
    dp = np.zeros((4, 4))
    dp[1, 0] = 0.084
    dx = np.zeros((4, 2, 4))
    dx[2, 0, 1] = 4e-5
    dx[1, :, 2] = 4e-5
    dx[2, 1, 3] = 4e-5

    def cost(x):
        z = apg.Local(4)
        apg.unload_penalty(z, force + dp @ x, dp, gaps + dx @ x, dx)
        return z

    start = cost(np.zeros(4))
    dv = start.derivative()
    assert start.loss > 0 and dv[0] < 0 and dv[1] < 0
    np.testing.assert_array_equal(dv[2:], 0.0)
    h = 1.0e-5
    native = [(cost(h * u).loss - cost(-h * u).loss) / (2 * h) for u in np.eye(4)]
    np.testing.assert_allclose(native, dv, rtol=3e-8)
    force[1] = 0.2
    assert cost(np.zeros(4)).loss == 0
    force[1] = 0.0
    gaps[2, 0] = 0.00008
    assert cost(np.zeros(4)).loss == 0


@pytest.mark.parametrize("factor", [2, 4])
def test_arena_slip_uses_motor_delay_and_fingertip_order(factor):
    from types import SimpleNamespace

    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    import audit_g1_fine_arena as arena

    from embodiedforge.basketball.hand_geometry import TIPS

    q = 7
    t = (arena.RISE.start + q) * factor
    n = (arena.CUP_END + q) * factor
    load = np.zeros((n, 2, len(TIPS)))
    load[t, 1, list(TIPS).index("index")] = 10.0
    load[t + factor, 1, list(TIPS).index("middle")] = 3.0
    vel = np.zeros((n, 2, 3))
    vel[t, 0, 1] = 0.17
    vel[t + factor, 1, 2] = -0.091
    vel[t - 1, :, 0] = 12
    load[t - 1] = 3
    rec = SimpleNamespace(distal_n=load, right_slip_m_s=vel)
    signal = arena.measured(rec, q, factor)
    assert signal["index_mm"] == pytest.approx(0.17 * 2 / factor)
    assert signal["middle_mm"] == pytest.approx(0.091 * 2 / factor)
    assert signal["speed_mm_s"] == pytest.approx((170 * 10 + 91 * 3) / 13)
    assert signal["pair_loaded_ms"] == 0.0
    with pytest.raises(ValueError, match="fine-clock"):
        arena.measured(rec, True, factor)


def test_native_contact_review_keeps_absence_separate_from_zero_and_matches_every_digit():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    import audit_g1_fine_arena as arena
    from review_g1_fine_shot import hands_data

    from embodiedforge.basketball.hand_geometry import REGIONS

    n = arena.HAND_SAMPLES
    t = arena.RISE.start * 4
    tip = REGIONS.index("index")
    little = REGIONS.index("little")
    data = {
        "distal": np.zeros((1, n, 2, 5)),
        "tangent": np.zeros((1, n, 2, 3)),
        "hands": np.zeros((1, n, 2)),
        "proximal": np.zeros((1, n, 2, 2)),
        "force": np.zeros((1, n, 2, 3)),
        "inferred": np.zeros((1, n, 3)),
    }
    data["distal"][0, t - 1 : t + 1, 1, tip] = 4.0
    data["distal"][0, t, 0, little] = 0.06
    data["tangent"][0, t - 1 : t + 1, 0, 1] = 0.3
    data["tangent"][0, t, 1, 2] = 3.7
    p = np.array(
        [
            [(t - 1) * 0.5, 1, tip, 4, -0.03, -0.02],
            [t * 0.5, 0, little, 0.06, 0.012, 0.0],
            [t * 0.5, 1, tip, 4, -0.04, -0.035],
        ]
    )
    metrics = arena.contact_gaps(p, {})
    assert (
        metrics["samples"],
        metrics["visible_gaps"],
        metrics["positive_collider"],
    ) == (3, 1, 0)
    shot = {"slip": {"through_release_mm": 0.15}}
    rows = hands_data(data, 0, p, shot)
    assert rows[t][3:5] == [4.0, 0.0]
    assert rows[t][17:21] == [0.06, 0.0, 0.0, 0.0]
    assert rows[t][15:17] == [0.0, 0.0]
    assert rows[t + 1][15:17] == [0.15, 0.0]
    assert rows[t][27:29] == [0.012, 0.0]
    assert rows[t][31:33] == [-0.04, -0.035]
    assert rows[t + 1][21:] == [None] * 20
    with pytest.raises(AssertionError):
        hands_data(data, 0, p[:-1], shot)
    for broken in (p[::-1], p[:0], p * np.nan):
        with pytest.raises(ValueError):
            arena.contact_gaps(broken, {})


def _example_arena_recording():
    from copy import deepcopy

    import audit_g1_fine_arena as arena

    history = [
        dict(
            trial={"delay": 3, "spot": {"name": s.name}},
            shot=dict(
                commands_sha256=f"{2 * n:064x}",
                states_sha256=f"{2 * n + 1:064x}",
                made=True,
                swish=n % 2 == 1,
                net={"cleared_below_net": True},
            ),
        )
        for n, s in enumerate(arena.SPOTS)
    ]
    rows = {
        f"q3_s{f}": dict(
            integration_us=2000 // f, delay_ticks=3, shots=deepcopy(history)
        )
        for f in (2, 4)
    }
    full = dict(
        kind="g1-fine-arena",
        simulation_only=True,
        control_period_us=2000,
        frozen="a" * 64,
        records=rows,
    )
    return full


def test_local_video_review_matches_the_packaged_graphs_and_playback(tmp_path):
    import hashlib
    import json
    from zipfile import ZipFile

    import audit_g1_fine_arena as arena
    from review_g1_fine_shot import runtime_info

    model = b"recorded model"
    manifest = b"simulation manifest"
    doc = _example_arena_recording()
    doc["frozen"] = hashlib.sha256(model).hexdigest()
    doc["source"] = {"manifest.json": hashlib.sha256(manifest).hexdigest()}
    assert runtime_info(tmp_path, doc) is None
    path = tmp_path / "EmbodiedForge-G1-Shot-linux-x86_64-py312.zip"
    with ZipFile(path, "w") as z:
        z.writestr(path.stem + "/reference.json", json.dumps(arena.fingerprints(doc)))
        z.writestr(path.stem + "/frozen.json", model)
        z.writestr(path.stem + "/deploy/manifest.json", manifest)
    assert runtime_info(tmp_path, doc)["checked"] == 0
    replay = tmp_path / "check" / "run.json"
    replay.parent.mkdir()
    replay.write_text(json.dumps(doc))
    bundle = runtime_info(tmp_path, doc)
    assert bundle["checked"] == 2 * len(arena.SPOTS)
    assert bundle["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Unmatched portable"):
        runtime_info(tmp_path, dict(doc, source={"manifest.json": "c" * 64}))
    replay.write_text(json.dumps({**doc, "frozen": "d" * 64}))
    with pytest.raises(ValueError, match="changed offline"):
        runtime_info(tmp_path, doc)


def test_offline_fingerprints_match_subsets_and_reject_dropped_or_changed_samples():
    from copy import deepcopy

    import audit_g1_fine_arena as arena

    full = _example_arena_recording()
    reference = arena.fingerprints(full)
    subset = deepcopy(full)
    subset["records"].pop("q3_s2")
    arena.check_reference(subset, reference)
    with pytest.raises(ValueError, match="Missing reference clock"):
        arena.check_reference(full, arena.fingerprints(subset))
    with pytest.raises(ValueError, match="different frozen"):
        arena.check_reference({**subset, "frozen": "b" * 64}, reference)
    data = subset["records"]["q3_s4"]
    data["shots"][-1]["shot"]["states_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="states"):
        arena.check_reference(subset, reference)
    data["shots"].pop()
    with pytest.raises(ValueError):
        arena.fingerprints(subset)


@pytest.mark.parametrize("factor", [2, 4])
def test_guide_touch_preserves_short_returns_and_exact_boundary_samples(factor):
    from audit_g1_fine_handoff import arena, contact_runs

    from embodiedforge.basketball.hand_geometry import REGIONS

    x = np.zeros((6, len(REGIONS)))
    x[0, 0] = 0.3
    x[1, 0] = 1.0
    x[1, 1] = 0.4
    x[2, 0] = arena.court.EPS_N
    x[3, 2] = 0.00036
    x[-1, 1] = 0.0002
    start = 220 * factor
    times = contact_runs(x, factor, start)
    w = 2.0 / factor
    assert len(times) == 3 and times[0]["start_ms"] == 440.0
    assert times[0]["free_before_ms"] is None
    assert times[0]["peak_n"] == pytest.approx(1.4)
    assert times[0]["normal_integral_ns"] == pytest.approx(1.7 * w / 1000)
    assert times[1]["start_ms"] == 440 + 3 * w
    assert times[1]["duration_ms"] == times[1]["free_before_ms"] == w
    assert times[1]["peak_by_region_n"][REGIONS[2]] == 0.00036
    assert times[2]["stop_ms"] == 440 + 6 * w
    assert contact_runs(np.zeros_like(x), factor, start) == []
    with pytest.raises(ValueError):
        contact_runs(-x, factor, start)
    with pytest.raises(ValueError):
        contact_runs(x, 1, start)


@pytest.mark.parametrize("factor", [2, 4])
def test_force_limits_match_incoming_finger_and_include_the_queue(factor):
    from audit_g1_fine_handoff import limiting_tips

    from embodiedforge.basketball.finger_loads import SUPPORT, hold_signals
    from embodiedforge.basketball.hand_geometry import REGIONS
    from embodiedforge.basketball.scene import SIDES

    delay = 3
    loads = np.full(((300 + delay) * factor, 2, len(REGIONS) - 1), 2.0)
    loads[(100 + delay) * factor + 1, SIDES.index("left"), REGIONS.index("ring")] = 0.08
    loads[(190 + delay) * factor, SIDES.index("right"), REGIONS.index("index")] = 0.21
    ordered = loads[delay * factor :, :, [REGIONS.index(k) for k in SUPPORT]]
    h = hold_signals(ordered, substeps=factor)
    stats = limiting_tips(loads, factor, delay, h)
    assert stats["six_weakest_ms"] == 206 + 2 / factor
    assert (stats["six_side"], stats["six_digit"]) == ("left", "ring")
    assert stats["pair_weakest_ms"] == 386 and stats["pair_digit"] == "index"
    assert stats["pair_loads_n"] == [0.21, 2.0]
    with pytest.raises(AssertionError):
        limiting_tips(loads, factor, delay, {**h, "six_n": 0.81})


def test_queue_effect_tracks_exact_resets_and_rejects_changes_at_the_same_delay():
    from review_g1_fine_shot import alternate_queues, queue_effect

    fields = (
        "queue",
        "guard_n",
        "guard_mm",
        "shell_mm",
        "six_n",
        "pair_n",
        "foot_n",
        "arm_mm",
        "demand",
        "speed",
        "swept_mm",
        "guide_recontacts",
    )
    scores = np.ones((1, 4), dtype=[(k, "<f8") for k in fields])
    for name in ("guard_n", "guide_recontacts", "speed", "demand"):
        scores[name] = 0
    scores["queue"] = [0, 3, 9, 10]
    scores["six_n"] = [0.05, 1, 0.07, 1]
    fixed = scores.copy()
    fixed["queue"] = 3
    fixed["six_n"] = [1, 1, 0.08, 0.03]
    motion = np.zeros(scores.shape, dtype=[("through_release_mm", "<f8")])
    changed = motion.copy()
    changed["through_release_mm"][0, 0] = 1.2
    a = queue_effect((scores, motion), (fixed, changed))
    assert a["all"] == dict(before=2, after=2, both=1, resolved=1, added=1)
    assert a["by_delay"][0]["resolved"] == 1
    assert a["by_delay"][3]["n"] == 1
    assert a["by_delay"][9]["both"] == 1
    assert a["by_delay"][10]["added"] == 1
    left = dict(index=0, slot=0)
    right = dict(index=0, slot=2)
    tests = [dict(evidence=dict(rows=[case])) for case in [left, right]]
    alternate_queues(
        tests, [[(scores, motion)] * 2, [(fixed, motion), (fixed, changed)]]
    )
    assert [row["slip"] for row in left["other"]] == [0, 1.2]
    assert left["other"][0]["flags"] == []
    assert left["other"][1]["ms"] == 6
    assert right["other"][0]["ms"] == 18
    assert right["other"][0]["flags"] == ["weak_six"]
    assert right["other"][0]["six"] == 0.07
    assert "swish" not in right["other"][0]

    changed["through_release_mm"][0, 1] = 0.07
    with pytest.raises(AssertionError):
        queue_effect((scores, motion), (fixed, changed))
    with pytest.raises(ValueError):
        queue_effect((scores, motion), (scores, motion))
    # Even a small difference in the raw score cannot change the verdict.
    fixed["pair_n"][0, 1] = 0.1
    scores["pair_n"][0, 1] = 0.1000000001
    with pytest.raises(AssertionError):
        queue_effect((scores, motion), (fixed, motion))


def test_curve_overlay_requires_the_same_controller_court_clock_and_reset():
    from review_g1_fine_shot import check_origin

    before = {"frozen": "teacher", "source": {"court.xml": "abc"}}
    after = {"frozen": "new", "source": {"court.xml": "abc"}}
    info = {"shots": [{"trial": {"spot": 1}}], "integration_us": 500, "delay_ticks": 0}
    states = np.zeros((1, 2, 43))
    reference = states.copy()
    reference[:, 1, 0] = 0.1  # Same reset, different motion.
    check_origin(before, after, "teacher", info, states, info, reference)
    cases = [
        (before, after, "different", info, reference),
        (
            before,
            {**after, "source": {"court.xml": "other"}},
            "teacher",
            info,
            reference,
        ),
        (before, after, "teacher", {**info, "delay_ticks": 1}, reference),
        (before, after, "teacher", {**info, "integration_us": 1000}, reference),
        (
            before,
            after,
            "teacher",
            {**info, "shots": [{"trial": {"spot": 2}}]},
            reference,
        ),
        (before, after, "teacher", info, reference + 1e-12),
        (before, after, "teacher", info, reference[:, :1]),
    ]
    for first, last, parent, other, old in cases:
        with pytest.raises(ValueError, match="different courts or resets"):
            check_origin(first, last, parent, info, states, other, old)


def test_hand_marks_use_native_windows_before_rounding_and_keep_the_digit_order():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from review_g1_fine_shot import contact_marks

    from embodiedforge.basketball.finger_loads import RISE, SUPPORT, hold_signals
    from embodiedforge.basketball.hand_geometry import REGIONS

    tips = np.zeros((1280, 2, 5))
    order = [REGIONS.index(k) for k in SUPPORT]
    start = 260
    tips[start : start + 300, :, order] = 2.0
    tips[start + 119, 0, order[2]] = 0.2222222
    tips[start + 118, 0, order[1]] = 0.2222224
    right = 4 * RISE.start
    tips[right:, 1, order[:2]] = 1.3
    tips[right + 7, 1, order[1]] = 0.2
    hold = hold_signals(tips[:, :, order], substeps=4)
    points = np.array(
        [
            [(start + 118) * 0.5, 0, order[1], 0.2222224, 0.004, -0.01],
            [(right + 7) * 0.5, 1, order[1], 0.2, -0.30, -0.31],
        ]
    )
    marks = contact_marks(tips, points, hold)
    assert marks["support"] == [start, start + 300]
    assert marks["pushing"] == [right, 1040]
    assert marks["six"] == [start + 119, 2]
    assert marks["pair"] == [right + 7, 6]
    assert marks["shallow"] == [start + 118, 1]
    assert marks["deep"] == [right + 7, 6]
    with pytest.raises(AssertionError):
        contact_marks(tips, points, {**hold, "pair_tick": 0})


def test_repeated_native_reset_counts_once_and_distinct_substep_seeds_stay_separate():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from compare_g1_fine_traction import profile_indices

    a = ("additional", 0, "train", "substep", 162155, 2)
    b = ("additional", 1, "train", "substep", 162156, 4)
    c = ("bridge", 2, "train", "diagonal", 123, 2)
    d = ("bridge", 3, "train", "diagonal", 123, 4)
    assert list(profile_indices([a, b, c, d]).values()) == [[0], [1], [2, 3]]
    for keys in (
        [a, b, d],
        [a, a, b, c, d],
        [a, b, c, d, d],
        [a, b, c, d, ("new", 4, "validation", "substep", 100, 2)],
    ):
        with pytest.raises(ValueError, match="contact clocks"):
            profile_indices(keys)


def test_film_selects_both_tails_without_duplicating_identical_worst_resets():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("PIL")
    import render_g1_fine_pairs as pairs

    a = np.zeros((2, 3), dtype=[(k, float) for k, *_ in pairs.CRITERIA])
    b = a.copy()
    a["pair_n"][1, 1] = -0.1
    b["pair_n"][0, 2] = -0.1
    a["guide_return_peak_n"][0, 1] = 0.45
    b["pair_travel_mm"][1, 2] = 19.0
    chosen = list(pairs.extremes((a, b)))
    assert [r for r in chosen if r[0] == "pair_n"] == [
        ("pair_n", 1, 1, [0]),
        ("pair_n", 0, 2, [1]),
    ]
    assert [r for r in chosen if r[0] == "shell_mm"] == [("shell_mm", 0, 0, [0, 1])]
    assert [r for r in chosen if r[0] == "guide_return_peak_n"] == [
        ("guide_return_peak_n", 0, 1, [0])
    ]
    assert ("pair_travel_mm", 1, 2, [1]) in chosen
    b["pair_n"][1, 2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite score"):
        list(pairs.extremes((a, b)))


@pytest.mark.parametrize("f", [2, 4])
def test_paired_replay_marks_same_incoming_pose_and_supporting_digit(f):
    from types import SimpleNamespace

    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("PIL")
    import render_g1_fine_pairs as pairs

    from embodiedforge.basketball.hand_geometry import TIPS

    queue = 9
    start = 52 + 1 / f
    n = (pairs.CUP_END + queue) * f
    trace = SimpleNamespace(
        distal_n=np.ones((n, 2, len(TIPS))),
        right_slip_m_s=np.zeros((n, 2, 3)),
        regions=np.zeros((n, 2, len(pairs.REGIONS))),
    )
    sixth = int((start + queue + 75) * f) - 1
    trace.distal_n[sixth, 0, list(TIPS).index("ring")] = 0.08
    pair = (queue + 220) * f + 1
    trace.distal_n[pair, 1, list(TIPS).index("index")] = 0.09
    trace.right_slip_m_s[pair, 0, 1] = 3.0
    trace.right_slip_m_s[pair - 1, 1, 1] = 0.44
    guide = (queue + pairs.START) * f
    trace.regions[guide : guide + 5, 0, 0] = 12.0
    trace.regions[guide + 6, 0, 1:3] = [0.004, 0.012]
    row = {
        "queue": queue,
        "six_start_tick": start,
        "six_n": 0.08,
        "pair_n": 0.09,
        "pair_travel_mm": 0.44 * 2 / f,
        "guide_return_peak_n": 0.016,
        "shell_tick": 104 + 1 / f,
        "left_shell_mm": 0.8,
        "right_shell_mm": 0.1,
        "shell_mm": 0.1,
    }
    for k, expect in {
        "six_n": (sixth, 0, "ring"),
        "pair_n": (pair, 1, "index"),
        "pair_travel_mm": (pair - 1, 1, "middle"),
        "guide_return_peak_n": (guide + 6, 0, None),
        "shell_mm": ((queue + 104) * f + 1, 1, None),
    }.items():
        assert pairs.marker(trace, row, k, f) == expect
    trace.regions[guide + 6] = 0.0
    with pytest.raises(ValueError, match="Missing return"):
        pairs.marker(trace, row, "guide_return_peak_n", f)


def test_inspector_capsule_uses_both_ends_the_barrel_and_a_sphere():
    pytest.importorskip("scipy")
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from g1_fine_hand import collider_mm

    a, b = [0.12, -0.06, 0.03], [0.12, -0.046, 0.03]
    points = np.array(
        [
            [[0.12, -0.183, 0.03], [0.12, -0.053, 0.155]],
            [[0.12, 0.080, 0.03], [-0.004, -0.052, 0.03]],
        ]
    )
    values = collider_mm(points, [a, b, 0.004, 1], 0.12)
    np.testing.assert_allclose(values, [[-1, 1], [2, 0]], atol=1e-12)
    np.testing.assert_allclose(
        values, collider_mm(points, [b, a, 0.004, 1], 0.12), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        collider_mm(points, [a, a, 0.004, 1], 0.12),
        (np.linalg.norm(points - a, axis=-1) - 0.124) * 1000,
        atol=1e-12,
    )


def test_paired_page_checks_both_clocks_and_the_original_warning_union():
    import json

    import compare_g1_fine_traction as study
    import g1_fine_slip as slip
    from review_g1_fine_shot import paired_evidence

    keys = [("new", i, "validation", "near", 5, f) for i, f in enumerate((2, 4))]
    extra = (
        "queue",
        "guard_n",
        "guard_mm",
        "foot_n",
        "arm_mm",
        "speed",
        "guide_recontacts",
        "six_longest_ms",
        "pair_missing_ms",
    )
    scores = np.ones((2, 1), dtype=[(k, "<f8") for k in study.SCORES + extra])
    for name in ("guide_recontacts", "speed", "demand", "guard_n", "pair_missing_ms"):
        scores[name] = 0
    old = scores.copy()
    old["shell_mm"][0, 0] = -0.01
    motion = np.ones((2, 1), dtype=[(k, "<f8") for k in slip.METRICS])
    motion["share"] = 0.4
    motion["pair_loaded_ms"] = 240
    prior = motion.copy()
    prior["through_release_mm"][1] = 3
    batch = [(old, prior), (scores, motion)]
    summary, affected = study.compare(keys, *batch)
    arena = {}
    for name in ("before", "after"):
        h = dict(six_n=1.0, pair_n=1.0, six_longest_ms=1.0, pair_missing_ms=0.0)
        arena[name] = dict(
            hold=h,
            guide_recontacts=0,
            free_radial_cm=0.1,
            slip={k: float(motion[k][0, 0]) for k in slip.METRICS},
            made=True,
            swish=True,
            rim_contact=False,
            board_contact=False,
            clearance_lower_mm=4.0,
            net={"cleared_below_net": True},
            surface=dict(
                samples=722,
                visible_gaps=0,
                positive_collider=0,
                visible_gap_mm=[-1.2, -0.1],
                collider_gap_mm=[-1.15, -0.03],
            ),
        )
    affected[0]["arena"] = arena
    summary["warning_court"] = {
        k: dict(
            shots=1,
            made=1,
            swishes=1,
            cleared_net=1,
            contact=dict(samples=722, visible_gaps=0, positive_collider=0),
        )
        for k in arena
    }
    comparison = json.loads(json.dumps(dict(summary=summary, affected=affected)))
    result = paired_evidence(comparison, keys, batch)
    assert result["reduced"] == 1
    assert result["rows"][0]["flags"] == [["shell_touch"], []]
    saved = comparison["affected"][0]
    saved["slot"] = 3
    with pytest.raises(ValueError, match="Unmatched warning"):
        paired_evidence(comparison, keys, batch)
    saved["slot"] = 0
    saved["arena"]["before"]["hold"]["pair_n"] = 0.5
    with pytest.raises(ValueError, match="Wrong hand sample"):
        paired_evidence(comparison, keys, batch)
    saved["arena"]["before"]["hold"]["pair_n"] = 1.0
    saved["arena"]["after"]["clearance_lower_mm"] = -0.002
    with pytest.raises(ValueError, match="Inconsistent court clearance"):
        paired_evidence(comparison, keys, batch)
    saved["arena"]["after"]["clearance_lower_mm"] = 4.0
    saved["arena"]["after"]["surface"]["positive_collider"] = 1
    with pytest.raises(ValueError, match="Changed court"):
        paired_evidence(comparison, keys, batch)
