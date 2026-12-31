"""Causality, alignment and paired pressure checks for the fixed-hand G1."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_long_queue_pulse_uses_only_the_two_prepared_windows():
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.wrist_clearance import WristClearance

    actor = SimpleNamespace(
        base=torch.zeros(1, dtype=torch.double), support_window=grip.PREPARED_SUPPORT
    )
    gate = WristClearance(actor)
    gate.enable_delayed()
    gate.requires_grad_(False)
    gate.queue[1] = 1.0
    x = torch.zeros((5, grip.WIDTH), dtype=torch.double)
    x[:, 0] = x.new_tensor([1.0, 9.33, 9.47, 9.61, 10.0]) * 0.001
    x[:, 30:] = torch.nan
    baseline = gate.support_delta(x)
    gate.delayed.pulse[30, 7] = 0.017
    change = gate.support_delta(x) - baseline
    assert torch.isfinite(change).all()
    assert torch.count_nonzero(change) == 3
    torch.testing.assert_close(
        change[:, 38, 22], x.new_tensor([0.0, 0.0, 0.0085, 0.017, 0.017])
    )
    gate.validate()
    for t, bad in ((0, 0.000001), (-6, -1e-5), (-1, 0.012), (54, -0.040001)):
        gate.delayed.pulse[t, 0] = bad
        with pytest.raises(ValueError, match="long-queue"):
            gate.validate()
        gate.delayed.pulse[t, 0] = 0.0
    gate.delayed.launch[0, 0] = torch.inf
    with pytest.raises(ValueError, match="Nonfinite"):
        gate.validate()


def test_delay_calibration_keeps_prefix_and_inactive_values_exact():
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.wrist_clearance import DelayedPickup

    class Port:
        reference_codes = torch.zeros((1, grip.WIDTH), dtype=torch.double)

    raw = torch.full((3, grip.WIDTH), 1.4e-7, dtype=torch.double)
    gate = DelayedPickup(raw).requires_grad_(False)
    gate.lift[0, 0] = 0.121
    gate.launch[0, 0] = -0.251
    gate.launch[0, 5] = 4.0
    queues = raw.new_tensor([[9.0], [9.47], [10.0]])
    for launch, width in ((False, grip.EARLY_WIDTH), (True, grip.WIDTH)):
        a = raw[:, :width]
        y = gate.reading(Port(), a, queues, launch=launch)
        assert torch.equal(y[0], a[0])
        assert torch.equal(y[:, :45], a[:, :45])
        assert y[2, 45].item() == pytest.approx(
            0.000251 if launch else -0.000121, abs=1e-12
        )
        assert y[2, 50].item() == pytest.approx(-0.003 if launch else 0.0, abs=1e-12)
        # The input is first quantized by the actor, then the restored
        # absolute angle goes through the same float32 encoder port.
        angle = np.float32((125.5 if launch else -60.5) / 1e6)
        code = np.rint(angle * np.float32(1e6))
        assert y[1, 45].item() == pytest.approx(float(code) * 1e-6, abs=1e-12)


def test_section_measures_the_stl_and_collider_on_the_same_ray():
    mj = pytest.importorskip("mujoco", minversion="3.10")
    from itertools import product

    from g1_finger_section import profile, vantage

    vertices = " ".join(
        str(x) for corner in product((-0.004, 0.004), repeat=3) for x in corner
    )
    model = mj.MjModel.from_xml_string(f"""
      <mujoco>
        <asset><mesh name="right_rubber_hand" vertex="{vertices}"/></asset>
        <worldbody>
          <body name="right_wrist_yaw_link">
            <geom type="mesh" mesh="right_rubber_hand"/>
            <geom name="right_index_contact" type="capsule" size=".0035 .002"/>
            <geom name="right_hand_collision" type="sphere" size=".0035" pos=".025 0 0"/>
          </body>
          <body pos="0 .1234 0">
            <freejoint/>
            <geom type="sphere" name="ball" size=".12"/>
          </body>
        </worldbody>
      </mujoco>""")
    data = mj.MjData(model)
    axes = []
    for mm in (0.0, 1.0, 15.0):
        data.qpos[1] = 0.1234 + mm / 1000
        mj.mj_forward(model, data)
        sample = profile(model, data, "right", "index", samples=33, loaded=mm == 0)
        assert sample.visible_mm == pytest.approx(mm - 0.60, abs=1e-5)
        assert sample.collider_mm == pytest.approx(mm - 0.10, abs=1e-5)
        assert sample.ball[16] == pytest.approx(0.0)
        assert np.isnan(sample.shell[0])
        assert np.isnan(sample.tip[-1])
        assert sample.shell[16] == pytest.approx(sample.visible_mm)
        larger = profile(
            model,
            data,
            "right",
            "index",
            samples=33,
            loaded=mm == 0,
            radius_offset_mm=0.1,
        )
        assert larger.collider_mm == pytest.approx(sample.collider_mm - 0.1)
        np.testing.assert_array_equal(larger.shell, sample.shell)
        assert model.geom("right_index_contact").size[0] == 0.0035
        _, forward, up, _ = vantage(model, data)
        assert abs(forward @ up) < 1e-12
        axes.append(forward)
    assert np.min(np.diff(axes, axis=0) @ axes[0]) > -0.05
    with pytest.raises(ValueError, match="central ray"):
        profile(model, data, "right", "index", samples=12)


def test_motion_consistency_checks_reject_relabelled_force_or_clock():
    pytest.importorskip("mujoco", minversion="3.10")
    from evaluate_g1_fine_traction import check_motion
    from g1_fine_grip_cases import _check_ticks
    from g1_fine_slip import METRICS

    motion = np.zeros((2, 3), dtype=[(k, "<f8") for k in METRICS])
    scores = np.zeros_like(
        motion,
        dtype=[
            (k, "<f8")
            for k in (
                "pair_missing_ms",
                "peak_tip_n",
                "pair_speed_mm_s",
                "pair_travel_mm",
            )
        ],
    )
    scores["pair_travel_mm"] = 18
    scores["peak_tip_n"] = 31
    motion["pair_loaded_ms"] = 240
    motion["middle_mm"] = 18
    motion["index_mm"] = 17.2
    motion["through_release_mm"] = 21
    check_motion(motion, scores)
    for name, bad in [
        ("share", 0.51),
        ("speed_mm_s", 0.01),
        ("index_mm", 19),
        ("release_mm", np.nan),
        ("pair_loaded_ms", 239.5),
        ("through_release_mm", 17.99),
        ("pair_peak_n", 31.01),
    ]:
        changed = motion.copy()
        changed[name][1, 0] = bad
        with pytest.raises(ValueError):
            check_motion(changed, scores)
    for q in (None, 0, 3, 10):
        _check_ticks(q)
    for q in (True, False, -1, 3.0, 11):
        with pytest.raises(ValueError, match="motor queue"):
            _check_ticks(q)


def test_two_pulses_mix_convexly_and_ignore_unread_windows():
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.wrist_clearance import WristClearance

    actor = SimpleNamespace(
        base=torch.zeros(1, dtype=torch.double), support_window=grip.PREPARED_SUPPORT
    )
    gate = WristClearance(actor)
    gate.enable_delayed()
    gate.delayed.enable_pressure()
    gate.requires_grad_(False)
    gate.queue[1] = 1.0
    gate.initial[-1].weight.zero_()
    gate.initial[-1].bias.fill_(2.735)
    q = torch.zeros((4, grip.WIDTH), dtype=torch.double)
    q[:, 0] = q.new_tensor([8.0, 9.47, 9.6, 10.0]) * 0.001
    q[:, 30:] = torch.nan
    a = gate.delayed
    a.pulse[20, 1] = 0.014
    a.pressure.pulse[20, 1] = -0.006
    delay, gap = gate.pickup_estimate(q)
    change = a.correction(delay, gap)
    assert torch.isfinite(change).all() and torch.count_nonzero(change) == 4
    torch.testing.assert_close(
        change[:, 28, 16], q.new_tensor([-0.003, 0.0055, 0.014, 0.014])
    )
    lo, hi = a.bounds()
    assert (lo <= change).all() and (hi >= change).all()
    gate.validate()
    for i, val in [(12, 0.001), (118, 0.001), (13, -0.008401)]:
        a.pressure.pulse[i, 3] = val
        with pytest.raises(ValueError, match="pressure"):
            gate.validate()
        a.pressure.pulse[i, 3] = 0
    a.pressure.launch[12, 3] = torch.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        gate.validate()


def test_pickup_alignment_preserves_the_wrist_and_reduces_encoder_shift():
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    from g1_fine_calibration import codes, predict, projection

    rng = np.random.default_rng(853)
    center = rng.integers(-1300000, 1300000, size=195).astype(float)
    base = center[:120] + rng.integers(-1000, 1000, size=(1024, 120))
    amount = rng.uniform(0.1, 1.0, len(base))
    observed = base.copy()
    observed[:, 45:] += np.rint(
        amount[:, None] * (490 + 0.16 * (base[:, 3:4] - center[3]))
    )
    w = projection(observed, base, amount, center, 0.5)
    rows = codes(
        np.stack(
            [
                predict(x * 1e-6, w, a, center)
                for x, a in zip(observed, amount, strict=True)
            ]
        )
    )
    np.testing.assert_array_equal(rows[:, :45], base[:, :45])
    # Compare the fitted response with a direct augmented least-squares
    # solution, independent of the normal equations and fitted intercept.
    design = (
        np.c_[np.ones(len(base)), (observed - center[:120]) / 1000] * amount[:, None]
    )
    ridge = np.diag(np.sqrt(np.r_[1e-8 / 50**2, np.full(120, 0.5)]))
    y = np.r_[(observed[:, 45] - base[:, 45]) / 1000, np.zeros(121)]
    expected = np.linalg.lstsq(np.vstack((design, ridge)), y, rcond=None)[0]
    np.testing.assert_allclose(w[:, 0], expected, rtol=1e-9, atol=1e-12)
    assert abs(rows - base).max() <= 2
    observed[17, 44] += 1
    with pytest.raises(ValueError, match="paired"):
        projection(observed, base, amount, center, 0.5)


def test_pickup_bases_have_quiet_ends_and_no_lower_body_commands():
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from g1_fine_delay import pressure_basis, wrist_basis

    for basis, first, last in ((wrist_basis, 1, 119), (pressure_basis, 13, 117)):
        B = basis()
        assert B.shape[:2] == (126, 29)
        assert not B[:, :15].any()
        mask = np.any(B != 0, axis=(1, 2))
        np.testing.assert_array_equal(np.flatnonzero(mask), np.arange(first, last + 1))


def test_near_approach_is_bounded_at_every_switch_and_has_own_calibration():
    torch = pytest.importorskip("torch")
    from embodiedforge.basketball import grip_history as grip
    from embodiedforge.basketball.wrist_clearance import DelayedPickup

    actor = DelayedPickup(torch.zeros(1, dtype=torch.double))
    actor.enable_pressure()
    actor.enable_near()
    actor.requires_grad_(False)
    actor.pulse[22, 5] = 0.019
    actor.pressure.pulse[22, 5] = -0.004
    actor.near.pulse[22, 5] = 0.007
    actor.near.lift[0, 3] = 0.125
    actor.near.launch[0, 3] = -0.086
    actor.validate()
    queues = torch.tensor(
        [4.0, 5.6, 5.76, 5.92, 7.0, 9.06, 9.2, 9.34, 9.47, 9.6, 10.0],
        dtype=torch.double,
    )
    gaps = queues.new_tensor([-0.32, 0.61, 0.855, 1.1, 2.61, 2.735, 2.86, 3.32])
    delay, gap = (s.reshape(-1, 1) for s in torch.meshgrid(queues, gaps, indexing="ij"))
    long = actor.gain(delay)
    pressure = actor.pressure_gain(long, gap)
    near = actor.near_gain(delay, gap)
    assert torch.count_nonzero(near * (long + pressure)) == 0
    assert torch.all((long + pressure + near) <= 1.0)
    assert torch.count_nonzero(near[(delay < 5.6) | (delay > 9.34)]) == 0
    delta = actor.correction(delay, gap)
    lo, hi = actor.bounds()
    assert torch.all(delta >= lo) and torch.all(delta <= hi)
    torch.testing.assert_close(
        delta[:, 30, 20], (long * 0.019 - pressure * 0.004 + near * 0.007).flatten()
    )
    port = SimpleNamespace(reference_codes=queues.new_zeros((1, grip.WIDTH)))
    for launch, k, value in ((False, grip.EARLY_WIDTH, -125), (True, grip.WIDTH, 86)):
        raw = queues.new_zeros((len(delay), k))
        rec = actor.reading(port, raw, delay, gap=gap, launch=launch)
        torch.testing.assert_close(
            rec[(near[:, 0] == 1), 48],
            torch.full_like(rec[(near[:, 0] == 1), 48], value * 1e-6),
        )
        assert not torch.count_nonzero(rec[near[:, 0] == 0])
    actor.near.pulse[118, 5] = 0.001
    with pytest.raises(ValueError, match="pressure"):
        actor.validate()


def test_delay_fit_rejects_validation_or_reused_windows(tmp_path):
    pytest.importorskip("casadi")
    pytest.importorskip("torch")
    pytest.importorskip("mujoco", minversion="3.10")
    import json

    from fit_g1_fine_delay import selection

    keys = [("profiles", i, "train", "hard", 5, f) for i, f in enumerate((2, 4))]
    items = [[k, [1, 3]] for k in keys]
    f = tmp_path / "windows.json"

    def save(paired):
        f.write_text(json.dumps(dict(pickup=items, paired=paired)))
        return selection(tmp_path, set(keys))

    assert len(save(items)[1]) == 2
    bad = (*keys[1][:2], "validation", *keys[1][3:])
    for z in (
        items[:1],
        items + items,
        items + [[bad, [5]]],
        [items[0], [keys[1], [1, 1]]],
        [items[0], [keys[1], [True]]],
    ):
        with pytest.raises(ValueError):
            save(z)


def test_wrist_reserve_has_local_support_and_no_leg_or_base_command():
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("scipy")
    import g1_fine_delay as pickup

    b = pickup.reserve_basis()
    t = np.arange(b.shape[0]) + pickup.DELAY_START
    assert b.shape[:2] == (pickup.STEPS, 29)
    assert not b[(t <= 63) | (t >= 121)].any()
    assert set(np.flatnonzero(b.any(axis=(0, 2)))) == {20, 21, 22, 23, 24, 25, 27, 28}
    assert (b >= 0).all()
    assert np.allclose(b[(t >= 83) & (t <= 94), 28].sum(axis=1), 1.0)
    rise = pickup.rise_basis()
    assert rise.shape[:2] == (pickup.STEPS, 29)
    assert not rise[(t <= 44) | (t >= 64)].any()
    assert set(np.flatnonzero(rise.any(axis=(0, 2)))) == {18, 19, 20, 21}
    assert (rise >= 0).all()
    assert np.allclose(rise[(t >= 46) & (t <= 49), 21].sum(axis=1), 1.0)
    casing = pickup.shell_basis()
    assert casing.shape[:2] == (pickup.STEPS, 29)
    assert not casing[(t <= 52) | (t >= 125)].any()
    assert not casing[:, :18].any()
    assert np.allclose(casing[(t >= 62) & (t <= 108), 20].sum(axis=1), 1.0)
    entry = pickup.approach_basis()
    assert entry.shape[:2] == (pickup.STEPS, 29)
    assert not entry[(t <= 48) | (t >= 74)].any()
    assert set(np.flatnonzero(entry.any(axis=(0, 2)))) == {18, 20, 21, 25, 27, 28}
    for drive in (21, 28):
        assert np.allclose(entry[(t >= 54) & (t <= 62), drive].sum(axis=1), 1.0)
    transition = pickup.ring_basis()
    assert not transition[(t <= 98) | (t >= 128)].any()
    assert set(np.flatnonzero(transition.any(axis=(0, 2)))) == {
        18,
        19,
        20,
        21,
        25,
        27,
        28,
    }
    assert (transition >= 0).all()
    assert np.allclose(transition[(t >= 106) & (t <= 117), 20].sum(axis=1), 1.0)
    turn = pickup.load_basis()
    assert not turn[(t <= 60) | (t >= 106)].any()
    assert set(np.flatnonzero(turn.any(axis=(0, 2)))) == {18, 20, 21, 25, 27, 28}
    # Dropping the two endpoint splines at each end tapers the command.
    for drive, first, last in ((28, 62, 94), (21, 65, 97)):
        total = turn[:, drive].sum(axis=1)
        np.testing.assert_allclose(
            total[(t >= first) & (t <= last)], 1, atol=1e-12, rtol=0
        )
        assert (np.diff(total[(t >= 60) & (t <= first)]) > 0).all()
        assert (np.diff(total[(t >= last) & (t <= 106)]) < 0).all()
    # Reject extra or invalid stages before allocating any native worlds.
    for name in pickup.MODES:
        for invalid in (0, True, pickup.MAX_STEPS[name] + 1):
            with pytest.raises(ValueError, match="pickup"):
                pickup.fit(None, {"factor": [2, 4]}, None, invalid, name)


def test_recalibration_replays_inputs_and_freezes_only_the_pulses(
    tmp_path, monkeypatch
):
    for package in ("torch", "casadi", "scipy", "mujoco"):
        pytest.importorskip(package)
    import fit_g1_fine_delay as fit

    samples = dict(state=np.array([1.0]), gain=np.array([0.25]))
    monkeypatch.setattr(fit, "samples", lambda *args: samples)
    measured = {k: v.copy() for k, v in samples.items()}
    monkeypatch.setattr(fit, "capture", lambda *args: measured)
    monkeypatch.setattr(fit.apg, "fit", lambda *a: pytest.fail("Unexpected APG fit"))
    file = tmp_path / "recorded.npy"
    waves = np.zeros((3, fit.apg.STEPS, 29))
    waves[-1, 10, 22] = 0.002
    np.save(file, waves)
    np.savez(tmp_path / "alignment.npz", codes=np.array([5]))
    output = tmp_path / "test"

    def align(xml, paired, teacher, actor, pool, mode, pulse, data, remeasure):
        assert paired == [2, 4] and remeasure is True and mode == "delay"
        np.testing.assert_array_equal(data["codes"], [5])
        np.testing.assert_array_equal(pulse, waves[-1])
        return np.array([0.3]), np.array([0.2])

    monkeypatch.setattr(fit.calibration, "alignment", align)
    args = ("delay", tmp_path, output, 2, None, None, None, None, [], [2, 4])
    with pytest.raises(ValueError, match="reproduction mode"):
        fit.run(tmp_path, tmp_path, tmp_path, recalibrate=True, remeasure=True)
    with pytest.raises(ValueError, match="freshly measured"):
        fit.train_mode(*args, False, recorded=file)
    with pytest.raises(ValueError, match="pulse history"):
        fit.validate_waves(waves[:2], 2)
    measured["state"][0] = 2.0
    with pytest.raises(AssertionError):
        fit.train_mode(*args, True, recorded=file)
    assert not output.exists()
    measured["state"][0] = 1.0
    fit.train_mode(*args, True, recorded=file)
    np.testing.assert_array_equal(np.load(output / "pulses.npy"), waves)
    np.testing.assert_array_equal(np.load(output / "lift.npy"), [0.3])
    np.testing.assert_array_equal(np.load(output / "launch.npy"), [0.2])


def test_pickup_replay_covers_each_pulse_and_uses_its_recorded_objective():
    for package in ("torch", "casadi", "scipy", "mujoco"):
        pytest.importorskip(package)
    import audit_g1_fine_updates as replay

    stages = replay.stages
    delay = [
        (0, 12, "Wrist"),
        (12, 15, "Reserve"),
        (15, 16, "PickupReserve"),
        (16, 19, "ShellReserve"),
        (19, 22, "ApproachReserve"),
        (22, 25, "RingReserve"),
        (25, 27, "WristLoadReserve"),
    ]
    for steps in range(1, 28):
        actual = stages("delay", steps)
        assert [(i, j, k.__name__) for i, j, k in actual] == [
            (i, min(j, steps), k) for i, j, k in delay if i < steps
        ]
    assert stages("pressure", 4) == [(0, 4, replay.apg.SupportPressure)]
    assert stages("near", 6) == [(0, 6, replay.apg.Pressure)]
    for mode, count in (("delay", 28), ("near", False), ("near", 0), ("other", 2)):
        with pytest.raises(ValueError, match="pass"):
            stages(mode, count)

    expected = {"loss": 0.034, "min_force": 0.17, "weak": 0}
    record = dict(expected, fraction=0.46)
    assert replay.check_values(expected, record) == 0.0
    for bad in (dict(expected, extra=1), {"loss": 0.034}):
        with pytest.raises(ValueError, match="fields"):
            replay.check_values(bad, record)
    with pytest.raises(ArithmeticError, match="Nonfinite"):
        replay.check_values(dict(expected, min_force=float("nan")), record)
    with pytest.raises(AssertionError, match="min_force"):
        replay.check_values(dict(expected, min_force=0.16), record)


def test_independent_wrist_search_restarts_only_at_the_verified_pulse(monkeypatch):
    for package in ("torch", "casadi", "scipy", "mujoco"):
        pytest.importorskip(package)
    import audit_g1_fine_updates as audit

    bounds = [(0, 12), (12, 19), (19, 27)]
    assert [
        index for pair in bounds for index, *_ in audit.wrist_stages(27, pair)
    ] == list(range(7))
    for bad in [(0, 11), (12, 12), (16, 27.0), (0, 28), (True, 12), (13, 27), (12,)]:
        with pytest.raises(ValueError, match="wrist|Wrist"):
            audit.wrist_stages(27, bad)
    with pytest.raises(ValueError, match="only applies"):
        audit.run(None, None, plan=None, wrist_range=(12, 27), modes=["pressure"])
    with pytest.raises(ValueError, match="one update"):
        audit.run(None, None, plan=None, wrist_range=(12, 27), refit=True)

    # A small two-stage fit with a known boundary exercises both call paths.
    monkeypatch.setattr(audit.pickup, "ContactPrograms", lambda: None)
    monkeypatch.setattr(audit.shell, "visible", lambda _: None)

    def world(*args):
        return args[1]["factor"]

    monkeypatch.setattr(audit.apg, "REFINEMENTS", [(2, world, None)])
    waves = np.arange(4, dtype=float)[:, None]
    data = {"factor": [2, 4]}
    history = [dict(loss=100 - i) for i in range(4)]
    checks = [dict(index=i, factor=f) for i in [0, 2, 2, 3] for f in (2, 4)]

    def fit(xml, samples, pool, steps, mode):
        assert samples is data and steps == 2 and mode == "delay"
        return history[:3], waves[:3], checks[:4]

    def refine(pool, shots, prefix, steps, start, basis):
        assert shots == [2, 4] and steps == 1 and start == 2
        scores, w, reports = prefix
        assert scores == history[:3] and reports == []
        assert not np.shares_memory(w, waves)
        np.testing.assert_array_equal(w, waves[:3])
        return history, waves, checks[4:]

    monkeypatch.setattr(audit.apg, "fit", fit)
    monkeypatch.setattr(audit.apg, "refine_reserve", refine)
    args = None, None, data, waves, history, checks, (0, 3), "identity"
    out = audit.refit_wrist(*args)
    assert [i for v in out for i in v["history"]] == history[1:]
    assert [i for v in out for i in v["checks"]] == checks
    assert [row["windows"] for row in out] == [2, 2]
    monkeypatch.setattr(
        audit.apg, "refine_reserve", lambda *a: (history, waves, checks[:4])
    )
    with pytest.raises(ArithmeticError, match="wrist optimization"):
        audit.refit_wrist(*args)
