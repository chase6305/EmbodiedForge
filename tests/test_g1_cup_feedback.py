"""Sensor alignment, geometry and motion bounds for the simulated palm insert."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def cup(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.11")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_cup_feedback

    return g1_cup_feedback


@pytest.mark.parametrize("left", [True, False])
def test_insert_moves_one_mm_toward_ball(cup, left):
    hand = cup.CupFingers(SimpleNamespace(left=left), None)
    root = ET.fromstring(f'<body><geom name="{hand.side}_palm_contact"/></body>')
    pad = hand.attach_pad(root)
    points = np.fromstring(pad.get("fromto"), sep=" ").reshape(2, 3)
    delta = points - cup.endpoints(hand.side)
    np.testing.assert_array_equal(delta[:, [0, 2]], 0.0)
    np.testing.assert_allclose(delta[:, 1], -0.001 if left else 0.001)
    assert float(pad.get("size")) == 0.007
    assert pad.get("mass") == "0"
    with pytest.raises(ValueError):
        hand.attach_pad(root)


def test_cup_follow_through_is_late_and_smooth(cup):
    command = cup.follow()
    assert command.shape == (cup.STEPS, 2)
    assert not command[:285].any()
    assert command[285, 0] > 0
    assert not command[:289, 1].any()
    assert not command[505:].any()
    assert command.min() >= 0
    np.testing.assert_allclose(command.max(0), [0.098 * 0.92, 0.098])
    assert abs(np.diff(command, axis=0)).max() * 500 < 1.2


def test_palm_must_precede_tips_in_each_closed_interval(cup):
    observed = []

    def record(pair, history, pose):
        observed.append((pair, history, pose))
        return np.ones(len(cup.PULSES))

    arm = SimpleNamespace(step=lambda *args: np.zeros(29))
    control = cup.CupController(arm, (-1, 1), False, record, support=False)
    for value in (np.inf, -0.1, np.nan):
        with pytest.raises(ValueError):
            control.observe_palm(1, value)
    with pytest.raises(ValueError):
        control.observe_tips(1, [1.0, 2.0])
    with pytest.raises(ValueError):
        control.observe_palm(2, 0.0)
    for tick in range(1, 201):
        if 8 <= tick < 200:
            control.step(tick, joints=np.full(29, tick * 1e-3))
        control.observe_palm(tick, 0.5)
        with pytest.raises(ValueError):
            control.observe_palm(tick, 0.5)
        assert not observed
        control.observe_tips(tick, [1, 2])
    control.observe_palm(201, 100)
    control.observe_tips(201, [100, 100])
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0][0], np.tile([1, 2], 10))
    np.testing.assert_array_equal(observed[0][1], np.tile([1, 2, 0.5], (200, 1)))
    np.testing.assert_array_equal(observed[0][2][[0, -1], 0], [15500, 191500])
    assert not control.step(213).any()
    assert control.step(214).any()


def test_cup_clips_before_averaging(cup):
    stream = np.tile([1.06, 2.04, 0.51], (200, 1))
    stream[-1] = [100, 100, 100]
    q = cup.readings(stream)
    assert q.dtype == np.uint16
    np.testing.assert_array_equal(q[-1], [400, 400, 50])
    features = cup.observation(cup.context("spin", 2.6, 0), True, q)
    np.testing.assert_allclose(features[13:17], [1, 1.1, 2, 0.5])
    np.testing.assert_allclose(features[71:74], [4.99, 5.8, 0.95])
    for bad in (stream[1:], -stream, stream * np.nan):
        with pytest.raises(ValueError):
            cup.readings(bad)


def test_cup_correction_respects_bounds_and_protection(cup):
    params = dict(
        load=np.zeros((13, cup.SIZE)),
        guard=np.zeros((13, 46)),
        trend=np.zeros((25, 180)),
        mu=np.zeros(284),
        sd=np.ones(284),
        features=np.zeros((4096, 283)),
        weights=np.ones((4096, 2)),
    )
    parent = SimpleNamespace(mapping=np.ones((3, 2, len(cup.PULSES))))
    policy = cup.CupPolicy(parent, params)
    correction = policy.correct(
        cup.context("base", 2.6, 0), False, np.zeros((200, 3)), np.zeros((12, 15))
    )
    np.testing.assert_allclose(correction[: len(cup.PULSES)], -7.0)
    assert not correction[len(cup.PULSES) :].any()
    for key, value in (
        ("weights", np.ones((2, 4096))),
        ("sd", np.zeros(284)),
        ("load", params["load"] * np.nan),
    ):
        with pytest.raises(ValueError):
            cup.CupPolicy(parent, {**params, key: value})


def test_left_encoders_are_canonical_and_exclude_tick_200(cup):
    control = cup.CupController(None, (-1, 1), True, None, support=False)
    with pytest.raises(ValueError):
        control.encoder_means()
    values = np.arange(29, dtype=float) * 0.01
    with pytest.raises(ValueError):
        control.step(9, joints=values)
    with pytest.raises(ValueError):
        control.step(8, joints=values * np.nan)
    control.original = SimpleNamespace(step=lambda *args: np.zeros(29))
    for k in range(8, 200):
        control.step(k, joints=cup.mirror_joints(values))
    expected = np.tile(np.rint(values[14:] * 1e6), (12, 1))
    np.testing.assert_array_equal(control.encoder_means(), expected)
    with pytest.raises(ValueError):
        control.step(199, joints=values)


def test_cup_regressors_separate_variance_from_mean(cup):
    from audit_g1_substeps import REGIONS, SUPPORT

    assert tuple(SUPPORT[:2]) == ("index", "middle")
    assert [REGIONS.index(name) for name in SUPPORT[:2]] == [1, 0]
    points = np.zeros((2, 74))
    points[:, 0] = 1
    poses = np.full((2, 12, 15), 1000, dtype=np.int32)
    trend = np.zeros((25, 180))
    trend[0] = 0.001
    contacts = np.full((2, 200, 3), 10, dtype=np.uint16)
    contacts[0, :, 2] = np.tile([0, 20], 100)
    sample = cup.regressors(points, poses, contacts, trend)
    np.testing.assert_allclose(sample[:, 74:254], 0)
    np.testing.assert_array_equal(sample[0, 254:], np.tile([0, 0, 1], 10))
    np.testing.assert_array_equal(sample[1, 254:], 0)


def test_cup_parent_hash_and_response_shape(cup, tmp_path):
    import fit_g1_cup as fit

    from embodiedforge.runtime.hashing import file_sha256

    wrist = tmp_path / "wrist.npz"
    wrist.write_bytes(b"original")
    path = tmp_path / "cup.npz"
    np.savez(path, wrist=file_sha256(wrist))
    assert fit.checked(path, wrist)["wrist"] == file_sha256(wrist)
    wrist.write_bytes(b"different")
    with pytest.raises(ValueError, match="Wrist model"):
        fit.checked(path, wrist)
    with pytest.raises(ValueError):
        fit.train_kernel(
            np.zeros((4096, 200, 2)), np.zeros((4096, 2)), np.zeros((4096, 12, 15))
        )


def test_cup_validation_disjoint_from_calibration(cup):
    import fit_g1_cup as fit

    def seeds(rows):
        return {c[2]["noise_seed"] for c in rows}

    training = (
        seeds(fit.calibration())
        | seeds(fit.response_cases())
        | seeds(fit.guard_cases())
    )
    main = seeds(fit.trials("new"))
    confirmation = seeds(fit.trials("confirm"))
    assert len(main) == len(confirmation) == 1024
    assert training.isdisjoint(main | confirmation)
    assert main.isdisjoint(confirmation)


def test_cup_packet_repair_never_sees_the_lost_window(cup):
    import audit_g1_cup_packets as packets

    history = np.full((200, 3), 2.5)
    repair = dict(mean=np.full(600, 1.0), coefficients=np.zeros((20, 30, 600)))
    info = {}
    first = packets.perturb(history, 77, "repair", repair, info)
    a = info["window"] * 10
    rows = slice(a, a + 10)
    history[rows] = 8
    again = packets.perturb(history, 77, "repair", repair, {})
    np.testing.assert_array_equal(first, again)
    np.testing.assert_array_equal(first[rows], 1.0)
    np.testing.assert_array_equal(
        packets.perturb(history, 77, "clean", None, {}), history
    )
    hold = packets.perturb(history, 77, "hold", None, {})
    np.testing.assert_array_equal(hold[rows], np.tile(hold[a - 1], (10, 1)))
    with pytest.raises(ValueError, match="flagged"):
        packets.recover(repair, history, info["window"])
    history[rows] = np.nan
    history[a - 1, 1] = np.nan
    with pytest.raises(ValueError, match="flagged"):
        packets.recover(repair, history, info["window"])


def test_cup_short_high_support_is_after_release_and_mirrored(cup):
    full = cup.high_support("high", 2.0, False)
    assert full.shape[1] == 29
    assert not full[:279].any()
    assert not full[314:].any()
    assert full[296, 1] == 0.012
    assert not np.delete(full, 1, axis=1).any()
    np.testing.assert_allclose(
        cup.high_support("high", 2.3, True), cup.mirror_joints(full) * 0.5
    )
    assert cup.high_support("high", 2.6, False) is None
    assert cup.high_support("direct", 2.0, True) is None


def test_overlap_waits_for_the_first_correction(cup, monkeypatch):
    from concurrent.futures import Future

    import pace_g1_cup as pace

    # Keep the worker pending until the first correction. No timing sleeps.
    pending = Future()
    calls = []

    class Executor:
        def submit(self, func, pair):
            calls.append((func, pair))
            return pending

    base = SimpleNamespace(step=lambda tick, *args: 0)
    control = SimpleNamespace(original=base, step=lambda tick, *args: 1)
    clock = pace.TimedSensors(control, Executor())
    clock.origin = 0
    monkeypatch.setattr(clock, "start", lambda tick: None)
    pair = np.ones(2)
    clock.observe_tips(cup.READOUT, pair)
    pair.fill(0)
    np.testing.assert_array_equal(calls[0][1], 1)
    assert pace.FIRST == 214
    for tick in range(cup.READOUT, pace.FIRST):
        assert clock.step(tick, None, None) == 0
    pending.set_result(654)
    assert clock.step(pace.FIRST, None, None) == 1
    assert clock.complete_ns == 654 and clock.pending is None


def test_between_shot_trim_is_bounded_and_robust(cup):
    import calibrate_g1_repeat as repeat

    for bias, expected in ((-42, 24), (-25, 15), (9, 0), (10, 0), (22, -12), (50, -24)):
        assert repeat.range_trim([bias] * 7 + [1000]) == expected
    for errors in ([1] * 7, [1] * 9, [np.nan] * 8, [np.inf] * 8):
        with pytest.raises(ValueError):
            repeat.range_trim(errors)


def test_station_uses_only_completed_warmup_flights(cup, monkeypatch):
    import calibrate_g1_repeat as repeat

    def simulate(exp, policy, case, trim):
        return {"free_forward_mm": case + trim}, None

    monkeypatch.setattr(repeat, "simulate", simulate)
    first = list(repeat.block(None, None, [-30] * 8 + [20, -100], np.ones(8)))
    assert [row["trim_mm"] for row in first] == [0] * 8 + [19, 19]
    assert first[8]["measurement_mm"] is None
    assert first[8]["after"]["free_forward_mm"] == 39
    second = list(repeat.block(None, None, [2] * 9, np.zeros(8)))
    assert not any(row["trim_mm"] for row in second)


def test_repeat_mapping_clamps_only_the_extra_pulses(cup):
    import calibrate_g1_repeat as repeat

    table = np.zeros((3, 2, 24))
    table[:, 0, 0] = [1, 2, 4]
    base = np.arange(32, dtype=float)
    policy = SimpleNamespace(
        parent=SimpleNamespace(mapping=table), correct=lambda *args: base.copy()
    )
    for fraction, trim, first in ((-1, 1, 1), (0, 1, 2), (0.5, 1, 3), (1, -20, -4)):
        adjusted = repeat.correction(policy, trim)([1, fraction], False, None, None)
        assert adjusted[0] == first
        np.testing.assert_array_equal(adjusted[1:], base[1:])


def test_track_descending_crossing_in_court_coordinates(cup):
    import calibrate_g1_repeat as repeat

    t = np.arange(-10, 11) * 0.02
    dt = t - 0.4
    xyz = np.column_stack(
        (
            0.02 + dt,
            -0.03 + 3 * dt,
            repeat.RIM_HEIGHT - 3 * dt - 0.5 * repeat.GRAVITY * dt**2,
        )
    )
    assert repeat.predict_crossing(xyz, 0) == pytest.approx(20)
    assert repeat.predict_crossing(xyz, 90) == pytest.approx(-30)
    assert repeat.predict_crossing(xyz, 180) == pytest.approx(-20)
    for bad in (xyz[:-1], xyz * np.nan, np.zeros_like(xyz), xyz - [0, 0, 1]):
        with pytest.raises(ValueError):
            repeat.predict_crossing(bad, 0)


def test_tracker_ignores_release_and_current_shot_diagnostics(cup, monkeypatch):
    import calibrate_g1_repeat as repeat

    states = np.full((2200, 84), np.nan)
    dt = np.arange(-10, 11) * 0.02 - 0.4
    states[np.arange(340, 541, 10) * 4, 36:39] = np.column_stack(
        (-0.03 + dt, 0 * dt, repeat.RIM_HEIGHT - 3 * dt - 0.5 * repeat.GRAVITY * dt**2)
    )
    case = ("direct", False, {"spot": {"angle": 0}}, 4)
    monkeypatch.setattr(
        repeat, "simulate", lambda *args: ({}, SimpleNamespace(states=states))
    )
    rows = list(repeat.block(None, None, [case] * 9, np.zeros(8), np.zeros((8, 21, 3))))
    assert rows[8]["trim_mm"] == pytest.approx(20)


@pytest.mark.parametrize("suite,groups,size", [("repeat", 4, 64), ("transfer", 64, 24)])
def test_calibration_holds_station_fixed_and_changes_encoder_seed(
    cup, suite, groups, size
):
    import calibrate_g1_repeat as repeat

    blocks = list(repeat.blocks(suite))
    assert len(blocks) == groups
    for cases in blocks:
        assert len(cases) == size
        assert len({trial["noise_seed"] for _, _, trial, _ in cases}) == size

        def station(case):
            style, left, trial, f = case
            return style, left, {k: v for k, v in trial.items() if k != "noise_seed"}, f

        assert all(station(c) == station(cases[0]) for c in cases)
