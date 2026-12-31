"""Reproduce training cases, measured finger forces and the native replay clock."""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def benchmarks(monkeypatch):
    for dependency in ("mujoco", "scipy"):
        pytest.importorskip(dependency)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_reserved_resets_stay_out_of_training_for_all_slots_and_clocks(
    tmp_path, monkeypatch
):
    import mine_g1_rise_tail as mine
    from g1_grip_challenge import reserved

    def manifest(name, run):
        directory = tmp_path / name
        directory.mkdir(exist_ok=True)
        content = json.dumps(run).encode()
        (directory / "run.json").write_bytes(content)
        return sha256(content).hexdigest()

    def case(i, slot):
        return dict(kind="paired", profile=i, substeps=1, slots=[slot])

    base = dict(court_sha256="court", pairs_sha256="trials")
    challenge = dict(
        **base,
        kind="g1-grip-challenge",
        development=True,
        population="training",
        shots=3,
        challenge=dict(profiles=1, screens=[dict(selected=[dict(case=case(0, 5))])]),
        cases=[dict(case(0, 5), substeps=f) for f in (1, 2, 4)],
    )
    tag = manifest("challenge", challenge)
    reserve = tmp_path / "challenge"
    assert reserved(reserve, base) == ({("paired", 0)}, tag)
    with pytest.raises(ValueError, match="matching grip"):
        reserved(reserve, dict(base, pairs_sha256="other"))
    bad = [*challenge["cases"][:-1], dict(case(0, 6), substeps=4)]
    manifest("challenge", dict(challenge, cases=bad))
    with pytest.raises(ValueError, match="all three clocks"):
        reserved(reserve, base)
    manifest("challenge", challenge)
    # The very weakest row belongs to the reserved profile but a different
    # slot. The budget must select the next row after excluding that profile.
    data = np.zeros(
        (3, 28),
        dtype=[
            (k, "f8")
            for k in (
                "min_hand_n",
                "tail_peak_demand",
                "right_single_ms",
                "right_single_impulse_mns",
                "left_single_ms",
                "both_single_ms",
            )
        ],
    )
    data["min_hand_n"] = 3.0
    data["min_hand_n"][0, 3] = 0.4
    data["min_hand_n"][1, 7] = 1.6
    data["tail_peak_demand"][1, 7] = 0.94
    groups = [dict(kind="paired", profile=i, substeps=1) for i in range(3)]
    lift = b"measured"
    key = sha256(lift).hexdigest()
    earlier = dict(
        shots=1,
        cases=[case(9, 2)],
        frozen_until=mine.LIFT.stop,
        corrections_sha256=key,
    )
    prior = dict(**base, kind=mine.KIND, lift_sha256=key, tail=earlier)
    parent = tmp_path / "old"
    previous = manifest("old", prior)
    for name in ("corrections.npy", "lift.npz"):
        (parent / name).write_bytes(lift)
    record = dict(
        update_sha256=previous, kind="g1-rise-screen", population="training", factor=1
    )
    report = tmp_path / "report"
    digest = manifest("report", record)

    def measurements(path, identity, *, through_rise):
        assert through_rise and path == report and identity["update_sha256"] == previous
        return record, digest, data, groups, False

    monkeypatch.setattr(mine, "measurements", measurements)
    out = tmp_path / "fit"
    mine.collect(parent, out, [report], keep=1, reserve=reserve)
    assert json.loads((out / "selection.json").read_bytes()) == [case(9, 2), case(1, 7)]
    meta = json.loads((out / "run.json").read_bytes())
    assert meta["reserve_sha256"] == tag and meta["reserved_profiles"] == 1
    assert meta["sources"][0]["eligible_shots"] == 56
    manifest("old", dict(prior, tail=dict(earlier, cases=[case(0, 27)])))
    with pytest.raises(ValueError, match="already influenced"):
        mine.collect(parent, out, [report], keep=1, reserve=reserve)


def test_sharing_movie_keeps_distinct_resets_and_the_regression():
    pytest.importorskip("trimesh")
    from g1_tip_share_replay import select
    from g1_tip_sharing import FIELDS

    shares = np.zeros((4, 5, 2), dtype=FIELDS)
    old, new = shares[2:]
    old["peak_fraction"][:, 1] = [0.98, 0.97, 0.96, 0.88, 0.85]
    old["peak_fraction"][:, 0] = [0.91, 0.92, 0.99, 0.89, 0.9]
    old["dominant_ms"][:, 1] = [135, 150, 23, 40, 3]
    new["dominant_ms"][4, 0] = 4
    # First two entries are clocks of the same physical reset.
    items = [
        (dict(kind="paired", profile=i, substeps=f), 4)
        for i, f in ((1, 1), (1, 4), (2, 4), (3, 2), (4, 1))
    ]
    order = select(shares, items)
    assert [row[:2] for row in order] == [(0, 1), (2, 0), (3, 1), (4, 0)]
    assert "增加" in order[-1][2]
    with pytest.raises(ValueError, match="two references"):
        select(shares[2:], items)
    old["peak_at_ms"] = -1
    with pytest.raises(ValueError, match="No loaded"):
        select(shares, items)


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_sharing_movie_pins_the_cut_to_the_original_peak(tmp_path, factor):
    pytest.importorskip("trimesh")
    pytest.importorskip("PIL")
    from render_g1_tip_sharing import SIDES, movie_info, schedule

    step = 2 / factor
    count = 75 * factor
    focus = 10 * factor
    tips = np.zeros((2, count, 2, 3))
    tips[:, focus, 1] = [[0.2, 12.0, 0.5], [2.0, 11.0, 1.5]]
    values = tips[:, :, 1]
    high = np.zeros((2, count), dtype=bool)
    high[0, focus] = True
    clip = SimpleNamespace(
        side=1,
        title="right",
        name="same reset",
        radius=0.12,
        index=0,
        error=0.0,
        clock=np.arange(count) * step + 128,
        step=step,
        focus=focus,
        tips=tips,
        ratio=high.astype(float),
        high=high,
        speed=values,
        gaps=-values,
        mesh=-2 * values,
    )
    rows = list(schedule(clip))
    assert [t for t, cut, hold in rows if not cut] == list(range(count))
    assert [t for t, cut, hold in rows if cut] == [focus]
    assert sum(hold for t, cut, hold in rows if t != focus) == (count - 1) * 2 * step
    measured = tmp_path / "run.json"
    measured.write_bytes(b"{}")
    score = dict(
        interrupted_fixed=0,
        guard_contacts=0,
        saturations=0,
        metrics=dict(early_span_loaded_travel_mm=dict(mean=7.1)),
    )
    portions = {s: dict(mean_dominant_ms=2, fractions=dict(middle=0.72)) for s in SIDES}
    info = movie_info(
        tmp_path,
        dict(
            teacher_policy_sha256="teacher",
            update_hashes=["a", "b"],
            shots=7,
            scores=[{}, {}, score, dict(score, guard_contacts=4)],
            tip_shares=[{}, {}, portions, portions],
        ),
        [clip],
    )
    sample = info["samples"][0]
    assert len(sample["rows"]) == count
    assert sample["dominant_ms"] == [step, 0]
    peak = sample["rows"][focus]
    assert peak["force"] == values[:, focus].tolist()
    assert peak["ms"] == 148 and peak["frame"] == 40
    assert peak["section"] == peak["frame"] + 73
    assert sample["rows"][focus + 1]["frame"] == peak["section"] + 104
    assert info["frames"] == info["chapters"][-1]["frame"] + 249
    assert info["table"][1]["guards"] == 4 and not info["deployment"]


def test_remeasure_training_profiles_preserves_order_and_checks_bounds():
    pytest.importorskip("casadi")
    from screen_g1_prepared import SEED, training_order

    expected = np.random.default_rng(SEED).permutation(7)
    np.testing.assert_array_equal(training_order(7, count=3), expected[:3])
    np.testing.assert_array_equal(training_order(7, profiles=[6, 0, 1]), [6, 0, 1])
    for profiles in ([1, 2, 1], [True], [], [1.0], [-1], [7]):
        with pytest.raises(ValueError, match="distinct"):
            training_order(7, profiles=profiles)
    with pytest.raises(ValueError, match="distinct"):
        training_order(7, count=2, profiles=[1, 2])


def test_native_pickup_clock_does_not_credit_a_later_recovery():
    pytest.importorskip("casadi")
    import audit_g1_grip_clock as clock

    logs = {}
    for f in clock.FACTORS:
        tips = np.ones((2, clock.STEPS * f, 2, 3))
        # The first possible start is optimal at 2 ms. At 0.5 ms,
        # one lost ring contact lies between the motor measurements.
        if f == 4:
            tips[0, 1, 1, 2] = 0.0
        if f == 2:
            tips[1, 3, 0, 0] = clock.THRESHOLD_N
        logs[f] = clock.trace(tips, f)
    data = clock.report(logs)
    assert np.all(data["start_tick"] == clock.WINDOW.start)
    assert data["fixed_tip_4"][0] == 5
    assert data["fixed_at_ms_4"][0] == 2 * clock.WINDOW.start + 0.5
    assert data["interrupted_ms_4"].tolist() == [0.5, 0]
    assert data["interrupted_ms_2"].tolist() == [0, 1]
    assert data["fixed_n"].tolist() == [0, clock.THRESHOLD_N]
    assert data["common_n"].tolist() == [1, 1]
    assert (data["common_tick"] - clock.WINDOW.start).tolist() == [1, 2]
    assert data["best_start_ms_4"][0] == 2 * clock.WINDOW.start + 1
    result = clock.summarize(data)
    assert result["fixed_interrupted"] == 2 and result["common_interrupted"] == 0
    fixed = clock.report(logs, start_tick=data["common_tick"])
    assert np.all(fixed["fixed_n"] == 1)
    for bad in ([1], [43.0, 46.0], [-1, 45], [60, 300]):
        with pytest.raises(ValueError, match="reference start"):
            clock.report(logs, start_tick=bad)


def _handoff_samples(n=2):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    import record_g1_index_handoff as record

    return np.zeros(
        (n, record.STOP - record.FIRST, len(record.SUPPORT)), dtype=record.SAMPLE
    )


def test_handoff_counts_an_uninterrupted_lead_only_when_the_push_starts():
    x = _handoff_samples()
    import record_g1_index_handoff as r

    x["normal_n"][:, r.TAKE, :2] = 1
    x["normal_n"][:, r.DRIVE, :2] = 1
    x["normal_n"][:, r.TAKE.stop - 4, 0] = r.THRESHOLD_N
    x["speed_mm_s"][:, r.TAKE, 0] = 20
    x["speed_mm_s"][:, r.TAKE.stop - 4, 0] = 500
    x["speed_mm_s"][:, r.DRIVE, :2] = 40
    x["normal_n"][1, r.DRIVE.start, 1] = 0
    stats = r.scores(x)
    assert stats["pair_ms"].tolist() == [20, 20]
    assert stats["lead_ms"].tolist() == [6, 0]
    assert stats["push_ms"].tolist() == [58, 56]
    assert stats["index_peak_mm_s"].tolist() == [20, 20]
    np.testing.assert_allclose(stats["index_path_mm"], [0.4, 0.4])
    np.testing.assert_allclose(stats["push_path_mm"], [4.64, 4.56])
    with pytest.raises(ValueError, match="readings"):
        r.scores(x[:, :-1])
    outcome = dict(valid=True, swish=True, velocity_error_m_s=0.0)
    before, after = r.summarize(x[None], [[outcome, dict(outcome, valid=False)]])
    assert before["full_push"] == before["valid_swishes"] == 1
    assert after["full_push"] == after["valid_swishes"] == 0
    assert after["metrics"]["lead_ms"]["decreased"] == 1


def test_index_movie_retains_worst_loss_and_keeps_the_fixed_training_pose(tmp_path):
    rows = _handoff_samples(3)
    pytest.importorskip("PIL")
    pytest.importorskip("trimesh")
    import g1_index_handoff_replay as replay
    import record_g1_index_handoff as r
    import render_g1_index_handoff as draw

    n = len(r.SPOTS)
    t = r.TAKE.stop - 3
    rows["normal_n"][:, t : r.DRIVE.stop, :2] = 2.0
    table = np.repeat(rows[None], n + 3, axis=0)
    table["speed_mm_s"][1, 0, t, 0] = 150
    table["normal_n"][n, -1, t - 2 : t, :2] = 0.3
    table["normal_n"][n + 1, -1, t, 0] = 0
    table["normal_n"][n + 2, -1, r.DRIVE.start, 0] = 0
    assert [j for j, _ in replay.select(table)] == [1, n, n + 2]
    assert replay.focus(table[n]) == t - 2
    assert replay.focus(table[1]) == t
    assert replay.focus(table[n + 1]) == t
    c = SimpleNamespace(
        name="standard",
        title="reference",
        index=1,
        samples=table[1],
        delay=2,
        radius=0.12,
        clock=2 * np.arange(r.FIRST + 2, r.STOP + 2),
        focus=t,
        tips=table[1]["normal_n"],
        gaps=table[1]["gap_mm"],
        mesh=np.zeros_like(rows["gap_mm"]),
        speed=table[1]["speed_mm_s"],
        scores=r.scores(table[1]),
    )
    c.mesh[:, 0, 0] = np.nan
    (tmp_path / "run.json").write_text("{}")
    info = draw.movie_info(
        tmp_path,
        dict(
            losses=[4, 3, 2],
            groups={},
            deployed_policy_sha256=None,
            parent_arm_sha256="first",
            pulses_sha256="pulses",
            dt=r.DT,
        ),
        [c, c],
    )
    first, second = [a["rows"] for a in info["samples"]]
    assert first[0]["before"][0]["mesh_mm"] is None
    assert first[0]["before"][0]["speed_mm_s"] is None
    assert [a["step"] for a in first if a["mode"] == "pose"] == list(
        range(len(c.clock))
    )
    assert first[t]["before"][0]["speed_mm_s"] == 150
    assert first[t + 1]["mode"] == "section"
    assert first[t + 1]["frame"] == first[t]["frame"] + 72
    assert first[t + 1]["ms"] == first[t]["ms"] == c.clock[t]
    assert [(a["step"], a["stage"]) for a in first if a["mode"] == "training"] == [
        (t, 0),
        (t, 1),
        (t, 2),
    ]
    assert not any(a["mode"] == "training" for a in second)
    assert info["frames"] == info["chapters"][-1]["frame"] + 294


def test_release_reserve_binds_both_signs_and_preserves_a_recovered_drive():
    pytest.importorskip("casadi")
    from fit_g1_rise_tail import retains_reserve
    from g1_contact_loss import NormalEquations
    from g1_rise_handoff import reserve

    def cost(x):
        result = NormalEquations(len(x))
        reserve(result, x, np.eye(len(x)))
        return result

    x = np.array([0.985, 0.998, 1.077, -0.994, -1.05, -0.12])
    result = cost(x)
    assert result.gradient[-1] == 0 and np.all(result.gradient[:-1] * x[:-1] > 0)
    eps = 1e-7
    for i, delta in enumerate(eps * np.eye(len(x))):
        diff = (cost(x + delta).loss - cost(x - delta).loss) / (2 * eps)
        assert diff == pytest.approx(2 * result.gradient[i], rel=1e-6, abs=1e-4)
    assert cost(-x).loss == pytest.approx(result.loss)
    early = dict(max_refreshed_demand=1.09, max_handoff_demand=1.05, min_hand_n=1.42)
    ok = dict(max_refreshed_demand=0.995, max_handoff_demand=0.988, min_hand_n=1.8)
    assert retains_reserve(early, ok)
    assert retains_reserve(ok, dict(ok, min_hand_n=1.5))
    for field in ("max_refreshed_demand", "max_handoff_demand"):
        assert not retains_reserve(ok, dict(ok, **{field: 1.0}))
    assert not retains_reserve(ok, dict(ok, min_hand_n=1.49))
    assert not retains_reserve(early, dict(early, min_hand_n=1.41))


def test_align_grip_excludes_challenge_before_ranking_and_merges_by_slot():
    pytest.importorskip("casadi")
    from mine_g1_grip_clock import training_cases

    groups = [
        dict(kind="supplement", profile=i, boundary=False, substeps=1) for i in range(3)
    ]
    old = [dict(groups[1], slots=[0, 1])]
    names = ["fixed_n_1", "fixed_n_2", "fixed_n_4", "fixed_n"]
    values = np.ones(
        (3, 28), dtype=[(k, "<f8") for k in names] + [("start_tick", "i4")]
    )
    values["start_tick"] = 62
    for key in names:
        values[key][0, 11] = 0
        values[key][1, 1] = 0.24
        values[key][2, 4] = 0.08
    values["start_tick"][2, 4] = 55
    held = {("supplement", 0)}
    cases, count = training_cases(old, groups, values, held, 2)
    assert count == dict(failed=1, resets=2, aligned=6, excluded_profiles=1)
    assert cases[0]["slots"] == [0, 1]
    assert cases[0]["clock_ticks"] == [None, 62]
    assert "clock_ticks" not in old[0]
    assert all(c["profile"] != 0 for c in cases)
    assert [c["clock_ticks"] for c in cases if c["profile"] == 2] == [[55]] * 3
    assert [c["substeps"] for c in cases if c["profile"] == 2] == [1, 2, 4]
    with pytest.raises(ValueError, match="reserved"):
        training_cases([dict(groups[0], slots=[0])], groups, values, held, 1)

    probe = values.copy()
    for name in names:
        probe[name][0, 9] = 0
        probe[name][2, 4] = 1
        probe[name][1, 5] = 0.03
    enlarged, stats = training_cases(old, groups, values, held, 0, probes=[probe])
    assert stats == dict(failed=1, resets=2, aligned=6, excluded_profiles=1)
    chosen = {
        (r["profile"], slot, tick)
        for r in enlarged
        for slot, tick in zip(r["slots"], r["clock_ticks"], strict=True)
        if tick is not None
    }
    assert chosen == {(2, 4, 55), (1, 5, 62)}
    only, counts = training_cases(
        old, groups, values, held, 0, probes=[probe], only_aligned=True
    )
    assert counts == stats
    assert len(only) == 6
    assert all(len(r["slots"]) == 1 and r["clock_ticks"][0] is not None for r in only)
    assert {(r["profile"], r["slots"][0], r["clock_ticks"][0]) for r in only} == chosen
    with pytest.raises(ValueError, match="reserved"):
        training_cases(
            [dict(groups[0], slots=[0])], groups, values, held, 1, only_aligned=True
        )
    probe["start_tick"][2, 4] += 1
    with pytest.raises(ValueError, match="reference start"):
        training_cases(old, groups, values, held, 1, probes=[probe])


@pytest.mark.parametrize("factor", [1, 2, 4])
def test_aligned_grip_load_uses_actual_tip_and_an_open_gap_derivative(factor):
    pytest.importorskip("casadi")
    from fit_g1_early_support import WINDOW, clock_spans
    from g1_contact_loss import NormalEquations
    from g1_early_loss import protect_clock

    span = clock_spans([0, 27], [None, 51], factor)[27]
    assert span.start == (51 - WINDOW.start) * factor
    assert span.stop - span.start == 75 * factor
    for bad in ([30], [90], [None], [True], [53.0]):
        with pytest.raises(ValueError, match="aligned slot"):
            clock_spans([0], bad, factor)
    shape = (span.stop + factor, 2, 3)
    gap = np.full(shape, -0.0002)
    normal = np.full(shape, 2.0)
    normal[span.start, 0, 2] = 0.0
    gap[span.start, 0, 2] = 0.00012
    normal[span.stop - 1, 1, 2] = 0.144
    normal[span.stop, 0, 2] = 0.0
    dg, df = np.zeros((*shape, 2)), np.zeros((*shape, 2))
    dg[span.start, 0, 2, 0] = 0.00015
    df[span.stop - 1, 1, 2, 1] = 0.22
    jac = SimpleNamespace(tips_m=dg, tip_normal_n=df)

    def at(delta):
        loss = NormalEquations(2)
        c = SimpleNamespace(tips_m=gap + dg @ delta, tip_normal_n=normal + df @ delta)
        stats = protect_clock(loss, c, jac, span, 0.2, factor)
        return loss, stats

    result, metrics = at(np.zeros(2))
    assert metrics == pytest.approx(
        dict(
            min_clock_n=0,
            min_clock_margin_n=-0.128,
            clock_interrupted=1,
            max_clock_missing_ms=2 / factor,
        )
    )
    assert result.gradient[0] > 0 > result.gradient[1]
    for j, step in enumerate(1e-6 * np.eye(2)):
        numeric = (at(step)[0].loss - at(-step)[0].loss) / 2e-6
        assert numeric == pytest.approx(2 * result.gradient[j], rel=1e-6)


@pytest.mark.parametrize("factor", [1, 2, 4])
@pytest.mark.parametrize("name", ["onset", "hold", "sustain"])
def test_clock_stage_load_follows_motor_ticks_and_gradient(factor, name):
    pytest.importorskip("casadi")
    from g1_contact_loss import NormalEquations
    from g1_early_loss import CLOCK_STAGES, lead_load

    stage = CLOCK_STAGES[name]
    n = stage.ticks * factor
    force = np.full((75 * factor, 2, 3), 3.0)
    force[n - 1 : n + 1, 0, 1] = 0.106
    jac = np.zeros((*force.shape, 2))
    jac[n - 1 : n + 1, 0, 1] = np.eye(2)

    def at(delta):
        loss = NormalEquations(2)
        lead_load(loss, force + jac @ delta, jac, factor, stage)
        return loss

    x = at(np.zeros(2))
    assert x.gradient[0] < x.gradient[1] <= 0
    if name == "onset":
        assert x.gradient[1] == 0
    else:
        assert x.gradient[0] / x.gradient[1] == pytest.approx(1 + stage.lead_weight**2)
    for i, step in enumerate(1e-6 * np.eye(2)):
        estimate = (at(step).loss - at(-step).loss) / 2e-6
        assert estimate == pytest.approx(2 * x.gradient[i], rel=2e-6)


def test_pickup_replay_distinguishes_recovery_new_loss_and_reserved_cases():
    from g1_grip_clock_replay import select

    rows = np.ones(
        (4, 2), [("fixed_n", "f8"), ("fixed_n_4", "f8"), ("interrupted_ms_4", "f8")]
    )
    rows["interrupted_ms_4"] = 0
    groups = [dict(kind="supplement", profile=i) for i in range(4)]
    before, after = rows.copy(), rows.copy()
    for table, i, j, duration in (
        (before, 0, 1, 1.5),
        (after, 1, 0, 0.5),
        (before, 2, 0, 2.0),
        (after, 2, 0, 1.0),
        (after, 3, 0, 0),
    ):
        table["fixed_n"][i, j] = 0.05
        if duration:
            table["fixed_n_4"][i, j] = 0.05
            table["interrupted_ms_4"][i, j] = duration
    choices = select(before, after, groups, {("supplement", 2)})
    assert [(i, j, side) for i, j, _, side in choices] == [
        (0, 1, 0),
        (1, 0, 1),
        (2, 0, 1),
    ]
    assert select(rows, rows, groups, set())[0][:2] == (0, 0)
    with pytest.raises(ValueError, match="Missing matched"):
        select(before, after[:2], groups, set())


def test_fixed_replay_missing_ticks_are_reported_on_the_native_grid():
    import audit_g1_grip_clock as clock
    import g1_grip_clock_replay as replay
    from render_g1_grip_clock import intervals

    tips, logs, native = {}, {}, []
    for f in clock.FACTORS:
        series = np.ones((1, clock.STEPS * f, 2, 3))
        # Equal to the threshold counts as low, even for a single last step.
        series[0, clock.SPAN * f - 1, 1, 2] = clock.THRESHOLD_N
        if f == 4:
            series[0, :2, 0, 2] = 0.02
        logs[f] = clock.trace(series, f)
        tips[f] = series[0, : clock.SPAN * f]
    data = clock.report(logs, start_tick=np.array([clock.WINDOW.start]))[:, None]
    for f in clock.FACTORS:
        weak = replay.match(data, 0, 0, f, tips[f])
        native.append(np.stack([weak, np.ones_like(weak)]))
    times = intervals(native)
    assert [x["total_ms"] for x in times] == [[2.0, 0], [1.0, 0], [1.5, 0]]
    assert times[-1]["low_ms"] == [[[0, 1], [149.5, 150]], []]
    with pytest.raises(ValueError, match="Incomplete"):
        intervals([native[0], native[1], native[2][:, :-1]])
    with pytest.raises(ValueError, match="Missing"):
        replay.match(data, 0, 0, 4, tips[4][:-1])
    bad = tips[4].copy()
    bad[2, 1, 0] = 0.05
    with pytest.raises(ValueError, match="Different duration"):
        replay.match(data, 0, 0, 4, bad)
    data["fixed_at_ms_4"] += 0.1
    with pytest.raises(ValueError, match="Off-grid"):
        replay.match(data, 0, 0, 4, tips[4])
