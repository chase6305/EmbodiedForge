"""Checks for the additional contact and rim objectives on the G1 release."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def pressure(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_pressure_loss

    return g1_pressure_loss


def test_front_margin_is_stationary_and_differentiable(pressure):
    p = pressure
    xy = np.array([[2.13, 0.08], [2.76, -0.17], [3.30, 0.31]])
    height = p.RIM_HEIGHT + np.array([0.18, 0.28, 0.49])
    gap, dh, du = p.centered_clearance(height, xy)
    # An independent dense sample of the parabolic path on the approach.
    t = np.linspace(0, 0.20, 20001)
    speed = np.linalg.norm(xy, axis=1)
    dz = (
        np.sqrt(2 * p.GRAVITY * (height - p.RIM_HEIGHT))[:, None] * t
        - 0.5 * p.GRAVITY * t**2
    )
    sampled = np.hypot(p.FRONT - speed[:, None] * t, dz)
    actual = sampled.min(axis=1) - p.BALL_RADIUS - p.TUBE_RADIUS
    np.testing.assert_allclose(gap, actual, rtol=0, atol=1.0e-8)
    assert np.all(dh > 0)
    v = np.array([-0.25, 0.30])
    h = 1.0e-6
    hi = p.centered_clearance(height + h, xy + h * v)[0]
    lo = p.centered_clearance(height - h, xy - h * v)[0]
    np.testing.assert_allclose(dh + du @ v, (hi - lo) / (2 * h), rtol=2.0e-7)


def test_pressure_corners_replay_and_resets(pressure):
    pytest.importorskip("scipy")
    pytest.importorskip("casadi")
    from fit_g1_pressure import REGULARIZATION, STEPS
    from g1_pressure_trials import PROFILES, _select, resets

    assert len(PROFILES) == len(STEPS) == len(REGULARIZATION)
    # If all terms are worst at the same corner, keep four distinct rows.
    peak = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    assert _select(peak, -peak, -peak, -peak, True) == [0, 1, 2, 3]
    hard = np.zeros((12, 6))
    for stage, group in enumerate(PROFILES, start=1):
        assert 71 in group and len(set(group)) == len(group)
        assert 0 <= min(group) <= max(group) < 128
        a = resets(2, stage, hard)
        b = resets(2, stage, hard)
        for x, y in zip(a[:3], b[:3], strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a[3].normal(size=25), b[3].normal(size=25))
        assert np.all((a[2] >= 0) & (a[2] <= 10))
        assert np.all(abs(a[1]) <= [0.003, 0.002, 0.002])


def test_weak_finger_can_recover_without_a_force_gradient(pressure):
    pytest.importorskip("casadi")
    from fit_g1_pressure import STEPS
    from g1_contact_loss import NormalEquations

    from embodiedforge.basketball.contact_tangent import ContactSeries

    def empty(*shape):
        return np.zeros((84, 2, *shape))

    def evaluate(offset, stage):
        tips = empty(5) - 0.001
        tips[14, 1, 1] = offset
        force = empty(6)
        force[:, 1, :2] = 8
        force[14, 1, 1] = 0
        c = ContactSeries(empty(), empty(), empty(), force, tips)
        dc = ContactSeries(*(np.zeros((*x.shape, 1)) for x in vars(c).values()))
        dc.tips_m[14, 1, 1, 0] = 1.0
        loss = NormalEquations(1)
        pressure.push_loss(loss, c, dc, stage)
        return loss

    for stage in range(1, len(STEPS) + 1):
        g = evaluate(0.0003, stage)
        assert g.gradient[0] > 0
        h = 1.0e-8
        fd = (evaluate(0.0003 + h, stage).loss - evaluate(0.0003 - h, stage).loss) / (
            2 * h
        )
        assert fd == pytest.approx(2 * g.gradient[0], rel=1.0e-6)


@pytest.mark.parametrize(
    "objective",
    [
        "traction_loss",
        "preload_loss",
        "refine_preload_loss",
        "soft_release_loss",
        "balanced_release_loss",
    ],
)
def test_preload_and_relative_velocity_have_independent_derivatives(
    pressure, objective
):
    pytest.importorskip("casadi")
    from g1_contact_loss import NormalEquations

    from embodiedforge.basketball.contact_tangent import SlidingSeries

    def empty(*shape):
        return np.zeros((84, 2, *shape))

    def cost(x, y):
        gap = empty(5) - 0.001
        f = empty(6) + 8.0
        v = empty(3, 3)
        # Index force vanishes at a positive gap. Its entry speed must
        # still have a derivative, even on the incoming unloaded tick.
        f[11, 1, 1] = 0
        gap[11, 1, 1] = 0.00025 + x
        v[9, 1, 0, 0] = 0.30 + y
        c = SlidingSeries(empty(), empty(), empty(), f, gap, v)
        dc = SlidingSeries(*(np.zeros((*a.shape, 2)) for a in vars(c).values()))
        dc.tips_m[11, 1, 1, 0] = 1
        dc.slip_m_s[9, 1, 0, 0, 1] = 1
        loss = NormalEquations(2)
        data = getattr(pressure, objective)(loss, c, dc)
        return loss, data

    base, info = cost(0, 0)
    assert info["max_approach_mm_s"] == 300 and info["min_push_pair_n"] == 0
    assert np.all(base.gradient > 0)
    for i, h in enumerate((1e-8, 1e-4)):
        delta = np.eye(2)[i] * h
        slope = (cost(*delta)[0].loss - cost(*-delta)[0].loss) / (2 * h)
        assert slope == pytest.approx(2 * base.gradient[i], rel=2e-6)


def test_traction_selection_uses_only_training_rows_and_revisits_new_minima(pressure):
    from g1_traction import FIELDS, sample, select, summarize

    train = np.zeros((45, 8), dtype=[("dynamic", "f8", 7)])
    train["dynamic"][:, :, 0] = np.linspace(0.58, 0.63, len(train))[:, None]
    ids = sample(train, 26)
    np.testing.assert_array_equal(ids, sample(train, 26))
    assert len(set(ids)) == 26 and min(ids) >= 0 and max(ids) < 45
    readings = np.full((2, 26, 8, len(FIELDS)), 5.0)
    readings[-1, 13, 2, 0] = 0.09
    readings[-1, 17, 4, 1] = 0.35
    choices = select(ids, readings, 8, 4)
    assert len(choices) == 8 and all(len(set(v)) == 4 for v in choices.values())
    assert 2 in choices[ids[13]] and 4 in choices[ids[17]]
    assert summarize(readings[-1])["weak_count"] == 1
    assert summarize(readings[-1])["under_half_n"] == 2
    with pytest.raises(ValueError, match="sample"):
        sample(train, 46)
    with pytest.raises(ValueError, match="sample"):
        select(np.zeros_like(ids), readings, 8, 4)
    readings[-1, 0, 0, 2] = np.nan
    with pytest.raises(ValueError, match="sample"):
        select(ids, readings, 8, 4)


def test_check_lift_again_after_simulating(pressure, tmp_path):
    pytest.importorskip("torch")
    from g1_ball_trials import verify_samples

    from embodiedforge.runtime.hashing import file_sha256

    path = tmp_path / "tiny.npy"
    np.save(path, np.arange(4))
    expected = file_sha256(path)
    verify_samples(path, expected)
    np.save(path, np.arange(4) + 1)
    with pytest.raises(ValueError, match="changed during calibration"):
        verify_samples(path, expected)


def test_inverse_cache_requires_matching_inputs_and_complete_clearance(
    pressure, tmp_path
):
    torch = pytest.importorskip("torch")
    from g1_launch_cache import labels

    meta = dict(initial="base", lift="lift", clearance=True, reserve_mm=58)
    original = torch.arange(48, dtype=torch.float32).reshape(2, 2, 3, 4)
    shape = tuple(original.shape)

    def fail():
        pytest.fail("Should not simulate a verified launch again")

    with pytest.raises(ValueError, match="complete"):
        labels(tmp_path, "paired", meta, shape, lambda: original[..., :-1])
    actual = labels(tmp_path, "paired", meta, shape, lambda: original)
    resumed = labels(tmp_path, "paired", meta, shape, fail)
    torch.testing.assert_close(resumed, actual, rtol=0, atol=0)
    for change in (dict(lift="other"), dict(clearance=False), dict(reserve_mm=59)):
        with pytest.raises(ValueError, match="Mismatched"):
            labels(tmp_path, "paired", {**meta, **change}, shape, fail)
    np.save(tmp_path / "paired.npy", original.numpy() + 1)
    with pytest.raises(ValueError, match="Mismatched"):
        labels(tmp_path, "paired", meta, shape, fail)


def test_traction_highlights_include_regressions_and_keep_absolute_indices(pressure):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from evaluate_g1_traction import FIELDS, events

    v = np.full((3, 4, 5, len(FIELDS)), 6.0)
    v[0, 1, 3, 0] = 1.0
    v[0, 2, 3, 1] = 0.0
    v[-1, 3, 1, 0] = 0.01
    v[-1, 2, 2, FIELDS.index("push_mm")] = 23.0
    rows = events(v, 8)
    assert rows["initial_index"] == dict(profile=9, slot=3)
    assert rows["initial_middle"] == dict(profile=10, slot=3)
    assert rows["increased_sliding"] == dict(profile=10, slot=2)
    assert rows["final_pressure"] == dict(profile=11, slot=1)


def test_traction_reuse_checks_checkpoint_order_and_summaries(pressure, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from evaluate_g1_traction import (
        FIELDS,
        events,
        paired_changes,
        summarize,
        validated_launches,
    )

    from embodiedforge.runtime.artifacts import write_json
    from embodiedforge.runtime.hashing import file_sha256

    values = np.ones((3, 2, 4, len(FIELDS)))
    values[2, 1, 2, 0] = 0.09
    path = tmp_path / "launches.npy"
    np.save(path, values)
    order = ["initial", "step_8", "step_16"]
    info = dict(
        kind="g1-traction-validation",
        paired_sha256="paired",
        initial_sha256="base",
        traction_sha256="fit",
        calibrated_sha256=None,
        launches_sha256=file_sha256(path),
        first_profile=8,
        fields=FIELDS,
        order=order,
        stats={k: summarize(x) for k, x in zip(order, values, strict=True)},
        examples=events(values, 8),
    )
    kwargs = dict(
        order=order, shape=(2, 4), first=8, paired="paired", initial="base", fit="fit"
    )
    report = tmp_path / "run.json"
    write_json(report, info)
    actual, data = validated_launches(tmp_path, **kwargs)
    np.testing.assert_array_equal(actual, values)
    assert data["stats"]["step_16"]["weak_count"] == 1
    for key, wrong in (
        ("order", list(reversed(order))),
        ("first", 0),
        ("paired", "different lift"),
        ("aim", "already retuned"),
        ("shape", (1, 8)),
    ):
        with pytest.raises(ValueError, match="validation"):
            validated_launches(tmp_path, **{**kwargs, key: wrong})
    lag = np.array([[0, 1, 2, 3], [10, 9, 8, 7]])
    info["changes"] = paired_changes(values, order, lag)
    report.unlink()
    write_json(report, info)
    actual, _ = validated_launches(tmp_path, **kwargs, lag=lag)
    np.testing.assert_array_equal(actual, values)
    for invalid in (lag[::-1], None):
        with pytest.raises(ValueError, match="complete"):
            validated_launches(tmp_path, **kwargs, lag=invalid)
    info.pop("changes")
    info["stats"]["step_16"]["weak_count"] = 0
    report.unlink()
    write_json(report, info)
    with pytest.raises(ValueError, match="complete"):
        validated_launches(tmp_path, **kwargs)
    values[2, 1, 2, 0] = 0.51
    np.save(path, values)
    with pytest.raises(ValueError, match="Unexpected"):
        validated_launches(tmp_path, **kwargs)


def test_traction_film_keeps_pre_and_post_aim_failures(pressure):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    pytest.importorskip("PIL")
    from render_g1_traction import schedule
    from review_g1_shot import chapters

    before = list(schedule(4, False))
    after = list(schedule(4, True))
    assert before[:4] == after[:4] == [("initial_index", k) for k in range(1, 5)]
    assert after[4:7] == [
        ("before_aim", 4),
        ("before_aim", None),
        ("initial_index", None),
    ]
    assert before[-1] == ("final_pressure", 4)
    assert after[-1] == ("final_pressure", None)
    marks = chapters(
        dict(
            fps=50,
            chapters=[
                dict(case=case, update=update, focus_frame=k * 50, title=case)
                for k, (case, update) in enumerate(after)
            ],
        ),
        "traction",
    )
    assert marks[3] == [3.0, "更新 4"]
    assert marks[4] == [4.0, "before_aim"]
    assert marks[6] == [6.0, "重校瞄准"]


def test_preload_selection_retains_index_middle_and_effort_outliers(pressure):
    from g1_traction import FIELDS, select_preload

    train = np.zeros((65, 14), dtype=[("dynamic", "f8", 7)])
    train["dynamic"][:, :, 0] = np.linspace(0.57, 0.68, len(train))[:, None]
    values = np.full((*train.shape, len(FIELDS)), 4.0)
    values[23, 5, 1] = 0.15
    values[24, 6:9, 0] = 0.38
    values[25, 7, 3] = 6.0
    backup = values.copy()
    choices = select_preload(train, values)
    assert choices == select_preload(train, values)
    assert len(choices) == 46
    assert 5 in choices[23] and set(range(6, 9)) <= set(choices[24])
    assert 7 in choices[25]
    assert all(len(set(slots)) == 8 for slots in choices.values())
    np.testing.assert_array_equal(values, backup)
    for invalid in (values[:-1], values[:, :-1], values * np.nan):
        with pytest.raises(ValueError, match="preload"):
            select_preload(train, invalid)


def test_paired_changes_report_new_and_persistent_misses_by_delay(pressure):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from evaluate_g1_traction import FIELDS, paired_changes

    values = np.ones((2, 2, 3, len(FIELDS)))
    lag = np.array([[0, 0, 4], [10, 10, 10]])
    values[0, 1, :2, 0] = 0.1
    values[1, 1, 0, 1] = 0.08
    values[1, 0, 0, 1] = 0.09
    values[1, 0, 2, 0] = 0.5
    values[1, 0, 2, FIELDS.index("push_mm")] = 0.7
    result = paired_changes(values, ["a", "b"], lag)["b"]
    from review_g1_shot import traction_pairs

    bins = traction_pairs(result, dict(weak=2, light=2), dict(weak=2, light=3), 6)
    assert set(bins) == {"all", "0", "8", "20"}
    assert bins["8"]["count"] == 1 and bins["8"]["light"]["introduced"] == 1
    with pytest.raises(ValueError, match="Inconsistent"):
        traction_pairs(result, dict(weak=2, light=2), dict(weak=3, light=3), 6)
    with pytest.raises(ValueError, match="Invalid delay"):
        traction_pairs(result, dict(weak=2, light=2), dict(weak=2, light=3), 5)
    d = result["by_delay_ms"]
    assert set(d) == {"0", "8", "20"}
    assert d["0"]["weak"]["introduced"] == d["20"]["weak"]["resolved"] == 1
    assert d["8"]["half"]["introduced"] == 1
    assert d["8"]["weak"]["introduced"] == 0
    assert result["overall"]["weak"] == dict(
        resolved=1, introduced=1, persistent=1, index=0, middle=2
    )
    assert result["overall"]["travel_delta_mm"]["reduced"] == 1
    for wrong in (lag[:-1], lag + 0.5, lag + 1):
        with pytest.raises(ValueError, match="matched"):
            paired_changes(values, ["a", "b"], wrong)


def test_preload_revisits_earlier_resets_and_checks_full_training_set(pressure):
    from g1_contact_trials import merge_slots
    from g1_traction import FIELDS, improves_preload, summarize

    first = {3: [4, 5], 7: [8, 2]}
    second = {7: [1, 8], 4: [3, 5]}
    union = merge_slots(first, second)
    assert list(union.items()) == [(3, [4, 5]), (7, [8, 2, 1]), (4, [3, 5])]
    union[3][0] = 0
    assert first[3] == [4, 5] and second[7] == [1, 8]

    def summary(floor, effort=0.9, travel=12.0, gap=6.0):
        x = np.ones((2, 2, len(FIELDS)))
        x[0, 1, 0] = floor
        x[..., 3] = effort
        x[..., 5] = travel
        x[..., 8] = gap
        return summarize(x)

    assert improves_preload(summary(0.1), summary(0.2))
    assert improves_preload(summary(0.45), summary(0.51))
    assert improves_preload(summary(0.3), summary(0.45))
    assert improves_preload(summary(2.0), summary(0.6, travel=11))
    assert not improves_preload(summary(0.51), summary(0.08, travel=1))
    assert not improves_preload(summary(0.1), summary(1.0, effort=1.0))
    assert not improves_preload(summary(0.1), summary(1.0, gap=0.0))
    with pytest.raises(ValueError, match="same preload"):
        improves_preload(summary(0.1), dict(summary(0.5), launches=3))


def test_preload_archives_rejected_steps_and_exports_previous_weights(
    pressure, tmp_path, monkeypatch
):
    import json
    from contextlib import nullcontext
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    import fit_g1_traction as fit
    from g1_traction import FIELDS

    from embodiedforge.runtime.hashing import file_sha256

    # The second batch improves its loss but regresses on a marginal
    # reset automatically carried into the refinement.
    actor = SimpleNamespace(
        direction=torch.zeros(1),
        finger_response=torch.zeros(1),
        pulses=torch.zeros(1),
        source_sha256="original",
    )
    train = np.zeros((12, 5))
    meta = {
        x: x
        for x in ("pairs_sha256", "court_sha256", "initial_pairs_sha256", "lift_sha256")
    }
    meta["training_profiles"] = 10
    monkeypatch.setattr(fit, "load", lambda *args: (object(), actor, train, meta))
    monkeypatch.setattr(fit, "verify_samples", lambda *args: None)
    monkeypatch.setattr(
        fit,
        "checkpoint",
        lambda a, m: dict(
            direction=a.direction.tolist(), feedback=a.finger_response.tolist()
        ),
    )

    def probe(source, actors, data, ids, workers, *, release=False):
        assert not release
        assert len(ids) == len(data) == 10
        result = np.ones((1, *data.shape, len(FIELDS)))
        result[..., 3] = 0.85
        result[0, 9, 4, 0] = [0.0, 0.4, 0.05][int(actor.direction.item())]
        return result

    monkeypatch.setattr(fit, "probe", probe)
    selections = iter([{4: [2, 3]}, {4: [1, 3], 2: [0, 4]}])
    monkeypatch.setattr(fit, "select_preload", lambda *a: next(selections))
    seen = []

    def batches(m, a, data, slots, **kw):
        seen.append(slots)
        return [], [SimpleNamespace(features=np.ones((2, 1)))]

    monkeypatch.setattr(fit, "batches", batches)

    class Change:
        margin = 0.01
        shape = (1,)

        def __init__(self, *args, **kwargs):
            self.start = actor.direction.item()

        def apply(self, value):
            actor.direction.fill_(self.start + float(value[0]))
            actor.finger_response.copy_(actor.direction * 2)

    monkeypatch.setattr(fit, "adjustment", Change)
    monkeypatch.setattr(fit, "_worlds_map", lambda *a, **kw: nullcontext())

    def solve(change, *args):
        change.apply(np.ones(1))
        yield dict(command_margin_rad=0.1, loss=3 - actor.direction.item())

    monkeypatch.setattr(fit, "_solve", solve)
    output = tmp_path / "output"
    fit.fit(
        tmp_path,
        tmp_path,
        tmp_path,
        output,
        updates=(1, 1),
        profiles=6,
        shots=2,
        preload=True,
    )
    assert seen == [{4: [2, 3]}, {4: [2, 3, 1], 2: [0, 4], 9: [4]}]
    run = json.loads((output / "run.json").read_bytes())
    assert len(run["stages"]) == 1
    assert run["stages"][0]["after"]["weak_count"] == 0
    assert run["rejected"][0]["after"]["weak_count"] == 1
    assert run["rejected"][0]["first"] == 2
    assert not (output / "pulses-2.npz").exists()
    assert run["rejected"][0]["pulse_sha256"] == [
        file_sha256(output / "rejected/pulses-2.npz")
    ]
    assert run["pulse_sha256"] == [
        file_sha256(output / f"pulses-{i}.npz") for i in (0, 1)
    ]
    assert json.loads((output / "checkpoint.json").read_bytes()) == dict(
        direction=[1], feedback=[2]
    )


def test_guide_load_uses_actual_forces_and_does_not_count_first_touch(pressure):
    from g1_support_sensors import PATCHES
    from g1_traction import FIELDS, RELEASE_FIELDS, transfer_values

    f = np.zeros((2, 45, 2, len(PATCHES)))
    gap = np.zeros((2, 45, 2, 3))
    little, ring = (tuple(PATCHES).index(x) for x in ("little", "ring"))
    f[0, :20, 0, ring] = 2.0
    f[0, 19:22, 0, little] = [1.0, 2.0, 3.0]
    f[0, 23, 0, little] = 0.2
    # Initially airborne. A ring-to-little handoff never unloads the guide.
    f[1, 3:8, 0, ring] = 0.8
    f[1, 8:10, 0, little] = 0.4
    f[1, 10, 0, little] = 0.09
    gap[0, 14, 1, :2] = [-0.00065, -0.00104]
    gap[1, 22, 1, :2] = [-0.00096, -0.00081]
    f[:, 12, 1, tuple(PATCHES).index("index")] = 4.9
    f[:, 40, 1, tuple(PATCHES).index("middle")] = 8.1
    cols = dict(
        zip(RELEASE_FIELDS[len(FIELDS) :], transfer_values(f, gap).T, strict=True)
    )
    np.testing.assert_array_equal(cols["guide_recontacts"], [1, 0])
    np.testing.assert_array_equal(cols["guide_little_only_ms"], [6, 4])
    np.testing.assert_allclose(cols["guide_little_impulse_mns"], [12.4, 1.78])
    np.testing.assert_array_equal(cols["last_guide_tick"], [23, 10])
    np.testing.assert_allclose(cols["max_push_depth_mm"], [1.04, 0.96])
    np.testing.assert_allclose(cols["max_middle_depth_mm"], [1.04, 0.81])
    np.testing.assert_allclose(cols["window_peak_n"], [4.9, 4.9])


def test_soft_release_selection_and_acceptance_do_not_hide_a_guide_break(pressure):
    from g1_traction import (
        RELEASE_FIELDS,
        improves_soft_release,
        select_soft_release,
        summarize,
    )

    data = np.ones((32, 9, len(RELEASE_FIELDS)))
    ids = np.arange(123, 155)

    def col(key):
        return data[..., RELEASE_FIELDS.index(key)]

    col("effort")[:] = 0.77
    col("guide_recontacts")[:] = 0
    col("index_n")[31, 4] = 0.34
    col("max_push_depth_mm")[29, 3] = 1.28
    col("peak_guide_little_n")[22, 6] = 14.3
    picks = select_soft_release(ids, data)
    assert list(picks)[:6] == ids[:6].tolist()
    assert len(picks) == 24 and all(len(slots) == 8 for slots in picks.values())
    assert 4 in picks[ids[31]] and 3 in picks[ids[29]] and 6 in picks[ids[22]]
    with pytest.raises(ValueError, match="soft release"):
        select_soft_release(ids, data[..., :-1])
    before = summarize(data)
    for key in (
        "guide_little_only_ms",
        "guide_little_impulse_mns",
        "peak_guide_little_n",
        "max_push_depth_mm",
    ):
        col(key)[:] *= 0.91
    assert improves_soft_release(before, summarize(data))
    assert not improves_soft_release(before, summarize(data), balanced=True)
    col("push_mm")[:] *= 0.98
    assert improves_soft_release(before, summarize(data), balanced=True)
    col("guide_recontacts")[2, 1] = 1
    # A complete second scan must close even a previously known return.
    old = dict(before, guide_recontacts=1)
    assert improves_soft_release(old, summarize(data))
    assert not improves_soft_release(old, summarize(data), balanced=True)
    assert not improves_soft_release(before, summarize(data))
    col("guide_recontacts")[2, 1] = 0
    col("middle_n")[29, 3] = 0.03
    assert not improves_soft_release(before, summarize(data))


def test_capsule_trial_lineage_keeps_remeasured_prefix(pressure):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from fit_g1_traction import release_lineage, trial_lineage

    reused = dict(initial_pairs_sha256="reuse")
    transfer = dict(transfer_run_sha256="pickup")
    policy = dict(**transfer, capsule_sha256="capsule")
    assert trial_lineage(policy, transfer) == policy
    assert (
        release_lineage({**transfer, **trial_lineage(policy, transfer), "unrelated": 1})
        == policy
    )
    assert trial_lineage(reused, reused) == reused
    for a, b in [
        (reused, transfer),
        (policy, reused),
        (transfer, transfer),
        (policy, dict(transfer_run_sha256="other")),
        (policy, {**transfer, **reused}),
    ]:
        with pytest.raises(ValueError, match="pickup"):
            trial_lineage(a, b)


def test_fractional_pulse_history_keeps_full_proposal(pressure, tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from audit_g1_traction import restore
    from fit_g1_traction import accept_fraction, save_pulses

    from embodiedforge.runtime.hashing import file_sha256

    actor = SimpleNamespace(
        direction=torch.tensor([1.0, -2.0], dtype=torch.float64),
        finger_response=torch.tensor([0.7], dtype=torch.float64),
    )
    change = SimpleNamespace(
        actor=actor, anchor=np.array([0.0, 0.2]), response=np.array([0.1])
    )
    history = [save_pulses(actor, tmp_path / "pulses-0.npz")]
    full = history[0]
    record = accept_fraction(change, tmp_path, history, 0.4)
    assert record["fraction"] == 0.4
    assert full == record["proposal_sha256"] == file_sha256(tmp_path / "proposal.npz")
    assert full != history[0]
    actor.direction.zero_()
    actor.finger_response.zero_()
    restore(actor, tmp_path, 0, history)
    np.testing.assert_allclose(actor.direction.numpy(), [0.4, -0.68])
    np.testing.assert_allclose(actor.finger_response.numpy(), [0.34])


def test_soft_release_verifies_full_order_and_measurements(pressure, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from evaluate_g1_traction import validated_release
    from g1_traction import FIELDS, RELEASE_FIELDS, summarize

    from embodiedforge.runtime.hashing import file_sha256

    extra = RELEASE_FIELDS[len(FIELDS) :]
    values = np.arange(3 * 2 * 4 * len(RELEASE_FIELDS), dtype=float).reshape(
        3, 2, 4, -1
    )
    raw = values[..., : len(FIELDS)]
    path = tmp_path / "release.npy"
    np.save(path, values[..., len(FIELDS) :])
    keys = ["initial", "step_4", "recalibrated"]
    info = dict(
        order=keys,
        release_fields=list(extra),
        release_sha256=file_sha256(path),
        release_summary={k: summarize(v) for k, v in zip(keys, values, strict=True)},
    )
    np.testing.assert_array_equal(validated_release(tmp_path, info, raw), values)
    with pytest.raises(ValueError, match="summaries"):
        validated_release(tmp_path, info, raw[::-1])
    np.save(path, values[::-1, ..., len(FIELDS) :])
    with pytest.raises(ValueError, match="changed"):
        validated_release(tmp_path, info, raw)


def test_guide_fingers_include_proximal_patches(pressure):
    from g1_traction import PATCHES, guide_loads

    forces = np.zeros((1, 4, 2, len(PATCHES)))
    for tip in ("ring", "ring_end", "little_end"):
        forces[..., 0, tuple(PATCHES).index(tip)] = 2.0
    hand, ring, little = guide_loads(forces)
    np.testing.assert_equal(hand, np.full((1, 4), 6.0))
    np.testing.assert_equal(ring, np.full((1, 4), 4.0))
    np.testing.assert_equal(little, np.full((1, 4), 2.0))


def test_release_extremes_include_both_regressions_and_profile_offset(pressure):
    from g1_traction import RELEASE_FIELDS, release_cases

    v = np.zeros((3, 4, 5, len(RELEASE_FIELDS)))

    def setval(stage, i, j, key, value):
        v[stage, i, j, RELEASE_FIELDS.index(key)] = value

    setval(0, 1, 4, "peak_guide_little_n", 22)
    setval(0, 2, 1, "guide_recontacts", 1)
    setval(0, 1, 3, "max_push_depth_mm", 1.01)
    setval(2, 0, 2, "guide_little_impulse_mns", 24)
    setval(2, 2, 2, "guide_little_only_ms", 12)
    setval(2, 3, 4, "max_push_depth_mm", 1.03)
    cases = release_cases(v, 123)
    assert cases["highest"] == dict(profile=124, slot=4)
    assert cases["removed"] == dict(profile=125, slot=1)
    assert cases["longest"] == dict(profile=125, slot=2)
    assert cases["adverse"] == dict(profile=123, slot=2)
    assert cases["remaining"] == dict(profile=126, slot=4)
    assert cases["deepest"] == dict(profile=124, slot=3)
    setval(2, 3, 2, "guide_recontacts", 1)
    cases = release_cases(v, 123)
    assert "removed" not in cases and cases["return"] == dict(profile=126, slot=2)
    setval(2, 0, 2, "guide_little_impulse_mns", 0)
    cases = release_cases(v, 123)
    assert "adverse" not in cases and cases["longer"] == dict(profile=125, slot=2)
    setval(2, 2, 2, "guide_little_only_ms", 0)
    setval(2, 2, 3, "peak_guide_little_n", 1)
    assert release_cases(v, 123)["rise"] == dict(profile=125, slot=3)
    with pytest.raises(ValueError, match="three matched"):
        release_cases(v[:2], 123)


@pytest.mark.parametrize(
    "objective", ["soft_release_loss", "balanced_release_loss", "pad_traction_loss"]
)
def test_guide_handoff_differentiates_both_sides_of_a_moving_gap(pressure, objective):
    pytest.importorskip("casadi")
    from g1_contact_loss import NormalEquations

    from embodiedforge.basketball.contact_tangent import SlidingSeries

    def cost(z):
        gap = np.full((84, 2, 5), -0.00076)
        gap[20, 0, 3] = -0.000478 + z[0]
        gap[21, 0, 3] = -0.00058 + z[1]
        gap[22, 0, 2] = -0.000021 + z[2]
        force = np.full((84, 2, 6), 8.0)
        force[21, 0, 3] = 10.0 + z[3]
        force[21, 0, 2] = 3.0 + z[4]
        a, b, c = np.zeros((3, 84, 2))
        s = SlidingSeries(a, b, c, force, gap, np.zeros((84, 2, 3, 3)))
        ds = SlidingSeries(*(np.zeros((*x.shape, 5)) for x in vars(s).values()))
        ds.tips_m[20, 0, 3, 0] = ds.tips_m[21, 0, 3, 1] = ds.tips_m[22, 0, 2, 2] = 1.0
        ds.region_n[21, 0, 3, 3] = ds.region_n[21, 0, 2, 4] = 1.0
        obj = NormalEquations(5)
        getattr(pressure, objective)(obj, s, ds)
        return obj

    base = cost(np.zeros(5))
    for i, h in enumerate((1e-8, 1e-8, 1e-8, 1e-4, 1e-4)):
        dz = np.eye(5)[i] * h
        slope = (cost(dz).loss - cost(-dz).loss) / (2 * h)
        assert slope == pytest.approx(2 * base.gradient[i], rel=3e-6)


def test_deployed_handoff_uses_identical_release_window_and_accounting(pressure):
    from g1_finger_loads import HANDOFF_FIELDS, guide_handoff
    from g1_traction import FIELDS, RELEASE_FIELDS, transfer_values

    from embodiedforge.basketball.grip_history import START
    from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS, region
    from embodiedforge.basketball.motion import CUP_END

    lag = 7
    loads = np.zeros((CUP_END + lag + 1, 2, len(PATCHES)))
    ring, little = (list(PATCHES).index(k) for k in ("ring", "little"))
    t = START + lag
    loads[t - 1, 0, little] = 500
    loads[t : t + 18, 0, ring] = 2.8
    loads[t + 17 : t + 20, 0, little] = 1.5
    loads[t + 23, 0, little] = 0.08
    loads[-1, 0, ring] = 600
    regions = loads @ np.eye(len(REGIONS))[[region(k) for k in PATCHES]]
    got = guide_handoff(regions, lag)
    values = transfer_values(loads[None, t:-1], np.zeros((1, CUP_END - START, 2, 3)))
    expected = dict(zip(RELEASE_FIELDS[len(FIELDS) :], values[0], strict=True))
    assert got == {k: expected[k] for k in HANDOFF_FIELDS}
    assert got["last_guide_tick"] == 23 and got["guide_recontacts"] == 1
    assert got["guide_little_only_ms"] == 4
    with pytest.raises(ValueError, match="delayed"):
        guide_handoff(regions[:-2], lag)
    with pytest.raises(ValueError, match="guide"):
        guide_handoff(-regions, lag)


def test_handoff_panel_keeps_delay_pairs_and_recounts_returns(pressure):
    from g1_finger_loads import HANDOFF_FIELDS, summary
    from review_g1_shot import handoff_bins

    def event(solo, returns):
        record = dict.fromkeys(HANDOFF_FIELDS, 0)
        record.update(guide_little_only_ms=solo, guide_recontacts=returns)
        return record

    pairs = [
        (0, dict(previous=event(4, 1), current=event(2, 0))),
        (10, dict(previous=event(2, 0), current=event(8, 2))),
        (0, dict(previous=event(6, 0), current=event(6, 0))),
    ]
    group = dict(trials=len(pairs))
    for key in ("previous", "current"):
        group[key] = dict(handoff=summary([row[key] for _, row in pairs]))
    all_rows, fast, slow = handoff_bins(pairs, group)
    assert [fast["delay"], slow["delay"]] == [0, 20]
    assert fast["shorter"] == 1 and slow["longer"] == 1
    assert all_rows["largest"] == 1 and all_rows["duration"] == 8
    assert all_rows["returns"] == [1, 1]
    assert fast["returns"] == [1, 0]
    with pytest.raises(ValueError, match="Missing handoff"):
        handoff_bins(pairs[:-1], group)
    with pytest.raises(ValueError, match="delay"):
        handoff_bins([(11, row) for _, row in pairs], group)
    pairs[1][1]["current"]["guide_recontacts"] = 0
    with pytest.raises(ValueError, match="differs from summary"):
        handoff_bins(pairs, group)


def test_propulsion_path_differentiates_the_complete_two_tip_distance(pressure):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    from g1_contact_loss import NormalEquations

    rng = np.random.default_rng(764281)
    speed = rng.normal(0.0, 0.1, (84, 2, 3, 3))
    delta = rng.normal(0.0, 0.2, (*speed.shape, 3))
    delta[:11, ..., 1] = 5
    delta[11:40, ..., 1] = 0
    delta[40:, ..., 1] = 5
    delta[:, :, 0:2, :, 2] = 0

    def cost(x):
        term = NormalEquations(3)
        pressure.propulsion_path(
            term,
            SimpleNamespace(slip_m_s=speed + delta @ x),
            SimpleNamespace(slip_m_s=delta),
            0.05,
        )
        return term

    ref = cost(np.zeros(3))
    assert abs(ref.gradient[0]) > 1e-5
    assert not ref.gradient[1:].any()
    for i in range(3):
        z = np.eye(3)[i] * 1e-6
        slope = (cost(z).loss - cost(-z).loss) / 2e-6
        assert slope == pytest.approx(2 * ref.gradient[i], rel=2e-7, abs=1e-8)


def test_balance_mines_weak_tips_and_recontacts_across_all_training_groups(pressure):
    from g1_support_cases import CORNERS
    from g1_traction import RELEASE_FIELDS, sample, select_balanced_release

    n = 100
    train = np.zeros((n, 12), dtype=[("dynamic", "f8", (7,))])
    train["dynamic"] = np.asarray(CORNERS[:n])[:, None, :]
    anchor = sample(train, 6)
    neutral = np.setdiff1d(np.arange(n), anchor)
    a, b = neutral[-2:]
    z = np.full((*train.shape, len(RELEASE_FIELDS)), 2.5)
    z[..., RELEASE_FIELDS.index("guide_recontacts")] = 0
    z[a, 11, RELEASE_FIELDS.index("guide_recontacts")] = 1
    z[b, 8, RELEASE_FIELDS.index("middle_n")] = 0.4
    z[b, 9, RELEASE_FIELDS.index("index_n")] = 0.2
    picks = select_balanced_release(train, z)
    assert list(picks)[:6] == list(anchor)
    assert picks[a][0] == 11 and picks[b][:2] == [8, 9]
    assert len(picks) == 74 and all(len(set(row)) == 5 for row in picks.values())
    assert (
        select_balanced_release(train, z, 6, 1).keys() == dict.fromkeys(anchor).keys()
    )
    with pytest.raises(ValueError, match="training partition"):
        select_balanced_release(train, z[:-1])
    z[0, 0, -1] = np.nan
    with pytest.raises(ValueError, match="training partition"):
        select_balanced_release(train, z)


def test_pad_traction_follows_unloaded_moving_finger_and_guide(pressure):
    pytest.importorskip("casadi")
    from g1_contact_loss import NormalEquations

    from embodiedforge.basketball.contact_tangent import SlidingSeries

    def measure(z):
        gap = np.full((84, 2, 5), -0.00086)
        gap[10, 1, 1] = 0.00016 + z[0]
        gap[11, 1, 1] = 0.00023 + z[1]
        gap[12, 1, 1] = -0.00127 + z[2]
        f = np.full((84, 2, 6), 8.0)
        f[10:12, 1, 1] = 0.0
        f[12, 1, 1] = 33.5 + z[3]
        f[26, 1, 0] = 0.72 + z[4]
        v = np.zeros((84, 2, 3, 3))
        v[11, 1, 1, 1] = 0.122 + z[5]
        a, b, c = np.full((3, 84, 2), 10.0)
        f[18, 0] = 0.0
        f[18, 0, 0] = 0.98 + z[6]
        series = SlidingSeries(a, b, c, f, gap, v)
        ds = SlidingSeries(*(np.zeros((*x.shape, 7)) for x in vars(series).values()))
        for i in range(3):
            ds.tips_m[10 + i, 1, 1, i] = 1.0
        ds.region_n[12, 1, 1, 3] = ds.region_n[26, 1, 0, 4] = 1.0
        ds.slip_m_s[11, 1, 1, 1, 5] = 1.0
        ds.region_n[18, 0, 0, 6] = 1.0
        obj = NormalEquations(7)
        pressure.pad_traction_loss(obj, series, ds)
        return obj

    result = measure(np.zeros(7))
    assert np.all(result.gradient != 0)
    for j, h in enumerate([1e-9] * 3 + [1e-4, 1e-4, 1e-5, 1e-4]):
        delta = np.eye(7)[j] * h
        fd = (measure(delta).loss - measure(-delta).loss) / (2 * h)
        assert fd == pytest.approx(2 * result.gradient[j], rel=3e-6)


def test_pressure_refinement_binds_the_exact_anchor(pressure, tmp_path):
    from types import SimpleNamespace

    pytest.importorskip("casadi")
    torch = pytest.importorskip("torch")
    from fit_g1_pad_pressure import restore_anchor

    from embodiedforge.runtime.hashing import file_sha256

    weights = np.arange(6.0).reshape(2, 3)
    actor = SimpleNamespace(
        ball_response=SimpleNamespace(arm=torch.zeros((2, 3), dtype=torch.float64))
    )
    path = tmp_path / "anchor.npy"
    np.save(path, weights)
    fit = dict(traction_from=dict(arm_sha256=file_sha256(path)), pressure_forecast=True)
    result = restore_anchor(tmp_path, fit, actor)
    np.testing.assert_array_equal(result, weights)
    np.testing.assert_array_equal(actor.ball_response.arm.numpy(), weights)
    with pytest.raises(ValueError, match="guide|forecast"):
        restore_anchor(tmp_path, dict(fit, guide_mm=4.0), actor)
    with pytest.raises(ValueError, match="fixed arm"):
        restore_anchor(tmp_path, {}, actor)
    np.save(path, weights + 0.001)
    with pytest.raises(ValueError, match="changed"):
        restore_anchor(tmp_path, fit, actor)


def test_delayed_push_path_filters_each_tip_and_integrates_speed(pressure):
    import g1_pad_motion as motion

    shape = (motion.STEPS, 2)
    load = np.ones(shape)
    speed = np.zeros((*shape, 3))
    speed[:, 0, 0] = 0.1
    speed[::2, 0, 0] *= -1  # repeated reversals cannot cancel travel
    speed[:, 1, 1:] = [0.03, 0.04]
    i = motion.WINDOW.start
    load[i, 0] = 0.1
    load[i + 1, 1] = 0
    table = motion.paths(load, speed)
    np.testing.assert_array_equal(table[:i], 0)
    np.testing.assert_allclose(table[i], [0, 0.1])
    np.testing.assert_allclose(table[-1], [5.6, 2.8])
    np.testing.assert_array_equal(np.diff(table[motion.WINDOW.stop - 1 :], axis=0), 0)
    speed[-1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        motion.paths(load, speed)
    with pytest.raises(ValueError):
        motion.paths(load[:1], np.zeros((1, 2, 3)))


def test_deployed_slide_keeps_weakest_and_adverse_shots(pressure):
    import g1_pad_motion as motion

    def trial(i, mm, deployed=False):
        return dict(
            total_mm=mm,
            pair_ms=56 if i == 1 else 58,
            weakest_n=[1.0, 0.0, 2.0][i],
            velocity_error_m_s=2e-15,
            handoff=dict(
                guide_little_only_ms=2 * i,
                guide_little_impulse_mns=[20.0, 70.0, 60.0][i],
                peak_guide_little_n=[6.0, 11.0, 8.0][i],
                guide_recontacts=int(deployed and i == 1),
            ),
        )

    before = [trial(i, mm) for i, mm in enumerate([8.0, 16.0, 17.0])]
    after = [trial(i, mm, True) for i, mm in enumerate([9.0, 13.0, 15.0])]
    table = [before, before, after]
    selection = motion.select(table)
    assert selection == {
        "peak": 1,
        "typical": 2,
        "travel": 2,
        "adverse": 0,
        "weakest": 1,
        "return": 1,
    }
    chapters = list(motion.chapters(selection))
    assert len(chapters) == 8
    assert [item["case"] for item in chapters if item["stage"] == 1] == [
        "peak",
        "travel",
    ]
    groups = [motion.aggregate(r) for r in table]
    assert groups[2]["full"] == 2
    assert groups[2]["shortest_ms"] == 56
    assert groups[2]["recontacts"] == 1
    manifest = dict(policy_sha256="a")
    history = dict(
        history=[{}, {}],
        trials=[0, 1, 2],
        traction_from={},
        motion=dict(
            **manifest,
            pairs_sha256="b",
            pickup="teacher-onnx",
            table=table,
            groups=groups,
            selection=selection,
        ),
    )
    pairs = [
        dict(trial=i, handoff=dict(current=row["handoff"]))
        for i, row in enumerate(after)
    ]
    assert motion.validate(history, pairs, manifest, "b") is history["motion"]
    with pytest.raises(ValueError):
        motion.validate(history, pairs[::-1], manifest, "b")
    with pytest.raises(ValueError):
        motion.validate(history, pairs, manifest, "c")
    selection["adverse"] = 1
    with pytest.raises(ValueError):
        motion.validate(history, pairs, manifest, "b")
    selection["adverse"] = 0
    pairs[0]["handoff"]["current"] = {}
    with pytest.raises(ValueError):
        motion.validate(history, pairs, manifest, "b")
