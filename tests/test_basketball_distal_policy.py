"""Distal APG training must retain physical splits and the existing policy inputs."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def training(monkeypatch):
    for package in ("casadi", "mujoco", "torch", "scipy"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import fit_g1_distal_policy

    return fit_g1_distal_policy


def test_entry_search_checks_combined_actuation_before_evaluating(
    training, monkeypatch
):
    import fit_g1_substep_release as opt

    from embodiedforge.basketball.adaptive import ENTRY_LIMIT_RAD

    basis = np.zeros((opt.WINDOW, 29, 1))
    basis[1, 22, 0] = 1
    prior = basis[..., 0] * 0.04
    initial = prior.copy()
    attempted = []

    def evaluate(pool, worlds, wave, design, *, linearize):
        x = wave[1, 22]
        attempted.append(x)
        assert abs(wave + prior).max() <= ENTRY_LIMIT_RAD
        eq = SimpleNamespace(
            gram=np.array([[0.9999]]), gradient=np.array([-0.05]), loss=1 - x
        )
        return eq, dict(
            saturated=0, max_demand=0.8, min_push_n=3, mean_centered_clearance_mm=x
        )

    monkeypatch.setattr(opt, "pulse_basis", lambda: basis)
    monkeypatch.setattr(opt, "evaluate", evaluate)
    history, waves = opt.optimize(
        None, [], 1, max_pulse_rad=ENTRY_LIMIT_RAD, pulse_offset=prior
    )
    assert history[-1]["fraction"] == 0.3
    np.testing.assert_allclose(attempted, [0, 0.015], atol=1e-14)
    np.testing.assert_array_equal(prior, initial)
    assert np.abs(waves + prior).max() == pytest.approx(0.055)
    with pytest.raises(ValueError, match="Initial pulse"):
        opt.optimize(None, [], 1, max_pulse_rad=ENTRY_LIMIT_RAD, pulse_offset=prior * 2)


def test_pilot_keeps_original_anchors_and_ranks_unseen_regressions(training):
    arc = training.arc
    n = arc.ADDITIONAL + 5
    initial = np.zeros(n, dtype=arc.FIELDS)
    initial["error_mm"] = np.arange(n) * 4.0
    trial = initial.copy()
    trial["error_mm"] += np.arange(n)[::-1] // 2
    anchors = [3, 0, n - 1]
    expected = anchors + [i for i in range(n) if i not in anchors][: arc.ADDITIONAL]
    assert arc.additional_rows(anchors, initial, trial) == expected
    assert anchors == [3, 0, n - 1]
    for bad in ([0, 0], [n], [1, -1], list(range(6))):
        with pytest.raises(ValueError, match="pilot"):
            arc.additional_rows(bad, initial, trial)
    trial["error_mm"][3] = np.nan
    with pytest.raises(ValueError, match="pilot"):
        arc.additional_rows(anchors, initial, trial)


def test_pressure_calibration_cannot_hide_a_regression_in_one_family(training):
    arc = training.arc
    group = np.zeros(6, dtype=arc.MIXED_ACTIVE)
    group["stress"][-2:] = 1
    prior = group["initial"]
    prior["min_sole_n"] = 15
    prior["min_pair_n"] = 3
    prior["swept_mm"] = 1.0
    prior["error_mm"] = 5.0
    group["result"] = prior
    group["result"]["error_mm"] = 3.0
    group["result"]["swept_mm"] = 1.5
    bounds = dict(min_margin_rad=0.01)
    report = arc.families(group, bounds)
    assert [r["result"]["count"] for r in report.values()] == [4, 2]
    group["result"]["error_mm"][-2:] = 5.1
    assert arc.accept(prior, group["result"], bounds)[1]["mean_error_mm"] < 5.0
    with pytest.raises(ValueError, match="accuracy"):
        arc.families(group, bounds)
    with pytest.raises(ValueError, match="stress"):
        arc.families(group[:4], bounds)


def test_entry_replay_distinguishes_pilot_and_final_proposals(training):
    from g1_substep_release import WINDOW

    arc = training.arc
    ids = [4, 8, 2]
    history = [dict(update=i, shots=3, loss=8 - i) for i in range(3)]
    candidate = dict(
        training_rows=ids,
        preserve=True,
        guard_growth=True,
        history=history,
        checks=[dict(update=i, relative_error=0.000001) for i in (0, 2, 0, 2)],
    )
    waves = np.zeros((3, WINDOW, 29))
    arc.verify_proposal(candidate, waves, ids, 2, True)
    for bad in (
        dict(candidate, guard_growth=False),
        dict(candidate, training_rows=ids[::-1]),
        dict(candidate, checks=candidate["checks"][:2]),
        dict(candidate, history=[*history[:2], dict(history[2], loss=-np.inf)]),
    ):
        with pytest.raises(ValueError, match="training history"):
            arc.verify_proposal(bad, waves, ids, 2, True)
    waves[1, 4, 0] = 0.001
    with pytest.raises(ValueError, match="bounded"):
        arc.verify_proposal(candidate, waves, ids, 2, True)


def test_growth_cost_derivative_through_descending_crossing(training):
    from g1_contact_loss import NormalEquations
    from g1_entry_loss import DT, arc_loss, free_flight

    state = np.zeros(84)
    state[38] = 2.4
    state[78:81] = [2.8, 0.2, 4.5]
    tangent = np.zeros((84, 1))
    tangent[[36, 37, 38, 78, 79, 80], 0] = [0.2, -0.03, 0.05, 0.03, -0.05, 0.01]
    xy, _, apex, _ = free_flight(state, tangent, DT)
    target = xy - [0.004, 0.003]
    data = dict(
        shift=[0.0],
        target=target,
        crossing=target + [0.0005, 0],
        horizontal_velocity=state[78:80],
        apex_m=apex,
    )

    def growth(change):
        values = []
        for guard in (False, True):
            loss = NormalEquations(1)
            arc_loss(
                loss,
                data,
                state + change * tangent[:, 0],
                tangent,
                preserve=True,
                distal=True,
                guard_growth=guard,
            )
            values.append([loss.loss, 2 * loss.gradient[0]])
        return np.subtract(values[1], values[0])

    h = 1e-7
    penalty, slope = growth(0)
    assert penalty == pytest.approx(
        sum(
            ((0.0045 - a) / s) ** 2
            for a, s in [(0.00088, 0.000021), (0.00198, 0.000008)]
        )
    )
    assert slope == pytest.approx((growth(h)[0] - growth(-h)[0]) / (2 * h), rel=1e-7)
    data["crossing"] = xy
    np.testing.assert_array_equal(growth(0), [0, 0])


def test_stress_sampling_repeats_only_declared_training_rows(training):
    margin = np.array([7.0, 11.0, 22.0, 2.0])
    swept = np.array([5.5, 2.0, 8.0, 1.5])
    order = training.aim.weighted_indices(margin, swept)
    np.testing.assert_array_equal(order[:4], np.arange(4))
    np.testing.assert_array_equal(np.bincount(order), [3, 4, 1, 10])
    np.testing.assert_array_equal(order, training.aim.weighted_indices(margin, swept))
    for bad in (swept[:-1], swept[:, None], swept + np.nan):
        with pytest.raises(ValueError, match="paired"):
            training.aim.weighted_indices(margin, bad)


def test_stress_film_keeps_the_population_for_duplicate_shard_numbers(training):
    pytest.importorskip("PIL")
    import record_g1_distal_policy as film

    active = np.zeros(2, dtype=training.arc.MIXED_ACTIVE)
    active["stress"] = [0, 1]
    active["slot"] = 31
    active["initial"]["swept_mm"] = [2.0, -1.0]
    assert film.challenge(active)["stress"] is True
    active["shard"][1] = training.challenge.VALIDATION[0]
    assert int(active["shard"][1]) in training.TRAIN
    with pytest.raises(ValueError, match="training"):
        film.challenge(active)
    active["initial"]["swept_mm"] = [-2.0, 1.0]
    assert film.challenge(active)["stress"] is False


def test_robust_aim_is_explicit_and_preserves_the_legacy_pipeline(
    training, monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_distal import pipeline

    specs = [tmp_path / key for key in ("original", "surfaces", "out", "regular")]
    stress = tmp_path / "stress"
    original = dict(pipeline(*specs, videos=True))
    assert "robust" not in original and "validate-stress" not in original
    for opts in (
        dict(robust=True),
        dict(stress_data=specs[-1]),
        dict(stress_data=stress),
    ):
        with pytest.raises(ValueError):
            dict(pipeline(*specs, **opts))
    stages = dict(
        pipeline(*specs, videos=True, rubber_hand=True, stress_data=stress, robust=True)
    )
    assert "certificate" not in original
    assert stages["certificate"] == ["g1_rubber_geometry.py", specs[2] / "geometry"]
    assert [x for x in stages if x.startswith("stress-collect-")] == [
        f"stress-collect-{i:02d}" for i in range(12)
    ]
    assert "--fit-robust" in stages["robust"] and "--robust" in stages["entry-fit"]
    for k in ("history", "robust", "entry-fit"):
        args = stages[k]
        assert args[args.index("--stress-data") + 1] == stress
    assert "--stress" in stages["validate-stress"]
    assert (
        list(stages).index("robust")
        < list(stages).index("entry-fit")
        < list(stages).index("validate")
    )


def test_no_mixing_development_or_validation_profiles(training):
    assert sorted(
        (*training.TRAIN, *training.DEVELOPMENT, *training.VALIDATION)
    ) == list(range(17))
    for i in (*training.DEVELOPMENT, *training.VALIDATION, True, -1, 17):
        with pytest.raises(ValueError, match="reserved"):
            training.selection(None, None, None, i)


def test_contact_selection_keeps_worst_load_aim_and_drive_per_profile(training):
    rows = np.zeros((15, 28), dtype=training.trials.SAMPLE)
    scores = rows["metrics"]
    scores["min_pair_n"][:, 17] = -1
    scores["max_demand"][:, 23] = 2
    scores["swept_mm"][:, 11] = -1
    ids = training.contact.select(rows, 6)
    assert ids == training.contact.select(rows, 6)
    assert len(ids) == len(set(ids)) == 30
    for k in range(0, 30, 5):
        assert [j for _, j in ids[k : k + 3]] == [11, 23, 17]
        assert len({i for i, _ in ids[k : k + 5]}) == 1
    with pytest.raises(ValueError):
        training.contact.select(rows, 16)


def test_pressure_and_aim_fold_land_on_the_same_right_arm_joints(training):
    from embodiedforge.basketball.cupped import PulsePolicy

    contact = training.contact
    torch = training.torch
    rng = np.random.default_rng(14823)
    n = 21
    actor = SimpleNamespace(
        pulses=torch.from_numpy(rng.normal(size=(84, 10))),
        direction=torch.zeros((9, 170), dtype=torch.float64),
        scale=torch.linspace(0.09, 0.29, 17, dtype=torch.float64),
        base=torch.zeros((84, 29), dtype=torch.float64),
        ball_response=SimpleNamespace(arm=torch.zeros((14, 170), dtype=torch.float64)),
    )
    coeff = rng.normal(size=(18, 60)) * 0.00052
    contact.fold(actor, coeff)
    d, y = torch.from_numpy(rng.uniform(-1.1, 1.1, (2, n, 1)))
    pressure = torch.from_numpy(rng.normal(size=(n, 14)))
    actual = PulsePolicy.commands(actor, PulsePolicy.weights(actor, d, y))
    actual[:, :, 12:] += actor.pulses @ (pressure @ actor.ball_response.arm).reshape(
        n, 10, 17
    )
    inputs = torch.cat((d, d * d, y, y * d, pressure), dim=1).numpy()
    np.testing.assert_allclose(
        actual.numpy(),
        np.einsum("sk,ijk->sij", inputs @ coeff, contact.basis(actor)),
        atol=2.0e-15,
        rtol=0,
    )
    assert not actual[:, :, :22].any() and not actual[:, :, 26].any()
    for bad in (coeff[:17], coeff[:, :-1], np.full_like(coeff, np.nan)):
        with pytest.raises(ValueError):
            contact.fold(actor, bad)


def test_normalized_aim_retains_linear_mapping_and_rejects_bad_snapshot(training):
    torch = training.torch
    nn = torch.nn
    aim = training.aim
    rng = np.random.default_rng(4891)
    x = torch.from_numpy(rng.normal(size=(22, 9))).float()
    x[:, 3] = 3.0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(920)
        model = nn.Sequential(nn.Linear(9, 12), nn.Tanh(), nn.Linear(12, 2)).double()
    f, center, scale = aim.normalize(model, x)
    shifted = f((x - center) * scale)
    y = aim._fold(f.double(), scale.double(), center.double())(x.double())
    torch.testing.assert_close(y, shifted.double(), atol=3e-7, rtol=0)
    response = SimpleNamespace(nominal=model, inverse=model)
    weights = {"nominal": np.full((1, 5), np.nan)}
    with pytest.raises(ValueError, match="weights"):
        aim.restore(response, weights, 0)


def test_stress_draws_span_all_bands_and_isolate_physical_profiles(training):
    import g1_distal_stress as stress

    assert sorted((*stress.TRAINING, *stress.DEVELOPMENT, *stress.VALIDATION)) == list(
        range(12)
    )
    for i in (*stress.DEVELOPMENT, *stress.VALIDATION):
        with pytest.raises(ValueError, match="reserved"):
            stress.load(None, None, None, i)
    for i in (-1, 12, True):
        with pytest.raises(ValueError):
            stress.population(i)
    for index in (0, 1, 3, stress.PROFILES * 8):
        rows, sigma, seed = stress.reset(index)
        repeat, sigma2, seed2 = stress.reset(index)
        np.testing.assert_array_equal(rows, repeat)
        assert (sigma, seed) == (sigma2, seed2)
        assert len(rows) == training.trials.SHOTS == 28
        for key in ("dynamic", "shift"):
            assert (rows[key] == rows[key][0]).all()
        for j, (a, b) in enumerate(stress.BANDS):
            block = rows[j * 4 : j * 4 + 4]
            assert sorted(block["lag"]) == [0, 4, 7, 10]
            d = np.linalg.norm(block["target"], axis=-1)
            assert np.all((a <= d) & (d < b))


def test_training_trial_and_native_noise_slot_match_the_original_reset(training):
    import audit_g1_distal_policy as audit

    s = training.TRAIN[1]
    slot = 113
    count = training.trials.SHOTS
    batch, sigma, seed = training.trials.reset(
        training.trials.FIRST + s * training.trials.PER_SHARD + slot // count
    )
    row = batch[slot % count]
    spot, opts = audit.condition(s, slot, row)
    np.testing.assert_allclose(spot.target, row["target"], atol=1.0e-13, rtol=0)
    assert spot.yaw == 0.0
    assert opts["delay"] == row["lag"]
    assert (
        opts["encoder_sigma"],
        opts["noise_seed"],
        opts["noise_slot"],
        opts["noise_batch"],
    ) == (sigma, seed, slot % count, count)
    with pytest.raises(AssertionError):
        audit.condition(s, slot + 1, row)
    for bad in (-1, True, count * training.trials.PER_SHARD):
        with pytest.raises(ValueError):
            audit.condition(s, bad, row)


@pytest.mark.parametrize("shard", [0, 8, 9, 11])
def test_full_hand_stress_replays_keep_the_exact_offset_and_encoder_batch(
    training, shard
):
    import audit_g1_distal_policy as audit
    import g1_distal_stress as stress

    index = stress.PROFILES * audit.SHOTS - 3
    profile, slot = divmod(index, audit.SHOTS)
    draws, sigma, seed = stress.reset(shard * stress.PROFILES + profile)
    row = draws[slot]
    spot, parameters = audit.condition(shard, index, row, stress=True)
    np.testing.assert_allclose(spot.target, row["target"], atol=1e-13, rtol=0)
    np.testing.assert_array_equal(parameters["offset"], row["offset"])
    assert parameters["delay"] == row["lag"]
    assert (
        parameters["encoder_sigma"],
        parameters["noise_seed"],
        parameters["noise_slot"],
    ) == (sigma, seed, slot)
    with pytest.raises(ValueError):
        audit.condition(shard, index + 3, row, stress=True)
    with pytest.raises(ValueError):
        audit.condition(12, index, row, stress=True)
    with pytest.raises(AssertionError):
        audit.condition(shard, index, row)


def test_matched_handoff_shares_the_initial_batch_and_closed_prefix_only(training):
    import compare_g1_distal_policy as pair

    rows = np.zeros((3, 28), dtype=pair.audit.samples.SAMPLE)["launch"]
    changed = rows.copy()
    assert pair.PREFIX == 150
    changed["angles"][..., pair.PREFIX :] += 1e-6
    changed["state"][..., -1] += 0.05
    pair.check_inputs(rows, changed)
    for key in pair.INPUTS:
        bad = changed.copy()
        bad[key][1, 17] += 1
        with pytest.raises(ValueError, match=key):
            pair.check_inputs(rows, bad)
    changed["angles"][..., pair.PREFIX - 1] = -0.0
    with pytest.raises(ValueError, match="angles"):
        pair.check_inputs(rows, changed)
    with pytest.raises(ValueError, match="Incompatible"):
        pair.check_inputs(rows, changed.reshape(-1))


def test_matched_handoff_requires_new_lifts_and_verified_parent(
    training, monkeypatch, tmp_path
):
    import compare_g1_distal_policy as pair
    import fit_g1_arm_handoff as handoff

    roots = tmp_path / "old", tmp_path / "new"
    first = dict(court_sha256="court", policy_sha256="old", seed=7)
    second = dict(first, policy_sha256="new")

    def evidence(base, sha):
        return dict(base=base, profiles=[dict(releases_sha256=sha)])

    scores = np.zeros((2, 8), dtype=pair.audit.COLUMNS)
    p = evidence(first, "a")
    q = evidence(second, "b")
    assert pair.scheme(roots, [p, p], scores) == dict(kind=pair.SAME)
    scores[1]["base"]["error_mm"] = 10
    with pytest.raises(ValueError, match="identical lifts"):
        pair.scheme(roots, [p, p], scores)
    with pytest.raises(ValueError, match="fresh"):
        pair.scheme(roots, [p, evidence(second, "a")], scores)
    with pytest.raises(ValueError, match="sampler"):
        pair.scheme(roots, [p, evidence(dict(second, seed=6), "b")], scores)

    expected = roots[1] / "base/train"
    expected.mkdir(parents=True)
    (expected / "run.json").write_text("{}")
    calls = []
    monkeypatch.setattr(handoff, "verify", lambda a, b: calls.append((a, b)))
    result = pair.scheme(roots, [p, q], scores)
    assert calls == [(roots[0] / "entry", expected)]
    assert result["kind"] == pair.HANDOFF
    assert result["release_batches"] == [["a", "b"]]
    assert result["handoff_sha256"] == pair.file_sha256(expected / "run.json")
    assert result["prefix_width"] == 150


def test_matched_population_counts_aim_regressions_and_real_contacts_separately(
    training,
):
    import compare_g1_distal_policy as compare

    old = np.zeros(4, dtype=training.arc.FIELDS)
    old["error_mm"] = [5.0, 1.0, 3.0, 6.0]
    old["swept_mm"] = [-0.2, 1, 2, 2]
    new = old.copy()
    new["error_mm"] = [1.0, 6.0, 6.0, 3.0]
    new["swept_mm"] = [0.3, -1, 2, 2]
    result = compare.matched(old, new)
    assert result["better_by_3mm"] == 1
    assert result["current"]["worse_by_3mm"] == 1
    assert result["current"]["new_touches"] == 1
    assert result["max_gain_mm"] == 4.0 and result["max_loss_mm"] == 5.0
    with pytest.raises(ValueError, match="Unpaired"):
        compare.matched(old, new[:-1])
    new["swept_mm"][1] = np.nan
    with pytest.raises(ValueError, match="comparison"):
        compare.matched(old, new)
    swish = dict(
        made=True,
        swish=True,
        rim_contact=False,
        motion_valid=True,
        clearance_lower_mm=0.3,
    )
    tight = dict(swish, swish=False, clearance_lower_mm=-0.1)
    hit = dict(tight, rim_contact=True, clearance_lower_mm=-1.2)
    assert compare.arena_stats(
        [hit, tight, swish, dict(swish, motion_valid=False)]
    ) == dict(
        shots=4,
        made=4,
        valid_swishes=1,
        invalid=1,
        rim_contacts=1,
        min_clearance_mm=-1.2,
    )


def test_choose_all_failed_native_windows_and_rank_each_risk(training):
    import audit_g1_distal_policy as audit

    scores = np.zeros(35, dtype=audit.FIELDS)
    scores["swept_mm"] = 10
    scores["min_pair_n"] = 1
    scores["min_sole_n"] = 5
    scores["max_speed"][28:33] = 1
    for j, (key, v) in enumerate(
        (
            ("swept_mm", 0),
            ("max_demand", 1),
            ("guard_n", 1),
            ("guide_recontacts", 1),
            ("min_pair_n", 0.09),
            ("error_mm", 15),
            ("min_sole_n", -1),
            ("peak_digit_n", 28),
        )
    ):
        scores[key][8 + j] = v
    selected = audit.choose(scores)
    assert len(selected) == len(set(selected))
    assert set(range(8, 16)) | set(range(28, 33)) <= set(selected)
    assert selected == audit.choose(scores)


def test_distal_film_selects_by_prior_and_checks_delayed_prefix(training):
    pytest.importorskip("PIL")
    import record_g1_distal_policy as film

    active = np.zeros(3, dtype=training.arc.ACTIVE)
    active["shard"] = training.TRAIN[1]
    active["slot"] = [3, 4, 5]
    active["initial"]["swept_mm"] = [1.0, -1.0, 0.5]
    active["result"]["swept_mm"] = [-0.5, 2.0, 3.0]
    assert film.challenge(active)["index"] == 4
    active["shard"][1] = training.VALIDATION[0]
    with pytest.raises(ValueError, match="training"):
        film.challenge(active)
    n = film.grip.START
    cmds = np.zeros((4, 2, film.STEPS, 29))
    cmds[2, 1, n + 7, 2] = 1.0e-6
    assert film.validate_commands(cmds, 7) == 1.0e-6
    cmds[1, 1, n + 6, 2] = 1.0e-6
    with pytest.raises(AssertionError):
        film.validate_commands(cmds, 7)
    cmds[1, 1, n + 6, 2] = 0
    cmds[3, 0, n + 1, 5] = 0.001
    with pytest.raises(ValueError, match="Exported"):
        film.validate_commands(cmds, 7)


def test_distal_film_visits_each_checkpoint_without_retiming_the_comparison(training):
    pytest.importorskip("PIL")
    import render_g1_distal_policy as render

    sequence = [
        dict(stage=k, step=i)
        for i, k in enumerate(
            ["base", "apg", "apg", "aim", "refined", "robust", "entry", "export"]
        )
    ]
    plan = list(render.schedule(sequence, 7, [724, 708]))
    assert [r.index for r in plan if r.mode == "updates"] == list(range(len(sequence)))
    for k in ("open", "hands", "rim", "close"):
        frames = [r for r in plan if r.mode == k]
        assert all(
            0 <= f.tick <= render.STEPS and f.count >= 1 and f.stride >= 1
            for f in frames
        )
        assert all(
            a.tick + a.stride == b.tick
            for a, b in zip(frames[:-1], frames[1:], strict=True)
        )
    assert any(f.mode == "rim" and f.tick == 724 and f.count > 1 for f in plan)
    assert any(f.mode == "hands" and f.tick == 201 and f.count > 1 for f in plan)
    assert (
        render.outcome(
            dict(swish=False, rim_contact=False, board_contact=False, made=True)
        )[0]
        == "命中 · 余量不足"
    )
