"""The arm update must use the live handoff, preserve the early action and isolate test profiles."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def arm(monkeypatch):
    for package in ("casadi", "mujoco", "torch", "scipy"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import g1_arm_handoff

    return g1_arm_handoff


def test_handoff_plan_uses_fresh_profiles_before_both_aim_and_entry(
    arm, monkeypatch, tmp_path
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import fit_g1_distal_policy as distal
    from train_g1_arm_handoff import pipeline
    from train_g1_relaxed import command

    previous, output, data = (tmp_path / key for key in ("previous", "updated", "data"))
    opts = dict(
        previous_data=tmp_path / "old", previous_stress_data=tmp_path / "old-stress"
    )
    minimal = dict(pipeline(previous, output, data))
    assert "matched" not in minimal and "history" not in minimal
    assert "--rebalance" not in minimal["arms"]
    again = dict(pipeline(previous, output, data, rebalance=True))
    assert list(again) == list(minimal)
    assert again["arms"].count("--rebalance") == 1
    timed = dict(pipeline(previous, output, data, substeps=True, workers=2))
    assert list(timed)[: len(minimal)] == list(minimal)
    trial = timed["substep-trials"]
    assert trial[2:6] == [
        output / "entry/deploy",
        data / "integration",
        "--profiles",
        6050,
    ]
    assert "--record-launch" in trial
    assert timed["substep-release"][1:] == [
        output / "entry",
        data / "integration",
        output / "entry_rates/release",
        "--workers",
        2,
        "--arm-handoff",
        "--profiles",
        52,
        "--updates",
        14,
    ]
    assert timed["substep-fit"][3] == output / "entry_rates/aim"
    assert timed["substep-stance"][3] == output / "entry_rates/train"
    assert timed["substep-export"][-1] == output / "entry_rates/deploy"
    assert timed["substep-compare"][1:3] == [output / "entry", output / "entry_rates"]
    assert all(command(args) for args in timed.values())
    stages = list(
        pipeline(
            previous,
            output,
            data,
            workers=3,
            physics="mjbatch",
            videos=True,
            boundary=True,
            **opts,
        )
    )
    commands = dict(stages)
    order = list(commands)
    assert len(stages) == len(commands)
    assert all(command(args) for args in commands.values())
    assert commands["arms"][1] == previous / "entry"
    assert commands["entry-edges"][1:3] == [
        previous / "entry/deploy",
        output / "entry/deploy",
    ]
    for group in ("mixed", "boundary", "stress", "shallow", "edges"):
        flags = commands[f"entry-{group}"]
        assert "--compare-lifts" not in flags
        assert flags.count("--arm-transfer") == 1
        assert ("--hand-mesh" in flags) == (group != "edges")
    for tag, count, reserved in (
        ("", 17, distal.VALIDATION),
        ("stress-", 12, arm.stress.VALIDATION),
    ):
        for k in range(count):
            name = f"{tag}collect-{k:02d}"
            item = commands[name]
            assert item[1] == output / "base/deploy" and item[-1] == 3
            assert item[2] == data / ("stress" if tag else "regular")
            assert ("--stress" in item) == bool(tag)
            if k in reserved:
                assert (
                    order.index("entry-export")
                    < order.index(name)
                    < order.index("validate")
                )
            else:
                assert (
                    order.index("base-export") < order.index(name) < order.index("aim")
                )
    assert order[order.index("aim") : order.index("entry-export")] == [
        "aim",
        "refined",
        "robust",
        "entry-fit",
    ]
    assert commands["history"][-2:] == ["--initial", previous / "entry"]
    assert commands["matched"][-2:] == ["--current-data", data]
    assert commands["comparison"][2] == previous.name
    for invalid in (
        dict(workers=0),
        dict(previous_data=tmp_path / "old"),
        dict(opts, previous_stress_data=data / "regular"),
        dict(opts, previous_data=opts["previous_stress_data"]),
    ):
        with pytest.raises(ValueError):
            list(pipeline(previous, output, data, **invalid))


def test_arm_cases_include_only_training_shards(arm):
    import fit_g1_distal_policy as distal

    keys = [(group, k, i) for group, k, slots in arm.CASES for i in slots]
    assert len(keys) == len(set(keys)) == 64
    for limit, group, denied in (
        (arm.regular.PER_SHARD, "regular", (*distal.DEVELOPMENT, *distal.VALIDATION)),
        (
            arm.stress.PROFILES,
            "stress",
            (*arm.stress.DEVELOPMENT, *arm.stress.VALIDATION),
        ),
    ):
        for shard in denied:
            for i in (0, limit - 1):
                with pytest.raises(ValueError, match="training profile"):
                    arm.training_reset(group, shard * limit + i)
    for group, k, slots in arm.CASES:
        trial = arm.training_reset(group, k)
        assert max(slots) < len(trial.delay)
    with pytest.raises(ValueError, match="profile"):
        arm.training_reset("regular", True)


def test_balance_uses_only_fresh_training_trials(arm):
    import g1_arm_balance as balance
    from fit_g1_arm_handoff import previous_release
    from g1_arm_snapshots import labels

    keys = set()
    for group, i, slots in balance.CASES:
        trial = arm.training_reset(group, i)
        for slot in slots:
            assert 0 <= slot < len(trial.delay)
            assert (group, i, slot) not in keys
            keys.add((group, i, slot))
    assert len(keys) == 97
    basis = balance.design()
    assert basis.shape == (arm.STEPS + arm.WINDOW, 29, 294)
    arm.validate(basis @ np.linspace(-0.015, 0.018, basis.shape[-1]))
    assert previous_release({}) is None
    prior = np.zeros((arm.HANDOFF_STEPS, 14))
    history = list(labels({"prior_release_rad": prior.tolist()}))
    assert history[0] == ("source", 0)
    assert history[14:16] == [("arm_balance", 14), ("arm_fingers", 1)]
    assert len(history) == 28
    for value in (prior.T, prior + np.nan, prior + arm.HANDOFF_LIMIT_RAD):
        with pytest.raises(ValueError, match="previous"):
            previous_release({"prior_release_rad": value.tolist()})


def test_balance_bound_applies_to_sum_over_sampled_ticks(arm):
    import g1_arm_balance as balance

    # Recover the minimizer on two intersecting, inclined active planes.
    matrix = np.array([[1.0, 0.3], [-0.5, 1.0], [0.4, -0.25], [0.25, 0.77]])
    prior = np.array([0.09, -0.084, 0, 0.02])
    h = np.array([[2.0, 0.37], [0.37, 1.4]])
    expected = np.linalg.solve(matrix[:2], [0.01, -0.016])
    grad = -(h @ expected + matrix[:2].T @ np.array([0.06, -0.17]))
    change = balance.direction(h, grad, matrix, prior, limit=0.10)
    np.testing.assert_allclose(change, expected, atol=1e-13, rtol=0)
    assert np.max(np.abs(prior + matrix @ change)) <= 0.10 + 1e-14
    assert np.max(np.abs(prior - matrix @ np.linalg.solve(h, grad))) > 0.1
    with pytest.raises(ValueError, match="outside"):
        balance.direction(h, grad, matrix, prior, limit=0.08)
    # A feasible move off a bound must not be artificially clipped to zero.
    slope = np.array([-0.002, 0.001])
    np.testing.assert_allclose(
        balance.direction(h, -h @ slope, matrix, prior, limit=0.09),
        slope,
        rtol=0,
        atol=1e-15,
    )


def test_basis_support_covers_all_arms_and_only_legal_times(arm):
    basis = arm.design()
    assert basis.shape == (arm.STEPS + arm.WINDOW, 29, 322)
    assert not basis[:, :15].any()
    assert not basis[: arm.BEGIN - arm.START + 1].any()
    assert not basis[arm.END - arm.START :].any()
    assert np.all(np.max(np.abs(basis[arm.STEPS, 15:]), axis=-1) > 0)
    z = np.linspace(-0.018, 0.018, basis.shape[-1])
    wave = basis @ z
    arm.validate(wave)
    for t, j, v in (
        (arm.BEGIN, 15, 0.001),
        (arm.END, 18, 0.001),
        (215, 14, 0.001),
        (221, 17, np.nan),
        (219, 24, -0.106),
    ):
        changed = wave.copy()
        changed[t - arm.START, j] = v
        with pytest.raises(ValueError, match="handoff"):
            arm.validate(changed)
    for w in (wave[:-1], wave.astype("f")):
        with pytest.raises(ValueError, match="handoff"):
            arm.validate(w)


def test_prepared_support_absorbs_constant_arm_wave_once(arm):
    import torch

    size = arm.grip.PREPARED_SUPPORT.steps
    weights = torch.randn(
        (10, size, 17), generator=torch.Generator().manual_seed(896), dtype=torch.double
    )
    before = weights.clone()
    actor = SimpleNamespace(
        handoff_wave=None,
        calibrated_rubber=True,
        entry_wave=object(),
        support_window=arm.grip.PREPARED_SUPPORT,
        support_feedback=SimpleNamespace(waves=weights),
    )
    actor.install_handoff_wave = lambda x: setattr(actor, "handoff_wave", x.copy())
    basis = arm.design()
    wave = basis @ np.linspace(0.012, -0.013, basis.shape[-1])
    arm.fold(actor, wave)
    expected = before.clone()
    expected[0, -arm.STEPS :, 3:] += torch.from_numpy(wave[: arm.STEPS, arm.ARM])
    assert torch.equal(expected, weights)
    np.testing.assert_array_equal(
        actor.handoff_wave, wave[arm.STEPS : arm.STEPS + arm.HANDOFF_STEPS, arm.ARM]
    )
    with pytest.raises(ValueError, match="original"):
        arm.fold(actor, wave)
    assert torch.equal(expected, weights)
    prior = actor.handoff_wave
    actor.handoff_wave = torch.from_numpy(prior)
    arm.fold(actor, wave, rebalance=True)
    np.testing.assert_array_equal(actor.handoff_wave, prior + prior)
    expected[0, -arm.STEPS :, 3:] += torch.from_numpy(wave[: arm.STEPS, arm.ARM])
    assert torch.equal(expected, weights)


def test_arm_history_validates_both_clocks_and_held_prefix(arm):
    import record_g1_distal_policy as film

    lag = 7
    commands = np.zeros((5, 2, film.STEPS, 29))
    for i, delay in enumerate([0, lag]):
        commands[1:, i, arm.BEGIN + 1 + delay : arm.grip.START + delay, 15:] = 0.007
    commands[-1, :, 240, 15] = 0.000001
    assert film.validate_commands(commands, lag, arm_steps=2) == 0.000001
    for b, i, t, j in (
        (1, 0, 165, 19),
        (1, 1, 165 + lag, 21),
        (1, 1, 209 + lag, 14),
        (2, 1, 219 + lag, 24),
    ):
        v = commands.copy()
        v[b, i, t, j] += 1e-7
        with pytest.raises(AssertionError):
            film.validate_commands(v, lag, arm_steps=2)
    with pytest.raises(ValueError, match="pre-release"):
        film.validate_commands(np.zeros_like(commands), lag, arm_steps=2)


def test_contact_retry_drains_all_worlds_and_keeps_first_rejection(arm):
    from g1_contact_loss import UnsupportedContact, contact_results

    pool = SimpleNamespace(map=map)
    visited = []

    def submit(i):
        visited.append(i)
        if i in (2, 5):
            raise UnsupportedContact(f"failed proposal in world {i}")
        return i * i

    results = contact_results(pool, submit, range(7))
    assert next(results) == 0
    assert next(results) == 1
    with pytest.raises(UnsupportedContact, match="world 2"):
        next(results)
    assert visited == list(range(7))
    assert list(contact_results(pool, lambda i: i + 1, [4, 2])) == [5, 3]

    with pytest.raises(ZeroDivisionError):
        list(contact_results(pool, lambda i: 1 / i, [1, 0]))


def test_transfer_uses_both_tips_and_counts_only_separated_loaded_pads(arm):
    pytest.importorskip("trimesh")
    import g1_arm_transfer_metrics as x

    n = x.STOP - x.FIRST
    force = np.full((n, 2), 1.5)
    gap = np.full_like(force, -0.2)
    step = np.zeros(14)
    step[8] = 0.31
    step[13] = -0.22
    force[4:7, 0] = [0, 0.05, 0.1]
    force[9, 1] = 0.1
    gap[4, 0] = 2.2
    gap[8, 0] = 0.03
    out = x.measure(force, gap, np.full_like(force, -0.05), step)
    assert out["pair_ticks"] == 24
    assert out["index_ticks"] == 25
    assert out["longest_index_unloaded_ms"] == 6
    assert out["peak_index_opening_mm"] == 2.2
    assert out["index_open_ticks"] == 2
    assert out["loaded_positive_gaps"] == 1
    assert out["loaded_tip_samples"] == 55
    assert out["loaded_positive_collider_gaps"] == 0
    assert out["max_joint_step_rad"] == 0.31
    assert out["arm_step_norm_rad"] == pytest.approx(np.hypot(0.31, 0.22))
    with pytest.raises(ValueError, match="both pads"):
        x.measure(force[:-1], gap, gap, step)
    gap[0, 0] = np.nan
    with pytest.raises(ValueError, match="both pads"):
        x.measure(force, gap, gap, step)


def test_transfer_delay_keeps_arm_correction_causal(arm):
    pytest.importorskip("trimesh")
    from copy import deepcopy

    import g1_arm_transfer_metrics as x

    lag = 7
    pre = SimpleNamespace(
        commands=np.zeros((250, 29)),
        states=np.zeros((251, 84)),
        hand_patch_loads_n=np.zeros((250, 2, 23)),
    )
    new = deepcopy(pre)
    first = 166 + lag
    new.commands[first:, 15:] = 0.0001
    new.states[first + 1 :, 22] = 0.0001
    x.check_prefix(pre, new, lag)
    for arr, i in [
        (new.states, first),
        (new.commands, first - 1),
        (new.commands, 219 + lag),
        (new.hand_patch_loads_n, first - 1),
    ]:
        arr[i, 0] = 1
        with pytest.raises(AssertionError):
            x.check_prefix(pre, new, lag)
        arr[i, 0] = 0
    with pytest.raises(ValueError, match="delay"):
        x.check_prefix(pre, new, True)


def test_comparison_counts_physical_frames_before_hold_duplicates(arm):
    from render_g1_arm_transfer import FIRST, STOP, reading

    raw = {key: np.zeros((317, 2, 4)) for key in ("force_n", "mesh_mm", "collider_mm")}
    f = raw["force_n"]
    f[:, 0, :] = 14
    f[:, 1, 1] = 21
    f[FIRST - 1, 1, 0] = 11
    f[STOP, 1, 0] = 4
    f[FIRST, 1, 0] = 0.1
    f[FIRST + 1, 1, 0] = 0.100001
    f[STOP - 1, 1, 0] = 10
    f[STOP - 1, 1, 1] = 0.004
    result = reading(raw)
    assert result["loaded_index_ticks"] == 2
    assert result["loaded_pair_ticks"] == 1
    assert result["min_index_n"] == 0
    assert len(result["mesh_mm"]) == 28


def test_transfer_matches_the_two_cameras_and_distinct_physical_samples(arm):
    import render_g1_arm_transfer as film

    ticks = range(film.FIRST, film.STOP)
    hashes = [{t: f"{side}-{t}" for t in ticks} for side in ("old", "new")]
    timeline = film.frames_for_pair(hashes)
    assert [item["tick"] for item in timeline] == list(ticks)
    assert sum(item["count"] for item in timeline) == 442
    assert [(r["tick"], r["frame"]) for r in timeline if r["held"]] == [
        (220, 190),
        (222, 264),
        (228, 378),
    ]
    assert timeline[19]["images_sha256"] == ["old-220", "new-220"]
    for tick in (film.FIRST - 1, film.STOP):
        with pytest.raises(ValueError, match="physical sample"):
            film.timing(tick)

    raw = {key: np.zeros((250, 2, 4)) for key in ("force_n", "mesh_mm", "collider_mm")}
    raw["force_n"][:, 1, 1] = 2.0
    raw["force_n"][film.FOCUS, 1, 0] = 0.21
    raw["mesh_mm"][film.FOCUS, 1, 0] = -0.031
    raw["collider_mm"][film.FOCUS, 1, 0] = -0.018
    record = film.reading(raw)
    samples = np.stack(
        [v[film.FIRST : film.STOP, 1, :2] for v in raw.values()], axis=-1
    )
    film.check_measurements(record, samples)
    with pytest.raises(ValueError, match="loaded finger"):
        film.check_measurements({**record, "loaded_pair_ticks": 64}, samples)
    with pytest.raises(ValueError, match="physical samples"):
        film.check_measurements(record, samples[:-1])
    for j, k in enumerate(raw):
        altered = samples.copy()
        altered[19, 0, j] += 0.0001
        with pytest.raises(ValueError, match=k):
            film.check_measurements(record, altered)


def test_transfer_package_requires_the_fitted_parent(arm, monkeypatch, tmp_path):
    import json

    import fit_g1_arm_handoff as handoff
    import package_g1_distal as pack

    def save(p, **fields):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(fields))

    root = tmp_path / "arm"
    source = tmp_path / "rubber"
    train = root / "base/train"
    save(
        train / "run.json",
        kind=handoff.KIND,
        court_sha256="court",
        parent_sha256="parent",
    )
    manifest = source / "entry/deploy/manifest.json"
    save(manifest, court_sha256="court", policy_sha256="parent")
    verified = []
    monkeypatch.setattr(handoff, "verify", lambda p, q: verified.append((p, q)))
    a = root / "entry/transfer/run.json"
    b = root / "entry/comparison/run.json"
    with pytest.raises(ValueError, match="single parent"):
        pack.geometry_source(root)
    for missing in ("arm", "../rubber", ""):
        save(a, previous=missing)
        with pytest.raises(ValueError, match="source rubber"):
            pack.geometry_source(root)
    save(a, previous="rubber")
    save(b, previous="other")
    with pytest.raises(ValueError, match="single parent"):
        pack.geometry_source(root)
    save(b, previous="rubber")
    parent, files = pack.geometry_source(root)
    assert parent == source
    assert files["reports/arm/source.json"] == manifest
    assert files["reports/arm/updates.npy"] == train / "updates.npy"
    assert verified == [(source / "entry", train)]
    child = tmp_path / "updated"
    target = child / "base/train"
    save(
        target / "run.json",
        kind=handoff.KIND,
        court_sha256="court",
        parent_sha256="updated",
        prior_release_rad=np.zeros((arm.HANDOFF_STEPS, 14)).tolist(),
    )
    save(
        root / "entry/deploy/manifest.json",
        court_sha256="court",
        policy_sha256="updated",
    )
    save(child / "entry/transfer/run.json", previous="arm")
    ancestor, evidence = pack.geometry_source(child)
    assert ancestor == source
    assert evidence["reports/arm/prior/source.json"] == manifest
    assert evidence["reports/arm/updates.npy"] == target / "updates.npy"
    with pytest.raises(ValueError, match="Repeated"):
        pack.geometry_source(child, _seen={root.resolve()})
    save(manifest, court_sha256="court", policy_sha256="different")
    with pytest.raises(ValueError, match="Different handoff source"):
        pack.geometry_source(root)


def test_refined_wrist_plan_is_isolated_before_stance(arm, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from train_g1_arm_handoff import pipeline
    from train_g1_relaxed import command
    from train_g1_response import integration_pass

    previous, output, data = (tmp_path / key for key in ("parent", "arm", "trials"))
    with pytest.raises(ValueError, match="substeps"):
        list(pipeline(previous, output, data, wrist_reserve=True))
    with pytest.raises(ValueError, match="stance"):
        list(
            integration_pass(
                output,
                1,
                release=True,
                arm_handoff=True,
                wrist_reserve=True,
                boundary=False,
            )
        )
    plan = dict(
        pipeline(
            previous,
            output,
            data,
            workers=2,
            substeps=True,
            wrist_reserve=True,
            videos=True,
            boundary=True,
        )
    )
    order = list(plan)
    base = output / "entry_rates"
    refined = base / "followthrough"
    assert (
        order.index("substep-fit") + 1
        == order.index("substep-wrist")
        == order.index("substep-stance") - 1
    )
    assert plan["substep-wrist"][1:] == [
        output / "entry",
        base / "aim",
        refined / "aim",
        "--workers",
        2,
    ]
    assert plan["substep-stance"][2:4] == [refined / "aim", refined / "train"]
    assert plan["substep-export"][-1] == refined / "deploy"
    assert plan["substep-compare"][2] == refined
    assert plan["substep-film"][3:7] == [
        base / "release",
        refined / "aim",
        refined,
        refined / "integration/training",
    ]
    assert plan["substep-arm-export"][-3] == refined / "aim"
    assert all(command(v) for v in plan.values())


def test_refined_wrist_change_starts_after_the_ball_is_free(arm):
    import fit_g1_substep_wrist as wrist
    import torch

    wave = torch.zeros(wrist.WINDOW, 7, dtype=torch.float64)
    actor = SimpleNamespace(ball_response=SimpleNamespace(substep_wave=wave))
    original = np.zeros(wave.shape)
    original[:7, 1] = 0.001
    delta = np.linspace(-wrist.LIMIT, wrist.LIMIT, wrist.COUNT)
    wrist.install(actor, original, delta)
    expected = original.copy()
    expected[270 - arm.grip.START : wrist.KNOTS[-1], 6] = delta
    np.testing.assert_array_equal(wave.numpy(), expected)
    for invalid in (delta[:-1], -1.01 * delta, delta * np.nan):
        with pytest.raises(ValueError, match="wrist"):
            wrist.install(actor, original, invalid)
    np.testing.assert_array_equal(wave.numpy(), expected)
    table = np.zeros((2, 3, 15))
    report = dict(
        trajectory_sha256="ok",
        wrist_peak=0.95,
        max_demand=0.97,
        saturated=0,
        early_unloaded=0,
        unloaded=1,
        max_speed=0.98,
    )
    first = table, None, report
    wrist.unchanged(first, (table, None, {**report, "unloaded": 0}))
    for field, value in (
        ("trajectory_sha256", "drift"),
        ("max_demand", 1.01),
        ("wrist_peak", 0.98),
        ("saturated", 1),
        ("early_unloaded", 1),
        ("unloaded", 2),
        ("max_speed", 1.0),
    ):
        with pytest.raises(ArithmeticError):
            wrist.unchanged(first, (table, None, {**report, field: value}))
    shifted = table.copy()
    shifted[0, 1, 12] = 0.5
    with pytest.raises(AssertionError):
        wrist.unchanged(first, (shifted, None, report))
