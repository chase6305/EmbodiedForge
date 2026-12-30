"""Regression checks for the two-rate G1 stance and release experiment."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def bench(monkeypatch):
    pytest.importorskip("mujoco", minversion="3.10")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))


def cases():
    return [
        ("profiles", i, split, "elevated", i, factor)
        for i, (split, factor) in enumerate(
            [("development", 4), ("train", 2), ("train", 4), ("train", 4)]
        )
    ]


def test_stance_ranking_cannot_use_the_development_tail():
    pytest.importorskip("torch")
    from g1_fine_balance import choose, ft

    x = np.zeros((4, 28, len(ft.FIELDS)))
    x[1, 2, 4] = 0.002
    x[2, 18, 4] = 0.003
    x[3, 1, 4] = 0.003
    expected = choose(x, cases(), limit=2)
    assert set(expected) == {1, 2, 3}
    assert expected[1][0] == 2 and expected[2][0] == 18 and expected[3][0] == 1
    x[0, :, 4:6] = 10
    x[0, :, 9] = 1e5
    assert choose(x, cases(), limit=2) == expected
    with pytest.raises(ValueError):
        choose(x, cases(), limit=0)
    with pytest.raises(ValueError):
        choose(x[:2], cases()[:2], limit=1)
    x[3, 0, 4] = np.nan
    with pytest.raises(ValueError):
        choose(x, cases())


def test_release_ranks_preclip_absolute_demand_and_extends_the_first_pass():
    pytest.importorskip("torch")
    from g1_fine_reserve import select

    x = np.zeros((4, 28, 3))
    x[0, 12] = (-3.0, 241, 27)
    x[1, 6] = (0.966, 241, 12)
    x[2, 3] = (-1.001, 268, 27)
    x[2, 7] = (0.992, 269, 27)
    x[2, 9] = (0.969, 258, 27)
    assert select(cases(), x) == {1: [6], 2: [3, 7]}
    follow = np.zeros_like(x)
    follow[2, 9] = (-1.05, 232, 27)
    follow[3, 1] = (0.994, 232, 22)
    follow[0] = (-1.2, 232, 27)
    assert select(cases(), x, follow) == {1: [6], 2: [3, 7, 9], 3: [1]}
    follow[3, 1, 2] = 27.5
    with pytest.raises(ValueError):
        select(cases(), x, follow)


def test_release_command_change_preserves_unmodified_targets_bit_for_bit():
    pytest.importorskip("torch")
    from g1_fine_balance import verify_change

    wave = np.zeros((84, 29))
    wave[52:, 0] = 0.0023
    wave[25, 27] = -0.0037
    a = np.ones((4, 84, 29))
    b = (a + wave).astype(np.float32)
    assert verify_change(a, b, wave) < 1e-7
    changed = b.astype(float)
    changed[3, 51, 0] += 1e-12
    with pytest.raises(ArithmeticError, match="fixed"):
        verify_change(a, changed, wave)
    changed = b.copy()
    changed[1, 52, 0] += 1e-6
    with pytest.raises(ArithmeticError, match="increment"):
        verify_change(a, changed, wave)
    with pytest.raises(ValueError):
        verify_change(a, b, np.full_like(wave, np.nan))


def test_only_the_right_arm_can_be_adjusted_before_recovery():
    pytest.importorskip("torch")
    from g1_fine_reserve import install_arm

    for t, motor, value in (
        (2, 20, 0.02),
        (58, 22, 0.013),
        (15, 26, 0.002),
        (1, 28, 0.032),
        (1, 27, np.nan),
    ):
        wave = np.zeros((84, 29))
        wave[t, motor] = value
        with pytest.raises(ValueError):
            install_arm(None, wave)


def test_replay_rejects_invalid_integration_schedule_or_empty_series():
    from audit_g1_fine_balance import plan

    cfg = dict(
        kind="g1-fine-balance",
        simulation_only=True,
        control_period_us=2000,
        integration_us=[1000, 500],
        tests={"check": {"random": [43, 319], "boundary": [11, 302]}},
    )
    assert plan(cfg, "nominal") == [("nominal", 0, None)]
    assert plan(cfg, "check") == [("random", 43, 319), ("boundary", 11, 302)]
    with pytest.raises(ValueError):
        plan(cfg, "unknown")
    with pytest.raises(ValueError):
        plan({**cfg, "control_period_us": 500}, "check")
    with pytest.raises(ValueError):
        plan({**cfg, "simulation_only": False}, "nominal")
    cfg["tests"]["check"]["random"] = [True, 90]
    with pytest.raises(ValueError):
        plan(cfg, "check")


def test_ball_outcome_does_not_hide_a_stance_or_drive_failure():
    from compare_g1_fine_balance import failures

    shot = dict(
        made=True,
        swish=True,
        peak_demand_fraction=0.87,
        speed_fraction=0.73,
        peak_guard_n=0.0,
        hold={"pair_n": 0.6, "six_n": 0.7},
        guide_recontacts=0,
        body_ball_contact=False,
        body_floor_contact=False,
        self_contact=False,
    )
    settle = dict(rest_pass=True, unload=[], peak_hold_demand=0.53, peak_hold_speed=0.5)
    assert not any(failures(dict(shot=shot, settle=settle)).values())
    settle.update(unload=[dict(side="left", duration_ms=0.5)], peak_hold_demand=1.0001)
    shot["hold"]["pair_n"] = 0.10
    failed = failures(dict(shot=shot, settle=settle))
    assert {k for k, v in failed.items() if v} == {"unloaded", "limit", "weak_pair"}


def test_balance_replay_uses_a_verified_schedule_from_the_same_court(
    tmp_path, monkeypatch
):
    import json

    import audit_g1_fine_balance as replay
    import compare_g1_fine_balance as matched

    candidate = dict(
        simulation_only=True,
        kind="g1-fine-finish",
        control_period_us=2000,
        integration_us=[1000, 500],
        deploy={"court.xml": "fixed", "policy.onnx": "finish"},
    )
    archive = dict(
        candidate,
        kind="g1-fine-grip",
        tests={"test": {"random": [2, 321], "boundary": [1, 632]}},
        deploy={"court.xml": "fixed", "policy.onnx": "clearance"},
    )
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps(archive))
    monkeypatch.setattr(replay, "identity", lambda _: archive["deploy"])
    monkeypatch.setattr(matched, "recorded", lambda f, m, s: [(f, m, s)])
    schedule, source, digest = replay.matched_schedule(tmp_path, candidate, "test")
    assert "tests" not in candidate
    assert schedule == [("random", 2, 321), ("boundary", 1, 632)]
    assert source == [(tmp_path, archive, "test")]
    assert replay.file_sha256(manifest) == digest
    with pytest.raises(ValueError, match="one balance reference"):
        replay.run(
            tmp_path,
            tmp_path / "untouched",
            "test",
            1,
            parent=tmp_path,
            against=tmp_path,
        )
    assert not (tmp_path / "untouched").exists()
    with pytest.raises(ValueError, match="two-rate"):
        replay.matched_schedule(
            tmp_path, dict(candidate, integration_us=[2000]), "test"
        )
    candidate["deploy"]["court.xml"] = "different"
    with pytest.raises(ValueError, match="matching"):
        replay.matched_schedule(tmp_path, candidate, "test")


def test_balance_reports_a_changed_reference_while_loading(tmp_path, monkeypatch):
    import json

    import audit_g1_fine_balance as replay
    import compare_g1_fine_balance as matched

    config = dict(
        simulation_only=True,
        kind="g1-fine-delay",
        control_period_us=2000,
        integration_us=[1000, 500],
        deploy={"court.xml": "fixed"},
    )
    manifest = tmp_path / "frozen.json"
    manifest.write_text(json.dumps(config))
    monkeypatch.setattr(replay, "identity", lambda _: config["deploy"])
    monkeypatch.setattr(matched, "recorded", lambda *args: manifest.write_text("{}"))
    with pytest.raises(ValueError, match="Changed balance reference"):
        replay.matched_schedule(tmp_path, config, "nominal")


def test_paired_stance_report_cannot_replace_its_original_trials(tmp_path, monkeypatch):
    import json

    import audit_g1_fine_balance as replay
    import compare_g1_fine_balance as matched

    cfg = dict(deploy={"policy.onnx": "same"})
    (tmp_path / "frozen.json").write_text(json.dumps(cfg))
    trial = dict(spot=7)
    source = dict(label="nominal", index=0, trial=trial, factors={"2": {}, "4": {}})
    monkeypatch.setattr(replay, "jobs", lambda *_: [(None, "nominal", 0, trial)])
    monkeypatch.setattr(replay, "summary", lambda rows, f: {"factor": f})
    monkeypatch.setattr(replay, "identity", lambda _: cfg["deploy"])
    monkeypatch.setattr(matched, "identity", lambda _: cfg["deploy"])
    monkeypatch.setattr(replay, "one", lambda _: source)
    monkeypatch.setattr(
        matched,
        "compare",
        lambda left, right, f: {"before": len(left), "after": len(right)},
    )
    monkeypatch.setattr(
        replay,
        "matched_schedule",
        lambda *_: ([("nominal", 0, None)], [source], "ref1"),
    )
    out = tmp_path / "audit" / "nominal"
    report = replay.run(tmp_path, out, "nominal", 1, against=tmp_path / "ref")
    assert matched.recorded(tmp_path, cfg, "nominal", against=tmp_path / "ref") == [
        source
    ]
    with pytest.raises(ValueError, match="needs its reference"):
        matched.recorded(tmp_path, cfg, "nominal")
    report["against"]["frozen"] = "ref2"
    (out / "run.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Changed balance comparison"):
        matched.recorded(tmp_path, cfg, "nominal", against=tmp_path / "ref")
