"""Regression checks for the paired recovery benchmark."""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from examples import grad_advdr

    return grad_advdr


def test_recovery_distinguishes_transient_and_terminal(demo):
    env = demo.WallSlide("error")
    force = torch.full((6, 3), 2.0)
    speed = torch.full_like(force, env.target_speed)
    force[3:, 0] = 0
    speed[:3, 1] = 0
    speed[:, 2] = 0
    m = demo.recovery_metrics(force, speed, env)
    assert m["pulse_recovery_rate"] == pytest.approx(2 / 3)
    assert m["pulse_terminal_rate"] == pytest.approx(1 / 3)


def test_sweep_equal_windows_and_state_restoration(demo, monkeypatch):
    env = demo.WallSlide("error", residual=True, normal_speed=True)
    grid = demo.parameter_grid(env)
    original = env.params
    calls = []

    def losses(policy, worlds, horizon, *, force_trace, speed_trace, pulses):
        step = horizon - 16
        assert pulses.shape == (horizon, worlds)
        assert pulses[step].eq(14).all()
        assert pulses.count_nonzero() == worlds
        assert env.params["gain"].shape == (worlds,)
        calls.append(step)
        for i in range(horizon):
            force_trace.append(torch.full((worlds,), 2.0 if i >= step else 0.0))
            speed_trace.append(torch.full((worlds,), env.target_speed))
        return torch.ones(worlds)

    monkeypatch.setattr(env, "losses", losses)
    for start in (8, 16, 24):
        m = demo.evaluate_pulse(env, None, grid, start, 16, 14)
        assert m["pulse_force_mae"] == 0
        assert m["pulse_capped_time_s"] == pytest.approx(3 * env.dt)
        assert env.params is original
    assert calls == [8, 16, 24]


def test_midpoint_matches_single_pulse_and_failed_eval_restores_params(demo):
    env = demo.WallSlide("error", residual=True, normal_speed=True)

    def zero(obs):
        return torch.zeros_like(obs[:, :2])

    m = demo.evaluate(env, zero, 32, eval_pulse=14)
    grid = demo.parameter_grid(env)
    paired = demo.evaluate_pulse(env, zero, grid, 16, 16, 14)
    assert {k: m[k] for k in paired} == paired
    previous = env.params

    def fail(obs):
        raise ArithmeticError

    with pytest.raises(ArithmeticError):
        demo.evaluate_pulse(env, fail, grid, 8, 16, 18)
    assert env.params is previous


def test_jsonl_records_are_paired_and_never_overwritten(demo, tmp_path, monkeypatch):
    from benchmarks import grad_advdr_recovery as bench

    calls = []

    def fit(mode, cfg, *, reseed_generator):
        assert reseed_generator.initial_seed() == cfg.seed + 2
        calls.append((cfg.seed, mode))
        env = demo.WallSlide("error", residual=True, normal_speed=True)
        return env, lambda obs: torch.zeros_like(obs[:, :2]), 0

    path = tmp_path / "pairs.jsonl"
    monkeypatch.setattr(bench, "fit_policy", fit)
    monkeypatch.setattr(torch, "set_num_threads", lambda value: None)
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "--first-seed", "77", "--output", str(path)]
    )
    bench.main()
    assert calls == [(77, "uniform"), (77, "adv")]
    saved = path.read_bytes()
    row = json.loads(saved)
    assert row["config"]["seed"] == 77
    assert row["config"]["reseed_seed"] == 79
    assert row["uniform"] == row["adv"]
    cases = row["adv"]["cases"]
    assert len(cases) == 9
    assert {(c["step"], c["newtons"]) for c in cases} == {
        (s, f) for s in (8, 16, 24) for f in (8, 14, 18)
    }
    assert (
        row["adv"]["worst_terminal"]
        <= row["adv"]["mean_terminal"]
        <= row["adv"]["mean_recovery"]
    )
    with pytest.raises(SystemExit):
        bench.main()
    assert path.read_bytes() == saved


def test_summary_pairs_seeds_and_validates_shards(demo):
    from benchmarks.grad_advdr_summary import summarize

    def record(rate):
        return {
            "clean": dict.fromkeys(
                (
                    "nominal_loss",
                    "grid_mean_loss",
                    "grid_max_loss",
                    "interior_mean_loss",
                    "interior_max_loss",
                ),
                1.0,
            ),
            "cases": [
                dict(
                    step=s,
                    newtons=f,
                    pulse_terminal_rate=rate,
                    pulse_recovery_rate=1.0,
                    pulse_capped_time_s=0.2,
                    pulse_force_mae=0.1,
                    pulse_speed_mae=0.03,
                    pulse_peak_force=3.0,
                )
                for s in (8, 16, 24)
                for f in (8, 14, 18)
            ],
        }

    rows = [
        dict(
            config=dict(seed=seed, reseed_seed=seed + 2),
            torch="test",
            uniform=record(u),
            adv=record(a),
        )
        for seed, u, a in [(2, 0.5, 0.75), (1, 0.75, 0.625)]
    ]
    assert summarize(rows[:1])["metrics"]["pulse_terminal_rate"]["paired_se"] is None
    summary = summarize(rows)
    assert summary["seeds"] == [1, 2]
    m = summary["metrics"]["pulse_terminal_rate"]
    assert m["adv_minus_uniform"] == pytest.approx(0.0625)
    assert m["paired_se"] == pytest.approx(0.1875)
    assert m["adv_higher"] == m["adv_lower"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows * 2)
    rows[0]["config"]["updates"] = 1
    with pytest.raises(ValueError, match="configuration"):
        summarize(rows)
    rows[0]["adv"]["cases"].pop()
    with pytest.raises(ValueError, match="disturbance"):
        summarize(rows[:1])
