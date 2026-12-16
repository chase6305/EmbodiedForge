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


def test_deadline_distinguishes_relapse_from_late_recovery(demo):
    env = demo.WallSlide("error")
    force = torch.full((7, 4), env.target_force)
    speed = torch.full_like(force, env.target_speed)
    force[3, 1] = 0  # Recovered at the deadline but subsequently separated.
    speed[2, 2] = 0  # Failed the deadline, then stabilized.
    force[:, 3] = 0
    result = demo.recovery_metrics(force, speed, env, deadline=3)
    assert result["pulse_deadline_rate"] == 0.5
    assert result["pulse_sustained_rate"] == 0.25
    assert result["pulse_relapse_rate"] == 0.25
    assert result["pulse_terminal_rate"] == 0.75
    assert (
        demo.recovery_metrics(force, speed, env, deadline=7)["pulse_sustained_rate"]
        == 0.75
    )
    with pytest.raises(ValueError):
        demo.recovery_metrics(force, speed, env, deadline=8)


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


def test_zero_force_duration_includes_repeated_separations_and_clean_worlds(demo):
    env = demo.WallSlide("error")
    force = torch.tensor([[0.0, 2.0], [2.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
    metrics = demo.recovery_metrics(
        force, torch.full_like(force, env.target_speed), env
    )
    assert metrics["pulse_separation_rate"] == 0.5
    assert metrics["pulse_zero_force_s"] == pytest.approx(1.5 * env.dt)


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
    paired = demo.evaluate_pulse(env, zero, grid, 16, 16, 14, breakdown=True)
    groups = paired.pop("by_parameter")
    assert groups.keys() == env.physics_param_bounds().keys()
    for rows in groups.values():
        assert sum(row["worlds"] for row in rows) == len(grid)
        assert (
            max(row["pulse_peak_force"] for row in rows) == paired["pulse_peak_force"]
        )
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
    baseline = [
        {**row, "config": {**row["config"], "updates": 80}, "adv": row["uniform"]}
        for row in reversed(rows)
    ]
    changes = summarize(rows, baseline=baseline)["changes"]
    assert changes["adv"]["pulse_terminal_rate"][
        "candidate_minus_baseline"
    ] == pytest.approx(0.0625)
    assert changes["adv"]["pulse_terminal_rate"]["paired_se"] == pytest.approx(0.1875)
    assert changes["uniform"]["pulse_terminal_rate"]["paired_se"] == 0
    with pytest.raises(ValueError, match="same training seeds"):
        summarize(rows, baseline=baseline[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows * 2)
    rows[0]["config"]["updates"] = 1
    with pytest.raises(ValueError, match="configuration"):
        summarize(rows)
    rows[0]["adv"]["cases"].pop()
    with pytest.raises(ValueError, match="disturbance"):
        summarize(rows[:1])


def test_clean_tail_weight_is_world_local_and_differentiable(demo):
    env = demo.WallSlide("error", residual=True)
    params = {
        k: ((a + b) / 2).repeat(2).requires_grad_()
        for k, (a, b) in env.physics_param_bounds().items()
    }
    env.set_physics_params(params)
    pulses = torch.zeros(11, 2)
    pulses[3, 1] = 9

    def zero(obs):
        return torch.zeros_like(obs[:, :2])

    trace, speeds = [], []
    plain = env.losses(
        zero, 2, 11, pulses=pulses, force_trace=trace, speed_trace=speeds
    )
    weighted = env.losses(zero, 2, 11, pulses=pulses, clean_tail_weight=2)
    extra = (1 - torch.stack(trace)[5:, 0] / env.target_force).square() + 0.25 * (
        torch.stack(speeds)[5:, 0] / env.target_speed - 1
    ).square()
    expected = plain[0] + 2 * extra.sum() / 11
    torch.testing.assert_close(weighted[0], expected)
    assert weighted[1].item() == plain[1].item()
    gradient = torch.autograd.grad(weighted.sum(), params["gain"])[0]
    target = torch.autograd.grad(expected + plain[1], params["gain"])[0]
    torch.testing.assert_close(gradient, target)


def test_averaging_uses_only_last_post_update_policies(demo, monkeypatch):
    from benchmarks.grad_advdr_recovery import recipe

    snapshots = []
    original = torch.optim.Adam.step

    def capture(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        snapshots.append([x.detach().clone() for x in self.param_groups[0]["params"]])
        return result

    monkeypatch.setattr(torch.optim.Adam, "step", capture)
    cfg = recipe(3, 4, average_last=2, clean_tail_weight=2.0)
    cfg.horizon = 6
    _, policy, steps = demo.fit_policy("adv", cfg)
    assert len(snapshots) == 4 and steps == 2
    for p, a, b in zip(policy.parameters(), *snapshots[-2:], strict=True):
        torch.testing.assert_close(p, (a + b) / 2)


def test_interior_check_uses_distinct_grid_and_same_policy(demo, monkeypatch):
    from benchmarks import grad_advdr_recovery as bench
    from benchmarks.grad_advdr_summary import seed_metrics

    env = demo.WallSlide("error", residual=True)

    def policy(obs):
        return torch.zeros_like(obs[:, :2])

    standard = demo.parameter_grid(env)
    seen = []

    def observe(e, p, grid, start, window, magnitude):
        assert p is policy and window == 16
        if start in (12, 20, 28):
            assert grid.shape == (256, 4)
            assert not any(
                torch.isin(a, b).any() for a, b in zip(grid.T, standard.T, strict=True)
            )
            seen.append((start, magnitude))
        return demo.evaluate_pulse(e, p, grid, start, window, magnitude)

    monkeypatch.setattr(bench, "evaluate_pulse", observe)
    record = bench.benchmark_policy(env, policy, check_interior=True)
    assert seen == [(s, f) for s in (12, 20, 28) for f in (10, 16, 20)]
    metrics = seed_metrics(record, True)
    assert (
        metrics["interior_pulse_terminal_rate"] == record["interior"]["mean_terminal"]
    )
    assert metrics["pulse_terminal_rate"] == pytest.approx(record["mean_terminal"])


def test_small_residual_only_changes_initial_output_layer(demo, monkeypatch):
    from benchmarks.grad_advdr_recovery import recipe

    monkeypatch.setattr(torch.optim.Adam, "step", lambda self: None)

    def fit(small):
        cfg = recipe(9, 1, small_residual_init=small)
        cfg.horizon = 6
        return demo.fit_policy("nominal", cfg)[1]

    base, small = fit(False), fit(True)
    assert torch.equal(small[0].weight, base[0].weight)
    assert torch.equal(small[0].bias, base[0].bias)
    assert torch.equal(small[-1].weight, base[-1].weight * 0.1)
    assert small[-1].bias.count_nonzero() == 0


def test_weighted_rollout_joint_gradients_match_central_differences(demo):
    env = demo.WallSlide(
        "error", integral=True, residual=True, normal_speed=True, recovery_damping=35
    )
    pulses = torch.zeros(16, 2, dtype=torch.double)
    pulses[8, 1] = 10.0

    def objective(payload, stiffness, gain, friction, actor):
        env.set_physics_params(
            dict(payload=payload, stiffness=stiffness, gain=gain, friction=friction)
        )

        def policy(obs):
            return actor * obs[:, :2] + 0.05 * obs[:, -1:]

        costs = env.losses(policy, 2, 16, pulses=pulses, clean_tail_weight=2.0)
        return demo.grouped_loss(costs, pulses.any(dim=0), rms=True, pulse_weight=0.25)

    inputs = tuple(
        torch.tensor(values, dtype=torch.double, requires_grad=True)
        for values in (
            [0.45, 0.35],
            [180.0, 210.0],
            [1.1, 0.95],
            [0.3, 0.55],
            [0.1, 0.08],
        )
    )
    assert torch.autograd.gradcheck(objective, inputs, rtol=1e-5, atol=1e-7)


def test_recontact_requires_prior_touch_and_is_world_local(demo):
    def traces(cap, pulses):
        env = demo.WallSlide("error", residual=True, recontact_force=cap)

        def idle(observation):
            return torch.zeros_like(observation[:, :2])

        trace = []
        env.losses(idle, 2, len(pulses), pulses=pulses, force_trace=trace)
        return torch.stack(trace)

    pulses = torch.zeros(32, 2)
    pulses[16, 0] = 18
    base, corrected = (traces(cap, pulses) for cap in (0.0, 4.0))
    assert base[0, 0] == 0 and base[15, 0] > 0
    assert torch.equal(base[:17], corrected[:17])
    assert torch.equal(base[:, 1], corrected[:, 1])
    assert (corrected[16:, 0] == 0).sum() < (base[16:, 0] == 0).sum()


def test_substeps_hold_action_and_impulse_for_one_control_interval(demo, monkeypatch):
    env = demo.WallSlide("delta", substeps=4)
    actions, forces = [], []

    def policy(obs):
        actions.append(obs.detach().clone())
        return obs.new_zeros(len(obs), 2)

    def acceleration(q, v, command, *, external, coefficients):
        forces.append(external.clone())
        return torch.ones_like(v)

    monkeypatch.setattr(env, "acceleration", acceleration)
    pulses = torch.zeros(3, 2)
    pulses[1, 0] = 8
    trace = []
    env.losses(policy, 2, 3, pulses=pulses, substep_forces=trace)
    assert len(trace) == len(forces) == 12 and len(actions) == 3
    torch.testing.assert_close(actions[1][:, 4:6], torch.full((2, 2), env.dt))
    for i, tau in enumerate(forces):
        if 4 <= i < 8:
            # Unit acceleration and semi-implicit Euler give the angle before step i.
            q = (
                tau.new_tensor([env.initial_angles])
                + i * (i + 1) / 2 * (env.dt / 4) ** 2
            )
            torch.testing.assert_close(tau[0] - tau[1], -8 * env.normal_jacobian(q)[0])
        else:
            torch.testing.assert_close(tau[0], tau[1])


def test_substep_metrics_keep_the_control_clock(demo):
    env = demo.WallSlide("error", substeps=4)
    f = torch.full((3, 1), 2.0)
    dense = f.repeat_interleave(4, dim=0)
    dense[1] = 0
    dense[4] = 4
    m = demo.recovery_metrics(
        f, torch.full_like(f, env.target_speed), env, substep_forces=dense
    )
    assert m["pulse_capped_time_s"] == pytest.approx(3 * env.dt)
    assert m["pulse_zero_force_s"] == pytest.approx(env.dt / 4)
    assert m["pulse_peak_force"] == 4


def test_streamed_contact_excludes_prefix_and_matches_dense_slices(demo):
    env = demo.WallSlide("error", substeps=2)
    force = torch.full((3, 2), 2.0)
    speed = torch.full_like(force, env.target_speed)
    dense = force.repeat_interleave(2, dim=0)
    dense[1, 0] = 0
    dense[3, 1] = 4
    contact = demo.ContactWindow(torch.zeros(2, 4), skip=2)
    contact.append(torch.tensor([10.0, 10.0]))
    contact.append(torch.zeros(2))
    for sample in dense:
        contact.append(sample)
    for mask in (torch.tensor([True, False]), torch.tensor([True, True])):
        args = force[:, mask], speed[:, mask], env
        assert demo.recovery_metrics(
            *args, contact_summary=contact.summary(mask)
        ) == demo.recovery_metrics(*args, substep_forces=dense[:, mask])


def test_independent_reseed_matches_explicit_generator(demo, tmp_path):
    from benchmarks.grad_advdr_recovery import recipe
    from benchmarks.grad_advdr_replay import export_policy, replay

    cfg = recipe(19, 12, average_last=2, substeps=2, recontact_force=4.0)
    cfg.horizon = 6
    _, expected, _ = demo.fit_policy(
        "adv", cfg, reseed_generator=torch.Generator().manual_seed(cfg.seed + 2)
    )
    cfg.independent_reseed = True
    path = tmp_path / "paired.pt"
    demo.fit_policy("adv", cfg, checkpoint=path)
    _, trained, settings, updates = demo.load_policy(path)
    for x, y in zip(expected.parameters(), trained.parameters(), strict=True):
        assert torch.equal(x, y)
    exported = tmp_path / "paired.json"
    export_policy(exported, trained, settings, updates)
    _, _, restored, _ = demo.load_policy(exported)
    assert restored.training_mode == "adv"
    assert restored.independent_reseed
    row = replay(exported, [4], 4, 10, 8, grid_name="interior")
    assert row["adv_frac"] == cfg.adv_frac
    assert row["grid"] == "interior" and row["worlds"] == 4096
    with pytest.raises(ValueError, match="explicit reseed"):
        demo.fit_policy("adv", cfg, reseed_generator=torch.Generator())


def test_resume_during_weight_averaging_is_exact(demo, monkeypatch, tmp_path):
    from benchmarks.grad_advdr_recovery import recipe

    cfg = recipe(13, 12, average_last=5, substeps=2, recontact_force=4.0)
    cfg.train_substeps = 1
    cfg.refine_last = 5
    cfg.horizon = 6
    path = tmp_path / "train.pt"
    save = demo.save_checkpoint

    def stop_after_save(path, state):
        save(path, state)
        if state["completed"] == 9:
            raise InterruptedError

    monkeypatch.setattr(demo, "save_checkpoint", stop_after_save)
    with pytest.raises(InterruptedError):
        demo.fit_policy("adv", cfg, checkpoint=path, save_every=3)
    _, resumed, steps = demo.fit_policy("adv", cfg, checkpoint=path, resume=True)
    _, expected, expected_steps = demo.fit_policy("adv", cfg)
    assert steps == expected_steps
    rng = torch.get_rng_state()
    _, restored, _, completed = demo.load_policy(path)
    assert completed == cfg.updates
    from benchmarks.grad_advdr_replay import export_policy

    exported = tmp_path / "policy.json"
    export_policy(exported, restored, cfg, completed)
    with pytest.raises(FileExistsError):
        export_policy(exported, restored, cfg, completed)
    _, replayed, _, _ = demo.load_policy(exported)
    for p, q in zip(replayed.parameters(), restored.parameters(), strict=True):
        assert torch.equal(p, q)
    assert torch.equal(rng, torch.get_rng_state())
    for p, q in zip(restored.parameters(), expected.parameters(), strict=True):
        assert torch.equal(p, q)
    for p, q in zip(resumed.parameters(), expected.parameters(), strict=True):
        assert torch.equal(p, q)
    with pytest.raises(FileExistsError):
        demo.fit_policy("adv", cfg, checkpoint=path)


@pytest.mark.parametrize(
    "refine_last,expected", [(0, [2, 2]), (1, [2, 6]), (2, [6, 6])]
)
def test_training_resolution_does_not_leak_into_replay(
    demo, monkeypatch, tmp_path, refine_last, expected
):
    from benchmarks.grad_advdr_recovery import recipe

    cfg = recipe(17, 2, average_last=1, substeps=6, recontact_force=4.0)
    cfg.horizon = 6
    cfg.train_substeps = 2
    cfg.refine_last = refine_last
    seen = []
    losses = demo.WallSlide.losses

    def observe(self, *args, **kwargs):
        seen.append(self.substeps)
        return losses(self, *args, **kwargs)

    monkeypatch.setattr(demo.WallSlide, "losses", observe)
    path = tmp_path / "coarse.pt"
    env, _, _ = demo.fit_policy("adv", cfg, checkpoint=path)
    assert seen == expected
    assert env.substeps == 6
    restored, _, settings, _ = demo.load_policy(path)
    assert (restored.substeps, settings.train_substeps) == (6, 2)
    cfg.train_substeps = 3
    with pytest.raises(ValueError, match="configuration differs"):
        demo.fit_policy("adv", cfg, checkpoint=path, resume=True)


def test_portable_base_is_self_contained_after_training(demo, tmp_path):
    from benchmarks.grad_advdr_recovery import recipe
    from benchmarks.grad_advdr_replay import export_policy

    cfg = recipe(13, 2, average_last=1, substeps=2, recontact_force=4.0)
    cfg.horizon = 6
    _, base, _ = demo.fit_policy("adv", cfg)
    exported = tmp_path / "base.json"
    export_policy(exported, base, cfg, cfg.updates)
    cfg.recovery_from = str(exported)
    cfg.recovery_decay = 32
    cfg.recovery_feedback = 1.0
    cfg.recovery_context = True
    checkpoint = tmp_path / "adapted.pt"
    demo.fit_policy("adv", cfg, checkpoint=checkpoint)
    exported.unlink()
    _, restored, _, _ = demo.load_policy(checkpoint)
    assert restored.context
    assert (restored.decay, restored.feedback) == (32, 1.0)
    for p, q in zip(base.parameters(), restored.base.parameters(), strict=True):
        assert torch.equal(p, q)
    with pytest.raises(ValueError, match="without a recovery policy"):
        demo.load_slide_base(base, checkpoint, cfg)


def test_pulse_ranges_keep_the_mask_and_allow_a_fixed_case(demo):
    def draw(**kw):
        return demo.sample_pulses(64, 32, torch.Generator().manual_seed(42), **kw)

    default = draw()
    fixed = draw(magnitude=(17, 17), steps=(5, 6))
    assert torch.equal(default.any(0), fixed.any(0))
    assert torch.equal(fixed[5], default.any(0).float() * 17)
    assert fixed.count_nonzero() == default.count_nonzero()
    with pytest.raises(ValueError):
        draw(steps=(0, 33))
    with pytest.raises(ValueError):
        draw(magnitude=(0, 4))


def test_recovery_windows_are_per_world_and_normalized(demo):
    pulses = torch.zeros(20, 3)
    pulses[1, 0] = 8
    pulses[18, 1] = 17
    gap, tail = demo.recovery_weights(pulses)
    assert not gap[:, 2].any() and not tail[:, 2].any()
    assert torch.equal(gap[:, 0].nonzero().flatten(), torch.arange(1, 17))
    assert torch.equal(tail[:, 0].nonzero().flatten(), torch.arange(14, 17))
    for weights in (gap, tail):
        torch.testing.assert_close(weights.sum(0), torch.tensor([1.0, 1.0, 0.0]))
        assert (weights[18:, 1] == 0.5).all()


def test_recovery_branch_preserves_base_and_forgets_separation(demo):
    base = torch.nn.Sequential(
        torch.nn.Linear(7, 16), torch.nn.Tanh(), torch.nn.Linear(16, 2)
    )
    policy = demo.RecoveryPolicy(base)
    obs = torch.ones(3, 7, requires_grad=True)
    force = torch.tensor([0.0, 0.0, 2.0])
    touched = torch.tensor([False, True, True])
    gate = policy.next_gate(torch.zeros(3), touched, force)
    assert gate.tolist() == [0.0, 1.0, 0.0]
    assert torch.equal(policy(obs, gate), base(obs))
    with torch.no_grad():
        policy.correction[-2].bias.fill_(0.5)
    output = policy(obs, gate)
    assert torch.equal(output[::2], base(obs)[::2])
    assert (output[1] > base(obs)[1]).all()
    output.sum().backward()
    assert all(p.grad is None for p in base.parameters())
    assert obs.grad[0].abs().sum() > 0
    assert policy.correction[-2].bias.grad.abs().sum() > 0
    for _ in range(16):
        gate = policy.next_gate(gate, touched, torch.ones(3))
    assert not gate.any()
    policy.trigger_speed = 0.12
    speed = torch.tensor([-0.2, -0.12, 0.2])
    gate = policy.next_gate(gate, touched, torch.ones(3), speed)
    assert gate.tolist() == [0.0, 1.0, 0.0]


def test_recovery_decay_counts_from_the_last_trigger(demo):
    base = torch.nn.Sequential(torch.nn.Linear(2, 2))
    with pytest.raises(ValueError):
        demo.RecoveryPolicy(base, decay=0)
    policy = demo.RecoveryPolicy(base, decay=10)
    gate = torch.zeros(2)
    for tick in range(13):
        force = torch.tensor([tick != 0, tick not in (0, 2)], dtype=torch.float32)
        gate = policy.next_gate(gate, torch.ones_like(force, dtype=torch.bool), force)
        if tick == 10:
            assert gate.tolist() == pytest.approx([0.0, 0.2])
    assert not gate.any()


def test_tracking_bias_requires_contact_and_an_active_gate(demo):
    env = demo.WallSlide("error")
    q = torch.zeros(4, 2)
    jy = env.normal_jacobian(q)
    force = torch.tensor([0.0, 3.0, 3.0, 1.0], requires_grad=True)
    speed = torch.full_like(force, env.target_speed)
    gate = torch.tensor([1.0, 0.0, 1.0, 1.0])
    bias = env.tracking_bias(q, jy, torch.zeros_like(q), force, speed, gate)
    assert not bias[:2].any()
    assert (bias[2] < 0).all()
    torch.testing.assert_close(bias[3], -0.5 * bias[2])
    bias.sum().backward()
    assert force.grad[2] < 0


@pytest.mark.parametrize("alpha", [0.0, 0.25, 1.0])
def test_contact_context_freezes_per_world_and_keeps_gradients(demo, alpha):
    command = torch.ones(3, 2, requires_grad=True)
    last = torch.zeros(3, 4)
    state = demo.RecoveryPolicy.update_context(
        last,
        torch.tensor([0.0, 0.5, 0.0]),
        command,
        torch.tensor([1.0, 1.0, 0.0]),
        torch.ones(3),
        alpha=alpha,
    )
    assert torch.equal(state[0], torch.full((4,), alpha))
    assert not state[1:].any()
    held = demo.RecoveryPolicy.update_context(
        state, torch.ones(3), 2 * command, torch.ones(3), torch.zeros(3)
    )
    assert torch.equal(held, state)
    held.sum().backward()
    assert torch.equal(command.grad[0], torch.full((2,), alpha))
    assert not command.grad[1:].any()


def test_extra_unloading_limit_requires_touch_and_outward_motion(demo):
    with pytest.raises(ValueError):
        demo.WallSlide("error", unload_boost=4.0)
    env = demo.WallSlide(
        "error",
        substeps=20,
        residual=True,
        recontact_force=4.0,
        fast_recovery=True,
        unload_boost=4.0,
    )
    gap = torch.full((5,), 0.01)
    jy = torch.tensor([[1.0, 0.0]]).expand(5, 2)
    v = torch.tensor([[-0.3, 0.0], [-0.2, 0.0], [-0.15, 0.0], [-0.1, 0.0], [0.3, 0.0]])
    touched = torch.tensor([False, True, True, True, True])
    bias = env.recontact_bias(gap, jy, v, touched)
    torch.testing.assert_close(bias[:, 0], torch.tensor([0.0, 2.0, 1.5, 1.0, 1.0]))


@pytest.mark.parametrize("gains", [None, (192, 48)])
def test_fast_feedback_uses_only_past_substeps(demo, monkeypatch, gains):
    env = demo.WallSlide(
        "error",
        residual=True,
        recontact_force=4.0,
        fast_recovery=True,
        substeps=10,
        tangent_feedback=gains,
    )
    commands = []
    accelerate = env.acceleration

    def capture(q, v, command, *, external, coefficients):
        commands.append(command.clone())
        return accelerate(q, v, command, external=external, coefficients=coefficients)

    monkeypatch.setattr(env, "acceleration", capture)
    pulses = torch.zeros(18, 2)
    pulses[16, 0] = 18
    env.losses(lambda obs: torch.zeros_like(obs[:, :2]), 2, len(pulses), pulses=pulses)
    commands = torch.stack(commands)
    assert torch.equal(commands[:161, 0], commands[:161, 1])
    assert not torch.equal(commands[161:170, 0], commands[161:170, 1])
    if gains is None:
        assert torch.equal(commands[161:170, 1], commands[160, 1].expand(9, 2))
    else:
        assert not torch.equal(commands[161, 1], commands[160, 1])


def test_compare_replays_pairs_by_seed_and_timing(demo):
    from benchmarks.grad_advdr_summary import compare_replays

    def record(seed, rates):
        return dict(
            seed=seed,
            worlds=625,
            substeps=20,
            clean_horizon=96,
            newtons=18,
            window=16,
            clean_mean_loss=1,
            clean_max_loss=2,
            pulses=[
                dict(
                    step=k,
                    pulse_terminal_rate=v,
                    pulse_zero_force_s=0,
                    pulse_peak_force=3,
                    pulse_separation_rate=0,
                )
                for k, v in rates
            ],
        )

    a = record(1, [(16, 0.25), (48, 0.75)])
    b = record(2, [(16, 1), (48, 1)])
    c = record(1, [(48, 1), (16, 0.5)])
    result = compare_replays([b, c], [a, b])
    assert result["metrics"]["mean/terminal_rate"]["candidate_minus_baseline"] == 0.125
    assert result["metrics"]["step_16/terminal_rate"]["paired_se"] == pytest.approx(
        0.125
    )
    for invalid in (
        [b],
        [b, b],
        [b, dict(c, window=32)],
        [b, record(1, [(16, 1), (16, 0)])],
    ):
        with pytest.raises(ValueError):
            compare_replays(invalid, [a, b])


def test_replay_slice_matches_float_grid_and_excludes_global_losses(demo):
    from benchmarks.grad_advdr_summary import compare_replays

    def row(groups):
        return dict(
            seed=1,
            worlds=625,
            substeps=20,
            clean_horizon=96,
            newtons=18,
            window=16,
            pulses=[dict(step=16, by_parameter={"gain": groups})],
        )

    group = dict(
        value=1.2999999523162842,
        worlds=125,
        pulse_terminal_rate=0.5,
        pulse_zero_force_s=0.02,
        pulse_peak_force=3,
        pulse_separation_rate=0.2,
    )
    baseline = [row([group])]
    result = compare_replays(
        [row([dict(group, pulse_terminal_rate=0.75)])], baseline, group=("gain", 1.3)
    )
    assert result["config"]["group"]["worlds"] == 125
    assert result["metrics"]["mean/terminal_rate"]["candidate_minus_baseline"] == 0.25
    assert "clean_mean_loss" not in result["metrics"]
    for groups in ([], [group, group], [dict(group, worlds=100)]):
        with pytest.raises(ValueError):
            compare_replays([row(groups)], baseline, group=("gain", 1.3))


def test_dynamics_coefficients_are_local_to_the_rollout(demo, monkeypatch):
    env = demo.WallSlide("error", substeps=3)
    compute = env.dynamics_coefficients
    calls = []

    def count():
        calls.append(1)
        return compute()

    monkeypatch.setattr(env, "dynamics_coefficients", count)

    def policy(obs):
        return torch.ones_like(obs[:, :2]) * 0.2

    first = env.losses(policy, 1, 3)
    assert len(calls) == 1
    env.params["payload"] = torch.tensor(0.8)
    second = env.losses(policy, 1, 3)
    assert len(calls) == 2
    assert not torch.equal(first, second)
    env.params["payload"].requires_grad_()
    for _ in range(2):
        loss = env.losses(policy, 1, 3)
        assert torch.equal(loss, second)
        grad = torch.autograd.grad(loss.sum(), env.params["payload"])[0]
        assert torch.isfinite(grad)
    assert len(calls) == 2 + 2 * 3 * 3


def test_replay_interior_grid(demo):
    env = demo.WallSlide("error", residual=True)
    grid = demo.interior_grid(env)
    assert grid.shape == (4096, 4)
    for column, original in zip(grid.T, demo.parameter_grid(env).T, strict=True):
        assert len(column.unique()) == 8
        assert not torch.isin(column, original).any()
        assert original.min() < column.min() < column.max() < original.max()


@pytest.mark.parametrize("gains", [(-1, 0), (0, float("inf")), (float("nan"), 1), (1,)])
def test_invalid_tangent_feedback(demo, gains):
    with pytest.raises(ValueError, match="finite nonnegative"):
        demo.WallSlide("error", tangent_feedback=gains)


@pytest.mark.parametrize("limit", [0, -1, float("nan"), float("inf")])
def test_invalid_tangent_limit(demo, limit):
    with pytest.raises(ValueError, match="tangent-limit"):
        demo.WallSlide("error", tangent_limit=limit)


@pytest.mark.parametrize("limit", [2.0, 3.0])
def test_tangent_feedback_requires_fast_loop_and_preserves_gradients(demo, limit):
    with pytest.raises(ValueError, match="fast-recovery"):
        demo.WallSlide("error", tangent_feedback=(1, 2))
    env = demo.WallSlide(
        "error",
        residual=True,
        recontact_force=4,
        fast_recovery=True,
        substeps=10,
        tangent_feedback=(10, 5),
        tangent_limit=limit,
    )
    q = torch.tensor([[0.0, torch.pi / 2]]).repeat(4, 1)
    speed = torch.tensor([0.0, -0.1, 1.0, -1.0], requires_grad=True)
    tick = torch.tensor([0.0, -0.08, 0.0, 0.0], requires_grad=True)
    force = torch.tensor([0.0, 2.0, 1.0, 4.0])
    correction = env.tangent_bias(q, force, speed, tick)
    # The Jacobian is (-0.5, -0.5), with 4 and 2 N m joint scales.
    fx = torch.tensor([0.0, 0.1, -limit / 2, limit])
    torch.testing.assert_close(correction, fx[:, None] * torch.tensor([-0.125, -0.25]))
    correction[:, 0].sum().backward()
    torch.testing.assert_close(speed.grad, torch.tensor([0.0, 1.875, 0.0, 0.0]))
    torch.testing.assert_close(tick.grad, torch.tensor([0.0, -1.25, 0.0, 0.0]))


def test_tangent_feedback_export_remembers_training_settings(demo, tmp_path):
    from benchmarks.grad_advdr_recovery import recipe
    from benchmarks.grad_advdr_replay import replay

    cfg = recipe(23, 2, substeps=4, recontact_force=4.0)
    cfg.fast_recovery = True
    cfg.horizon = 8
    cfg.tangent_feedback = [12.0, 6.0]
    path = tmp_path / "fast.pt"
    demo.fit_policy("adv", cfg, checkpoint=path)

    def evaluate(file, **opts):
        return replay(file, [16], 16, 18, 32, deadline=16, **opts)

    initial = evaluate(path)
    folder = tmp_path / "export"
    changed = evaluate(
        path, tangent_feedback=[192.0, 48.0], tangent_limit=3.0, export_dir=folder
    )
    assert initial["pulses"] != changed["pulses"]
    portable = folder / "fast.json"
    loaded = evaluate(portable)
    assert loaded["pulses"] == changed["pulses"]
    assert loaded["tangent_limit"] == 3 and loaded["trained_tangent_limit"] == 2
    assert loaded["trained_tangent_feedback"] == [12.0, 6.0]
    assert loaded["tangent_feedback"] == [192.0, 48.0]
    disabled = evaluate(portable, tangent_feedback=[0.0, 0.0])
    assert disabled["trained_tangent_feedback"] == [12.0, 6.0]
    assert disabled["pulses"] == evaluate(path, tangent_feedback=[0.0, 0.0])["pulses"]


def test_delayed_command_resets_and_matches_independent_pulses(demo, tmp_path):
    from benchmarks.grad_advdr_recovery import recipe
    from benchmarks.grad_advdr_replay import load_replay
    from benchmarks.grad_advdr_timing import CORNER, timing_sweep

    cfg = recipe(23, 2, substeps=4, recontact_force=4.0)
    cfg.fast_recovery = True
    cfg.horizon = 8
    cfg.tangent_feedback = [12.0, 6.0]
    path = tmp_path / "fast.pt"
    demo.fit_policy("adv", cfg, checkpoint=path)
    with pytest.raises(ValueError, match="active tangent"):
        load_replay(path, tangent_feedback=[0, 0], tangent_delay=1)
    for invalid in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="inverse mass"):
            load_replay(path, tangent_inverse_mass=invalid)
    grid = torch.tensor([CORNER])
    env, policy, *_ = load_replay(path, tangent_delay=5)
    row = timing_sweep(path, steps=[12, 0], tangent_delay=5)
    for onset, misses, dense in zip(
        row["steps"], row["tick_misses"], row["substep_misses"], strict=True
    ):
        case = demo.evaluate_pulse(env, policy, grid, onset, 48, 18.0, deadline=16)
        assert case["pulse_sustained_rate"] == float(misses == 0)
        assert dense >= misses

    def trace(e):
        e.set_physics_params(dict(zip(e.physics_param_bounds(), grid.T, strict=True)))
        speeds = []
        e.losses(policy, 1, 4, substep_speeds=speeds)
        return torch.stack(speeds)

    predicted = load_replay(path, tangent_delay=5, tangent_inverse_mass=0.5)[0]
    assert torch.equal(trace(predicted), trace(predicted))
    assert torch.equal(
        trace(load_replay(path)[0]),
        trace(load_replay(path, tangent_inverse_mass=0.5)[0]),
    )

    # Inject a known nonzero command even before initial contact.
    env.tangent_bias = lambda q, *_: torch.full_like(q, 0.1)
    delayed = trace(env)
    assert torch.equal(delayed, trace(env))
    off = trace(load_replay(path, tangent_feedback=[0, 0])[0])
    assert torch.equal(delayed[:5], off[:5])
    assert not torch.equal(delayed[5], off[5])


def test_timing_counts_between_tick_misses_and_window_edges(demo, monkeypatch):
    from types import SimpleNamespace

    from benchmarks import grad_advdr_timing as timing

    env = demo.WallSlide("error", substeps=2)

    def simulate(policy, n, horizon, *, pulses, substep_forces, substep_speeds):
        assert pulses.nonzero().tolist() == [[0, 1], [2, 0]]
        force = torch.full((horizon * 2, n), env.target_force)
        force[[26, 27, 28, 95, 96], 1] = 0
        substep_forces.extend(force)
        substep_speeds.extend(torch.full_like(force, env.target_speed))

    monkeypatch.setattr(env, "losses", simulate)
    monkeypatch.setattr(
        timing, "load_replay", lambda *a, **kw: (env, None, SimpleNamespace(seed=1), 0)
    )
    row = timing.timing_sweep(Path("test.json"), steps=[2, 0])
    assert row["tick_misses"] == [0, 2]
    assert row["substep_misses"] == [0, 3]


def test_prediction_uses_only_pending_contact_scaled_impulses(demo):
    from collections import deque

    env = demo.WallSlide(
        "error",
        residual=True,
        recontact_force=4,
        fast_recovery=True,
        substeps=10,
        tangent_feedback=(100, 0),
        tangent_limit=2,
    )
    env.tangent_inverse_mass = 0.5
    q = torch.tensor([[0.0, torch.pi / 2]])
    queue = deque(maxlen=1)
    tick = torch.tensor([0.0])
    # Half contact scales the saturated 2 N command to 1 N for 2 ms.
    env.tangent_bias(q, torch.tensor([1.0]), torch.tensor([-1.0]), tick, queue)
    torch.testing.assert_close(queue[0], torch.tensor([0.002]))
    # At rest, only the pending impulse contributes to the speed estimate.
    correction = env.tangent_bias(q, torch.tensor([2.0]), tick, tick, queue)
    torch.testing.assert_close(correction, torch.tensor([[0.0125, 0.025]]))
    torch.testing.assert_close(queue[0], torch.tensor([-0.0002]))
    env.tangent_bias(q, torch.tensor([0.0]), tick, tick, queue)
    assert queue[0].item() == 0
