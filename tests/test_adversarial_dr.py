import runpy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from embodiedforge.learning.adversarial_dr import (  # noqa: E402
    AdversarialDRCfg,
    GradAdvDRController,
)


class Physics:
    def physics_param_bounds(self):
        return {
            "mass": (torch.tensor(1.0), torch.tensor(3.0)),
            "gains": (torch.tensor([0.0, 2.0]), torch.tensor([1.0, 2.0])),
        }

    def set_physics_params(self, params):
        self.params = params


def make(**kwargs):
    return GradAdvDRController(
        Physics(),
        4,
        AdversarialDRCfg(**kwargs),
        generator=torch.Generator().manual_seed(42),
    )


def test_joint_backward_projects_only_adversarial_worlds():
    dr = make(alpha=1)
    actor = torch.tensor(1.0, requires_grad=True)
    calls = []

    def update():
        p = dr.env.params
        calls.append(p)
        (actor * p["mass"] - p["gains"].sum(-1)).mean().backward()
        return {"actor": 1.0}

    metrics = dr.run_update(update)
    (before,) = calls
    torch.testing.assert_close(actor.grad, before["mass"].mean())
    assert metrics["actor"] == 1 and metrics["adv_active_components"] == 4
    assert metrics["adv/mass/q25"] == metrics["adv/mass/q75"] == 3
    assert metrics["adv_corner_frac"] == 1
    assert metrics["adv/mass/upper_frac"] == 1
    assert metrics["adv/mass/lower_frac"] == 0
    assert metrics["adv/gains/lower_frac"] == 1
    assert metrics["adv/gains/upper_frac"] == 0
    torch.testing.assert_close(dr.batch["gains"][:2], torch.tensor([[0.0, 2.0]] * 2))
    for key, x in dr.env.params.items():
        assert not x.requires_grad
        torch.testing.assert_close(x[2:], before[key][2:])


def test_bound_fractions_exclude_fixed_components_and_uniform_anchors():
    class FixedPhysics(Physics):
        def physics_param_bounds(self):
            fixed = torch.tensor([1.0, 2.0])
            return {"fixed": (fixed, fixed), **super().physics_param_bounds()}

    dr = GradAdvDRController(FixedPhysics(), 4, AdversarialDRCfg(alpha=1))

    def update():
        p = dr.env.params
        loss = p["mass"][0] - p["mass"][1] + p["gains"].sum() + p["fixed"].sum()
        loss.backward()
        return {}

    metrics = dr.run_update(update)
    for name in ("lower_frac", "upper_frac"):
        assert metrics[f"adv/mass/{name}"] == 0.5
        assert metrics[f"adv/fixed/{name}"] == 0


def test_corner_fraction_requires_all_axes_in_the_same_world():
    dr = make(alpha=1, adv_frac=1)

    def update():
        p = dr.env.params
        (p["mass"][:3].sum() + p["gains"][1:].sum()).backward()
        return {}

    metrics = dr.run_update(update)
    assert metrics["adv/mass/upper_frac"] == 0.75
    assert metrics["adv/gains/upper_frac"] == 0.75
    assert metrics["adv_corner_frac"] == 0.5


def test_schedule_and_reseed():
    dr = make(warmup_updates=2, interval=2, reseed_every=2, reseed_frac=0.5, alpha=1)
    seen = []

    def update():
        p = dr.env.params
        seen.append(p)
        if p["mass"].requires_grad:
            sum(x.sum() for x in p.values()).backward()
        return {}

    results = [dr.run_update(update) for _ in range(5)]
    assert [p["mass"].requires_grad for p in seen] == [False, False, True, False, True]
    assert [m["adv_steps_taken"] for m in results] == [0, 0, 1, 1, 2]
    assert results[-1]["adv_reseeded"] == 1
    assert (seen[0]["mass"] != seen[1]["mass"]).all()
    assert (seen[3]["mass"][:2] == 3).all()
    assert (seen[3]["mass"][2:] != seen[4]["mass"][2:]).all()
    changed = dr.batch["mass"][:2] != 3
    assert changed.sum() == 1
    assert torch.equal(changed, dr.batch["gains"][:2, 0] != 1)


@pytest.mark.parametrize("skip", [True, False])
def test_skip_and_invalid_gradients(skip):
    dr = make(reseed_every=1, reseed_frac=1)
    before = {}

    def update():
        before.update(dr.env.params)
        if not skip:
            before["mass"].backward(
                torch.tensor([float("nan"), float("inf"), 1.0, 1.0])
            )
            (before["gains"] * 1e-15).sum().backward()
        return {"skipped_update": float(skip)}

    assert dr.run_update(update)["adv_steps_taken"] == 0
    for k, x in dr.batch.items():
        torch.testing.assert_close(x, before[k])
        assert not dr.env.params[k].requires_grad


def test_cleanup_on_disconnected_graph_and_exception():
    dr = make()
    with pytest.raises(RuntimeError, match="Disconnected"):
        dr.run_update(lambda: {})
    assert not dr.env.params["mass"].requires_grad

    def fail():
        raise ArithmeticError

    with pytest.raises(ArithmeticError):
        dr.run_update(fail)
    assert not dr.env.params["mass"].requires_grad
    assert dr.updates == dr.steps == 0


def test_uniform_refresh():
    dr = make(adv_frac=0)
    dr.run_update(lambda: {})
    initial = dr.batch["mass"]
    dr.run_update(lambda: {})
    assert not initial.requires_grad and (initial != dr.batch["mass"]).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adv_frac": 0.01},
        {"alpha": float("nan")},
        {"interval": 0},
        {"eps": -1},
        {"warmup_updates": 1.5},
        {"reseed_frac": 1.2},
    ],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


@pytest.mark.parametrize("observation", ["error", "delta", "history"])
def test_cart_multistep_gradients_match_central_differences(observation):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["Cart"](observation)
    params = {k: v.double().repeat(2).requires_grad_() for k, v in env.params.items()}
    with torch.no_grad():
        params["mass"][1] = 1.6
    weight = torch.tensor(0.25, dtype=torch.float64, requires_grad=True)

    def objective():
        env.set_physics_params(params)
        return env.losses(
            lambda obs: weight * obs.sum(dim=1, keepdim=True), 2, 16
        ).mean()

    objective().backward()
    with torch.no_grad():
        for x in [weight, *params.values()]:
            for i in range(x.numel()):
                element = x.view(-1)[i]
                original = element.clone()
                element.copy_(original + 1e-5)
                plus = objective()
                element.copy_(original - 1e-5)
                minus = objective()
                element.copy_(original)
                torch.testing.assert_close(
                    x.grad.view(-1)[i], (plus - minus) / 2e-5, rtol=1e-6, atol=1e-9
                )


def test_bad_bounds():
    env = Physics()
    env.physics_param_bounds = lambda: {"drag": (torch.tensor(1.0), torch.tensor(-1.0))}
    with pytest.raises(ValueError, match="drag"):
        GradAdvDRController(env, 4, AdversarialDRCfg())


def test_scale_and_mixed_gradient_mask():
    dr = make(alpha=0.1)
    before = {}

    def update():
        before.update(dr.env.params)
        before["mass"].backward(torch.tensor([-1.0, float("nan"), 0.0, 0.0]))
        (before["gains"] * 1e-13).sum().backward()
        return {}

    metrics = dr.run_update(update)
    assert metrics["adv_active_components"] == 1
    expected = before["mass"].detach().clone()
    expected[0] = (expected[0] - 0.2).clamp(min=1)
    torch.testing.assert_close(dr.batch["mass"], expected)
    torch.testing.assert_close(dr.batch["gains"], before["gains"])


@pytest.mark.parametrize("every, expected", [(0, []), (1, [1, 3, 5]), (2, [1, 5])])
def test_stats_schedule_is_independent_of_ascent(every, expected):
    dr = make(warmup_updates=1, interval=2, stats_every=every)

    def update():
        loss = sum(x.sum() for x in dr.env.params.values())
        if loss.requires_grad:
            loss.backward()
        return {}

    results = [dr.run_update(update) for _ in range(6)]
    assert [i for i, m in enumerate(results) if "adv/mass/mean" in m] == expected
    assert [i for i, m in enumerate(results) if "adv_corner_frac" in m] == expected
    assert results[-1]["adv_steps_taken"] == 3


@pytest.mark.parametrize("rms", [False, True])
def test_cart_loss_weights(rms):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    aggregate = runpy.run_path(str(example))["aggregate_loss"]
    costs = torch.tensor([1.0, 7.0], requires_grad=True)
    loss = aggregate(costs, rms=rms)
    loss.backward()
    assert loss.item() == pytest.approx(5 if rms else 4)
    expected = [0.1, 0.7] if rms else [0.5, 0.5]
    torch.testing.assert_close(costs.grad, torch.tensor(expected))
    zeros = torch.zeros(2, requires_grad=True)
    aggregate(zeros, rms=rms).backward()
    assert torch.isfinite(zeros.grad).all()


def test_cart_corners_use_only_reserved_worlds():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["Cart"]()
    with pytest.raises(ValueError, match="8"):
        env.corner_params(7)
    corners = env.corner_params(8)
    grid = torch.stack(list(corners.values()), dim=1)
    assert grid.unique(dim=0).shape == (8, 3)
    for key, (lo, hi) in env.physics_param_bounds().items():
        assert ((corners[key] == lo) | (corners[key] == hi)).all()


def test_cart_interior_evaluation_excludes_grid_and_corners():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    module = runpy.run_path(str(example))
    env = module["Cart"]()
    batches = []

    def record(policy, worlds, horizon):
        batches.append(env.params)
        return torch.arange(worlds, dtype=torch.float32)

    env.losses = record
    metrics = module["evaluate"](env, None, 1)
    _, grid, interior = batches
    for name, (lo, hi) in env.physics_param_bounds().items():
        values = interior[name]
        assert (values > lo).all() and (values < hi).all()
        assert not torch.isin(values, grid[name]).any()
    assert torch.stack(list(interior.values()), dim=1).unique(dim=0).shape == (512, 3)
    assert metrics["interior_mean_loss"] == 255.5
    assert metrics["interior_max_loss"] == 511
    assert metrics["grid_max_loss"] == 124


@pytest.mark.parametrize("mode,size", [("error", 1), ("delta", 2), ("history", 3)])
def test_cart_observations_are_causal_and_reset(mode, size):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["Cart"](mode)
    env.set_physics_params(
        {"mass": torch.tensor([1.0, 2.0]), "gain": torch.ones(2), "drag": torch.ones(2)}
    )
    seen = []

    def policy(obs):
        seen.append(obs)
        return torch.full_like(obs[:, :1], 0.5).atanh()

    env.losses(policy, 2, 2)
    env.losses(policy, 2, 1)
    first = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])[:, :size]
    second = torch.tensor([[0.8, 0.2, 0.5], [0.9, 0.1, 0.5]])[:, :size]
    torch.testing.assert_close(seen[0], first)
    torch.testing.assert_close(seen[1], second)
    torch.testing.assert_close(seen[2], first)


def test_arm_acceleration_matches_lagrange_equations():
    """Derive the reference from the Cartesian velocities of both rods and the load."""
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    arm = runpy.run_path(str(example))["PlanarArm"]("error")
    q = torch.tensor([0.6, -1.1], dtype=torch.double, requires_grad=True)
    v = q.new_tensor([1.2, -0.7], requires_grad=True)
    command = q.new_tensor([0.3, -0.8])
    arm.set_physics_params({k: x.double() for k, x in arm.params.items()})

    def tangent(angle):
        return torch.stack((-angle.sin(), angle.cos()))

    first = 0.5 * tangent(q[0]) * v[0]
    second = 0.5 * tangent(q.sum()) * v.sum()
    energy = 0.5 * (
        (first / 2).square().sum()
        + (first + second / 2).square().sum()
        + arm.params["payload"] * (first + second).square().sum()
        + (0.5**2 / 12) * (v[0].square() + v.sum().square())
        + 0.04 * v.square().sum()
    )
    dq, momentum = torch.autograd.grad(energy, (q, v), create_graph=True)
    acceleration = arm.acceleration(q[None], v[None], command[None])[0]
    rates = []
    for component in momentum:
        pq, pv = torch.autograd.grad(component, (q, v), retain_graph=True)
        rates.append(pq @ v + pv @ acceleration)
    force = (
        arm.params["gain"] * command * q.new_tensor([4, 2]) - arm.params["damping"] * v
    )
    torch.testing.assert_close(torch.stack(rates) - dq, force, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("observation", ["error", "delta", "history"])
def test_arm_batched_policy_and_physics_gradients(observation):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    arm = runpy.run_path(str(example))["PlanarArm"](observation)
    params = [
        torch.tensor(values, dtype=torch.double, requires_grad=True)
        for values in ([0.1, 0.7], [0.2, 0.65], [1.2, 0.8])
    ]
    scale = torch.tensor(0.35, dtype=torch.double, requires_grad=True)

    def rollout(payload, damping, gain, weight):
        arm.set_physics_params({"payload": payload, "damping": damping, "gain": gain})

        def policy(obs):
            return (
                weight * obs[:, :2]
                - 0.2 * obs[:, 2:4]
                + 0.05 * obs[:, 4:].sum(1, keepdim=True)
            )

        return arm.losses(policy, 2, 12)

    assert torch.autograd.gradcheck(rollout, (*params, scale), rtol=1e-5, atol=1e-8)


def test_arm_joint_backward_and_grid_evaluation():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    module = runpy.run_path(str(example))
    arm = module["PlanarArm"]("history")
    dr = GradAdvDRController(
        arm, 4, AdversarialDRCfg(), generator=torch.Generator().manual_seed(9)
    )
    weights = torch.eye(arm.input_size, arm.output_size, requires_grad=True)

    def policy(obs):
        return obs @ weights

    def update():
        losses = arm.losses(policy, 4, 24)
        module["aggregate_loss"](losses, rms=True).backward()
        return {}

    metrics = dr.run_update(update)
    assert metrics["adv_active_components"] == 6
    assert weights.grad.isfinite().all() and weights.grad.abs().sum() > 0
    evaluation = module["evaluate"](arm, policy, 24)
    assert set(evaluation["worst_params"]) == {"payload", "gain", "damping"}
    assert 0 < evaluation["nominal_loss"] <= evaluation["grid_max_loss"]
    assert 0 < evaluation["interior_mean_loss"] <= evaluation["interior_max_loss"]


def test_wall_contact_is_unilateral_and_conservative():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallPress"]("error")
    q = torch.tensor(
        [[0.0, 0.0], [0.2, -0.12], [-0.1, 0.4]], dtype=torch.double, requires_grad=True
    )
    gap, force, torque, _, _ = env.contact(q, torch.zeros_like(q))
    assert gap[0] > 0 and force[0] == 0 and not torque[0].any()
    assert (gap[1:] < 0).all() and (force[1:] > 0).all()
    height = (q[:, 0].sin() + q.sum(1).sin()) / 2
    potential = (
        0.5 * env.params["stiffness"] * (height - env.wall_y).clamp_min(0).square()
    )
    (expected,) = torch.autograd.grad(-potential.sum(), q)
    torch.testing.assert_close(torque, expected)


@pytest.mark.parametrize("integral", [False, True])
def test_wall_press_gradients_through_contact(integral):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallPress"]("history", integral=integral)
    inputs = [
        torch.tensor(x, dtype=torch.double, requires_grad=True)
        for x in ([0.2, 0.6], [140.0, 290.0], [1.2, 0.8], 0.04)
    ]

    def rollout(payload, stiffness, gain, weight):
        env.set_physics_params(dict(payload=payload, stiffness=stiffness, gain=gain))

        def policy(obs):
            return (
                weight * obs[:, :2]
                - 0.2 * obs[:, 2:4]
                + 0.02 * obs[:, 4:6]
                + 0.01 * obs[:, 6:8]
                + 0.03 * obs[:, 8:].sum(-1, keepdim=True)
            )

        trace = []
        losses = env.losses(policy, 2, 20, force_trace=trace)
        assert not trace[0].any() and (torch.stack(trace).amax(0) > 0).all()
        return losses

    assert torch.autograd.gradcheck(rollout, tuple(inputs), rtol=1e-5, atol=1e-7)


def test_press_grid_reports_zero_contact_when_motors_idle():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    module = runpy.run_path(str(example))
    env = module["WallPress"]("delta")
    metrics = module["evaluate"](
        env, lambda obs: torch.full_like(obs[:, :2], -env.motor_bias), 8
    )
    assert metrics["grid_peak_force"] == metrics["grid_tail_contact"] == 0
    assert metrics["grid_tail_force_mae"] == env.target_force


def test_press_integral_is_bounded_and_cleared_on_separation():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallPress"]("error", integral=True)
    previous = torch.tensor([0.08, 0.095, -0.09, 0.02, 0.0])
    force = torch.tensor([0.0, 1.0, 4.0, 2.0, 1.0])
    expected = torch.tensor([0.0, 0.1, -0.1, 0.02, 0.01])
    torch.testing.assert_close(env.integrate_error(previous, force), expected)


@pytest.mark.parametrize(
    "observation,size", [("error", 5), ("delta", 7), ("history", 9)]
)
def test_press_policy_receives_current_integral(observation, size):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallPress"](observation, integral=True)
    seen = []

    def policy(obs):
        seen.append(obs)
        return torch.zeros_like(obs[:, :2])

    trace = []
    env.losses(policy, 1, 24, force_trace=trace)
    assert env.input_size == size
    assert seen[0].shape == (1, size) and seen[0][0, -1] == 0
    first = next(i for i, f in enumerate(trace) if f.item() > 0)
    torch.testing.assert_close(seen[first + 1][:, -1], (1 - trace[first] / 2) * 0.2)
    env.losses(policy, 1, 1)
    assert seen[-1][0, -1] == 0


def test_slide_friction_dissipates_power_and_vanishes_in_separation():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallSlide"]("error")
    q = torch.tensor(
        [[-0.56, 1.2]] * 3 + [[-0.6, 1.2]], dtype=torch.double, requires_grad=True
    )
    v = q.new_tensor([[0.0, 1.0], [0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    _, force, combined, speed, _ = env.contact(q, v)
    assert (force[:3] > 0).all() and force[3] == 0
    torque = combined - combined[2] * (force > 0)[:, None]
    x = 0.5 * (q[:, 0].cos() + q.sum(-1).cos())
    (jac,) = torch.autograd.grad(x.sum(), q)
    torch.testing.assert_close(speed, (jac * v).sum(-1))
    power = (torque * v).sum(-1)
    assert (power[:2] < 0).all()
    assert not torque[2:].any()
    torch.testing.assert_close(torque[0], -torque[1])
    assert (power.abs() <= env.params["friction"] * force * speed.abs()).all()


@pytest.mark.parametrize("residual", [False, True])
def test_slide_four_parameter_corners_and_gradients(residual):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallSlide"](
        "history", integral=True, residual=residual
    )
    with pytest.raises(ValueError, match="16"):
        env.corner_params(15)
    corners = env.corner_params(16)
    assert torch.stack(list(corners.values()), dim=1).unique(dim=0).shape == (16, 4)
    inputs = [
        torch.tensor(x, dtype=torch.double, requires_grad=True)
        for x in ([0.2, 0.6], [140.0, 290.0], [1.2, 0.8], [0.2, 0.7], 0.04)
    ]

    def rollout(payload, stiffness, gain, friction, weight):
        env.set_physics_params(
            dict(payload=payload, stiffness=stiffness, gain=gain, friction=friction)
        )

        def policy(obs):
            assert obs.shape == (2, env.input_size)
            return (
                weight * obs[:, :2]
                - 0.2 * obs[:, 2:4]
                + 0.01 * obs[:, 4:].sum(1, keepdim=True)
            )

        return env.losses(policy, 2, 20)

    assert torch.autograd.gradcheck(rollout, tuple(inputs), rtol=1e-5, atol=1e-7)
    assert torch.autograd.grad(rollout(*inputs).sum(), inputs[3])[0].abs().min() > 0


def test_slide_feedback_does_not_read_randomized_friction():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallSlide"]("error", residual=True)
    env.params["friction"] = torch.tensor([0.1, 0.9])
    q = torch.tensor([[-0.56, 1.2]] * 2)
    v = torch.tensor([[0.0, 0.5]] * 2)
    _, force, torque, _, bias = env.contact(q, v)
    assert force.min() > 0
    torch.testing.assert_close(bias[0], bias[1])
    assert not torch.allclose(torque[0], torque[1])


def test_slide_contact_loss_counts_each_world_once():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    module = runpy.run_path(str(example))
    env = module["WallSlide"]("error")

    def losses(policy, worlds, horizon, *, force_trace=None, speed_trace=None):
        if force_trace is not None:
            assert worlds == 625
            for step in range(horizon):
                force = torch.zeros(worlds)
                force[0] = step % 2
                force[1] = step >= 2
                force_trace.append(force)
                speed_trace.append(torch.full_like(force, -0.1))
        return torch.zeros(worlds)

    env.losses = losses
    metrics = module["evaluate"](env, None, 8)
    assert metrics["grid_contact_loss"] == pytest.approx(1 / 625)
    assert metrics["grid_tail_speed_mae"] == pytest.approx(0.02)


def test_slide_pulse_sampling_is_bounded_and_reproducible():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    sample = runpy.run_path(str(example))["sample_pulses"]
    a = sample(128, 32, torch.Generator().manual_seed(11))
    b = sample(128, 32, torch.Generator().manual_seed(11))
    torch.testing.assert_close(a, b)
    assert a.shape == (32, 128)
    assert not a[:10].any() and not a[21:].any()
    assert (a.count_nonzero(dim=0) <= 1).all()
    assert 0 < a.count_nonzero() < 128
    assert a[a > 0].min() >= 6 and a.max() <= 12


def test_recovery_requires_consecutive_force_and_speed_samples():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    module = runpy.run_path(str(example))
    env = module["WallSlide"]("error")
    force = torch.full((6, 3), 2.0)
    speed = torch.full_like(force, env.target_speed)
    force[0, 1] = 0
    speed[1, 1] = 0
    speed[2, 2] = 0
    force[4, 2] = 3
    metrics = module["recovery_metrics"](force, speed, env)
    assert metrics["pulse_recovery_rate"] == pytest.approx(2 / 3)
    assert metrics["pulse_capped_time_s"] == pytest.approx((3 + 5 + 6) * env.dt / 3)
    assert metrics["pulse_separation_rate"] == pytest.approx(1 / 3)
    assert metrics["pulse_peak_force"] == 3


def test_slide_pulse_is_causal_and_local_to_one_world():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallSlide"]("error", residual=True)
    observations = []

    def policy(obs):
        observations.append(obs)
        return torch.zeros_like(obs[:, :2])

    pulses = torch.zeros(16, 2)
    pulses[10, 0] = 14
    forces = []
    losses = env.losses(policy, 2, 16, pulses=pulses, force_trace=forces)
    baseline = env.losses(policy, 2, 16)
    for obs in observations[:11]:
        torch.testing.assert_close(obs[0], obs[1])
    assert forces[10][0] < forces[10][1]
    torch.testing.assert_close(losses[1], baseline[1])
    assert losses[0] != baseline[0]


def test_recovery_damping_only_opposes_fast_separation():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    cls = runpy.run_path(str(example))["WallSlide"]
    base = cls("error", residual=True)
    damped = cls("error", residual=True, recovery_damping=35)
    q = torch.zeros(3, 2)
    v = torch.tensor([[0.2, 0.0], [-0.04, 0.0], [-0.15, 0.0]])
    bias = damped.contact(q, v)[-1] - base.contact(q, v)[-1]
    torch.testing.assert_close(bias[:2], torch.zeros(2, 2))
    torch.testing.assert_close(bias[2], torch.full((2,), 0.875))


def test_pulse_evaluation_keeps_clean_metrics_unchanged():
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    module = runpy.run_path(str(example))
    env = module["WallSlide"]("error", residual=True, recovery_damping=35)

    def policy(obs):
        return torch.zeros_like(obs[:, :2])

    clean = module["evaluate"](env, policy, 12)
    both = module["evaluate"](env, policy, 12, eval_pulse=14)
    assert clean == {k: v for k, v in both.items() if not k.startswith("pulse_")}
    assert 0 <= both["pulse_recovery_rate"] <= 1
    assert 3 * env.dt <= both["pulse_capped_time_s"] <= 6 * env.dt


@pytest.mark.parametrize("normal_speed", [False, True])
def test_pulse_physics_gradients_match_finite_differences(normal_speed):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallSlide"](
        "error", residual=True, recovery_damping=35, normal_speed=normal_speed
    )
    pulses = torch.zeros(16, 1, dtype=torch.double)
    pulses[8] = 10

    def rollout(load, friction, weight):
        env.set_physics_params(
            dict(
                payload=load,
                stiffness=load.new_tensor([180.0]),
                gain=load.new_tensor([1.1]),
                friction=friction,
            )
        )

        def policy(obs):
            return weight * obs[:, :2] + (0.05 * obs[:, -1:] if normal_speed else 0)

        return env.losses(policy, 1, 16, pulses=pulses)

    args = tuple(
        torch.tensor([x], dtype=torch.double, requires_grad=True)
        for x in (0.45, 0.3, 0.1)
    )
    assert torch.autograd.gradcheck(rollout, args, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("rms", [False, True])
def test_pulse_weight_uses_group_reductions_and_preserves_gradients(rms):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    grouped = runpy.run_path(str(example))["grouped_loss"]
    costs = torch.tensor([3.0, 2.0, 4.0], requires_grad=True)
    mask = torch.tensor([False, True, False])
    loss = grouped(costs, mask, rms=rms, pulse_weight=0.25)
    clean = 12.5**0.5 if rms else 3.5
    assert loss.item() == pytest.approx(0.75 * clean + 0.25 * 2)
    loss.backward()
    expected = torch.tensor([0.375, 0.25, 0.375])
    if rms:
        expected[~mask] *= costs.detach()[~mask] / clean
    torch.testing.assert_close(costs.grad, expected)
    for only in (False, True):
        single = grouped(costs, torch.full_like(mask, only), rms=rms, pulse_weight=0.25)
        assert single.item() == pytest.approx((29 / 3) ** 0.5 if rms else 3.0)


@pytest.mark.parametrize("observation", ["error", "delta", "history"])
def test_normal_speed_observation_uses_current_state(observation):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    env = runpy.run_path(str(example))["WallSlide"](
        observation, normal_speed=True, integral=True, residual=True
    )
    seen = []

    def policy(obs):
        seen.append(obs)
        return torch.zeros_like(obs[:, :2])

    env.losses(policy, 1, 3)
    assert seen[0].shape == (1, env.input_size)
    assert seen[0][0, -1] == 0
    v = 4 * seen[1][:, 2:4]
    q = v.new_tensor(env.initial_angles) + env.dt * v
    expected = 0.5 * (q[:, 0].cos() * v[:, 0] + q.sum(1).cos() * v.sum(1))
    torch.testing.assert_close(seen[1][:, -1] * 0.2, expected)


@pytest.mark.parametrize(
    "options",
    [
        ["--normal-speed"],
        ["--small-residual-init"],
        ["--clean-tail-weight", "1"],
        ["--task", "slide", "--train-pulses", "--clean-tail-weight", "inf"],
        ["--average-last", "-1"],
        ["--updates", "3", "--average-last", "4"],
        ["--pulse-weight", "0.25"],
        ["--task", "slide", "--train-pulses", "--pulse-weight", "nan"],
        ["--task", "slide", "--train-pulses", "--pulse-weight", "1"],
    ],
)
def test_invalid_slide_options_fail_before_training(monkeypatch, options):
    example = Path(__file__).resolve().parents[1] / "examples" / "grad_advdr.py"
    monkeypatch.setattr("sys.argv", [str(example), *options])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(example), run_name="__main__")
    assert exc.value.code == 2


def test_separate_reseed_stream_preserves_uniform_draws():
    uniform = make(adv_frac=0)

    def paired(seed):
        return GradAdvDRController(
            Physics(),
            4,
            AdversarialDRCfg(interval=1, reseed_every=1, reseed_frac=0.5, alpha=1),
            generator=torch.Generator().manual_seed(42),
            reseed_generator=torch.Generator().manual_seed(seed),
        )

    first, repeat, other = paired(7), paired(7), paired(8)

    def advance(dr):
        sum(x.sum() for x in dr.env.params.values()).backward()
        return {}

    for _ in range(5):
        uniform.run_update(lambda: {})
        for dr in (first, repeat, other):
            assert dr.run_update(lambda dr=dr: advance(dr))["adv_reseeded"] == 1
            assert torch.equal(dr.generator.get_state(), uniform.generator.get_state())
            for key, x in dr.batch.items():
                assert torch.equal(x[2:], uniform.batch[key][2:])
            assert torch.equal(dr.batch["mass"][:2] < 3, dr.batch["gains"][:2, 0] < 1)
        for key in first.batch:
            assert torch.equal(first.batch[key], repeat.batch[key])
        assert not torch.equal(first.batch["mass"], other.batch["mass"])


def test_resume_restores_anchors_and_reseed_stream_without_aliasing():
    def new(seed):
        return GradAdvDRController(
            Physics(),
            8,
            AdversarialDRCfg(warmup_updates=2, interval=2, reseed_every=2),
            generator=torch.Generator().manual_seed(seed),
            reseed_generator=torch.Generator().manual_seed(seed + 10),
        )

    def step(dr):
        def update():
            params = dr.env.params
            if params["mass"].requires_grad:
                sum(x.sum() for x in params.values()).backward()
            return {}

        return dr.run_update(update)

    first, restored = new(1), new(99)
    for _ in range(5):
        step(first)
    saved = first.state_dict()
    restored.load_state_dict(saved)
    assert restored.env.params is restored.batch
    saved["batch"]["mass"].fill_(0)
    for _ in range(7):
        assert step(first) == step(restored)
        for key in first.batch:
            assert torch.equal(first.batch[key], restored.batch[key])
    assert restored.steps == first.steps == 5


def test_reject_invalid_checkpoint_before_replacing_batch_or_rng():
    dr = make(warmup_updates=5)
    dr.run_update(lambda: {})
    before = dr.env.params
    state = dr.state_dict()
    state["batch"]["mass"][0] = float("nan")
    with pytest.raises(ValueError, match="batch"):
        dr.load_state_dict(state)
    assert dr.env.params is before
    assert torch.equal(dr.generator.get_state(), state["generator"])
    state = dr.state_dict()
    state["steps"] = 1
    with pytest.raises(ValueError, match="step"):
        dr.load_state_dict(state)
