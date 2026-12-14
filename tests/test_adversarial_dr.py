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
    torch.testing.assert_close(dr.batch["gains"][:2], torch.tensor([[0.0, 2.0]] * 2))
    for key, x in dr.env.params.items():
        assert not x.requires_grad
        torch.testing.assert_close(x[2:], before[key][2:])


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
    with pytest.raises(ValueError, match="eight"):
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
