"""Gradient, engine parity and core training lifecycle checks."""

import json
from dataclasses import replace

import numpy as np
import pytest

from embodiedforge.core import Config

torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    "physics", ["numpy", "torch", "mujoco", "mjbatch", "newton", "mjx", "genesis"]
)
@pytest.mark.parametrize("task", ["reach", "hold"])
def test_engine_gradient(physics, task):
    from embodiedforge.differentiable import DifferentiableEnv
    from embodiedforge.env import VectorEnv

    if physics not in ("numpy", "torch"):
        pytest.importorskip("mujoco.mjx" if physics == "mjx" else physics)
    cfg = Config(task=task, physics=physics, num_envs=2, physics_hz=150)
    force = torch.tensor(
        [[0.15, -0.25], [0.3, 0.4]], dtype=torch.double, requires_grad=True
    )
    with (
        DifferentiableEnv(cfg) as env,
        VectorEnv(replace(cfg, physics="numpy")) as reference,
    ):

        def rollout(action, compare=False):
            env.reset(seed=cfg.seed)
            total = 0
            for i in range(8):
                u = action if i == 0 else -0.1 * env.observe()[:, :2]
                step = env.step(u)
                if compare:
                    other = reference.step(u.detach().numpy())
                    np.testing.assert_allclose(
                        step.observation.detach(),
                        other.observation["proprio"],
                        atol=2e-6,
                    )
                    np.testing.assert_allclose(
                        step.reward.detach(), other.reward, atol=2e-6
                    )
                total = total + step.reward.sum()
            return total + step.observation.square().sum()

        (gradient,) = torch.autograd.grad(rollout(force, True), force)
        assert gradient.abs().sum() > 0
        eps = 0.02 if physics == "newton" else 1e-5
        for row in range(2):
            for axis in range(2):
                delta = torch.zeros_like(force)
                delta[row, axis] = eps
                with torch.no_grad():
                    fd = (rollout(force + delta) - rollout(force - delta)) / (2 * eps)
                assert gradient[row, axis].item() == pytest.approx(
                    fd.item(), abs=3e-4 if physics == "newton" else 1e-8
                )


@pytest.mark.parametrize("physics", ["numpy", "torch", "newton", "mjx", "genesis"])
def test_partial_reset_freeze_and_detach(physics):
    from embodiedforge.differentiable import DifferentiableEnv

    if physics == "newton":
        pytest.importorskip("newton")
    if physics == "mjx":
        pytest.importorskip("mujoco.mjx")
    if physics == "genesis":
        pytest.importorskip("genesis")
    with DifferentiableEnv(Config(physics=physics, num_envs=2, max_steps=2)) as env:
        a = torch.zeros(2, 2, requires_grad=True)
        env.step(a)
        env.reset([0])
        second = env.step(torch.zeros_like(a))
        assert second.truncated.tolist() == [False, True]
        b = torch.zeros_like(a, requires_grad=True)
        last = env.step(b)
        assert last.reward[1] == 0
        assert torch.equal(last.observation[1], second.observation[1])
        ga, gb = torch.autograd.grad(last.observation[:, 2:4].sum(), (a, b))
        torch.testing.assert_close(ga, torch.tensor([[0.0, 0.0], [0.02, 0.02]]))
        torch.testing.assert_close(gb, torch.tensor([[0.02, 0.02], [0.0, 0.0]]))
        env.detach()
        assert not env.observe().requires_grad


def test_newton_tape_lifetime_and_vjp():
    wp = pytest.importorskip("warp")
    pytest.importorskip("newton")
    from embodiedforge.backends import physics_gradient
    from embodiedforge.differentiable import DifferentiableEnv

    cfg = Config(physics="newton", num_envs=2, max_steps=1, physics_hz=150)
    assert physics_gradient(cfg) == "warp_tape"
    u = torch.full((2, 2), 0.5, dtype=torch.float64, requires_grad=True)
    with DifferentiableEnv(cfg) as env:
        env.step(u)
        env.reset([1])
        v = u.detach().clone().requires_grad_()
        second = env.step(v)
        assert isinstance(second.observation.grad_fn, torch.autograd.graph.Node)
        assert isinstance(env.state.grad_fn.trace.tape, wp.Tape)
        final = env.step(u)  # all done
        loss = final.observation[:, 2:4].sum()
        env.reset()
        env.step(u.detach())  # ordinary, untracked reuse of the engine buffers
    for scale in (1.0, 3.5):
        gu, gv = torch.autograd.grad(loss * scale, (u, v), retain_graph=True)
        expected = torch.full_like(u[0], scale / cfg.control_hz)
        torch.testing.assert_close(gu[0], expected)
        torch.testing.assert_close(gv[1], expected)
        torch.testing.assert_close(gu[1], torch.zeros_like(expected))
        torch.testing.assert_close(gv[0], torch.zeros_like(expected))


@pytest.mark.parametrize("algorithm", ["apg", "shac"])
def test_cli_training_resume_and_evaluation(tmp_path, algorithm):
    from embodiedforge.apg import load_apg_checkpoint
    from embodiedforge.cli import main
    from embodiedforge.training import load_checkpoint

    run = tmp_path / "train"
    args = ["train", "--algorithm", algorithm, "--updates", "2", "--output"]
    main([*args, str(run), "--task", "hold", "--physics", "torch", "--horizon", "5"])
    first = load_apg_checkpoint(run, algorithm)
    resumed = tmp_path / "resume"
    main([*args, str(resumed), "--resume", str(run)])
    record = json.loads((resumed / "run.json").read_text())
    assert record["status"] == "complete" and record["saved_updates"] == 4
    assert record["physics_gradient"] == "torch_autograd"
    assert record["apg"]["horizon"] == 5
    metric = json.loads((resumed / "metrics.jsonl").read_text().splitlines()[-1])
    assert metric["actor_grad_norm"] > 0
    assert ("critic_loss" in metric) == (algorithm == "shac")
    path = resumed / "checkpoint.pt"
    model = load_checkpoint(path).policy
    assert not torch.equal(model.actor[-1].weight, first.bundle.policy.actor[-1].weight)
    main(["evaluate", "--checkpoint", str(path), "--physics", "numpy", "--steps", "5"])
    with pytest.raises(ValueError, match="algorithm"):
        load_apg_checkpoint(path, "apg" if algorithm == "shac" else "shac")


@pytest.mark.parametrize("algorithm,task", [("apg", "reach"), ("shac", "hold")])
def test_export_dynamic_core_actor(tmp_path, algorithm, task):
    for package in ("onnx", "onnxscript", "onnxruntime"):
        pytest.importorskip(package)
    from embodiedforge.cli import main
    from embodiedforge.core_onnx import ActorBundle
    from embodiedforge.env import VectorEnv
    from embodiedforge.training import load_checkpoint

    run, output = tmp_path / "run", tmp_path / "portable"
    main(
        [
            "train",
            "--task",
            task,
            "--algorithm",
            algorithm,
            "--physics",
            "torch",
            "--updates",
            "1",
            "--horizon",
            "4",
            "--output",
            str(run),
        ]
    )
    checkpoint = run / "checkpoint.pt"
    source = run if algorithm == "apg" else checkpoint
    main(["export", "--checkpoint", str(source), "--output", str(output)])
    actor = ActorBundle(output)
    original = load_checkpoint(checkpoint)
    assert actor.manifest["algorithm"] == algorithm
    assert actor.manifest["checkpoint_sha256"] == original.sha256
    assert actor.manifest["max_action_error"] < 2e-5
    assert actor.env_config == original.env_config
    with VectorEnv(Config(task=task, num_envs=9)) as env:
        actor.validate_environment(env.spec)
        scene = dict(env.spec["scene"], entity_ids=["other"])
        with pytest.raises(ValueError, match="scene"):
            actor.validate_environment(dict(env.spec, scene=scene))
        obs = env.observe()
        for n in (0, 1, 5, 9):
            inputs = {"proprio": obs["proprio"][:n]}
            actual = actor.policy.act(inputs)
            assert actual.shape == (n, 1, 2)
            np.testing.assert_allclose(
                actual, original.policy.act(inputs), rtol=0, atol=2e-5
            )
        with pytest.raises(ValueError, match="finite matrix"):
            actor.policy.act({"proprio": np.full_like(obs["proprio"], np.nan)})
    main(
        ["evaluate", "--checkpoint", str(output), "--physics", "numpy", "--steps", "4"]
    )
    with pytest.raises(FileExistsError):
        main(["export", "--checkpoint", str(source), "--output", str(output)])
    manifest = output / "manifest.json"
    content = json.loads(manifest.read_text())
    content["env_spec"]["action_units"] = "other"
    manifest.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="contract"):
        ActorBundle(output)
    (output / "actor.onnx").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="checksum"):
        ActorBundle(output)


def test_default_shac_horizon(tmp_path):
    from embodiedforge.cli import main

    main(
        [
            "train",
            "--algorithm",
            "shac",
            "--updates",
            "1",
            "--output",
            str(tmp_path / "run"),
        ]
    )
    config = json.loads((tmp_path / "run" / "config.json").read_text())
    assert config["apg"]["horizon"] == 64


def test_invalid_config():
    from embodiedforge.apg import APGConfig, DifferentiableEnv

    with pytest.raises(ValueError, match="planar"):
        DifferentiableEnv(Config(task="other"))
    for kwargs in ({"horizon": 0}, {"gamma": float("nan")}, {"learning_rate": -1}):
        with pytest.raises(ValueError):
            APGConfig(**kwargs)


def test_shac_uses_pre_reset_value_only_for_timeout_and_window():
    from embodiedforge.differentiable import TensorStep
    from embodiedforge.learning.apg import APGConfig, make_optimizer, update

    class Window:
        def detach(self):
            pass

        def observe(self):
            return torch.ones(3, 1)

        def step(self, action):
            return TensorStep(
                action,
                action[:, 0] * 0,
                torch.tensor([True, False, False]),
                torch.tensor([False, True, False]),
                torch.zeros(3, dtype=torch.bool),
            )

        def reset(self, ids):
            np.testing.assert_array_equal(ids, [0, 1])

    class Policy:
        actor = torch.nn.Linear(1, 1, bias=False)
        critic = torch.nn.Linear(1, 1, bias=False)

        def to_action(self, raw):
            return raw

        def value(self, obs):
            return self.critic(obs).squeeze(-1)

    model = Policy()
    with torch.no_grad():
        model.actor.weight.fill_(2)
        model.critic.weight.fill_(3)
    config = APGConfig(algorithm="shac", horizon=1, gamma=0.5, max_grad_norm=10)
    metrics = update(Window(), model, make_optimizer(model, config), config)
    assert metrics["loss"] == pytest.approx(-2)
    assert model.actor.weight.grad.item() == pytest.approx(-1)
    assert metrics["critic_loss"] == pytest.approx(3)
