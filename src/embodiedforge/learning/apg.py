"""Pathwise policy gradients through a finite window of tensor transitions."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class APGConfig:
    algorithm: str = "apg"
    updates: int = 30
    horizon: int = 100
    gamma: float = 0.99
    learning_rate: float = 0.003
    max_grad_norm: float = 1.0
    seed: int = 0

    def __post_init__(self):
        if self.algorithm not in ("apg", "shac"):
            raise ValueError("Expected apg or shac")
        for name in ("updates", "horizon"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("Invalid seed")
        for name in ("learning_rate", "max_grad_norm", "gamma"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.gamma > 1:
            raise ValueError("Invalid gamma")


def make_optimizer(model, config):
    groups = [{"params": model.actor.parameters()}]
    if config.algorithm == "shac":
        groups.append({"params": model.critic.parameters()})
    return torch.optim.Adam(groups, lr=config.learning_rate)


def update(env, model, optimizer, config):
    """APG or short-horizon actor-critic with bootstrapped multi-step targets.

    At timeouts and window boundaries SHAC differentiates through the critic
    input. True terminal states contribute no bootstrap. Each new episode
    starts at discount one and has no gradient path to the preceding action.
    """
    use_value = config.algorithm == "shac"
    optimizer.zero_grad(set_to_none=True)
    env.detach()
    obs = env.observe().float()
    discount = torch.ones(len(obs))
    objective = torch.zeros_like(discount)
    rewards, observations, boundaries, tails = [], [], [], []
    completed = successes = 0
    model.critic.requires_grad_(False)
    for step in range(config.horizon):
        result = env.step(model.to_action(model.actor(obs)))
        done = result.terminated | result.truncated
        reward = result.reward.float()
        rewards.append(reward.detach())
        objective = objective + discount * reward
        if use_value:
            observations.append(obs.detach())
            boundary = done | (step == config.horizon - 1)
            tail = torch.where(
                boundary & ~result.terminated,
                model.value(result.observation.float()),
                0.0,
            )
            objective = objective + discount * config.gamma * tail
            boundaries.append(boundary)
            tails.append(tail.detach())
        discount = torch.where(done, 1.0, discount * config.gamma)
        obs = result.observation.float()
        if done.any():
            completed += int(done.sum())
            successes += int(result.success.sum())
            env.reset(done.nonzero().flatten().numpy())
            obs = env.observe().float()
    env.detach()
    loss = -objective.mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.actor.parameters(), config.max_grad_norm, error_if_nonfinite=True
    )
    metrics = {
        "loss": loss.item(),
        "actor_grad_norm": norm.item(),
        "mean_step_reward": torch.stack(rewards).mean().item(),
        "completed_episodes": completed,
        "success_rate": successes / completed if completed else None,
    }
    if use_value:
        model.critic.requires_grad_(True)
        targets = []
        value = torch.zeros_like(discount)
        for reward, boundary, tail in reversed(
            list(zip(rewards, boundaries, tails, strict=True))
        ):
            value = reward + config.gamma * torch.where(boundary, tail, value)
            targets.append(value)
        prediction = model.value(torch.stack(observations))
        critic_loss = (prediction - torch.stack(targets[::-1])).square().mean()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.critic.parameters(), config.max_grad_norm, error_if_nonfinite=True
        )
        metrics["critic_loss"] = critic_loss.item()
    optimizer.step()
    return metrics
