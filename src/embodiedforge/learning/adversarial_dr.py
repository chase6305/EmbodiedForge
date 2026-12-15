"""Projected adversarial domain randomization for differentiable rollouts."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import Tensor


@runtime_checkable
class DifferentiablePhysics(Protocol):
    """Bounds are unbatched. Bind supplied tensors without copying or detaching."""

    def physics_param_bounds(self) -> Mapping[str, tuple[Tensor, Tensor]]: ...

    def set_physics_params(self, params: Mapping[str, Tensor] | None) -> None:
        """Bind (worlds, *parameter_shape) tensors, or restore defaults with None."""
        ...


@dataclass(frozen=True)
class AdversarialDRCfg:
    """Set adv_frac to zero for uniform DR or reseed_every to zero to disable reseeding."""

    adv_frac: float = 0.5
    alpha: float = 0.05
    warmup_updates: int = 0
    interval: int = 2
    reseed_every: int = 4
    reseed_frac: float = 0.25
    eps: float = 1e-12
    stats_every: int = 1

    def __post_init__(self):
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        for name in ("adv_frac", "reseed_frac"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("warmup_updates", "interval", "reseed_every", "stats_every"):
            value = getattr(self, name)
            if type(value) is not int or value < int(name == "interval"):
                raise ValueError(f"Invalid {name}: {value}")
        if not math.isfinite(self.eps) or self.eps < 0:
            raise ValueError("eps must be finite and nonnegative")


class GradAdvDRController:
    """Own a persistent adversarial prefix and refresh uniform anchors per update.

    The callback must perform one rollout and backward, reporting skipped_update
    when the actor step is rejected. Never include physics in the actor optimizer.
    Pass a separate reseed_generator to keep uniform draws aligned across runs
    with different reseed schedules.
    """

    def __init__(
        self,
        env: DifferentiablePhysics,
        worlds: int,
        cfg: AdversarialDRCfg,
        *,
        generator: torch.Generator | None = None,
        reseed_generator: torch.Generator | None = None,
    ):
        if type(worlds) is not int or worlds < 1:
            raise ValueError("worlds must be a positive integer")
        self.env = env
        self.cfg = cfg
        self.generator = generator
        self.reseed_generator = reseed_generator
        self.worlds = worlds
        self.n_adv = int(worlds * cfg.adv_frac)
        if cfg.adv_frac and not self.n_adv:
            raise ValueError("adv_frac selects zero worlds")
        self.bounds = {}
        for key, (lo, hi) in env.physics_param_bounds().items():
            if (
                not lo.is_floating_point()
                or lo.dtype != hi.dtype
                or lo.device != hi.device
                or lo.shape != hi.shape
                or not lo.numel()
                or not torch.isfinite(hi - lo).all()
                or not (lo <= hi).all()
            ):
                raise ValueError(f"Invalid physics bounds for {key}")
            self.bounds[key] = (lo.detach().clone(), hi.detach().clone())
        if not self.bounds or len({lo.device for lo, _ in self.bounds.values()}) != 1:
            raise ValueError("Provide physics bounds on one device")
        self.batch: dict[str, Tensor] = {}
        self.updates = 0
        self.steps = 0

    def state_dict(self) -> dict:
        """Snapshot between updates. The caller owns simulator and global RNG state."""
        return {
            "version": 1,
            "worlds": self.worlds,
            "config": asdict(self.cfg),
            "updates": self.updates,
            "steps": self.steps,
            "bounds": {
                k: (lo.clone(), hi.clone()) for k, (lo, hi) in self.bounds.items()
            },
            "batch": {k: x.detach().clone() for k, x in self.batch.items()},
            "generator": self.generator.get_state()
            if self.generator is not None
            else None,
            "reseed_generator": self.reseed_generator.get_state()
            if self.reseed_generator is not None
            else None,
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping) -> None:
        """Restore into a controller with matching parameter order and sampling setup."""
        if (
            state["version"] != 1
            or state["worlds"] != self.worlds
            or state["config"] != asdict(self.cfg)
            or list(state["bounds"]) != list(self.bounds)
        ):
            raise ValueError(
                "Incompatible adversarial DR configuration or parameter order"
            )
        updates, steps = state["updates"], state["steps"]
        if type(updates) is not int or updates < 0 or type(steps) is not int:
            raise ValueError("Invalid update counters")
        opportunities = (
            len(range(self.cfg.warmup_updates, updates, self.cfg.interval))
            if self.n_adv
            else 0
        )
        if not 0 <= steps <= opportunities:
            raise ValueError("Invalid adversarial step count")

        saved = state["batch"]
        if (updates or saved) and saved.keys() != self.bounds.keys():
            raise ValueError("Incompatible physics batch keys")
        batch = {}
        for key, (lo, hi) in self.bounds.items():
            for value, bound in zip(state["bounds"][key], (lo, hi), strict=True):
                if value.dtype != bound.dtype or not torch.equal(
                    value.to(bound.device), bound
                ):
                    raise ValueError(f"Incompatible physics bounds for {key}")
            if saved:
                x = saved[key].detach().to(device=lo.device, copy=True)
                if (
                    x.shape != (self.worlds, *lo.shape)
                    or x.dtype != lo.dtype
                    or not ((x >= lo) & (x <= hi)).all()
                ):
                    raise ValueError(f"Invalid physics batch for {key}")
                batch[key] = x

        # Check RNG blobs on temporary generators before changing the live streams.
        streams = []
        for name in ("generator", "reseed_generator"):
            rng, blob = getattr(self, name), state[name]
            if (rng is None) != (blob is None):
                raise ValueError(f"Incompatible {name} setup")
            if rng is not None:
                blob = blob.cpu()
                torch.Generator(device=rng.device).set_state(blob)
                streams.append((rng, blob))

        self.env.set_physics_params(batch or None)
        for rng, blob in streams:
            rng.set_state(blob)
        self.batch = batch
        self.updates, self.steps = updates, steps

    def _sample(self, count, generator):
        result = {}
        for key, (lo, hi) in self.bounds.items():
            u = torch.rand(
                (count, *lo.shape),
                device=lo.device,
                dtype=lo.dtype,
                generator=generator,
            )
            result[key] = torch.lerp(lo, hi, u).clamp(lo, hi)
        return result

    @torch.no_grad()
    def _ascend(self, leaves: dict[str, Tensor]) -> dict[str, float]:
        cfg = self.cfg
        n = self.n_adv
        missing = [key for key, x in leaves.items() if x.grad is None]
        if missing:
            raise RuntimeError(f"Disconnected physics gradients: {missing}")
        counts = []
        metrics = {}
        for key, x in leaves.items():
            lo, hi = self.bounds[key]
            g = x.grad[:n]
            valid = torch.isfinite(g) & (g.abs() > cfg.eps) & (lo < hi)
            counts.append(valid.sum())
            direction = torch.where(valid, g.sign(), 0)
            phi = self.batch[key][:n]
            phi.copy_((phi + cfg.alpha * (hi - lo) * direction).clamp(lo, hi))
        active = int(torch.stack(counts).sum())
        metrics["adv_active_components"] = float(active)
        if not active:
            return metrics
        self.steps += 1
        count = math.ceil(n * cfg.reseed_frac)
        if count and cfg.reseed_every and self.steps % cfg.reseed_every == 0:
            # Preserve the original draw order for single-stream experiments.
            paired = self.reseed_generator is not None
            generator = self.reseed_generator if paired else self.generator
            fresh = self._sample(count if paired else self.worlds, generator)
            indices = torch.randperm(
                n, device=next(iter(fresh.values())).device, generator=generator
            )[:count]
            for key, values in self.batch.items():
                values[indices] = fresh[key] if paired else fresh[key][indices]
            metrics["adv_reseeded"] = float(count)
        return metrics

    def run_update(self, update: Callable[[], Mapping[str, float]]) -> dict[str, float]:
        """Call update once. Always unbind autograd leaves, including on errors."""
        cfg = self.cfg
        age = self.updates - cfg.warmup_updates
        n = self.n_adv if age >= 0 else 0
        attack = bool(n and age % cfg.interval == 0)
        fresh = self._sample(self.worlds, self.generator)
        if n and self.batch:
            for key, x in fresh.items():
                x[:n].copy_(self.batch[key][:n])
        self.batch = fresh
        params = (
            {k: x.clone().requires_grad_() for k, x in fresh.items()}
            if attack
            else fresh
        )
        try:
            self.env.set_physics_params(params)
            metrics = dict(update())
            if attack and not metrics.get("skipped_update", 0):
                metrics.update(self._ascend(params))
        finally:
            if attack:
                self.env.set_physics_params(self.batch)
        self.updates += 1
        metrics["adv_steps_taken"] = float(self.steps)
        if attack and cfg.stats_every and (age // cfg.interval) % cfg.stats_every == 0:
            metrics.update(self._statistics())
        return metrics

    def _statistics(self) -> dict[str, float]:
        # Transfer all summaries together to avoid per-parameter host syncs.
        rows = []
        corners = []
        for key, x in self.batch.items():
            cohort = x[: self.n_adv]
            values = cohort.flatten()
            if values.dtype != torch.float64:
                values = values.float()
            q = torch.quantile(values, values.new_tensor([0.25, 0.75]))
            # A fixed component is always on both limits. Exclude it from both
            # counts and the denominator, returning zeros for entirely fixed keys.
            lo, hi = self.bounds[key]
            movable = lo < hi
            total = (movable.sum() * self.n_adv).clamp_min(1)
            lower, upper = cohort == lo, cohort == hi
            corners.append((lower | upper).reshape(self.n_adv, -1).all(dim=1))
            endpoints = torch.stack(((lower & movable).sum(), (upper & movable).sum()))
            fractions = endpoints.to(values.dtype) / total
            rows.append(torch.cat((values.mean().reshape(1), q, fractions)))
        # Only a simultaneous endpoint hit on every axis is a box corner.
        corner_frac = torch.stack(corners).all(dim=0).float().mean()
        names = ("mean", "q25", "q75", "lower_frac", "upper_frac")
        keys = [f"adv/{key}/{name}" for key in self.batch for name in names]
        keys.append("adv_corner_frac")
        rows.append(corner_frac.reshape(1))
        return dict(zip(keys, torch.cat(rows).tolist(), strict=True))
