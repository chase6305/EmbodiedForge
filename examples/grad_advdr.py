"""Compare equal-budget differentiable control of a cart or planar arm on CPU."""

from __future__ import annotations

import argparse
import json

import torch

from embodiedforge.learning.adversarial_dr import AdversarialDRCfg, GradAdvDRController


class PhysicsBatch:
    def corner_params(self, available):
        bounds = self.physics_param_bounds()
        if available < 2 ** len(bounds):
            raise ValueError("Corner coverage requires eight non-adversarial worlds")
        grid = torch.cartesian_prod(*(torch.stack(pair) for pair in bounds.values()))
        return dict(zip(bounds, grid.T, strict=True))

    def set_physics_params(self, params):
        self.params = (
            params
            if params is not None
            else {
                k: (lo + hi) / 2 for k, (lo, hi) in self.physics_param_bounds().items()
            }
        )


class Cart(PhysicsBatch):
    """Track unit speed from rest with bounded motor force and viscous drag."""

    output_size = 1

    def __init__(self, observation="error"):
        self.input_size = {"error": 1, "delta": 2, "history": 3}[observation]
        self.set_physics_params(None)

    def physics_param_bounds(self):
        return {
            "mass": (torch.tensor(0.5), torch.tensor(1.8)),
            "drag": (torch.tensor(0.1), torch.tensor(1.0)),
            "gain": (torch.tensor(0.65), torch.tensor(1.35)),
        }

    def losses(self, policy, worlds, horizon):
        p = self.params
        velocity = p["mass"].new_zeros(worlds)
        delta = action = velocity
        total = 0
        for _ in range(horizon):
            error = 1 - velocity
            obs = error[:, None]
            if self.input_size == 2:
                obs = torch.stack((error, delta), dim=-1)
            elif self.input_size == 3:
                obs = torch.stack((error, delta, action / 4), dim=-1)
            action = 4 * policy(obs).squeeze(-1).tanh()
            acceleration = (p["gain"] * action - p["drag"] * velocity) / p["mass"]
            delta = 0.1 * acceleration
            velocity = velocity + delta
            total = total + (1 - velocity).square() + 0.002 * action.square()
        return total / horizon


class PlanarArm(PhysicsBatch):
    """Two horizontal 0.5 m, 1 kg uniform links with a point payload at the tip."""

    output_size = 2

    def __init__(self, observation):
        self.input_size = {"error": 4, "delta": 6, "history": 8}[observation]
        self.set_physics_params(None)

    def physics_param_bounds(self):
        return {
            "payload": (torch.tensor(0.0), torch.tensor(0.8)),
            "damping": (torch.tensor(0.1), torch.tensor(0.8)),
            "gain": (torch.tensor(0.7), torch.tensor(1.3)),
        }

    def acceleration(self, q, v, command):
        # M(q) qdd = torque - viscous drag - Coriolis/centrifugal terms.
        p = self.params
        m = p["payload"]
        elbow = q[:, 1]
        shoulder_rate, elbow_rate = v.unbind(-1)
        coupling = 0.25 * (0.5 + m)
        cross = coupling * elbow.cos()
        h = coupling * elbow.sin()
        distal = 0.25 * (1 / 3 + m)
        # Reflected rotor inertia contributes to the diagonal only.
        a = 0.25 * (4 / 3 + m) + distal + 2 * cross + 0.04
        b = distal + cross
        d = distal + 0.04
        r1 = (
            4 * p["gain"] * command[:, 0]
            - p["damping"] * shoulder_rate
            + h * elbow_rate * (2 * shoulder_rate + elbow_rate)
        )
        r2 = (
            2 * p["gain"] * command[:, 1]
            - p["damping"] * elbow_rate
            - h * shoulder_rate.square()
        )
        return (
            torch.stack((d * r1 - b * r2, a * r2 - b * r1), dim=-1)
            / (a * d - b.square())[:, None]
        )

    def losses(self, policy, worlds, horizon):
        q = self.params["payload"].new_zeros(worlds, 2)
        target = q.new_tensor([0.6, -0.9])
        v = delta = command = q
        total = 0
        for _ in range(horizon):
            features = [target - q, v / 4]
            if self.input_size >= 6:
                features.append(delta)
            if self.input_size == 8:
                features.append(command)
            command = policy(torch.cat(features, dim=-1)).tanh()
            delta = 0.04 * self.acceleration(q, v, command)
            v = v + delta
            q = q + 0.04 * v
            total = total + (
                (target - q).square() + 0.01 * v.square() + 0.002 * command.square()
            ).mean(-1)
        return total / horizon


@torch.no_grad()
def evaluate(env, policy, horizon):
    env.set_physics_params(None)
    nominal = env.losses(policy, 1, horizon).item()
    bounds = env.physics_param_bounds()
    grid = torch.cartesian_prod(
        *(torch.linspace(lo, hi, 5) for lo, hi in bounds.values())
    )
    env.set_physics_params(dict(zip(bounds, grid.T, strict=True)))
    losses = env.losses(policy, len(grid), horizon)

    # Midpoints of eight bins per axis exclude the training corners and original grid.
    fractions = (torch.arange(8) + 0.5) / 8
    interior = torch.cartesian_prod(
        *(torch.lerp(lo, hi, fractions) for lo, hi in bounds.values())
    )
    env.set_physics_params(dict(zip(bounds, interior.T, strict=True)))
    interior_losses = env.losses(policy, len(interior), horizon)
    return {
        "interior_mean_loss": interior_losses.mean().item(),
        "interior_max_loss": interior_losses.max().item(),
        "worst_params": dict(zip(bounds, grid[losses.argmax()].tolist(), strict=True)),
        "nominal_loss": nominal,
        "grid_mean_loss": losses.mean().item(),
        "grid_max_loss": losses.max().item(),
    }


def aggregate_loss(losses, *, rms):
    """Reduce nonnegative per-world costs while keeping every world in backward."""
    if rms:
        return torch.linalg.vector_norm(losses) / losses.numel() ** 0.5
    return losses.mean()


def train(mode, args):
    torch.manual_seed(args.seed)
    env = (PlanarArm if args.task == "arm" else Cart)(args.observation)
    policy = torch.nn.Sequential(
        torch.nn.Linear(env.input_size, 16),
        torch.nn.Tanh(),
        torch.nn.Linear(16, env.output_size),
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.015)
    controller = None
    if mode != "nominal":
        cfg = AdversarialDRCfg(
            adv_frac=args.adv_frac if mode == "adv" else 0,
            alpha=args.alpha,
            warmup_updates=args.updates // 5,
            interval=args.interval,
            stats_every=0,
        )
        controller = GradAdvDRController(
            env, args.worlds, cfg, generator=torch.Generator().manual_seed(args.seed)
        )

    corners = None
    if controller and args.corners:
        corners = env.corner_params(args.worlds - controller.n_adv)

    def update():
        optimizer.zero_grad(set_to_none=True)
        if corners is not None:
            # Replace only the uniform suffix. Preserve the adversarial gradient path.
            env.set_physics_params(
                {
                    key: torch.cat((env.params[key][: -len(column)], column))
                    for key, column in corners.items()
                }
            )
        losses = env.losses(policy, args.worlds, args.horizon)
        loss = aggregate_loss(losses, rms=args.rms)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            policy.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        return {"loss": loss.item()}

    for _ in range(args.updates):
        metrics = controller.run_update(update) if controller else update()
    return {
        **evaluate(env, policy, args.horizon),
        "adv_steps": int(metrics.get("adv_steps_taken", 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("cart", "arm"), default="cart")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--adv-frac", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--interval", type=int, default=2)
    parser.add_argument(
        "--rms",
        action="store_true",
        help="Use root mean square loss across worlds for every method.",
    )
    parser.add_argument(
        "--corners",
        action="store_true",
        help="Reserve eight uniform slots for the parameter corners in both randomized methods.",
    )
    parser.add_argument(
        "--observation",
        choices=("error", "delta", "history"),
        default="error",
        help="Use base feedback, add previous velocity change, or also add previous normalized action.",
    )
    args = parser.parse_args()
    if min(args.worlds, args.updates, args.horizon) < 1:
        parser.error("worlds, updates and horizon must be positive")
    torch.set_num_threads(1)
    print(
        json.dumps(
            {
                "config": vars(args),
                **{mode: train(mode, args) for mode in ("nominal", "uniform", "adv")},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
