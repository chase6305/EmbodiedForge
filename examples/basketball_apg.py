"""One-step APG for a basketball release planner, with CPU inference export.

Input is hoop center minus release position in a gravity-aligned frame (metres).
Output is desired world velocity (m/s), never a robot actuator command.
For full G1 contact dynamics and joint control see docs/basketball.md and
examples/g1_basketball.py.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

G = 9.81
# Assumed dimensions for this example, not measurements from the clip.
RIM_RADIUS, BALL_RADIUS = 0.225, 0.12


class ReleasePlanner(nn.Module):
    def __init__(self):
        super().__init__()
        self.policy = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2)
        )

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        xy = delta[:, :2]
        distance = xy.norm(p=2, dim=1, keepdim=True).clamp_min(1e-6)
        dz = delta[:, 2:]
        raw = self.policy(torch.cat((distance - 2.6, (dz - 0.9) * 4), dim=1))
        speed = 3.5 + 2.5 * raw[:, :1].tanh()
        # Parameterize the vertical component by positive clearance at the apex.
        clearance = 0.15 + 0.7 * raw[:, 1:].sigmoid()
        vz = (2 * 9.81 * (dz + clearance)).sqrt()
        return torch.cat((speed * xy / distance, vz), dim=1)


def sample(count):
    d = 2 + 1.2 * torch.rand(count)
    angle = torch.deg2rad(124 * torch.rand(count) - 62)
    return torch.stack(
        (d * angle.cos(), d * angle.sin(), 0.7 + 0.4 * torch.rand(count)), 1
    )


def crossing(delta, velocity):
    """Descending crossing of the rim plane, ignoring air resistance and spin."""
    vz = velocity[:, 2]
    clearance = vz.square() / (2 * G) - delta[:, 2]
    t = vz / G + (2 * clearance.clamp_min(0) / G).sqrt()
    error = velocity[:, :2] * t[:, None] - delta[:, :2]
    return error, clearance


@torch.no_grad()
def evaluate(delta, velocity):
    error, clearance = crossing(delta, velocity)
    radial = error.norm(dim=1)
    # Check the full swept sphere near the hoop, not just the center crossing.
    # Sample a zero-thickness circular rim in time. No collision response.
    t = torch.linspace(0, 1.5, 1501)
    xy = velocity[:, None, :2] * t[None, :, None] - delta[:, None, :2]
    z = velocity[:, 2:] * t - 0.5 * G * t.square() - delta[:, 2:]
    separation = ((xy.norm(dim=2) - RIM_RADIUS).square() + z.square()).amin(dim=1)
    clear = (clearance > 0) & (radial < RIM_RADIUS) & (separation > BALL_RADIUS**2)
    return {
        "mean_radial_cm": 100 * radial.mean().item(),
        "p95_radial_cm": 100 * radial.quantile(0.95).item(),
        "clear_fraction": clear.float().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = ReleasePlanner()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    test = sample(1024)
    report = {"initial": evaluate(test, model(test))}
    for _ in range(600):
        delta = sample(128)
        error, clearance = crossing(delta, model(delta))
        loss = error.square().sum(1).mean() + (clearance - 0.55).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "release.pt"
    torch.jit.script(model.eval()).save(str(path))
    deployed = torch.jit.load(str(path))
    with torch.no_grad():
        v = deployed(test)
        torch.testing.assert_close(v, model(test))
        noise = torch.randn_like(v)
        for sigma in (0.0, 0.05, 0.10):
            report[f"velocity_sigma_{sigma}"] = evaluate(test, v + sigma * noise)
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "evaluation.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
