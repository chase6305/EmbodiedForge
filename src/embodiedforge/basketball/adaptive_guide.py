"""Align guide-hand withdrawal with the final two-finger push."""

import numpy as np
import torch

from . import grip_history
from .adaptive import _D_LIMIT
from .adaptive_load import _margins, _solve, _World
from .hand_geometry import REGIONS, TIPS
from .launch import crossing, release_state

_DISTANCES = np.linspace(2.0, 3.2, 13)
_INITIAL = 241 - grip_history.START
_LITTLE = tuple(TIPS).index("little")
_TARGET = 0.165
_NEAR = 0.140
_EXIT = 0.065
_OTHER = 0.20


def settings():
    return {
        "distances_m": _DISTANCES.tolist(),
        "lead_tick": 241,
        "target_depth_mm": _TARGET,
        "near_depth_mm": _NEAR,
        "far_clearance_mm": _EXIT,
        "other_joint_scale": _OTHER,
    }


def _square(x):
    return x.square().sum() / x.shape[0]


def _above(x):
    return _square(x.relu())


class _Guide:
    """Fit three existing range coefficients. No changes to the collision shells."""

    def __init__(self, actor, sim):
        self.actor = actor
        self.target = actor.base.new_tensor([[x, 0.0] for x in _DISTANCES])
        self.world = _World(sim, actor, self.target)
        self.scale = actor.scale.clone()
        # The 17 upper-body channels are waist, left arm, right arm.
        self.scale[:3] *= _OTHER
        self.scale[10:] *= _OTHER
        self.limits = torch.from_numpy(sim.model.jnt_range[1:30])
        grid = torch.cartesian_prod(
            actor.base.new_tensor(np.linspace(actor.range_min, _D_LIMIT, 7)),
            actor.base.new_tensor([-actor.lateral_limit, actor.lateral_limit]),
        )
        self.d = grid[:, :1]
        self.envelope = actor.commands(actor.weights(self.d, grid[:, 1:]))[:, :, 12:]
        zero = actor.base.new_zeros(len(self.target), len(actor.base), len(self.scale))
        _, self.states, self.contacts, _, _ = self.world.rollout(zero)
        self.crossing, self.height = crossing(release_state(self.states))

    def _shift(self, d, weights):
        waves = torch.cat([torch.ones_like(d), d, d * d], dim=1) @ weights
        return (
            self.actor.pulses @ waves.reshape(len(d), self.actor.pulses.shape[1], -1)
        ) * self.scale

    def __call__(self, weights):
        delta = self._shift(self.world.d, weights)
        _, states, c, demand, speed = self.world.rollout(delta)
        xy, height = crossing(release_state(states))
        err = xy - self.target
        # The last point bearing guide load is usually the left little fingertip.
        # Keep the ball supported, then allow it to leave continuously with range.
        little = c.tips_m[:, :, 0, _LITTLE] * 1000
        pre = little[:, _INITIAL]
        post = little[:, _INITIAL + 1]
        near = (self.target[:, 0] <= 2.4).to(weights)
        far = (self.target[:, 0] >= 2.7).to(weights)
        loss = (
            _above((pre + _TARGET) / 0.032)
            + _above((post + _NEAR) * near / 0.032)
            + _above((_EXIT - post) * far / 0.032)
        )
        loss += 0.45 * _above((-0.62 - pre) / 0.12)
        left, right = c.region_n[:, :, :, :5].unbind(2)
        loss += 0.16 * _above(
            (left[:, :, REGIONS.index("little")] - 9.25) / 0.75
        ) + 0.1 * _above((right - 28.0) / 0.9)
        loss += 0.03 * _square((c.region_n - self.contacts.region_n) / 2.8)
        loss += 0.17 * _above((1.0 - left[:, :21].sum(-1)) / 0.65)
        loss += 0.05 * _above((11 - right[:, 12:38, :2]) / 1.6)
        loss += 0.1 * _above((demand - 0.9) / 0.015) + 0.1 * _above(
            (speed - 0.9) / 0.015
        )
        loss += 0.1 * _above((22.0 - c.foot_n) / 3)
        loss += _square((xy - self.crossing) / 0.0055)
        loss += 1.25 * _square(err / 0.0028)
        loss += 0.1 * _square((height - self.height) / 0.004) + 0.1 * _square(
            (states[:, -1, 78:81] - self.states[:, -1, 78:81]) / 0.012
        )
        edge = self.envelope + self._shift(self.d, weights)
        loss += _above((0.032 - _margins(edge, self.limits[12:])) / 0.004)
        loss += 0.32 * (
            0.2 * _square(delta / 0.035)
            + 0.5 * _square(delta.diff(dim=1) / 0.009)
            + 0.4 * _square(delta.diff(n=2, dim=1) / 0.004)
            + 0.4 * _square(weights / 0.145)
        )
        return loss, dict(
            predicted_worst_cm=err.detach().norm(dim=-1).max().item() * 100,
            max_lead_tip_gap_mm=pre.max().item(),
            min_far_exit_gap_mm=post[far.bool()].min().item(),
            max_change_rad=delta.abs().max().item(),
            peak_right_digit_n=right.max().item(),
            peak_left_little_n=left[:, :, REGIONS.index("little")].max().item(),
        )


def fit(policy, sim, updates):
    if not torch.any(policy.direction):
        raise ValueError("Fit adaptive aim before refining the guide hand")
    policy.requires_grad_(False)
    anchor = policy.direction.clone()
    guide = _Guide(policy, sim)
    weights = anchor.new_zeros((3, anchor.shape[1]), requires_grad=True)
    for saved, stats in _solve(guide, weights, updates):
        delta = saved.reshape(3, -1, len(guide.scale)) * (guide.scale / policy.scale)
        delta = delta.flatten(1)
        policy.direction[5].copy_(anchor[5] + delta[0] / 0.24)
        policy.direction[:2].copy_(anchor[:2] + delta[1:])
        yield {
            "stage": "drive-guide",
            "batch": len(_DISTANCES),
            "command_margin_rad": policy.command_margin(sim.model)["min_margin_rad"],
            **stats,
        }
