"""Train a two-finger push on the adaptive G1's rigid hands.

The policy still drives only the waist and arms during the throw. A signed
gap provides a gradient to unloaded fingertips. Once they touch the ball,
the implicit contact derivative redistributes normal force. Both passes fit
the same constant and range-linear pulse residual around one frozen throw.
"""

import numpy as np
import torch

from . import grip_history, relaxed_lift
from .adaptive import _D_LIMIT
from .adjoint import LaunchAdjoint, UnsupportedContact
from .contacts import ArmPoses, ContactMeasurements, SoleGaps
from .launch import backspin, crossing, launch, launch_with_acceleration, release_state
from .motion import CUP_END, reference
from .policy import prefix
from .scene import DT, SPEED, ArmDynamics

STEPS = (140, 148)
_DISTANCES = (2.0, 2.6, 3.2)
_TICKS = torch.arange(grip_history.START, CUP_END)
_PUSH = (_TICKS >= 231) & (_TICKS < 258)
_NEAR = (_TICKS >= 229) & (_TICKS <= 260)
_PROFILE = dict(
    kp_scale=1.033,
    kv_scale=0.970,
    mass_scale=1.012,
    armature_scale=0.981,
    damping=0.016,
)


def settings():
    return {
        "steps": STEPS,
        "distances_m": _DISTANCES,
        "push_ticks": [231, 258],
        "peak_target_n": 30.0,
        "profile": {"mass": 0.63, "friction": 0.76, **_PROFILE},
    }


def _square(x):
    return x.square().sum() / len(_DISTANCES)


def _above(x):
    return _square(x.relu())


def _spread(loads, margin=0.0):
    """Limit peak and slew while sharing load during the high-force push."""
    left, right = loads[:, :, 0, :5], loads[:, :, 1, :5]
    pair = right[:, _PUSH, :2]
    cost = 0.75 * _above((right - 30 - margin) / 4)
    cost += 0.6 * _above((left - 16 - margin) / 4)
    cost += 0.1 * _above((left[:, :, 3] - 9 - 0.8 * margin) / 2)
    cost += 0.025 * _square(right.diff(dim=1) / 5)
    cost += 0.2 * _above((9 - pair - margin) / 4)
    cost += 0.18 * _above(((pair[:, :, 0] - pair[:, :, 1]).abs() - 6 - margin) / 7)
    cost += 0.08 * _above((pair.amax(dim=2) - 0.65 * pair.sum(dim=2)) / 3)
    return cost


def _tips(contacts, balance):
    # In the compliant contact model the soft surface has a small negative
    # gap under load. Constrain the deepest deflection as well as the reach.
    depth = contacts.tips_m * 1000
    middle, index = depth[:, :, 1, 0], depth[:, :, 1, 1]
    target = 1.20 if balance else 1.15
    cost = _above((index[:, _PUSH] + target) / 0.85)
    cost += 0.9 * _above((middle[:, _PUSH] + 1.20) / 0.70)
    cost += 0.55 * _above((-middle[:, _NEAR] - 1.56) / 0.28)
    cost += 0.50 * _above((-index[:, _NEAR] - 1.57) / 0.35)
    cost += 0.17 * _above((-depth[:, :, 0, :4] - 1.4) / 0.2)
    return cost


def _hands(contacts, balance):
    left, right = contacts.hand_n.unbind(dim=2)
    cost = 0.11 * _above((left - 23) / 3)
    cost += 0.095 * _above((right - (58 if balance else 53)) / 4)
    # The guide leaves before the shooting hand. Keep both loaded until
    # their respective release windows, then penalize any late contact.
    cost += 0.22 * _above((1.2 - left[:, _TICKS <= 239]) / 0.5)
    cost += 0.16 * _above((2 - right[:, _TICKS <= 259]) / 0.7)
    cost += 0.06 * _above(left[:, _TICKS >= 245] / 1.6)
    cost += 0.10 * _above(right[:, _TICKS >= 267] / 1.7)
    cost += 0.006 * _square(contacts.hand_n.diff(dim=1) / 4)
    if balance:
        cost += 1.9 * _spread(contacts.region_n)
    return cost


def _margins(q, limits):
    return torch.minimum(q - limits[:, 0], limits[:, 1] - q)


def _change(actor, d, weights):
    pulses = weights[:1] + d * weights[1:]
    joint = pulses.reshape(len(d), actor.pulses.shape[1], -1)
    return (actor.pulses @ joint) * actor.scale


class _World:
    def __init__(self, sim, actor, targets):
        self.sim = sim
        model = sim.model
        self.initial, encoders = prefix(model, np.zeros((len(targets), 3)))
        obs = torch.cat((targets, encoders), dim=1)
        self.commands = actor(obs)
        self.d = actor.normalized_range(actor.corrected_aim(obs)[:, :1])
        self.contacts = ContactMeasurements(model, fingers=True)
        self.soles = SoleGaps(model)
        self.kp = torch.from_numpy(model.actuator_gainprm[:, 0])
        self.kv = -torch.from_numpy(model.actuator_biasprm[:, 2])
        self.limit = torch.from_numpy(model.actuator_forcerange[:, 1])

    def rollout(self, delta):
        u = self.commands + torch.nn.functional.pad(delta, (12, 0))
        states, qacc = launch_with_acceleration(self.sim, self.initial, u)
        contacts = self.contacts(states, qacc)
        effort = (u - states[:, :-1, 7:36]) * self.kp - states[:, :-1, 49:78] * self.kv
        rate = states[:, :, 49:78].abs() / torch.from_numpy(SPEED)
        return u, states, contacts, effort.abs() / self.limit, rate

    def stress(self, delta, target, apex):
        _, states, contact, demand, rate = self.rollout(delta)
        load = contact.foot_n
        gaps = self.soles(states).amin(-1)
        foot = 0.6 * _above((15 - load) / 6) + 0.07 * _above((load - 250) / 30)
        foot += 0.65 * _above((gaps + 0.00012) / 0.000075)
        cost = 2.1 * foot + 0.85 * _above((demand - 0.9) / 0.03)
        cost += 0.4 * _above((rate - 0.9) / 0.04)
        left, right = contact.hand_n.unbind(dim=2)
        cost += 0.2 * _above((2 - right[:, _TICKS <= 259]) / 0.7)
        cost += 0.2 * _above((1 - left[:, _TICKS <= 239]) / 0.75)
        cost += 0.18 * _above((right - 54) / 6) + 0.09 * _above((left - 23) / 3)
        cost += 0.76 * _spread(contact.region_n, 2.0)
        xy, height = crossing(release_state(states))
        cost += 0.5 * _above(((xy - target).norm(dim=1) - 0.042) / 0.043)
        cost += 0.5 * _square((height - apex) / 0.1)
        return cost


class _Objective:
    def __init__(self, actor, nominal):
        self.actor = actor
        self.targets = actor.base.new_tensor([[x, 0] for x in _DISTANCES])
        self.world = _World(nominal, actor, self.targets)
        self.ref = launch(nominal, self.world.initial, self.world.commands)
        self.crossing, self.apex = crossing(release_state(self.ref))
        self.spin = backspin(self.ref[:, -1], self.targets)
        self.arms = ArmPoses(nominal.model)
        self.limits = torch.from_numpy(nominal.model.jnt_range[1:30])
        grid = torch.cartesian_prod(
            actor.base.new_tensor(np.linspace(actor.range_min, _D_LIMIT, 7)),
            actor.base.new_tensor([-actor.lateral_limit, actor.lateral_limit]),
        )
        self.d = grid[:, :1]
        self.envelope = actor.commands(actor.weights(self.d, grid[:, 1:]))[:, :, 12:]
        self.extra = None

    def _tracking(self, states, balance):
        final = release_state(states)
        xy, apex = crossing(final)
        spin = backspin(final, self.targets)
        distance = (xy - self.crossing).norm(dim=1)
        flight = _square(distance / 0.043) + _square((apex - self.apex) / 0.032)
        flight += _square((spin - self.spin) / 4)
        delta = states - self.ref
        flight += 0.75 * _square(delta[:, -1, 36:39] / 0.024)
        flight += 0.35 * _square(delta[:, -1, 78:81] / 0.16)
        drift = 0.003 * _square(delta[:, :, 36:39] / 0.012)
        drift += 0.003 * _square(delta[:, :, 7:36] / 0.042)
        drift += 0.02 * _square(delta[:, -1, 49:78] / 1.3)
        return (0.9 if balance else 0.2) * flight + 0.35 * drift

    def __call__(self, weights):
        balance = self.extra is not None
        delta = _change(self.actor, self.world.d, weights)
        u, states, contact, demand, rate = self.world.rollout(delta)
        loss = self._tracking(states, balance)
        loss += _hands(contact, balance)
        loss += (1.1 if balance else 2) * _tips(contact, balance)
        loss += _above((demand - 0.88) / 0.032) + _above((rate - 0.875) / 0.04)
        loss += _above((0.05 - _margins(states[:, :, 7:36], self.limits)) / 0.012)
        loss += _above((0.017 - _margins(u, self.limits)) / 0.028)
        # A change calibrated at the centre also affects extreme aim corrections.
        edge = self.envelope + _change(self.actor, self.d, weights)
        loss += _above((0.042 - _margins(edge, self.limits[12:])) / 0.015)
        loss += _above((0.009 - contact.housing_m) / 0.002)
        loss += 0.18 * _above((0.009 - self.arms.clearance(states)) / 0.002)
        feet = contact.foot_n
        gaps = self.world.soles(states).amin(-1)
        if balance:
            foot = 0.38 * _above((21 - feet) / 5) + 0.04 * _above((feet - 240) / 25)
            loss += 2.1 * (foot + 0.19 * _above((gaps + 0.0001) / 0.00005))
            other = _change(self.actor, self.extra.d, weights)
            loss += self.extra.stress(other, self.targets, self.apex)
        else:
            loss += 0.16 * _above((12 - feet) / 5) + 0.03 * _above((feet - 240) / 25)
            loss += 0.02 * _above((gaps + 0.00004) / 0.00005)
        smooth = 0.3 * _square(delta / 0.22) + 0.9 * _square(delta.diff(dim=1) / 0.05)
        smooth += _square(delta.diff(n=2, dim=1) / 0.023) + 0.2 * _square(
            weights / 0.75
        )
        loss += (0.13 if balance else 0.18) * smooth
        digits = contact.region_n[:, :, 1, :5]
        shared = (digits[:, _PUSH, :2] >= 0.1).all(dim=2).sum(dim=1)
        return loss, {
            "peak_right_digit_n": digits.max().item(),
            "min_pair_ms": 1000 * DT * shared.min().item(),
            "min_foot_n": feet.min().item(),
            "peak_change_rad": delta.abs().max().item(),
            "peak_demand_fraction": demand.max().item(),
        }


def _solve(objective, weights, count):
    """Keep the best feasible iterate and expose actual log boundaries."""
    opt = torch.optim.LBFGS(
        [weights],
        lr=0.93,
        max_iter=1,
        history_size=60,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-12,
    )
    best = cache = None
    calls = rejected = 0

    def closure():
        nonlocal best, cache, calls, rejected
        opt.zero_grad(set_to_none=True)
        if cache is not None and torch.equal(cache[0], weights.detach()):
            weights.grad = cache[1].clone()
            return cache[2]
        calls += 1
        try:
            loss, metrics = objective(weights)
        except UnsupportedContact:
            # Reject this trial within the line search. A failed initial
            # trajectory has no admissible reference, so propagate that error.
            if best is None:
                raise
            rejected += 1
            penalty = best[0] + 1000 + 100 * (weights - best[1]).square().sum()
            penalty.backward()
            return penalty.detach()
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(weights.grad).all():
            raise ArithmeticError("Nonfinite finger objective or gradient")
        cache = weights.detach().clone(), weights.grad.clone(), loss.detach()
        if best is None or loss.item() < best[0]:
            best = loss.item(), cache[0], metrics
        return loss.detach()

    initial = closure().item()
    for step in range(1, count + 1):
        previous = weights.detach().clone()
        opt.step(closure)
        converged = (weights.detach() - previous).abs().max().item() < 1e-8
        if converged or step in (1, 4, 12, count) or step % 25 == 0:
            yield (
                best[1],
                {
                    "updates": step,
                    "initial_loss": initial,
                    "loss": best[0],
                    "closure_calls": calls,
                    "rejected": rejected,
                    "converged": converged,
                    **best[2],
                },
            )
        if converged:
            break
    with torch.no_grad():
        weights.copy_(best[1])


def fit(policy, sim, source, physics, updates=STEPS):
    """First reach the index finger, then fit two load profiles together."""
    policy.requires_grad_(False)
    anchor = policy.direction.clone()
    objective = _Objective(policy, sim)
    weights = anchor.new_zeros((2, anchor.shape[1]), requires_grad=True)
    for phase, count in zip(("adaptive-reach", "adaptive-load"), updates, strict=True):
        if phase == "adaptive-load":
            other = LaunchAdjoint.build(
                source,
                form="adaptive",
                physics=physics,
                threads=sim.threads,
                mass=0.63,
                friction=0.76,
                dynamics=ArmDynamics(**_PROFILE),
            )
            # Both worlds start from the unmodified policy. The second pass
            # continues with the absolute residual of the first.
            policy.direction.copy_(anchor)
            objective.extra = _World(other, policy, objective.targets)
        for saved, stats in _solve(objective, weights, count):
            # PulsePolicy.weights uses a 0.24-scaled constant in column 5.
            policy.direction[5].copy_(anchor[5] + saved[0] / 0.24)
            policy.direction[0].copy_(anchor[0] + saved[1])
            yield {
                "stage": phase,
                "batch": len(_DISTANCES) * (1 + int(objective.extra is not None)),
                "command_margin_rad": policy.command_margin(sim.model)[
                    "min_margin_rad"
                ],
                **stats,
            }


# Cover opposing servo responses with both heavy and light basketballs.
# Each tuple holds friction, mass, kp, kv, arm mass, armature and damping.
_RELEASE_PROFILES = (
    (0.768, 0.629, 1.031, 0.971, 1.010, 0.977, 0.012),
    (1.075, 0.581, 0.972, 1.029, 0.990, 1.019, 0.015),
    (0.815, 0.619, 0.970, 1.029, 1.011, 1.019, 0.013),
    (0.992, 0.588, 1.030, 0.973, 0.989, 0.981, 0.013),
)


def release_settings():
    return {
        "additional_profiles": _RELEASE_PROFILES,
        "distances_m": _DISTANCES,
        "push_ticks": [232, 258],
        "peak_target_n": 23.6,
        "extra_profile_margin_n": 2.4,
    }


def _release_pressure(contact, nominal):
    """Distribute load across both fingers, limiting force slew and soft overlap."""
    left, right = contact.region_n[:, :, :, :5].unbind(dim=2)
    tips = contact.tips_m * 1000
    margin = 0 if nominal else 2.4
    push = (_TICKS >= 232) & (_TICKS < 258)
    pair = right[:, push, :2]
    loss = _above((right - 23.6 - margin) / 3) + 0.8 * _above(
        (left - 15 - 0.4 * margin) / 3.5
    )
    loss += 0.18 * _above((left[:, :, 3] - 8 - 0.5 * margin) / 2.3)
    loss += 0.16 * _above(
        ((pair[:, :, 0] - pair[:, :, 1]).abs() - 4 - margin) / 5
    ) + 0.15 * _above((10 - pair - margin) / 4)
    loss += 0.09 * _square(right.diff(dim=1) / 5) + 0.045 * _square(
        left.diff(dim=1) / 4
    )
    loss += 0.06 * _above((right.sum(2) - 50 - margin) / 5)
    loss += 0.1 * _above((left.sum(2) - 21 - margin) / 4)
    loss += 0.3 * _above((1 - left[:, :20].sum(2)) / 0.6) + 0.45 * _above(
        (2 - right[:, :40].sum(2)) / 0.6
    )
    loss += 0.25 * _square(left[:, 25:] / 2.5) + 0.25 * _square(right[:, 47:] / 2.5)
    loss += 0.5 * _above(
        (-tips[:, :, 1, :4] - 1.46 - margin * 0.02) / 0.15
    ) + 0.36 * _above((-tips[:, :, 0, :4] - 1.37) / 0.15)
    loss += 0.55 * _above((tips[:, push, 1, :2] + 1) / 0.45)
    return loss


class _Release(_Objective):
    _pressure = staticmethod(_release_pressure)

    def __init__(self, actor, sim, source, physics):
        super().__init__(actor, sim)
        self.worlds = [(self.world, self.ref, self.crossing, self.apex, self.spin)]
        for mu, mass, kp, kv, scale, armature, drag in _RELEASE_PROFILES:
            other = LaunchAdjoint.build(
                source,
                form="adaptive",
                physics=physics,
                threads=sim.threads,
                friction=mu,
                mass=mass,
                dynamics=ArmDynamics(
                    kp_scale=kp,
                    kv_scale=kv,
                    mass_scale=scale,
                    armature_scale=armature,
                    damping=drag,
                ),
            )
            world = _World(other, actor, self.targets)
            ref = launch(other, world.initial, world.commands)
            final = release_state(ref)
            xy, height = crossing(final)
            self.worlds.append((world, ref, xy, height, backspin(final, self.targets)))

    def _flight(self, states, ref, xy0, height0, spin0, nominal):
        final = release_state(states)
        xy, height = crossing(final)
        spin = backspin(final, self.targets)
        loss = _square((xy - xy0) / (0.007 if nominal else 0.022))
        loss += 0.22 * _square((xy - self.targets) / (0.010 if nominal else 0.022))
        loss += 0.28 * _square((height - height0) / 0.018) + 0.54 * _square(
            (spin - spin0) / 1.6
        )
        loss += 0.36 * _square((states[:, -1, 78:81] - ref[:, -1, 78:81]) / 0.095)
        loss += 0.25 * _square((states[:, -1, 36:39] - ref[:, -1, 36:39]) / 0.012)
        loss += _above((0.11 - height + 3.05) / 0.025)
        return loss

    def _balance(self, world, u, states, ref, c, effort, speed, nominal):
        loss = _above((effort - (0.87 if nominal else 0.93)) / 0.025)
        loss += _above((speed - (0.87 if nominal else 0.905)) / 0.025)
        loss += 0.7 * _above((0.008 - c.housing_m) / 0.002)
        loss += 0.24 * _above((0.0085 - self.arms.clearance(states)) / 0.002)
        loss += _above((0.068 - _margins(states[:, :, 7:36], self.limits)) / 0.015)
        loss += _above((0.022 - _margins(u, self.limits)) / 0.018)
        feet = c.foot_n
        loss += 1.35 * (
            0.5 * _above(((24 if nominal else 21) - feet) / 4.5)
            + 0.04 * _above((feet - 235) / 30)
        )
        loss += 0.33 * _above((world.soles(states).amin(-1) + 0.0001) / 0.000055)
        loss += 0.01 * _square((states[:, :, 7:36] - ref[:, :, 7:36]) / 0.018)
        return loss, feet.min().item()

    def __call__(self, weights):
        loss = 0.0
        peaks, support, depths, demands = [], [], [], []
        for world, ref, xy, height, spin in self.worlds:
            nominal = world is self.world
            delta = _change(self.actor, world.d, weights)
            u, states, c, effort, speed = world.rollout(delta)
            cost = self._flight(states, ref, xy, height, spin, nominal)
            cost = cost + self._pressure(c, nominal)
            balance, minimum_load = self._balance(
                world, u, states, ref, c, effort, speed, nominal
            )
            loss = loss + (cost + balance) * (1.0 if nominal else 0.6)
            peaks.append(c.region_n[:, :, 1, :5].max().item())
            support.append(minimum_load)
            depths.append(-1000 * c.tips_m.min().item())
            demands.append(effort.max().item())

        edge = self.envelope + _change(self.actor, self.d, weights)
        delta = _change(self.actor, self.world.d, weights)
        loss += _above((0.041 - _margins(edge, self.limits[12:])) / 0.007)
        loss += 0.4 * (
            0.3 * _square(delta / 0.08)
            + 0.9 * _square(delta.diff(dim=1) / 0.022)
            + 0.5 * _square(delta.diff(n=2, dim=1) / 0.008)
            + 0.4 * _square(weights / 0.4)
        )
        return loss, dict(
            nominal_peak_n=peaks[0],
            peak_right_digit_n=max(peaks),
            min_foot_n=min(support),
            max_tip_depth_mm=max(depths),
            peak_demand_fraction=max(demands),
        )


class _Wrist(_Release):
    """Reduce right wrist demand while tracking the fitted ball trajectory."""

    joints = slice(27, 29)
    nominal = 0.84
    profile_margin = 0.038
    width = 0.018
    tracking_m = 0.0014

    def _flight(self, states, ref, xy0, height0, spin0, nominal):
        loss = super()._flight(states, ref, xy0, height0, spin0, nominal)
        xy, height = crossing(states[:, -1])
        # Keep sensitivity to drive changes. Aiming each training profile at
        # zero here would change the map used by the existing encoder policy.
        tol = self.tracking_m * (1 if nominal else 2.5)
        loss += _square((xy - xy0) / tol)
        loss += _square((height - height0) / 0.004)
        loss += 0.05 * _square((states[:, -1, 78:81] - ref[:, -1, 78:81]) / 0.006)
        loss += 0.08 * _square((states[:, -1, 36:39] - ref[:, -1, 36:39]) / 0.0018)
        return loss

    def _balance(self, world, u, states, ref, c, effort, speed, nominal):
        loss, minimum_load = super()._balance(
            world, u, states, ref, c, effort, speed, nominal
        )
        # Penalize requested PD effort before the simulated actuator clamps it.
        cap = self.nominal if nominal else self.nominal + self.profile_margin
        loss += _above((effort[:, :, self.joints] - cap) / self.width)
        loss += 0.1 * _square((states[:, :, 7:36] - ref[:, :, 7:36]) / 0.012)
        return loss, minimum_load


class _ArmEffort(_Wrist):
    """Track both arms and the delayed ground reaction after the pulse ends."""

    joints = slice(15, 29)
    nominal = 0.793
    profile_margin = 0.029
    width = 0.0105
    tracking_m = 0.0028
    follow_steps = 20
    load_weight = 1.70

    def __init__(self, actor, sim, source, physics):
        super().__init__(actor, sim, source, physics)
        controls = reference(sim.model)[1][CUP_END : CUP_END + self.follow_steps]
        self.tail = (
            torch.from_numpy(controls).expand(len(self.targets), -1, -1).contiguous()
        )

    def _balance(self, world, u, states, ref, c, effort, speed, nominal):
        loss, minimum_load = super()._balance(
            world, u, states, ref, c, effort, speed, nominal
        )
        # The controls revert to the fixed reference at CUP_END. The reaction
        # to arm braking can still lift a sole several steps into that segment.
        end, acc = launch_with_acceleration(world.sim, states[:, -1], self.tail)
        feet = world.contacts(end, acc).foot_n
        soles = world.soles(end).amin(-1)
        loss += self.load_weight * (
            _above((30 - feet) / 5) + 0.45 * _above((soles + 0.00015) / 0.00005)
        )
        loss += (
            self.load_weight
            * 0.2
            * _above((world.soles(states[:, -23:]).amin(-1) + 0.00011) / 0.00006)
        )
        loss += 0.22 * _square((states[:, -1, 43:49] - ref[:, -1, 43:49]) / 0.045)
        loss += 0.08 * _square((states[:, -1, 49:78] - ref[:, -1, 49:78]) / 0.18)
        return loss, min(minimum_load, feet.min().item())


class _RelaxedArms(_ArmEffort):
    """Reacquire the target after replacing the pickup and rubber compliance.

    The inherited balance term differentiates both arms and the post-launch
    foot reaction. The original aim is only a weak prior on the new court.
    """

    nominal = 0.802
    profile_margin = 0.038
    width = 0.013
    load_weight = 2.0
    tracking_m = 0.015

    def _flight(self, states, ref, xy0, height0, spin0, nominal):
        final = release_state(states)
        xy, height = crossing(final)
        spin = backspin(final, self.targets)
        loss = _square((xy - self.targets) / (self.tracking_m if nominal else 0.035))
        loss += 0.054 * _square((xy - xy0) / (0.037 if nominal else 0.06))
        loss += 0.20 * _square((height - height0) / 0.026)
        loss += 0.48 * _square((spin - spin0) / 1.8)
        loss += 0.26 * _square((final[:, 78:81] - ref[:, -1, 78:81]) / 0.137)
        loss += 0.18 * _square((final[:, 36:39] - ref[:, -1, 36:39]) / 0.015)
        return loss + _above((3.168 - height) / 0.025)

    @staticmethod
    def _pressure(contact, nominal):
        left, right = contact.region_n[:, :, :, :5].unbind(2)
        tips = contact.tips_m * 1000
        margin = 0.0 if nominal else 3.0
        push = (_TICKS >= 232) & (_TICKS < 258)
        pair = right[:, push, :2]
        loss = 1.18 * _above((right - 22 - margin) / 2.1)
        loss += 0.65 * _above((left - 14.5 - margin * 0.6) / 2.7)
        loss += 0.15 * _above((left[:, :, 3] - 8 - margin * 0.6) / 2.4)
        loss += 0.17 * _above(
            ((pair[:, :, 0] - pair[:, :, 1]).abs() - 4 - margin) / 4.5
        )
        loss += 0.21 * _above((10 - pair - margin) / 4)
        loss += 0.085 * _square(right.diff(dim=1) / 4.2)
        loss += 0.043 * _square(left.diff(dim=1) / 3.5)
        loss += 0.22 * _above((right.sum(2) - 46 - margin) / 4.5)
        loss += 0.14 * _above((left.sum(2) - 19 - margin) / 3.5)
        loss += 0.36 * _above((1.5 - left[:, :20].sum(2)) / 0.61)
        loss += 0.47 * _above((3 - right[:, :40].sum(2)) / 0.65)
        loss += 0.29 * _square(left[:, 25:] / 2.5)
        loss += 0.24 * _square(right[:, 47:] / 2.5)
        loss += 0.55 * _above((-tips[:, :, 1, :4] - 0.955 - margin * 0.02) / 0.085)
        loss += 0.43 * _above((-tips[:, :, 0, :4] - 0.85) / 0.091)
        return loss + 0.67 * _above((tips[:, push, 1, :2] + 0.614) / 0.23)


def wrist_settings(*, arms=False, relaxed=False):
    config = _ArmEffort if arms else _Wrist
    if arms and relaxed:
        config = _RelaxedArms
    settings = {
        **release_settings(),
        "nominal_effort_fraction": config.nominal,
        "profile_effort_fraction": config.nominal + config.profile_margin,
        "effort_penalty_width": config.width,
        "nominal_tracking_m": config.tracking_m,
    }
    if arms:
        settings.update(
            support_until=CUP_END + config.follow_steps,
            load_weight=config.load_weight,
        )
        if relaxed:
            settings.update(
                peak_target_n=22.0,
                extra_profile_margin_n=3.0,
                right_tip_overlap_mm=0.955,
                left_tip_overlap_mm=0.85,
                relaxed_lift=True,
            )
    return settings


def refine_release(policy, sim, source, physics, updates, *, stage="drive-release"):
    """Refine a fitted shot without touching the hand model or leg response."""
    if not torch.any(policy.direction):
        raise ValueError("Fit adaptive aim before refining the release")
    policy.requires_grad_(False)
    anchor = policy.direction.clone()
    factory = {
        "drive-release": _Release,
        "drive-wrist": _Wrist,
        "drive-arm-effort": _RelaxedArms
        if relaxed_lift.enabled(sim.model)
        else _ArmEffort,
    }
    objective = factory[stage](policy, sim, source, physics)
    weights = anchor.new_zeros((2, anchor.shape[1]), requires_grad=True)
    for saved, stats in _solve(objective, weights, updates):
        policy.direction[5].copy_(anchor[5] + saved[0] / 0.24)
        policy.direction[0].copy_(anchor[0] + saved[1])
        yield {
            "stage": stage,
            "batch": len(objective.worlds) * len(_DISTANCES),
            "command_margin_rad": policy.command_margin(sim.model)["min_margin_rad"],
            **stats,
        }
