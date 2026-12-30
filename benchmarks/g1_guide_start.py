"""Initialize a release fit across the discontinuity at guide recontact.

When the old trajectory hits the guide twice, preserving its free-flight
crossing can preserve an unwanted impulse. Use the arm Jacobian just
before the second touch to propose a clearance step. Re-simulate it with
both hands collidable. This becomes the reference for the subsequent fit.
Only an improvement of the full physical objective may be accepted.
"""

import numpy as np
from g1_contact_loss import World
from g1_contact_trials import spec

# Three pulses centered 56, 70 and 84 ms into the launch, left arm only.
PULSES = slice(3, 6)
LEFT = slice(3, 10)
LATE = slice(36, 56)


def direction(gradients, shape, distance_mm):
    """A common minimum-norm opening along the median gap gradient."""
    if not np.isfinite(distance_mm) or distance_mm <= 0 or not gradients:
        raise ValueError("Expected positive clearance and a measured gap derivative")
    if shape[0] < 1 or shape[1] % 17 or shape[1] < 6 * 17:
        raise ValueError("Expected upper-body pulse amplitudes")
    jac = np.median(np.stack(gradients), axis=0)
    norm2 = np.sum(jac**2)
    if jac.shape != (3, 7) or not np.isfinite(norm2) or norm2 <= 1e-14:
        raise ArithmeticError("No usable guide-hand clearance gradient")
    arm = np.zeros(shape)
    arm[0].reshape(-1, 17)[PULSES, LEFT] = jac * (distance_mm * 0.001 / norm2)
    return arm


def propose(source, actor, probes, distance_mm):
    """Differentiate each approaching tip up to its first late contact."""
    pulses = actor.pulses.numpy()
    gradients = []
    for profile, batch in probes:
        if not np.all(batch.features[:, 0] == 1):
            raise ValueError("A common guide step needs the constant forecast channel")
        world = World(source, spec(profile), False, batch, pulses)
        for state, commands in zip(batch.states, batch.commands, strict=True):
            trace = world.sim.forward(state, commands)
            gap = world.tangent.measure(trace).tips_m[LATE, 0]
            # A state at impact is still determined by the preceding
            # steps. Later states may include a large impact derivative.
            touch = np.argwhere(gap <= 0)
            if len(touch):
                tick, finger = touch[0]
            else:
                tick, finger = np.unravel_index(gap.argmin(), gap.shape)
            if gap[tick, finger] > 0.004:
                continue
            _, tangent = world.tangent.push(trace, world.controls)
            dg = tangent.tips_m[LATE.start + tick, 0, finger]
            gradients.append(dg.reshape(-1, 17)[PULSES, LEFT].copy())
        del world
    return direction(gradients, tuple(actor.ball_response.arm.shape), distance_mm)


def reference_commands(commands, pulses, arm):
    """Apply only the common arm pulse and retain the unmodified follow-up."""
    if np.any(arm[1:]):
        raise ValueError("Expected a constant guide pulse")
    out = commands.copy()
    out[:, : len(pulses), 12:] += pulses @ arm[0].reshape(-1, 17)
    return out
