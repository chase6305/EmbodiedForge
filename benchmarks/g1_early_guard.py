"""Carry a pickup derivative through the next 50 ms of the two-hand lift.

The early spline ends at target 139. Reconstruct the delayed, quantized
encoder observation for the next policy on every rollout. Within one
encoder bin its output is constant. The state and contact derivatives
continue from the last early pose, including the velocity of the ball.
"""

from dataclasses import dataclass

import numpy as np
from g1_contact_loss import NormalEquations
from g1_lift_readout import encode
from g1_rise_loss import drive_demand

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT

WINDOW = slice(grip.LIFT.start, LIFT.stop)


@dataclass(frozen=True)
class Reading:
    prefix: np.ndarray
    noise: np.ndarray
    targets: np.ndarray

    def commands(self, weights, states, factor):
        """Use the same pre-delay instrument history as the deployed controller."""
        n = grip.LIFT.windows * grip.SAMPLES
        need = n - len(self.prefix)
        later = states[factor::factor, 7:36][:need, grip.JOINTS]
        if need < 0 or len(later) != need or self.noise.shape != (n, grip.CHANNELS):
            raise ValueError("Missing pickup poses for the second decision")
        readings = np.concatenate((self.prefix, later)) + self.noise
        angles = grip.means(readings, windows=grip.LIFT.windows)
        signals = encode(angles[None], weights)[0]
        result = self.targets.copy()
        result[:, 12:] += np.einsum(
            "i,ijk->jk", signals, weights["waves"][:, : len(result)]
        )
        return angles, result.repeat(factor, axis=0)


def extend(
    sim, tangent, weights, old, trace, dx, factor, loss, stats, contacts, *, shells=None
):
    """Constrain the housing after the last early target, through tick 164."""
    angles, commands = old.lift.commands(weights, trace.states, factor)
    segment = sim.forward(trace.states[-1], commands)
    if contacts is not None:
        # Keep both contact sets and the discrete sensor branch fixed for
        # directional differences, even when the pair mask needs Python ints.
        bins = np.rint(angles / grip.RESOLUTION_RAD).astype(np.int64)
        contacts.append(
            np.concatenate((trace.contacts.astype(object), segment.contacts, bins))
        )
    count = dx.shape[-1]
    c = tangent.measure(segment)
    du = np.zeros((*commands.shape, count))
    if count:
        state, readings = tangent.push(segment, du, initial=dx[-1])
        dg = readings.housing_m
    else:
        state = np.empty((*segment.states.shape, 0))
        dg = np.empty((*c.housing_m.shape, 0))
    demand, de = drive_demand(sim.model, segment.states, state, commands, du)
    extra = NormalEquations(count)
    for margin, width in (
        (0.00072, 2.4e-6),
        (0.00043, 6.0e-7),
        (0.00029, 1.75e-7),
        (0.00021, 6.8e-8),
    ):
        extra.add(margin - c.housing_m, width, -dg, positive=True)
    for level, width in ((0.955, 0.000116), (0.98, 0.000021), (0.993, 0.000006)):
        extra.cap(demand, level, width, de)
    loss.loss += extra.loss / factor
    loss.gradient += extra.gradient / factor
    loss.gram += extra.gram / factor
    if shells is not None:
        import g1_shell_loss

        stats["min_shell_mm"] = g1_shell_loss.add(
            loss, shells, sim.model, trace.states, dx, factor
        )
        stats["min_lift_shell_mm"] = g1_shell_loss.add(
            loss, shells, sim.model, segment.states, state, factor
        )
    stats.update(
        min_lift_guard_mm=float(1000 * c.housing_m.min()),
        peak_lift_demand=float(np.abs(demand).max()),
    )


def preserves_margin(baseline, stats):
    """Recover a positive clearance and keep the new requests below saturation."""
    for key in ("min_shell_mm", "min_lift_shell_mm"):
        if key in baseline and stats[key] < min(0.10, max(0.0, baseline[key])) - 1e-9:
            return False
    return stats["min_lift_guard_mm"] >= min(
        0.15, max(0.0, baseline["min_lift_guard_mm"])
    ) - 1e-9 and stats["peak_lift_demand"] < max(1.0, baseline["peak_lift_demand"])
