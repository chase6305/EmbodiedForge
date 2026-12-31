"""Contact derivatives for the adaptive G1 return to stance.

Differentiate 584 native steps after the throw, including the first
20 ticks of the constant target hold. The full 2.7 s hold is checked
by a second simulator and is outside the optimization horizon.
"""

from functools import lru_cache

import numpy as np
from g1_contact_loss import NormalEquations
from scipy.interpolate import BSpline

from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.arm_return import LENGTH, START, ArmReturn
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.recovery_training import _smooth

END = 970
TICKS = np.arange(START, END + 1)


@lru_cache(maxsize=1)
def basis():
    """Symmetric leg splines and three waist axes, clamped flat at both ends."""
    columns = []
    for axis, step, end, scale in [
        ((0, 6), 58, 870, 0.017),
        ((3, 9), 65, 875, 0.012),
        ((4, 10), 49, 882, 0.009),
        ((14,), 63, 883, 0.025),
        ((1, 7), 65, 870, 0.009),
        ((5, 11), 61, 882, 0.0075),
        ((13,), 77, 877, 0.012),
        ((12,), 68, 875, 0.014),
        ((2, 8), 71, 875, 0.009),
    ]:
        knots = [START] * 4 + list(range(START + step, end - 20, step)) + [end] * 4
        spl = BSpline(knots, np.eye(len(knots) - 4), 3)(np.minimum(TICKS[:-1], end))[
            :, 2:-2
        ]
        raw = np.zeros((len(TICKS) - 1, 29, spl.shape[1]))
        raw[:, axis] = spl[:, None] * scale
        columns.append(raw)
    b = np.concatenate(columns, axis=-1)
    b.flags.writeable = False
    return b


def initial(base):
    """Fold the two elbows in sequence, then settle with both arms down."""
    tick = np.arange(START, STEPS)
    u = base[START:STEPS].copy()
    for begin, end, j, sgn, fold in [
        (START, 742, 15, 1, 0.60),
        (START + 58, 839, 22, -1, 0.92),
    ]:
        a = u[:, j : j + 7]
        target = np.array([-0.04, sgn * 0.16, 0.0, 1.05, 0.0, 0.0, 0.0])
        lead = np.full(7, begin)
        stop = np.full(7, end)
        stop[3] += 26
        if sgn < 0:
            lead[[4, 6]] -= [46, 40]
            stop[[4, 6]] -= [86, 105]
        a += _smooth(tick[:, None], lead, stop) * (target - a)
        mid = begin + (end - begin) // 2
        v = fold * (_smooth(tick, begin, mid) - _smooth(tick, mid, end + 35))
        a[:, 3] -= 0.92 * v
        a[:, 0] += 0.69 * v
        a[:, 1] += sgn * 0.08 * v
        a[:, 2] += sgn * 0.015 * v
        if sgn < 0:
            a[:, 1] += 0.115 * v
    settle = _smooth(tick, START + 207, 850)
    move = _smooth(tick, START, START + 345)
    u[:, [4, 10]] += ((-0.021 + 0.011) * move - 0.011 * settle)[:, None]
    u[:, 14] += 0.027 * settle
    return np.pad(u, ((0, END - STEPS), (0, 0)), mode="edge")


def policy(base, weights):
    """Export the affine map on the clock of the 500 Hz controller."""
    b = basis()
    if weights.shape != (2, b.shape[-1]) or not np.isfinite(weights).all():
        raise ValueError("Expected two finite sets of leg and waist coefficients")
    return ArmReturn(
        (initial(base) + b @ weights[0])[:LENGTH], (b @ weights[1])[:LENGTH]
    )


def score(trace, dx):
    """Damp late rocking, preserve foot alignment and bound posture excursions."""
    x = trace.states
    loss = NormalEquations(dx.shape[-1])
    last = TICKS >= 910
    mid = TICKS >= 835
    late = TICKS >= 934
    early = TICKS >= 401

    def add(value, jac, scale=1.0, mask=slice(None)):
        loss.add(value[mask], scale, jac[mask])

    def terms(idx, coeff, scale, target=0, mask=slice(None)):
        v = sum(c * x[:, j] for c, j in zip(coeff, idx, strict=True)) - target
        d = sum(c * dx[:, j] for c, j in zip(coeff, idx, strict=True))
        add(v, d, scale, mask)

    # Penalize the final free-base oscillation and steady support rocking.
    for k, scale, tail in zip(
        range(43, 49),
        [0.092, 0.054, 0.035, 0.086, 0.195, 0.17],
        [0.0018, 0.0022, 0.001, 0.006, 0.003, 0.004],
        strict=True,
    ):
        terms([k], [1], scale, mask=early)
        terms([k], [1], tail * 12, mask=mid)
        terms([k], [1], tail, mask=last)
        a, b = 902 - START, END - START
        loss.add(
            x[b : b + 1, k] - x[a : a + 1, k],
            tail * 0.13,
            dx[b : b + 1, k] - dx[a : a + 1, k],
        )
    for j in (0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 14):
        terms([49 + j], [1], 0.012, mask=last)
        terms([49 + j], [1], 0.35, mask=early)
    for j in range(15, 29):
        terms([49 + j], [1], 0.043, mask=late)
    # Quaternion y and x for the neutral yaw, straight ahead.
    progress = _smooth(TICKS, START, 878)
    terms([0], [1], 0.019, x[0, 0] - 0.012 * progress)
    terms([1], [1], 0.024)
    terms([5], [2.0], 0.03, 0.123 - 0.016 * progress)
    terms([5, 21], [2.0, 1.0], 0.023, 0.01)
    terms([4, 20], [2.0, 1.0], 0.015, 0.0)
    terms([4], [2.0], 0.014)
    terms([6, 19], [2.0, 1.0], 0.025)
    terms([2], [1.0], 0.009, 0.782)
    for i in [0, 6]:
        terms([5, 7 + i, 10 + i, 11 + i], [2.0, 1.0, 1.0, 1.0], 0.0038)
        terms([4, 8 + i, 12 + i], [2.0, 1.0, 1.0], 0.003)
    return loss


class Shot:
    """A private MuJoCo state and a shared library of contact programs."""

    def __init__(self, m, x, programs=None):
        self.x = x[1:].copy()
        self.m = m
        self.sim = LaunchAdjoint(m)
        self.d = ContactTangent(self.sim, compact=True, programs=programs)

    def evaluate(self, control, directions):
        tape = self.sim.forward(self.x, control)
        if np.any(tape.states[:, 38] <= self.m.geom("ball").size[0]):
            raise ArithmeticError("The return fit ends before ball impact")
        if directions is None:
            dx = np.empty((*tape.states.shape, 0))
        else:
            dx, _ = self.d.push(tape, directions)
        loss = score(tape, dx)
        return loss, tape
