"""Smooth arm corrections issued by the existing two-window support controller.

The last 88 motor targets may depend on the 36th pose. The eight-window
controller's observation ends at pose 132, before any affected integration
step. The controller, sensors and number of motors do not change.
"""

from functools import cache

import numpy as np
from scipy.interpolate import BSpline, CubicSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT

START = grip.LIFT.readout
PRE = grip.LIFT.start - START
STEPS = grip.START - START
# Constant, estimated radius, delay, gains, mass and friction, then offsets.
MODES = (0, 4, 5, 6, 7, 8, 9, 1, 2, 3)
GAINS = 5
LIMIT = 0.19
ARM = tuple(range(15, 29))
WRIST = (*range(15, 22), 23, 25, 27, 28)


@cache
def design(*, early=True):
    """Map nodal amplitudes to motor position targets in radians."""
    knots = [0.0] * 4 + [6, 13, 21, 30, 38, 46, 54, 62, 69, 75] + [grip.LIFT.steps] * 4
    t = np.arange(grip.LIFT.steps)

    def smooth(x):
        x = x.clip(0, 1)
        return x * x * (3 - 2 * x)

    curve = BSpline(knots, np.eye(len(knots) - 4), 3)(t)[:, 1:-1]
    curve *= smooth(t / 7)[:, None]
    curve *= smooth((len(t) - 1 - t) / 8)[:, None]
    base = np.zeros((STEPS, 29, curve.shape[1] * len(ARM)))
    base[PRE:, ARM] = np.einsum("tk,ij->tikj", curve, np.eye(len(ARM))).reshape(
        len(t), len(ARM), -1
    )
    if early:
        # Additional control during the initial wrist approach. Both
        # endpoint positions and both endpoint slopes are fixed.
        ticks = [0, 3, 7, 11, 16, 23, 30, 38]
        lead = CubicSpline(
            ticks, np.eye(len(ticks))[:, 1:-1], axis=0, bc_type="clamped"
        )(np.arange(ticks[-1]))
        extra = np.zeros((STEPS, 29, len(WRIST), lead.shape[1]))
        for j, motor in enumerate(WRIST):
            extra[: len(lead), motor, j] = lead
        base = np.concatenate((base, extra.reshape(STEPS, 29, -1)), axis=-1)
    base.flags.writeable = False
    return base


@cache
def tail_columns():
    """Use only splines that vanish throughout the six-tip measurement."""
    columns = ~design()[: LIFT.stop - START].any(axis=(0, 1))
    columns.flags.writeable = False
    return columns


@cache
def tail_design(*, share_load=False):
    """Arm corrections after 330 ms, plus the actuator queue.

    The original solve reuses six columns per arm joint. The finer basis
    starts immediately after the protected interval and separates the
    two finger transitions. It is added to the teacher as a separate
    pulse, keeping the parent's floating point evaluation unchanged.
    """
    if share_load:
        start, stop = LIFT.stop - START, STEPS - 1
        interior = [6, 12, 18, 23, 28, 34, 40, 46, 50]
        knots = [start] * 4 + [start + k for k in interior] + [stop] * 4
        ticks = np.arange(start, stop + 1)
        curve = BSpline(knots, np.eye(len(knots) - 4), 3)(ticks)[:, 1:-1]
        # Taper both the onset and return to the unmodified release.
        ramp = np.minimum((ticks - start) / 6, (stop - ticks) / 5).clip(0, 1)
        curve *= (ramp * ramp * (3 - 2 * ramp))[:, None]
        basis = np.zeros((STEPS, 29, curve.shape[1] * len(ARM)))
        basis[start:, ARM] = np.einsum("tk,ij->tikj", curve, np.eye(len(ARM))).reshape(
            len(ticks), len(ARM), -1
        )
    else:
        basis = np.ascontiguousarray(design()[:, :, tail_columns()])
    basis.flags.writeable = False
    return basis


def tail_parent(initial, ridge=None):
    """Allow the late solve to use the remaining measured encoder modes.

    Zero rows keep the parent and all pre-transfer targets bit-identical.
    Keep tail_nodes strict so an incomplete correction cannot silently pad.
    """
    if initial.shape != (GAINS, design().shape[-1]):
        raise ValueError("Expected the mixed-clock rise parameterization")
    if ridge is None:
        return initial
    if type(ridge) not in (float, int) or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Use a positive finite tail ridge")
    return np.pad(initial, ((0, len(MODES) - GAINS), (0, 0)))


def tail_nodes(initial, step, *, share_load=False):
    """Preserve the prefix exactly, including the previously queued arm lead."""
    if (
        initial.ndim != 2
        or initial.shape[1] != design().shape[-1]
        or step.shape != (len(initial), tail_design(share_load=share_load).shape[-1])
        or not np.isfinite(step).all()
    ):
        raise ValueError("Invalid rise tail correction")
    if share_load:
        updated = np.concatenate((initial, step), axis=1)
    else:
        updated = initial.copy()
        updated[:, tail_columns()] += step
    if not np.isfinite(updated).all() or np.abs(updated).max() > LIMIT:
        raise ValueError("Rise tail exceeds the arm spline bound")
    return updated


def expand(weights, nodes):
    """Fold the fitted corrections into support waves, with no new graph."""
    if (
        nodes.ndim != 2
        or not 1 <= len(nodes) <= len(MODES)
        or not np.isfinite(nodes).all()
    ):
        raise ValueError("Invalid rise support amplitudes")
    matrix = design(early=nodes.shape[1] != design(early=False).shape[-1])
    width = matrix.shape[-1]
    transfer = None
    if nodes.shape[1] != width:
        transfer = tail_design(share_load=True)
        if nodes.shape[1] != width + transfer.shape[-1]:
            raise ValueError("Unexpected rise spline width")
    waves = weights["support_waves"].copy()
    for index, row in zip(MODES[: len(nodes)], nodes, strict=True):
        waves[index, -STEPS:] += (matrix @ row[:width])[:, 12:]
        if transfer is not None:
            waves[index, -STEPS:] += (transfer @ row[width:])[:, 12:]
    return dict(weights, support_waves=waves)
