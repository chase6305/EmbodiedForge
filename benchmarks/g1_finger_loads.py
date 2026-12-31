"""Aggregate fingertip measurements shared with the standalone simulation."""

import numpy as np

from embodiedforge.basketball.finger_loads import (
    HANDOFF_FIELDS,
    LIFT,
    PAIR,
    PUSH,
    RISE,
    SUPPORT,
    THRESHOLD_N,
    finger_loads,
    guide_handoff,
    guide_signals,
    lift_loads,
    longest_ms,
    rise_loads,
    rise_signals,
    tip_support,
)

__all__ = [
    "LIFT",
    "PAIR",
    "PUSH",
    "RISE",
    "SUPPORT",
    "THRESHOLD_N",
    "finger_loads",
    "guide_handoff",
    "guide_signals",
    "HANDOFF_FIELDS",
    "lift_loads",
    "longest_ms",
    "rise_loads",
    "rise_signals",
    "summary",
    "tip_support",
    "tip_events",
    "tip_intervals",
]


def summary(rows):
    """Keep minima and maxima visible even when the group average is good."""
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        result[key] = {
            "min": float(np.min(values)),
            "mean": float(np.mean(values)),
            "max": float(np.max(values)),
        }
    return result


def tip_intervals(patches, delay):
    """Half-open runs of simultaneous tip support on the motor clock."""
    from embodiedforge.basketball.hand_geometry import PATCHES

    if delay < 0 or patches.ndim != 3 or patches.shape[1:] != (2, len(PATCHES)):
        raise ValueError("Expected both hands on a delayed pickup")
    slots = [list(PATCHES).index(k) for k in SUPPORT]
    raw = patches[delay + LIFT.start : delay + LIFT.stop, :, slots]
    if (
        len(raw) != LIFT.stop - LIFT.start
        or not np.isfinite(raw).all()
        or (raw < 0).any()
    ):
        raise ValueError("Invalid tip pressure during pickup")
    active = raw.min((1, 2)) > THRESHOLD_N
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False])) + LIFT.start
    return boundaries.reshape(-1, 2).tolist()


def tip_events(loads):
    """Select true threshold events, including the last two-finger push."""
    six = loads[:, :, :3].min((1, 2))
    pair = loads[:, 1, :2].min(1)
    active = loads.max(2) > THRESHOLD_N
    if not active.any(0).all() or six.max() <= THRESHOLD_N or pair.max() <= THRESHOLD_N:
        raise ValueError("Expected six-fingertip lift and right-hand push")
    left, right = (int(np.flatnonzero(a)[-1]) for a in active.T)
    dual = int(np.flatnonzero(pair > THRESHOLD_N)[-1])
    if not 0 < active.any(1).argmax() < left < dual <= right <= len(loads) - 14:
        raise ValueError("Unexpected hand release order")
    both = np.flatnonzero(six > THRESHOLD_N)
    result = {
        0: "起手间隙",
        int(active.any(1).argmax()): "首次承力",
        int(both[0]): "六指共同托球",
        int(six.argmax()): "六指托稳",
        int(both[-1]): "最后一次六指承力",
        left: "左手最后承力",
        dual: "右手双指最后承力",
        right + 1: "指尖卸力",
    }
    # Preserve a real interruption if the hand loses support and recovers.
    # Choose the longest gap, breaking ties by its earliest occurrence.
    jumps = np.diff(both)
    if len(jumps) and jumps.max() > 1:
        i = int(jumps.argmax())
        result[int(both[i] + 1)] = "六指共同承力中断"
        result.setdefault(int(both[i + 1]), "恢复六指承力")
    return dict(sorted(result.items())), right + 14
