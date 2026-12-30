"""Load carried by each of the three supporting fingertip pads on each hand."""

import numpy as np

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.scene import DT, SIDES

DOMINANT = 0.90
FIELDS = np.dtype(
    [
        ("impulse_ns", "<f8", len(SUPPORT)),
        ("dominant_impulse_ns", "<f8"),
        ("dominant_ms", "<f8"),
        ("dominant_with_three_ms", "<f8"),
        ("peak_fraction", "<f8"),
        ("peak_at_ms", "<f8"),
        ("peak_force_n", "<f8", len(SUPPORT)),
        ("weakest_n", "<f8"),
        ("unloaded_ms", "<f8"),
    ]
)


def contribution(force):
    """Per-tick concentration of normal force across three pads."""
    peak = force.max(-1)
    total = force.sum(-1)
    loaded = peak > THRESHOLD_N
    ratio = np.divide(peak, total, out=np.zeros_like(total, dtype=float), where=loaded)
    high = loaded & (peak >= DOMINANT * total)
    return peak, total, loaded, ratio, high


def distribution(force, start_ms, factor):
    """Integrate on a fixed 150 ms span. Include subthreshold forces in impulses.

    The strongest tip may change with time. Count domination only when
    at least one fingertip carries measurable load. A hand with no loaded
    fingertip has no peak time, recorded as -1. Times include actuator lag.
    """
    if (
        factor not in (1, 2, 4)
        or force.shape != (75 * factor, len(SIDES), len(SUPPORT))
        or not np.isfinite(force).all()
        or force.min() < 0
        or not np.isfinite(start_ms)
        or start_ms < 0
    ):
        raise ValueError("Expected a nonnegative 150 ms tip force trace")
    dt = DT / factor
    peak, _, loaded, ratio, high = contribution(force)
    t = ratio.argmax(0)
    held = loaded.any(0)
    result = np.empty(len(SIDES), dtype=FIELDS)
    result["impulse_ns"] = force.sum(0) * dt
    result["dominant_impulse_ns"] = peak.sum(0) * dt
    result["dominant_ms"] = high.sum(0) * (dt * 1000)
    result["dominant_with_three_ms"] = (high & (force > THRESHOLD_N).all(-1)).sum(0) * (
        dt * 1000
    )
    result["unloaded_ms"] = (~loaded).sum(0) * (dt * 1000)
    result["peak_fraction"] = ratio.max(0)
    result["peak_at_ms"] = np.where(held, start_ms + t * (dt * 1000), -1)
    result["peak_force_n"] = np.where(held[:, None], force[t, np.arange(len(SIDES))], 0)
    result["weakest_n"] = force.min((0, 2))
    return result


def summary(data):
    """Pool normal impulses, without treating a solver substep as a throw."""
    reports = {}
    for j, side in enumerate(SIDES):
        samples = data[:, j]
        impulses = samples["impulse_ns"].sum(0)
        total = float(impulses.sum())
        duration = samples["dominant_ms"]
        reports[side] = dict(
            impulse_ns=total,
            fractions={
                key: float(v / total) if total else None
                for key, v in zip(SUPPORT, impulses, strict=True)
            },
            strongest_fraction=(
                float(samples["dominant_impulse_ns"].sum() / total) if total else None
            ),
            dominant_shots=int(np.count_nonzero(duration)),
            mean_dominant_ms=float(duration.mean()),
            mean_dominant_with_three_ms=float(samples["dominant_with_three_ms"].mean()),
            max_dominant_ms=float(duration.max()),
            peak_fraction=float(samples["peak_fraction"].max()),
            weakest_n=float(samples["weakest_n"].min()),
            unloaded_ms=float(samples["unloaded_ms"].sum()),
        )
    return reports
