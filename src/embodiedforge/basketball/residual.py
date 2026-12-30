"""Apply a joint-limited correction to queued commands."""

import numpy as np


def add_residual(model, window, delta):
    """Scale a learned residual as a unit to preserve its temporal shape.

    A noisy placement estimate can push an otherwise valid reference just
    outside a wrist's range. Keep the reference and the hard command check
    intact. Shrink only the new correction, across all joints and ticks.
    """
    change = np.asarray(delta, dtype=np.float64)
    if change.shape != window.shape or not np.isfinite(change).all():
        raise ValueError("Invalid encoder correction")
    lower, upper = model.jnt_range[1:30].T
    if (window < lower).any() or (window > upper).any():
        raise ValueError("Encoder correction requires valid queued targets")
    candidate = window + change
    limited = np.clip(candidate, lower, upper)
    outside = candidate != limited
    scale = 1.0
    if outside.any():
        ratios = (limited[outside] - window[outside]) / change[outside]
        # Stay on the feasible side after floating-point rounding.
        scale = float(np.clip(ratios.min() * (1.0 - 1e-10), 0.0, 1.0))
    target = window + change * scale
    if (
        not np.isfinite(target).all()
        or (target < lower).any()
        or (target > upper).any()
    ):
        raise ValueError("Controller target exceeds a joint range")
    window[:] = target
    return scale
