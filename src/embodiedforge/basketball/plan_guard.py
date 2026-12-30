"""Predict right-arm loads from the current off-axis plan before dispatch.

The three small regressions see only the original hold and lift features
and the goal positions already computed by the controller. Nominal actuator
scales are fixed in the calibration. No simulator or training library is
required for inference.
"""

import io
from dataclasses import dataclass

import numpy as np

from .motion import DECISION, WINDOW

# Decision tick, first corrected command, first command outside the forecast.
SCHEDULE = ((146, 150, 166), (167, 168, 179), (178, 179, 198))
FIRST = 134
RIGHT = 22
END = DECISION + WINDOW
LOW, HIGH, BOUND = 0.908, 0.940, 0.875
TAIL = (1.0, 0.20, 0.18, 0.16, 0.13, 0.08, 0.042, 0.018)


def contract():
    return {
        "schedule": [list(item) for item in SCHEDULE],
        "from_command": FIRST,
        "first_joint": RIGHT,
        "blend": [LOW, HIGH],
        "bound": BOUND,
        "tail": list(TAIL),
        "off_axis_only": True,
    }


def features(history, plan, start, stop):
    """One row per plan, with the first control at command 134.

    Keep the last two 15-angle lift windows, both six-angle leg windows,
    and the seven 15-angle summaries of the initial command sequence.
    Sample the earlier targets sparsely and every recent shooting-arm target.
    """
    batch = len(history)
    horizon = 2 * 15 + 2 * 6 + 7 * 15
    recent = max(start - FIRST - 18, 0)
    end = stop - FIRST
    return np.column_stack(
        (
            history[:, :4],
            history[:, -horizon:],
            plan[:, 1:recent:4, 14:].reshape(batch, -1),
            plan[:, recent:end, RIGHT:].reshape(batch, -1),
            plan[:, recent:end:3, 14:RIGHT].reshape(batch, -1),
        )
    )


def relieve(forecast, scale, start, *, low=LOW, high=HIGH, bound=BOUND):
    """Soften near-limit requests and taper the correction in the queue."""
    if not np.isfinite(forecast).all():
        raise ArithmeticError("Invalid plan forecast")
    peak = np.abs(forecast).max(0)
    if peak.max() <= low:
        return None
    blend = np.clip((peak - low) / (high - low), 0, 1)
    excess = np.clip(forecast, -bound, bound) - forecast
    correction = excess * blend * scale
    change = np.zeros((END - start, 29))
    for i, factor in enumerate(TAIL):
        change[i : i + len(forecast), -len(scale) :] += factor * correction
    return change


@dataclass(frozen=True)
class PlanGuard:
    weights: tuple[np.ndarray, ...]
    scale: np.ndarray

    def __post_init__(self):
        rows = np.zeros((1, 237))
        plan = np.zeros((1, END - FIRST, 29))
        if (
            len(self.weights) != len(SCHEDULE)
            or self.scale.shape != (7,)
            or np.any(self.scale <= 0)
            or any(
                x.dtype != np.float64 or not np.isfinite(x).all()
                for x in (*self.weights, self.scale)
            )
        ):
            raise ValueError("Invalid plan guard calibration")
        for matrix, (_, start, stop) in zip(self.weights, SCHEDULE, strict=True):
            width = features(rows, plan, start, stop).shape[1]
            if matrix.shape != (width + 1, (stop - start) * 7):
                raise ValueError("Unexpected plan forecast shape")

    def correction(self, stage, history, commands):
        _, start, stop = SCHEDULE[stage]
        plan = commands[None, FIRST:END]
        inputs = features(history[None], plan, start, stop)[0]
        matrix = self.weights[stage]
        # A small matrix-vector product. Avoid starting a BLAS worker pool.
        predicted = matrix[0] + np.einsum("i,ij->j", inputs, matrix[1:])
        return relieve(predicted.reshape(-1, 7), self.scale, start)

    def payload(self, parent):
        stream = io.BytesIO()
        entries = {
            f"tick{t}": w for (t, _, _), w in zip(SCHEDULE, self.weights, strict=True)
        }
        np.savez_compressed(stream, scale=self.scale, parent=parent, **entries)
        return stream.getvalue()

    @classmethod
    def load(cls, data, parent):
        keys = [f"tick{t}" for t, _, _ in SCHEDULE]
        with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
            if (
                set(arrays.files) != {"parent", "scale", *keys}
                or arrays["parent"].item() != parent
            ):
                raise ValueError("Plan guard requires the original bearing calibration")
            policy = cls(tuple(arrays[key] for key in keys), arrays["scale"])
        for array in (*policy.weights, policy.scale):
            array.flags.writeable = False
        return policy
