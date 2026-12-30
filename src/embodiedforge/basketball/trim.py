"""Final off-axis aim with an explicit forecast of the changed motor loads.

At 166 the off-axis plan can already change the shooting wrist. Guard the
two commands before the next forecast starts. Before emitting command 179
use the history frozen at 178, the measured basket vector, and the queued
targets. The learned response has no leg or wrist-roll component.
An independent leg adjustment acts after release, from command 187.
"""

import io
from dataclasses import dataclass, fields

import numpy as np

from .arm_sensors import KNEES
from .bearing import LAST, START
from .grip import CENTER
from .plan_guard import END, FIRST, RIGHT, relieve
from .recovery import FOLLOW, PITCH
from .recovery import START as BALANCE

APPLY = LAST + 1
HORIZON = 18
WAIST = 14
ROLL = 26
LIMIT = np.array([0.083, 0.045])
GAIN = 0.95
HANDOFF = dict(low=0.868, high=0.906, bound=0.835)
RELEASE = dict(low=0.892, high=0.928, bound=0.871)
# The four requests follow the 130, 146, 166 and 178 measurement blocks.
REQUESTS = (313, 314, 387, 388, 431, 432, 433, 434)
RANGES = np.array([0.36, 0.12, 0.254, 0.10, 0.163, 0.074, 0.081, 0.046])
TARGET = 435
SCALES = TARGET + 2
PLAN = SCALES + 6
WRIST = PLAN + 11 * 7
SIZE = WRIST + 12
UPPER = np.triu_indices(21)


def contract():
    return {
        "off_axis_only": True,
        "handoff": dict(start=START, stop=START + 2, **HANDOFF),
        "observed_through": LAST,
        "controls": [APPLY, END],
        "request_limits_m": LIMIT.tolist(),
        "gain": GAIN,
        "release": dict(start=APPLY, stop=APPLY + HORIZON, **RELEASE),
        "support": [FOLLOW, BALANCE],
        "legs": list(PITCH),
    }


def handoff_inputs(history, plan):
    """Plan starts at zero. Only commands through 167 are needed."""
    return np.column_stack(
        (
            history[:, :4],
            history[:, 90:],
            plan[:, FIRST : START + 2, WAIST:].reshape(len(history), -1),
        )
    )


def _predict(row, weights):
    # These small fixed products must not start a BLAS worker pool.
    return weights[0] + np.einsum("i,ij->j", row, weights[1:])


def handoff(history, commands, weights, scale):
    row = handoff_inputs(history[None], commands[None])[0]
    return relieve(_predict(row, weights).reshape(2, 7), scale, START, **HANDOFF)


def readings(state, plan):
    """All inputs available immediately after the last plan guard."""
    return np.concatenate(
        (
            state.tracked,
            state.request,
            state.measured,
            [
                state.scale,
                state.lift_scale,
                state.bearing_scale,
                state.peak,
                state.lift_effort_peak,
                state.plan_peak,
            ],
            plan[164:196:3, RIGHT:].ravel(),
            plan[176:188, ROLL],
        )
    )


def features(x):
    """Model interactions of aim, grip, motion phase and available travel."""
    knee = (x[:, 127] + x[:, 130]) * 0.5
    lag = (np.argmin(np.abs(knee[:, None] - KNEES), axis=1) - 5) / 5
    a = np.arctan2(x[:, TARGET + 1], x[:, TARGET])
    d = np.hypot(x[:, TARGET], x[:, TARGET + 1]) - 2.6
    grip = (x[:, 2] - CENTER[0] + 0.64 * (x[:, 3] - CENTER[1])) * 1000
    requested = x[:, REQUESTS] / RANGES
    roll = x[:, WRIST:].min(1) + 1.9722
    z = np.column_stack(
        (
            d,
            a,
            np.sign(a),
            d * d,
            grip,
            requested,
            x[:, SCALES:PLAN],
            roll,
            lag,
        )
    )
    edges = np.maximum(abs(requested) - 0.77, 0) * np.sign(requested)
    i, j = UPPER
    return np.column_stack(
        (
            z,
            edges,
            np.clip(1 - x[:, SCALES : SCALES + 3], 0, 1),
            np.maximum(0.135 - roll, 0),
            x,
            z[:, i] * z[:, j],
        )
    )


def factors(x, q):
    """Every basis element is zero for a zero displacement request."""
    d = (x[:, 0] - 2.6) / 0.6
    base = np.column_stack((np.ones(len(x)), d, d * d - 1 / 3, x[:, TARGET + 1] / 0.25))
    linear = (q[:, :, None] * base[:, None]).reshape(len(x), -1)
    normalized = q / [0.095, 0.045]
    travel = (x[:, WRIST:].min(1) + 1.9722 - 0.06) / 0.1
    return np.column_stack(
        (
            linear,
            abs(q),
            abs(q) * d[:, None],
            q * normalized,
            q[:, 0] * normalized[:, 1],
            q * x[:, 433:435] / RANGES[-2:],
            q * x[:, 431:433] / RANGES[4:6],
            q * travel.clip(-1, 1)[:, None],
        )
    )


def load_inputs(x, change):
    """Use the actual scaled change, including joint-limit attenuation."""
    return np.column_stack(
        (
            x[:, :4],
            x[:, 94:237],
            x[:, 256:],
            change[:, :HORIZON, WAIST:].reshape(len(x), -1),
        )
    )


@dataclass(frozen=True)
class Trim:
    bridge: np.ndarray
    forecast: np.ndarray
    directions: np.ndarray
    loads: np.ndarray
    scale: np.ndarray
    support: np.ndarray

    def __post_init__(self):
        x = np.zeros((1, SIZE))
        u = np.zeros((1, BALANCE, 29))
        shapes = {
            "bridge": (1 + handoff_inputs(x[:, :237], u).shape[1], 14),
            "forecast": (1 + features(x).shape[1], 2),
            "directions": (factors(x, x[:, :2]).shape[1], END - APPLY, 29),
            "loads": (1 + load_inputs(x, u).shape[1], HORIZON * 15),
            "scale": (15,),
            "support": (BALANCE - FOLLOW, 29),
        }
        for name, shape in shapes.items():
            value = getattr(self, name)
            if (
                value.shape != shape
                or value.dtype != np.float64
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"Invalid off-axis trim array {name}")
        if (
            np.any(self.scale <= 0)
            or np.any(self.directions[:, :, :WAIST])
            or np.any(self.directions[:, :, ROLL])
            or np.any(self.directions[:, -1])
            or np.any(self.support[[0, -1]])
            or np.any(np.delete(self.support, PITCH, axis=1))
        ):
            raise ValueError("Invalid off-axis trim joints or endpoints")

    def aim(self, x, *, lateral_gain=1.0):
        request = np.clip(-_predict(features(x)[0], self.forecast), -LIMIT, LIMIT)
        request[1] *= lateral_gain
        row = factors(x, request[None])[0]
        delta = np.einsum("i,ijk->jk", row, self.directions) * GAIN
        return delta, request

    def protect(self, x, change):
        row = load_inputs(x, change[None])[0]
        demand = _predict(row, self.loads).reshape(HORIZON, 15)
        return relieve(demand, self.scale, APPLY, **RELEASE)

    def payload(self, parent):
        data = io.BytesIO()
        arrays = {f.name: getattr(self, f.name) for f in fields(self)}
        np.savez_compressed(data, parent=parent, **arrays)
        return data.getvalue()

    @classmethod
    def load(cls, payload, parent):
        names = [f.name for f in fields(cls)]
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if set(data.files) != {"parent", *names} or data["parent"].item() != parent:
                raise ValueError("Off-axis trim requires its original plan guard")
            result = cls(*(data[name] for name in names))
        for name in names:
            getattr(result, name).flags.writeable = False
        return result
