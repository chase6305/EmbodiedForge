"""Experimental wrist shaping and pre-release fingertip feedback for G1."""

import numpy as np
from audit_g1_substeps import STEPS
from fit_g1_digits import STYLES

from embodiedforge.basketball.shot_styles import StyledShot, mirror_joints

# (motor in canonical shooting order, centre at 500 Hz, half width)
PULSES = (
    *(
        (27, k, w)
        for k, w in [
            (225, 12),
            (235, 10),
            (241, 8),
            (246, 7),
            (250, 5),
            (254, 5),
            (259, 7),
            (265, 7),
            (270, 6),
            (274, 5),
            (278, 6),
            (283, 7),
            (291, 9),
        ]
    ),
    *((j, k, w) for j in (22, 25, 28) for k, w in [(226, 13), (242, 14), (254, 10)]),
    (24, 242, 17),
    (23, 235, 20),
)
PROTECTION = (
    *(
        (28, k, w)
        for k, w in [
            (220, 7),
            (225, 7),
            (231, 8),
            (237, 8),
            (244, 9),
            (260, 10),
            (265, 6),
            (270, 6),
            (276, 7),
        ]
    ),
    *((22, k, w) for k, w in [(231, 14), (244, 12), (252, 7), (259, 9)]),
    *((27, k, w) for k, w in [(245, 8), (259, 8), (264, 6), (268, 5), (274, 6)]),
    (25, 235, 16),
    (25, 250, 11),
    (24, 231, 14),
    (23, 241, 18),
)
READOUT = 200
HORIZON = 316


def context(style, distance, delay):
    if (
        style not in STYLES
        or not 2 <= distance <= 3.2
        or type(delay) is not int
        or not 0 <= delay <= 10
    ):
        raise ValueError("Expected a known style, range and queue length")
    x = (distance - 2.6) / 0.6
    d = delay / 10
    onehot = np.eye(4)[STYLES.index(style)] * 0.7
    return np.r_[1, x, abs(x), d - 0.5, (d - 0.5) * x, onehot, onehot * x]


def guard_inputs(settings):
    return np.r_[settings[:2], settings[5:9], settings[9:13] * 0.65]


def _prepare(spec):
    """Cache just the nonzero support of each pulse, in motor order."""
    basis = []
    for motor, center, width in spec:
        window = slice(center - width + 1, center + width)
        phase = (np.arange(window.start, window.stop) - center) / width
        basis.append((motor, window, np.cos(np.pi * 0.5 * phase) ** 2))
    return tuple(basis)


_ARM = _prepare(PULSES)
_GUARD = _prepare(PROTECTION)
_HIP = _prepare(((1, 299, 16),))


def _pulses(weights, pulses):
    if weights.shape != (len(pulses),) or not np.isfinite(weights).all():
        raise ValueError("Invalid release pulse weights")
    out = np.zeros((HORIZON, 29))
    for u, (motor, window, basis) in zip(weights, pulses, strict=True):
        out[window, motor] += u * 0.001 * basis
    return out


def wave(weights, left, *, support=False):
    """Sum both corrections in canonical motor order, then reflect once."""
    out = _pulses(weights[: len(PULSES)], _ARM)
    if len(weights) > len(PULSES):
        out += _pulses(weights[len(PULSES) :], _GUARD)
    if support:
        # Opposite hip roll. The first nonzero entry is tick 284.
        out += _pulses(np.array([6.0]), _HIP)
    if abs(out).max() > 0.04:
        raise ValueError("Release residual exceeds 40 mrad")
    return mirror_joints(out) if left else out


def sensor(pressure):
    """Quantize a causal stream of index and middle normal loads, in N."""
    if (
        pressure.shape != (READOUT, 2)
        or not np.isfinite(pressure).all()
        or (pressure < 0).any()
    ):
        raise ValueError("Expected 200 measured fingertip pairs")
    tenths = np.rint(np.minimum(pressure, 40) * 10)
    return tenths.reshape(10, 20, 2).sum(axis=1).ravel() / 200


class WristController:
    def __init__(self, original, limits, left, policy, *, support=False):
        self.support = support
        self.original = original
        self.limits = limits
        self.left = left
        self.policy = policy
        self.pressure = np.empty((READOUT, 2))
        self.count = 0
        self.offset = None

    @property
    def finished(self):
        return self.original.finished

    def observe_tips(self, tick, pair):
        if tick > READOUT:
            return
        if tick != self.count + 1:
            raise ValueError("Missing or duplicated fingertip sample")
        self.pressure[self.count] = pair
        self.count += 1
        if self.count == READOUT:
            self.offset = wave(
                self.policy(sensor(self.pressure)), self.left, support=self.support
            )

    def step(self, tick, ball=None, joints=None):
        command = self.original.step(tick, ball, joints)
        if READOUT <= tick < HORIZON:
            if self.offset is None:
                raise ValueError("Fingertip history is incomplete")
            command = command + self.offset[tick]
            low, high = self.limits
            if (
                not np.isfinite(command).all()
                or (command < low).any()
                or (command > high).any()
            ):
                raise ValueError("Adjusted command outside joint limits")
        return command


class WristShot(StyledShot):
    def __init__(self, base, table, *, left, policy, support=False):
        self.support = support
        super().__init__(base, table, left=left)
        self.policy = policy

    def controller(self, target, *, inference_executor=None):
        original = super().controller(target, inference_executor=inference_executor)
        return WristController(
            original, self.limits, self.left, self.policy, support=self.support
        )


def tactile_features(observation, mean, std):
    """Quadratic features of normalized shot settings and pressure windows."""
    normalized = np.clip((observation - mean) / std, -4, 4)
    linear = normalized[:, 1:]
    i, j = np.triu_indices(linear.shape[1])
    return np.c_[np.ones(len(linear)), linear, 0.35 * linear[:, i] * linear[:, j]]


def load_settings(style, distance):
    if style not in STYLES or not 2 <= distance <= 3.2:
        raise ValueError("Expected a known release and distance")
    return (
        max(0, (distance - 2.6) / 0.6) * np.r_[1, 0.7 * np.eye(4)[STYLES.index(style)]]
    )


def load_pulses(weights):
    """A late feedforward correction in the existing index, middle order."""
    if weights.shape != (10,) or not np.isfinite(weights).all():
        raise ValueError("Expected five pulse weights per finger")
    phase = (np.arange(STEPS)[:, None] - np.array([245, 253, 258, 262, 266])) / [
        10,
        7,
        5,
        4,
        4,
    ]
    return (
        0.001
        * np.where(abs(phase) < 1, np.cos(0.5 * np.pi * phase) ** 2, 0)
        @ weights.reshape(5, 2)
    )


class WristPolicy:
    """Bounded corrections relative to a frozen queue-compensated finger policy."""

    def __init__(self, values):
        for name, shape in (
            ("pulses", (13, 24)),
            ("mean", (34,)),
            ("std", (34,)),
            ("coef", (595, 2)),
            ("mapping", (3, 2, 24)),
        ):
            array = np.asarray(values[name], dtype=float)
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"Invalid wrist parameter {name}")
            setattr(self, name, array.copy())
        self.load = values.get("load")
        if self.load is not None and (
            self.load.shape != (5, 10)
            or not np.isfinite(self.load).all()
            or abs(self.load).max() > 6
        ):
            raise ValueError("Invalid late finger pulses")
        self.recovery = values.get("recovery")
        if self.recovery is not None and (
            self.recovery.shape != (34, 20) or not np.isfinite(self.recovery).all()
        ):
            raise ValueError("Invalid sensor recovery matrix")
        self.protection = values.get("protection")
        if self.protection is not None and (
            self.protection.shape != (10, len(PROTECTION))
            or not np.isfinite(self.protection).all()
        ):
            raise ValueError("Invalid protection coefficients")
        if np.min(self.std) < 0.1:
            raise ValueError("Invalid sensor scales")

    def recover(self, settings, left, pressure):
        """Impute exactly one flagged 40 ms mean from the completed prefix."""
        missing = np.flatnonzero(np.isnan(pressure))
        if (
            self.recovery is None
            or pressure.shape != (20,)
            or len(missing) != 1
            or np.isinf(pressure).any()
        ):
            raise ValueError("Expected a calibrated policy and one missing window")
        j = missing[0]
        result = pressure.copy()
        result[j] = 0
        result[j] = np.clip(
            np.r_[settings, int(left), result] @ self.recovery[:, j], 0, 40
        )
        return result

    def adjust(self, settings, left, pressure):
        if pressure.shape != (20,) or not np.isfinite(pressure).all():
            raise ValueError("Incomplete fingertip observation")
        observation = np.r_[settings, int(left), pressure]
        x = tactile_features(observation[None, :], self.mean, self.std)
        error = (x @ self.coef)[0]
        fraction = settings[1]
        edge = self.mapping[0 if fraction < 0 else 2]
        mapping = self.mapping[1] + abs(fraction) * (edge - self.mapping[1])
        adjustment = -np.clip(error, [-32, -10], [32, 10]) @ mapping
        return adjustment / max(1.0, abs(adjustment).max() / 7.0)

    def bind(self, style, distance, delay, left, *, feedback=True, protect=False):
        settings = context(style, distance, delay)
        fixed = settings @ self.pulses

        if protect and (not feedback or self.protection is None):
            raise ValueError("Protection requires the calibrated tactile policy")

        def action(pressure):
            if not feedback:
                return fixed
            weights = fixed + self.adjust(settings, left, pressure)
            if protect:
                return np.r_[weights, guard_inputs(settings) @ self.protection]
            return weights

        return action
