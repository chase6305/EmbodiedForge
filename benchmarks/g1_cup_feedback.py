"""Experimental palm insert, load redistribution and follow-through for G1."""

import numpy as np
from audit_g1_digits import Fingers, commands
from audit_g1_palm_pad import endpoints
from fit_g1_digits import compensated
from g1_wrist_feedback import (
    HORIZON,
    PROTECTION,
    PULSES,
    READOUT,
    STEPS,
    WristController,
    WristShot,
    context,
    load_pulses,
    load_settings,
    sensor,
)

from embodiedforge.basketball.shot_styles import StyledShot, mirror_joints

# Indices into the existing mirrored shooting-arm pulses, before reflection.
ARM = (*range(10), *range(13, 24), *range(29, 32), *range(35, 43))
SIZE = len(ARM) + 10


def ease(t):
    x = np.clip(t, 0, 1)
    return x**3 * (10 + x * (-15 + 6 * x))


def follow():
    """Finger references in radians, released back to neutral before recovery."""
    t = np.arange(STEPS)[:, None] - [0, 4]
    return 0.098 * (ease((t - 284) / 78) - ease((t - 397) / 104)) * [0.92, 1.0]


def high_support(style, distance, left, *, center=296, width=18):
    """Opposite hip roll after a short, high release. Fade out by 2.6 m."""
    if style != "high" or distance >= 2.6:
        return None
    pulse = np.zeros((HORIZON, 29))
    phase = (np.arange(HORIZON) - center) / width
    amp = 0.012 * min(1.0, (2.6 - distance) / 0.6)
    pulse[:, 1] = amp * np.where(abs(phase) < 1, np.cos(0.5 * np.pi * phase) ** 2, 0)
    return mirror_joints(pulse) if left else pulse


class CupFingers(Fingers):
    def attach_pad(self, root):
        pad = super().attach_pad(root)
        pos = np.array(endpoints(self.side))
        pos[:, 1] += -0.001 if self.side == "left" else 0.001
        pad.set("fromto", " ".join(map(str, pos.ravel())))
        return pad


class CupController(WristController):
    """Deliver both fingertip histories and the palm signal at the same tick."""

    def __init__(self, original, limits, left, policy, *, support, stance=None):
        self.stance = stance
        self.poses = np.empty((192, 15))
        self.next_pose = 8
        self.pad = np.empty(READOUT)
        self.pad_tick = 0
        super().__init__(
            original,
            limits,
            left,
            lambda sensors: policy(
                sensors,
                np.column_stack((self.pressure, self.pad)),
                self.encoder_means(),
            ),
            support=support,
        )

    def step(self, tick, ball=None, joints=None):
        if 8 <= tick < READOUT:
            if tick != self.next_pose or np.shape(joints) != (29,):
                raise ValueError("Missing or repeated encoder sample")
            values = (mirror_joints(joints) if self.left else joints)[14:]
            if not np.isfinite(values).all() or (abs(values) > 10).any():
                raise ValueError("Invalid arm or waist angles")
            self.poses[tick - 8] = values
            self.next_pose += 1
        return super().step(tick, ball, joints)

    def encoder_means(self):
        """Twelve 32 ms means, in microradians. Tick 200 has not been read."""
        if self.next_pose != READOUT:
            raise ValueError("Incomplete encoder history")
        values = self.poses.reshape(12, 16, 15).mean(1)
        return np.rint(values * 1e6).astype(np.int32)

    def observe_palm(self, tick, value):
        if tick > READOUT:
            return
        if (
            tick != self.pad_tick + 1
            or tick != self.count + 1
            or not 0 <= value < np.inf
        ):
            raise ValueError("Missing, repeated or invalid pad sample")
        self.pad[tick - 1] = value
        self.pad_tick = tick

    def observe_tips(self, tick, pair):
        if tick <= READOUT and self.pad_tick != tick:
            raise ValueError("Fingers and pad must refer to the same closed interval")
        super().observe_tips(tick, pair)
        if tick == READOUT and self.stance is not None:
            self.offset += self.stance


class CupShot(WristShot):
    def __init__(self, *args, stance=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.stance = stance

    def controller(self, target, *, inference_executor=None):
        original = StyledShot.controller(
            self, target, inference_executor=inference_executor
        )
        return CupController(
            original,
            self.limits,
            self.left,
            self.policy,
            support=self.support,
            stance=self.stance,
        )


def prepare(
    exp,
    parent,
    case,
    offsets,
    correction=None,
    *,
    shot_type=CupShot,
    finger_type=CupFingers,
    packet=None,
    steady=False,
    support_fn=high_support,
):
    """Use only the target range, style, side and fixed queue at reset."""
    style, left, t, _ = case
    distance = t["spot"]["distance"]
    delay = t["delay"]
    settings = context(style, distance, delay)
    base = parent.bind(style, distance, delay, left, protect=True)
    if offsets.shape != (SIZE,) or not np.isfinite(offsets).all():
        raise ValueError("Unexpected arm and finger coefficients")

    def action(pressure, history, pose):
        if packet is not None:
            history = packet(history)
            pressure = sensor(history[:, :2])
        weights = base(pressure)
        weights[list(ARM)] += offsets[: len(ARM)]
        if correction is not None:
            weights += correction(settings, left, history, pose)
        if weights.shape != (len(PULSES) + len(PROTECTION),):
            raise ValueError("Incomplete release adjustment")
        return weights

    actor = shot_type(
        exp.base,
        exp.tables[style],
        left=left,
        policy=action,
        support=style == "direct",
        stance=support_fn(style, distance, left) if steady else None,
    )
    original = compensated(exp.original, exp.delay, distance, delay)
    targets = commands(original, distance)
    targets += load_pulses(load_settings(style, distance) @ parent.load)
    targets += load_pulses(offsets[len(ARM) :])
    if abs(targets).max() > 0.02:
        raise ValueError("Finger target outside the contact calibration")
    return actor, finger_type(actor, targets + follow())


def readings(history):
    """200 closed intervals in index, middle and pad order, in tenths of a N."""
    if (
        history.shape[-2:] != (READOUT, 3)
        or not np.isfinite(history).all()
        or (history < 0).any()
    ):
        raise ValueError("Incomplete or negative pressure measurements")
    return np.rint(np.minimum(history, [40, 40, 5]) * 10).astype(np.uint16)


def observation(settings, left, samples):
    if samples.shape != (READOUT, 3):
        raise ValueError("Expected 200 sensor triples")
    windows = samples.reshape(20, 10, 3).sum(1).ravel() / 100
    return np.r_[settings, int(left), windows]


def pose_context(x):
    """Nominal motion terms for removing range and queue trends from encoders."""
    a = x[:, 1]
    b = x[:, 3]
    return np.c_[
        x[:, :14],
        a**2,
        a**3,
        b**2,
        b**3,
        a**2 * b,
        a * b**2,
        abs(a) * b,
        x[:, 5:9] * b[:, None],
    ]


# Settings (including side), 20 ms pressure means, 32 ms encoder residuals
# and 40 ms standard deviations of the three quantized normal loads.
FLOOR = np.repeat([0.1, 1e-4, 0.01], [74, 180, 30])
GAIN = np.repeat([1.0, 0.4, 0.55], [73, 180, 30])
WIDTH = 300.0


def regressors(points, angles, samples, trend):
    q = angles.reshape(len(points), 180) * 1e-6
    residual = q - pose_context(points) @ trend
    spread = (samples.reshape(len(points), 10, 20, 3) / 10).std(2)
    return np.column_stack((points, residual, spread.reshape(len(points), 30)))


def normalize(x, mu, sd):
    return np.clip((x[:, 1:] - mu[1:]) / sd[1:], -4, 4) * GAIN


class CupPolicy:
    """Fixed load schedule plus bounded feedback from the first 400 ms."""

    samples = 4096
    forward_mm = 38
    lateral_mm = 13

    def __init__(self, parent, params):
        self.parent = parent
        for name, shape in (
            ("load", (13, SIZE)),
            ("guard", (13, len(PULSES) + len(PROTECTION))),
            ("trend", (25, 180)),
            ("mu", (284,)),
            ("sd", (284,)),
            ("features", (self.samples, 283)),
            ("weights", (self.samples, 2)),
        ):
            value = np.asarray(
                params[name], dtype=np.float32 if name == "features" else float
            )
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid cup policy array {name}")
            setattr(self, name, value.copy())
        if (self.sd < FLOOR).any():
            raise ValueError("Invalid sensor normalization")
        self.half = (
            np.einsum("ij,ij->i", self.features, self.features, dtype=float) * 0.5
        )

    def predict(self, sample):
        if sample.shape != (1, 284) or not np.isfinite(sample).all():
            raise ValueError("Incomplete sensor packet")
        z = normalize(sample, self.mu, self.sd)[0]
        dots = self.features @ z.astype(np.float32)
        distance = dots - self.half - 0.5 * (z @ z)
        return np.exp(distance / WIDTH) @ self.weights

    def feedback(self, settings, left, history, pose):
        if pose.shape != (12, 15):
            raise ValueError("Incomplete encoder packet")
        samples = readings(history)
        point = observation(settings, left, samples)
        error = self.predict(
            regressors(point[None], pose[None], samples[None], self.trend)
        )
        fraction = settings[1]
        edge = self.parent.mapping[0 if fraction < 0 else 2]
        inverse = self.parent.mapping[1] + abs(fraction) * (
            edge - self.parent.mapping[1]
        )
        limit = np.array([self.forward_mm, self.lateral_mm])
        delta = -np.clip(error, -limit, limit) @ inverse
        return np.r_[
            delta / max(1.0, abs(delta).max() / 7.0), np.zeros(len(PROTECTION))
        ]

    def correct(self, settings, left, history, pose):
        return self.feedback(settings, left, history, pose) + settings @ self.guard
