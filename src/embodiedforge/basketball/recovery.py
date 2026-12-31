"""Arm return and sagittal balance after an overhead shot.

The learned part is a shared sequence of 29 PD targets and the expected
leg-angle trace. A causal filter damps deviations from that trace. Only the
six pitch encoders are needed. No poses or velocities from the simulator
are available to the controller.
"""

import io
import json
import math
from dataclasses import dataclass

import numpy as np

from .motion import STEPS, reference, sample_vector
from .scene import DT, shot_form

FOLLOW = 187  # Residual on the already planned commands, after nominal release.
START = 290  # Start of closed-loop ankle damping, also for older bundles.
LENGTH = STEPS - START
HOLD_STEPS = 1350  # Optional 2.7 s of constant PD targets in a deployment audit.
PITCH = (0, 3, 4, 6, 9, 10)
LIMIT = 0.030
GAIN = 0.14
FAST = 0.030
SLOW = 0.063
FADE = 60
_ALPHA = -math.expm1(-DT / FAST)
_BETA = -math.expm1(-DT / SLOW)


def recovery_contract(*, follow=False):
    result = {
        "kind": "g1-overhead-recovery-v1",
        "first_tick": START,
        "steps": LENGTH,
        "joint_indices": list(PITCH),
        "filter_seconds": [FAST, SLOW],
        "damping_seconds": GAIN,
        "ankle_limit_rad": LIMIT,
        "fade_ticks": FADE,
    }
    if follow:
        result.update(
            kind="g1-overhead-recovery-v2",
            follow_from=FOLLOW,
            follow_until=START,
            follow_units="additive_rad",
        )
    return result


def leg_pitch(joints):
    """Approximate sagittal rotation from two closed leg chains on level ground."""
    return -0.5 * sum(joints[..., i] for i in PITCH)


def settling_metrics(scored, target):
    """Check the final half second of an extended, independently scored shot."""
    if len(scored.states) != STEPS + HOLD_STEPS + 1:
        raise ValueError("Settling metrics require a full shot and extended hold")
    end = scored.states[-251:]
    speed = float(np.linalg.norm(end[:, 43:46], axis=1).max())
    rate = float(np.linalg.norm(end[:, 46:49], axis=1).max())
    error = float(np.abs(end[:, 22:36] - target[15:29]).max())
    return {
        "rest_speed_m_s": speed,
        "rest_rate_rad_s": rate,
        "arm_error_rad": error,
        "stable_return": bool(
            scored.metrics["motion_valid"]
            and speed < 0.010
            and rate < 0.020
            and error < 0.05
        ),
    }


@dataclass(frozen=True)
class Recovery:
    targets: np.ndarray
    expected: np.ndarray
    follow: np.ndarray | None = None

    @property
    def contract(self):
        return recovery_contract(follow=self.follow is not None)

    def check(self, model):
        if (
            shot_form(model) != "overhead"
            or self.targets.shape != (LENGTH, 29)
            or self.expected.shape != (LENGTH,)
            or any(
                x.dtype.kind != "f" or not np.isfinite(x).all()
                for x in (self.targets, self.expected)
            )
        ):
            raise ValueError("Invalid overhead recovery data")
        lower, upper = model.jnt_range[1:30].T
        guard = np.zeros(29)
        guard[[4, 10]] = LIMIT
        _, prior = reference(model)
        transition = np.array_equal(self.targets[0], prior[START])
        if self.follow is not None:
            if (
                self.follow.shape != (START - FOLLOW, 29)
                or self.follow.dtype.kind != "f"
                or not np.isfinite(self.follow).all()
                or np.any(self.follow[0])
            ):
                raise ValueError("Invalid follow-through trajectory")
            segment = prior[FOLLOW:START] + self.follow
            transition = (
                (segment >= lower).all()
                and (segment <= upper).all()
                and np.abs(np.diff(segment, axis=0)).max() <= 0.06
                and np.abs(self.targets[0] - segment[-1]).max() <= 0.04
            )
        if (
            not transition
            or (self.targets < lower + guard).any()
            or (self.targets > upper - guard).any()
            or np.abs(np.diff(self.targets, axis=0)).max() > 0.04
            or np.abs(self.expected).max() > 0.5
            or np.abs(np.diff(self.expected)).max() > 0.01
        ):
            raise ValueError("Recovery has an invalid transition or joint range")

    def apply_follow(self, model, commands, *, support=None):
        """Apply once, after all sensor decisions but before the motor queue."""
        if self.follow is None:
            return
        window = commands[FOLLOW:START]
        lower, upper = model.jnt_range[1:30].T
        follow = (
            self.follow if support is None else self.follow + support[: len(window)]
        )
        np.clip(window + follow, lower, upper, out=window)
        if support is not None and len(support) > len(window):
            return support[len(window) :]

    def payload(self, checkpoint_sha256):
        data = io.BytesIO()
        np.savez_compressed(
            data,
            targets=self.targets,
            expected=self.expected,
            checkpoint_sha256=checkpoint_sha256,
            contract=json.dumps(self.contract, sort_keys=True),
            **({"follow": self.follow} if self.follow is not None else {}),
        )
        return data.getvalue()

    @classmethod
    def load(cls, payload, model, checkpoint_sha256):
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            follow = "follow" in arrays.files
            required = {"contract", "checkpoint_sha256", "targets", "expected"}
            if follow:
                required.add("follow")
            if (
                set(arrays.files) != required
                or arrays["checkpoint_sha256"].item() != checkpoint_sha256
                or json.loads(arrays["contract"].item())
                != recovery_contract(follow=follow)
            ):
                raise ValueError(
                    "Incompatible recovery checkpoint or feedback contract"
                )
            result = cls(
                arrays["targets"],
                arrays["expected"],
                arrays["follow"] if follow else None,
            )
        result.check(model)
        result.targets.flags.writeable = False
        result.expected.flags.writeable = False
        if result.follow is not None:
            result.follow.flags.writeable = False
        return result


class Balance:
    """Per-shot filter memory. A constant encoder bias cancels at initialization."""

    def __init__(self, policy):
        self.policy = policy
        self._fast = self._slow = 0.0
        self.peak = 0.0
        self.support = None

    def apply_follow(self, model, commands, *, support=None):
        """Split a continuous adjustment at the open/closed loop boundary."""
        self.support = self.policy.apply_follow(model, commands, support=support)

    def step(self, tick, joints):
        row = tick - START
        if not 0 <= row < LENGTH:
            raise ValueError("Outside the overhead recovery window")
        q = sample_vector(joints, 29, "recovery joint angles")
        # Pitch is a sum of hip, knee and ankle rotations, with the same
        # sign on both legs. Subtract the planned motion before damping.
        error = -0.5 * sum(float(q[i]) for i in PITCH) - self.policy.expected[row]
        if not math.isfinite(error):
            raise ValueError("Invalid recovery pitch")
        if row == 0:
            self._fast = self._slow = error
        self._fast += _ALPHA * (error - self._fast)
        self._slow += _BETA * (self._fast - self._slow)
        delta = max(-LIMIT, min(LIMIT, GAIN / SLOW * (self._fast - self._slow)))
        # The final target can be held without a continuing sensor stream.
        remaining = STEPS - 1 - tick
        if remaining < FADE:
            delta *= 0.5 * (1 - math.cos(math.pi * remaining / FADE))
        self.peak = max(self.peak, abs(delta))
        target = self.policy.targets[row].copy()
        if self.support is not None and row < len(self.support):
            target += self.support[row]
        target[4] += delta
        target[10] += delta
        return target
