"""Distance-conditioned return to stance after the adaptive G1 shot.

The complete throw ends at motor tick 385. The two arrays below change
only the 564 constant setpoints which originally followed it. The input
is the commanded target in the robot frame. There is no simulator state,
leg velocity or delay estimate at deployment.
"""

import io
import json
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .motion import STEPS, reference, sample_vector
from .scene import DT, shot_form

START = 386
LENGTH = STEPS - START
CENTER = 2.60
SCALE = 0.60
LIMIT = 1.10
REST = 60


def return_contract():
    return dict(
        kind="g1-adaptive-arm-return-v1",
        first_tick=START,
        steps=LENGTH,
        dt=DT,
        rest_ticks=REST,
        input="target_forward_m",
        center_m=CENTER,
        scale_m=SCALE,
        clip=LIMIT,
        output="position_targets_rad",
    )


def range_gain(forward):
    # Clamp before subtraction so even a finite but out-of-range request
    # can't overflow the normalization.
    x = np.clip(forward, CENTER - LIMIT * SCALE, CENTER + LIMIT * SCALE)
    return np.clip((x - CENTER) / SCALE, -LIMIT, LIMIT)


@dataclass(frozen=True)
class ArmReturn:
    targets: np.ndarray
    slope: np.ndarray
    follow: ClassVar[None] = None

    @property
    def contract(self):
        return return_contract()

    def check(self, model):
        if shot_form(model) != "adaptive" or any(
            a.shape != (LENGTH, 29)
            or a.dtype != np.dtype("float64")
            or not np.isfinite(a).all()
            for a in (self.targets, self.slope)
        ):
            raise ValueError("Invalid adaptive arm return data")
        prior = reference(model)[1]
        if (
            not np.array_equal(self.targets[0], prior[START - 1])
            or not np.array_equal(
                prior[START - 1 :], np.broadcast_to(prior[-1], prior[START - 1 :].shape)
            )
            or np.any(self.slope[0])
            or np.any(self.slope[:, 15:])
            or np.any(self.slope[-REST:])
            or np.any(self.targets[-REST:] != self.targets[-1])
            or np.abs(self.slope).max() > 0.02
        ):
            raise ValueError("Invalid arm return transition, slope or hold")
        lo, hi = model.jnt_range[1:30].T
        # Each target and consecutive difference is affine in the clipped
        # gain. Both endpoints bound the entire interval.
        for gain in (-LIMIT, LIMIT):
            motion = self.targets + gain * self.slope
            if (
                np.any(motion < lo)
                or np.any(motion > hi)
                or np.max(np.abs(np.diff(motion, axis=0))) > 0.035
            ):
                raise ValueError("Arm return exceeds joint or step limits")

    def apply(self, model, commands, target):
        self.check(model)
        if commands.shape != (STEPS, model.nu):
            raise ValueError("Expected the original motor schedule")
        gain = range_gain(sample_vector(target, 2, "target")[0])
        commands[START:] = self.targets + gain * self.slope

    def payload(self, checkpoint_sha256):
        data = io.BytesIO()
        np.savez_compressed(
            data,
            targets=self.targets,
            slope=self.slope,
            checkpoint_sha256=checkpoint_sha256,
            contract=json.dumps(self.contract, sort_keys=True),
        )
        return data.getvalue()

    @classmethod
    def load(cls, payload, model, checkpoint_sha256):
        with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
            if (
                set(arrays.files)
                != {"targets", "slope", "checkpoint_sha256", "contract"}
                or not checkpoint_sha256
                or arrays["checkpoint_sha256"].item() != checkpoint_sha256
                or json.loads(arrays["contract"].item()) != return_contract()
            ):
                raise ValueError("Incompatible arm return checkpoint or contract")
            result = cls(arrays["targets"], arrays["slope"])
        result.check(model)
        result.targets.flags.writeable = False
        result.slope.flags.writeable = False
        return result
