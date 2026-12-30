"""Keep the ball clear of the G1 wrist plates during pickup.

The gain uses the first 45 joint means and the nine bounded support
signals. The arm command ends before the lift command starts. Each later
head sees only the encoder history already available at its own deadline.
"""

from itertools import pairwise

import torch
from torch import nn

from . import grip_history as grip
from .ball_response import SupportFeedback, _read

LIMIT_RAD = 0.036
FULL_MM = -0.085
OFF_MM = 0.71

AIM_LIMIT_CM = 7.4
AIM_KNEE = 0.08


def aim_head(width):
    return nn.Sequential(
        nn.Linear(width, 96),
        nn.SiLU(),
        nn.Linear(96, 64),
        nn.SiLU(),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 2),
    )


def bounded_aim_cm(delta, gain):
    """Taper the correction continuously to zero as the arm pulse fades."""
    amount = gain / (AIM_KNEE + (1.0 - AIM_KNEE) * gain)
    ratio = delta.square().sum(1, keepdim=True) / AIM_LIMIT_CM**2
    return amount * delta / (1.0 + ratio).sqrt()


class PickupPulse(nn.Module):
    """A bounded arm correction with two later encoder calibrations."""

    def __init__(self, actor):
        super().__init__()
        if actor.support_window != grip.PREPARED_SUPPORT:
            raise ValueError("Pickup pulse requires the prepared support pulse")

        def parameter(*dims):
            return nn.Parameter(actor.base.new_zeros(*dims))

        width = grip.WRIST.width + SupportFeedback.MODES - 1
        self.predictor = nn.ParameterList(
            parameter(n + 1, m) for n, m in pairwise((width, 80, 80, 32, 1))
        )
        self.wave = parameter(grip.WRIST.steps, 29 - grip.WRIST.first_motor)
        # Only later windows can change following the correction.
        self.early = parameter(
            2 + 2 * grip.EARLY_WIDTH, grip.EARLY_WIDTH - grip.WRIST.width
        )
        self.launch = parameter(2 + 2 * grip.WIDTH, grip.WIDTH - grip.WRIST.width)

    def predict(self, offsets, support):
        """Read only the first three windows, even when later ones are available."""
        observed = offsets[:, : grip.WRIST.width]
        short = observed[:, : grip.PREPARED_SUPPORT.width]
        feature = torch.cat((observed, support.signals(short)), dim=1)
        for i in range(len(self.predictor) - 1):
            feature = nn.functional.silu(_read(feature, self.predictor[i]))
        return _read(feature, self.predictor[-1])

    def targets(self):
        return nn.functional.pad(self.wave, (grip.WRIST.first_motor, 0))

    def realign(self, offsets, strength, *, launch):
        """Map the current pose means to the earlier calibration frame.

        The output is rounded in the same units as the feedback port. Preserve
        the first three windows and leave an inactive shot bitwise unchanged.
        """
        weights = self.launch if launch else self.early
        return align_tail(offsets, strength, weights)

    def validate(self):
        if not torch.isfinite(self.wave).all() or self.wave.abs().max() > LIMIT_RAD:
            raise ValueError("Invalid wrist clearance pulse")


def align_tail(offsets, strength, weights, *, quantize=True):
    """Calibrate post-pickup means and optionally quantize the corrected port."""
    x = offsets * 1000.0
    features = torch.cat((strength, x, strength * x), dim=1)
    delta = _read(features, weights) * (0.001 * strength)
    tail = offsets[:, grip.WRIST.width :]
    corrected = tail - delta
    if quantize:
        corrected = (corrected / grip.RESOLUTION_RAD).round() * grip.RESOLUTION_RAD
    return torch.cat(
        (
            offsets[:, : grip.WRIST.width],
            torch.where(strength > 0, corrected, tail),
        ),
        dim=1,
    )


class WristFeedback(PickupPulse):
    """Predict the smaller of two housing gaps in millimetres."""

    def __init__(self, actor):
        super().__init__(actor)
        self.compact = None
        self.full = None

    def enable_aim(self, actor):
        """Attach optional launch heads. Older pickup policies have neither."""
        if self.compact is not None:
            return
        response = actor.ball_response
        if response is None or response.clearance is None:
            raise ValueError("Wrist aim requires the pressure and clearance readouts")
        width = 7 + response.inverse[0].in_features
        with torch.random.fork_rng(devices=[]):
            for name, size in (("compact", width), ("full", width + grip.WIDTH)):
                head = aim_head(size)
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
                setattr(
                    self,
                    name,
                    head.to(self.wave).requires_grad_(self.wave.requires_grad),
                )

    def aim_features(self, actor, raw, aligned, aim):
        """Only the target and encoders up to the launch readout are available."""
        target, encoders = aligned[:, :2], aligned[:, 2:]
        response = actor.ball_response
        offsets = encoders - actor.center
        sensed, mm, shift = response.observe(offsets)
        feature, _, _ = response.inverse_features(
            actor, target, offsets, encoders - shift, sensed, mm
        )
        plate = self.clearance(raw, actor.support_feedback)
        strength = self.strength(plate)
        margin = response.clearance(feature)
        common = torch.cat((target, aim - target, strength, plate, margin), dim=1)
        return common, feature, raw, strength

    def adjust_aim(self, actor, raw, aligned, aim):
        common, feature, encoders, strength = self.aim_features(
            actor, raw, aligned, aim
        )
        x = torch.cat((common, feature), dim=1)
        y = torch.cat((x, encoders), dim=1)
        a = bounded_aim_cm(self.compact(x), strength)
        b = bounded_aim_cm(self.full(y), strength)
        # Shrink both estimates, especially on partial pulses. The combined
        # correction is bounded by 0.78 * 7.4 cm before the normal aim clamp.
        delta = (0.5 * a + 0.5 * b) * (0.68 + 0.10 * strength) * 0.01
        target = aligned[:, :2]
        adjusted = actor.apply_correction(target, (aim - target) + delta)
        return torch.where(strength > 0, adjusted, aim)

    def clearance(self, offsets, support):
        return self.predict(offsets, support)

    @staticmethod
    def strength(mm):
        return ((OFF_MM - mm) / (OFF_MM - FULL_MM)).clamp(0, 1)

    def gain(self, offsets, support):
        return self.strength(self.clearance(offsets, support))

    def forward(self, offsets, support):
        return self.gain(offsets, support)[:, :, None] * self.targets()

    def restore(self, offsets, support, *, launch):
        return self.realign(offsets, self.gain(offsets, support), launch=launch)
