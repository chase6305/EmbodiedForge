"""Keep the shooting fingers loaded as the ball rises on the rigid G1 hand.

The support and handoff splines are part of the existing arm weights. This
module predicts a weak catch from the 52nd pose and accounts for the changed
encoder trajectories at the subsequent lift and launch decisions. It has no
access to a simulator state, measured contact forces or motor delay.
"""

import torch
from torch import nn

from . import grip_history as grip
from .ball_response import _read
from .launch_aim import CenteredAim as CenteredAim
from .launch_aim import launch_head as launch_head
from .wrist_feedback import PickupPulse, align_tail

FULL_N = 0.27
OFF_N = 0.45
CATCH_START_MM = 0.85
# Taper the correction across the approach to the visible wrist casing.
# The plate force can still be zero when the mesh is already touching.
CATCH_FULL_MM = 2.60
AIM_CM = 19.0


def catch_strength(floor_n, clearance_mm):
    """Do not close the catch while the plate avoidance pulse is active."""
    weak = ((OFF_N - floor_n) / (OFF_N - FULL_N)).clamp(0, 1)
    room = ((clearance_mm - CATCH_START_MM) / (CATCH_FULL_MM - CATCH_START_MM)).clamp(
        0, 1
    )
    return weak * room


def diagonal_strength(floor_n, clearance_mm, position_mm):
    """Taper both excessive and insufficient closure near the high diagonal.

    The affine readout estimates the two horizontal ball offsets and the
    radius deviation from the three available encoder windows. On a small
    ball in that corner, a full catch unloads the guide ring finger. No
    catch at all can unload the opposite ring finger.
    """
    dx, dy, radius = position_mm.split(1, dim=1)
    forward = ((dx - 1.82) / 0.52).clamp(0, 1)
    lateral = ((-dy - 0.73) / 0.50).clamp(0, 1)
    small = ((0.42 - radius) / 0.55).clamp(0, 1)
    weak = ((0.78 - floor_n) / 0.21).clamp(0, 1)
    clear = ((clearance_mm - 1.80) / 0.66).clamp(0, 1)
    return forward * lateral * small * weak * clear


def aim_cm(head, features):
    delta = head(features)
    return delta / (1.0 + delta.square().sum(1, keepdim=True) / AIM_CM**2).sqrt()


class HoldFeedback(PickupPulse):
    """Additional catch and launch response for a sustained two-finger lift."""

    def __init__(self, actor):
        super().__init__(actor)
        wrist = actor.wrist_feedback
        response = actor.ball_response
        if (
            wrist is None
            or wrist.compact is not None
            or actor.handoff_wave is None
            or response is None
            or response.clearance is None
            or actor.entry_wave is None
            or not actor.calibrated_rubber
        ):
            raise ValueError(
                "Hold feedback requires wrist pickup and a calibrated handoff"
            )
        # Only the final five encoder windows can change after pose 132.
        width = grip.WIDTH - grip.EARLY_WIDTH
        self.rise = nn.Parameter(self.wave.new_zeros(1 + grip.WIDTH, width))
        self.plate = nn.Parameter(torch.zeros_like(self.launch))
        self.corner = None
        self.centered = None
        self.cadence = None
        self.palm = None
        size = 13 + response.inverse[0].in_features
        with torch.random.fork_rng(devices=[]):
            for name, full in (("compact", False), ("full", True)):
                head = launch_head(size + (grip.WIDTH if full else 0), full=full)
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
                setattr(self, name, head.to(self.wave))

    def enable_centered(self):
        if self.centered is None:
            self.centered = CenteredAim(self.wave)

    def enable_corner(self):
        if self.corner is None:
            self.corner = nn.Parameter(self.wave.new_zeros(1 + grip.WRIST.width, 3))

    def enable_cadence(self):
        from .cadence_feedback import CadenceFeedback

        if self.palm is not None:
            raise ValueError("Cadence and palm feedback both change the pickup")
        if self.cadence is None:
            self.cadence = CadenceFeedback(self)

    def enable_palm(self, actor):
        from .palm_feedback import PalmFeedback

        if self.palm is None:
            self.palm = PalmFeedback(actor)

    def validate(self):
        super().validate()
        if self.cadence is not None:
            self.cadence.validate()
        if self.palm is not None:
            self.palm.validate()

    def components(self, actor, offsets):
        support = actor.support_feedback
        gap = actor.wrist_feedback.clearance(offsets, support)
        plate = actor.wrist_feedback.strength(gap)
        floor = self.predict(offsets, support)
        catch = catch_strength(floor, gap)
        amount = None
        if self.corner is not None:
            history = offsets[:, : grip.WRIST.width]
            relative = _read(history * 1000.0, self.corner)
            amount = diagonal_strength(floor, gap, relative)
            catch = catch + amount * (0.382 - catch)
        return gap, floor, plate, catch, amount

    def gains(self, actor, offsets):
        _, _, plate, catch, _ = self.components(actor, offsets)
        return plate, catch

    def command(self, actor, offsets):
        plate, catch = self.gains(actor, offsets)
        return (
            plate[:, :, None] * actor.wrist_feedback.targets()
            + catch[:, :, None] * self.targets()
        )

    def align(self, actor, offsets, *, launch):
        """Undo changes in reverse order, using only the current readout.

        Lift has not yet occurred at pose 132. At pose 212 the common
        rise has changed the final five windows. A plate correction also
        changes how the ball rolls on the loaded fingers during that rise.
        """
        plate, catch = self.gains(actor, offsets)
        if not launch:
            offsets = actor.wrist_feedback.realign(offsets, plate, launch=False)
            return self.realign(offsets, catch, launch=False)
        # The measured history is already on the sensor grid. Repeated
        # rounding inside the launch calibration can change a correction by
        # a whole microradian when the ONNX graph evaluates it in float32.
        delta = _read(offsets * 1000.0, self.rise) * 0.001
        offsets = torch.cat(
            (offsets[:, : grip.EARLY_WIDTH], offsets[:, grip.EARLY_WIDTH :] - delta),
            dim=1,
        )
        offsets = align_tail(offsets, plate, self.plate, quantize=False)
        offsets = align_tail(
            offsets, plate, actor.wrist_feedback.launch, quantize=False
        )
        return align_tail(offsets, catch, self.launch, quantize=False)

    def aim_features(self, actor, raw, aligned, aim):
        target, q = aligned[:, :2], aligned[:, 2:]
        offsets = q - actor.center
        response = actor.ball_response
        sensed, mm, shift = response.observe(offsets)
        feature, _, _ = response.inverse_features(
            actor, target, offsets, q - shift, sensed, mm
        )
        margin = response.clearance(feature)
        applied = actor.applied_aim(aim)
        common = torch.cat(
            (
                target,
                aim - target,
                margin,
                applied - aim,
                actor.entry_amount(margin),
                mm,
                applied - target,
                *self.gains(actor, raw),
            ),
            dim=1,
        )
        # Leave the rise measurements in the frame in which they were
        # observed. Earlier windows use the corresponding pickup calibration.
        history = torch.cat(
            (offsets[:, : grip.EARLY_WIDTH], raw[:, grip.EARLY_WIDTH :]), dim=1
        )
        return common, feature, history

    def adjust_aim(self, actor, raw, aligned, aim):
        common, feature, history = self.aim_features(actor, raw, aligned, aim)
        short = torch.cat((common, feature), dim=1)
        full = torch.cat((short, history), dim=1)
        delta = 0.5 * (aim_cm(self.compact, short) + aim_cm(self.full, full))
        target = aligned[:, :2]
        correction = (aim - target) + 0.01 * delta
        if self.centered is not None:
            correction = correction + self.centered(raw, target)
        return actor.apply_correction(target, correction)
