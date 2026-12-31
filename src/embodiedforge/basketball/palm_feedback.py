"""Causal arm corrections for the fixed G1 palm and thumb.

Keep the original four decisions. Estimate a safe pickup strength at pose
52. Recalibrate the two later readings after the altered wrist motion and
apply the rise and release pulses in motor time. No teacher inputs such as
ball pose, contact force, actuator delay or solver settings are exposed.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import grip_history as grip
from .ball_response import _read
from .launch_aim import CenteredAim, launch_head
from .motion import CUP_END
from .recovery import LIMIT as RECOVERY_LIMIT
from .recovery import PITCH

ARM = 15
SHOOTING_ARM = 22
WITHDRAW = 242
STOP = 286
MODES = 64
FLAGS = 6
ARC_ONSET_MM = 27.0
ARC_SPAN_MM = 19.0
FIRST = grip.WRIST.width
SCALE = 1.0 / grip.RESOLUTION_RAD


def unit(v):
    return v.clamp(0, 1)


def bounded_cm(delta, limit):
    """Keep the linear interior of the calibrated correction in centimetres."""
    ratio = delta.square().sum(1, keepdim=True) / (limit * limit)
    return delta / ratio.clamp_min(1.0).sqrt()


class HandLoadFeedback(nn.Module):
    """Choose a wrist, lift or release adjustment from the first three windows.

    A single affine map estimates reset displacement and radius in millimetres
    and queue length in motor steps. Competing corrections to the same wrist,
    lift or stance use disjoint ranges. The low arc adjustment can coincide
    with the small ball push. Only release corrections use the target.
    """

    def __init__(self, like):
        super().__init__()

        def weight(*shape):
            return nn.Parameter(like.new_zeros(*shape))

        self.sense = weight(1 + FIRST, 5)
        self.wrist = weight(grip.WRIST.steps, 29 - ARM)
        self.guard = weight(grip.WRIST.steps, 29 - ARM)
        self.align = weight(2 + grip.EARLY_WIDTH, grip.EARLY_WIDTH - FIRST)
        self.middle = weight(grip.LIFT.steps, 29 - ARM)
        self.index = weight(grip.LIFT.steps, 29 - ARM)
        self.push = weight(STOP - grip.START, 29 - SHOOTING_ARM)
        self.loft = weight(STOP - grip.START, 29 - SHOOTING_ARM)
        self.stance = weight(CUP_END - grip.RECOVERY, len(PITCH))
        self.high_stance = weight(CUP_END - grip.RECOVERY, len(PITCH))
        self.register_buffer(
            "pitch_axes",
            torch.eye(29, dtype=like.dtype, device=like.device)[list(PITCH)],
            persistent=False,
        )

    def cues(self, raw):
        return _read(raw[:, :FIRST] * 1000.0, self.sense).split(1, dim=1)

    def wrist_gain(self, raw):
        _, y, z, radius, delay = self.cues(raw)
        return (
            unit((radius - 0.81) / 0.40)
            * unit((y - 0.75) / 0.85)
            * unit((z - 0.81) / 0.67)
            * unit((6.0 - delay) / 2.0)
        )

    def guard_gain(self, raw):
        x, y, z, radius, delay = self.cues(raw)
        return (
            unit((-x - 1.36) / 0.82)
            * unit((y - 0.26) / 0.73)
            * unit((radius - 0.33) / 0.64)
            * unit((delay - 7.64) / 1.49)
            * unit((1.68 - z) / 0.98)
        )

    def early_reading(self, parent, raw):
        """Reconstruct the lift measurements after the wrist clearance pulse.

        Keep the first decision and the launch-only measurements intact.
        For an inactive gate avoid rounding even off-grid Torch inputs.
        """
        prefix = raw[:, : grip.EARLY_WIDTH]
        h = self.guard_gain(prefix)
        delta = h * (
            self.align[:1] + h * self.align[1:2] + (prefix * 1000.0) @ self.align[2:]
        )
        corrected = torch.where(h > 0.0, parent.calibrated(prefix, delta), prefix)
        return torch.cat((corrected, raw[:, grip.EARLY_WIDTH :]), 1)

    def lift_gains(self, raw):
        x, y, _, radius, delay = self.cues(raw)
        middle = (
            unit((-x - 1.05) / 0.62)
            * unit((y + 0.234) / 0.47)
            * unit((delay - 6.86) / 1.47)
        )
        index = (
            unit((x - 1.16) / 1.17)
            * unit((0.025 - y) / 0.87)
            * unit((radius - 0.64) / 0.52)
            * unit((5.0 - delay) / 2.6)
        )
        return middle, index

    def release_gain(self, raw, target):
        x, y, _, radius, _ = self.cues(raw)
        distance = target[:, :1]
        return (
            unit((-x - 0.99) / 0.92)
            * unit((-y - 0.50) / 0.56)
            * unit((0.18 - radius) / 0.92)
            * unit((distance - 2.24) / 0.29)
            * unit((3.181 - distance) / 0.265)
        )

    def stance_gain(self, raw, target):
        x, y, _, radius, delay = self.cues(raw)
        distance = target[:, :1]
        return (
            unit((-x - 0.94) / 0.83)
            * unit((y + 0.12) / 0.76)
            * unit((radius - 0.61) / 0.65)
            * unit((delay - 7.24) / 1.28)
            * unit((distance - 2.16) / 0.27)
            * unit((2.96 - distance) / 0.24)
        )

    def loft_gain(self, raw, target):
        """Fade the low-arc correction before long-shot wrist effort peaks."""
        _, _, z, radius, delay = self.cues(raw)
        return (
            unit((-z - 0.75) / 1.15)
            * unit((-0.42 - radius) / 0.88)
            * unit((delay - 7.20) / 2.18)
            * (0.55 + 0.45 * unit((2.48 - target[:, :1]) / 0.24))
            * unit((3.12 - target[:, :1]) / 0.22)
        )

    @staticmethod
    def arm_wave(pulse):
        return F.pad(pulse, (SHOOTING_ARM, 0, 0, CUP_END - STOP))

    def leg_wave(self, pulse):
        # The six pitch drives start after the last measured hand contact.
        # The shoulder and wrist still have active commands on those ticks.
        return F.pad(pulse @ self.pitch_axes, (0, 0, grip.RECOVERY - grip.START, 0))

    def release_wave(self):
        return self.arm_wave(self.push) + self.leg_wave(self.stance)

    def release_delta(self, raw, target):
        push = self.release_gain(raw, target)[:, :, None] * self.release_wave()
        legs = self.stance_gain(raw, target)[:, :, None] * self.leg_wave(
            self.high_stance
        )
        loft = self.loft_gain(raw, target)[:, :, None] * self.arm_wave(self.loft)
        return push + legs + loft

    def release_bounds(self):
        # The two stance gates require disjoint radius ranges. The second
        # wave only has leg entries, so min/max also bounds the small-ball arm.
        push = self.release_wave()
        legs = self.leg_wave(self.high_stance)
        loft = self.arm_wave(self.loft)
        low = torch.minimum(push, legs).clamp_max(0) + loft.clamp_max(0)
        high = torch.maximum(push, legs).clamp_min(0) + loft.clamp_min(0)
        return low, high

    def validate(self, parent):
        if not torch.isfinite(self.sense).all() or not torch.isfinite(self.align).all():
            raise ValueError("Invalid hand load estimator")

        def check(v, limit):
            if not torch.isfinite(v).all() or v.abs().max() > limit:
                raise ValueError("Invalid hand load motor pulse")

        for v in (self.stance, self.high_stance):
            check(v, RECOVERY_LIMIT)
        for v in (self.wrist, self.guard):
            check(v, 0.040)
            check(parent.palm + v, 0.040)
            check(parent.high + v, 0.036)
        # Middle and index require opposite signs of x. The four arm
        # corrections at release may add, so check their full envelope.
        for v in (self.middle, self.index):
            check(parent.lift + v, 0.050)
        lo = hi = parent.push
        for v in (parent.reach, parent.arc, self.push, self.loft):
            lo = lo + v.clamp_max(0)
            hi = hi + v.clamp_min(0)
        check(lo, 0.050)
        check(hi, 0.050)


class PalmFeedback(nn.Module):
    """Bound the additional motor targets independently of the learned readouts."""

    def __init__(self, actor):
        super().__init__()
        hold = actor.hold_feedback
        if hold is None or hold.corner is None or hold.cadence is not None:
            raise ValueError("Palm pickup requires a native continuous hold controller")

        def weight(*shape):
            return nn.Parameter(actor.base.new_zeros(*shape))

        self.sense = weight(1 + FIRST, 2)
        self.palm = weight(grip.WRIST.steps, 29 - ARM)
        self.high = weight(grip.WRIST.steps, 29 - ARM)
        self.lift = weight(grip.LIFT.steps, 29 - ARM)
        self.early = weight(2 + grip.EARLY_WIDTH, grip.EARLY_WIDTH - FIRST)
        self.origin = weight(1, grip.WIDTH)
        self.projection = weight(grip.WIDTH, MODES)
        self.restore = weight(1 + grip.WIDTH + FLAGS * (1 + MODES), grip.WIDTH - FIRST)
        self.guide = weight(STOP - WITHDRAW, SHOOTING_ARM - ARM)
        self.push = weight(STOP - grip.START, 29 - SHOOTING_ARM)
        self.reach = weight(STOP - grip.START, 29 - SHOOTING_ARM)
        self.arc = weight(STOP - grip.START, 29 - SHOOTING_ARM)
        self.centered = None
        self.direct = None
        self.load = None
        self.avoidance = None
        # CalibratedShot zeros the policy centre at export. Retain the
        # integer reference so the next physical sensor port can be emulated.
        self.register_buffer(
            "reference_codes", (actor.center * SCALE).round(), persistent=False
        )
        width = 16 + actor.ball_response.inverse[0].in_features
        with torch.random.fork_rng(devices=[]):
            self.clearance = nn.Sequential(
                nn.Linear(width + grip.WIDTH, 96),
                nn.SiLU(),
                nn.Linear(96, 72),
                nn.SiLU(),
                nn.Linear(72, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            ).to(self.palm)
            nn.init.zeros_(self.clearance[-1].weight)
            nn.init.constant_(self.clearance[-1].bias, ARC_ONSET_MM)
            for key, full in (("compact", False), ("full", True)):
                size = width + (grip.WIDTH if full else 0)
                head = launch_head(size, full=full)
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
                setattr(self, key, head.to(self.palm))

    def enable_avoidance(self, actor):
        from .wrist_clearance import WristClearance

        if self.load is None:
            raise ValueError("Wrist avoidance requires calibrated fingertip loads")
        if self.avoidance is None:
            self.avoidance = WristClearance(actor)

    def enable_load(self):
        if self.load is None:
            self.load = HandLoadFeedback(self.palm)

    def enable_direct(self):
        if self.direct is None:
            with torch.random.fork_rng(devices=[]):
                self.direct = launch_head(self.full[0].in_features, full=True).to(
                    self.palm
                )

    def correction_cm(self, short, full, target, prior):
        compact = bounded_cm(self.compact(short), 24.0)
        residual = bounded_cm(self.full(full), 24.0)
        if self.direct is None:
            return 0.5 * (compact + residual)
        # This third estimate predicts the offset from the requested target
        # and must enter the same frame as the two teacher corrections.
        total = bounded_cm(self.direct(full), 45.0)
        adjusted = total - 100.0 * (prior - target)
        return 0.25 * compact + 0.375 * (residual + adjusted)

    def enable_centered(self):
        if self.centered is None:
            self.centered = CenteredAim(self.palm)

    def validate(self):
        for v, limit in (
            (self.palm, 0.040),
            (self.high, 0.036),
            (self.lift, 0.05),
            (self.guide, 0.04),
            (self.push, 0.05),
            (self.push + self.reach, 0.05),
            (self.push + self.arc, 0.05),
            (self.push + self.reach + self.arc, 0.05),
        ):
            if not torch.isfinite(v).all() or v.abs().max() > limit:
                raise ValueError("Invalid palm motor pulse")
        if self.load is not None:
            self.load.validate(self)
        if self.avoidance is not None:
            self.avoidance.validate()

    def gains(self, actor, raw):
        early = raw[:, :FIRST]
        response, radius = _read(early * 1000.0, self.sense).split(1, dim=1)
        gap, floor, plate, _, _ = actor.hold_feedback.components(actor, early)
        high = (
            unit((radius - 0.78) / 0.46)
            * unit((0.88 - floor) / 0.35)
            * unit((gap - 1.49) / 0.55)
        )
        extra = (((0.844 - gap) / 0.952).clamp(0, 0.22) - plate).clamp_min(0.0)
        close = (
            unit((gap - 1.48) / 1.37)
            * unit((floor - 0.28) / 0.78)
            * unit((0.58 - response) / 0.17)
            * (1.0 - high)
        )
        return close, high, extra

    def wrist_delta(self, actor, raw, previous):
        close, high, extra = self.gains(actor, raw)
        pulse = previous + high[:, :, None] * F.pad(self.high, (ARM, 0))
        pulse = pulse + extra[:, :, None] * actor.wrist_feedback.targets()
        pulse = pulse + close[:, :, None] * F.pad(self.palm, (ARM, 0))
        if self.load is None:
            return pulse
        # Each pulse was fitted on the previous float32 controller output.
        delta = self.load.wrist_gain(raw)[:, :, None] * self.load.wrist
        delta = delta + self.load.guard_gain(raw)[:, :, None] * self.load.guard
        result = pulse.float().to(pulse.dtype) + F.pad(delta, (ARM, 0))
        if self.avoidance is not None:
            # Apply the correction at the original float32 motor port.
            extra = self.avoidance.wrist_delta(raw)
            result = (result.float() + extra.float()).to(result.dtype)
        return result

    def wrist_bounds(self, actor):
        # Original plate + extra is in [0,1], and vanishes before the
        # catch starts. The two additional gains add up to at most one.
        plate = actor.wrist_feedback.targets()
        catch = actor.hold_feedback.targets()
        low = F.pad(torch.minimum(self.palm, self.high).clamp_max(0), (ARM, 0))
        high = F.pad(torch.maximum(self.palm, self.high).clamp_min(0), (ARM, 0))
        low = torch.minimum(plate, catch.clamp_max(0) + low)
        high = torch.maximum(plate, catch.clamp_min(0) + high)
        if self.load is not None:
            pulse = F.pad(self.load.wrist, (ARM, 0))
            guard = F.pad(self.load.guard, (ARM, 0))
            low = low + torch.minimum(pulse, guard).clamp_max(0)
            high = high + torch.maximum(pulse, guard).clamp_min(0)
        if self.avoidance is not None:
            wave = self.avoidance.wrist_wave()
            low = low + wave.clamp_max(0)
            high = high + wave.clamp_min(0)
        return low, high

    def lift_wave(self):
        return F.pad(self.lift, (ARM, 0))

    def lift_bounds(self):
        base = self.lift_wave()
        if self.load is None:
            return base, base
        low = torch.minimum(self.load.middle, self.load.index).clamp_max(0)
        high = torch.maximum(self.load.middle, self.load.index).clamp_min(0)
        lo, hi = base + F.pad(low, (ARM, 0)), base + F.pad(high, (ARM, 0))
        if self.avoidance is not None and self.avoidance.overlap is not None:
            wave = self.avoidance.overlap_wave()
            lo = lo + wave.clamp_max(0)
            hi = hi + wave.clamp_min(0)
        return lo, hi

    def lift_delta(self, raw, previous):
        pulse = previous + self.lift_wave()
        if self.load is None:
            return pulse
        middle, index = self.load.lift_gains(raw)
        delta = (
            middle[:, :, None] * self.load.middle + index[:, :, None] * self.load.index
        )
        result = pulse.float().to(pulse.dtype) + F.pad(delta, (ARM, 0))
        if self.avoidance is not None and self.avoidance.overlap is not None:
            gain = self.load.wrist_gain(raw)
            result = result + gain[:, :, None] * self.avoidance.overlap_wave()
        return result

    def calibrated(self, raw, delta):
        """Quantize corrected measurements once at the existing float port.

        Only windows collected after the wrist decision can change. Match
        the float32 absolute readings and convert back to relative codes.
        """
        tail = raw[:, FIRST:] - delta.clamp(-60.0, 60.0) * 0.001
        codes = self.reference_codes[:, FIRST : raw.shape[1]]
        measured = ((tail + codes * grip.RESOLUTION_RAD).float() * SCALE).round()
        x = (measured.to(raw.dtype) - codes) * grip.RESOLUTION_RAD
        return torch.cat((raw[:, :FIRST], x), 1)

    def lift_reading(self, actor, raw):
        if self.avoidance is not None:
            raw = self.avoidance.pickup_reading(self, raw, launch=False)
        if self.load is not None:
            raw = self.load.early_reading(self, raw)
        close, _, _ = self.gains(actor, raw)
        delta = close * (
            self.early[:1] + close * self.early[1:2] + (raw * 1000.0) @ self.early[2:]
        )
        return self.calibrated(raw, delta)

    def pickup_ports(self, actor, teacher, precise, angles):
        """Keep the same rounding points as the two separate training controllers."""
        wrist = teacher.hold_feedback.command(teacher, angles[:, :FIRST])
        wrist = self.wrist_delta(actor, precise[:, :FIRST], wrist.double())
        restored = self.lift_reading(actor, precise[:, : grip.EARLY_WIDTH])
        offsets = (restored * SCALE).round().float() * grip.RESOLUTION_RAD
        offsets = teacher.hold_feedback.align(teacher, offsets, launch=False)
        lift = self.lift_delta(
            precise[:, :FIRST], teacher.lift_feedback(offsets).double()
        )
        return lift.float(), wrist.float()

    def launch_reading(self, raw, gains):
        close, high, extra = gains
        flags = torch.cat(
            (close, high, extra, close.square(), high.square(), close * high), 1
        )
        x = (raw - self.origin) * 1000.0
        projection = x @ self.projection
        products = (flags[:, :, None] * projection[:, None, :]).flatten(1)
        delta = _read(torch.cat((x, flags, products), 1), self.restore)
        return self.calibrated(raw, delta)

    def release_wave(self, pulse):
        guide = F.pad(
            self.guide, (ARM, 29 - SHOOTING_ARM, WITHDRAW - grip.START, CUP_END - STOP)
        )
        return guide + F.pad(pulse, (SHOOTING_ARM, 0, 0, CUP_END - STOP))

    def release_bounds(self):
        # The two gains may both be active. Bound all four corners,
        # including combinations not seen during fitting.
        lo = self.push + self.reach.clamp_max(0) + self.arc.clamp_max(0)
        hi = self.push + self.reach.clamp_min(0) + self.arc.clamp_min(0)
        lo, hi = self.release_wave(lo), self.release_wave(hi)
        if self.load is not None:
            lower, upper = self.load.release_bounds()
            lo = lo + lower
            hi = hi + upper
        if self.avoidance is not None and self.avoidance.release is not None:
            lower, upper = self.avoidance.release.bounds()
            lo, hi = lo + lower, hi + upper
        return lo, hi

    def arc_gain(self, features):
        """Estimate the front rim margin of a centred arc, in millimetres."""
        return unit((ARC_ONSET_MM - self.clearance(features)) / ARC_SPAN_MM)

    def aim_context(self, actor, observation):
        """Share the exact inference path with the training-only calibration."""
        target = observation[:, :2]
        raw = observation[:, 2:] - actor.center
        if self.avoidance is not None:
            raw = self.avoidance.pickup_reading(self, raw, launch=True)
        original = raw
        if self.avoidance is not None:
            raw = self.avoidance.launch_reading(self, raw)
        if self.load is not None:
            raw = self.load.early_reading(self, raw)
        gains = self.gains(actor, raw)
        restored = self.launch_reading(raw, gains)
        aligned = actor.launch_observation(
            torch.cat((target, actor.center + restored), 1)
        )
        hold = actor.hold_feedback
        prior = hold.adjust_aim(actor, restored, aligned, actor.corrected_aim(aligned))
        common, features, _ = hold.aim_features(actor, restored, aligned, prior)
        short = torch.cat((common, *gains, features), 1)
        full = torch.cat((short, raw), 1)
        desired = prior + 0.01 * self.correction_cm(short, full, target, prior)
        if self.centered is not None:
            desired = desired + self.centered(raw, target)
        if self.avoidance is not None and self.avoidance.aim is not None:
            desired = desired + self.avoidance.aim_delta(self, original, target)
        return target, original, raw, aligned, prior, full, desired

    def forward(self, actor, observation):
        target, original, raw, aligned, prior, full, desired = self.aim_context(
            actor, observation
        )
        if self.avoidance is not None and self.avoidance.retreat_cm is not None:
            desired = self.avoidance.limit_retreat(target, prior, desired)
        aim = actor.apply_correction(target, desired - target)
        excess = desired[:, :1] - actor.applied_aim(aim)[:, :1]
        wave = self.push + unit(excess / 0.1)[:, :, None] * self.reach
        wave = wave + self.arc_gain(full)[:, :, None] * self.arc
        command = actor.commands_for_aim(aligned, aim) + self.release_wave(wave)
        if self.load is None:
            return command
        pulse = self.load.release_delta(raw, target)
        if self.avoidance is not None and self.avoidance.release is not None:
            pulse = pulse + self.avoidance.release(original)
        return command.float().to(command.dtype) + pulse
