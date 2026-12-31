"""Causal wrist clearance correction for the G1 prepared support controller.

The first decision sees two encoder windows. The next decision adds a
smooth fraction of the same waveform after the third window. The launch
calibration operates on later windows and never feeds back into pickup.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import grip_history as grip
from .motion import CUP_END

SUPPORT = grip.PREPARED_SUPPORT
WRIST = grip.WRIST
FIRST = 46
CARRY_START = 58
CARRY_STOP = 164
ARM = WRIST.first_motor
WIDTH = 29 - ARM
DURATION = WRIST.stop - FIRST
FEATURES = 5 + 2 * grip.WIDTH
AIM_WIDTH = 2 + 6 + 5 + grip.WIDTH


PUSH_START = 22
PUSH_STEPS = 20
OVERLAP_FIRST = grip.READOUT + 1
OVERLAP_STEPS = grip.START - OVERLAP_FIRST - 1


class ReleaseLoad(nn.Module):
    """Interpolate two right-arm pulses from the measured pre-release windows.

    The readout estimates a normalized load. Its only inputs are the 195
    measured angles relative to the same microradian reference as the actor.
    """

    def __init__(self, like):
        super().__init__()
        self.estimate = nn.Parameter(like.new_zeros(grip.WIDTH + 1, 1))
        self.pulses = nn.Parameter(like.new_zeros(2, PUSH_STEPS, 29 - PUSH_START))

    def gain(self, raw):
        score = self.estimate[:1] + (1000.0 * raw) @ self.estimate[1:]
        return ((score + 0.10) / 0.75).clamp(0.0, 1.0)

    def forward(self, raw):
        amount = self.gain(raw)[:, :, None]
        pulse = self.pulses[0] + amount * (self.pulses[1] - self.pulses[0])
        return self.pad(pulse)

    def pad(self, pulse):
        return F.pad(pulse, (PUSH_START, 0, 0, CUP_END - grip.START - PUSH_STEPS))

    def bounds(self):
        return (
            self.pad(torch.minimum(self.pulses[0], self.pulses[1])),
            self.pad(torch.maximum(self.pulses[0], self.pulses[1])),
        )

    def validate(self):
        if self.pulses.abs().max() > 0.024 or torch.count_nonzero(
            self.pulses[:, :, 26 - PUSH_START]
        ):
            raise ValueError("Invalid right-arm release pulse")


def aim_head():
    """Predict a bounded change to the target in centimetres."""
    return nn.Sequential(
        nn.Linear(AIM_WIDTH, 112),
        nn.SiLU(),
        nn.Linear(112, 88),
        nn.SiLU(),
        nn.Linear(88, 44),
        nn.SiLU(),
        nn.Linear(44, 2),
    )


def forecast(width):
    """Build a three-output regressor for the measured pickup prefix."""
    return nn.Sequential(
        nn.Linear(width, 80),
        nn.SiLU(),
        nn.Linear(80, 64),
        nn.SiLU(),
        nn.Linear(64, 24),
        nn.SiLU(),
        nn.Linear(24, 3),
    )


DELAY_START = SUPPORT.feedback_start
DELAY_STOP = 170


class PickupPulse(nn.Module):
    """An arm command and the two encoder corrections fitted to its motion."""

    def __init__(self, like):
        super().__init__()

        def calibration(width):
            return nn.Parameter(like.new_zeros(width + 1, width - WRIST.width))

        self.pulse = nn.Parameter(like.new_zeros(DELAY_STOP - DELAY_START, WIDTH))
        self.lift = calibration(grip.EARLY_WIDTH)
        self.launch = calibration(grip.WIDTH)

    def wave(self):
        return F.pad(
            self.pulse, (ARM, 0, DELAY_START - SUPPORT.start, SUPPORT.stop - DELAY_STOP)
        )

    def displacement(self, codes, launch):
        weights = self.launch if launch else self.lift
        return weights[:1] + (codes / 1000.0) @ weights[1:]


class DelayedPickup(PickupPulse):
    """Adjust the approach from the first two windows of encoder means.

    A long estimated queue calls for early wrist clearance. Shorter queues
    use a smaller correction for a narrow approach or to redistribute the
    fingertip loads when clearance permits. Each pulse has separate lift
    and launch maps. The lift cannot see the launch measurements.
    """

    def __init__(self, like):
        super().__init__(like)
        self.pressure = None
        self.near = None

    def enable_near(self):
        if self.near is None:
            self.near = PickupPulse(self.pulse)

    def enable_pressure(self):
        if self.pressure is None:
            self.pressure = PickupPulse(self.pulse)

    @staticmethod
    def gain(estimate):
        # Integer coefficients keep the exported thresholds exact in float32.
        return ((estimate * 100.0 - 934.0) / 26.0).clamp(0.0, 1.0)

    @staticmethod
    def pressure_gain(gain, gap):
        return (1.0 - gain) * ((gap * 100.0 - 261.0) / 25.0).clamp(0.0, 1.0)

    @staticmethod
    def near_gain(estimate, gap):
        # Add wrist clearance for intermediate queues on a close approach.
        scale = estimate * 100.0
        start = ((scale - 560.0) / 32.0).clamp(0.0, 1.0)
        stop = ((934.0 - scale) / 28.0).clamp(0.0, 1.0)
        return start * stop * ((110.0 - gap * 100.0) / 49.0).clamp(0.0, 1.0)

    def adjustments(self, estimate, gap, gain):
        if gap is None and (self.pressure is not None or self.near is not None):
            raise ValueError("Missing wrist forecast")
        parts = []
        if self.pressure is not None:
            parts.append((self.pressure, self.pressure_gain(gain, gap)))
        if self.near is not None:
            parts.append((self.near, self.near_gain(estimate, gap)))
        return parts

    def correction(self, estimate, gap):
        g = self.gain(estimate)
        wave = g[:, :, None] * self.wave()
        for pulse, h in self.adjustments(estimate, gap, g):
            wave = wave + h[:, :, None] * pulse.wave()
        return wave

    def bounds(self):
        # The short pulses have disjoint clearance bands. The near
        # pulse reaches zero before the long-queue pulse starts. All
        # coefficients are nonnegative and their sum is at most one.
        lo = hi = self.wave()
        for part in (self.pressure, self.near):
            if part is None:
                continue
            other = part.wave()
            lo, hi = torch.minimum(lo, other), torch.maximum(hi, other)
        return lo.clamp_max(0), hi.clamp_min(0)

    def reading(self, palm, raw, estimate, *, launch, gap=None):
        g = self.gain(estimate)
        # Exporters can encode constants such as 1e-6 through float32. At
        # absolute joint angles even this error can flip a microradian code.
        # Rebuild the absolute reading in codes, then divide once.
        units = 1.0 / grip.RESOLUTION_RAD
        codes = (raw * units).round()
        offset = g * self.displacement(codes, launch)
        for pulse, h in self.adjustments(estimate, gap, g):
            offset = offset + h * pulse.displacement(codes, launch)
            g = g + h
        ref = palm.reference_codes[:, WRIST.width : raw.shape[1]]
        tail = codes[:, WRIST.width :] + ref - offset.clamp(-3.0, 3.0) * 1000.0
        measured = ((tail / units).float() * units).round()
        aligned = (measured.to(raw.dtype) - ref) * grip.RESOLUTION_RAD
        restored = torch.cat((raw[:, : WRIST.width], aligned), dim=1)
        return torch.where(g > 0, restored, raw)

    def validate(self):
        if (
            self.pulse.abs().max() > 0.04
            or torch.count_nonzero(self.pulse[0])
            or torch.count_nonzero(self.pulse[-6:])
        ):
            raise ValueError("Invalid long-queue arm pulse")
        for part in (self.pressure, self.near):
            if part is None:
                continue
            w = part.pulse
            if (
                w.abs().max() > 0.0084
                or torch.count_nonzero(w[: 57 - DELAY_START])
                or torch.count_nonzero(w[162 - DELAY_START :])
            ):
                raise ValueError("Invalid pickup pressure pulse")


class WristClearance(nn.Module):
    def __init__(self, actor):
        super().__init__()
        if actor.support_window != SUPPORT:
            raise ValueError("Expected the prepared G1 support window")
        with torch.random.fork_rng(devices=[]):
            self.initial = forecast(SUPPORT.width).to(actor.base)
            self.refined = forecast(WRIST.width).to(actor.base)
            self.reserve = forecast(SUPPORT.width).to(actor.base)
        self.aim = None
        self.register_parameter("margin_mm", None)
        self.register_parameter("retreat_cm", None)
        self.register_parameter("overlap", None)
        self.release = None
        self.delayed = None
        self.queue = nn.Parameter(actor.base.new_zeros(SUPPORT.width + 1, 1))
        self.pulse = nn.Parameter(actor.base.new_zeros(DURATION, WIDTH))
        self.carry = nn.Parameter(actor.base.new_zeros(CARRY_STOP - CARRY_START, WIDTH))
        self.alignment = nn.Parameter(
            actor.base.new_zeros(FEATURES, grip.WIDTH - WRIST.width)
        )
        u = (
            torch.arange(WRIST.steps, device=actor.base.device, dtype=actor.base.dtype)
            / 9
        ).clamp(0, 1)
        self.register_buffer(
            "rise", (u.square() * (3.0 - 2.0 * u))[:, None], persistent=False
        )

    def enable_delayed(self):
        if self.delayed is None:
            self.delayed = DelayedPickup(self.pulse)

    def enable_margin(self):
        if self.margin_mm is None:
            self.margin_mm = nn.Parameter(
                self.pulse.new_full((1,), 0.90), requires_grad=False
            )

    def protection(self, gap, gain):
        """Start a gentler approach at the outer edge of the forecast band."""
        if self.margin_mm is None:
            return gain
        return torch.maximum(gain, (self.margin_mm - gap).clamp(0.0, 1.0))

    def enable_overlap(self):
        if self.overlap is None:
            self.overlap = nn.Parameter(
                self.pulse.new_zeros(OVERLAP_STEPS, 29 - PUSH_START)
            )

    def overlap_wave(self):
        """Six right arm commands between encoder readout and launch."""
        return F.pad(self.overlap, (PUSH_START, 0, OVERLAP_FIRST - grip.LIFT.start, 1))

    def enable_release(self):
        if self.release is None:
            self.release = ReleaseLoad(self.pulse)

    def enable_aim(self):
        if self.aim is None:
            with torch.random.fork_rng(devices=[]):
                self.aim = aim_head().to(self.pulse)
            with torch.no_grad():
                self.aim[-1].weight.zero_()
                self.aim[-1].bias.zero_()

    def enable_retreat_limit(self):
        if self.aim is None:
            raise ValueError("A longitudinal limit requires an aim correction")
        if self.retreat_cm is None:
            self.retreat_cm = nn.Parameter(
                self.pulse.new_full((1,), 12.0), requires_grad=False
            )

    @staticmethod
    def retreat(target, prior, desired):
        """Longitudinal rollback in cm relative to the previous aim estimate.

        Charge an additional quarter of the forward correction to reduce
        the allowable rollback near the long end of the fitted range.
        """
        return 100 * (prior[:, :1] - desired[:, :1]) + 25 * (
            prior[:, :1] - target[:, :1]
        )

    def limit_retreat(self, target, prior, desired):
        extra = (self.retreat(target, prior, desired) - self.retreat_cm).clamp(0.0, 4.0)
        return torch.cat((desired[:, :1] + 0.01 * extra, desired[:, 1:]), 1)

    def aim_inputs(self, palm, raw, target):
        """Use the original readings, before either history reconstruction."""
        x = 1000.0 * raw
        gap = self.initial(x[:, : SUPPORT.width])[:, :1]
        refined = self.refined(x[:, : WRIST.width])[:, :1]
        a, b = self.gains(raw)
        c = self.carry_gain(raw, gap)
        return torch.cat(
            (target, a, b, c, gap, refined, (a + b).square(), *palm.load.cues(raw), x),
            dim=1,
        )

    def aim_delta(self, palm, raw, target):
        cm = self.aim(self.aim_inputs(palm, raw, target))
        return 0.01 * torch.cat(
            (cm[:, :1].clamp(-6.9, 6.9), cm[:, 1:].clamp(-2.8, 2.8)), dim=1
        )

    def validate(self):
        if not all(torch.isfinite(p).all() for p in self.parameters()):
            raise ValueError("Nonfinite clearance parameters")
        if self.margin_mm is not None and not 0.55 <= self.margin_mm.item() <= 1.1:
            raise ValueError("Invalid clearance margin")
        if self.release is not None:
            self.release.validate()
        if self.delayed is not None:
            self.delayed.validate()
        if self.retreat_cm is not None and (
            self.aim is None or not 0 < self.retreat_cm.item() <= 40
        ):
            raise ValueError("Invalid longitudinal retreat limit")
        if self.overlap is not None and (
            self.overlap.abs().max() > 0.024
            or torch.count_nonzero(self.overlap[:, [24 - PUSH_START, 26 - PUSH_START]])
        ):
            raise ValueError("Invalid lift handoff pulse")
        if self.pulse.abs().max() > 0.04 or torch.count_nonzero(self.pulse[[0, -1]]):
            raise ValueError("Invalid wrist clearance pulse")
        if self.carry.abs().max() > 0.012 or torch.count_nonzero(self.carry[[0, -1]]):
            raise ValueError("Invalid finger support pulse")

    def queue_ticks(self, raw):
        x = 1000.0 * raw[:, : SUPPORT.width]
        return x @ self.queue[1:] + self.queue[:1]

    def initial_estimate(self, raw):
        x = 1000.0 * raw[:, : SUPPORT.width]
        # Estimate queue length from the same readings as the first forecast.
        delay = x @ self.queue[1:] + self.queue[:1]
        late = ((delay - 7.28) / 0.76).clamp(0.0, 1.0)
        return self.initial(x)[:, :1], late

    def initial_gain(self, raw):
        gap, late = self.initial_estimate(raw)
        return self.protection(gap, ((0.55 - gap) / 0.51).clamp(0.0, 1.0)), late

    def carry_gain(self, raw, gap):
        # Leave pickups close to the wrist entirely to the clearance pulse.
        room = ((gap - 1.1) / 0.48).clamp(0.0, 1.0)
        score = self.reserve(1000.0 * raw[:, : SUPPORT.width])
        fingers = (score[:, :1] - 0.09) / 0.25
        wrist = (score[:, 1:2] - 0.5) / 0.28
        return room * torch.maximum(fingers, wrist).clamp(0.0, 1.0)

    def gains(self, raw):
        first, late = self.initial_gain(raw)
        gap = self.refined(1000.0 * raw[:, : WRIST.width])[:, :1]
        second = self.protection(gap, ((0.45 - gap) / 0.352).clamp(0.0, 1.0))
        remaining = second * (1.0 - first)
        return first * late, remaining * late

    def support_wave(self):
        return F.pad(
            self.pulse, (ARM, 0, FIRST - SUPPORT.start, SUPPORT.stop - WRIST.stop)
        )

    def carry_wave(self):
        return F.pad(
            self.carry, (ARM, 0, CARRY_START - SUPPORT.start, SUPPORT.stop - CARRY_STOP)
        )

    def wrist_wave(self):
        return F.pad(self.pulse[WRIST.start - FIRST :] * self.rise, (ARM, 0))

    def pickup_estimate(self, raw):
        """Use identical integer readings and units at all three decision points."""
        prefix = raw[:, : SUPPORT.width]
        codes = (prefix * (1.0 / grip.RESOLUTION_RAD)).round()
        x = codes / 1000.0
        delay = x @ self.queue[1:] + self.queue[:1]
        gap = None
        if self.delayed.pressure is not None or self.delayed.near is not None:
            gap = self.initial(x)[:, :1]
        return delay, gap

    def pickup_reading(self, palm, raw, *, launch):
        if self.delayed is None:
            return raw
        delay, gap = self.pickup_estimate(raw)
        return self.delayed.reading(palm, raw, delay, launch=launch, gap=gap)

    def support_delta(self, raw, base=None):
        gap, late = self.initial_estimate(raw)
        first = self.protection(gap, ((0.55 - gap) / 0.51).clamp(0.0, 1.0))
        extra = self.carry_gain(raw, gap)
        result = (first * late)[:, :, None] * self.support_wave() + extra[
            :, :, None
        ] * self.carry_wave()
        if base is not None:
            result = base + result
        if self.delayed is not None:
            result = result + self.delayed.correction(self.queue_ticks(raw), gap)
        return result

    def wrist_delta(self, raw):
        _, second = self.gains(raw)
        return second[:, :, None] * self.wrist_wave()

    def features(self, raw):
        a, b = self.gains(raw)
        x = raw * 1000.0
        return torch.cat(
            (30 * a, 30 * b, a.square(), b.square(), a * b, a * x, b * x), 1
        )

    def launch_reading(self, palm, raw):
        features = self.features(raw)
        delta = (features @ self.alignment).clamp(-5.0, 5.0)
        aligned = palm.calibrated(raw, delta)
        # Preserve the original bit pattern in the entire inactive region.
        return torch.where(features[:, :2].sum(1, keepdim=True) > 0, aligned, raw)
