"""Causal pickup response across integration steps for the fixed rubber hand.

Control remains at 500 Hz. The first three decisions use the same 2, 3
and 8 encoder windows as the native policy. The last decision can read the
full 13 windows. All timing information comes from the observed motion.
"""

import torch
from torch import nn
from torch.nn import functional as F

from . import grip_history as grip
from .ball_response import _read
from .motion import CUP_END

ARM = grip.WRIST.first_motor
PREPARE = grip.WRIST.readout
LEAD = grip.WRIST.start - PREPARE
RATE_STOP = 286
COMPONENTS = 44
INTERACTIONS = 12
RESTORE_SIZE = grip.WIDTH + INTERACTIONS * (1 + COMPONENTS)


def unit(x):
    return x.clamp(0.0, 1.0)


class CadenceFeedback(nn.Module):
    """Read the pickup transient and add an arm correction without an extra port."""

    def __init__(self, hold):
        super().__init__()
        if hold.corner is None:
            raise ValueError("Cadence feedback needs the calibrated corner readout")

        def weight(*dims):
            return nn.Parameter(hold.wave.new_zeros(*dims))

        # Each short affine fit returns a response score, a position and
        # radius estimate in mm and the predicted wrist clearance in mm.
        self.support = weight(grip.PREPARED_SUPPORT.width + 1, 6)
        self.wrist = weight(grip.WRIST.width + 1, 6)
        self.lift = weight(grip.EARLY_WIDTH + 1, 1)
        self.plate = weight(LEAD + grip.WRIST.steps, 29 - ARM)
        self.catch = weight(grip.WRIST.steps, 29 - ARM)
        self.drive = weight(RATE_STOP - grip.LIFT.start, 29 - ARM)

        # Map only the angles that can change after the first pulse.
        self.origin = weight(1, grip.WIDTH)
        self.projection = weight(grip.WIDTH, COMPONENTS)
        self.restore = weight(RESTORE_SIZE + 1, grip.WIDTH - grip.WRIST.width)

    def validate(self):
        for data, bound in (
            (self.plate[:LEAD], 0.022),
            (self.plate[LEAD:], 0.036),
            (self.catch, 0.008),
            (self.drive, 0.05),
        ):
            if not torch.isfinite(data).all() or data.abs().max() > bound:
                raise ValueError("Invalid cadence pulse")

    def preparation(self, raw):
        short = raw[:, : grip.PREPARED_SUPPORT.width]
        score, x, y, _, radius, clearance = _read(short * 1000.0, self.support).split(
            1, 1
        )
        return (
            0.978
            * unit((score - 0.695) / 0.129)
            * unit((-x - 0.58) / 0.68)
            * unit((0.79 - y) / 0.76)
            * unit((0.06 - radius) / 0.43)
            * unit((1.664 - clearance) / 1.277)
        )

    def prepared_wave(self):
        # The first changed command is for pose 52. It cannot change the
        # third measured window ending at that same incoming pose.
        early = PREPARE - grip.PREPARED_SUPPORT.start
        late = grip.PREPARED_SUPPORT.stop - grip.WRIST.start
        return F.pad(self.plate[:LEAD], (ARM, 0, early, late))

    def plan(self, actor, raw):
        prep = self.preparation(raw)
        offsets = raw[:, : grip.WRIST.width]
        score, x, y, _, radius, clearance = _read(offsets * 1000.0, self.wrist).split(
            1, 1
        )
        gap, floor, plate, original, diagonal = actor.hold_feedback.components(
            actor, offsets
        )
        risk = torch.maximum(
            unit((1.513 - clearance) / 1.232), unit((1.57 - gap) / 1.339)
        )
        avoid = (
            unit((score - 0.61) / 0.181)
            * unit((-x - 0.80) / 0.65)
            * unit((0.84 - y) / 0.77)
            * unit((0.10 - radius) / 0.55)
            * risk
        )
        avoid = torch.maximum(
            torch.maximum(prep * 0.73, prep.clamp_max(0.65)), 0.984 * avoid
        )
        avoid = avoid * unit((2.858 - gap) / 0.791)
        fine = unit((score - 0.61) / 0.201)
        high = (
            unit((y - 0.62) / 0.52)
            * unit((radius - 0.47) / 0.53)
            * unit((gap - 1.50) / 0.77)
            * unit((1.15 - floor) / 0.34)
        )
        catch = original + diagonal * fine * (0.213 - 0.382)
        catch = catch + high * fine * (catch.clamp_min(0.69) - catch)
        close = (
            unit((gap - 1.15) / 0.66)
            * unit((0.81 - floor) / 0.43)
            * fine
            * (1.0 - avoid)
            * unit((high + diagonal) * 1.51)
        )
        return prep, avoid, plate, catch, close, catch - original

    def wrist_delta(self, actor, raw):
        _, avoid, plate, catch, close, _ = self.plan(actor, raw)
        old = (
            plate[:, :, None] * actor.wrist_feedback.wave
            + catch[:, :, None] * actor.hold_feedback.wave
        )
        pulse = (
            (1.0 - avoid[:, :, None]) * old
            + avoid[:, :, None] * self.plate[LEAD:]
            + close[:, :, None] * self.catch
        )
        return F.pad(pulse, (ARM, 0))

    def wrist_bounds(self, actor):
        # Avoidance blends two pulses. The original wrist pulse vanishes
        # below the onset of either catch correction as clearance increases.
        plate = actor.wrist_feedback.wave
        catch = actor.hold_feedback.wave
        lower = catch.clamp_max(0) + self.catch.clamp_max(0)
        upper = catch.clamp_min(0) + self.catch.clamp_min(0)
        return (
            F.pad(
                torch.minimum(torch.minimum(plate, lower), self.plate[LEAD:]), (ARM, 0)
            ),
            F.pad(
                torch.maximum(torch.maximum(plate, upper), self.plate[LEAD:]), (ARM, 0)
            ),
        )

    def response(self, raw):
        return _read(raw[:, : grip.EARLY_WIDTH] * 1000.0, self.lift)

    @staticmethod
    def amount(response):
        return unit((response - 0.387) / 0.12)

    def lift_wave(self):
        return F.pad(self.drive[: grip.LIFT.steps], (ARM, 0))

    def release_wave(self):
        return F.pad(self.drive[grip.LIFT.steps :], (ARM, 0, 0, CUP_END - RATE_STOP))

    def lift_delta(self, actor, raw):
        _, avoid, plate, catch, _, _ = self.plan(actor, raw)
        adjusted = plate * (1.0 - avoid) + 0.84 * avoid
        x = actor.wrist_feedback.realign(raw, adjusted, launch=False)
        x = actor.hold_feedback.realign(x, catch * (1.0 - avoid), launch=False)
        gain = self.amount(self.response(raw))
        return actor.lift_feedback(x) + gain[:, :, None] * self.lift_wave()

    def features(self, actor, raw, response):
        prep, avoid, _, _, close, delta = self.plan(actor, raw)
        reach = torch.maximum(prep, avoid)
        a = torch.cat(
            (
                prep,
                avoid,
                delta,
                close,
                response - 1.255,
                reach,
                prep - avoid,
                reach * delta,
                (prep - avoid).square(),
                prep * avoid,
                delta.square(),
                close.square(),
            ),
            dim=1,
        )
        x = (raw - self.origin) * 1000.0
        projected = x @ self.projection
        products = (a[:, :, None] * projected[:, None, :]).flatten(1)
        return torch.cat((x, a, products), dim=1)

    def calibrated(self, actor, observation):
        q = observation[:, 2:]
        raw = q - actor.center
        sense = self.response(raw)
        gain = self.amount(sense)
        z = self.features(actor, raw, sense)
        delta = _read(z, self.restore)
        index = grip.WRIST.width
        tail = q[:, index:] - gain * delta.clamp(-50.0, 50.0) * 0.001
        return torch.cat((observation[:, : 2 + index], tail), dim=1), gain
