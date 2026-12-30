"""Estimate ball-size variation from the measured lift, with bounded arm pulses.

All readouts operate on the same 195 joint means as the original controller.
A matched pair of training lifts supplies a target for removing the encoder
shift caused by the ball. No simulator parameters are observed at inference.
"""

from itertools import pairwise

import torch
from torch import nn

from . import grip_history, lift_feedback

FORECAST_CHANNELS = 11
FORECAST_WIDTH = 96
MAX_MM = 1.55
UNIT_MM = 1.45
MODES = 14
PRESSURE_SIGNALS = MODES // 2 - 1
AUX = 48
WIDTH = 144
CLEARANCE_WIDTH = 48
# mm of centre-line clearance before compensating for a shallow entry.
CLEARANCE_MM = 20.0
MAX_LEAD_MM = 12.0
# Both residual heads predict in centimetres. Down-weight a nominal
# prediction that deviates substantially from the all-material estimate.
AGREEMENT_CM = 0.75
LEAD_GAIN = 1.05
TRIM_WIDTH = 128
TRIM_GAIN = 0.86
TRIM_CM = 0.90
# The supplementary aim correction uses the same measurements at 500 Hz.
# Units are metres. The existing actuator and aim clamps still apply.
SUBSTEP_LIMIT_M = 0.100
SUBSTEP_GATE = (0.40, 0.75)


def response_limits(d, y):
    """Upper bounds in the same order as BallResponse.features."""
    b = MAX_MM / UNIT_MM
    return [b, d * b, b * b, b * b * d, b, 4 * y * b, b, b, b, b, d * b, d * b, b, 1]


def _gate(value, start, width):
    t = ((value.abs() - start) / width).clamp(0, 1)
    return t * t * (3 - 2 * t)


def radius_gate(raw):
    """Continuous activation above the noise floor of the estimated radius."""
    return _gate(raw, 0.025, 0.035)


def _read(x, weights):
    return x @ weights[1:] + weights[:1]


class SupportFeedback(nn.Module):
    """Move the upper body to distribute the ball across three fingers.

    Nine bounded signals and a constant pulse act after the chosen
    observation window. The shorter window also uses a learned residual
    before clipping. The later lift update is added to this command.
    """

    MODES = 10

    def __init__(self, actor, window=grip_history.SUPPORT):
        super().__init__()
        if window not in grip_history.SUPPORT_WINDOWS:
            raise ValueError("Unknown three-finger support timing")
        self.window = window
        self.correction = nn.ParameterList()
        if window.windows == grip_history.QUICK_SUPPORT.windows:
            width = lift_feedback.SUPPORT_HIDDEN
            widths = (window.width, width, width, self.MODES - 1)
            for n, m in pairwise(widths):
                self.correction.append(nn.Parameter(actor.base.new_zeros(n + 1, m)))
        self.projection = nn.Parameter(
            actor.base.new_zeros(window.width + 1, self.MODES - 1)
        )
        self.waves = nn.Parameter(actor.base.new_zeros(self.MODES, window.steps, 17))

    def signals(self, offsets):
        values = _read(offsets, self.projection)
        if self.window.windows == grip_history.QUICK_SUPPORT.windows:
            hidden = torch.nn.functional.silu(_read(offsets, self.correction[0]))
            hidden = torch.nn.functional.silu(_read(hidden, self.correction[1]))
            values = values + _read(hidden, self.correction[2])
        return values.clamp(-1, 1)

    def forward(self, offsets):
        responses = self.signals(offsets)
        # Keep the prequeued rows structurally independent of observations,
        # including when exporting an ONNX graph from trainable weights.
        fixed = self.window.preset
        delta = (responses @ self.waves[1:, fixed:].flatten(1)).reshape(
            -1, self.window.steps - fixed, 17
        )
        if fixed:
            delta = torch.nn.functional.pad(delta, (0, 0, fixed, 0))
        return torch.nn.functional.pad(self.waves[0] + delta, (12, 0))

    def interval(self):
        center = self.waves[0]
        radius = self.waves[1:].abs().sum(0)
        if self.window.preset:
            radius[: self.window.preset] = 0.0
        return (
            torch.nn.functional.pad(center - radius, (12, 0)),
            torch.nn.functional.pad(center + radius, (12, 0)),
        )


class LiftFeedback(nn.Module):
    """Predict bounded upper-body residuals from closed pickup windows."""

    def __init__(self, actor):
        super().__init__()
        self.projection = nn.Parameter(
            actor.base.new_zeros(
                grip_history.EARLY_WIDTH + 1, len(lift_feedback.CHANNELS)
            )
        )
        self.waves = nn.Parameter(
            actor.base.new_zeros(
                len(lift_feedback.FEATURE_LIMITS), grip_history.EARLY_STEPS, 17
            )
        )

    def forward(self, offsets):
        estimates = _read(offsets, self.projection)
        signals = torch.cat(lift_feedback.features(*estimates.split(1, dim=1)), dim=1)
        delta = (signals @ self.waves.flatten(1)).reshape(
            -1, grip_history.EARLY_STEPS, 17
        )
        return torch.nn.functional.pad(delta, (12, 0))

    def spread(self):
        limits = self.waves.new_tensor(lift_feedback.FEATURE_LIMITS)
        delta = (self.waves.abs() * limits[:, None, None]).sum(dim=0)
        return torch.nn.functional.pad(delta, (12, 0))


def material_features(raw, auxiliary):
    """Only the measured lift determines the local rubber correction."""
    return torch.cat((raw * 7.0, auxiliary), dim=-1)


def material_model():
    """A logit for rubber changes masked by a nearly nominal radius."""
    return nn.Sequential(
        nn.Linear(1 + AUX, 64),
        nn.SiLU(),
        nn.Linear(64, 64),
        nn.SiLU(),
        nn.Linear(64, 1),
    )


def forecast_model():
    """Forecast contact measurements of the frozen reference arm."""
    width = FORECAST_WIDTH
    return nn.Sequential(
        nn.Linear(4 + AUX + 2 * PRESSURE_SIGNALS, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, FORECAST_CHANNELS),
    )


def pressure_inverse(width):
    """Post-APG calibration for a launch that also changes at nominal size."""
    return nn.Sequential(
        nn.Linear(width, WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, WIDTH),
        nn.SiLU(),
        nn.Linear(WIDTH, 2),
    )


def trim_model(inputs, outputs=2):
    """Encoder residual after pressure calibration, optionally with training labels."""
    return nn.Sequential(
        nn.Linear(inputs, TRIM_WIDTH),
        nn.SiLU(),
        nn.Linear(TRIM_WIDTH, TRIM_WIDTH),
        nn.SiLU(),
        nn.Linear(TRIM_WIDTH, TRIM_WIDTH),
        nn.SiLU(),
        nn.Linear(TRIM_WIDTH, outputs),
    )


def clearance_model(width):
    """Regress centred front clearance in mm from the same inverse inputs."""
    return nn.Sequential(
        nn.Linear(width, CLEARANCE_WIDTH),
        nn.SiLU(),
        nn.Linear(CLEARANCE_WIDTH, CLEARANCE_WIDTH),
        nn.SiLU(),
        nn.Linear(CLEARANCE_WIDTH, 1),
    )


class BallResponse(nn.Module):
    """A second inverse model for balls outside the nominal calibration."""

    def __init__(self, actor):
        super().__init__()
        n = grip_history.WIDTH

        def parameter(*dims):
            return nn.Parameter(actor.base.new_zeros(*dims))

        # Subtract the shared reference pose before the dot products. This
        # avoids cancellation between large terms after float32 export.
        self.radius = parameter(n + 1, 1)
        self.shift = parameter(2, n + 1, n)
        self.sensors = parameter(n + 1, 4)
        self.auxiliary = parameter(n + 1, AUX)
        self.arm = parameter(MODES, actor.direction.shape[1])
        inputs = actor.residual[0].in_features + 6 + AUX
        self.inverse = nn.Sequential(
            nn.Linear(inputs, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, WIDTH),
            nn.SiLU(),
            nn.Linear(WIDTH, 2),
        ).to(actor.base)

        self.material = None
        self.register_parameter("pressure", None)
        self.forecast = None
        self.clearance = None
        self.nominal = None
        self.trim = None
        self.substep_gate = None
        self.substep_head = None
        self.register_parameter("substep_wave", None)

    @torch.no_grad()
    def enable_pressure(self):
        """Reserve a bounded bank per sign and expose it to the inverse."""
        if self.pressure is not None:
            return
        self.pressure = nn.Parameter(
            self.radius.new_zeros(2, grip_history.WIDTH + 1, PRESSURE_SIGNALS),
            requires_grad=self.radius.requires_grad,
        )
        # The teacher's aim is fixed until a new inverse is fitted. Keep the
        # auxiliary measurements last because the material gate reads them.
        old = self.inverse[0]
        with torch.random.fork_rng(devices=[]):
            layer = nn.Linear(old.in_features + MODES, old.out_features).to(old.weight)
        layer.requires_grad_(old.weight.requires_grad)
        layer.weight.zero_()
        k = old.in_features - AUX
        layer.weight[:, :k].copy_(old.weight[:, :k])
        layer.weight[:, -AUX:].copy_(old.weight[:, -AUX:])
        layer.bias.copy_(old.bias)
        self.inverse[0] = layer

    def enable_material(self):
        if self.material is None:
            with torch.random.fork_rng(devices=[]):
                self.material = material_model().to(self.radius)

    def enable_forecast(self):
        if self.pressure is None:
            raise ValueError("Forecasting requires the pressure readout")
        if self.forecast is None:
            with torch.random.fork_rng(devices=[]):
                model = forecast_model()
            self.forecast = model.to(self.radius).requires_grad_(
                self.radius.requires_grad
            )

    def enable_pressure_inverse(self):
        """Use matched launch heads and a measured material gate after the arm fit."""
        if self.forecast is None or self.material is None:
            raise ValueError(
                "Paired launch calibration requires a forecast and material gate"
            )
        if self.nominal is None:
            width = self.inverse[0].in_features
            with torch.random.fork_rng(devices=[]):
                nominal = pressure_inverse(width)
                varied = pressure_inverse(width)
            self.nominal = nominal.to(self.radius).requires_grad_(
                self.radius.requires_grad
            )
            self.inverse = varied.to(self.radius).requires_grad_(
                self.radius.requires_grad
            )

    def enable_encoder_trim(self):
        """Fold the encoder projection into a bounded, aim-only residual."""
        if self.nominal is None:
            raise ValueError("Encoder trim requires paired launch calibration")
        if self.trim is None:
            with torch.random.fork_rng(devices=[]):
                head = trim_model(self.inverse[0].in_features + grip_history.WIDTH)
            self.trim = head.to(self.radius).requires_grad_(self.radius.requires_grad)

    def trim_cm(self, inputs, offsets, amount):
        # The joint means are already centred. Only the lift, requested target
        # and derived features are available here, even in teacher rollouts.
        shift = self.trim(torch.cat((inputs, offsets), dim=-1))
        ratio = shift.square().sum(-1, keepdim=True) / TRIM_CM**2
        return TRIM_GAIN * amount * shift / (1.0 + ratio).sqrt()

    def enable_substep_correction(self):
        """Add a bounded aim residual for shifts in the measured grip history."""
        if self.nominal is None:
            raise ValueError("Substep correction requires paired launch calibration")
        if self.substep_head is None:
            width = self.inverse[0].in_features + 4 + grip_history.WIDTH
            with torch.random.fork_rng(devices=[]):
                gate = nn.Linear(grip_history.WIDTH, 1)
                head = trim_model(width)
                nn.init.zeros_(head[-1].weight)
                nn.init.zeros_(head[-1].bias)
            self.substep_gate = gate.to(self.radius).requires_grad_(
                self.radius.requires_grad
            )
            self.substep_head = head.to(self.radius).requires_grad_(
                self.radius.requires_grad
            )

    def enable_substep_pulse(self, steps):
        """One physical right-arm correction, shared across refined releases."""
        if self.substep_gate is None:
            raise ValueError("The right-arm pulse requires a fitted lift detector")
        if self.substep_wave is None:
            self.substep_wave = nn.Parameter(
                self.radius.new_zeros(steps, 7), requires_grad=self.radius.requires_grad
            )

    def substep_amount(self, offsets):
        # No clock, material settings or trajectory labels enter inference.
        # The dead band preserves the calibrated range of the original lift.
        low, high = SUBSTEP_GATE
        t = ((self.substep_gate(offsets) - low) / (high - low)).clamp(0, 1)
        return t * t * (3 - 2 * t)

    def substep_delta(self, inputs, correction, target, offsets):
        amount = self.substep_amount(offsets)
        x = torch.cat((inputs, correction, target, offsets), dim=-1)
        change = self.substep_head(x)
        ratio = change.square().sum(-1, keepdim=True) / SUBSTEP_LIMIT_M**2
        return amount * change / ratio.clamp_min(1).sqrt()

    def enable_clearance(self):
        if self.pressure is None:
            raise ValueError("Clearance calibration requires the pressure readout")
        if self.clearance is None:
            with torch.random.fork_rng(devices=[]):
                head = clearance_model(self.inverse[0].in_features)
            self.clearance = head.to(self.radius).requires_grad_(
                self.radius.requires_grad
            )

    def blend(self, raw, inputs):
        # Unlike radius-only pulses the predicted response acts at nominal
        # size as well. The teacher keeps its pre-existing material gate.
        if self.forecast is not None and self.material is None:
            return torch.ones_like(raw)
        amount = radius_gate(raw)
        if self.material is not None:
            features = material_features(raw, inputs[..., -AUX:])
            amount = torch.maximum(amount, self.material(features).sigmoid())
        return amount

    def observe(self, offsets):
        raw = _read(offsets, self.radius)
        mm = raw.clamp(-MAX_MM, MAX_MM) * _gate(raw, 0.045, 0.10)
        a, b = self.shift.unbind()
        shift = mm * _read(offsets, a) + mm.abs() * _read(offsets, b)
        return raw, mm, shift

    def inverse_features(self, actor, target, offsets, aligned, raw, mm):
        base = actor.features(target, aligned) @ actor.feedback
        h = actor.residual_features(target, aligned, base)
        d, y = h[:, :1], h[:, 1:2]
        parts = [h, mm, raw, mm * mm, d * mm, y * mm, d * d * mm]
        if self.pressure is not None:
            parts.append(self.pressure_features(offsets, mm, target))
        parts.append(_read(offsets, self.auxiliary))
        inputs = torch.cat(parts, dim=1)
        return inputs, base, h

    def combine(self, nominal, extra, amount):
        """Bound the effect of a mistaken material classification."""
        if self.nominal is None:
            return nominal + amount * (extra - nominal)
        diff = nominal - extra
        ratio = diff.square().sum(-1, keepdim=True) / AGREEMENT_CM**2
        # r / (1+r^4) peaks at r = 3^(-1/4). Even a fully active
        # nominal head can move this aim by at most 4.274 mm.
        return extra + diff * ((1 - amount) / (1 + ratio.square()))

    def correction(self, actor, target, offsets, aligned, raw, mm):
        inputs, base, h = self.inverse_features(
            actor, target, offsets, aligned, raw, mm
        )
        # The optional classifier also catches a changed pad at nominal radius.
        nominal = actor.residual(h) if self.nominal is None else self.nominal(inputs)
        extra = self.inverse(inputs)
        amount = self.blend(raw, inputs)
        result = base + self.combine(nominal, extra, amount) / 100
        if self.trim is not None:
            result = result + self.trim_cm(inputs, offsets, amount) / 100
        if self.clearance is not None:
            # Move only the forward aim on shallow entries. The actuator and
            # aim bounds are still applied after this bounded correction.
            margin = self.clearance(inputs)
            lead = ((CLEARANCE_MM - margin) * LEAD_GAIN).clamp(0.0, MAX_LEAD_MM)
            result = result + torch.nn.functional.pad(lead / 1000, (0, 1))
        if self.substep_head is not None:
            result = result + self.substep_delta(inputs, result, target, offsets)
        return result

    def forecast_inputs(self, target, offsets, mm):
        """Only the requested target and pre-launch encoders enter this model."""
        small, large = self.pressure.unbind()
        return torch.cat(
            (
                (target[:, :1] - 2.6) / 0.6,
                target[:, 1:2] / 0.065,
                _read(offsets, self.radius),
                mm,
                _read(offsets, self.auxiliary),
                _read(offsets, small),
                _read(offsets, large),
            ),
            dim=1,
        )

    def pressure_features(self, offsets, mm, target=None):
        if self.forecast is not None:
            if target is None:
                raise ValueError("Pressure forecast requires the requested target")
            z = self.forecast(self.forecast_inputs(target, offsets, mm))
            # Include a one-sided response to a late index contact and
            # to subsequent unloading of the middle finger respectively.
            return torch.cat(
                (
                    torch.ones_like(mm),
                    (z / 4.6).clamp(-1, 1),
                    ((z[:, :2] - 1.4) / 3.2).clamp(0, 1),
                ),
                dim=1,
            )
        small, large = self.pressure.unbind()
        s = mm / MAX_MM
        a, b = (-s).clamp(0, 1), s.clamp(0, 1)
        return torch.cat(
            (
                a,
                a * _read(offsets, small).clamp(-1, 1),
                b,
                b * _read(offsets, large).clamp(-1, 1),
            ),
            dim=1,
        )

    def features(self, d, y, drive, offsets, mm, *, target=None):
        if self.pressure is not None:
            return self.pressure_features(offsets, mm, target)
        s = mm / UNIT_MM
        mass, friction, delay, lateral = (
            _read(offsets, self.sensors).clamp(-1, 1).split(1, dim=1)
        )
        load = (
            (mass - 0.8 * friction - 0.4 * lateral) * (0.54 + 0.46 * delay) / 2
        ).clamp(-1, 1)
        risk = (0.5 + 0.5 * load) * (0.5 + 0.5 * delay) * (0.5 - 0.5 * friction)
        far = ((d + 0.6) / 1.4).clamp(0, 1)
        return torch.cat(
            (
                s,
                d * s,
                s * s,
                s * s * d,
                drive.clamp(-1, 1) * s,
                4 * y * s,
                s * delay,
                s * load,
                s * mass,
                s * friction,
                s * d * delay,
                s * d * load,
                s * delay * friction,
                (-s).clamp(0, 1) * far * risk,
            ),
            dim=1,
        )

    def waves(self, pulses):
        return pulses @ self.arm.view(MODES, pulses.shape[1], -1)

    def envelopes(self, d, y):
        """Each row bounds all simultaneous pulse magnitudes in one branch."""
        if self.pressure is None:
            return [response_limits(d, y)]
        if self.forecast is not None:
            return [[1.0] * MODES]
        off, on = [0.0] * (MODES // 2), [1.0] * (MODES // 2)
        return [on + off, off + on]

    def spread(self, pulses, d, y):
        """Componentwise interval radius for every admissible measured lift."""
        limits = self.arm.new_tensor(self.envelopes(d, y))
        amplitudes = self.waves(pulses).abs()
        total = amplitudes.unsqueeze(0) * limits[:, :, None, None]
        return total.sum(dim=1).amax(dim=0)
