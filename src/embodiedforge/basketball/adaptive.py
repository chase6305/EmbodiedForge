"""A single encoder-conditioned policy for a range of basketball properties."""

from math import comb

import numpy as np
import torch
from torch import nn

from . import grip_history, relaxed_lift
from .cupped import PulsePolicy
from .lead_in import prefix
from .motion import CUP_END
from .recovery import PITCH

RANGE = 0.83
LATERAL = 0.124
MODES = 12
DRIVE_MODES = 24
FINGER_MODES = 4
RESIDUAL_WIDTH = 64
RESIDUAL_GAIN = 0.90
RIM_ALLOWANCE_M = 0.009
CONTACT_WIDTH = 128
CONTACT_ALLOWANCE_M = 0.004
_D_LIMIT = 1.03
_Y_LIMIT = 0.39
# Only the calibrated progressive-rubber policy uses the wider inverse
# correction. The pulse envelope below still bounds every joint command.
CALIBRATED_Y_LIMIT = 0.59
CALIBRATED_CORRECTION_M = 0.33
# A separate calibration can recover a portion of the *requested* near aim
# below 1.7451 m. A small excess can be deliberate lead on a shallow arc.
NEAR_BLEND_M = (0.012, 0.032)
MAX_NEAR_REACH_M = 0.075
# The original lift encoder head predicts centre-line clearance in mm.
# Keep the release unchanged at and above 8 mm of predicted clearance.
ENTRY_BAND_MM = (-12.0, 8.0)
ENTRY_LIMIT_RAD = 0.062
ENTRY_STOP = 67
# First 116 ms of the launch. No correction to the legs or waist.
HANDOFF_STEPS = 58
HANDOFF_LIMIT_RAD = 0.105


# Keep the first two stance pulses unchanged through the handoff.
HELD_STANCE_PULSES = 2


class AdaptivePolicy(PulsePolicy):
    """Steer the APG motion from measured differences in the loaded lift.

    The encoder history and target are the complete ONNX input. The first
    two features are in metres, followed by consecutive joint means in
    radians. Neither true ball parameters nor reset offsets are required.
    """

    form = "adaptive"

    def __init__(self, model):
        super().__init__(model, grip_history.START, grip_history.START)
        self.register_parameter("substep_stance", None)
        self.register_parameter("near_reach", None)
        self.register_parameter("entry_wave", None)
        self.register_parameter("handoff_wave", None)
        self.reset_feedback(MODES)
        self.register_parameter("stance", None)
        self.register_parameter("stance_rate", None)
        self.register_parameter("stance_sensor", None)
        self.register_parameter("stance_near", None)
        self.register_parameter("finger_sensor", None)
        self.register_parameter("finger_response", None)
        self.transition = False
        self.smooth = relaxed_lift.smooth(model)

    def enable_finger_feedback(self):
        """Add a bounded response to the measured lift, independent of aim fitting."""
        if self.finger_sensor is None:
            self.finger_sensor = nn.Parameter(
                self.base.new_zeros(grip_history.WIDTH + 1, FINGER_MODES)
            )
            self.finger_response = nn.Parameter(
                self.base.new_zeros(2, FINGER_MODES, self.direction.shape[1])
            )

    def enable_transition(self):
        """Give the first 14 ms of the push their own pulse.

        The original pulses fade in from almost zero. A complementary
        half-cosine can match the final lift velocity without modifying
        the measured prefix. Zero initialization preserves every command.
        """
        if self.finger_response is None:
            raise ValueError("Fit finger feedback before the launch transition")
        if self.transition:
            return
        if self.residual is not None:
            raise ValueError("Train the launch transition before residual calibration")
        phase = np.clip(np.arange(len(self.pulses)) / 7, 0, 1)
        ramp = self.pulses.new_tensor(0.5 + 0.5 * np.cos(phase * np.pi))
        self.pulses = torch.cat((self.pulses, ramp[:, None]), dim=1)

        def expand(p):
            padded = nn.functional.pad(p, (0, self.scale.numel()))
            return nn.Parameter(padded, requires_grad=p.requires_grad)

        self.direction = expand(self.direction)
        self.finger_response = expand(self.finger_response)
        self.transition = True

    def finger_signal(self, encoders):
        sensor = self.finger_sensor
        return ((encoders - self.center) @ sensor[1:] + sensor[:1]).clamp(-1, 1)

    def enable_stance(self):
        """Add smooth hip, knee and ankle pitch pulses after the release."""
        from .pulses import _pulses

        if self.stance is not None:
            return
        length = CUP_END - grip_history.STANCE
        centers = np.arange(2, length, 5)
        basis = _pulses(length, centers, 9.0, fade_in=5, fade_out=7)
        lead = grip_history.STANCE - grip_history.START
        pulses = np.pad(basis, ((lead, 0), (0, 0)))
        joints = np.eye(self.base.shape[1])[list(PITCH)]
        self.register_buffer("stance_pulses", self.base.new_tensor(pulses))
        self.register_buffer("stance_joints", self.base.new_tensor(joints))
        self.stance = nn.Parameter(self.base.new_zeros(len(centers), len(PITCH)))

    def stance_change(self):
        return (self.stance_pulses @ self.stance) * 0.002

    def enable_stance_feedback(self):
        """Read one response estimate from the same pre-throw encoder windows."""
        self.enable_stance()
        if self.stance_rate is None:
            self.stance_rate = nn.Parameter(torch.zeros_like(self.stance))
            self.stance_sensor = nn.Parameter(
                self.base.new_zeros(grip_history.WIDTH + 1, 1)
            )

    def enable_near_stance(self):
        """Blend an independent near-range pair into the learned far response."""
        if self.stance_rate is None:
            raise ValueError("Near stance requires drive-conditioned stance feedback")
        if self.stance_near is None:
            self.stance_near = nn.Parameter(self.base.new_zeros(2, *self.stance.shape))

    def enable_substep_stance(self):
        """Use the existing lift measurement for a post-release pitch correction."""
        if (
            self.stance_rate is None
            or self.ball_response is None
            or self.ball_response.substep_gate is None
        ):
            raise ValueError(
                "Refined recovery requires a stance and fitted lift detector"
            )
        if self.substep_stance is None:
            self.substep_stance = nn.Parameter(
                torch.zeros_like(self.stance[HELD_STANCE_PULSES:]),
                requires_grad=self.stance.requires_grad,
            )

    def substep_stance_delta(self):
        # Slice before multiplying. A cosine evaluated at its zero can
        # otherwise leave a tiny nonzero tail in the last hand contacts.
        start = grip_history.RECOVERY - grip_history.START
        pulses = self.stance_pulses[start:, HELD_STANCE_PULSES:]
        delta = ((pulses @ self.substep_stance) * 0.002) @ self.stance_joints
        return nn.functional.pad(delta, (0, 0, start, 0))

    def stance_factors(self, observation):
        """Return the distance ramp and its signed response component."""
        x = observation[:, :1]
        if self.stance_rate is None:
            return self.stance_gain(x)
        angles = observation[:, 2:]
        if self.ball_response is not None:
            angles = angles - self.ball_response.observe(angles - self.center)[2]
        estimate = self.drive_signal(angles)
        gain = ((x - 2.55) / 0.55).clamp(0, 1)
        response = estimate.clamp(-1, 1)
        if self.stance_near is None:
            return torch.cat((gain, gain * response), dim=1)
        near = 1 - gain
        return torch.cat((gain, gain * response, near, near * response), dim=1)

    def stance_waves(self):
        weights = self.stance[None]
        if self.stance_rate is not None:
            weights = torch.stack((self.stance, self.stance_rate))
        if self.stance_near is not None:
            weights = torch.cat((weights, self.stance_near))
        return (self.stance_pulses @ weights) * 0.002

    @staticmethod
    def stance_gain(forward):
        # Match the reference at short range and cap the correction at 3.15 m.
        return ((forward - 2.6) / 0.55).clamp(0, 1)

    def reset_feedback(self, modes):
        """Replace only the encoder readout, retaining the calibrated arm motion."""
        if type(modes) is not int or modes not in (MODES, DRIVE_MODES):
            raise ValueError("Invalid adaptive encoder mode count")
        # Residual calibration is tied to this particular projection.
        self.residual = None
        self.substep_stance = None
        self.near_reach = None
        self.entry_wave = None
        self.handoff_wave = None
        self.ball_response = None
        self.lift_feedback = None
        self.support_feedback = None
        self.wrist_feedback = None
        self.hold_feedback = None
        self.projection = nn.Parameter(self.base.new_zeros(grip_history.WIDTH, modes))
        self.origin = nn.Parameter(self.base.new_zeros(1, modes))
        # Keep only the distinct quadratic products, including the diagonal.
        i, j = torch.tril_indices(modes, modes, device=self.base.device)
        self.register_buffer("i", i)
        self.register_buffer("j", j)
        self.feedback = nn.Parameter(self.base.new_zeros(9 + 6 * modes + 4 * len(i), 2))

    def drive_signal(self, encoders):
        sensor = self.stance_sensor
        return (encoders - self.center) @ sensor[1:] + sensor[:1]

    def new_residual(self):
        """Predict the remaining inverse correction in centimetres."""
        width, inputs = RESIDUAL_WIDTH, DRIVE_MODES + 3
        if self.transition:
            width, inputs = CONTACT_WIDTH, inputs + FINGER_MODES + 5
        return nn.Sequential(
            nn.Linear(inputs, width, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(width, width, dtype=torch.float32),
            nn.SiLU(),
            nn.Linear(width, 2, dtype=torch.float32),
        )

    def enable_residual(self):
        if self.stance_sensor is None or self.origin.shape[1] != DRIVE_MODES:
            raise ValueError(
                "Residual calibration requires drive feedback and a stance sensor"
            )
        if self.residual is None:
            with torch.random.fork_rng(devices=[]):
                self.residual = self.new_residual().to(self.base)

    def enable_ball_response(self):
        """Adapt a fully calibrated shot using only the original observation."""
        from .ball_response import BallResponse

        if not self.calibrated_rubber:
            raise ValueError("Ball response requires calibrated progressive rubber")
        if self.ball_response is None:
            with torch.random.fork_rng(devices=[]):
                self.ball_response = BallResponse(self)

    def enable_lift_feedback(self):
        from .ball_response import LiftFeedback

        if self.ball_response is None:
            raise ValueError("Early pickup requires a matched ball response")
        if self.lift_feedback is None:
            self.lift_feedback = LiftFeedback(self)

    def enable_support_feedback(self, window=grip_history.SUPPORT):
        from .ball_response import SupportFeedback

        if self.lift_feedback is None:
            raise ValueError("Three-finger support requires a recalibrated pickup")
        if self.support_feedback is None:
            self.support_feedback = SupportFeedback(self, window)
        elif self.support_feedback.window != window:
            raise ValueError("Different support timing already installed")

    @property
    def support_window(self):
        return (
            self.support_feedback.window if self.support_feedback is not None else None
        )

    @property
    def palm_feedback(self):
        return self.hold_feedback.palm if self.hold_feedback is not None else None

    @property
    def cadence_feedback(self):
        return self.hold_feedback.cadence if self.hold_feedback is not None else None

    def support_delta(self, early):
        offsets = early - self.center[:, : self.support_window.width]
        result = self.support_feedback(offsets)
        palm = self.palm_feedback
        if palm is not None and palm.avoidance is not None:
            result = palm.avoidance.support_delta(offsets, base=result)
        cadence = self.cadence_feedback
        if cadence is not None:
            result = (
                result
                + cadence.preparation(offsets)[:, :, None] * cadence.prepared_wave()
            )
        return result

    @torch.no_grad()
    def support_action(self, means):
        x = torch.as_tensor(means, dtype=self.base.dtype, device=self.base.device)
        if self.support_window is None:
            raise ValueError("Policy has no support feedback")
        if x.shape != (self.support_window.width,) or not torch.isfinite(x).all():
            raise ValueError("Expected finite support encoder means")
        return self.support_delta(x[None])[0].cpu().numpy()

    def enable_wrist_feedback(self):
        from .wrist_feedback import WristFeedback

        if self.wrist_feedback is None:
            self.wrist_feedback = WristFeedback(self)

    def enable_hold_feedback(self):
        from .hold_feedback import HoldFeedback

        if self.hold_feedback is None:
            self.hold_feedback = HoldFeedback(self)

    def wrist_delta(self, observations):
        offsets = observations - self.center[:, : grip_history.WRIST.width]
        if self.cadence_feedback is not None:
            return self.cadence_feedback.wrist_delta(self, offsets)
        if self.hold_feedback is not None:
            wrist = self.hold_feedback.command(self, offsets)
            if self.palm_feedback is not None:
                wrist = self.palm_feedback.wrist_delta(self, offsets, wrist)
            return wrist
        return self.wrist_feedback(offsets, self.support_feedback)

    @torch.no_grad()
    def wrist_action(self, means):
        x = torch.as_tensor(means, dtype=self.base.dtype, device=self.base.device)
        if self.wrist_feedback is None:
            raise ValueError("Policy has no wrist feedback")
        if x.shape != (grip_history.WRIST.width,) or not torch.isfinite(x).all():
            raise ValueError("Expected finite wrist encoder means")
        return self.wrist_delta(x[None])[0].cpu().numpy()

    def lift_delta(self, early):
        offsets = early - self.center[:, : grip_history.EARLY_WIDTH]
        if self.cadence_feedback is not None:
            return self.cadence_feedback.lift_delta(self, offsets)
        if self.hold_feedback is not None:
            if self.palm_feedback is not None:
                offsets = self.palm_feedback.lift_reading(self, offsets)
            offsets = self.hold_feedback.align(self, offsets, launch=False)
        elif self.wrist_feedback is not None:
            offsets = self.wrist_feedback.restore(
                offsets, self.support_feedback, launch=False
            )
        lift = self.lift_feedback(offsets)
        if self.palm_feedback is not None:
            raw = (
                early[:, : grip_history.WRIST.width]
                - self.center[:, : grip_history.WRIST.width]
            )
            lift = self.palm_feedback.lift_delta(raw, lift)
        return lift

    @torch.no_grad()
    def early_action(self, means):
        x = torch.as_tensor(means, dtype=self.base.dtype, device=self.base.device)
        if x.shape != (grip_history.EARLY_WIDTH,) or not torch.isfinite(x).all():
            raise ValueError("Expected finite early encoder means")
        return self.lift_delta(x[None])[0].cpu().numpy()

    def residual_features(self, target, encoders, estimate=None):
        d = (target[:, :1] - 2.6) / 0.6
        y = target[:, 1:2] / 0.065
        modes = (encoders - self.center) @ self.projection - self.origin
        inputs = [d, y, self.drive_signal(encoders), modes * 0.43]
        if self.transition:
            # The launch now depends directly on the bounded finger responses.
            # Include the existing estimate (in units of 11 cm) for the part
            # of its variation unexplained by the dominant encoder modes.
            if estimate is None:
                estimate = self.features(target, encoders) @ self.feedback
            inputs.extend(
                [
                    self.finger_signal(encoders) * 1.35,
                    estimate / 0.11,
                    d * d,
                    d * y,
                    d**3,
                ]
            )
        return torch.cat(inputs, dim=1)

    def aim_residual(self, target, encoders, estimate=None):
        if self.residual is None:
            return torch.zeros_like(target)
        features = self.residual_features(target, encoders, estimate)
        gain = 1.0 if self.transition else RESIDUAL_GAIN
        correction = self.residual(features) * (gain / 100)
        # The calibrated progressive contact model aims for the hoop centre.
        if self.transition and self.smooth:
            return correction
        # A shallow entry leaves less front-rim clearance on slow, long shots.
        slow = (-features[:, 2:3]).clamp(0, 1)
        far = ((target[:, :1] - 2.47) / 0.67).clamp(0, 1)
        bias = (slow * far) * (
            CONTACT_ALLOWANCE_M if self.transition else RIM_ALLOWANCE_M
        )
        return correction + torch.cat((bias, torch.zeros_like(bias)), dim=1)

    def features(self, target, encoders):
        # Range and angle also change the effect of a given grip error.
        d = ((target[:, :1] - 2.6) / 0.6).clamp(-1.6, 1.6)
        y = (target[:, 1:2] / 0.075).clamp(-2.5, 2.5)
        d2 = d * d
        g = ((encoders - self.center) @ self.projection - self.origin).clamp(-5, 5)
        q = g.index_select(1, self.i) * g.index_select(1, self.j)
        return torch.cat(
            (
                torch.ones_like(d),
                d,
                y,
                d2,
                d * y,
                d2 * d,
                y * y,
                d2 * y,
                d2 * d2,
                g,
                d * g,
                y * g,
                d2 * g,
                d * y * g,
                d2 * d * g,
                q,
                d * q,
                d2 * q,
                y * q,
            ),
            dim=1,
        )

    def install_handoff_wave(self, wave):
        """Continue the pre-release arm correction through the start of the shot.

        The earlier part lives in the constant support weights. Both halves are
        on the command clock, so the queue delays them by exactly the same time.
        The correction is independent of all sensor readings and of aim.
        """
        if not self.calibrated_rubber or self.support_feedback is None:
            raise ValueError("Handoff requires a calibrated pickup with support")
        values = np.asarray(wave)
        if (
            values.shape != (HANDOFF_STEPS, 14)
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
            or np.max(np.abs(values.astype(np.float64))) > HANDOFF_LIMIT_RAD
        ):
            raise ValueError("Invalid arm handoff pulse")
        self.handoff_wave = nn.Parameter(
            self.base.new_tensor(values), requires_grad=False
        )

    def handoff_delta(self):
        tail = CUP_END - grip_history.START - HANDOFF_STEPS
        return nn.functional.pad(self.handoff_wave, (15, 0, 0, tail))

    def install_entry_wave(self, wave):
        """Attach a bounded release to the calibrated clearance estimate."""
        response = self.ball_response
        if (
            not self.calibrated_rubber
            or response is None
            or response.nominal is None
            or response.clearance is None
        ):
            raise ValueError("Entry training requires a calibrated clearance estimate")
        values = np.asarray(wave)
        if (
            values.shape != (len(self.base), 7)
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
            or np.any(values[:, 4])
            or np.any(values[ENTRY_STOP:])
            or np.max(np.abs(values.astype(np.float64))) > ENTRY_LIMIT_RAD
        ):
            raise ValueError("Invalid shallow entry pulse")
        self.entry_wave = nn.Parameter(
            self.base.new_tensor(values), requires_grad=False
        )

    def entry_margin(self, observation):
        """Use only target coordinates and the measured joint history."""
        response = self.ball_response
        encoders = observation[:, 2:]
        offsets = encoders - self.center
        raw, mm, shift = response.observe(offsets)
        features, _, _ = response.inverse_features(
            self, observation[:, :2], offsets, encoders - shift, raw, mm
        )
        return response.clearance(features)

    @staticmethod
    def entry_amount(margin):
        low, high = ENTRY_BAND_MM
        t = ((high - margin) / (high - low)).clamp(0, 1)
        return t * t * (3 - 2 * t)

    def enable_near_reach(self, extra_m):
        """Use a calibrated short-range endpoint for a specialized release."""
        if (
            not self.calibrated_rubber
            or self.ball_response is None
            or self.ball_response.nominal is None
            or not 0 < extra_m <= MAX_NEAR_REACH_M
        ):
            raise ValueError("Expected a bounded near reach on a calibrated inverse")
        self.near_reach = nn.Parameter(
            self.base.new_tensor([extra_m]), requires_grad=False
        )

    @property
    def range_min(self):
        """Normalized coordinate used to enclose every admissible arm pulse."""
        if self.near_reach is None:
            return -_D_LIMIT
        return -_D_LIMIT - float(self.near_reach[0]) / RANGE

    def normalized_range(self, x):
        d = ((x - 2.6) / RANGE).clamp(-_D_LIMIT, _D_LIMIT)
        if self.near_reach is None:
            return d
        excess = (2.6 - _D_LIMIT * RANGE - x).clamp_min(0)
        low, high = NEAR_BLEND_M
        t = ((excess - low) / (high - low)).clamp(0, 1)
        extra = torch.minimum(excess, self.near_reach) * (t * t * (3 - 2 * t))
        return d - extra / RANGE

    @property
    def calibrated_rubber(self):
        return self.smooth and self.transition and self.residual is not None

    @property
    def lateral_limit(self):
        return CALIBRATED_Y_LIMIT if self.calibrated_rubber else _Y_LIMIT

    def apply_correction(self, target, correction):
        """Keep training refinements and exported inference on the same envelope."""
        limit = CALIBRATED_CORRECTION_M if self.calibrated_rubber else 0.25
        return target + correction.clamp(-limit, limit)

    def aim_coordinates(self, xy):
        # Train beyond the requested 2.0–3.2 m envelope so an adjustment
        # remains available at the shortest and longest shooting positions.
        d = self.normalized_range(xy[:, :1])
        y = (xy[:, 1:2] * (0.24 / LATERAL)).clamp(
            -self.lateral_limit, self.lateral_limit
        )
        return d, y

    def applied_aim(self, xy):
        """Return the position represented by the clipped launch coordinates."""
        d, y = self.aim_coordinates(xy)
        return torch.cat((2.6 + d * RANGE, y * (LATERAL / 0.24)), dim=1)

    def aimed(self, xy, encoders=None, *, target=None):
        d, y = self.aim_coordinates(xy)
        weights = self.weights(d, y)
        if self.finger_response is not None:
            if encoders is None:
                raise ValueError("Finger feedback requires the measured lift")
            if self.ball_response is not None:
                offsets = encoders - self.center
                _, mm, shift = self.ball_response.observe(offsets)
                encoders = encoders - shift
            signal = self.finger_signal(encoders)
            fixed, slope = self.finger_response.unbind()
            weights = weights + signal @ fixed + (d * signal) @ slope
        actions = self.commands(weights)
        if self.ball_response is not None:
            response = self.ball_response
            factors = response.features(
                d, y, self.drive_signal(encoders), offsets, mm, target=target
            )
            pulses = (factors @ response.arm).view(
                -1, self.pulses.shape[1], self.scale.numel()
            )
            actions = actions + nn.functional.pad(self.pulses @ pulses, (12, 0))
            if response.substep_wave is not None:
                weight = response.substep_amount(offsets)[:, :, None]
                actions = actions + nn.functional.pad(
                    weight * response.substep_wave, (22, 0)
                )
        return actions

    @torch.no_grad()
    def command_bounds(self):
        """Enclose all real-valued joint targets after any feedback correction.

        PulsePolicy.weights is affine in y and quintic in d. At both y
        endpoints convert each of eight d intervals to degree-five Bézier
        control points. Their convex hull encloses the whole curve, including
        extrema between samples. Evaluate in float64 before ONNX conversion.
        """
        segments = 8
        t = self.base.new_tensor(np.linspace(0, 1, 6))
        basis = torch.stack(
            [comb(5, j) * t**j * (1 - t) ** (5 - j) for j in range(6)], dim=1
        )
        edges = self.base.new_tensor(
            np.linspace(self.range_min, _D_LIMIT, segments + 1)
        )
        d = edges[:-1, None] + edges.diff()[:, None] * t
        y = self.base.new_tensor([-self.lateral_limit, self.lateral_limit])
        grid = torch.cartesian_prod(y, d.flatten())
        values = self.commands(self.weights(grid[:, 1:], grid[:, :1]))
        controls = torch.linalg.solve(basis, values.reshape(-1, 6, self.base.numel()))
        lower = controls.amin((0, 1)).view_as(self.base)
        upper = controls.amax((0, 1)).view_as(self.base)
        if self.finger_response is not None:
            # Each signal is in [-1, 1]. The sum of absolute affine pulse
            # corrections is convex in d and attains a maximum at an endpoint.
            fixed, slope = self.finger_response.unbind()
            spread = []
            for endpoint in (self.range_min, _D_LIMIT):
                weights = fixed + endpoint * slope
                change = self.commands(weights) - self.base
                spread.append(change.abs().sum(dim=0))
            radius = torch.maximum(*spread)
            lower -= radius
            upper += radius
        if self.ball_response is not None:
            spread = self.ball_response.spread(
                self.pulses, -self.range_min, self.lateral_limit
            )
            radius = nn.functional.pad(spread, (12, 0))
            lower -= radius
            upper += radius
            if self.ball_response.substep_wave is not None:
                # The encoder gate always lies in [0, 1].
                delta = nn.functional.pad(self.ball_response.substep_wave, (22, 0))
                lower += delta.clamp_max(0)
                upper += delta.clamp_min(0)
        if self.entry_wave is not None:
            # Include both possible endpoints even if another pulse is active.
            delta = nn.functional.pad(self.entry_wave, (22, 0))
            lower += delta.clamp_max(0)
            upper += delta.clamp_min(0)
        if self.handoff_wave is not None:
            # This pulse is fixed. Translate both endpoints, with its sign.
            delta = self.handoff_delta()
            lower += delta
            upper += delta
        if self.stance is not None:
            # The independent stance gain is clamped to [0, 1].
            waves = self.stance_waves() @ self.stance_joints
            spread = waves[1].abs() if self.stance_rate is not None else 0
            # Interpolation is convex in distance. The two signed response
            # endpoints at each range bound every possible leg command.
            near = (
                waves[2] if self.stance_near is not None else torch.zeros_like(waves[0])
            )
            width = waves[3].abs() if self.stance_near is not None else 0
            lower += torch.minimum(waves[0] - spread, near - width)
            upper += torch.maximum(waves[0] + spread, near + width)
            if self.substep_stance is not None:
                delta = self.substep_stance_delta()
                lower += delta.clamp_max(0)
                upper += delta.clamp_min(0)
        if self.cadence_feedback is not None:
            delta = self.cadence_feedback.release_wave()
            lower += delta.clamp_max(0)
            upper += delta.clamp_min(0)
        if self.palm_feedback is not None:
            lo, hi = self.palm_feedback.release_bounds()
            lower += lo
            upper += hi
        return lower, upper

    @torch.no_grad()
    def command_margin(self, model):
        """Bound the launch and optional early commands for all observations."""
        low, high = self.command_bounds()
        start = grip_history.START
        if self.lift_feedback is not None:
            from .motion import reference

            start = grip_history.EARLY_START
            if self.support_feedback is not None:
                start = self.support_window.start
            base = self.base.new_tensor(reference(model)[1][start : grip_history.START])
            lo, hi = base.clone(), base.clone()
            if self.support_feedback is not None:
                lower, upper = self.support_feedback.interval()
                lo += lower
                hi += upper
                palm = self.palm_feedback
                if palm is not None and palm.avoidance is not None:
                    wave = palm.avoidance.support_wave()
                    carry = palm.avoidance.carry_wave()
                    # The two support gains have disjoint gap ranges.
                    lo += torch.minimum(wave, carry).clamp_max(0)
                    hi += torch.maximum(wave, carry).clamp_min(0)
                    if palm.avoidance.delayed is not None:
                        # This gain may coincide with either support adjustment.
                        extra_lo, extra_hi = palm.avoidance.delayed.bounds()
                        lo += extra_lo
                        hi += extra_hi
                if self.cadence_feedback is not None:
                    preparation = self.cadence_feedback.prepared_wave()
                    lo += preparation.clamp_max(0)
                    hi += preparation.clamp_min(0)
            if self.wrist_feedback is not None:
                self.wrist_feedback.validate()
                steps = grip_history.WRIST
                region = slice(steps.start - start, steps.stop - start)
                wave = self.wrist_feedback.targets()
                lower, upper = wave.clamp(max=0), wave.clamp(min=0)
                if self.hold_feedback is not None:
                    self.hold_feedback.validate()
                    # The catch can start only after plate avoidance fades
                    # completely. Enclose the two separate line segments.
                    catch = self.hold_feedback.targets()
                    lower = torch.minimum(lower, catch)
                    upper = torch.maximum(upper, catch)
                    if self.cadence_feedback is not None:
                        lower, upper = self.cadence_feedback.wrist_bounds(self)
                    if self.palm_feedback is not None:
                        lower, upper = self.palm_feedback.wrist_bounds(self)
                lo[region] += lower
                hi[region] += upper
            radius = self.lift_feedback.spread()
            lo[-len(radius) :] -= radius
            hi[-len(radius) :] += radius
            if self.cadence_feedback is not None:
                driven = self.cadence_feedback.lift_wave()
                lo[-len(radius) :] += driven.clamp_max(0)
                hi[-len(radius) :] += driven.clamp_min(0)
            if self.palm_feedback is not None:
                lower, upper = self.palm_feedback.lift_bounds()
                lo[-len(radius) :] += lower
                hi[-len(radius) :] += upper
            low = torch.cat((lo, low))
            high = torch.cat((hi, high))
        limits = self.base.new_tensor(model.jnt_range[1:30])
        gap = torch.minimum(low - limits[:, 0], limits[:, 1] - high)
        step, joint = divmod(int(gap.argmin()), model.nu)
        return {
            "min_margin_rad": float(gap[step, joint]),
            "tick": start + step,
            "joint": model.actuator(joint).name,
            "method": (
                "float64 pickup interval and quintic Bernstein enclosure with bounded finger, ball and stance feedback"
                if self.lift_feedback is not None
                else "float64 quintic Bernstein enclosure with bounded finger, ball and stance feedback"
                if self.ball_response is not None
                else "float64 quintic Bernstein enclosure with bounded finger and stance feedback"
                if self.finger_response is not None
                else "float64 quintic Bernstein enclosure over clipped aim and stance"
            ),
        }

    def corrected_aim(self, observation):
        target = observation[:, :2]
        if self.ball_response is not None:
            encoders = observation[:, 2:]
            offsets = encoders - self.center
            raw, mm, shift = self.ball_response.observe(offsets)
            correction = self.ball_response.correction(
                self, target, offsets, encoders - shift, raw, mm
            )
            return self.apply_correction(target, correction)
        correction = self.features(target, observation[:, 2:]) @ self.feedback
        if self.residual is not None:
            correction = correction + self.aim_residual(
                target, observation[:, 2:], correction
            )
        return self.apply_correction(target, correction)

    def commands_for_aim(self, observation, aim):
        """Evaluate a supervised aim with the deployed grip and stance response."""
        actions = self.aimed(aim, observation[:, 2:], target=observation[:, :2])
        if self.entry_wave is not None:
            amount = self.entry_amount(self.entry_margin(observation))
            actions = actions + nn.functional.pad(
                amount[:, :, None] * self.entry_wave, (22, 0)
            )
        if self.handoff_wave is not None:
            actions = actions + self.handoff_delta()
        if self.stance is not None:
            if self.stance_rate is None:
                delta = self.stance_change() @ self.stance_joints
                return actions + self.stance_gain(observation[:, :1, None]) * delta
            factors = self.stance_factors(observation)
            delta = self.stance_waves() @ self.stance_joints
            actions = actions + (factors[:, :, None, None] * delta).sum(dim=1)
            if self.substep_stance is not None:
                amount = self.ball_response.substep_amount(
                    observation[:, 2:] - self.center
                )
                actions = actions + amount[:, :, None] * self.substep_stance_delta()
        return actions

    def launch_observation(self, observation):
        """Map the measured pickup into the launch model's calibration frame."""
        if self.wrist_feedback is None:
            return observation
        encoders = observation[:, 2:]
        raw = encoders - self.center
        if self.hold_feedback is not None:
            aligned = self.hold_feedback.align(self, raw, launch=True)
        else:
            aligned = self.wrist_feedback.restore(
                raw, self.support_feedback, launch=True
            )
        # Preserve untouched measurements through cancellation around the centre.
        result = torch.where(aligned == raw, encoders, self.center + aligned)
        return torch.cat((observation[:, :2], result), dim=1)

    def forward(self, observation):
        if self.palm_feedback is not None:
            return self.palm_feedback(self, observation)
        cadence = self.cadence_feedback
        if cadence is not None:
            observation, amount = cadence.calibrated(self, observation)
        aligned = self.launch_observation(observation)
        aim = self.corrected_aim(aligned)
        feedback = (
            self.hold_feedback
            if self.hold_feedback is not None
            else self.wrist_feedback
        )
        if feedback is not None and feedback.compact is not None:
            raw = observation[:, 2:] - self.center
            aim = feedback.adjust_aim(self, raw, aligned, aim)
        command = self.commands_for_aim(aligned, aim)
        if cadence is not None:
            command = command + amount[:, :, None] * cadence.release_wave()
        return command

    def probes(self, model):
        """Use real encoder windows, including loads away from the design hold."""
        offsets = (
            np.array([[0, 0, 0], [-3, 1, 1], [3, -2, 1], [-2, -2, -1], [2, 2, -2]])
            * 0.001
        )
        _, windows = prefix(
            model,
            offsets,
            support=self.support_delta if self.support_feedback is not None else None,
            wrist=self.wrist_delta if self.wrist_feedback is not None else None,
            lift=self.lift_delta if self.lift_feedback is not None else None,
        )
        return [
            np.r_[x, y, angles]
            for x in (2.0, 2.6, 3.2)
            for y in (-0.07, 0.0, 0.07)
            for angles in windows.numpy()
        ]
