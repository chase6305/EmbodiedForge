"""A compact target-conditioned feedback policy over a shared throwing motion."""

import numpy as np
import torch
from torch import nn

from . import grip_history
from .lead_in import prefix as prefix
from .motion import DECISION, WINDOW, reference
from .scene import MULTI_FINGER, shot_form

# The observed displacement after the initial roll is larger than the
# physical placement offset. These units correspond to about 3 mm at reset.
GRIP_KNOT = 1.06


def grip_signal(observation, center, *, height_weight=0.25):
    """Normalized ball displacement in the vertical plane of the throw."""
    delta = (observation[:, 2:4] - center) / 0.00423
    return delta[:, 0] + height_weight * delta[:, 1]


def _pulses():
    """Overlapping raised cosines, fading to the unmodified follow-through."""
    phase = np.arange(1, WINDOW + 1)[:, None] / (WINDOW + 1)
    centers = np.array([0.22, 0.46, 0.68, 0.83])
    values = np.cos(np.clip((phase - centers) / 0.21, -1, 1) * np.pi / 2) ** 2
    values[-8:] *= np.linspace(1, 0, 8)[:, None]
    return torch.from_numpy(values)


class ShotPolicy(nn.Module):
    """From target (x,y) and mean ball (x,z), in metres, to 29 joint angles.

    The first fit uses the fourteen arm joints. Optional effort refinement
    can also move waist pitch. All court locations share one set of weights.
    """

    def __init__(self, model):
        super().__init__()
        self.form = shot_form(model)
        _, base = reference(model)
        _, center = prefix(model, np.zeros((1, 3)))
        self.register_buffer("center", center)
        self.register_buffer("base", torch.tensor(base[DECISION : DECISION + WINDOW]))
        self.register_buffer("pulses", _pulses())
        self.aim = nn.Parameter(torch.zeros(8, 56, dtype=torch.float64))
        self.feedback = nn.Parameter(torch.zeros_like(self.aim))
        self.register_parameter("extension", None)
        self.register_parameter("support", None)
        self.reserve = None
        self.source_sha256 = None

    def refine_effort(self, model):
        """Enable a zero-initialized correction without changing any actions."""
        from .effort import EffortAdjustment

        if self.reserve is None:
            self.reserve = EffortAdjustment(model, GRIP_KNOT)

    def widen(self):
        """Keep the central policy and add continuous residuals at either edge."""
        if self.extension is None:
            self.extension = nn.Parameter(self.aim.new_zeros(14, 56))

    def enable_support(self, model):
        """Allow a common early preload while contact is still sensitive to slip."""
        if self.form != "overhead":
            raise ValueError("Fingertip support requires the overhead throw")
        if self.support is None:
            self.refine_effort(model)
            centers = np.arange(4, 90, 5)
            phase = (np.arange(WINDOW)[:, None] - centers) / 7.4
            pulses = np.cos(np.clip(phase, -1, 1) * np.pi / 2) ** 2
            pulses[:3] *= np.linspace(0, 1, 3)[:, None]
            pulses[-5:] *= np.linspace(1, 0, 5)[:, None]
            self.register_buffer("support_pulses", torch.as_tensor(pulses))
            self.support = nn.Parameter(self.aim.new_zeros(len(centers), 15))

    def support_change(self):
        scale = (self.reserve.limit / self.reserve.kp)[14:]
        return torch.nn.functional.pad(
            (self.support_pulses @ self.support) * scale, (14, 0)
        )

    def _grip(self, observation):
        # Height helps distinguish a vertical placement error from forward
        # roll on the inclined shooting hand.
        weight = 0.64 if self.form == "overhead" else 0.25
        return grip_signal(observation, self.center, height_weight=weight)

    def arm_targets(self, observation):
        x = (observation[:, 0] - 2.60) / 0.6
        y = observation[:, 1] / 0.10
        x2 = 2 * x.square() - 1
        target = torch.stack(
            [
                torch.ones_like(x),
                x,
                y,
                x2,
                x * y,
                2 * y.square() - 1,
                4 * x**3 - 3 * x,
                x2 * y,
            ],
            dim=1,
        )
        # Longitudinal rolling dominates the miss. Scale by a typical
        # displacement in the sensing window and bound extrapolation.
        offset = self._grip(observation)
        bound = GRIP_KNOT if self.extension is not None else 1.4
        e = offset.clamp(-bound, bound)
        grip = torch.stack(
            [e, e * x, e * y, e.square(), e.square() * x, e * x2, e**3, e * x * y],
            dim=1,
        )
        weights = target @ self.aim + grip @ self.feedback
        if self.extension is not None:
            near = (-offset - GRIP_KNOT).clamp(0.0, 1.0)
            far = (offset - GRIP_KNOT).clamp(0.0, 1.0)
            edge = torch.stack(
                [
                    term
                    for h in (near, far)
                    for term in (h, h * x, h * y, h * x2, h * x * y, h * h, h * h * x)
                ],
                dim=1,
            )
            weights = weights + edge @ self.extension
        residual = self.pulses @ (0.14 * torch.tanh(weights.reshape(-1, 4, 14)))
        fixed = self.base[None, :, :15].expand(observation.shape[0], -1, -1)
        return torch.cat((fixed, self.base[None, :, 15:] + residual), dim=-1)

    def forward(self, observation):
        commands = self.arm_targets(observation)
        if self.reserve is not None:
            signal = self._grip(observation)
            commands = self.reserve(commands, observation, signal)
        if self.support is not None:
            commands = commands + self.support_change()
        return commands

    @torch.no_grad()
    def act(self, observation):
        x = torch.as_tensor(observation, dtype=self.base.dtype)
        return self(x.unsqueeze(0))[0].numpy()


def make_policy(model):
    form = shot_form(model)
    if form == "adaptive":
        from .adaptive import AdaptivePolicy

        return AdaptivePolicy(model)
    if form == "cupped":
        from .cupped import CuppedPolicy

        return CuppedPolicy(model)
    return ShotPolicy(model)


def checkpoint(policy, model):
    """A weights-only snapshot. The deterministic reference is versioned separately."""
    from .motion import contract

    return {
        "kind": "g1-shot-apg",
        "contract": contract(model),
        **{name: param.detach().tolist() for name, param in policy.named_parameters()},
    }


def checkpoint_form(path, form=None):
    """Select a court before validating the complete checkpoint against it."""
    import json
    from pathlib import Path

    if form is not None:
        return form
    if path is None:
        return "two-hand"
    path = Path(path)
    if path.is_dir():
        path = path / "checkpoint.json"
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict) or not isinstance(record.get("contract"), dict):
        raise ValueError("Invalid basketball checkpoint")
    return record["contract"].get("form", "two-hand")


def read_checkpoint(model, path):
    import json
    from hashlib import sha256
    from pathlib import Path

    from .motion import contract

    path = Path(path)
    expected = None
    if path.is_dir():
        run = path / "run.json"
        if run.is_file():
            expected = json.loads(run.read_text(encoding="utf-8")).get(
                "checkpoint_sha256"
            )
        path = path / "checkpoint.json"
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    if expected is not None and expected != digest:
        raise ValueError("Basketball checkpoint does not match the recorded SHA-256")
    record = json.loads(payload)
    if (
        not isinstance(record, dict)
        or record.get("kind") != "g1-shot-apg"
        or record.get("contract") != contract(model)
    ):
        raise ValueError("Incompatible basketball checkpoint or motion reference")
    policy = make_policy(model)
    policy.source_sha256 = digest
    if policy.form == "adaptive" and "stance" in record:
        policy.enable_stance()
        if "stance_rate" in record:
            policy.enable_stance_feedback()
            if "stance_near" in record:
                policy.enable_near_stance()
    if policy.form == "adaptive":
        # The input contract is shared by both widths. Validate the internal
        # size against a closed set before allocating or copying parameters.
        origin = np.asarray(record.get("origin"))
        if origin.ndim != 2 or origin.shape[0] != 1:
            raise ValueError("Invalid basketball policy weights for origin")
        if origin.shape[1] != policy.origin.shape[1]:
            policy.reset_feedback(origin.shape[1])
        if "finger_sensor" in record:
            if "relaxed_lift" not in record["contract"]:
                raise ValueError("Finger feedback requires the relaxed-lift court")
            policy.enable_finger_feedback()
            if np.shape(record.get("direction")) == (
                policy.direction.shape[0],
                policy.direction.shape[1] + policy.scale.numel(),
            ):
                policy.enable_transition()
        if "residual.0.weight" in record:
            policy.enable_residual()
        if "ball_response.radius" in record:
            policy.enable_ball_response()
            if "ball_response.pressure" in record:
                policy.ball_response.enable_pressure()
            if "ball_response.material.0.weight" in record:
                policy.ball_response.enable_material()
            if "ball_response.forecast.0.weight" in record:
                policy.ball_response.enable_forecast()
            if "ball_response.clearance.0.weight" in record:
                policy.ball_response.enable_clearance()
            if "ball_response.nominal.0.weight" in record:
                policy.ball_response.enable_pressure_inverse()
            if any(key.startswith("ball_response.trim.") for key in record):
                policy.ball_response.enable_encoder_trim()
            if "ball_response.substep_head.0.weight" in record:
                policy.ball_response.enable_substep_correction()
                if "ball_response.substep_wave" in record:
                    policy.ball_response.enable_substep_pulse(len(policy.base))
                if "substep_stance" in record:
                    policy.enable_substep_stance()
        if "entry_wave" in record:
            policy.install_entry_wave(record["entry_wave"])
        if "near_reach" in record:
            extra = np.asarray(record["near_reach"])
            if extra.shape != (1,) or extra.dtype.kind not in "fiu":
                raise ValueError("Invalid basketball policy weights for near reach")
            policy.enable_near_reach(float(extra[0]))
        if "lift_feedback.projection" in record:
            policy.enable_lift_feedback()
        if "support_feedback.projection" in record:
            shape = np.shape(record.get("support_feedback.waves"))
            if len(shape) != 3:
                raise ValueError("Invalid basketball support weights")
            policy.enable_support_feedback(grip_history.support_from_steps(shape[1]))
        if "wrist_feedback.wave" in record:
            policy.enable_wrist_feedback()
            if "wrist_feedback.compact.0.weight" in record:
                policy.wrist_feedback.enable_aim(policy)
        if "handoff_wave" in record:
            policy.install_handoff_wave(record["handoff_wave"])
        if "hold_feedback.wave" in record:
            policy.enable_hold_feedback()
            if "hold_feedback.corner" in record:
                policy.hold_feedback.enable_corner()
            if "hold_feedback.centered.weights" in record:
                policy.hold_feedback.enable_centered()
            if "hold_feedback.cadence.drive" in record:
                policy.hold_feedback.enable_cadence()
            if "hold_feedback.palm.palm" in record:
                policy.hold_feedback.enable_palm(policy)
                if "hold_feedback.palm.load.sense" in record:
                    policy.hold_feedback.palm.enable_load()
                if "hold_feedback.palm.avoidance.pulse" in record:
                    policy.hold_feedback.palm.enable_avoidance(policy)
                    if "hold_feedback.palm.avoidance.aim.0.weight" in record:
                        policy.hold_feedback.palm.avoidance.enable_aim()
                    if "hold_feedback.palm.avoidance.retreat_cm" in record:
                        policy.hold_feedback.palm.avoidance.enable_retreat_limit()
                    if "hold_feedback.palm.avoidance.margin_mm" in record:
                        policy.hold_feedback.palm.avoidance.enable_margin()
                    if "hold_feedback.palm.avoidance.delayed.pulse" in record:
                        policy.hold_feedback.palm.avoidance.enable_delayed()
                        if (
                            "hold_feedback.palm.avoidance.delayed.pressure.pulse"
                            in record
                        ):
                            policy.hold_feedback.palm.avoidance.delayed.enable_pressure()
                        if "hold_feedback.palm.avoidance.delayed.near.pulse" in record:
                            policy.hold_feedback.palm.avoidance.delayed.enable_near()
                    if "hold_feedback.palm.avoidance.overlap" in record:
                        policy.hold_feedback.palm.avoidance.enable_overlap()
                    if "hold_feedback.palm.avoidance.release.estimate" in record:
                        policy.hold_feedback.palm.avoidance.enable_release()
                if "hold_feedback.palm.direct.0.weight" in record:
                    policy.hold_feedback.palm.enable_direct()
                if "hold_feedback.palm.centered.weights" in record:
                    policy.hold_feedback.palm.enable_centered()
    if policy.form in MULTI_FINGER and set(record) != {
        "kind",
        "contract",
        *dict(policy.named_parameters()),
    }:
        raise ValueError(f"Unexpected {policy.form} policy fields")
    if "extension" in record:
        policy.widen()
    if any(key.startswith("reserve.") for key in record):
        policy.refine_effort(model)
    if "support" in record:
        policy.enable_support(model)
    for name, param in policy.named_parameters():
        data = np.asarray(record.get(name))
        if (
            data.shape != tuple(param.shape)
            or data.dtype.kind not in "fiu"
            or not np.isfinite(data).all()
        ):
            raise ValueError(f"Invalid basketball policy weights for {name}")
        with torch.no_grad():
            param.copy_(torch.from_numpy(data))
    if getattr(policy, "wrist_feedback", None) is not None:
        policy.wrist_feedback.validate()
    if getattr(policy, "hold_feedback", None) is not None:
        policy.hold_feedback.validate()
    return policy, record.get("correction")


def read_policy(model, path):
    return read_checkpoint(model, path)[0]
