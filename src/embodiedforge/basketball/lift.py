"""Two-axis correction of an overhead shot using only past samples."""

import numpy as np
import torch
from torch import nn

from .motion import DECISION, LATE_INPUTS, LIFT_STEP, WINDOW, correction_contract

STEPS = DECISION + WINDOW - LIFT_STEP
FEATURES = 1 + LATE_INPUTS + LATE_INPUTS * (LATE_INPUTS + 1) // 2


class LiftCorrection(nn.Module):
    """Project a quadratic sensor estimate onto smooth arm and waist motions."""

    def __init__(self, mean, transform, weights, basis, *, curvature=False):
        super().__init__()
        if type(curvature) is not bool:
            raise ValueError("Invalid lift curvature")
        self.curvature = curvature
        for name, data, shape in (
            ("mean", mean, (LATE_INPUTS,)),
            ("transform", transform, (LATE_INPUTS, LATE_INPUTS)),
            ("weights", weights, (FEATURES, 2)),
            ("basis", basis, (6 if curvature else 4, STEPS, 29)),
        ):
            array = np.asarray(data)
            if (
                array.shape != shape
                or array.dtype.kind not in "fiu"
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"Invalid lift controller {name}")
            self.register_buffer(name, torch.as_tensor(array, dtype=torch.float64))
        i, j = torch.triu_indices(LATE_INPUTS, LATE_INPUTS)
        self.register_buffer("products", i * LATE_INPUTS + j)
        self.register_buffer("maximum", torch.tensor([0.42, 0.20], dtype=torch.float64))

    def coefficients(self, observation, *, feature_limit=6.0):
        z = ((observation - self.mean) @ self.transform).clamp(
            -feature_limit, feature_limit
        )
        products = (z.unsqueeze(2) * z.unsqueeze(1)).flatten(1)
        features = torch.cat(
            (torch.ones_like(z[:, :1]), z, products[:, self.products]), dim=1
        )
        error = (features @ self.weights).clamp(-self.maximum, self.maximum)
        distance = (observation[:, :1] - 2.6) / 0.6
        factors = [error, error * distance]
        if self.curvature:
            factors.append(error * (distance.square() - 1 / 3))
        return torch.cat(factors, dim=1)

    def forward(self, observation):
        factors = self.coefficients(observation)
        return (factors @ self.basis.flatten(1)).reshape(-1, STEPS, 29)

    @torch.no_grad()
    def act(self, observation):
        x = torch.as_tensor(observation, dtype=self.mean.dtype)
        return self(x[None])[0].numpy()

    def record(self):
        return {
            "kind": "g1-overhead-lift",
            "contract": correction_contract("overhead"),
            "curvature": self.curvature,
            **{
                key: getattr(self, key).tolist()
                for key in ("mean", "transform", "weights", "basis")
            },
        }

    @classmethod
    def load(cls, record):
        if (
            not isinstance(record, dict)
            or record.get("kind") != "g1-overhead-lift"
            or record.get("contract") != correction_contract("overhead")
        ):
            raise ValueError("Incompatible overhead lift controller")
        return cls(
            *(record.get(k) for k in ("mean", "transform", "weights", "basis")),
            curvature=record.get("curvature", False),
        )


class DelayedJointLift(nn.Module):
    """Use the same APG directions for the additional joint-only estimate."""

    def __init__(self, record):
        super().__init__()
        self.base = LiftCorrection.load(record)
        if not isinstance(record.get("joint_residual"), dict):
            raise ValueError("Missing delayed joint readout")
        values = record["joint_residual"]
        self.residual = LiftCorrection(
            *(values.get(k) for k in ("mean", "transform", "weights")),
            self.base.basis.numpy(),
            curvature=self.base.curvature,
        )
        self.residual.maximum.fill_(0.13)

    def forward(self, observation):
        coeff = self.base.coefficients(observation)
        change = self.residual.coefficients(observation, feature_limit=5.0)
        return ((coeff + change) @ self.base.basis.flatten(1)).reshape(-1, STEPS, 29)


class PhaseCorrection(nn.Module):
    """Switch the frozen feedback basis using a measured hip angle."""

    def __init__(self, fast, delayed, threshold):
        super().__init__()
        from .motion import LATE_FIELDS

        self.fast = fast
        self.delayed = delayed
        self.index = 4 + LATE_FIELDS.index("hip_pitch")
        self.threshold = float(threshold)

    def forward(self, observation):
        late = observation[:, self.index] < self.threshold
        return torch.where(
            late[:, None, None], self.delayed(observation), self.fast(observation)
        )

    @torch.no_grad()
    def act(self, observation):
        return self(torch.as_tensor(observation, dtype=torch.float64)[None])[0].numpy()


def phase_thresholds(model):
    """Midpoint between 4 and 6 ms lag on the fixed hold reference.

    Waist pitch is available at the first decision even with no camera.
    Hip angle from the first lift window is shared by every ONNX caller.
    Both measurements are taken before the correction is issued.
    """
    from .calibration_rollout import _native, _ready
    from .motion import AVERAGE, LATE_FIELDS, LIFT_SAMPLES, measure_late, reference
    from .observer import ENDS

    _, commands = reference(model)
    angles = []
    for delay in (2, 3):
        start = _ready(model, np.zeros((1, 3)), delay)
        end = ENDS[-1]
        waist = start[0, end - AVERAGE : end, 7 + 14].mean()
        later = _native(model, start[:, -1], commands[DECISION : LIFT_SAMPLES[-1]])
        states = np.concatenate((start, later), axis=1)
        readings = measure_late(states, first_step=1, ends=LIFT_SAMPLES)
        angles.append([waist, readings[0, 0, LATE_FIELDS.index("hip_pitch")]])
    if np.any(np.subtract(*angles) <= 0):
        raise ValueError("The reference does not separate the two motion phases")
    return np.mean(angles, axis=0).tolist()
