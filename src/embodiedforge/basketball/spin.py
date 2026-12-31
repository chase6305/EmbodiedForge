"""An optional distance-dependent backspin adjustment for a guarded G1 throw.

This controller observes a measured hoop vector and the existing arm encoder
history. Calibration with the native simulator happens offline.
"""

import io
import json
from dataclasses import dataclass, fields
from hashlib import sha256

import numpy as np

from .arm_sensors import BIN, CHANNELS, bins
from .grip import HOLD, PHASES, identify_phase
from .recovery import FOLLOW, LIMIT, START

FIRST = 132
LAST = 211
FINAL = 166
REFINE = 174
REFINE_STOP = 191
GRID = np.linspace(2.0, 3.2, 25)
EARLY = 237 + 19 + 17 * CHANNELS + PHASES
LATE = EARLY + (8 + 9) * CHANNELS + 11 * 7
REFINE_WIDTH = EARLY + 6 + 16 * 7 + (11 + 22) * CHANNELS
REFINE_RANK = 16
PRODUCTS = np.triu_indices(REFINE_RANK)
RAD_LIMIT = 0.065
DIFF_LIMIT = 0.019
SHIFT_LIMIT = 0.115
PHASE_CODE = np.eye(PHASES)
GATE_LIMIT = 0.912
ARM_MRAD = 0.20
LATE_MRAD = 0.18
HOLD_RANK = 10
LOAD_RANK = 2
RISK_RANK = 24
QUADRATIC = np.triu_indices(RISK_RANK)
BIAS_FRACTION = 1 - 1 / np.sqrt(1 + HOLD / 16)
PLACEMENT_MRAD = (0.34, 0.24)
UNEXPLAINED_MRAD = 0.056
LOAD_MRAD = 0.010
EFFORT_LIMIT = 0.902
CONTACT_MM = -0.405
SUPPORT_STOP = 585


def parent_id(manifest):
    # Both adjustments are fitted on the same two-arm hold. Their gates are
    # mutually exclusive and neither consumes the other's predictions.
    parent = {
        k: v for k, v in manifest.items() if k not in ("spin", "split_final", "jitter")
    }
    return sha256(json.dumps(parent, sort_keys=True).encode()).hexdigest()


def contract(guarded=False, refined=False, steady=False):
    result = dict(
        kind="g1-overhead-spin-v1",
        observed_through=[FIRST, FINAL],
        distance_m=[2.0, 3.2],
        hold_mrad=[ARM_MRAD, LATE_MRAD],
        peak_forecast_limit=GATE_LIMIT,
        start=FIRST,
        stop_before=LAST,
    )
    if guarded:
        result.update(
            kind="g1-overhead-spin-v2",
            hold_mrad=list(PLACEMENT_MRAD),
            hold_residual_mrad=UNEXPLAINED_MRAD,
            peak_forecast_limit=EFFORT_LIMIT,
            max_predicted_pad_gap_mm=CONTACT_MM,
            grip_ticks=[136, 155],
            placement_rank=HOLD_RANK,
            load_rank=LOAD_RANK,
            load_projection_mrad=LOAD_MRAD,
            risk_rank=RISK_RANK,
            support_ticks=[FOLLOW, START - 1],
            support_joints=15,
        )
    if refined:
        if not guarded:
            raise ValueError("Aim refinement requires a guarded release")
        result.update(
            kind="g1-overhead-spin-v3",
            observed_through=[FIRST, FINAL, REFINE],
            refine_ticks=[REFINE + 1, REFINE_STOP - 1],
            refine_rank=REFINE_RANK,
            refine_limit_rad=RAD_LIMIT,
            refine_step_rad=DIFF_LIMIT,
            refine_request_m=SHIFT_LIMIT,
        )
    if steady:
        if not refined:
            raise ValueError("Extended support requires a refined release")
        result.update(
            kind="g1-overhead-spin-v4",
            support_ticks=[FOLLOW, SUPPORT_STOP - 1],
            ankle_feedback_tick=START,
            refine_scaled_aim=True,
        )
    return result


def features(distance):
    x = (np.asarray(distance) - 2.6) / 0.6
    return np.stack((np.ones_like(x), 0.6 * x, 0.48 * (x * x - 0.5)), axis=-1)


def _bounds(coefficients):
    """Extrema of each distance polynomial, including any interior vertex."""
    a, b, c = coefficients
    a, b, c = a - 0.24 * c, 0.6 * b, 0.48 * c
    x = np.divide(-b, 2 * c, out=np.zeros_like(b), where=np.abs(b) < 2 * np.abs(c))
    middle = a + x * (b + c * x)
    return np.minimum(a + c - np.abs(b), middle), np.maximum(a + c + np.abs(b), middle)


def early_features(history, factors, plan, phase):
    """Only the already queued commands. The pulse has not been applied yet."""
    return np.concatenate(
        (history, factors, plan[133:200:4, 14:].ravel(), PHASE_CODE[phase])
    )


def late_features(early, recent, phase, change):
    """Use the actual controller times and a second view aligned by motor phase."""
    arm = recent[:, 14:]
    aligned = arm[2 + phase : 26 + phase].reshape(8, 3, CHANNELS).mean(1)
    ordinary = arm.reshape(9, 4, CHANNELS).mean(1)
    return np.concatenate((early, aligned.ravel(), ordinary.ravel(), change.ravel()))


def directions(target, request):
    d = (target[..., 0] - 2.6) / 0.6
    basis = np.stack(
        (np.ones_like(d), d, d * d - 1 / 3, target[..., 1] / 0.075), axis=-1
    )
    return (request[..., :, None] * basis[..., None, :]).reshape(*target.shape[:-1], 8)


def _linear(x, w):
    # All matrices are fixed before the control loop starts. Avoid running
    # a multithreaded BLAS operation for a single sensor row.
    y = w[0] + np.einsum("i,ij->j", x, w[1:])
    if not np.isfinite(y).all():
        raise ArithmeticError("Nonfinite backspin forecast")
    return y


def centered(error):
    """Whiten a constant bias with one quarter of the per-tick noise SD."""
    return error - BIAS_FRACTION * error.mean(-2, keepdims=True)


def gate_features(x, projection):
    """Quadratic interactions in a low-rank projection of the early inputs."""
    if projection is None:
        return x
    if x.ndim == 1:
        z = _linear(x, projection)
    else:
        z = projection[0] + x @ projection[1:]
    z = np.clip(z, -4, 4)
    i, j = QUADRATIC
    return np.concatenate((x, 0.0005 * z[..., i] * z[..., j]), axis=-1)


def pulse(distance, coefficients, response):
    u = np.einsum("i,itj->tj", features(distance), coefficients)
    j = int(np.clip(np.searchsorted(GRID, distance), 1, len(GRID) - 1))
    a = (distance - GRID[j - 1]) / (GRID[j] - GRID[j - 1])
    q = (1 - a) * response[j - 1] + a * response[j]
    return u, q


@dataclass
class Decision:
    """One causal decision per attempt. A declined request changes no targets."""

    reason: str
    phase: int | None = None
    rms: float | None = None
    forecast: float | None = None
    unexplained: float | None = None
    load_projection: float | None = None
    pad_gap: float | None = None
    early: np.ndarray | None = None
    prior: np.ndarray | None = None
    commands: np.ndarray | None = None
    response: np.ndarray | None = None
    scale: float = 1.0
    request: np.ndarray | None = None
    refinement: np.ndarray | None = None
    refine_peak: float = 0.0

    @property
    def active(self):
        return self.commands is not None

    def metrics(self):
        result = dict(spin_active=self.active, spin_gate=self.reason)
        if self.phase is not None:
            result.update(spin_phase_ticks=self.phase, spin_hold_mrad=self.rms)
        if self.forecast is not None:
            result["spin_peak_forecast"] = self.forecast
        if self.unexplained is not None:
            result["spin_unexplained_mrad"] = self.unexplained
            result["spin_load_projection_mrad"] = self.load_projection
        if self.pad_gap is not None:
            result["spin_pad_forecast_mm"] = self.pad_gap
        if self.active:
            result.update(
                spin_scale=self.scale,
                spin_peak_delta_rad=float(np.max(np.abs(self.commands))),
            )
        if self.request is not None:
            result["spin_aim_request_m"] = self.request.tolist()
        if self.refinement is not None:
            result.update(
                spin_refine_request_m=self.refinement.tolist(),
                spin_refine_peak_rad=self.refine_peak,
            )
        return result

    def recent(self, angles, stop):
        recent = angles[130:stop].copy()
        # angles[0] is tick 1. Command k first moves reading k+phase+1.
        count = stop - FIRST - self.phase
        if count > 0:
            recent[-count:] -= self.response[:count] * self.scale
        return recent

    def apply(self, model, plan, start, stop):
        from .residual import add_residual

        cmd = self.commands[start - FIRST : stop - FIRST]
        scale = add_residual(model, plan[start:stop], cmd)
        self.scale = min(self.scale, scale)

    def readings(self, plan, angles):
        recent = self.recent(angles, FINAL)
        change = plan[154:187:3, 22:] - self.prior
        return late_features(self.early, recent, self.phase, change)

    def correct(self, model, plan, angles, policy):
        from .residual import add_residual

        if self.scale < 1:
            return
        x = self.readings(plan, angles)
        # Fade out the stochastic correction as the hold approaches the
        # exact reference. Keep the deterministic adjoint solution there.
        blend = np.clip((self.rms - 0.005) / 0.035, 0.0, 1.0)
        request = -np.clip(_linear(x, policy.aim), -0.09, 0.09) * blend
        delta = np.einsum(
            "i,itj->tj", directions(self.early[:2], request), policy.adjustment
        )
        scale = min(1.0, 0.08 / max(float(np.abs(delta).max()), 1e-12))
        scale *= add_residual(model, plan[FINAL:LAST], delta * scale)
        self.request = request * scale
        self.scale = min(self.scale, scale)

    def refine_inputs(self, plan, angles):
        """Raw readings through 174. The new action starts at 175."""
        recent = angles[130:REFINE, 14:]
        phase = recent[1 + self.phase : 34 + self.phase]
        return np.concatenate(
            (
                self.early,
                [self.rms, self.unexplained, self.pad_gap, self.forecast],
                self.request,
                plan[154:186:2, 22:].ravel(),
                phase.reshape(11, 3, CHANNELS).mean(1).ravel(),
                recent.reshape(22, 2, CHANNELS).mean(1).ravel(),
            )
        )

    def refine(self, model, plan, angles, policy):
        """Bound amplitude and slew together, preserving the learned shape."""
        from .residual import add_residual

        if self.request is None or self.rms <= 0.005:
            return
        # The longer support fit also calibrates the second correction
        # on the request actually sent after travel/amplitude scaling.
        if self.scale < 1 and not policy.steady:
            return
        x = self.refine_inputs(plan, angles)
        forecast = _linear(x, policy.refine_projection)
        z = forecast[2:].clip(-4, 4)
        i, j = PRODUCTS
        error = forecast[:2] + np.einsum("i,ij->j", z[i] * z[j], policy.refine_products)
        blend = min(1.0, (self.rms - 0.005) / 0.035)
        request = -error.clip(-SHIFT_LIMIT, SHIFT_LIMIT) * blend
        delta = np.einsum(
            "i,itj->tj", directions(self.early[:2], request), policy.refine_adjustment
        )
        peak = float(np.abs(delta).max())
        step = float(np.abs(np.diff(delta, axis=0)).max())
        scale = min(1.0, RAD_LIMIT / max(peak, 1e-12), DIFF_LIMIT / max(step, 1e-12))
        scale *= add_residual(model, plan[REFINE:REFINE_STOP], delta * scale)
        self.refinement = request * scale
        self.refine_peak = peak * scale
        self.scale = min(self.scale, scale)


@dataclass(frozen=True)
class Spin:
    commands: np.ndarray
    response: np.ndarray
    reference: np.ndarray
    gate: np.ndarray
    aim: np.ndarray
    adjustment: np.ndarray
    placement: np.ndarray | None = None
    projection: np.ndarray | None = None
    support: np.ndarray | None = None
    refine_projection: np.ndarray | None = None
    refine_products: np.ndarray | None = None
    refine_adjustment: np.ndarray | None = None

    @property
    def guarded(self):
        return self.placement is not None

    @property
    def refined(self):
        return self.refine_projection is not None

    @property
    def steady(self):
        return getattr(self.support, "shape", None) == (3, SUPPORT_STOP - FOLLOW, 15)

    def __post_init__(self):
        if any(
            (v is not None) != self.guarded for v in (self.projection, self.support)
        ):
            raise ValueError("Incomplete backspin guard")
        if (self.refined and not self.guarded) or any(
            (v is not None) != self.refined
            for v in (self.refine_products, self.refine_adjustment)
        ):
            raise ValueError("Incomplete backspin aim refinement")
        shapes = [
            (self.commands, (3, LAST - FIRST, 29)),
            (self.response, (len(GRID), FINAL - FIRST, 29)),
            (self.reference, (PHASES, HOLD // BIN, CHANNELS)),
            (self.aim, (LATE + 1, 2)),
            (self.adjustment, (8, LAST - FINAL, 29)),
        ]
        if self.guarded:
            stop = SUPPORT_STOP if self.steady else START
            shapes.extend(
                (
                    (
                        self.placement,
                        (PHASES, HOLD_RANK + LOAD_RANK, HOLD // BIN * CHANNELS),
                    ),
                    (self.projection, (EARLY + 1, RISK_RANK)),
                    (self.gate, (EARLY + 1 + len(QUADRATIC[0]), 10)),
                    (self.support, (3, stop - FOLLOW, 15)),
                )
            )
        else:
            shapes.append((self.gate, (EARLY + 1, 9)))
        if self.refined:
            shapes.extend(
                (
                    (self.refine_projection, (REFINE_WIDTH + 1, REFINE_RANK + 2)),
                    (self.refine_products, (len(PRODUCTS[0]), 2)),
                    (self.refine_adjustment, (8, REFINE_STOP - REFINE, 29)),
                )
            )
        for value, shape in shapes:
            if (
                not isinstance(value, np.ndarray)
                or value.shape != shape
                or value.dtype != np.float64
                or not np.isfinite(value).all()
            ):
                raise ValueError("Invalid backspin calibration")
        if self.refined and (
            self.refine_adjustment[:, (0, -1)].any()
            or self.refine_adjustment[:, :, :14].any()
            or np.abs(self.refine_adjustment).max() > 2
        ):
            raise ValueError("Invalid backspin refinement support")
        if self.guarded and not np.allclose(
            self.placement @ self.placement.transpose(0, 2, 1),
            np.eye(HOLD_RANK + LOAD_RANK),
            rtol=0,
            atol=1e-9,
        ):
            raise ValueError("Invalid placement basis")
        if self.guarded:
            lower, upper = _bounds(self.support)
            slow, fast = _bounds(np.diff(self.support, axis=1))
            if (
                self.support[:, (0, -1)].any()
                or lower.min() < -0.14
                or upper.max() > 0.14
                or slow.min() < -0.010
                or fast.max() > 0.010
            ):
                raise ValueError("Out-of-range post-release support")
        candidates = np.einsum("di,itj->dtj", features(GRID), self.commands)
        if (
            self.commands[:, 0].any()
            or self.commands[:, 202 - FIRST :].any()
            or np.abs(candidates).max() > 0.58
            or np.abs(np.diff(candidates, axis=1)).max() > 0.09
            or np.abs(self.response).max() > 0.55
            or np.abs(self.reference).max() > 4
            or self.adjustment[:, 0].any()
            or self.adjustment[:, 194 - FINAL :].any()
            or self.adjustment[:, :, :14].any()
            or np.abs(self.adjustment).max() > 4
        ):
            raise ValueError("Out-of-range backspin calibration")

    def balance(self, distance):
        """Reserve the arm targets. Long fits overlap closed-loop damping."""
        change = np.einsum("i,itj->tj", features(distance), self.support)
        return np.pad(change, ((0, 0), (0, 14)))

    def check_support(self, model, recovery):
        """Leave both signs of ankle feedback available at every distance."""
        if not self.steady:
            return
        from .motion import reference

        if recovery is None or recovery.follow is None:
            raise ValueError("Extended support requires a follow-through")
        _, prior = reference(model)
        base = np.vstack(
            (
                prior[FOLLOW:START] + recovery.follow,
                recovery.targets[: SUPPORT_STOP - START],
            )
        )[:, :15]
        coeff = self.support.copy()
        coeff[0] += base
        lower, upper = _bounds(coeff)
        reserve = np.zeros_like(lower)
        reserve[START - FOLLOW :, [4, 10]] = LIMIT
        lo, hi = model.jnt_range[1:16].T
        decel, accel = _bounds(np.diff(coeff, axis=1))
        step = np.full((len(decel), 1), 0.06)
        step[START - FOLLOW - 1 :] = 0.04
        if (
            (lower < lo + reserve).any()
            or (upper > hi - reserve).any()
            or (decel < -step).any()
            or (accel > step).any()
        ):
            raise ValueError("Invalid support transition or ankle reserve")

    def choose(self, state, model, plan):
        if state.noisy or state.selection is None or state.selection.rejected:
            return Decision("tracking")
        d = float(np.linalg.norm(state.measured))
        if not GRID[0] <= d <= GRID[-1]:
            return Decision("range")
        filt = state.policy.joint_filter
        arm = bins(filt.joints(state.angles[:HOLD]))
        phase = identify_phase(arm, filt.first.noisy.phases)
        err = (arm - self.reference[phase]) * 1000
        rms = float(np.sqrt(np.mean(err**2)))
        result = Decision("hold", phase, rms)
        arm, late = PLACEMENT_MRAD if self.guarded else (ARM_MRAD, LATE_MRAD)
        if rms > arm or np.mean(err[-4:] ** 2) > late**2:
            return result
        if self.guarded:
            # Subtract the low-dimensional effect of changing the initial
            # ball position. A poor fit can indicate changed drive gains,
            # a different ball or unreliable measurements.
            signal = centered(err).ravel()
            basis = self.placement[phase]
            coeff = np.einsum("ij,j->i", basis, signal)
            residual = signal - np.einsum(
                "i,ij->j", coeff[:HOLD_RANK], basis[:HOLD_RANK]
            )
            result.unexplained = float(np.sqrt(np.mean(residual**2)))
            # A systematic shift along a known ball/drive response can be
            # much smaller than the residual noise across all channels.
            result.load_projection = float(
                np.linalg.norm(coeff[HOLD_RANK:]) / np.sqrt(signal.size)
            )
            if (
                result.unexplained > UNEXPLAINED_MRAD
                or result.load_projection > LOAD_MRAD
            ):
                result.reason = "dynamics"
                return result
        early = early_features(state.previous, state.factors, plan, phase)
        score = _linear(gate_features(early, self.projection), self.gate)
        result.forecast = float(score[:7].max())
        if self.guarded:
            result.pad_gap = float(score[9])
            if result.pad_gap > CONTACT_MM:
                result.reason = "grip"
                return result
        limit = EFFORT_LIMIT if self.guarded else GATE_LIMIT
        if result.forecast > limit or np.max(np.abs(score[7:9])) > 0.085:
            result.reason = "forecast"
            return result
        cmd, q = pulse(d, self.commands, self.response)
        lower, upper = model.jnt_range[1:30].T
        proposed = plan[FIRST:LAST] + cmd
        if (proposed < lower).any() or (proposed > upper).any():
            result.reason = "travel"
            return result
        result.reason = "active"
        result.commands, result.response = cmd, q
        result.early = early
        result.prior = plan[154:187:3, 22:].copy()
        return result

    def payload(self, manifest):
        stream = io.BytesIO()
        arrays = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) is not None
        }
        np.savez_compressed(stream, parent=parent_id(manifest), **arrays)
        return stream.getvalue()

    @classmethod
    def load(cls, payload, manifest):
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            guarded = "placement" in data
            refined = "refine_projection" in data
            names = [
                f.name
                for f in fields(cls)
                if (guarded or f.name not in ("placement", "projection", "support"))
                and (refined or not f.name.startswith("refine_"))
            ]
            if (
                set(data.files) != {"parent", *names}
                or len(data.files) != len(names) + 1
                or data["parent"].shape != ()
                or data["parent"].item() != parent_id(manifest)
            ):
                raise ValueError(
                    "Backspin requires the original steering, court and recovery"
                )
            result = cls(**{name: data[name] for name in names})
        for name in names:
            getattr(result, name).flags.writeable = False
        return result
