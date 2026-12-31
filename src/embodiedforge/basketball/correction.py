"""One Gauss-Newton policy update for a late, sensor-conditioned correction.

A smooth control direction is derived from the actual release adjoint.
Along that direction every calibration shot gives one linearized residual
and its own analytic sensitivity. The small regularized least-squares
problem shares the feedback coefficients across all domain variants.
"""

from itertools import combinations_with_replacement, product

import numpy as np
import torch
from torch import nn

from .adjoint import LaunchAdjoint
from .calibration_rollout import _drive_settings, _native
from .camera import Calibration, calibration_features
from .launch import crossing, launch, release_state
from .motion import (
    CORRECTION_STEP,
    DECISION,
    LATE_INPUTS,
    SENSE,
    TAIL,
    WINDOW,
    correction_contract,
    measure_late,
    reference,
    sensor_noise,
)
from .observer import fit_bias_estimator, history, window_means
from .policy import GRIP_KNOT, grip_signal, prefix
from .scene import build_scene

MAX_SHIFT = 0.15


class Correction(nn.Module):
    """Map early observations and two late sensor windows to bounded PD deltas."""

    def __init__(self, center, *, wide_grip=False, curvature=False):
        super().__init__()
        self.wide_grip = wide_grip
        self.curvature = curvature
        # All monomials of total degree <= 4 in aim x, aim y and grip offset.
        indices = list(combinations_with_replacement(range(4), 4))
        self.register_buffer("indices", torch.tensor(indices))
        self.register_buffer("center", center.detach().clone())
        self.register_buffer("basis", torch.zeros((TAIL, 29), dtype=torch.float64))
        width = len(indices) + 5 * (LATE_INPUTS - 4)
        if wide_grip:
            # Eight extra terms and two sensor couplings per outer region.
            width += 16 + 4 * (LATE_INPUTS - 4)
        if curvature:
            width += (10 if wide_grip else 8) * (LATE_INPUTS - 4)
        self.register_buffer("mean", torch.zeros(width, dtype=torch.float64))
        self.register_buffer("weight", torch.zeros(width, dtype=torch.float64))

    def features(self, obs):
        x = (obs[:, 0] - 2.6) / 0.6
        y = obs[:, 1] / 0.1
        bound = 2.2 if self.wide_grip else 1.4
        e = grip_signal(obs, self.center).clamp(-bound, bound)
        values = torch.stack((torch.ones_like(x), x, y, e), dim=1)
        polynomial = values[:, self.indices].prod(dim=2)
        # The same late displacement has different implications at the
        # near and far edges of the court, especially when the ball slips.
        terms = [torch.ones_like(x), x, e, x * e, y]
        if self.wide_grip:
            # Match the change of slope of the first policy at each knot.
            far = (e - GRIP_KNOT).clamp_min(0)
            near = (-e - GRIP_KNOT).clamp_min(0)
            outer = torch.stack(
                [
                    v
                    for h in (near, far)
                    for v in (
                        h,
                        h * x,
                        h * y,
                        h * x * x,
                        h * x * y,
                        h * h,
                        h * h * x,
                        h * h * h,
                    )
                ],
                dim=1,
            )
            polynomial = torch.cat((polynomial, outer), dim=1)
            terms.extend((far, near, far * x, near * x))
        if self.curvature:
            # At long distances a small change in the final release velocity
            # has a larger effect on range. Fit this dependence separately
            # from the nominal fourth-degree aiming polynomial.
            t = 2 * x.square() - 1
            terms.extend(
                (
                    t,
                    t * e,
                    e.square(),
                    e.square() * x,
                    4 * x**3 - 3 * x,
                    x * y,
                    e * y,
                    y.square(),
                )
            )
            if self.wide_grip:
                terms.extend((near * t, far * t))
        coupling = torch.stack(terms, dim=1)
        sensors = coupling[:, :, None] * obs[:, None, 4:]
        return torch.cat((polynomial, sensors.flatten(1)), dim=1)

    def forward(self, obs):
        change = (self.features(obs) - self.mean) @ self.weight
        # Leave already centred shots alone. Limit the requested displacement
        # to the local operating region of the linearization.
        gate = ((change.abs() - 0.004) / 0.004).clamp(0.0, 1.0)
        # Lateral targets outside the calibration grid can cause the degree
        # four features to extrapolate rapidly. Fade to the first pass.
        gate = gate * ((0.11 - obs[:, 1].abs()) / 0.03).clamp(0.0, 1.0)
        return (gate * change.clamp(-MAX_SHIFT, MAX_SHIFT))[:, None, None] * self.basis

    @torch.no_grad()
    def act(self, obs):
        return self(torch.as_tensor(obs, dtype=self.basis.dtype)[None])[0].numpy()

    def record(self):
        return {
            "contract": correction_contract(),
            "wide_grip": self.wide_grip,
            "curvature": self.curvature,
            **{key: getattr(self, key).tolist() for key in ("basis", "mean", "weight")},
        }

    @classmethod
    def load(cls, center, record):
        if (
            not isinstance(record, dict)
            or record.get("contract") != correction_contract()
            or type(record.get("wide_grip", False)) is not bool
            or type(record.get("curvature", False)) is not bool
        ):
            raise ValueError("Incompatible correction observation or timing")
        result = cls(
            center,
            wide_grip=record.get("wide_grip", False),
            curvature=record.get("curvature", False),
        )
        for key in ("basis", "mean", "weight"):
            dest = getattr(result, key)
            source = np.asarray(record.get(key))
            if (
                source.shape != tuple(dest.shape)
                or source.dtype.kind not in "fiu"
                or not np.isfinite(source).all()
            ):
                raise ValueError("Invalid correction coefficients")
            dest.copy_(torch.from_numpy(source))
        return result


def _basis(policy, sim):
    initial, ball = prefix(sim.model, np.zeros((1, 3)))
    obs = torch.cat((ball.new_tensor([[2.60, 0.0]]), ball), dim=1)
    commands = policy(obs).detach()
    state = _native(sim.model, initial.numpy(), commands[:, :-TAIL].numpy())[:, -1]
    tail = commands[:, -TAIL:].requires_grad_()
    states = launch(sim, torch.tensor(state), tail)
    xy, _ = crossing(release_state(states))
    (gx,) = torch.autograd.grad(xy[0, 0], tail)
    # Minimum coefficient norm for a unit first-order range correction.
    t = np.arange(TAIL)[:, None] / TAIL
    pulses = np.cos(np.clip((t - [0.38, 0.62]) / 0.38, -1, 1) * np.pi / 2) ** 2
    projection = pulses.T @ gx[0, :, 15:].numpy()
    scale = np.sum(projection**2)
    if not np.isfinite(scale) or scale < 1e-10:
        raise ArithmeticError("No usable late launch derivative")
    return np.pad(pulses @ projection / scale, ((0, 0), (15, 0)))


def _sample(
    sim,
    policy,
    correction,
    rng,
    n,
    delay,
    *,
    clean=False,
    centered=False,
    pose=False,
    high_noise=False,
):
    model = sim.model
    q, controls = reference(model)
    targets = rng.uniform([2.0, -0.07], [3.2, 0.07], size=(n, 2))
    # Randomize only the starting pose. Neither initial velocities nor
    # subsequent ball coordinates are controlled.
    starts = np.tile(np.r_[q, np.zeros(model.nv)], (n, 1))
    if not centered:
        extent = 0.00535 if correction.wide_grip else 0.003
        starts[:, 36:39] += rng.uniform(-1, 1, (n, 3)) * [extent, 0.002, 0.002]
    if pose:
        starts[:, [22, 29]] += rng.uniform(-0.0008, 0.0008, (n, 1))
        starts[:, [7, 13]] += rng.uniform(-0.00024, 0.00024, (n, 1))
    lead = np.pad(controls[:DECISION], ((delay, 0), (0, 0)), mode="edge")
    first = _native(model, starts, lead)
    ball = first[:, SENSE.start - 1 : SENSE.stop - 1, :].mean(1)[:, [36, 38]]
    sigma, angles = (0.00085, 0.00034) if high_noise else (0.00018, 0.0001)
    camera, encoder, _ = sensor_noise(
        rng, (n,), camera=0.0 if clean else sigma, encoder=0.0 if clean else angles
    )
    if not clean:
        camera += rng.uniform(-0.0003, 0.0003, (n, 1, 2))
    early = np.c_[targets, ball + camera[:, 0]]
    with torch.no_grad():
        actions = policy(torch.from_numpy(early))
    middle = _native(model, first[:, -1], actions[:, :-TAIL].numpy())
    sensors = measure_late(middle, first_step=DECISION + delay + 1)
    grip = window_means(history(first[:, : SENSE.stop - 1]))
    tracks = calibration_features(first, middle, grip, sensors, early)
    sensors[:, :, :2] += camera[:, 1:]
    sensors[:, :, 2:] += encoder
    full = np.c_[early, sensors.reshape(n, -1)]
    features = correction.features(torch.from_numpy(full)).numpy()
    amount = torch.zeros((n, 1, 1), dtype=torch.float64, requires_grad=True)
    tail = actions[:, -TAIL:] + correction.basis * amount
    states = launch(sim, torch.tensor(middle[:, -1]), tail)
    xy, _ = crossing(release_state(states))
    error = xy[:, 0] - torch.tensor(targets[:, 0])
    (sensitivity,) = torch.autograd.grad(error.sum(), amount)
    return features, error.detach().numpy(), sensitivity.numpy().ravel(), grip, tracks


def _drive_samples(policy, result, source, rng, batch, physics, threads):
    for variant in _drive_settings():
        sim = LaunchAdjoint.build(
            source, dynamics=variant, physics=physics, threads=threads, form=policy.form
        )
        for centered, delay in product((False, True), (0, 1, 2)):
            yield _sample(
                sim,
                policy,
                result,
                rng,
                batch,
                delay,
                clean=delay == 0,
                centered=centered,
            )
        for delay in (0, 1, 2, 5):
            yield _sample(sim, policy, result, rng, batch, delay, pose=True)


def _regression(jac, target, error, *, clean, standard):
    """Fit bounded local range updates, with Huber IRLS for mixed drive data."""
    n, width = jac.shape
    if n == standard:
        damping = np.eye(width) * n * (0.00002**2)
        return np.linalg.solve(jac.T @ jac + damping, jac.T @ target)
    # Large errors can be far outside the local linearization. Keep a clean
    # nominal anchor so they don't bias the entire correction toward a miss.
    influence = np.minimum(1.0, 0.09 / np.maximum(0.0001, abs(error))) ** 2
    influence[:clean] *= 12.0
    influence[standard:] *= 0.5
    damping = np.eye(width) * n * (0.000035**2)
    weight = influence
    for _ in range(8):
        weighted = jac.T * weight
        coefficients = np.linalg.solve(weighted @ jac + damping, weighted @ target)
        residual = abs(jac @ coefficients - target)
        weight = influence * np.minimum(1.0, 0.012 / np.maximum(1e-8, residual))
    return coefficients


def calibrate(
    policy,
    source,
    *,
    batch=44,
    seed=26353,
    physics="mujoco",
    threads=1,
    drives=False,
    curvature=False,
    long_delays=False,
):
    if type(batch) is not int or batch < 1:
        raise ValueError("Calibration batch must be positive")
    if policy.form == "overhead":
        from .lift_training import calibrate_lift

        return calibrate_lift(
            policy,
            source,
            batch=batch,
            seed=seed,
            physics=physics,
            threads=threads,
            drives=drives,
            curvature=curvature,
            long_delays=long_delays,
        )
    if long_delays:
        raise ValueError("--long-delays requires an overhead policy")
    rng = np.random.default_rng(seed)
    delay_rng = np.random.default_rng([seed, 1])
    noise_rng = np.random.default_rng([seed, 2])
    result = Correction(
        policy.center, wide_grip=policy.extension is not None, curvature=curvature
    )
    samples = []
    for mass, friction in product((0.605, 0.58, 0.63), (0.9, 0.73, 0.775, 1.06)):
        sim = LaunchAdjoint.build(
            source,
            mass=mass,
            friction=friction,
            physics=physics,
            threads=threads,
            form=policy.form,
        )
        if not samples:
            result.basis.copy_(torch.from_numpy(_basis(policy, sim)))
            for centered in (True, False):
                for _ in range(4):
                    samples.append(
                        _sample(
                            sim,
                            policy,
                            result,
                            rng,
                            batch,
                            0,
                            clean=True,
                            centered=centered,
                        )
                    )
                if centered:
                    clean = len(samples) * batch
        for delay, pose in product((0, 1, 2), (False, True)):
            samples.append(_sample(sim, policy, result, rng, batch, delay, pose=pose))
        if friction < 0.8:
            # Include low-friction slip without sensor bias as a confounder.
            for delay in (0, 0, 1):
                samples.append(
                    _sample(sim, policy, result, rng, batch, delay, clean=True)
                )
        # The last feasible delay is ten ticks before the first late sensor
        # window would overlap the initial policy's prefix.
        for delay in (4, 7, 10):
            samples.append(
                _sample(sim, policy, result, delay_rng, batch, delay, pose=True)
            )
        for delay in (1, 6):
            samples.append(
                _sample(
                    sim,
                    policy,
                    result,
                    noise_rng,
                    batch,
                    delay,
                    pose=True,
                    high_noise=True,
                )
            )
    standard = len(samples) * batch
    if drives:
        samples.extend(
            _drive_samples(
                policy,
                result,
                source,
                np.random.default_rng([seed, 3]),
                batch,
                physics,
                threads,
            )
        )
    features, error, scale, grip, tracks = [
        np.concatenate(x) for x in zip(*samples, strict=True)
    ]
    mean = features.mean(axis=0)
    mean[0] = 0.0  # retain the constant feature
    jac = (features - mean) * scale[:, None]
    # A weak first pass may miss by much more than the late controller can
    # correct. Project each desired update onto its local attainable range.
    limit = MAX_SHIFT * abs(scale)
    reachable = np.clip(error, -limit, limit)
    weights = _regression(jac, -reachable, error, clean=clean, standard=standard)
    result.mean.copy_(torch.from_numpy(mean))
    result.weight.copy_(torch.from_numpy(weights))
    report = {
        "samples": len(error),
        "drive_samples": len(error) - standard,
        "regression": "huber-irls" if drives else "ridge",
        "wide_grip": result.wide_grip,
        "feature_count": len(result.weight),
        "outside_linear_range": int(np.count_nonzero(abs(error) > limit)),
        "horizon_steps": WINDOW - (CORRECTION_STEP - DECISION),
        "mean_before_cm": float(100 * np.mean(abs(error))),
        "linearized_mean_cm": float(100 * np.mean(abs(error + jac @ weights))),
        "min_sensitivity": float(scale.min()),
        "max_sensitivity": float(scale.max()),
    }
    return result, fit_bias_estimator(grip), Calibration.fit(tracks), report


def calibrate_run(
    initial,
    output,
    source=None,
    *,
    batch=44,
    seed=26353,
    physics="mujoco",
    threads=1,
    drives=False,
    curvature=False,
    long_delays=False,
):
    """Attach a late controller to a frozen first pass in a new run."""
    from importlib.metadata import version
    from pathlib import Path

    from ..runtime.artifacts import write_json
    from ..runtime.hashing import file_sha256
    from ..runtime.records import managed_run, run_identity
    from .policy import checkpoint, checkpoint_form, read_checkpoint

    torch.set_num_threads(1)
    model = build_scene(source, form=checkpoint_form(initial))
    actor, old = read_checkpoint(model, initial)
    actor.eval()
    retained = {}
    if old is not None and "encoders" in old:
        if actor.form == "overhead":
            from .arm_sensors import ArmCalibration

            retained["encoders"] = ArmCalibration.load(old["encoders"]).record()
        else:
            from .encoders import EncoderFeedback

            retained["encoders"] = EncoderFeedback.load(old["encoders"]).record()
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    meta = {
        "kind": "basketball-correction",
        "form": actor.form,
        "source": str(initial),
        "source_sha256": actor.source_sha256,
        "batch": batch,
        "seed": seed,
        "drives": drives,
        "curvature": curvature,
        "long_delays": long_delays,
        "retained_encoders": bool(retained),
        "launch_physics": physics,
        "threads": threads,
        "versions": {p: version(p) for p in ("mujoco", "numpy", "torch", "casadi")},
    }
    if physics == "mjbatch":
        meta["versions"]["mjbatch"] = version("mjbatch")
    with managed_run(
        dest, run_identity("basketball", "calibrate", "g1-basketball"), metadata=meta
    ) as run:
        delta, observer, camera, report = calibrate(
            actor,
            source,
            batch=batch,
            seed=seed,
            physics=physics,
            threads=threads,
            drives=drives,
            curvature=curvature,
            long_delays=long_delays,
        )
        write_json(
            dest / "checkpoint.json",
            {
                **checkpoint(actor, model),
                "correction": {
                    **delta.record(),
                    **retained,
                    "bias_estimator": observer.record(),
                    "camera": {
                        "mean": camera.mean.tolist(),
                        "factor": camera.factor.tolist(),
                    },
                },
            },
        )
        run.update(
            calibration=report,
            checkpoint="checkpoint.json",
            checkpoint_sha256=file_sha256(dest / "checkpoint.json"),
        )
    return report
