"""Fit an optional joint-only controller on top of a calibrated G1 shot."""

import json
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import torch

from ..runtime.artifacts import write_json
from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .adjoint import LaunchAdjoint, UnsupportedContact
from .correction import Correction, _drive_settings, _native
from .effort import EffortAdjustment, EffortStage
from .encoders import (
    APPLY,
    BIN,
    CHANNELS,
    DELAY_TICKS,
    GRIP_UNIT_M,
    HOLD,
    KNOT,
    LAST,
    MAX_RANGE_M,
    OBSERVE,
    OUTER_M,
    EncoderFeedback,
    estimate,
    grip_changes,
    grip_features,
    hold_features,
    nominal_input,
    range_features,
    response_features,
)
from .launch import crossing, launch, release_state
from .motion import DECISION, TAIL, WINDOW, joint_sensors, reference
from .policy import checkpoint, checkpoint_form, prefix, read_checkpoint
from .scene import ArmDynamics, build_scene
from .training import _fit, _prepare


class _Residual(torch.nn.Module):
    """Freeze the nominal ONNX actor and learn only the post-observation change."""

    def __init__(self, model, actor):
        super().__init__()
        self.actor = actor
        self.reserve = EffortAdjustment(model, KNOT)
        phase = (np.arange(WINDOW) + DECISION - APPLY) / 6
        ramp = 0.5 - 0.5 * np.cos(np.pi * phase.clip(0, 1))
        self.reserve.pulses.mul_(torch.tensor(ramp)[:, None])

    def arm_targets(self, inputs):
        center = self.actor.center.expand(len(inputs), 2)
        return self.actor(torch.cat((inputs[:, :2], center), dim=1))

    def forward(self, inputs):
        return self.reserve(
            self.arm_targets(inputs), inputs, inputs[:, 2] / GRIP_UNIT_M
        )

    def pulses(self):
        """Fold the time basis and motor scales into ten response trajectories."""
        module = self.reserve
        coeff = module.grip.detach().reshape(10, -1, 15)
        response = (module.pulses @ coeff) * (module.limit / module.kp)[14:]
        return response[:, APPLY - DECISION :].numpy()


def _optimize(policy, simulator, *, derate):
    variants = [simulator(friction=mu) for mu in (0.9, 0.725, 1.075)]
    lateral = (-0.067, 0.067)
    stages = (
        EffortStage(
            "encoder-initial", "grip", 5, (0.0,), (-2.75, -1, 1, 2.75), 0.002, 0.91, 95
        ),
        EffortStage(
            "encoder-aim", "grip", 5, lateral, (-3, -1.6, 1.6, 3), 0.003, 0.91, 100
        ),
        EffortStage(
            "encoder-refine", "grip", 4, lateral, (-3, -1.4, 1.4, 3), 0.004, 0.91, 130
        ),
    )
    if derate:
        stages += (
            EffortStage(
                "encoder-derate",
                "grip",
                4,
                lateral,
                (-3.1, -1.65, 1.65, 3.1),
                0.009,
                0.852,
                135,
            ),
        )
    for stage in stages:
        samples = stage.samples()
        batches = []
        for sim in variants if stage in stages[2:] else variants[:1]:
            batch = _prepare(sim, samples)
            # Placement is a training label. Calibration below substitutes the
            # actual noisy encoder estimate in both the action and the rollout.
            batch.inputs[:, 2] = torch.tensor(
                [row[2] for row in samples], dtype=torch.float64
            )
            batch.inputs[:, 3] = 0
            batches.append(batch)
        yield from _fit(policy, stage, batches, stage.updates)
    policy.requires_grad_(False)


def _hold(model, offsets, delay):
    q, controls = reference(model)
    initial = np.tile(np.r_[q, np.zeros(model.nv)], (len(offsets), 1))
    initial[:, 36:39] += offsets
    lead = np.pad(controls[:DECISION], ((delay, 0), (0, 0)), mode="edge")
    return _native(model, initial, lead)


def _prefix(model, lead, commands):
    partial = _native(model, lead[:, -1], commands[:, : OBSERVE - lead.shape[1]])
    angles = np.concatenate((lead[:, :, 7:36], partial[:, :, 7:36]), axis=1)
    return joint_sensors(angles), partial[:, -1]


def _ridge(x, y, sigma, ticks):
    """Expected least squares with white noise and a persistent encoder bias."""
    mean, origin = x.mean(0), y.mean()
    x = x - mean
    noise = np.eye(x.shape[1]) * 1e-8
    bins = np.eye(ticks // BIN) / BIN + 0.25**2
    width = len(bins) * CHANNELS
    noise[-width:, -width:] += np.kron(bins * sigma**2, np.eye(CHANNELS))
    weights = np.linalg.solve(x.T @ x + len(x) * noise, x.T @ (y - origin))
    return np.r_[weights, origin - mean @ weights]


def _maps(features, placement, delay, ticks):
    maps = [
        _ridge(features, delay, 0.5, ticks),
        _ridge(features, placement, 0.1, ticks),
    ]
    for tick in DELAY_TICKS:
        select = delay == tick
        maps.append(_ridge(features[select], placement[select], 0.1, ticks))
    return np.stack(maps)


def _variants(vary_inertia):
    yield from _drive_settings()
    if vary_inertia:
        for scale in (0.987, 1.013):
            yield ArmDynamics(mass_scale=scale)
        for scale in (0.97, 1.03):
            yield ArmDynamics(armature_scale=scale)


@dataclass(frozen=True)
class _Outer:
    hold: np.ndarray
    response: np.ndarray
    projection: np.ndarray


@dataclass(frozen=True)
class _Control:
    center: np.ndarray
    pulses: np.ndarray
    basis: np.ndarray


def _projection(model, policy):
    """Map placement to the scalar displacement used by the trained actor."""
    x = np.linspace(-OUTER_M, OUTER_M, 41)
    _, ball = prefix(model, np.column_stack((x, np.zeros((len(x), 2)))))
    signal = (ball - policy.actor.center).numpy() @ [1.0, 0.25]
    return np.linalg.lstsq(np.column_stack((x, x * x)), signal, rcond=None)[0]


def _estimators(policy, source, rng, batch, *, wide=False, derate=False):
    settings = [
        (0.605, 0.9, None),
        (0.58, 0.9, None),
        (0.63, 0.9, None),
        (0.605, 0.73, None),
        (0.605, 1.075, None),
        (0.63, 0.78, None),
        *((0.605, 0.9, drive) for drive in _variants(wide or derate)),
    ]
    extent = 0.00535 if wide else 0.00325
    if wide:
        projection = _projection(build_scene(source, form=policy.actor.form), policy)
        center = policy.actor.center[0].numpy()
    preliminary = []
    rows = []
    for mass, mu, drive in settings:
        model = build_scene(
            source, mass=mass, friction=mu, dynamics=drive, form=policy.actor.form
        )
        for delay in DELAY_TICKS:
            offsets = rng.uniform(-1, 1, (batch, 3)) * [extent, 0.002, 0.002]
            target = rng.uniform([2, -0.075], [3.2, 0.075], (batch, 2))
            lead = _hold(model, offsets, delay)
            if wide:
                # Vary the provisional estimate independently of the second
                # regression. Deployment always obtains it from the joint trace.
                coarse = (offsets[:, 0] + rng.normal(size=batch) * 0.00092).clip(
                    -OUTER_M, OUTER_M
                )
                inputs = nominal_input(target, center, coarse, projection)
                commands = policy.actor(torch.from_numpy(inputs)).detach().numpy()
                joints, _ = _prefix(model, lead, commands)
                preliminary.append(
                    (hold_features(joints[:, :HOLD]), offsets[:, 0] * 1000)
                )
                features = response_features(target, joints, coarse, commands)
                label = offsets[:, 0] - coarse
            else:
                commands = policy.arm_targets(torch.from_numpy(target)).detach().numpy()
                joints, _ = _prefix(model, lead, commands)
                features = grip_features(target, joints)
                label = offsets[:, 0]
            rows.append((features, label * 1000, np.full(batch, delay)))
    features, placement, delay = [np.concatenate(a) for a in zip(*rows, strict=True)]
    maps = _maps(features, placement, delay, OBSERVE)
    if wide:
        hold, initial = [np.concatenate(a) for a in zip(*preliminary, strict=True)]
        return _Outer(_maps(hold, initial, delay, HOLD), maps, projection), len(delay)
    return maps, len(delay)


def _sample(sim, policy, maps, feedback, target, offsets, delay, noise):
    lead = _hold(sim.model, offsets, delay)
    wide = isinstance(maps, _Outer)
    if wide:
        samples = joint_sensors(lead[:, :HOLD, 7:36]) + noise[:, :HOLD]
        coarse, _ = estimate(maps.hold, hold_features(samples), OUTER_M)
        inputs = nominal_input(target, feedback.center, coarse, maps.projection)
        commands = policy.actor(torch.from_numpy(inputs)).detach().numpy()
    else:
        commands = policy.arm_targets(torch.from_numpy(target)).detach().numpy()
    first, state = _prefix(sim.model, lead, commands)
    first += noise[:, :OBSERVE]
    if wide:
        features = response_features(target, first, coarse, commands)
        grip, inferred = estimate(maps.response, features)
    else:
        grip, inferred = estimate(maps, grip_features(target, first))
    commands[:, APPLY - DECISION :, 14:] += grip_changes(feedback.pulses, target, grip)
    # The controller never receives the true transport delay. The plant applies
    # it to every command, including the commands queued before observation.
    begin = OBSERVE - DECISION - delay
    middle = _native(sim.model, state, commands[:, begin:-TAIL])
    joints = joint_sensors(middle[:, : LAST - OBSERVE, 7:36])
    samples = np.concatenate((first, joints + noise[:, OBSERVE:]), axis=1)
    features = range_features(
        target, samples, grip + coarse if wide else grip, inferred
    )
    amount = torch.zeros((len(first), 1, 1), dtype=torch.float64, requires_grad=True)
    tail = (
        torch.from_numpy(commands[:, -TAIL:])
        + torch.from_numpy(feedback.basis) * amount
    )
    states = launch(sim, torch.tensor(middle[:, -1]), tail)
    xy, _ = crossing(release_state(states))
    error = xy[:, 0] - torch.tensor(target[:, 0])
    (scale,) = torch.autograd.grad(error.sum(), amount)
    return features, error.detach().numpy(), scale.numpy().ravel()


def _range_regression(features, error, scale):
    center = features.mean(0)
    center[0] = 0  # Keep the intercept.
    jac = (features - center) * scale[:, None]
    limit = MAX_RANGE_M * abs(scale)
    desired = -np.clip(error, -limit, limit)
    ridge = np.eye(features.shape[1]) * len(scale) * (2e-5) ** 2
    weight = np.ones_like(error)
    for _ in range(3):
        left = jac.T * weight
        coeff = np.linalg.solve(left @ jac + ridge, left @ desired)
        residual = jac @ coeff - desired
        weight = np.minimum(1, 0.016 / np.maximum(abs(residual), 1e-8))
    return np.r_[coeff, -center @ coeff]


def _calibrate(policy, simulator, maps, feedback, rng, batch, *, derate=False):
    wide = isinstance(maps, _Outer)
    settings = [
        (m, mu, None) for m, mu in product((0.605, 0.58, 0.63), (0.9, 0.73, 1.06, 0.77))
    ]
    settings.extend((0.605, 0.9, drive) for drive in _variants(wide or derate))
    rows = []
    rejected = []
    for index, (mass, mu, drive) in enumerate(settings):
        sim = simulator(mass=mass, friction=mu, dynamics=drive)
        for group, delay in enumerate((0, 0, 1, 2, 4, 7, 10)):
            target = rng.uniform([2, -0.075], [3.2, 0.075], (batch, 2))
            offsets = rng.uniform(-1, 1, (batch, 3)) * [0.0032, 0.002, 0.002]
            if wide:
                offsets[:, 0] = np.sign(offsets[:, 0]) * rng.uniform(
                    0.0024, 0.00535, batch
                )
            elif index == 0:
                offsets[: batch // 8] = 0
            levels = [0, 0, 0.1, 0.1, 0.15, 0.18] if wide else [0, 0.1, 0.1, 0.2, 0.4]
            sigma = rng.choice(levels, size=(batch, 1, 1))
            white = rng.normal(size=(batch, LAST, CHANNELS))
            bias = rng.normal(size=(batch, 1, CHANNELS)) * 0.25
            noise = (white + bias) * sigma * 0.001
            pending = [slice(0, batch)]
            while pending:
                s = pending.pop()
                try:
                    rows.append(
                        _sample(
                            sim,
                            policy,
                            maps,
                            feedback,
                            target[s],
                            offsets[s],
                            delay,
                            noise[s],
                        )
                    )
                except UnsupportedContact as exc:
                    # Split a batch to identify the individual unsupported
                    # derivative. Native evaluation retains all shots.
                    if s.stop - s.start == 1:
                        rejected.append(
                            dict(
                                setting=index, group=group, row=s.start, reason=str(exc)
                            )
                        )
                        continue
                    mid = (s.start + s.stop) // 2
                    pending.extend((slice(mid, s.stop), slice(s.start, mid)))
    if not rows:
        raise UnsupportedContact("No supported encoder calibration trajectories")
    features, errors, scale = [np.concatenate(a) for a in zip(*rows, strict=True)]
    weights = _range_regression(features, errors, scale)
    return weights, {"range_samples": len(errors), "unsupported": rejected}


def fit_encoders(
    initial,
    output,
    source=None,
    *,
    batch=64,
    seed=2480,
    physics="mujoco",
    threads=1,
    widen_grip=False,
    derate=False,
    long_delays=False,
    refine_delayed=False,
):
    """Preserve the original camera path and attach an independent encoder path."""
    if type(batch) is not int or batch < 1:
        raise ValueError("Encoder batch must be positive")
    torch.set_num_threads(1)
    form = checkpoint_form(initial)
    if long_delays and form != "overhead":
        raise ValueError("--long-delays requires an overhead policy")
    model = build_scene(source, form=form)
    actor, record = read_checkpoint(model, initial)
    if record is None:
        raise ValueError("Fit the late correction with calibrate before fit-encoders")
    if refine_delayed and (form != "overhead" or "encoders" not in record):
        raise ValueError("--refine-delayed needs a fitted overhead arm estimator")
    if refine_delayed and (derate or widen_grip or long_delays or physics != "mujoco"):
        raise ValueError(
            "Refine the frozen delayed estimator in native MuJoCo without refitting it"
        )
    if form == "overhead":
        from .lift import LiftCorrection

        LiftCorrection.load(record)
    else:
        correction = Correction.load(actor.center, record)
        policy = _Residual(model, actor.eval())
    if form != "overhead" and widen_grip and actor.extension is None:
        raise ValueError("Wide encoder fitting requires a --widen-grip shot policy")

    def simulator(**kwargs):
        return LaunchAdjoint.build(
            source, physics=physics, threads=threads, form=form, **kwargs
        )

    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=False)
    meta = {
        "kind": "basketball-encoders",
        "form": form,
        "long_delays": long_delays,
        "refine_delayed": refine_delayed,
        "source": str(initial),
        "source_sha256": actor.source_sha256,
        "batch": batch,
        "seed": seed,
        "widen_grip": widen_grip,
        "derate": derate,
        "launch_physics": physics,
        "threads": threads,
        "versions": {p: version(p) for p in ("mujoco", "numpy", "torch", "casadi")},
    }
    if physics == "mjbatch":
        meta["versions"]["mjbatch"] = version(physics)
    identity = run_identity("basketball", "fit-encoders", "g1-basketball")
    with managed_run(dest, identity, metadata=meta) as run:
        if refine_delayed:
            from .arm_sensors import ArmCalibration
            from .arm_training import fit_delayed

            feedback = ArmCalibration.load(record["encoders"])
            record["joint_residual"], report = fit_delayed(
                actor.eval(), record, source, batch=batch, seed=seed
            )
        elif form == "overhead":
            from .arm_training import fit_arms

            record.pop("joint_residual", None)
            feedback, report = fit_arms(
                actor.eval(),
                source,
                batch=batch,
                seed=seed,
                widen_grip=widen_grip,
                derate=derate,
                long_delays=long_delays,
                physics=physics,
                threads=threads,
            )
        elif widen_grip and not derate and "encoders" in record:
            feedback = EncoderFeedback.load(record["encoders"])
            report = {"reused_encoders": True}
        else:
            with (dest / "metrics.jsonl").open("x", encoding="utf-8") as log:
                for row in _optimize(policy, simulator, derate=derate):
                    line = json.dumps(row, allow_nan=False)
                    print(line, file=log, flush=True)
                    print(line, flush=True)
                    run.update(progress=row)
                    write_json(dest / "run.json", run)
            run["metrics_sha256"] = file_sha256(dest / "metrics.jsonl")
            maps, count = _estimators(
                policy, source, np.random.default_rng(seed), batch, derate=derate
            )
            control = _Control(
                actor.center[0].numpy(), policy.pulses(), correction.basis.numpy()
            )
            weights, report = _calibrate(
                policy,
                simulator,
                maps,
                control,
                np.random.default_rng([seed, 1]),
                batch,
                derate=derate,
            )
            feedback = EncoderFeedback(
                control.center, maps, control.pulses, weights, control.basis
            )
            report["grip_samples"] = count
        if widen_grip and form != "overhead":
            outer, count = _estimators(
                policy, source, np.random.default_rng([seed, 2]), batch, wide=True
            )
            weights, details = _calibrate(
                policy,
                simulator,
                outer,
                feedback,
                np.random.default_rng([seed, 3]),
                batch,
            )
            feedback = replace(
                feedback,
                hold_maps=outer.hold,
                response_maps=outer.response,
                projection=outer.projection,
                outer_weights=weights,
            )
            report["wide"] = dict(details, grip_samples=count)
        record["encoders"] = feedback.record()
        write_json(
            dest / "checkpoint.json", {**checkpoint(actor, model), "correction": record}
        )
        run.update(
            calibration=report,
            checkpoint="checkpoint.json",
            checkpoint_sha256=file_sha256(dest / "checkpoint.json"),
        )
    return report
