"""Calibrate and package a conditional backspin controller for simulation.

The arm response table, effort forecast and late correction are learned
offline. The online code in spin.py uses only small fixed NumPy products.
"""

import json
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import spin
from .adjoint import LaunchAdjoint
from .arm_sensors import FIRST as ARM
from .arm_sensors import bins
from .camera import CameraProfile
from .control import ShotController
from .deploy import Deployment
from .follow_training import _tensor
from .grip import HOLD, PHASES
from .launch import backspin, crossing, launch, release_state
from .motion import reference
from .plan_training import _Fit
from .scene import BALL_RADIUS, PADS, SPEED, TIP_RADIUS
from .spin import FINAL, FIRST, LAST
from .spin_balance import fit_support
from .spin_fit import optimize
from .steering_fit import _compressed_projection, _pulses
from .steering_samples import DERATED, _demand, _simulate, drives
from .trim import ROLL

# The first adjustment can affect right wrist pitch as the hand decelerates.
# The first nonzero tap is after the last queued sample used at tick 174.
BRAKE_FIRST = 185
PITCH = ROLL + 1
BRAKE = np.array([0.125, 0.71, 1.0, 0.50, 0.095])


def _reference(model, threads):
    """Replay only the loaded hold for each possible command phase."""
    q, ref = reference(model)
    initial = np.tile(np.r_[q, np.zeros(model.nv)], (PHASES, 1))
    ticks = np.arange(HOLD)[None, :] - np.arange(PHASES)[:, None]
    pool = [mj.MjData(model) for _ in range(min(PHASES, threads))]
    path = _simulate(model, pool, initial, ref[ticks.clip(min=0)])
    return bins(path[:, :, 7 + ARM : 36])


def _placement(parent, model, aligned, threads):
    """Separate placement from the measured effect of ball and drive changes."""
    q, ref = reference(model)
    ball = parent.model(mass=DERATED[0], friction=DERATED[1])
    altered = parent.model()
    drives(DERATED).apply(altered)
    perturbations = [
        spin.centered(_reference(m, threads) - aligned) for m in (ball, altered)
    ]
    offsets = np.array(list(product((-0.96, 0.0, 0.96), repeat=3)))
    initial = np.tile(np.r_[q, np.zeros(model.nv)], (len(offsets), 1))
    initial[:, 36:39] += offsets * [0.003, 0.002, 0.002]
    pool = [mj.MjData(model) for _ in range(min(threads, len(offsets)))]
    rows = []
    for phase, center in enumerate(aligned):
        ticks = np.maximum(np.arange(HOLD) - phase, 0)
        u = np.broadcast_to(ref[ticks], (len(offsets), HOLD, model.nu))
        path = _simulate(model, pool, initial, u)
        delta = spin.centered(bins(path[:, :, 7 + ARM : 36]) - center)
        _, _, vectors = np.linalg.svd(
            delta.reshape(len(delta), -1), full_matrices=False
        )
        basis = vectors[: spin.HOLD_RANK]
        for change in perturbations:
            v = change[phase].ravel()
            v = v - basis.T @ (basis @ v)
            length = np.linalg.norm(v)
            if length < 1e-10:
                raise ArithmeticError("Indistinguishable load response")
            basis = np.vstack((basis, v / length))
        rows.append(basis)
    return np.stack(rows)


def _risk_projection(x):
    """Resolve nonlinear interactions without forming a full quadratic model."""
    mu = x.mean(0)
    scale = x.std(0) + 0.0001
    normalized = (x - mu) / scale
    variance, vectors = np.linalg.eigh(normalized.T @ normalized / len(x))
    keep = slice(-spin.RISK_RANK, None)
    w = vectors[:, keep] / np.sqrt(variance[keep].clip(0) + 0.02)
    gain = w / scale[:, None]
    return np.vstack((-mu @ gain, gain))


@dataclass
class _Sample:
    early: np.ndarray
    late: np.ndarray
    state: np.ndarray
    commands: np.ndarray
    label: np.ndarray
    pitch_load: np.ndarray | None = None


def _readings(parent, model, steering, camera, rng, clean, *, refine=False):
    """One measured launch. Only the scoring path sees the true motor delay."""
    dist = rng.uniform(2.0, 3.2)
    yaw = np.deg2rad(rng.uniform(-1.48, 1.48))
    target = dist * np.array([np.cos(yaw), np.sin(yaw)])
    if camera is None:
        inputs = dict(encoders=parent.encoders)
        captures = set()
    else:
        inputs = dict(camera=camera, correction=parent.correction)
        captures = set(camera.late.ticks)
    controller = ShotController(model, target, parent, steering=steering, **inputs)
    q, _ = reference(model)
    delay = int(rng.integers(PHASES))
    if refine:
        widths = [0.12, 0.18, 0.25, 0.30, 0.42, 0.65, 1.0]
        scales = [0.05, 0.08, 0.10, 0.10, 0.10, 0.10, 0.12]
    else:
        widths = [0.18, 0.35, 0.50, 1.0, 1.0]
        scales = [0.045, 0.075, 0.1, 0.1, 0.1, 0.12]
    width = 0.0 if clean else rng.choice(widths)
    q[36:39] += width * rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
    sigma = 0.0 if clean else rng.choice(scales) * 0.001
    observe = spin.REFINE if refine else FINAL
    noise = sigma * (rng.normal(size=(observe + 1, 29)) + 0.25 * rng.normal(size=29))
    bias = rng.uniform(-0.0003, 0.0003, 2) if not clean else np.zeros(2)
    samples = 2 * sigma * rng.normal(size=(observe + 1, 2)) + bias
    pending = {}
    plan = controller._commands
    state = controller._steer
    data = mj.MjData(model)
    data.qpos[:] = q
    right, ball = model.geom(PADS[1]).id, model.geom("ball").id
    pad_distance = 0.0
    path = np.empty((LAST - FIRST + 1, model.nq + model.nv))
    for k in range(LAST + delay):
        if k in captures:
            pending[k + camera.profile.latency] = data.qpos[[36, 38]] + samples[k]
        if k <= observe:
            controller.step(k, pending.pop(k, None), data.qpos[7:36] + noise[k])
            if k == FIRST and not state.spin.active:
                return None
            if k == observe:
                decision = state.spin
                # A clipped launch pulse cannot be reconstructed from its
                # planned response. A scaled aim correction is observable
                # in full through decision.request and the committed plan.
                if decision.scale < 1 and not (
                    refine and steering.backspin.steady and decision.request is not None
                ):
                    return None
                # Freeze each observation with the previous controller
                # active, before adding the post-release support adjustment.
                late = (
                    decision.refine_inputs(plan, state.angles)
                    if refine
                    else decision.readings(plan, state.angles)
                )
                parent.recovery.apply_follow(model, plan, support=state.support)
        index = k - delay
        if index >= FIRST:
            path[index - FIRST, : model.nq] = data.qpos
            path[index - FIRST, model.nq :] = data.qvel
        data.ctrl[:] = plan[max(0, index)]
        mj.mj_step(model, data)
        if not refine and steering.backspin.guarded and 136 <= index <= 155:
            # Euler's geometry still belongs to the pre-step contact pose.
            separation = data.geom_xpos[ball] - data.geom_xpos[right]
            pad_distance = max(pad_distance, np.linalg.norm(separation))
    path[-1, : model.nq] = data.qpos
    path[-1, model.nq :] = data.qvel
    if np.any(data.warning.number) or not np.isfinite(path).all():
        raise ArithmeticError("Invalid spin calibration trajectory")
    u = plan[FIRST:LAST]
    xy, _ = crossing(release_state(_tensor(path[None])))
    error = (xy.numpy()[0] - target).clip(-0.22, 0.22)
    if refine:
        start = spin.REFINE
        braking = slice(BRAKE_FIRST + 1 - FIRST, BRAKE_FIRST + 3 - FIRST)
        load = _demand(model, path[None, braking], u[None, braking])[0, :, PITCH]
        return _Sample(
            target,
            late,
            path[start - FIRST].copy(),
            plan[start : spin.REFINE_STOP].copy(),
            error,
            load,
        )
    effort = np.abs(_demand(model, path[None, :-1], u[None])[0, :, ARM:])
    # Separate likely wrist/shoulder peaks from the overall maximum. A
    # small prediction error on one drive should not select a risky pulse.
    cut = FINAL - FIRST
    label = np.r_[
        effort.max(),
        effort[:cut].max(),
        effort[cut:].max(),
        effort[:, [21 - ARM, 22 - ARM, 23 - ARM, 28 - ARM]].max(0),
        error,
    ]
    if steering.backspin.guarded:
        label = np.append(label, (pad_distance - BALL_RADIUS - TIP_RADIUS) * 1000)
    return _Sample(decision.early, late, path[cut].copy(), u[cut:].copy(), label)


def _sensitivity(sim, samples, *, refine=False):
    """Differentiate landing, apex, spin and actual late drive demand."""
    target = _tensor(np.stack([x.early[:2] for x in samples]))
    start = _tensor(np.stack([x.state for x in samples]))
    u = _tensor(np.stack([x.commands for x in samples])).requires_grad_()
    path = launch(sim, start, u)
    last = release_state(path)
    xy, z = crossing(last)
    m = sim.model
    pd = (u - path[:, :-1, 7:36]) * _tensor(m.actuator_gainprm[:, 0]) + path[
        :, :-1, 49:78
    ] * _tensor(m.actuator_biasprm[:, 2])
    e = pd / _tensor(m.actuator_forcerange[:, 1])
    v = path[:, :, 49:78] / _tensor(SPEED)
    terms = [xy[:, 0], xy[:, 1], z, backspin(last, target)]

    def peak(a):
        return a.gather(1, a.abs().argmax(1, keepdim=True)).flatten()

    peaks = (
        (20, 166, 191),
        (22, 166, 175),
        (22, 175, 183),
        (22, 183, 192),
        (23, 166, 178),
        (23, 178, 185),
        (24, 171, 184),
        (25, 166, 181),
        (25, 181, 194),
        (27, 166, 176),
        (27, 176, 185),
        (28, 166, 174),
        (28, 174, 181),
        (28, 181, 188),
    )
    origin = FINAL
    if refine:
        origin = spin.REFINE
        peaks = (
            (20, 174, 189),
            (22, 174, 180),
            (22, 180, 185),
            (22, 185, 191),
            (23, 174, 181),
            (23, 181, 188),
            (24, 174, 182),
            (25, 174, 183),
            (25, 183, 191),
            (26, 174, 184),
            (27, 174, 181),
            (27, 181, 190),
            (28, 174, 180),
            (28, 180, 184),
            (28, 184, 191),
        )
    for joint, first, stop in peaks:
        terms.append(peak(e[:, first - origin : stop - origin, joint]))
    terms.extend(peak(v[:, :, j]) for j in (22, 24, 25, 27, 28))
    gradients = []
    for value in terms:
        grad = torch.autograd.grad(value.sum(), u, retain_graph=True)[0]
        gradients.append(grad[:, :, ARM:].numpy())
    return np.stack(gradients, axis=1), target.numpy()


def _directions(jacobian, target, *, refine=False, reserve=False):
    """Approximate a unit landing shift with small changes in other outputs."""
    basis = _pulses(LAST - FINAL, np.arange(1.0, 25.0, 3.0), 5.25, fade_in=4)
    basis[28:] = 0
    scale = np.array(
        [
            0.018,
            0.066,
            0.08,
            0.09,
            0.085,
            0.08,
            0.031,
            0.03,
            0.085,
            0.08,
            0.079,
            0.083,
            0.060,
            0.03,
            0.03,
        ]
    )
    if refine:
        basis = _pulses(
            spin.REFINE_STOP - spin.REFINE,
            np.arange(1.0, 14.0, 2.45),
            4.35,
            fade_in=3,
            fade_out=4,
        )
        scale = np.array(
            [
                0.02,
                0.05,
                0.05,
                0.06,
                0.07,
                0.04,
                0.025,
                0.025,
                0.088,
                0.085,
                0.074,
                0.086,
                0.045,
                0.045,
                0.04,
            ]
        )
    if reserve:
        if not refine:
            raise ValueError("Wrist reserve belongs to the last aim correction")
        # A preceding lateral adjustment can already have used the full
        # roll travel. Remove this axis from the solve, not after scaling.
        scale[ROLL - ARM] = 0
    n, k = jacobian.shape[:2]
    slopes = np.einsum(
        "nktj,tc,j->nkcj", jacobian, basis, scale, optimize=True
    ).reshape(n, k, -1)
    slopes[:, 2] *= 0.25 if refine else 0.28
    slopes[:, 3] *= 0.012 if refine else 0.022
    slopes[:, 4:-5] *= 0.072 if refine else 0.45
    slopes[:, -5:] *= 0.04 if refine else 0.15
    if reserve:
        # Load rows of _sensitivity start after the four flight objectives.
        # Protect both signs of the pitch peak (174:181 and 181:190)
        # while keeping the displaced work off shoulder roll.
        slopes[:, 4:-5] *= 1.5
        slopes[:, 8:10] *= 1.5
        slopes[:, 14] *= 6
        slopes[:, 15] *= 4
        slopes[:, -5:] *= 1.1
    basis_x = spin.directions(target, np.ones_like(target))[:, :4]
    x = np.einsum("nkj,nq->nkqj", slopes, basis_x).reshape(n, k, -1)
    design = x.reshape(n * k, -1)
    penalty = 0.00022 if refine else 0.0001
    gram = design.T @ design + np.eye(design.shape[1]) * (n * penalty)
    coeff = np.linalg.solve(gram, x.sum(0).T[:, :2])
    u = np.einsum("tc,kcj,j->ktj", basis, coeff.T.reshape(8, basis.shape[1], -1), scale)
    return np.pad(u * (1.04 if refine else 1.0), ((0, 0), (0, 0), (ARM, 0)))


def _cameras(parent):
    return [
        parent.camera_filter(
            CameraProfile.from_hz(hz, phase=phase, latency=delay, bias_mm=0.3)
        )
        for hz in (30, 60, 100)
        for delay in (6, 20)
        for phase in (0, 1, 3)
    ]


def _collect(parent, model, steering, count, rng, log, *, refine=False):
    cameras = _cameras(parent)
    stage = "aim_refinement" if refine else "calibration"
    records = []
    for i in range(count):
        camera = cameras[int(rng.integers(len(cameras)))] if i % 2 else None
        record = _readings(
            parent,
            model,
            steering,
            camera,
            rng,
            not refine and i % 19 == 0,
            refine=refine,
        )
        if record is not None:
            records.append(record)
        if (i + 1) % 256 == 0 or i + 1 == count:
            print(
                json.dumps(dict(stage=stage, samples=i + 1, candidates=len(records))),
                file=log,
                flush=True,
            )
    return records


def calibrate(parent, sim, coeff, response, count, seed, log, *, support=None):
    model = parent.model()
    aligned = _reference(model, sim.threads)
    placement = projection = None
    guarded = support is not None
    if guarded:
        placement = _placement(parent, model, aligned, sim.threads)
        projection = np.zeros((spin.EARLY + 1, spin.RISK_RANK))
        empty = np.zeros((spin.EARLY + 1 + len(spin.QUADRATIC[0]), 10))
        # Leave the pad forecast open while collecting its labels.
        empty[0, 9] = -1.0
    else:
        empty = np.zeros((spin.EARLY + 1, 9))
    pilot = spin.Spin(
        coeff,
        response,
        aligned,
        empty,
        np.zeros((spin.LATE + 1, 2)),
        np.zeros((8, LAST - FINAL, 29)),
        placement,
        projection,
        support,
    )
    steering = replace(parent.steering, backspin=pilot)
    rng = np.random.default_rng(seed)
    records = _collect(parent, model, steering, count, rng, log)
    if len(records) < 64:
        raise ValueError("Too few measured spin candidates to calibrate the forecast")
    x = np.stack([record.early for record in records])
    y = np.stack([record.label for record in records])
    if guarded:
        projection = _risk_projection(x)
        x = spin.gate_features(x, projection)
        y[:, :7] = np.minimum(y[:, :7], 1.3)
        y[:, 9] = y[:, 9].clip(-2, 1.65)
    gate = _Fit()
    gate.add(x, y)
    forecast = (
        gate.solve(penalty=0.002, floor=0.000035)
        if guarded
        else gate.solve(penalty=0.006, floor=0.00005)
    )
    risk = forecast[0] + x @ forecast[1:]
    eligible = (risk[:, :7].max(1) < 0.929) & (np.abs(risk[:, 7:9]).max(1) < 0.105)
    if guarded:
        eligible &= (risk[:, 9] < -0.20) & (y[:, 9] < -0.04)
    ids = np.flatnonzero(eligible)
    if len(ids) < 48:
        raise ValueError("Too few low-effort trajectories to fit spin corrections")
    aim = _Fit()
    aim.add(np.stack([records[i].late for i in ids]), y[ids, 7:9].clip(-0.15, 0.15))
    predictor = aim.solve(penalty=0.00039, floor=0.000018)
    # All adjoint inputs here are labelled simulation states. The deployed
    # correction has only the frozen causal observations and the aim request.
    smooth = np.flatnonzero(eligible & (y[:, 0] < 0.99))
    if len(smooth) < 38:
        raise ValueError("Insufficient unsaturated spin calibration trajectories")
    samples = [records[i] for i in rng.choice(smooth, size=38, replace=False)]
    correction = _directions(*_sensitivity(sim, samples))
    policy = replace(
        pilot,
        gate=forecast,
        aim=predictor,
        adjustment=correction,
        projection=projection,
    )
    return policy, dict(
        samples=count,
        candidates=len(records),
        aim_samples=len(ids),
        adjoints=len(samples),
    )


def _refine_projection(x, error, *, reserve=False):
    return _compressed_projection(
        x,
        error,
        rank=spin.REFINE_RANK,
        floor=0.000026 if reserve else 0.000018,
        linear=0.0005 if reserve else 0.0004,
        quadratic=0.26 if reserve else 0.04,
        batch=1024,
    )


def _brake(model, target, request, load, adjustment):
    """Fold the learned pitch compensation into the existing lateral basis.

    Preserve the nominal distance-dependent swing. Fit only deviations
    associated with the first lateral request, emphasizing large negative
    loads. Use the instantaneous PD slope as a local approximation and
    bound the two coefficients together. Deployment sees no load signal.
    """
    basis = spin.directions(target, request)[:, 4:6]
    trend = spin.features(target[:, 0])
    residual = trend @ np.linalg.lstsq(trend, load, rcond=None)[0] - load
    slope = model.actuator_gainprm[PITCH, 0] / model.actuator_forcerange[PITCH, 1]
    design = (basis[:, None, :] * (slope * BRAKE[1:3])[None, :, None]).reshape(-1, 2)
    focus = np.clip((-load.ravel() - 0.81) * 12, 0, 1)
    gram = design.T @ (focus[:, None] * design)
    ridge = max(0.5 * np.trace(gram), 1e-10)
    gain = np.linalg.solve(
        gram + ridge * np.eye(2), design.T @ (focus * residual.ravel())
    )
    gain *= min(1.0, 0.20 / max(float(np.abs(gain).sum()), 1e-12))
    out = adjustment.copy()
    start = BRAKE_FIRST - FINAL
    out[4:6, start : start + len(BRAKE), PITCH] += gain[:, None] * BRAKE
    return out, gain


def refine_aim(parent, sim, policy, count, seed, log):
    """Observe the effect of the first correction before learning the last."""
    if not policy.guarded or policy.refined:
        raise ValueError("Expected a guarded release without aim refinement")
    steering = replace(parent.steering, backspin=policy)
    rng = np.random.default_rng([seed, spin.REFINE])
    rows = _collect(parent, parent.model(), steering, count, rng, log, refine=True)
    if len(rows) < 144:
        raise ValueError("Insufficient guarded releases for the final adjoint")
    error = np.stack([r.label for r in rows])
    x = np.stack([r.late for r in rows])
    projection, products = _refine_projection(x, error, reserve=policy.steady)
    probability = (np.linalg.norm(error, axis=1) + 0.001) ** 0.75
    indices = rng.choice(
        len(rows), size=144, replace=False, p=probability / probability.sum()
    )
    gradient, xy = _sensitivity(sim, [rows[i] for i in indices], refine=True)
    adjustment = _directions(gradient, xy, refine=True, reserve=policy.steady)
    stats = dict(samples=count, candidates=len(rows), adjoints=len(indices))
    if policy.steady:
        first, gain = _brake(
            sim.model,
            np.stack([r.early for r in rows]),
            x[:, spin.EARLY + 4 : spin.EARLY + 6],
            np.stack([r.pitch_load for r in rows]),
            policy.adjustment,
        )
        policy = replace(policy, adjustment=first)
        stats.update(brake_gain=gain.tolist(), free_wrist_roll=True)
    policy = replace(
        policy,
        refine_projection=projection,
        refine_products=products,
        refine_adjustment=adjustment,
    )
    return policy, stats


def fit_spin(
    bundle,
    output,
    source=None,
    *,
    physics="mujoco",
    threads=1,
    updates=182,
    polish=204,
    steady=None,
    samples=16384,
    aim_samples=None,
    seed=3035346,
):
    """Publish a parent-bound adjustment only after both fit stages succeed."""
    if type(samples) is not int or samples < 512:
        raise ValueError("Spin calibration needs at least 512 simulations")
    if type(updates) is not int or updates < 2:
        raise ValueError("Backspin training needs both optimization stages")
    if type(polish) is not int or polish < 0:
        raise ValueError("Hand-turn updates must be a nonnegative integer")
    if aim_samples is None:
        aim_samples = samples * 3 // 2 if polish else 0
    if type(aim_samples) is not int or (
        aim_samples and (not polish or aim_samples < 512)
    ):
        raise ValueError(
            "Use zero aim samples or enable hand-turn refinement with at least 512 aim samples"
        )
    if steady is None:
        steady = 147 if aim_samples else 0
    if type(steady) is not int or steady < 0 or (steady and not aim_samples):
        raise ValueError("Upright refinement requires aim calibration or zero steps")
    torch.set_num_threads(1)
    bundle = Path(bundle)
    parent = Deployment(bundle)
    if (
        "spin" in parent.manifest
        or "jitter" in parent.manifest
        or "wrist" not in parent.manifest
        or parent.steering is None
        or parent.steering.reach is None
    ):
        raise ValueError(
            "Use the guarded range controller with fit-hold before release adjustments"
        )
    with np.load(bundle / "wrist.npz", allow_pickle=False) as data:
        if "hold" not in data:
            raise ValueError("Train the two-arm hold before fitting backspin")
    specs = dict(physics=physics, threads=threads, form="overhead")
    scene = source or bundle / "court.xml"
    nominal = LaunchAdjoint.build(scene, **specs)
    reduced = LaunchAdjoint.build(
        scene, **specs, mass=DERATED[0], friction=DERATED[1], dynamics=drives(DERATED)
    )
    packages = ["mujoco", "torch", "casadi", "onnxruntime", "numpy"]
    if physics == "mjbatch":
        packages.append(physics)
    metadata = dict(
        algorithm="apg",
        optimizer="damped-gauss-newton+lbfgs" if polish else "damped-gauss-newton",
        simulation_only=True,
        physics=physics,
        threads=threads,
        updates=updates,
        polish_per_round=polish,
        steady_per_round=steady,
        samples=samples,
        aim_samples=aim_samples,
        seed=seed,
        parent_sha256=spin.parent_id(parent.manifest),
        versions={p: version(p) for p in packages},
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "fit-spin", "g1-basketball")
    with managed_run(root, identity, metadata=metadata) as run:
        with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:
            coeff, response, stats = optimize(
                parent, nominal, reduced, updates, log, polish=polish, steady=steady
            )
            if (
                stats["after"]["max_effort_fraction"] >= 1
                or stats["after"]["max_speed_fraction"] >= 1
            ):
                raise ArithmeticError("Spin fit exceeds a nominal drive limit")
            support = None
            if polish:
                support, stats["support"] = fit_support(
                    nominal,
                    parent,
                    coeff,
                    min(150, 2 * steady) if steady else min(115, polish),
                    log,
                    steady=bool(steady),
                )
            policy, counts = calibrate(
                parent,
                nominal,
                coeff,
                response,
                samples,
                seed,
                log,
                support=support,
            )
            if aim_samples:
                policy, counts["refinement"] = refine_aim(
                    parent, nominal, policy, aim_samples, seed, log
                )
        policy.check_support(nominal.model, parent.recovery)
        payload = policy.payload(parent.manifest)
        spin.Spin.load(payload, parent.manifest)
        path = root / "spin.npz"
        path.write_bytes(payload)
        result = dict(
            optimization=stats, calibration=counts, spin_sha256=file_sha256(path)
        )
        run.update(**result)
    return result
