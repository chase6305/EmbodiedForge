"""Train the delayed, high-jitter correction on a frozen two-arm hold.

Simulate the actual camera/encoder loop, including dropout and its actuator
queue. Regress the miss relative to the measured basket. Obtain local arm
directions by differentiating the native release and penalizing additional
torque and angular velocity, particularly at the shooting elbow and wrist.
"""

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import jitter
from .adjoint import LaunchAdjoint
from .camera import CameraProfile, dropped_arrivals
from .control import ShotController
from .deploy import Deployment, _trained_adjustment
from .follow_training import _tensor
from .jitter import FIRST, STOP
from .launch import backspin, crossing, launch, release_state
from .motion import STEPS, Spot, reference, rotation
from .recovery import FOLLOW
from .scene import SPEED
from .steering_fit import _compressed_projection, _pulses
from .steering_samples import DERATED, NOMINAL, _demand, drives

# Include independent changes in ball and drive properties. Every condition
# has its own seed, and a random fifth of each population is held out.
_CONDITIONS = (
    NOMINAL,
    DERATED,
    NOMINAL,
    DERATED,
    DERATED,
    (0.6175, 0.84, 1.0075, 0.9925, 0.975),
    DERATED[:2] + NOMINAL[2:],
    NOMINAL[:2] + DERATED[2:],
)
_END = 207
_LOAD = 165
_NEAR = tuple(_CONDITIONS[i] for i in (1, 3, 4, 1, 0, 5, 6, 7))


@dataclass
class _Samples:
    x: np.ndarray
    xy: np.ndarray
    off_axis: np.ndarray
    error: np.ndarray
    pressure: np.ndarray
    before: np.ndarray
    commands: np.ndarray

    @classmethod
    def allocate(cls, n):
        return cls(
            np.empty((n, jitter.WIDTH)),
            np.empty((n, 2)),
            np.empty(n, bool),
            np.empty((n, 2)),
            np.empty(n),
            np.empty((n, 84)),
            np.empty((n, STOP - FIRST, 29)),
        )


class _Sampler:
    def __init__(self, parent, params):
        self.parent = parent
        self.nominal = parent.model()
        self.model = parent.model(mass=params[0], friction=params[1])
        drives(params).apply(self.model)
        self.reference, _ = reference(self.model)
        self.data = mj.MjData(self.model)
        self.cameras = {}

    def _camera(self, rate, phase, latency):
        key = rate, phase, latency
        if key not in self.cameras:
            profile = CameraProfile.from_hz(
                rate, phase=phase, latency=latency, bias_mm=0.3
            )
            self.cameras[key] = self.parent.camera_filter(profile)
        return self.cameras[key]

    def sample(self, group, seed, i, rng, rows, index, *, near_range=False):
        side = (
            group in (3, 4)
            or (group == 5 and i % 3 == 0)
            or (group == 2 and i % 2 == 0)
        )
        delay = int(rng.integers(8 if near_range and i % 2 == 0 else 4, 11))
        rate = int(rng.choice([0, 0, 0, 30, 60, 60, 100]))
        phase = int(rng.integers(4)) if rate else 0
        latency = 20 if i % 4 == 0 else 6
        # Concentrate around the 0.8 mrad stress test, with slightly broader
        # coverage for the second fit. Preserve the first fit's draw order.
        repeats = 3 if near_range else 4
        scales = [0.65, 0.76] + [0.80] * repeats + [0.84, 0.93]
        sigma = rng.choice(scales) * 0.001
        noise = rng.choice([1.5, 2.0, 2.0, 2.0, 2.5]) * 0.001
        loss = 0.28 if i % 5 == 0 else 0.0
        cut = 99 if i % 6 == 0 else None
        near, far, low, high = 2.0, 3.2, 0.0, 1.49
        if side:
            if i % 4:
                near, far, low, high = 2.97, 3.218, 3.55, 5.08
            else:
                low, high = 1.5, 5.0
        if near_range:
            near, far, low, high = 2.0, 3.1, 1.45, 5.18
            latency = 20 if i % 3 else 6
            loss = 0.25 if i % 4 < 2 else 0.0
            cut = 107 if i % 4 in (1, 2) else None
        # Keep each shot's physical placement and perception errors independent.
        draw = np.random.default_rng([seed, i])
        distance, angle, heading = draw.uniform(
            [near, -62, low - high], [far, 62, high - low]
        )
        spot = Spot("calibration", distance, angle, np.copysign(low, heading) + heading)
        offset = draw.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
        dd, da = draw.uniform(-1, 1, 2) * [0.02, 0.5]
        target = (rotation(np.deg2rad(da)) @ spot.target) * (1 + dd / distance)
        m, d, parent = self.model, self.data, self.parent
        qnoise = draw.normal(0, sigma, (STEPS, m.nu)) + draw.normal(
            0, sigma * 0.25, m.nu
        )
        bias = draw.uniform(-0.0003, 0.0003, 2)
        captures, lost, pending = set(), set(), {}
        feedback = dict(encoders=parent.encoders)
        if rate:
            camera = self._camera(rate, phase, latency)
            lost = dropped_arrivals(camera, [seed, i, 1], probability=loss, cut=cut)
            captures = set(camera.late.ticks)
            feedback = dict(
                camera=camera,
                correction=parent.correction,
                camera_fallback=parent.encoders,
            )
        policy = ShotController(
            self.nominal,
            target,
            parent,
            steering=parent.steering,
            recovery=parent.recovery,
            **feedback,
        )
        mj.mj_resetData(m, d)
        d.qpos[:] = self.reference
        d.qpos[36:39] += offset
        path = np.empty((_END - _LOAD + 1, 84))
        plan = policy._commands
        for tick in range(_END + delay):
            if tick in captures:
                value = d.qpos[[36, 38]] + bias + draw.normal(0, noise, 2)
                if tick + latency not in lost:
                    pending[tick + latency] = value
            if tick <= FOLLOW:
                policy.step(tick, pending.pop(tick, None), d.qpos[7:36] + qnoise[tick])
                if tick == FIRST:
                    decision = policy._steer
                    rows.x[index] = jitter.readings(
                        decision, plan, jitter.phase_index(decision)
                    )
                    rows.off_axis[index] = decision.off_axis is not None
            q = tick - delay
            if q >= _LOAD:
                path[q - _LOAD, :43] = d.qpos
                path[q - _LOAD, 43:] = d.qvel
            d.ctrl[:] = plan[max(q, 0)]
            mj.mj_step(m, d)
        path[-1, :43] = d.qpos
        path[-1, 43:] = d.qvel
        xy, _ = crossing(release_state(torch.from_numpy(path[None, -3:])))
        rows.xy[index] = target
        rows.error[index] = xy[0].numpy() - target
        rows.pressure[index] = np.abs(
            _demand(m, path[None, :-1], plan[None, _LOAD:_END])
        ).max()
        rows.before[index] = path[FIRST - _LOAD]
        rows.commands[index] = plan[FIRST:STOP]


def _collect(parent, samples, seed, log, *, near_range=False):
    rows = _Samples.allocate(samples)
    conditions = _NEAR if near_range else _CONDITIONS
    per = samples // len(conditions)
    for group, params in enumerate(conditions):
        sampler = _Sampler(parent, params)
        source = seed + (6121 if near_range else 123) * group
        rng = np.random.default_rng([source, 179])
        for i in range(per):
            index = group * per + i
            sampler.sample(group, source, i, rng, rows, index, near_range=near_range)
            if (i + 1) % 512 == 0 or i + 1 == per:
                print(
                    json.dumps(dict(stage="sampling", samples=index + 1)),
                    file=log,
                    flush=True,
                )
    return rows


def _sensitivity(sim, xy, before, commands):
    target = _tensor(xy)
    u = _tensor(commands).requires_grad_()
    path = launch(sim, _tensor(before), u)
    last = release_state(path)
    pos, z = crossing(last)
    m = sim.model
    pd = (u - path[:, :-1, 7:36]) * _tensor(m.actuator_gainprm[:, 0])
    pd += path[:, :-1, 49:78] * _tensor(m.actuator_biasprm[:, 2])
    demand = pd / _tensor(m.actuator_forcerange[:, 1])
    speed = path[:, :, 49:78] / _tensor(SPEED)

    def peak(x):
        return x.gather(1, x.abs().argmax(1, keepdim=True)).flatten()

    terms = [pos[:, 0], pos[:, 1], z, backspin(last, target)]
    for joint in (14, 20, 22, 23, 24, 25, 26, 27, 28):
        for i, k in ((0, 5), (5, 9), (9, 17)):
            terms.append(peak(demand[:, i:k, joint]))
    terms.extend(peak(speed[:, :, j]) for j in (14, 22, 23, 24, 25, 26, 27, 28))
    gradients = []
    for term in terms:
        du = torch.autograd.grad(term.sum(), u, retain_graph=True)[0]
        gradients.append(du[:, :, 14:].numpy())
    return np.stack(gradients, axis=1), torch.stack(terms, dim=1).detach().numpy()


def _directions(jac, values, target, *, near_range=False):
    basis = _pulses(
        STOP - FIRST, np.arange(0.0, 14.0, 2.6), 3.85, fade_in=3, fade_out=6
    )
    # Waist yaw and both arms, without the independently limited wrist roll.
    scales = np.array(
        [
            0.02,
            0.065,
            0.065,
            0.07,
            0.075,
            0.04,
            0.025,
            0.025,
            0.085,
            0.085,
            0.074,
            0.082,
            0.0,
            0.013,
            0.035,
        ]
    )
    n, k = jac.shape[:2]
    grad = np.einsum("nktj,tc,j->nkcj", jac, basis, scales, optimize=True).reshape(
        n, k, -1
    )
    grad[:, 2] *= 0.15  # apex
    grad[:, 3] *= 0.012  # backspin
    effort = np.clip((abs(values[:, 4:-8]) - 0.72) * 7, 0, 1.2)
    grad[:, 4:-8] *= 0.10 * (0.4 + effort)[:, :, None]
    grad[:, 25:28] *= 3.0  # right wrist pitch
    grad[:, 28:31] *= 2.4  # right wrist yaw
    if near_range:
        # Strong corrections on the shorter arc can load wrist pitch at
        # 178 and the elbow during deceleration. Protect the shoulder too.
        grad[:, 25:28] *= 1.85
        grad[:, 19:22] *= 1.5
        grad[:, 28:31] *= 1.25
        grad[:, 13:16] *= 1.2
    speed = np.clip((abs(values[:, -8:]) - 0.67) * 7, 0, 1.3)
    grad[:, -8:] *= 0.06 * (0.45 + speed)[:, :, None]
    grad[:, -4] *= 8.0  # elbow speed
    x = np.einsum("nkj,nq->nkqj", grad, jitter.basis(target)).reshape(n, k, -1)
    g = x.reshape(n * k, -1)
    # Unit forward and lateral displacement, with zero desired change in
    # apex, spin, peak drive pressure and peak speed.
    fit = np.linalg.solve(
        g.T @ g + np.eye(g.shape[1]) * (n * 0.00045), x.sum(0).T[:, :2]
    )
    fitted = fit.T.reshape(8, basis.shape[1], -1)
    du = np.einsum("tc,rcj,j->rtj", basis, fitted, scales)
    return np.pad(du, ((0, 0), (0, 0), (14, 0)))


def _adjoints(rows, train, source, physics, threads, log, *, near_range=False):
    # Put more weight on consequential misses. Exclude clipped actuators
    # and keep the regression validation rows out of this solve as well.
    candidates = np.flatnonzero(train & (rows.pressure < 0.995))
    weights = (np.linalg.norm(rows.error[candidates], axis=1) + 0.002) ** 1.4
    count = min(544, len(train) // 8, len(candidates))
    ids = np.random.default_rng(88911539).choice(
        candidates, size=count, replace=False, p=weights / weights.sum()
    )
    conditions = _NEAR if near_range else _CONDITIONS
    per = len(train) // len(conditions)
    selected, jacobian, outputs = [], [], []
    for group, params in enumerate(conditions):
        part = ids[ids // per == group]
        if not len(part):
            continue
        sim = LaunchAdjoint.build(
            source,
            form="overhead",
            physics=physics,
            threads=threads,
            mass=params[0],
            friction=params[1],
            dynamics=drives(params),
        )
        jac, y = _sensitivity(
            sim, rows.xy[part], rows.before[part], rows.commands[part]
        )
        mismatch = float(np.abs(y[:, :2] - rows.xy[part] - rows.error[part]).max())
        if not np.isfinite(mismatch) or mismatch > 1e-6:
            raise ArithmeticError("Launch adjoint disagrees with the measured flight")
        print(
            json.dumps(
                dict(
                    stage="adjoint",
                    group=group,
                    samples=len(part),
                    max_error_m=mismatch,
                )
            ),
            file=log,
            flush=True,
        )
        jacobian.append(jac)
        outputs.append(y)
        selected.append(part)
    ids = np.concatenate(selected)
    jac, y = np.concatenate(jacobian), np.concatenate(outputs)
    if near_range:
        return _directions(jac, y, rows.xy[ids], near_range=True), count
    result = []
    for side in (False, True):
        mask = rows.off_axis[ids] == side
        if not mask.any():
            raise ValueError("Both central and off-axis calibration shots are required")
        result.append(_directions(jac[mask], y[mask], rows.xy[ids[mask]]))
    return np.stack(result), count


def _train(rows, source, physics, threads, log):
    test = np.random.default_rng(699621).random(len(rows.x)) < 0.20
    directions, count = _adjoints(rows, ~test, source, physics, threads, log)
    learned = []
    for side in (False, True):
        mask = (~test) & (rows.off_axis == side)
        learned.append(
            _compressed_projection(
                rows.x[mask],
                rows.error[mask],
                rank=jitter.RANK,
                floor=0.000125,
                linear=0.003,
                quadratic=0.019,
                batch=2048,
            )
        )
    policy = jitter.Jitter(
        *(np.stack(part) for part in zip(*learned, strict=True)), directions
    )
    result = dict(adjoints=count)
    for side, name in enumerate(("central", "off_axis")):
        mask = test & (rows.off_axis == side)
        actual = rows.error[mask]
        prediction = policy.predict(rows.x[mask], side)
        result[name] = dict(
            train=int(np.sum((~test) & (rows.off_axis == side))),
            validation=len(actual),
            rms_m=np.sqrt(np.mean((actual - prediction) ** 2, axis=0)).tolist(),
            uncorrected_rms_m=np.sqrt(np.mean(actual**2, axis=0)).tolist(),
        )
    return policy, result


def _extend(policy, rows, source, physics, threads, log):
    """Add one predictor for the lower range without changing the far throw."""
    test = np.random.default_rng(923651).random(len(rows.x)) < 0.20
    train = rows.off_axis & ~test
    test &= rows.off_axis
    if train.sum() < 128 or test.sum() < 32:
        raise ValueError("Insufficient off-axis launches for close-range calibration")
    directions, count = _adjoints(
        rows, train, source, physics, threads, log, near_range=True
    )
    p, q = _compressed_projection(
        rows.x[train],
        rows.error[train],
        rank=jitter.NEAR_RANK,
        floor=0.000125,
        linear=0.003,
        quadratic=0.019,
        batch=2048,
    )
    policy = replace(
        policy, near_projection=p, near_products=q, near_directions=directions
    )
    observed = rows.error[test]

    def residual(use_near):
        error = observed - policy.predict(rows.x[test], 1, near=use_near)
        return np.sqrt(np.mean(error**2, axis=0)).tolist()

    return policy, dict(
        adjoints=count,
        train=int(train.sum()),
        validation=len(observed),
        rms_m=residual(True),
        prior_rms_m=residual(False),
    )


def fit_jitter(
    bundle,
    output,
    source=None,
    *,
    physics="mujoco",
    threads=1,
    samples=65536,
    seed=90415831,
    extend=None,
):
    """Calibrate the high-noise path independently of the low-noise release."""
    if type(samples) is not int or samples < 512 or samples % len(_CONDITIONS):
        raise ValueError("Use at least 512 samples in a multiple of eight")
    if physics not in ("mujoco", "mjbatch") or type(threads) is not int or threads < 1:
        raise ValueError("Expected mujoco or mjbatch and a positive thread count")
    if type(seed) is not int or seed < 0:
        raise ValueError("Expected a nonnegative seed")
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
        raise ValueError("Use the guarded fit-hold bundle before release adjustments")
    with np.load(bundle / "wrist.npz", allow_pickle=False) as wrist:
        if "hold" not in wrist:
            raise ValueError(
                "Train the two-arm hold before fitting jitter compensation"
            )
    packages = ["mujoco", "torch", "casadi", "onnxruntime", "numpy"]
    if physics == "mjbatch":
        packages.append(physics)
    metadata = dict(
        algorithm="apg",
        optimizer="ridge+damped-gauss-newton",
        simulation_only=True,
        physics=physics,
        threads=threads,
        samples=samples,
        seed=seed,
        parent_sha256=jitter.parent_id(parent.manifest),
        versions={p: version(p) for p in packages},
    )
    prior = None
    if extend is not None:
        original = _trained_adjustment(extend, "jitter")
        prior = jitter.Jitter.load(original, parent.manifest)
        if prior.near:
            raise ValueError("This jitter calibration already covers nearby throws")
        metadata["extends_sha256"] = sha256(original).hexdigest()
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "fit-jitter", "g1-basketball")
    with managed_run(root, identity, metadata=metadata) as run:
        with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:
            rows = _collect(parent, samples, seed, log, near_range=prior is not None)
            scene = source or bundle / "court.xml"
            if prior is None:
                policy, counts = _train(rows, scene, physics, threads, log)
            else:
                policy, counts = _extend(prior, rows, scene, physics, threads, log)
        payload = policy.payload(parent.manifest)
        jitter.Jitter.load(payload, parent.manifest)
        path = root / "jitter.npz"
        path.write_bytes(payload)
        result = dict(calibration=counts, jitter_sha256=file_sha256(path))
        run.update(**result)
    return result
