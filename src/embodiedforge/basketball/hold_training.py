"""Fit a two-arm post-release hold, including the return to flat feet.

Training moves the window with the motor queue. Keep the ball, floating
base, both hands and feet in the native rollout. The loss can see poses
and ground reactions. The deployed controller consumes the same six leg
encoders as the starting policy and uses the same 29 position drives.
"""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import wrist
from .adjoint import LaunchAdjoint, UnsupportedContact
from .contacts import ArmPoses, ContactMeasurements, SoleGaps
from .deploy import Deployment
from .follow_training import _optimize, _ramp, _stability, _tensor, _upright
from .launch import launch
from .motion import Spot
from .recovery import START, Recovery, leg_pitch
from .replay import replay
from .scene import DT, SPEED
from .steering_fit import _check
from .steering_samples import DERATED, drives
from .wrist import FIRST, HOLD_FIRST, HOLD_STOP, PITCH_STOP

# Distance in m, aim error in degrees, actuator delay in ticks. All robots
# face +X, including the two throws with an off-axis hoop.
_CASES = ((2.2, 0.0, 0), (3.2, -4.8, 10), (3.2, 4.8, 5), (2.0, 0.0, 0))
_SCALE = (
    [0.009, 0.006, 0.006, 0.009, 0.006, 0.005] * 2
    + [0.021, 0.018, 0.024]
    + [0.23, 0.12, 0.15, 0.19, 0.155, 0.105, 0.12]
    + [0.077, 0.056, 0.055, 0.080, 0.048, 0.058, 0.10]
)


def _shots(model, parent):
    initial, plans, origins = [], [], []
    for i, (distance, yaw, delay) in enumerate(_CASES):
        spot = Spot("hold", distance, yaw, yaw)
        feedback = (
            dict(encoders=parent.encoders)
            if i % 2
            else dict(
                correction=parent.correction, bias_estimator=parent.bias_estimator
            )
        )
        shot = replay(
            model,
            spot,
            parent,
            delay=delay,
            recovery=parent.recovery,
            steering=parent.steering,
            **feedback,
        )
        first = FIRST + delay
        if shot.metrics["release_s"] >= first * DT:
            raise ValueError("Expected a detached ball before fitting the hold")
        initial.append(shot.states[first])
        origins.append([*spot.origin, 0.0])
        # Remove the old feedback before learning the reference trajectory.
        # Feedback on new encoder readings is evaluated in independent shots.
        u = shot.commands[first : PITCH_STOP + delay].copy()
        u[START - FIRST :] = parent.recovery.targets[: PITCH_STOP - START]
        plans.append(u)
    return (
        _tensor(np.stack(initial)),
        _tensor(np.stack(plans)),
        _tensor(origins)[:, None, :],
    )


def _basis(ticks):
    """Cubic B-splines. Use close knots for braking, wider ones for lowering."""
    knots = np.r_[
        np.arange(194, 235, 5),
        np.arange(244, 302, 10),
        np.arange(320, 456, 20),
        np.arange(475, 810, 25),
    ]
    x = ticks[:, None]
    b = ((x >= knots[:-1]) & (x < knots[1:])).astype(float)
    for k in (1, 2, 3):
        span = knots[k:] - knots[:-k]
        b = (x - knots[: -k - 1]) / span[:-1] * b[:, :-1] + (knots[k + 1 :] - x) / span[
            1:
        ] * b[:, 1:]
    b *= _ramp((x - HOLD_FIRST) / 13) * _ramp((HOLD_STOP - 1 - x) / 72)
    return _tensor(b[:, b.sum(axis=0) > 0.04])


def _warm_start(ticks, base, basis):
    """Start by slowing the existing left-arm motion while the right arm extends."""
    phase = np.interp(
        ticks,
        [FIRST, 206, 221, 375, 480, 572, 663.5, 682, PITCH_STOP],
        [FIRST, 206, 219, 225, 340, 425, 583, 682, PITCH_STOP],
    )
    residual = np.zeros_like(base)
    for j in range(15, 22):
        residual[:, j] = np.interp(phase, ticks, base[:, j]) - base[:, j]
    residual[:, 28] = (
        np.deg2rad(15.5) * _ramp((ticks - 217) / 58) * _ramp((530 - ticks) / 95)
    )
    b = basis.numpy()
    return _tensor(
        np.linalg.solve(b.T @ b + 0.06 * np.eye(b.shape[1]), b.T @ residual) / _SCALE
    )


class _Hold:
    def __init__(self, sim, parent):
        self.sim = sim
        m = sim.model
        self.initial, self.plans, self.origin = _shots(m, parent)
        self.prior = launch(sim, self.initial, self.plans)
        self.arms = ArmPoses(m, finger_axis=True)
        self.measure = ContactMeasurements(m)
        self.soles = SoleGaps(m)
        self.load = self.measure(self.prior)[..., 0]
        self.kp = _tensor(m.actuator_gainprm[:, 0])
        self.kv = -_tensor(m.actuator_biasprm[:, 2])
        self.limit = _tensor(m.actuator_forcerange[:, 1])
        self.speed = _tensor(SPEED)
        self.lower, self.upper = _tensor(m.jnt_range[1:30].copy().T)
        self.demand = self._effort(self.plans, self.prior)
        self.scale = _tensor(_SCALE)
        t = np.arange(FIRST, PITCH_STOP + 1)
        self.basis = _basis(t[:-1])
        self.start = _warm_start(t[:-1], self.plans[0].numpy(), self.basis)

        def gate(begin, high, end, stop):
            return _tensor(
                _ramp((t - begin) / (high - begin)) * _ramp((stop - t) / (stop - end))
            )

        self.guide = gate(205, 264, 354, 407)
        self.shoot = gate(215, 272, 425, 496)
        self.still = (gate(231, 268, 333, 368), gate(259, 298, 428, 460))
        self.fall = (gate(367, 416, 613, 721), gate(438, 479, 617, 668))
        self.active = _tensor(_ramp((t[:-1] - HOLD_FIRST) / 7))
        self.brake = _tensor(_ramp((236 - t[:-1]) / 12))
        self.damp = _tensor(_ramp((t - 208) / 98))
        self.settle = _tensor(_ramp((t - 515) / 200))
        self.touch = gate(221, 246, 285, 308)
        self.heel = _tensor(_ramp((t - 281) / 47))
        # Absolute finger elevation in degrees. The shoulder and elbow
        # targets keep the optimizer from achieving this by lowering the arm.
        self.angle = _tensor(
            np.interp(
                t,
                [201, 215, 226, 236, 247, 257, 269, 290, 432, 466, 510, 554, 600],
                [72, 52, 36, 21, 7, -4, -12, -18.5, -18.5, -17.5, -14.5, -12.5, -15],
            )
        )
        self.track = (
            self.shoot
            + 0.42 * gate(202, 218, 260, 301)
            + 0.3 * gate(417, 483, 556, 618)
        )
        # Total 3-D angular speed in rad/s. Use a slower limit on the
        # unloaded guide hand. Both hands can rotate freely on their return.
        self.rate = _tensor(
            np.column_stack(
                (
                    np.interp(
                        t,
                        [199, 210, 237, 264, 335, 396, 437, 471, 577, 700],
                        [9.9, 8, 7.8, 3, 1, 3, 5.6, 6.1, 6, 4],
                    ),
                    np.interp(
                        t,
                        [199, 204, 212, 232, 269, 298, 390, 505, 582, 690],
                        [15.8, 14, 13.55, 12.5, 7, 1.5, 1, 4.3, 5.45, 6],
                    ),
                )
            )
        )

    def _effort(self, u, s):
        return (
            (u - s[:, :-1, 7:36]) * self.kp - s[:, :-1, 49:78] * self.kv
        ).abs() / self.limit

    def _support(self, s):
        # Protect both feet while the heels rise. Then spread the load
        # across the rear pads as they return to the court.
        gap = self.soles(s) * 1000
        heel = gap[..., :2]
        toe = gap[..., 2:]
        velocity = -heel.diff(dim=1) * (0.001 / DT)
        speed = (torch.relu(velocity - 0.079) / 0.05).square()
        height = (torch.relu(heel - 4.4) / 1.4).square()
        loss = 3.3 * (speed.mean((2, 3)) * self.touch[:-1]).mean()
        loss += 2 * (height.mean((2, 3)) * self.touch).mean()
        loss += 2.7 * (torch.relu(toe.amax(-1) + 0.09) / 0.34).square().mean()
        loss += 0.6 * (torch.relu(gap.amin(-1) + 0.396) / 0.13).square().sum() / len(s)
        support = 0.36 * (torch.relu(heel.amin(-1) + 0.16) / 0.12).square()
        support += 0.26 * (torch.relu(heel.amax(-1) + 0.07) / 0.20).square()
        loss += (support.sum(2) * self.heel).mean()
        force = self.measure(s)[..., 0]
        minimum = (0.97 * self.load).clamp(48, 70)
        loss += 0.03 * (torch.relu(minimum - force) / 4).square().sum() / len(s)
        loss += 0.07 * ((force - self.load) / 10).square().mean()
        return loss

    def _pose(self, s):
        elbow, wrist_pos, _, palm, axis = self.arms(s).split(3, dim=-1)
        elbow = elbow - self.origin[:, :, None]
        wrist_pos = wrist_pos - self.origin[:, :, None]
        # The upper-arm targets allow a little lateral movement. The guide
        # palm should still face the ball as its fingers become upright.
        left = (
            ((elbow[:, :, 0] - _tensor([0.224, 0.120, 1.215])) / 0.033).square()
            + ((wrist_pos[:, :, 0] - _tensor([0.221, 0.139, 1.390])) / 0.021).square()
            + ((axis[:, :, 0] - _tensor([0.107, 0.024, 0.994])) / 0.126).square()
            + ((palm[:, :, 0] - _tensor([0.12, -0.991, 0.016])) / 0.205).square()
        )
        right = (
            ((elbow[:, :, 1] - _tensor([0.202, -0.147, 1.26])) / 0.025).square()
            + ((wrist_pos[:, :, 1] - _tensor([0.325, -0.149, 1.397])) / 0.02).square()
        ).sum(-1)
        right += ((s[:, :, 32] - np.deg2rad(85)) / 0.065).square()
        right += (axis[:, :, 1, 1] / 0.092).square() + (
            palm[:, :, 1, 1] / 0.102
        ).square()
        loss = 2.6 * (left.sum(-1) * self.guide).mean() + (right * self.shoot).mean()

        angle = torch.rad2deg(torch.asin(axis[:, :, 1, 2].clamp(-0.99999, 0.99999)))
        loss += 1.6 * (((angle - self.angle) / 3.0).square() * self.track).mean()
        span = round(0.020 / DT)
        drop = angle[:, :-span] - angle[:, span:]
        loss += 0.12 * (torch.relu(drop - 14.75) / 1.6).square().sum() / len(s)
        loss += 0.025 * (angle[:, :90].diff(n=2, dim=1) / 0.16).square().sum() / len(s)

        # The columns are orthonormal. The squared Frobenius norm of the
        # derivative divided by two measures angular speed squared.
        frame = torch.stack((axis, palm, torch.linalg.cross(axis, palm)), dim=-1)
        velocity = frame.diff(dim=1) / DT
        speed = torch.linalg.vector_norm(velocity, dim=(-2, -1)) / np.sqrt(2)
        loss += (
            0.01 * (torch.relu(speed - self.rate[:-1]) / 1.2).square().sum() / len(s)
        )
        loss += 0.26 * (velocity.diff(dim=1) / (125 * DT)).square().sum((-2, -1)).mean()

        # Track a point on the finger axis, separate from the palmar pad.
        finger = wrist_pos + 0.166 * axis
        v = finger.diff(dim=1) / DT
        jerk = finger.diff(n=3, dim=1)
        loss += (
            0.20
            * ((jerk / 9e-6).square().sum(-1).mean(-1) * (0.3 + self.damp[3:])).mean()
        )
        for i in range(2):
            motion = (v[:, :, i] / 0.21).square().sum(-1)
            motion += (axis[:, :, i].diff(dim=1) / DT).square().sum(-1)
            loss += (motion * self.still[i][1:]).mean()
            reach = (torch.relu(v[:, :, i, 0] - 0.20) / 0.45).square()
            lift = wrist_pos[:, :, i, 2].diff(dim=1) / DT
            loss += (
                (reach + (torch.relu(lift + 0.20) / 0.30).square()) * self.fall[i][1:]
            ).mean()
        excess = torch.relu(v.norm(dim=-1) - _tensor([2.45, 3.25]))
        loss += (
            (excess / _tensor([0.28, 0.31])).square() * _tensor([0.08, 0.026])
        ).sum() / len(s)
        loss += (
            0.35
            * (
                (torch.relu(-0.29 - axis[:, :, 0, 1]) / 0.10).square() * self.fall[0]
            ).mean()
        )
        loss += (
            0.58
            * (
                (torch.relu(-0.32 - palm[:, :, 0, 0]) / 0.12).square() * self.fall[0]
            ).mean()
        )
        return loss

    def _constraints(self, s, u):
        q, vel = s[:, :, 7:36], s[:, :, 49:78]
        # Keep a reserve relative to the old shoulder demand during braking,
        # including off-axis shots where the steering correction is larger.
        effort = self._effort(u, s)
        extra = torch.relu(effort - self.demand.clamp_min(0.62) - 0.017)
        loss = 0.18 * ((extra / 0.031).square().sum(2) * self.brake).sum() / len(s)
        loss += (
            0.45
            * ((torch.relu(effort - 0.808) / 0.045).square().sum(2) * self.active).sum()
            / len(s)
        )
        loss += (
            0.7
            * (torch.relu(vel.abs() / self.speed - 0.94) / 0.05).square().sum()
            / len(s)
        )
        reserve = torch.minimum(self.upper - u, u - self.lower)
        loss += 0.2 * (torch.relu(0.065 - reserve) / 0.024).square().sum() / len(s)
        gap = self.arms.clearance(s)
        loss += 0.06 * (torch.relu(0.025 - gap) / 0.0045).square().sum() / len(s)

        # Axial roll changes the palm orientation without bending the hand.
        cosine = q[:, :, [20, 27]].cos() * q[:, :, [21, 28]].cos()
        bend = torch.acos(cosine.clamp(-0.999999, 0.999999))
        flex = torch.relu(bend - _tensor(np.deg2rad([23, 73])))
        loss += 0.08 * (flex / 0.08).square().sum() / len(s)
        loss += (
            0.14
            * (torch.relu(q[:, :, 25] - np.deg2rad(87)) / 0.03).square().sum()
            / len(s)
        )
        loss += 0.07 * (torch.relu(-q[:, :, 18] - 0.82) / 0.05).square().sum() / len(s)
        loss += (
            0.87
            * (torch.relu(np.cos(np.deg2rad(3.88)) - _upright(s)) / 0.00045)
            .square()
            .mean()
        )
        loss += (
            0.58 * ((q[:, :, 12:15] - self.prior[:, :, 19:22]) / 0.034).square().mean()
        )
        loss += (
            0.044
            * ((q[:, -51:, 15:] - self.prior[:, -51:, 22:36]) / 0.024).square().mean()
        )
        arms = vel[:, :, 15:]
        loss += 0.18 * ((arms / 5).square().mean(-1) * self.damp).mean()
        fast = torch.relu(
            arms[:, :, :7].abs() - _tensor([11.0, 8.0, 9.0, 9.5, 6.0, 6.0, 6.0])
        )
        loss += 0.44 * (fast / 3).square().sum() / len(s)
        return loss

    def __call__(self, weights):
        delta = self.basis @ (weights * self.scale)
        u = self.plans + delta
        s = launch(self.sim, self.initial, u)
        loss = self._pose(s) + self._constraints(s, u) + self._support(s)
        loss += 1.2 * _stability(s - self.prior, self.settle)
        du = u.diff(dim=1)
        ddu = du.diff(dim=1)
        loss += 0.4 * (torch.relu(du.abs() - 0.037) / 0.003).square().sum() / len(s)
        loss += 0.06 * (torch.relu(ddu.abs() - 0.004) / 0.002).square().sum() / len(s)
        loss += 0.13 * ((du / 0.012).square().mean(-1) * self.damp[2:]).mean()
        loss += 0.27 * (ddu / 0.00135).square().mean()
        dev = weights - self.start
        loss += 0.113 * dev.square().mean() + 0.42 * dev.diff(dim=0).square().mean()
        loss += 0.078 * weights.diff(n=2, dim=0).square().mean()
        loss += 0.29 * (delta[:, :15] / self.scale[:15]).square().mean()
        loss += 0.63 * (delta[:20] / self.scale).square().mean()
        return loss, delta, s

    def stats(self, s):
        pose = self.arms(s)
        # Approximate the common late hold in the actuator's frame.
        window = slice(290 - FIRST, 375 - FIRST)
        angle = torch.rad2deg(torch.asin(pose[:, :, 1, 14].clamp(-1, 1)))
        return dict(
            finger_deg=angle[:, window].mean().item(),
            guide_wrist_m=pose[:, window, 0, 5].mean().item(),
            shoot_wrist_m=pose[:, window, 1, 5].mean().item(),
            min_sole_load_n=self.measure(s)[..., 0].min().item(),
            min_arm_gap_mm=1000 * self.arms.clearance(s).min().item(),
        )


def _interior(
    obj,
    best,
    *,
    fractions=(0.0, 0.0002, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032),
):
    """A step ending at exactly zero gap can land on a contact discontinuity.

    Compare small interpolations toward the initial fit with the native
    engine. Reserve 0.1 micrometre from zero at each sampled sole pad so
    the numerical derivative probes the same contact branch. A moving heel
    still crosses zero between ticks. The reserve is numerical, not a claim
    about physical tracking precision.
    """
    candidates = []
    with torch.no_grad():
        for fraction in fractions:
            p = best.lerp(obj.start, fraction)
            try:
                loss, _, s = obj(p)
            except UnsupportedContact:
                continue
            margin = obj.soles(s).abs().min().item()
            if margin >= 1e-7:
                candidates.append((loss.item(), fraction, margin, p))
    if not candidates:
        raise ArithmeticError("No hold with a stable foot contact branch")
    loss, fraction, gap, p = min(candidates, key=lambda c: c[0])
    return p, dict(
        loss=loss,
        blend_to_start=fraction,
        min_abs_sole_gap_um=gap * 1e6,
        gradient=_check(obj, p),
    )


def fit_hold(bundle, output, source=None, *, physics="mujoco", threads=1, updates=240):
    """Train from an exported fit-wrist bundle. Export using the original base."""
    if type(updates) is not int or updates < 1:
        raise ValueError("Hold training requires a positive update count")
    torch.set_num_threads(1)
    bundle = Path(bundle)
    parent = Deployment(bundle)
    if (
        "wrist" not in parent.manifest
        or parent.steering is None
        or parent.steering.effort is None
        or parent.steering.wide is None
    ):
        raise ValueError("Use an off-axis guarded deployment with fit-wrist")
    previous = (bundle / "wrist.npz").read_bytes()
    raw = Recovery.load(
        (bundle / "recovery.npz").read_bytes(),
        parent.model(),
        parent.manifest["checkpoint_sha256"],
    )
    # Reject a second hold before compiling the adjoint.
    with np.load(bundle / "wrist.npz", allow_pickle=False) as data:
        if "hold" in data:
            raise ValueError("This controller already contains a hold")
    sim = LaunchAdjoint.build(
        source or bundle / "court.xml",
        form="overhead",
        physics=physics,
        threads=threads,
        mass=DERATED[0],
        friction=DERATED[1],
        dynamics=drives(DERATED),
    )
    packages = ["mujoco", "torch", "casadi", "onnxruntime", "numpy"]
    if physics == "mjbatch":
        packages.append(physics)
    metadata = dict(
        algorithm="apg",
        optimizer="LBFGS",
        simulation_only=True,
        physics=physics,
        threads=threads,
        updates=updates,
        cases=_CASES,
        versions={p: version(p) for p in packages},
        parent_sha256=wrist.parent_id(parent.manifest),
        prior_wrist_sha256=parent.recovery_sha256,
        first_changed_tick=HOLD_FIRST + 1,
        rejoin_tick=HOLD_STOP - 1,
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "fit-hold", "g1-basketball")
    with managed_run(root, identity, metadata=metadata) as run:
        obj = _Hold(sim, parent)
        gradient = _check(obj, obj.start)
        with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:
            best, stats = _optimize(obj, obj.start, updates, log)
        p, accepted = _interior(obj, best)
        with torch.no_grad():
            _, delta, final = obj(p)
            before, after = obj.stats(obj.prior), obj.stats(final)
        # Preserve the old bias calibration. Fade the predicted change out
        # as the new motion rejoins the original standing trajectory.
        diff = (final - obj.prior)[:, START - FIRST : -1, 7:36].mean(0)
        fade = _ramp(
            (PITCH_STOP - 1 - np.arange(START, PITCH_STOP)) / (PITCH_STOP - HOLD_STOP)
        )
        pitch = leg_pitch(diff.numpy()) * fade
        hold = delta[HOLD_FIRST - FIRST : HOLD_STOP - FIRST].numpy()
        data = wrist.with_hold(previous, parent.manifest, hold, pitch)
        wrist.apply(data, parent.manifest, parent.model(), raw)
        path = root / "wrist.npz"
        path.write_bytes(data)
        result = dict(
            gradient=gradient,
            optimizer=stats,
            accepted=accepted,
            before=before,
            after=after,
            wrist_sha256=file_sha256(path),
        )
        run.update(**result)
    return result
