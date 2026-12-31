"""Refine the post-release finger elevation through actual G1 dynamics."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from . import wrist
from .adjoint import LaunchAdjoint
from .contacts import ContactMeasurements, FingerAxes
from .deploy import Deployment
from .follow_training import _optimize
from .footing_training import _shots
from .launch import launch
from .recovery import FOLLOW, START
from .scene import DT, SPEED
from .steering_fit import _check, _pulses
from .steering_samples import DERATED, drives


class _Wrist:
    def __init__(self, simulator, shots):
        self.sim = simulator
        model = simulator.model
        self.initial, self.controls = shots
        self.prior = launch(simulator, *shots)
        self.axes = FingerAxes(model)
        self.contacts = ContactMeasurements(model)
        self.baseline = self.elevation(self.prior)
        self.load = self.contacts(self.prior)[..., 0]
        self.joints = torch.eye(29, dtype=torch.float64)[list(wrist.JOINTS)]
        # Shoulder, elbow, wrist pitch and yaw. Keep the roll fixed.
        self.scale = self.initial.new_tensor([0.018, 0.014, 0.013, 0.035, 0.06, 0.02])
        n = START - wrist.FIRST
        pulses = _pulses(n, np.arange(1, n - 5, 5), 8.0, fade_in=4, fade_out=12)
        pulses[-wrist.REJOIN :] = 0
        self.basis = torch.from_numpy(
            np.pad(pulses, ((wrist.FIRST - FOLLOW, 0), (0, 0)))
        )
        self.limit = torch.from_numpy(model.actuator_forcerange[:, 1])
        self.kp = torch.from_numpy(model.actuator_gainprm[:, 0])
        self.kv = -torch.from_numpy(model.actuator_biasprm[:, 2])
        self.lower, self.upper = torch.from_numpy(model.jnt_range[1:30].copy().T)
        self.span = round(0.020 / DT)

    def elevation(self, states):
        return torch.rad2deg(
            torch.asin(self.axes(states)[:, :, 1].clamp(-0.99999, 0.99999))
        )

    def drop(self, angles):
        return angles[:, : -self.span] - angles[:, self.span :]

    def __call__(self, weights):
        delta = (self.basis @ (weights * self.scale)) @ self.joints
        controls = self.controls + delta
        states = launch(self.sim, self.initial, controls)
        angles = self.elevation(states)
        # Penalize the projected drop over one 50 Hz frame, and sharp
        # reversals within that frame. Keep the downward follow-through.
        drop = self.drop(angles)
        step = -angles.diff(dim=1)
        loss = (torch.relu(drop - 14.7) / 1.5).square().sum(1).mean()
        loss += 0.09 * (step.diff(dim=1) / 0.15).square().sum(1).mean()
        loss += 0.3 * (torch.relu(step - 1.66) / 0.21).square().sum(1).mean()
        loss += 0.6 * ((angles - self.baseline) / 3.0).square().mean()
        loss += 0.3 * torch.relu(angles[:, 76:85] - 0.15).square().sum(1).mean()
        loss += 0.15 * (angles[:, 63:] - self.baseline[:, 63:]).square().mean()

        velocity = states[:, :, 49:78]
        requested = (controls - states[:, :-1, 7:36]) * self.kp - velocity[
            :, :-1
        ] * self.kv
        effort = requested.abs() / self.limit
        speed = velocity.abs() / torch.from_numpy(SPEED)
        loss += (torch.relu(effort - 0.87) / 0.05).square().sum() / len(controls)
        loss += 0.4 * (torch.relu(speed - 0.935) / 0.04).square().sum() / len(controls)
        gap = torch.minimum(self.upper - controls, controls - self.lower)[
            :, :, wrist.JOINTS
        ]
        loss += (torch.relu(0.015 - gap) / 0.01).square().sum() / len(controls)
        force = self.contacts(states)[..., 0]
        loss += (torch.relu(self.load.clamp_max(44) - force) / 4).square().sum() / len(
            controls
        )
        loss += 0.1 * ((force - self.load) / 2.0).square().mean()
        # Preserve the state handed to the existing closed-loop recovery.
        diff = states[:, -15:] - self.prior[:, -15:]
        loss += 0.3 * (diff[:, :, 7:36] / 0.004).square().mean()
        loss += 0.12 * (diff[:, :, 49:78] / 0.16).square().mean()
        loss += 0.15 * (diff[:, :, :3] / 0.0004).square().mean()
        loss += 0.1 * (diff[:, :, 3:7] / 0.0004).square().mean()
        loss += 0.025 * weights.square().mean()
        loss += 0.02 * (delta / 0.033).square().sum()
        loss += 0.013 * (delta.diff(dim=0) / 0.005).square().sum()
        loss += 0.045 * (delta.diff(n=2, dim=0) / 0.0014).square().sum()
        return loss, delta, states

    def stats(self, states):
        peak = self.drop(self.elevation(states)).amax(1)
        return dict(
            median_20ms_drop_deg=float(torch.quantile(peak, 0.5)),
            max_20ms_drop_deg=float(peak.max()),
            min_load_n=float(self.contacts(states)[..., 0].min()),
        )


def fit_wrist(
    bundle,
    output,
    source=None,
    *,
    physics="mujoco",
    threads=1,
    updates=72,
    seed=6617291,
):
    if updates < 1 or seed < 0:
        raise ValueError("Expected a positive update count and a nonnegative seed")
    torch.set_num_threads(1)
    parent = Deployment(bundle)
    if (
        "wrist" in parent.manifest
        or parent.recovery is None
        or parent.recovery.follow is None
        or parent.steering is None
        or parent.steering.effort is None
    ):
        raise ValueError("Use a guarded overhead controller without wrist refinement")
    sim = LaunchAdjoint.build(
        source or Path(bundle) / "court.xml",
        form="overhead",
        physics=physics,
        threads=threads,
        mass=DERATED[0],
        friction=DERATED[1],
        dynamics=drives(DERATED),
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    packages = ["mujoco", "torch", "casadi", "onnxruntime", "numpy"]
    if physics == "mjbatch":
        packages.append(physics)
    metadata = dict(
        algorithm="apg",
        simulation_only=True,
        physics=physics,
        threads=threads,
        versions={p: version(p) for p in packages},
        parent_sha256=wrist.parent_id(parent.manifest),
        seed=seed,
        updates=updates,
        first_tick=wrist.FIRST,
        joints=wrist.JOINTS,
    )
    identity = run_identity("basketball", "fit-wrist", "g1-basketball")
    with managed_run(root, identity, metadata=metadata) as run:
        flight = _Wrist(sim, _shots(sim, parent, seed))
        weights = flight.initial.new_zeros((flight.basis.shape[1], len(wrist.JOINTS)))
        gradient = _check(flight, weights)
        with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:
            best, stats = _optimize(flight, weights, updates, log)
        with torch.no_grad():
            _, delta, final = flight(best)
            before, after = flight.stats(flight.prior), flight.stats(final)
        adjusted = delta.numpy()[wrist.FIRST - FOLLOW :, wrist.JOINTS]
        data = wrist.payload(adjusted, parent.manifest)
        wrist.apply(data, parent.manifest, parent.model(), parent.recovery)
        path = root / "wrist.npz"
        path.write_bytes(data)
        result = dict(
            gradient=gradient,
            optimizer=stats,
            before=before,
            after=after,
            max_change_rad=float(delta.abs().max()),
            wrist_sha256=file_sha256(path),
        )
        run.update(**result)
    return result
