"""Fit leg support in the brief interval between release and ankle feedback.

The existing arm motion, launch, actuator limits, and long return remain
frozen. Only six leg pitch targets can change. The result uses the same
recovery artifact and requires no extra feedback or observations.
"""

from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from ..runtime.hashing import file_sha256
from ..runtime.records import managed_run, run_identity
from .adjoint import LaunchAdjoint
from .bearing import BASE_DEG, MAX_DEG
from .contacts import ContactMeasurements, SoleGaps
from .deploy import Deployment
from .follow_training import _optimize
from .launch import launch, release_state
from .motion import Spot
from .recovery import FOLLOW, PITCH, START
from .replay import replay
from .scene import DT, SPEED
from .steering_fit import _check, _pulses
from .steering_samples import DERATED, drives


def _shots(sim, parent, seed):
    """Collect post-release states, moving the window with the motor queue."""
    rng = np.random.default_rng(seed)
    limit = MAX_DEG if parent.steering.wide is not None else BASE_DEG
    states, commands = [], []
    for i in range(32):
        if i < 10:
            distance = 2.0 + 0.3 * (i // 2)
            angle = (0.0, -0.9, 1.5, 0.95)[i % 4]
            offset, sigma, delay = np.zeros(3), 0.0, 0
        else:
            # Long throws toward the shooting arm put the least weight
            # on the supporting foot. Include the opposite direction too.
            distance = rng.uniform(3.0, 3.22)
            angle = min(limit, rng.uniform(2.8, MAX_DEG))
            if i % 4:
                angle = -angle
            offset = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
            sigma, delay = 0.0008, int(rng.integers(11))
        feedback = (
            dict(encoders=parent.encoders)
            if i % 2
            else dict(
                camera_sigma=2.5 * sigma,
                bias_estimator=parent.bias_estimator,
                correction=parent.correction,
            )
        )
        shot = replay(
            sim.model,
            Spot("footing", distance, angle, angle),
            parent,
            recovery=parent.recovery,
            steering=parent.steering,
            encoder_sigma=sigma,
            noise_seed=seed + i,
            offset=offset,
            delay=delay,
            **feedback,
        )
        first = FOLLOW + delay
        if shot.metrics["release_s"] >= first * DT:
            raise ValueError("Footing adjustment would overlap the release")
        states.append(shot.states[first])
        commands.append(shot.commands[first : START + delay])
    return torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(commands))


class _Footing:
    def __init__(self, sim, parent, seed, *, shots=None, margin_mm=0.35):
        self.sim = sim
        model = sim.model
        self.soles = SoleGaps(model)
        self.measure = ContactMeasurements(model)
        self.initial, self.plans = _shots(sim, parent, seed) if shots is None else shots
        self.margin_mm = margin_mm
        self.prior = launch(sim, self.initial, self.plans)
        self.kp = torch.from_numpy(model.actuator_gainprm[:, 0])
        self.kv = -torch.from_numpy(model.actuator_biasprm[:, 2])
        self.limit = torch.from_numpy(model.actuator_forcerange[:, 1])
        self.baseline = self._effort(self.plans, self.prior).abs().clamp_min(0.83)
        self.joints = torch.eye(29, dtype=torch.float64)[list(PITCH)]
        self.basis = torch.from_numpy(
            _pulses(START - FOLLOW, np.arange(3, 76, 7), 12.5, fade_in=5, fade_out=13)
        )
        self.basis[87:] = 0

    def _effort(self, commands, path):
        q = path[:, :-1, 7:36]
        v = path[:, :-1, 49:78]
        return ((commands - q) * self.kp - v * self.kv) / self.limit

    def __call__(self, weights):
        change = (self.basis @ weights) @ self.joints * 0.003
        commands = self.plans + change
        path = launch(self.sim, self.initial, commands)
        release_state(path)
        diff = path - self.prior
        count = len(commands)
        # The closest of four pads may switch as a foot rolls forward.
        # Limit both unloading and the returning load on each independent foot.
        gap_mm = (self.soles(path) * 1000).amin(-1)
        force = self.measure(path[:, :84])[..., 0]
        loss = torch.relu((gap_mm + self.margin_mm) / 0.075).square().sum() / count
        loss += 0.3 * (torch.relu(45.0 - force) / 20.0).square().sum() / count
        loss += 0.2 * (torch.relu(force - 235.0) / 40.0).square().sum() / count
        excess = torch.relu(self._effort(commands, path).abs() - self.baseline)
        loss += 0.8 * (excess / 0.04).square().sum() / count
        speed = path[:, :, 49:78].abs() / torch.from_numpy(SPEED)
        loss += 0.5 * (torch.relu(speed - 0.9) / 0.03).square().sum() / count
        # Return to the fitted motion before the ankle filter takes over.
        loss += 0.10 * (diff[:, :, 7:36] / 0.002).square().mean()
        loss += 0.11 * (diff[:, :, 49:78] / 0.14).square().mean()
        loss += 0.085 * (diff[:, :, :3] / 0.0007).square().mean()
        loss += 0.10 * (diff[:, 81:, 3:7] / 0.0005).square().mean()
        loss += 0.08 * (diff[:, 81:, 43:49] / 0.015).square().mean()
        legs = change[:, list(PITCH)]
        loss += 0.05 * (legs / 0.003).square().mean()
        loss += 0.06 * (legs.diff(dim=0) / 0.0008).square().mean()
        loss += 0.08 * (legs.diff(n=2, dim=0) / 0.00014).square().mean()
        loss += 0.003 * weights.square().mean()
        return loss, change, path

    def metrics(self, path):
        return {
            "min_load_n": self.measure(path)[..., 0].min().item(),
            "max_nearest_gap_mm": (self.soles(path).amin(-1).max() * 1000).item(),
        }


def fit_footing(
    bundle, output, source=None, *, physics="mujoco", threads=1, updates=52, seed=831265
):
    if updates < 1:
        raise ValueError("Footing requires a positive update count")
    torch.set_num_threads(1)
    parent = Deployment(bundle)
    if (
        parent.recovery is None
        or parent.recovery.follow is None
        or parent.steering is None
        or parent.steering.tracking is None
    ):
        raise ValueError("Footing needs a tracked overhead bundle with follow-through")
    sim = LaunchAdjoint.build(
        source,
        form="overhead",
        physics=physics,
        threads=threads,
        mass=DERATED[0],
        friction=DERATED[1],
        dynamics=drives(DERATED),
    )
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    checkpoint = parent.manifest["checkpoint_sha256"]
    packages = ["mujoco", "torch", "numpy", "casadi", "onnxruntime"]
    if physics == "mjbatch":
        packages.append("mjbatch")
    info = {
        "kind": "basketball-recovery-apg",
        "algorithm": "apg",
        "optimizer": "LBFGS",
        "checkpoint_sha256": checkpoint,
        "parent_sha256": file_sha256(Path(bundle) / "manifest.json"),
        "prior_recovery_sha256": parent.recovery_sha256,
        "contract": parent.recovery.contract,
        "physics": physics,
        "threads": threads,
        "updates": updates,
        "seed": seed,
        "joints": list(PITCH),
        "versions": {k: version(k) for k in packages},
    }
    identity = run_identity("basketball", "fit-footing", "g1-basketball")
    with managed_run(root, identity, metadata=info) as run:
        flight = _Footing(sim, parent, seed)
        weights = torch.zeros((flight.basis.shape[1], len(PITCH)), dtype=torch.float64)
        gradient = _check(flight, weights)
        with (root / "metrics.jsonl").open("x", encoding="utf-8") as log:
            weights, stats = _optimize(flight, weights, updates, log)
        with torch.no_grad():
            _, change, path = flight(weights)
            before, after = flight.metrics(flight.prior), flight.metrics(path)
        policy = replace(
            parent.recovery, follow=parent.recovery.follow + change.numpy()
        )
        policy.check(sim.model)
        archive = root / "recovery.npz"
        archive.write_bytes(policy.payload(checkpoint))
        summary = {
            "gradient": gradient,
            "stages": [stats],
            "before": before,
            "after": after,
            "max_change_rad": change.abs().max().item(),
            "recovery_sha256": file_sha256(archive),
        }
        run.update(summary)
    return summary
