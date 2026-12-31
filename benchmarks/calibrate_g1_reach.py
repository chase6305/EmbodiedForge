"""Calibrate the strength of a previously trained long-shot correction.

Use an exported hold with v2 jitter compensation. Increase the rate of
difficult starts by perturbing the *estimated* grip at tick 90. The physics
still sees the original ball. Launch each retained example without the extra
negative-yaw reach, including the usual later feedback. Only the label uses
the released ball, the chosen motor delay and the true motor limits.
"""

import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_stream import plant_model, sample_spot

from embodiedforge.basketball import jitter, range_guard
from embodiedforge.basketball.control import ShotController
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.grip import CENTER
from embodiedforge.basketball.motion import STEPS, reference, rotation
from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT
from embodiedforge.basketball.steering import SteeringState
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PLANTS = ("derated",) * 4 + ("midpoint", "ball", "drives", "derated")
END = 207
RIDGE = 0.001
FLOOR = 0.012


class _Calibration(SteeringState):
    """Record tick 167 inputs and disable just the intervention being scored."""

    def __init__(self, steering, target, mix):
        super().__init__(steering)
        self.target(target)
        self.mix = mix
        self.inputs = None
        self.triggered = False

    def adjust_hold(self, reading):
        current = super().adjust_hold(reading)
        if not self.independent_roll or self.off_axis is None:
            return current
        # Randomly approach the low end of the grip prior. This is a
        # calibration intervention, independent of physical placement.
        grip = current[0] - CENTER[0] + 0.64 * (current[1] - CENTER[1])
        delta = self.mix * (0.00405 + grip + min(0.0, grip + 0.001) * 0.05)
        return current - np.array([delta, 0.0])

    def _opposite_reach(self, commands):
        x = range_guard.readings(self, commands)
        # Include less extreme requests to identify cases where pushing
        # farther would overshoot, even with a saturated lateral request.
        if x[389] < 0.024 or x[314] < 0.047 or x[388] < 0.024 or x[390] < 0.012:
            return None
        self.triggered = super()._opposite_reach(commands) is not None
        early = range_guard.features(x[None])[0]
        self.inputs = jitter.reach_readings(
            early, self.angles, jitter.phase_index(self)
        )
        return None


class _Launch:
    def __init__(self, policy, plant):
        self.actor = policy
        self.model = plant_model(policy, "original", plant)
        self.nominal = policy.model()
        self.data = mj.MjData(self.model)
        self.qpos, _ = reference(self.model)

    def run(self, seed, index, delay, sigma, mix):
        rng = np.random.default_rng([seed, index])
        spot = sample_spot(rng, index, (3.67, 5.13), (3.03, 3.20), "negative")
        offset = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
        dd, da = rng.uniform(-1, 1, 2) * [0.02, 0.5]
        target = (rotation(np.deg2rad(da)) @ spot.target) * (1 + dd / spot.distance)
        p, m, d = self.actor, self.model, self.data
        noise = rng.normal(0, sigma, (STEPS, m.nu)) + rng.normal(0, sigma / 4, m.nu)
        policy = ShotController(
            self.nominal, target, p, encoders=p.encoders, steering=p.steering
        )
        state = _Calibration(p.steering, target, mix)
        policy._steer = state
        plan = policy._commands
        mj.mj_resetData(m, d)
        d.qpos[:] = self.qpos
        d.qpos[36:39] += offset
        peak = 0.0
        for k in range(END + delay):
            if k <= 179:
                policy.step(k, joints=d.qpos[7:36] + noise[k])
                if k == 167 and state.inputs is None:
                    return None
                if k == 179:
                    p.recovery.apply_follow(self.nominal, plan, support=state.support)
            u = plan[max(k - delay, 0)]
            if k - delay >= 165:
                torque = (u - d.qpos[7:36]) * m.actuator_gainprm[:, 0]
                torque += d.qvel[6:35] * m.actuator_biasprm[:, 2]
                peak = max(
                    peak, float(np.abs(torque / m.actuator_forcerange[:, 1]).max())
                )
            d.ctrl[:] = u
            mj.mj_step(m, d)
        # Descending height crossing for the semi-implicit flight integrator.
        vz = d.qvel[37] - GRAVITY * DT / 2
        apex = d.qpos[38] + max(0, vz) ** 2 / (2 * GRAVITY)
        time = vz / GRAVITY + np.sqrt(2 * max(1e-8, apex - RIM_HEIGHT) / GRAVITY)
        error = d.qpos[36:38] + d.qvel[35:37] * time - target
        if not np.isfinite(error).all() or peak >= 1.10 or np.abs(error).max() >= 0.5:
            return None
        return state.inputs, error, state.triggered


def _collect(policy, group, count, seed):
    trial = _Launch(policy, PLANTS[group])
    rng = np.random.default_rng([seed, group])
    for i in range(count):
        mix = rng.uniform(0.25, 0.985)
        delay = int(rng.integers(4 if i % 3 == 1 else 7, 11))
        sigma = rng.choice([0.71, 0.79, 0.8, 0.81, 0.88, 0.96, 1.01]) * 0.001
        sample = trial.run(seed + 4099 * group, i, delay, sigma, mix)
        if sample is not None:
            yield sample


def fit(x, y, triggered):
    # Solve the weighted ridge problem in raw coordinates, retaining a
    # minimum scale for almost-constant angles and a separate intercept.
    weights = 1.0 + 10 * triggered
    center = x.mean(0)
    scale = np.maximum(x.std(0), FLOOR)
    a = np.column_stack([np.ones(len(x)), x - center])
    weighted = a.T * weights
    gram = weighted @ a / weights.sum()
    gram.flat[:: len(gram) + 1] += RIDGE * np.r_[1.0, scale**2]
    result = np.linalg.solve(gram, weighted @ y / weights.sum())
    result[0] -= center @ result[1:]
    return result


def calibrate(bundle, output, samples=32768, seed=458068127):
    from dataclasses import replace

    if seed < 0 or samples < 512 or samples % len(PLANTS):
        raise ValueError(
            "Use a nonnegative seed and at least 512 draws in multiples of eight"
        )
    actor = Deployment(bundle)
    prior = actor.steering.jitter if actor.steering else None
    if prior is None or not prior.near or prior.adaptive:
        raise ValueError("Supply the v2 near-range jitter controller")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for g, plant in enumerate(PLANTS):
        before = len(rows)
        rows.extend(_collect(actor, g, samples // len(PLANTS), seed))
        print(g, plant, len(rows) - before, "retained", flush=True)
    if not rows:
        raise ValueError("No eligible shots")
    x, y, triggered = map(np.stack, zip(*rows, strict=True))
    if triggered.sum() < 12:
        raise ValueError("Too few interventions to fit a forecast")
    matrix = fit(x, y, triggered)
    fitted = replace(prior, reach_weights=matrix)
    data = fitted.payload(actor.manifest)
    jitter.Jitter.load(data, actor.manifest)
    dest = output / "jitter.npz"
    dest.write_bytes(data)
    result = dict(
        status="complete",
        simulation_only=True,
        algorithm="weighted-ridge",
        physics="mujoco",
        seed=seed,
        samples=samples,
        retained=len(rows),
        triggered=int(triggered.sum()),
        ridge=RIDGE,
        scale_floor=FLOOR,
        manifest_sha256=file_sha256(bundle / "manifest.json"),
        extends_sha256=file_sha256(bundle / "jitter.npz"),
        jitter_sha256=file_sha256(dest),
    )
    write_json(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=458068127)
    args = parser.parse_args()
    print(calibrate(**vars(args)))
