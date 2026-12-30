"""Calibrate an adaptive G1 release against multiple simulated drive responses.

The first pass learns four bounded encoder signals predicting load imbalance.
Subsequent passes adjust the launch transition and range. All passes fit
pulse amplitudes with damped Gauss-Newton and implicit contact derivatives.
Each published snapshot is a complete actor.
"""

import argparse
import gc
import json
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_contact_loss import (
    FOLLOW,
    PAIR_STAGES,
    UNLOADING,
    WINDOW,
    LaunchBatch,
    NormalEquations,
    World,
    pulse_derivative,
)
from g1_contact_trials import NOMINAL, PROFILES, SEEDS, spec, training_targets, trials
from g1_contact_workers import local_factory, start_worlds
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.motion import CUP_END, contract
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256
from embodiedforge.runtime.records import managed_run, run_identity


def _features(actor, observation, aim):
    import torch

    d, y = actor.aim_coordinates(aim)
    h = actor.finger_signal(observation[:, 2:])
    columns = [torch.ones_like(d), d]
    if actor.transition:
        y = y * 4
        columns.extend([d * d, d**3, y, y * d])
    return torch.cat([*columns, h, h * d], dim=1).numpy()


def _batch(actor, source, profile, index, stage, *, settings=None):
    import torch

    from embodiedforge.basketball.adaptive_fit import _initial

    model = build_scene(source, form="adaptive", **spec(profile))
    targets, offsets, delays, rng = (
        trials(stage, index) if settings is None else settings
    )
    n = len(targets)
    initial, base = _initial(model, offsets)
    ticks = np.maximum(np.arange(grip.START + 10) - delays[:, None], 0)
    trace = rollout.rollout(model, mj.MjData(model), initial, base[ticks])[0]
    states = trace[np.arange(n), grip.START + delays - 1, 1:]
    angles = grip.measure(
        trace[:, :, 8:37], first_step=1, sigma=0.00015 if index else 0.0, seed=rng
    )
    obs = torch.from_numpy(np.column_stack((targets, angles)))
    with torch.no_grad():
        commands = actor(obs).numpy()
        aim = actor.corrected_aim(obs)
        if stage == "taper":
            # Take one training-only inverse step towards the requested
            # shot. Keep the leg command conditioned on the original range.
            from embodiedforge.basketball.launch import crossing, release_state

            queued = trace[np.arange(n), grip.START + delays - 1]
            path = rollout.rollout(model, mj.MjData(model), queued, commands)[0]
            actual = crossing(release_state(torch.from_numpy(path[:, :, 1:])))[0]
            stance = torch.from_numpy(commands) - actor.aimed(aim, obs[:, 2:])
            aim = actor.applied_aim(aim + 0.83 * (obs[:, :2] - actual))
            commands = (actor.aimed(aim, obs[:, 2:]) + stance).numpy()
        elif stage == "ease":
            # Different requests beyond the envelope generate the same
            # throw. Supervise and differentiate at its applied coordinates.
            aim = actor.applied_aim(aim)
        features = _features(actor, obs, aim)
        targets = training_targets(stage, targets, aim.numpy())
    tail = np.broadcast_to(base[CUP_END : CUP_END + FOLLOW], (n, FOLLOW, model.nu))
    return LaunchBatch(
        states, np.concatenate((commands, tail), axis=1), targets, features, stage
    )


def _initialize(group, share_graphs=False):
    # A single process owns each group of compiled CasADi graphs and MuJoCo data.
    global _worlds
    factory = local_factory(World, share_graphs)
    _worlds = [(i, factory(*parameters)) for i, parameters in group]


def _clear_worlds():
    _worlds.clear()
    gc.collect()


def _evaluate(weights, linearize):
    return [(i, world.evaluate(weights, linearize)) for i, world in _worlds]


@contextmanager
def _worlds_map(source, profiles, batches, pulses, workers, *, share_graphs=False):
    tasks = [
        (i, (source, spec(profile), profile == NOMINAL, batch, pulses))
        for i, (profile, batch) in enumerate(zip(profiles, batches, strict=True))
    ]
    count = min(workers, len(tasks))
    with ExitStack() as stack:
        pools = start_worlds(
            stack, _initialize, [(tasks[i::count], share_graphs) for i in range(count)]
        )

        def evaluate(weights, linearize):
            futures = [pool.submit(_evaluate, weights, linearize) for pool in pools]
            # Keep the order of reductions independent of the worker count.
            data = dict(item for future in futures for item in future.result())
            return [row for i in range(len(tasks)) for row in data[i]]

        yield evaluate
        cleanup = [pool.submit(_clear_worlds) for pool in pools]
        for task in cleanup:
            task.result()


def _accumulate(rows, features, system):
    """Pull per-shot equations back to shared weights in a fixed order."""
    if system.gradient.size:
        controls = np.stack([loss.gradient for loss, _ in rows])
        gram = np.stack([loss.gram for loss, _ in rows])
        system.gradient += (features.T @ controls).ravel()
        # Each block (a,b) is sum_i h[i,a] h[i,b] J_i.T J_i.
        n, m = features.shape
        k = controls.shape[1]
        products = (features[:, :, None] * features[:, None, :]).reshape(n, m * m)
        blocks = products.T @ gram.reshape(n, k * k)
        system.gram += (
            blocks.reshape(m, m, k, k).transpose(0, 2, 1, 3).reshape(system.gram.shape)
        )
    system.loss += sum(loss.loss for loss, _ in rows)
    metrics = {}
    for key in rows[0][1]:
        reduce = (
            sum
            if key == "contact_break_ticks"
            else min
            if key.startswith("min_")
            else max
        )
        metrics[key] = reduce(row[key] for _, row in rows)
    return metrics


class Adjustment:
    """Pulse changes in radians, with the same limits as the exported policy."""

    def __init__(self, actor, model, count, stage="share"):
        import torch

        from embodiedforge.basketball.adaptive import _D_LIMIT

        self.actor = actor
        self.margin = (
            0.014 if stage in PAIR_STAGES else 0.009 if stage == "support" else 0.0
        )
        self.soft_limit, self.band = (0.033, 0.0023) if self.margin else (0.031, 0.0043)
        self.model = model
        self.anchor = actor.direction.detach().numpy().copy()
        self.response = actor.finger_response.detach().numpy().copy()
        self.scale = np.tile(actor.scale.numpy(), actor.pulses.shape[1])
        modes = self.response.shape[1]
        self.base_rows = 6 if actor.transition else 2
        self.shape = (self.base_rows + 2 * modes, len(self.scale))
        joints = [
            1.55,
            1.45,
            1.55,
            1.65,
            1.35,
            1.48,
            1.35,
            0.92,
            0.86,
            0.86,
            1.0,
            1.0,
            0.96,
            0.9,
            0.75,
            0.67,
            0.70,
        ]
        fixed = [1, 1, 1.2, 1.45, 1.6, 1.7][: self.base_rows]
        factors = np.array(fixed + [1.5] * modes + [1.65] * modes)
        self.regularizer = (
            np.outer(factors, np.tile(joints, len(self.scale) // 17))
            * np.sqrt(count)
            / 0.11
        )
        self.limits = model.jnt_range[13:30]
        self.jac = pulse_derivative(actor.pulses.numpy())[:WINDOW, 12:].reshape(
            -1, len(self.scale)
        )
        self.grid = np.array(
            [
                (1, d, d * d, d**3, y * 4, y * 4 * d)[: self.base_rows]
                for d in np.linspace(actor.range_min, _D_LIMIT, 13)
                for y in (-actor.lateral_limit, actor.lateral_limit)
            ]
        )
        y = actor.base.new_tensor([[-actor.lateral_limit], [actor.lateral_limit]] * 13)
        d = torch.from_numpy(self.grid[:, 1:2])
        self.base = (
            actor.commands(actor.weights(d, y)).numpy()[:, :, 12:].reshape(len(d), -1)
        )
        self.domain = -actor.range_min

    def system(self, weights, linearize):
        """Guide line search with a grid. Verify the full envelope before saving."""
        total = NormalEquations(weights.size if linearize else 0)
        residual = weights * self.regularizer
        total.loss = float(np.sum(residual**2))
        if linearize:
            total.gradient[:] = (residual * self.regularizer).ravel()
            np.fill_diagonal(total.gram, self.regularizer.ravel() ** 2)
        center = self.base + self.grid @ weights[: self.base_rows] @ self.jac.T
        effect = (
            self.response * self.scale
            + weights[self.base_rows :].reshape(self.response.shape)
        ) @ self.jac.T
        spread = np.abs(effect[0]).sum(0) + self.domain * np.abs(effect[1]).sum(0)
        low, high = np.tile(self.limits, (WINDOW, 1)).T
        slack = np.minimum(center - low, high - center) - spread
        row, col = np.nonzero(slack < self.soft_limit)
        if len(row):
            jac = None
            if linearize:
                sign = np.where(
                    center[row, col] > (low[col] + high[col]) * 0.5, 1.0, -1.0
                )
                fixed = sign[:, None] * self.grid[row]
                # Triangle inequality encloses all bounded sensor values.
                feedback = np.sign(effect[:, :, col])
                feedback[1] *= self.domain
                coeff = np.hstack((fixed, feedback.reshape(-1, len(col)).T))
                jac = (coeff[:, :, None] * self.jac[col, None, :]).reshape(len(row), -1)
            total.add(self.soft_limit - slack[row, col], self.band, jac)
        return total

    def apply(self, weights):
        import torch

        change = weights / self.scale
        # Row 5 has the constant coefficient 0.24 in PulsePolicy.weights.
        self.actor.direction[5].copy_(
            torch.from_numpy(self.anchor[5] + change[0] / 0.24)
        )
        self.actor.direction[0].copy_(torch.from_numpy(self.anchor[0] + change[1]))
        if self.actor.transition:
            self.actor.direction[1:3].copy_(
                torch.from_numpy(self.anchor[1:3] + change[2:4])
            )
            self.actor.direction[6:8].copy_(
                torch.from_numpy(self.anchor[6:8] + change[4:6] * 4)
            )
        self.actor.finger_response.copy_(
            torch.from_numpy(
                self.response + change[self.base_rows :].reshape(self.response.shape)
            )
        )
        return self.actor.command_margin(self.model)["min_margin_rad"]


def _solve(adjust, features, evaluate, iterations, *, first_step=None, accept=None):
    """Damped Gauss-Newton with full native rollouts for step acceptance."""
    weights = np.zeros(adjust.shape)
    damping = 1.0
    joints = [
        4,
        5,
        5,
        1.5,
        1.3,
        1,
        1,
        0.7,
        0.6,
        0.6,
        1.35,
        1.1,
        0.9,
        0.8,
        0.6,
        0.55,
        0.55,
    ]
    diagonal = len(features) * 4000 * np.tile(joints, weights.size // 17)

    def objective(w, linearize):
        total = adjust.system(w, linearize)
        metrics = _accumulate(evaluate(w, linearize), features, total)
        if not np.isfinite(total.loss):
            raise ArithmeticError("Nonfinite release calibration loss")
        return total, metrics

    if first_step is not None:
        # A second guide collision changes the active set. Check a proposed
        # opening against full native rollouts before locally linearizing.
        baseline, initial_metrics = objective(weights, False)
        first = baseline.loss
        weights = np.asarray(first_step, dtype=float)
        if (
            weights.shape != adjust.shape
            or not np.isfinite(weights).all()
            or adjust.apply(weights) <= adjust.margin
        ):
            raise ArithmeticError("Invalid initial release adjustment")
        system, metrics = objective(weights, True)
        if system.loss >= first:
            raise ArithmeticError("Initial release adjustment did not lower the loss")
        if accept is not None and not accept(initial_metrics, metrics):
            raise ArithmeticError(
                "Initial release adjustment violated contact constraints"
            )
        yield {
            "updates": 1,
            "batch": len(features),
            "initial_loss": first / len(features),
            "loss": system.loss / len(features),
            "command_margin_rad": adjust.apply(weights),
            **metrics,
        }
        start = 2
    else:
        system, metrics = objective(weights, True)
        first = system.loss
        start = 1
    for i in range(start, iterations + 1):
        for _ in range(8):
            direction = np.linalg.solve(
                system.gram + np.diag(diagonal * damping), -system.gradient
            )
            direction *= min(1.0, 0.046 / max(1e-12, np.max(np.abs(direction))))
            # A contact transition can invalidate an otherwise useful
            # direction. For constrained fits, try a shorter native rollout
            # on that direction before changing the damping.
            scales = (1.0, 0.55, 0.28, 0.14, 0.065, 0.025) if accept else (1.0,)
            for scale in scales:
                update = scale * direction
                predicted = (
                    -2 * system.gradient @ update - update @ system.gram @ update
                )
                trial = weights + update.reshape(weights.shape)
                if predicted <= 0 or adjust.apply(trial) <= adjust.margin:
                    continue
                try:
                    result, proposed = objective(trial, False)
                except UnsupportedContact:
                    continue
                if result.loss >= system.loss or (
                    accept is not None and not accept(metrics, proposed)
                ):
                    continue
                ratio = (system.loss - result.loss) / predicted
                weights, metrics = trial, proposed
                damping = max(
                    0.00025, damping * max(0.32, 1.0 - (2 * ratio - 1.0) ** 3)
                )
                break
            else:
                damping *= 3.2
                continue
            break
        else:
            adjust.apply(weights)
            if i == 1:
                raise ArithmeticError("No accepted step in release calibration")
            return
        yield {
            "updates": i,
            "batch": len(features),
            "initial_loss": first / len(features),
            "loss": result.loss / len(features),
            "command_margin_rad": adjust.apply(weights),
            **metrics,
        }
        if i < iterations:
            system, metrics = objective(weights, True)


def fit(initial, source, output, workers, updates, stage="share"):
    import torch

    from embodiedforge.basketball.finger_fit import fit_sensor
    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.basketball.training import _snapshot

    if min(workers, updates) <= 0:
        raise ValueError("Use positive worker and update counts")
    torch.set_num_threads(1)
    model = build_scene(source, form="adaptive")
    actor = read_policy(model, initial)
    actor.requires_grad_(False)
    if "relaxed_lift" not in contract(model) or not actor.direction.any():
        raise ValueError("First train the release on a relaxed-lift court")
    if stage in UNLOADING and not actor.smooth:
        raise ValueError("Use the progressive rubber profile for unloading")
    if stage not in PROFILES:
        raise ValueError("Invalid G1 calibration stage")
    if (stage == "share") != (actor.finger_response is None):
        raise ValueError("Fit finger feedback once before the later stages")
    if actor.transition != (stage not in ("share", "transition")):
        raise ValueError("Enable the transition once before extending reach")
    if actor.residual is not None:
        raise ValueError("Use a pre-residual policy for release calibration")
    profiles = PROFILES[stage]
    stage_name = "finger-" + stage
    metadata = {
        "kind": "basketball-apg",
        "algorithm": "apg",
        "optimizer": "damped Gauss-Newton",
        "gradient": "implicit contact tangent and symplectic free flight",
        "launch_physics": "mujoco",
        "contract": contract(model),
        "initial_sha256": actor.source_sha256,
        "profiles": profiles,
        "stage": stage_name,
        "trial_seed": SEEDS[stage],
        "requested_updates": updates,
        "workers": workers,
        "versions": {p: version(p) for p in ("mujoco", "numpy", "casadi", "torch")},
    }
    output.mkdir(parents=True, exist_ok=False)
    identity = run_identity("basketball", "train", "g1-basketball")
    with managed_run(output, identity, metadata=metadata) as info:
        _snapshot(output, info, checkpoint(actor, model), stage="initial", updates=0)
        if stage == "share":
            info["sensor"] = fit_sensor(actor, source, workers)
            print(json.dumps(info["sensor"]), flush=True)
        elif stage == "transition":
            actor.enable_transition()
        batches = [
            _batch(actor, source, profile, i, stage)
            for i, profile in enumerate(profiles)
        ]
        features = np.vstack([x.features for x in batches])
        adjust = Adjustment(actor, model, len(features), stage)
        log = output / "metrics.jsonl"
        with (
            _worlds_map(
                source, profiles, batches, actor.pulses.numpy(), workers
            ) as evaluate,
            log.open("x") as f,
        ):
            for row in _solve(adjust, features, evaluate, updates):
                row["stage"] = stage_name
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(json.dumps(row, allow_nan=False), flush=True)
                data = checkpoint(actor, model)
                write_json(output / "checkpoint.json", data)
                _snapshot(output, info, data, stage=stage_name, updates=row["updates"])
                info.update(
                    progress=row,
                    checkpoint="checkpoint.json",
                    checkpoint_sha256=file_sha256(output / "checkpoint.json"),
                    horizon_steps=WINDOW + FOLLOW,
                )
                write_json(output / "run.json", info)
        info["metrics_sha256"] = file_sha256(log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", required=True, type=Path)
    parser.add_argument("--g1", required=True, type=Path, dest="source")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, default=14)
    parser.add_argument("--stage", choices=tuple(PROFILES), default="share")
    fit(**vars(parser.parse_args()))
