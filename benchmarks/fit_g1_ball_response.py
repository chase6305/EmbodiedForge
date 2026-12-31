"""Fit encoder-conditioned upper-body pulses for variable basketball sizes.

Each linearization uses the current perturbed lift and the measured matched
launch from the same reset on a nominal ball. Contact derivatives propagate
from MuJoCo to the pulse amplitudes. All step acceptance tests execute the
actual rollout. The separate inverse fit then uses measured crossings.
"""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
from fit_g1_contact import _solve, _worlds_map
from g1_contact_loss import (
    FOLLOW,
    WINDOW,
    LaunchBatch,
    MatchedLift,
    NormalEquations,
    pulse_derivative,
)
from g1_contact_trials import NOMINAL, spec, trial_model
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.motion import CUP_END, contract
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PROFILES = (
    NOMINAL,
    (0.63, 0.75, 0.97, 1.03, 1.01, 0.975, 0.0),
    (0.58, 0.75, 1.03, 0.97, 0.99, 1.025, 0.0),
    (0.58, 1.1, 0.97, 1.03, 1.01, 1.025, 0.02),
    (0.63, 1.1, 1.03, 0.97, 1.01, 0.975, 0.02),
    (0.63, 0.75, 1.03, 0.97, 1.01, 0.975, 0.02),
    (0.58, 0.75, 0.97, 0.97, 0.99, 1.025, 0.02),
    (0.63, 1.1, 0.97, 1.03, 1.01, 1.025, 0.0),
    (0.63, 0.75, 0.97, 0.97, 1.01, 0.975, 0.02),
    (0.58, 0.75, 1.03, 0.97, 1.01, 0.975, 0.0),
    (0.63, 0.75, 0.97, 1.03, 0.99, 1.025, 0.02),
    (0.63, 0.75, 1.03, 1.03, 0.99, 0.975, 0.0),
)
# The last step revisits heavy low-friction lifts at the shortest and longest
# ranges. Every pose and parameter still has a nominal matching trial.
UPDATES = (9, 11, 13, 14)


def scenarios(stage):
    for index, profile in enumerate(PROFILES[:8] if stage == 0 else PROFILES):
        radius = (
            0.49 if index % 4 else 0.36,
            0.96 if index % 4 else 0.66,
            1.25 if index % 4 != 3 else 1.08,
            1.485 if index % 4 != 3 else 1.19,
        )[stage]
        for sign in (-1, 1):
            speed = 0.052 * (-1) ** index if stage == 3 else 0.0
            damping = 0.033 * (-1) ** (index // 2) if stage == 3 else 0.0
            yield profile, (sign * radius, speed, damping, 0.0, 0.0)


def resets(stage, index):
    rng = np.random.default_rng([298471, index, stage])
    # distance, lateral target, delay, three-dimensional initial offset (mm)
    samples = [
        (2.0, 0, 0, 0, 0, 0),
        (2.6, 0, 0, 0, 0, 0),
        (3.2, 0, 0, 0, 0, 0),
        (2.005, 0.047, 0, 3, -2, 2),
        (2.6, -0.061, 10, 3, -2, -2),
        (3.2, 0.075, 10, -3, -2, -2),
        (3.2, -0.075, 0, 3, -2, 2),
        (3.2, 0.075, 0, 3, -2, 2),
        (3.2, -0.075, 10, 3, -2, -2),
        (2.0, -0.047, 7, -3, 2, 2),
        (2.6, 0.061, 10, -3, -2, -2),
        (3.2, 0.075, 10, -3, 2, 2),
        (3.2, -0.075, 7, 3, 2, 2),
        (2.06, 0.045, 10, -3, 2, -2),
        (2.57, -0.061, 4, -3, 2, 2),
        (3.19, 0.075, 10, 3, -2, -2),
    ]
    if stage >= 2:
        samples.extend(
            [
                (2.0, -0.047, 10, 3, -2, -2),
                (2.60, -0.061, 10, 3, -2, 2),
                (2.2, 0.049, 10, -3, 2, -2),
                (3.2, -0.075, 10, 3, -2, -2),
                (2.0, -0.047, 10, -3, -2, -2),
                (3.2, 0.075, 10, -3, -2, -2),
                (2.0, 0.047, 10, -3, -2, -2),
                (3.2, -0.075, 10, -3, -2, -2),
            ]
        )
    data = np.array(samples)
    targets, lag, offsets = data[:, :2], data[:, 2].astype(int), data[:, 3:] * 0.001
    offsets[1] = rng.uniform(-1, 1, 3) * [0.003, 0.002, 0.002]
    lag[1] = rng.integers(0, 11)
    if index % 4 in (2, 3):
        targets[13:16] = rng.uniform([2.0, -0.053], [3.2, 0.062], (3, 2))
        lag[13:16] = rng.integers(0, 11, 3)
        offsets[13:16] = rng.uniform(-1, 1, (3, 3)) * [0.003, 0.002, 0.002]
    return targets, lag, offsets


def _observe(model, initial, controls, targets, lag, seed):
    import torch

    path = rollout.rollout(model, mj.MjData(model), initial, controls)[0]
    state = path[np.arange(len(lag)), grip.START + lag - 1]
    angles = grip.measure(path[:, :, 8:37], first_step=1, sigma=0.00015, seed=seed)
    return state, torch.from_numpy(np.column_stack((targets, angles)))


def _launch(model, state, ctrl):
    import torch

    from embodiedforge.basketball.launch import crossing, release_state

    path = rollout.rollout(model, mj.MjData(model), state, ctrl)[0]
    trace = np.concatenate((state[:, None, 1:], path[:, :, 1:]), axis=1)
    return trace, crossing(release_state(torch.from_numpy(trace)))[0]


def _batch(source, baseline, actor, profile, change, index, stage, *, balance=False):

    from embodiedforge.basketball.adaptive_fit import _initial

    domain = spec(profile)
    model = trial_model(source, domain, change)
    twin = build_scene(source, form="adaptive", **domain)
    targets, lag, offsets = resets(stage, index)
    initial, base = _initial(twin, offsets)
    controls = base[np.maximum(0, np.arange(grip.START + 10) - lag[:, None])]
    seed = 783239 + index * 13 + stage
    if actor.lift_feedback is None:
        states, obs = _observe(model, initial, controls, targets, lag, seed)
    else:
        import torch
        from g1_ball_trials import actor_lift

        angles, states = actor_lift(
            model, initial, base, lag, actor, sigma=0.00015, seed=seed
        )
        obs = torch.from_numpy(np.column_stack((targets, angles)))
    ref, nom = _observe(twin, initial, controls, targets, lag, seed)
    # One inverse correction of the nominal aim. Preserve the independent
    # stance part of each policy while evaluating the same corrected aim.
    command = baseline(nom)
    aim = baseline.corrected_aim(nom)
    _, actual = _launch(twin, ref, command.numpy())
    goal = baseline.applied_aim(aim + 0.83 * (nom[:, :2] - actual))
    fixed = baseline.commands_for_aim(nom, goal)
    tail = np.tile(base[CUP_END : CUP_END + FOLLOW], (len(lag), 1, 1))
    trace, xy = _launch(twin, ref, np.concatenate((fixed.numpy(), tail), axis=1))
    shifted = actor.commands_for_aim(obs, goal)
    angles = obs[:, 2:]
    offsets = angles - actor.center
    response = actor.ball_response
    _, mm, shift = response.observe(offsets)
    drive = actor.drive_signal(angles - shift)
    features = response.features(*actor.aim_coordinates(goal), drive, offsets, mm)
    return LaunchBatch(
        states[:, 1:],
        np.concatenate((shifted.numpy(), tail), axis=1),
        xy.numpy(),
        features.numpy(),
        "taper",
        MatchedLift(change, trace, balance),
    )


class ResponseAdjustment:
    """Bound the worst command over all sensor values and clipped aims."""

    margin = 0.0055

    def __init__(self, baseline, actor, model, count):
        self.actor = actor
        self.start = actor.ball_response.arm.detach().numpy().copy()
        self.shape = self.start.shape
        modes = [
            1,
            1.2,
            1.25,
            1.4,
            1.3,
            1.34,
            1.2,
            1.1,
            1.3,
            1.3,
            1.2,
            1.28,
            1.21,
            1.08,
        ]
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
            0.7,
        ]
        self.regularizer = (
            np.outer(modes, np.tile(joints, baseline.pulses.shape[1]))
            * np.sqrt(count)
            / 0.032
        )
        self.regularizer[:, 11::17] *= 8
        self.regularizer[:, 14::17] *= 12
        self.jac = pulse_derivative(baseline.pulses.numpy())[:WINDOW, 12:].reshape(
            -1, self.shape[1]
        )
        lo, hi = baseline.command_bounds()
        limits = model.jnt_range[13:30]
        self.slack = np.minimum(
            lo.numpy()[:, 12:] - limits[:, 0], limits[:, 1] - hi.numpy()[:, 12:]
        ).ravel()
        self.bounds = np.array(
            actor.ball_response.envelopes(-actor.range_min, actor.lateral_limit)
        )

    def apply(self, weights):
        values = self.start + weights
        np.copyto(self.actor.ball_response.arm.detach().numpy(), values)
        return float(np.min(self.slack - self.bounds @ abs(values @ self.jac.T)))

    def system(self, weights, linearize):
        system = NormalEquations(weights.size if linearize else 0)
        penalty = weights * self.regularizer
        system.loss = float(np.sum(penalty**2))
        if linearize:
            system.gradient[:] = (penalty * self.regularizer).ravel()
            np.fill_diagonal(system.gram, self.regularizer.ravel() ** 2)
        change = (weights + self.start) @ self.jac.T
        margin = self.slack - self.bounds @ abs(change)
        group, near = np.nonzero(margin < 0.014)
        if len(near):
            jac = None
            if linearize:
                sign = np.sign(change[:, near]).T * self.bounds[group]
                jac = (sign[:, :, None] * self.jac[near, None, :]).reshape(
                    len(near), -1
                )
            system.add(0.014 - margin[group, near], 0.000091, jac)
        return system


def load_actor(source, initial, readout, *, reserve_mm=0.0):
    from g1_ball_readout import install, install_lift

    from embodiedforge.basketball.hand_geometry import has_middle_capsule
    from embodiedforge.basketball.policy import read_policy

    model = build_scene(source, form="adaptive")
    baseline = read_policy(model, initial).requires_grad_(False)
    if baseline.ball_response is not None or not baseline.calibrated_rubber:
        raise ValueError("Start from a calibrated progressive rubber checkpoint")
    info = json.loads((readout / "run.json").read_bytes())
    if has_middle_capsule(model):
        # The transferred initializer has a valid court and checkpoint, but
        # its release has not yet been fitted to the newly measured lifts.
        calibration = json.loads((initial / "run.json").read_bytes())
        if (
            calibration.get("kind") != "g1-nominal-inverse"
            or not calibration.get("capsule_sha256")
            or not calibration.get("transfer_run_sha256")
            or calibration.get("checkpoint_sha256") != baseline.source_sha256
            or any(
                calibration.get(k) != info.get(k)
                for k in ("court_sha256", "pairs_sha256", "lift_sha256")
            )
        ):
            raise ValueError("Refit the capsule release on the same measured lifts")
    if reserve_mm:
        from extend_g1_aim import rebase

        # Fitted pressure pulses use encoder signals independent of aim.
        # Rebase the nominal polynomial and inverse together so existing
        # non-clipped commands retain the same physical interpretation.
        baseline = rebase(baseline, reserve_mm)
    actor = deepcopy(baseline)
    data = readout / "readout.npz"
    if (
        info["court_sha256"] != file_sha256(source)
        or file_sha256(data) != info["readout_sha256"]
    ):
        raise ValueError("Mismatched court or size readout")
    with np.load(data, allow_pickle=False) as weights:
        install(actor, weights)
    if "lift_sha256" in info:
        install_lift(actor, readout, info["lift_sha256"])
    actor.requires_grad_(False)
    return model, baseline, actor, info


def fit(source, initial, readout, output, workers, updates=UPDATES, balance=False):
    import torch

    torch.set_num_threads(1)
    if workers < 1 or len(updates) != 4 or min(updates) < 1:
        raise ValueError(
            "Pass four positive iteration counts and a positive worker count"
        )
    model, base, actor, info = load_actor(source, initial, readout)
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    for stage, steps in enumerate(updates):
        settings = list(scenarios(stage))
        profiles = [p for p, _ in settings]
        batches = [
            _batch(source, base, actor, p, shift, i, stage, balance=balance)
            for i, (p, shift) in enumerate(settings)
        ]
        features = np.vstack([x.features for x in batches])
        adjust = ResponseAdjustment(base, actor, model, len(features))
        history = []
        with _worlds_map(
            source, profiles, batches, actor.pulses.numpy(), workers
        ) as evaluate:
            for step in _solve(adjust, features, evaluate, steps):
                history.append(step)
                print(stage, json.dumps(step), flush=True)
        margin = actor.command_margin(model)
        if not history or margin["min_margin_rad"] <= adjust.margin:
            raise ArithmeticError("Inadequate margin on the fitted arm commands")
        path = output / f"arm-{stage}.npy"
        np.save(path, actor.ball_response.arm.detach().numpy())
        reports.append(dict(sha256=file_sha256(path), margin=margin, history=history))
    write_json(
        output / "run.json",
        dict(
            stages=reports,
            balance=balance,
            initial_sha256=base.source_sha256,
            contract=contract(model),
            pairs_sha256=info["pairs_sha256"],
            readout_sha256=info["readout_sha256"],
            lift_sha256=info.get("lift_sha256"),
            court_sha256=info["court_sha256"],
            updates=updates,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "initial", "readout", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--balance",
        action="store_true",
        help="Keep the nominal two-finger pressure targets during the paired fit",
    )
    parser.add_argument("--updates", type=int, nargs=4, default=UPDATES)
    fit(**vars(parser.parse_args()))
