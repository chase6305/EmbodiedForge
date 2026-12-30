"""Differentiate the G1 pickup and release together on one native trace.

The support controller already knows its constant term at reset. A cubic
spline changes only its final arm targets. At pose 212 the original teacher
reads the revised, rounded encoder history. A second part of the spline
continues across the first queued throw command at tick 220.
"""

from copy import deepcopy
from dataclasses import dataclass

import g1_distal_stress as stress
import g1_distal_trials as regular
import mujoco as mj
import numpy as np
import torch
from fit_g1_distal_policy import TRAIN
from g1_ball_trials import delayed_lift, deployed_lift, unpack
from g1_contact_trials import trial_model
from g1_release_guide import means_jacobian
from g1_rise_cases import Trial, centered
from g1_rise_design import START, STEPS
from g1_rise_handoff import Readout, readouts
from g1_substep_release import WINDOW
from mujoco import rollout
from scipy.interpolate import BSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive import HANDOFF_LIMIT_RAD, HANDOFF_STEPS
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.adjoint import LaunchAdjoint, Trace
from embodiedforge.basketball.arm_clearance import ArmClearance
from embodiedforge.basketball.contact_tangent import ContactTangent, FrictionSeries
from embodiedforge.basketball.finger_loads import LIFT
from embodiedforge.basketball.scene import DT

BEGIN = LIFT.stop
END = grip.START + HANDOFF_STEPS
ARM = slice(15, 29)
# Frozen before the fit. Include near and long shots, the first 16 anchors,
# then the high drive, low support, peak load and tight rim cases found by
# screening *training* profiles 216..279 and stress profiles 1024..1087.
CASES = (
    ("center", 0, (0, 1, 2)),
    ("center", 8, (0,)),
    ("regular", 33, (0, 4)),
    ("stress", 751, (2, 23)),
    ("regular", 6, (0, 13)),
    ("regular", 31, (1, 14)),
    ("regular", 93, (2, 15)),
    ("stress", 612, (4, 27)),
    ("regular", 241, (2,)),
    ("regular", 251, (12,)),
    ("regular", 250, (22,)),
    ("regular", 229, (13, 11)),
    ("regular", 268, (15,)),
    ("regular", 258, (5,)),
    ("regular", 266, (11, 0)),
    ("regular", 226, (16, 22)),
    ("regular", 275, (14,)),
    ("regular", 254, (10, 2, 27)),
    ("regular", 274, (21, 9)),
    ("stress", 1045, (12, 16)),
    ("stress", 1067, (1, 24)),
    ("stress", 1071, (2,)),
    ("stress", 1063, (1,)),
    ("stress", 1083, (2,)),
    ("stress", 1051, (1,)),
    ("stress", 1057, (14,)),
    ("stress", 1075, (0,)),
    ("stress", 1033, (19,)),
    ("stress", 1064, (1,)),
    ("stress", 1032, (14,)),
    ("regular", 235, (11,)),
    ("regular", 218, (16,)),
    ("regular", 246, (15,)),
    ("regular", 242, (6,)),
    ("regular", 220, (22,)),
    ("stress", 1029, (26,)),
    ("stress", 1069, (26,)),
    ("stress", 1072, (12,)),
    ("stress", 1046, (23,)),
    ("stress", 1061, (8,)),
    ("stress", 1049, (1,)),
    ("stress", 1056, (26, 23)),
    ("stress", 1086, (22,)),
    ("stress", 1077, (21,)),
    ("stress", 1036, (2,)),
    ("stress", 1081, (10,)),
    ("stress", 1028, (23,)),
)


def training_reset(kind, index):
    """Draw the whole batch before choosing noise slots."""
    if type(index) is not int or index < 0:
        raise ValueError("Invalid handoff profile")
    if kind == "center":
        return centered(index)
    if kind == "stress" and index // stress.PROFILES in stress.TRAINING:
        rows, sigma, seed = stress.reset(index)
    elif kind == "regular" and index // regular.PER_SHARD in TRAIN:
        rows, sigma, seed = regular.reset(regular.FIRST + index)
    else:
        raise ValueError("Expected a handoff training profile")
    return Trial(
        rows["offset"],
        rows["lag"].astype(int),
        rows["target"],
        sigma,
        seed,
        rows["dynamic"][0],
        rows["shift"][0],
    )


def design():
    """Short basis near the seam and a longer, smooth return to the actor."""
    ticks = np.arange(START, START + STEPS + WINDOW)
    knots = (
        [BEGIN] * 4
        + [
            172,
            178,
            184,
            189,
            194,
            199,
            204,
            209,
            213,
            216,
            219,
            221,
            224,
            228,
            233,
            239,
            246,
            254,
            263,
            271,
        ]
        + [END] * 4
    )
    shape = np.zeros((len(ticks), len(knots) - 6))
    active = (ticks >= BEGIN) & (ticks <= END)
    shape[active] = BSpline(knots, np.eye(len(knots) - 4), 3)(ticks[active])[:, 1:-1]

    def ramp(x):
        t = x.clip(0, 1)
        return t * t * (3 - 2 * t)

    shape *= ramp(np.minimum((ticks - BEGIN) / 7, (END - ticks) / 8))[:, None]
    # A smooth additive pulse alone cannot cancel a step in the old target.
    offset = grip.START - 0.5 - ticks
    seam = 0.5 * np.sign(offset) * ramp((4.5 - abs(offset)) / 4)
    shape = np.column_stack((shape, 1.65 * seam))
    basis = np.zeros((len(ticks), 29, shape.shape[-1] * 14))
    basis[:, ARM] = np.einsum("ij,kl->ikjl", shape, np.eye(14)).reshape(
        len(ticks), 14, -1
    )
    return basis


def validate(wave):
    if (
        wave.shape != (STEPS + WINDOW, 29)
        or wave.dtype != np.float64
        or not np.isfinite(wave).all()
        or np.any(wave[:, : ARM.start])
        or np.any(wave[: BEGIN - START + 1])
        or np.any(wave[END - START :])
        or np.max(abs(wave)) > HANDOFF_LIMIT_RAD
    ):
        raise ValueError("Invalid handoff targets or pickup timing")


@torch.no_grad()
def fold(actor, wave, *, rebalance=False):
    """Use the existing constant support channel and a fixed launch residual."""
    validate(wave)
    if (
        (actor.handoff_wave is not None) != rebalance
        or actor.support_window != grip.PREPARED_SUPPORT
        or not actor.calibrated_rubber
        or actor.entry_wave is None
    ):
        raise ValueError(
            "Expected the original calibrated release with prepared support"
        )
    release = wave[STEPS : STEPS + HANDOFF_STEPS, ARM]
    if rebalance:
        release = actor.handoff_wave.detach().cpu().numpy() + release
    actor.install_handoff_wave(release)
    weights = actor.support_feedback.waves
    weights[0, -STEPS:, ARM.start - 12 :] += weights.new_tensor(wave[:STEPS, ARM])


@dataclass(frozen=True)
class Pickup:
    initial: np.ndarray
    prefix: np.ndarray
    targets: np.ndarray
    readout: Readout
    encoders: np.ndarray
    state: np.ndarray


def pickup(source, actor, trial, slots, factor=1):
    """Reconstruct from reset, including the initial velocity and solver history."""
    if (
        factor not in (1, 2, 4)
        or not len(slots)
        or len(set(slots)) != len(slots)
        or any(type(i) is not int or not 0 <= i < len(trial.delay) for i in slots)
    ):
        raise ValueError("Invalid handoff slots or integration clock")
    ids = list(slots)
    model = trial_model(source, unpack(trial.dynamics), trial.shift)
    initial, base = _initial(model, trial.positions)
    model.opt.timestep = DT / factor
    sensors, states = deployed_lift(
        model,
        initial,
        base,
        trial.delay,
        actor,
        sigma=trial.sigma,
        seed=deepcopy(trial.seed),
        substeps=factor,
    )
    history = sensors[ids]
    lift = np.stack([actor.early_action(a[: grip.EARLY_WIDTH]) for a in history])
    support = np.stack(
        [actor.support_action(a[: actor.support_window.width]) for a in history]
    )
    lag = trial.delay[ids]
    wrist = None
    if getattr(actor, "wrist_feedback", None) is not None:
        wrist = np.stack([actor.wrist_action(a[: grip.WRIST.width]) for a in history])[
            :, :, 12:
        ]
    targets = delayed_lift(
        base, lag, lift[:, :, 12:], support=support[:, :, 12:], wrist=wrist
    )
    path = rollout.rollout(
        model, mj.MjData(model), initial[ids], targets.repeat(factor, axis=1)
    )[0]
    np.testing.assert_array_equal(
        path[np.arange(len(ids)), factor * (grip.START + lag) - 1], states[ids]
    )
    decisions = readouts(actor, trial, ids, path, history, factor)
    samples = []
    for j, i in enumerate(ids):
        start = START + trial.delay[i]
        samples.append(
            Pickup(
                initial[i, 1:].copy(),
                targets[j, :start].copy(),
                targets[j, start : start + STEPS].copy(),
                decisions[j],
                history[j].copy(),
                states[i, 1:].copy(),
            )
        )
    return model, samples


def segment(trace, start, stop=None):
    end = len(trace.steps) if stop is None else stop
    return Trace(
        trace.states[start : end + 1], trace.steps[start:end], trace.contacts[start:end]
    )


@dataclass(frozen=True)
class Motion:
    states: np.ndarray
    commands: np.ndarray
    dstate: np.ndarray
    dcommand: np.ndarray
    contact: FrictionSeries
    tangent: FrictionSeries
    encoders: np.ndarray
    signature: np.ndarray


class World:
    def __init__(self, source, teacher, trial, slots, programs, guide, *, factor=1):
        model, self.cases = pickup(source, teacher, trial, slots, factor)
        self.sim = LaunchAdjoint(model)
        self.pad = ContactTangent(
            self.sim, compact=True, programs=programs, sliding=True, friction=True
        )
        self.arm = ArmClearance(model)
        self.factor = factor
        self.radius_mm = trial.shift[0]
        self.guide = guide

    def _trace(self, case, targets):
        controls = np.concatenate([case.prefix, targets]).repeat(self.factor, axis=0)
        return segment(
            self.sim.forward(case.initial, controls), len(case.prefix) * self.factor
        )

    def motion(self, case, wave, basis, *, proposal=False):
        """Use a continuous launch Jacobian only for finite update proposals."""
        f = self.factor
        count = STEPS * f
        first = (BEGIN - START) * f
        lift = case.targets + wave[:STEPS]
        early = self._trace(case, lift)
        encoders, command = case.readout.commands(early.states, f, horizon=WINDOW)
        if not wave[:STEPS].any():
            np.testing.assert_array_equal(encoders, case.encoders)
            np.testing.assert_array_equal(early.states[-1], case.state)
        release = command + wave[STEPS:]
        controls = np.concatenate([lift, release])
        path = self._trace(case, controls)
        np.testing.assert_array_equal(early.states, path.states[: count + 1])
        trace = segment(path, first)
        contact = self.pad.measure(trace)
        du = basis.repeat(f, axis=0)
        if du.shape[-1]:
            dx1, c1 = self.pad.push(segment(path, first, count), du[first:count])
            if proposal:
                states = np.pad(dx1, ((first, 0), (0, 0), (0, 0)))
                avg = means_jacobian(states, len(case.readout.prefix), f)
                jac = self.guide.jacobian(case.readout.target, encoders, command, f)
                du[count:] += (jac @ avg).repeat(f, axis=0)
            dx2, c2 = self.pad.push(segment(path, count), du[count:], initial=dx1[-1])
            dx = np.concatenate((dx1[:-1], dx2))
            dc = FrictionSeries(
                *(
                    np.concatenate((getattr(c1, k), getattr(c2, k)))
                    for k in vars(contact)
                )
            )
        else:
            dx = np.empty((*trace.states.shape, 0))
            dc = FrictionSeries(
                *(np.empty((*v.shape, 0)) for v in vars(contact).values())
            )
        codes = np.rint(encoders / grip.RESOLUTION_RAD).astype(np.int64)
        signature = np.concatenate([path.contacts.astype(object), codes])
        return Motion(
            trace.states,
            controls.repeat(f, axis=0)[first:],
            dx,
            du[first:],
            contact,
            dc,
            encoders,
            signature,
        )
