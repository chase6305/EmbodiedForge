"""Training inputs and spline for the fixed G1 rubber hand.

Only the wrist decision changes. The sensor closes at pose 52 and the
changes run on motor ticks 60 through 139. Replay the just-measured pose
132 history for the lift. Check 25 more motor ticks to detect a loss of
support after the intervention.
"""

from dataclasses import dataclass
from pathlib import Path

import g1_hold_replay as replay
import g1_palm_geometry as geometry
import g1_shell_loss as casing
import numpy as np
import torch
from g1_arm_handoff import segment
from g1_ball_trials import unpack
from g1_contact_trials import trial_model
from g1_rise_cases import centered
from scipy.interpolate import BSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.arm_clearance import ArmClearance
from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import read_policy
from embodiedforge.runtime.hashing import file_sha256

BEGIN = grip.PREPARED_SUPPORT.start
SPAN = grip.WRIST.stop - BEGIN
FOLLOW = 25
WRIST = slice(grip.WRIST.start - BEGIN, SPAN)
ARMS = slice(15, 29)
SAMPLE = np.arange(70 - BEGIN, 125 - BEGIN, 5)
SLIDING = slice(66 - BEGIN, 136 - BEGIN)
# Preserve addition order across worker counts.
PROFILES = (0, 7, 8, 2, 4, 6, 1, 3, 5, 9, 10, 11, 12, 13, 14)


def design():
    """Cubic spline with zero value at both ends, in motor time."""
    t = np.arange(grip.WRIST.steps)
    knots = (
        [0.0] * 4
        + [
            3,
            5,
            7,
            9,
            11,
            13,
            16,
            19,
            23,
            27,
            31,
            35,
            40,
            45,
            49,
            53,
            57,
            61,
            65,
            68,
            72,
            75,
        ]
        + [79] * 4
    )
    raw = BSpline(knots, np.eye(len(knots) - 4), 3)(t)[:, 1:-1]
    ramp = np.minimum(t / 3, (79 - t) / 5).clip(0.0, 1.0)
    raw *= (ramp * ramp * (3 - 2 * ramp))[:, None]
    z = np.zeros((SPAN + FOLLOW, 29, 14 * raw.shape[1]))
    z[WRIST, ARMS] = np.einsum("tk,ij->tikj", raw, np.eye(14)).reshape(len(t), 14, -1)
    return z


def lift_cue(values):
    """Check a fixed, optional continuation for the next lift decision."""
    values = np.asarray(values)
    if (
        values.shape != (FOLLOW, 14)
        or not np.isfinite(values).all()
        or np.max(abs(values)) > 0.05
    ):
        raise ValueError("Expected 25 bounded lift commands on both arms")
    return values.astype(np.float64, copy=True)


@dataclass(frozen=True)
class Teacher:
    bundle: Path
    actor: Deployment
    model: object
    lift: np.ndarray
    programs: ContactPrograms
    palms: tuple
    housings: tuple

    @classmethod
    def open(cls, initial, lift=None, *, g1=None):
        initial = Path(initial)
        bundle = initial / "deploy"
        actor = Deployment(bundle)
        if (
            file_sha256(initial / "train/checkpoint.json")
            != actor.manifest["checkpoint_sha256"]
        ):
            raise ValueError("Different pickup weights and recording")
        model = (
            read_policy(actor.model(), initial / "train").eval().requires_grad_(False)
        )
        if (
            model.hold_feedback is None
            or model.hold_feedback.corner is None
            or model.cadence_feedback is not None
        ):
            raise ValueError("Expected a continuous hold teacher with the native clock")
        cue = lift_cue(np.zeros((FOLLOW, 14)) if lift is None else lift)
        return cls(
            bundle,
            actor,
            model,
            cue,
            ContactPrograms(),
            geometry.surfaces(g1),
            casing.visible(g1),
        )

    def strength(self, q):
        # All 15 centred training resets have comfortable initial fingertip
        # pressure. More disturbed pickups require a separate gain calibration.
        net = self.model
        offsets = torch.from_numpy(q[None]) - net.center[:, : grip.WRIST.width]
        gap, floor, _, _, _ = net.hold_feedback.components(net, offsets)
        if not torch.isfinite(floor).all() or floor.item() < 1.06:
            raise ValueError("Unexpected weak teacher pickup")
        return float(np.clip((gap.item() - 1.48) / 1.37, 0, 1))


class Pickup:
    """One deterministic reset, including its queued motor commands."""

    def __init__(self, teacher, profile):
        if type(profile) is not int or profile not in PROFILES:
            raise ValueError("Unknown training pickup")
        self.teacher = teacher
        self.profile = profile
        trial = centered(profile)
        slot = profile % 3
        source = teacher.bundle / "court.xml"
        ref = replay.simulate(source, teacher.actor, trial)
        q = ref.launch["angles"][slot].copy()
        # No encoder noise on the centred resets. Motor delay and ball
        # parameters still vary. Keep the whole trial for sensor reads.
        if trial.sigma != 0:
            raise ValueError("Expected centred noiseless profiles")
        lag = int(trial.delay[slot])
        model = trial_model(source, unpack(trial.dynamics), trial.shift)
        state, base = _initial(model, trial.positions[slot : slot + 1])
        self.initial = state[0, 1:]
        self.sim = LaunchAdjoint(model)
        self.pad = ContactTangent(
            self.sim,
            compact=True,
            sliding=True,
            friction=True,
            programs=teacher.programs,
        )
        self.arm = ArmClearance(model)
        self.prefix = base[np.maximum(0, np.arange(BEGIN + lag) - lag)]
        self.q = q[: grip.WRIST.width]
        self.gain = teacher.strength(self.q)
        support = teacher.actor.support_action(q[: grip.PREPARED_SUPPORT.width])
        self.base = (
            base[BEGIN : BEGIN + SPAN + FOLLOW].copy() + support[: SPAN + FOLLOW]
        )
        wrist = teacher.actor.wrist_action(self.q)
        self.base[WRIST, ARMS] += wrist[:, ARMS]
        self.original, self.origq, _ = self.rollout(0.0)
        self.x0 = self.original.states
        self.orig = self.pad.measure(self.original)
        self.nominal = geometry.observe(
            teacher.palms, model, self.x0[SAMPLE], np.empty((len(SAMPLE), 84, 0))
        )[0]

    def rollout(self, wave):
        """Re-read the lift after each change in the wrist trajectory."""
        command = self.base + self.gain * wave
        seq = np.vstack((self.prefix, command))
        pickup = self.sim.forward(self.initial, seq[:-FOLLOW])
        q = grip.means(
            pickup.states[grip.FIRST : grip.EARLY_READOUT + 1, 21:36],
            windows=grip.EARLY_WINDOWS,
        )
        np.testing.assert_array_equal(q[: grip.WRIST.width], self.q)
        lift = self.teacher.actor.early_action(q)[:FOLLOW].copy()
        lift[:, ARMS] = (lift[:, ARMS] + self.teacher.lift).astype("f4")
        seq[-FOLLOW:] = self.base[SPAN:] + lift
        trace = segment(self.sim.forward(self.initial, seq), len(self.prefix))
        return trace, q, seq[len(self.prefix) :]
