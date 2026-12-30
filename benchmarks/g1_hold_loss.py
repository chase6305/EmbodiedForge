"""First continuous hold fit on the native 2 ms court.

The 14 arm channels share a spline in motor time, starting only after the
support and wrist readouts. Each trial has its own delay, dynamics and
encoder noise. Freeze the teacher's launch during this pass so the optimizer
cannot hide an opening between finger and ball by changing the release.
"""

from dataclasses import dataclass

import g1_arm_handoff as arm
import g1_hold_history as history
import numpy as np
from g1_arm_handoff_loss import aggregate
from g1_contact_loss import NormalEquations, contact_results
from g1_rise_loss import drive_demand
from g1_substep_release import WINDOW

from embodiedforge.basketball.contact_tangent import FrictionSeries
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import SPEED

# These are training profiles only. Keep the order fixed when reducing J.T @ J.
CASES = (
    *arm.CASES[:6],
    ("regular", 613, (16, 12)),
    ("regular", 517, (0,)),
    ("regular", 569, (11,)),
    ("regular", 549, (3,)),
    ("regular", 591, (17,)),
    ("regular", 606, (0, 12, 17)),
    ("regular", 631, (0,)),
    ("regular", 638, (14,)),
    ("regular", 630, (7,)),
    ("regular", 534, (16,)),
    ("regular", 592, (20,)),
    ("stress", 1357, (7,)),
    ("stress", 1403, (18, 9)),
    ("stress", 1359, (14,)),
    ("stress", 1387, (4,)),
    ("stress", 1379, (19, 12)),
    ("stress", 1311, (6, 13)),
    ("stress", 1375, (19,)),
    ("stress", 1281, (7,)),
    ("stress", 1360, (20,)),
)
END = 242
FIRST = history.BEGIN - arm.START
INTERVAL = slice(FIRST, END - arm.START)
LAUNCH = history.RELEASE - history.BEGIN
RIGHT = 1
PAIR = slice(0, 2)
EARLY = history.SPAN
LATE = slice(history.STOP - history.BEGIN, 229 - history.BEGIN)


def design():
    """Lift the history's cubic splines onto all motor channels."""
    values = history.design()
    width = values.shape[1] * 14
    basis = np.zeros((arm.STEPS + WINDOW, 29, width))
    basis[FIRST : arm.STEPS, arm.ARM] = np.einsum(
        "tk,ij->tikj", values, np.eye(14)
    ).reshape(len(values), 14, width)
    return basis


def _safety(loss, world, state, dx, u, du, contact, dc):
    demand, de = drive_demand(world.sim.model, state, dx, u, du)
    for cap, scale in ((0.912, 0.002), (0.946, 0.00035), (0.959, 0.000083)):
        loss.cap(demand, cap, scale, de)
    speed = state[:, 49:78] / SPEED
    loss.cap(speed, 0.94, 0.00022, dx[:, 49:78] / SPEED[:, None])
    gap, dg = world.arm(state, dx)
    for minimum, scale in ((0.00175, 8e-6), (0.00118, 2e-6)):
        loss.add(minimum - gap, scale, -dg, positive=True)
    loss.add(0.00145 - contact.housing_m, 16e-6, -dc.housing_m, positive=True)
    for load, scale in ((19, 0.08), (11.5, 0.012)):
        loss.add(load - contact.foot_n, scale, -dc.foot_n, positive=True)
    loss.add(contact.sole_m + 0.000134, 5e-7, dc.sole_m, positive=True)
    for cap, scale in ((29, 0.06), (34.4, 0.006)):
        loss.add(contact.region_n - cap, scale, dc.region_n, positive=True)
    return dict(
        max_demand=abs(demand).max(),
        max_speed=abs(speed).max(),
        min_arm=gap.min() * 1000,
        min_sole=contact.foot_n.min(),
        min_guard=contact.housing_m.min() * 1000,
        max_digit=contact.region_n.max(),
    )


def _pressure(loss, contact, dc, base):
    # Drive the gap even when the normal force and its gradient are zero.
    # Keep both hands involved up to the beginning of guide-hand unloading.
    span = slice(0, LATE.stop)
    for load, scale in ((3.2, 0.055), (2.2, 0.008), (1.75, 0.001)):
        loss.add(load - contact.hand_n[span], scale, -dc.hand_n[span], positive=True)
    floor = np.minimum(0.49, 0.72 * base.tip_normal_n[:18])
    loss.add(
        floor - contact.tip_normal_n[:18], 0.012, -dc.tip_normal_n[:18], positive=True
    )
    pair = contact.tip_normal_n[:, RIGHT, PAIR]
    df = dc.tip_normal_n[:, RIGHT, PAIR]
    # The replay identifies the widest index opening. Put index first.
    gaps = contact.tips_m[EARLY, RIGHT][:, [1, 0]]
    dg = dc.tips_m[EARLY, RIGHT][:, [1, 0]]
    for goal, scale in ((230e-6, 23e-6), (70e-6, 9e-6), (-200e-6, 5e-6)):
        loss.add(gaps + goal, scale, dg, positive=True)
    for load, scale in ((1.7, 0.065), (0.63, 0.012)):
        loss.add(load - pair[EARLY], scale, -df[EARLY], positive=True)
    loss.add(pair[EARLY] - 20, 0.35, df[EARLY], positive=True)
    loss.add(np.diff(pair[EARLY], axis=0), 0.8, np.diff(df[EARLY], axis=0))

    tail = contact.tips_m[LATE, RIGHT][:, [1, 0]]
    dt = dc.tips_m[LATE, RIGHT][:, [1, 0]]
    for goal, scale in ((260e-6, 11e-6), (130e-6, 3.1e-6), (80e-6, 0.96e-6)):
        loss.add(tail + goal, scale, dt, positive=True)
    for load, scale in ((2.5, 0.16), (1.2, 0.009), (0.66, 0.002), (0.29, 0.00045)):
        loss.add(load - pair[LATE], scale, -df[LATE], positive=True)
    loss.add(0.8 - pair[91:], 0.002, -df[91:], positive=True)
    return dict(
        max_gap=gaps[:, 0].max() * 1000,
        max_both=gaps.max() * 1000,
        mean_roll=(pair[EARLY] > THRESHOLD_N).all(1).sum(),
        min_hand=contact.hand_n[span].min(),
        min_late=pair[LATE].min(),
        max_open=tail.max() * 1000,
    )


def _tracking(loss, diff, dx):
    # Keep the launch state near the teacher while allowing the earlier
    # arm trajectory to change. The last 22 ticks have frozen controls.
    loss.add(diff[:, 7:36], 0.0025, dx[:, 7:36])
    loss.add(diff[:, 36:39], 0.00047, dx[:, 36:39])
    loss.add(diff[:, 78:81], 0.073, dx[:, 78:81])
    loss.add(diff[:, 49:78], 0.36, dx[:, 49:78])
    loss.add(diff[:, :7], 0.00058, dx[:, :7])
    for period, gain in (
        (slice(72, 79), 4),
        (slice(79, 82), 1),
        (slice(82, None, 4), 1.75),
    ):
        for key, scale in (
            (slice(0, 7), 17e-6),
            (slice(7, 22), 42e-6),
            (slice(22, 36), 85e-6),
            (slice(36, 39), 16e-6),
            (slice(43, 49), 0.00165),
            (slice(49, 78), 0.008),
            (slice(78, 81), 0.0015),
            (slice(81, 84), 0.057),
        ):
            loss.add(diff[period, key], scale * gain, dx[period, key])
    pose = np.linalg.norm(diff[LAUNCH, 22:36]) * 1000
    ball = np.linalg.norm(diff[LAUNCH, 36:39]) * 1000
    velocity = np.linalg.norm(diff[LAUNCH, 78:81]) * 1000
    return dict(
        max_pose=pose,
        max_ball=ball,
        max_vel=velocity,
        max_wrist=np.linalg.norm(diff[LAUNCH, 49:78]) * 1000,
        mean_pose=pose,
        mean_ball=ball,
        mean_vel=velocity,
    )


@dataclass(frozen=True)
class Reference:
    case: arm.Pickup
    commands: np.ndarray
    states: np.ndarray
    contact: FrictionSeries


class Batch:
    """Each worker holds exclusive access to its own mutable MuJoCo data."""

    def __init__(self, source, teacher, programs, group):
        kind, index, slots = group
        trial = arm.training_reset(kind, index)
        self.world = arm.World(source, teacher, trial, slots, programs, None)
        self.rows = []
        for case in self.world.cases:
            release = teacher(np.r_[case.readout.target, case.encoders])
            u = np.vstack([case.targets, release[: END - history.RELEASE]])
            path = self.world._trace(case, u)
            np.testing.assert_array_equal(path.states[arm.STEPS], case.state)
            sub = arm.segment(path, FIRST)
            self.rows.append(
                Reference(case, u, sub.states, self.world.pad.measure(sub))
            )

    def simulate(self, row, wave, tangent):
        w = self.world
        u = row.commands + wave[: len(row.commands)]
        trace = arm.segment(w._trace(row.case, u), FIRST)
        du = tangent[INTERVAL]
        width = du.shape[-1]
        loss = NormalEquations(width)
        measured = w.pad.measure(trace)
        if width:
            dx, dc = w.pad.push(trace, du)
        else:
            dx = np.empty((*trace.states.shape, 0))
            dc = FrictionSeries(
                *(np.empty((*v.shape, 0)) for v in vars(measured).values())
            )
        limits = _safety(loss, w, trace.states, dx, u[INTERVAL], du, measured, dc)
        support = _pressure(loss, measured, dc, row.contact)
        tracking = _tracking(loss, trace.states - row.states, dx)
        return loss, {**support, **limits, **tracking}, trace.contacts


def evaluate(pool, batches, basis, parameters, *, linearize):
    wave = basis @ parameters
    tangent = basis if linearize else basis[:, :, :0]
    total = NormalEquations(tangent.shape[-1])

    def run(batch):
        return [batch.simulate(row, wave, tangent)[:2] for row in batch.rows]

    summary = []
    for records in contact_results(pool, run, batches):
        for loss, stats in records:
            total.loss += loss.loss
            total.gram += loss.gram
            total.gradient += loss.gradient
            summary.append(stats)
    for order, scale in enumerate((0.005, 0.0022, 0.00056)):
        total.add(
            np.diff(wave, n=order, axis=0), scale, np.diff(tangent, n=order, axis=0)
        )
    return total, aggregate(summary)
