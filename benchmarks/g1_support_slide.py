"""Reduce relative motion at the two sets of rigid G1 fingertips.

Do not switch off the velocity target when the measured normal load falls.
Otherwise breaking contact could be an easy way to reduce the loss. Signed
distance and normal force retain a common loaded interval. Deployment
reports count actual sliding only for loaded fingertips.
"""

from dataclasses import dataclass

import g1_support_robust as robust
import numpy as np
from g1_support_cases import OFFSETS, perturb

from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N, longest_ms
from embodiedforge.basketball.scene import DT


@dataclass(frozen=True)
class Pass:
    first: int
    stop: int
    speed_scale: float
    contact_scale: float
    prior_rad: float
    stride: int = 1
    shared: tuple[int, int] = (77, 152)
    target_n: float = 0.73
    minimum_n: float = 0.38
    guard_m: float = 0.00153
    select_noise: bool = False


UPDATES = (9, 11, 10, 10, 10)
SCHEDULE = (
    Pass(59, 157, 0.033, 1.25, 0.011),
    Pass(56, 159, 0.0105, 0.88, 0.0095, 3),
    Pass(56, 164, 0.0058, 0.64, 0.008, 2),
    Pass(
        56,
        162,
        0.0081,
        0.86,
        0.008,
        shared=(71, 153),
        target_n=0.92,
        minimum_n=0.60,
        guard_m=0.00178,
    ),
    Pass(
        55,
        162,
        0.0065,
        0.72,
        0.006,
        shared=(72, 153),
        target_n=0.98,
        minimum_n=0.65,
        guard_m=0.00192,
        select_noise=True,
    ),
)

# Right index unloading at the back of the grasp and the two ring fingers
# unloading together require different resets. Cross the corresponding
# offsets with both endpoint delays and include interior delays here too.
TRANSFERS = (
    (
        -1.5,
        (2, 44, 28, 74, 4, 78, 92, 90, 94, 88, 106, 64, 56, 24, 26, 114, 33, 99),
        (
            (10, 0),
            (10, 5),
            (10, 6),
            (10, 7),
            (0, 4),
            (0, 5),
            (0, 7),
            (0, 6),
            (7, 6),
            (4, 4),
            (7, 0),
            (4, 2),
        ),
    ),
    (
        1.5,
        (96, 99, 104, 33, 114, 79, 60, 50, 51, 102, 88, 82, 77, 113, 48, 14, 106, 30),
        (
            (10, 1),
            (10, 7),
            (10, 3),
            (10, 5),
            (0, 7),
            (0, 1),
            (0, 4),
            (0, 3),
            (4, 3),
            (7, 3),
            (7, 5),
            (4, 2),
        ),
    ),
    (
        0.0,
        (128, 73, 79, 99, 44, 40),
        ((10, 7), (10, 1), (4, 3), (7, 5), (0, 5), (0, 0), (0, 4), (10, 4)),
    ),
)


def domains(level, previous):
    if not 0 <= level < len(SCHEDULE):
        raise ValueError("Unknown sliding stage")
    if level < 3:
        yield from previous[:: SCHEDULE[level].stride]
        return
    offsets = np.rint(OFFSETS * 1000).astype(int).tolist()
    profiles_by_size = robust.PROFILES if SCHEDULE[level].select_noise else TRANSFERS
    for radius, profiles, cases in profiles_by_size:
        for j, index in enumerate(profiles):
            pads = perturb(index, radius, stress=bool(j % 2))[1:]
            resets = [(lag, *offsets[k]) for lag, k in cases]
            if index == 128:
                resets[0] = (0, 0, 0, 0)
            yield (index, radius, resets), pads


def objective(loss, contacts, tangent, level, origin):
    plan = SCHEDULE[level]
    shared = slice(plan.shared[0] - origin, plan.shared[1] - origin)
    force = contacts.region_n[shared, :, :3]
    df = tangent.region_n[shared, :, :3]
    gap = 1000 * contacts.tips_m[shared, :, :3]
    dg = 1000 * tangent.tips_m[shared, :, :3]
    scale = plan.contact_scale
    loss.above("keep", plan.target_n - force, 0.060 * scale, -df)
    loss.above("near", gap + [0.27, 0.119, 0.119], 0.0055 * scale, dg)
    loss.above("tight", plan.minimum_n - force, 0.019 * scale, -df)
    loss.above("missing", gap + [0.23, 0.071, 0.071], 0.00185 * scale, dg)
    loss.above("stop", plan.guard_m - contacts.housing_m, 0.000014, -tangent.housing_m)
    loss.above("peak1", contacts.hand_n - 19.6, 0.13, tangent.hand_n)
    loss.above(
        "peak2", contacts.region_n[:, :, :5] - 17, 0.23, tangent.region_n[:, :, :5]
    )
    zone = slice(plan.first - origin, plan.stop - origin)
    velocity = contacts.slip_m_s[zone]
    loss.add("slide", velocity, plan.speed_scale, tangent.slip_m_s[zone])
    speed = np.linalg.norm(velocity, axis=-1)
    weak = contacts.region_n[: LIFT.stop - origin, :, :3].min((1, 2))
    return dict(
        min_shared_n=float(force.min()),
        min_continuous_ms=float(longest_ms(weak > THRESHOLD_N)),
        max_kinematic_path_mm=float(speed.sum(0).max() * (1000 * DT)),
        peak_relative_m_s=float(speed.max()),
    )


def anchored(evaluate, start, level):
    """Penalize the change in spline nodes relative to the previous pass."""
    scale = SCHEDULE[level].prior_rad
    anchor = start.copy()

    def step(nodes, linearize=False):
        loss, gram, gradient, metrics = evaluate(nodes, linearize)
        diff = (nodes - anchor).ravel()
        loss += diff @ diff / scale**2
        if linearize:
            gradient += diff / scale**2
            gram.flat[:: nodes.size + 1] += 1 / scale**2
        return loss, gram, gradient, metrics

    return step
