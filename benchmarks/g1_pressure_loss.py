"""Additional losses for two-finger propulsion and clearance at the front rim.

The inverse aim is recalibrated after the arm fit. Penalize the shape of
the arc through the *centre* so the solver cannot improve this term by
moving the crossing towards the back of the basket. The final arena score
still uses all 48 physical capsules, the real crossing and the moving net.
"""

import numpy as np

from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    DT,
    GRAVITY,
    RIM_HEIGHT,
    RIM_RADIUS,
    RIM_SEGMENTS,
    TUBE_RADIUS,
)

# Closest distance from the basket centre to a capsule centreline.
FRONT = RIM_RADIUS * np.cos(np.pi / RIM_SEGMENTS)


def centered_clearance(apex, velocity):
    """Estimate margin in metres for a nominal ball, with analytic derivatives.

    At t seconds before the descending crossing the horizontal distance
    from the near edge is FRONT - speed*t. The height above the ring is
    fall*t - g*t²/2. Solve stationarity of the squared distance by Newton
    iteration, starting at the straight-line minimum. Used on already
    trained arcs only. The derivative in t vanishes at the optimum, so
    only the explicit derivatives in apex and velocity are needed.
    """
    speed = np.linalg.norm(velocity, axis=-1)
    fall = np.sqrt(np.maximum(2 * GRAVITY * (apex - RIM_HEIGHT), 1e-9))
    t = speed * FRONT / (speed * speed + fall * fall)
    for _ in range(6):
        gap = FRONT - speed * t
        height = (fall - 0.5 * GRAVITY * t) * t
        vz = fall - GRAVITY * t
        curvature = speed * speed + vz * vz - GRAVITY * height
        t = t + (speed * gap - height * vz) / np.maximum(1.0, curvature)
    gap = FRONT - speed * t
    height = (fall - 0.5 * GRAVITY * t) * t
    distance = np.sqrt(gap * gap + height * height)
    da = height * t * GRAVITY / (distance * fall)
    dv = (-gap * t / (distance * speed))[..., None] * velocity
    return distance - (BALL_RADIUS + TUBE_RADIUS), da, dv


def clearance_loss(loss, apex, velocity, dapex, dvelocity, stage):
    margin, da, dv = centered_clearance(apex, velocity)
    derivative = da * dapex + dv[None] @ dvelocity
    goal, width = {
        5: (0.018, 0.00056),
        6: (0.022, 0.00057),
        7: (0.023, 0.00053),
        8: (0.025, 0.00053),
    }[min(stage, 8)]
    loss.add(np.array([goal - margin]), width, -derivative, positive=True)
    loss.add(np.array([0.012 - margin]), width * 0.58, -derivative, positive=True)


def onset_loss(loss, contact, tangent, *, forecast=False):
    """Transfer load to both shooting fingers even when first contact is late.

    Across an open gap the normal force and its derivative vanish. The
    signed tip distances still tell the solver how to move the hand.
    All distances here are measured in millimetres.
    """
    force = contact.region_n[:, 1, :2]
    df = tangent.region_n[:, 1, :2]
    gap = 1000 * contact.tips_m[:, 1, :2]
    dg = 1000 * tangent.tips_m[:, 1, :2]
    first, push = slice(11, 12), slice(11, 40)
    loss.add(5.62 - force[first], 0.107, -df[first], positive=True)
    loss.add(gap[first] + 0.48, 0.0075, dg[first], positive=True)
    # A fast transfer to the index can briefly unload the middle finger
    # two to three steps later. Keep both tips loaded during that exchange.
    transfer = slice(12, 17)
    loss.add(4.42 - force[transfer], 0.125, -df[transfer], positive=True)
    loss.add(gap[transfer] + 0.364, 0.011, dg[transfer], positive=True)
    loss.add(2.26 - force[push], 0.183, -df[push], positive=True)
    loss.add(gap[push] + 0.23, 0.023, dg[push], positive=True)
    if forecast:
        # Pay extra attention to the first ten milliseconds. An unloaded
        # contact has no force derivative, including just outside the ball.
        onset = slice(11, 16)
        loss.add(gap[onset] + 0.246, 0.0037, dg[onset], positive=True)
        loss.add(2.25 - force[onset], 0.064, -df[onset], positive=True)
        loss.add(force - 32.7, 0.058, df, positive=True)
    for limit, scale in ((27.45, 0.51), (30.27, 0.10), (32.4, 0.08)):
        loss.add(force - limit, scale, df, positive=True)
    # Preserve support from the guide hand during the load transfer.
    loss.add(
        1.8 - contact.hand_n[21:22, 0], 0.21, -tangent.hand_n[21:22, 0], positive=True
    )
    loss.add(
        0.36 + 1000 * contact.tips_m[19:22, 0, 3],
        0.041,
        1000 * tangent.tips_m[19:22, 0, 3],
        positive=True,
    )

    # A second approach can occur tens of milliseconds after support
    # ends. The force vanishes at separation, so use a clearance gradient
    # for every tip over the remaining flight past the guide hand.
    depart = slice(36, 56)
    loss.add(
        5.08 - 1000 * contact.tips_m[depart, 0, :5],
        0.079,
        -1000 * tangent.tips_m[depart, 0, :5],
        positive=True,
    )


def push_loss(loss, contact, tangent, stage):
    """Reinforce the weak finger while limiting individual force spikes."""
    force = contact.region_n[:, 1, :2]
    deriv = tangent.region_n[:, 1, :2]
    loss.add(force - 24.55, 0.93, deriv, positive=True)
    upper, spread = (26.0, 0.36) if stage == 1 else (25.96, 0.325)
    loss.add(force - upper, spread, deriv, positive=True)
    peak, spread = {
        1: (28.8, 0.139),
        2: (28.5, 0.125),
        3: (28.5, 0.14),
        6: (28.8, 0.13),
        7: (28.77, 0.099),
        8: (28.52, 0.111),
        9: (28.25, 0.087),
        10: (28.28, 0.105),
    }.get(stage, (28.65, 0.14))
    loss.add(force - peak, spread, deriv, positive=True)
    if stage == 10:
        loss.add(force - 29.05, 0.043, deriv, positive=True)
    push = slice(13, 37) if stage == 1 else slice(11, 40)
    loss.cap(
        force[push, 0] - force[push, 1],
        4.0,
        2.15,
        deriv[push, 0] - deriv[push, 1],
    )
    if stage >= 7:
        loss.cap(
            force[push, 0] - force[push, 1], 13.0, 1.24, deriv[push, 0] - deriv[push, 1]
        )
    loss.add(7.1 - force[push], 1.15, -deriv[push], positive=True)
    gap = 1000 * contact.tips_m[push, 1, :2]
    dg = 1000 * tangent.tips_m[push, 1, :2]
    loss.add(gap + 0.36, 0.095 if stage == 1 else 0.087, dg, positive=True)
    if stage > 1:
        depth, band = {
            2: (0.164, 0.037),
            3: (0.135, 0.041),
            6: (0.201, 0.029),
            7: (0.185, 0.026),
        }.get(min(stage, 7), (0.124, 0.039))
        loss.add(gap + depth, band, dg, positive=True)
        if stage == 8:
            # Load both fingertips as the guide hand yields.
            loss.add(3.6 - force[11:15], 0.31, -deriv[11:15], positive=True)
            loss.add(gap[:4] + 0.28, 0.019, dg[:4], positive=True)
            loss.add(gap[:1] + 0.36, 0.024, dg[:1], positive=True)
        if stage >= 9:
            start, spread, depth, band, first, first_band = (
                (4.4, 0.173, 0.354, 0.015, 0.403, 0.016)
                if stage == 9
                else (4.07, 0.197, 0.34, 0.0154, 0.382, 0.022)
            )
            loss.add(start - force[11:16], spread, -deriv[11:16], positive=True)
            loss.add(gap[:5] + depth, band, dg[:5], positive=True)
            loss.add(gap[:2] + first, first_band, dg[:2], positive=True)
        if stage == 10:
            loss.add(1.68 - force[push], 0.148, -deriv[push], positive=True)
            loss.add(gap + 0.245, 0.021, dg, positive=True)
        lower, tol = {6: (2.9, 0.48), 7: (2.7, 0.49)}.get(min(stage, 7), (2.4, 0.63))
        loss.add(lower - force[push], tol, -deriv[push], positive=True)
        loss.add(force[45:] - 17.0, 3.0, deriv[45:], positive=True)
    loss.add(np.diff(force[6:], axis=0), 7.4, np.diff(deriv[6:], axis=0))
    # Retain the guide hand until its load has transferred.
    loss.add(
        1.35 - contact.hand_n[21:22, 0], 0.4, -tangent.hand_n[21:22, 0], positive=True
    )
    loss.add(
        0.50 + 1000 * contact.tips_m[19:22, 0, 3],
        0.09,
        tangent.tips_m[19:22, 0, 3] * 1000,
        positive=True,
    )


def traction_loss(loss, contact, tangent):
    """Slow the moving contact patch as the index joins the shooting hand.

    The velocity graph lists index, middle, ring. The force and distance
    tables put middle before index. All slices start at the first queued
    launch (440 ms), with the full pressure window at ticks 11 through 39.
    """
    onset_loss(loss, contact, tangent, forecast=True)
    v, dv = contact.slip_m_s, tangent.slip_m_s
    # Include unloaded approach speeds. Masking them allows the optimizer
    # to reduce this term by just taking a fingertip off the ball.
    for steps, side, tips, sd in (
        (slice(0, 10), 1, 1, 0.0095),
        (slice(8, 12), 1, 0, 0.0095),
        (slice(10, 40), 1, slice(2), 0.025),
        (slice(40, 45), 1, slice(2), 0.043),
        (slice(0, 20), 0, slice(1, 3), 0.046),
    ):
        key = steps, side, tips
        loss.add(v[key], sd, dv[key])

    force = contact.region_n[:, 1, :2]
    df = tangent.region_n[:, 1, :2]
    gap = 1000 * contact.tips_m[:, 1, :2]
    dg = 1000 * tangent.tips_m[:, 1, :2]
    push = slice(11, 40)
    loss.add(5.2 - force[push], 0.115, -df[push], positive=True)
    loss.add(gap[push] + 0.32, 0.011, dg[push], positive=True)
    loss.add(force - 31.1, 0.057, df, positive=True)
    # Preload the index gently at 458 ms. During load transfer the ball
    # can still separate at a negative gap. Penalize an opening gap using
    # its one-step change, differentiating both neighbouring poses.
    preload = np.array([0.08, 0.28, 0.4, 0.4, 0.4, 0.4, 0.4])
    loss.add(gap[9:16, 1] + preload, 0.005, dg[9:16, 1], positive=True)
    change = np.diff(gap[9:16], axis=0)
    dchange = np.diff(dg[9:16], axis=0)
    loss.add(
        gap[10:16] + 1.25 * change + 0.185,
        0.004,
        dg[10:16] + 1.25 * dchange,
        positive=True,
    )
    loss.add(3.1 - force[10:12, 1], 0.052, -df[10:12, 1], positive=True)
    loss.add(2.5 - force[11:16], 0.04, -df[11:16], positive=True)
    loss.add(gap[11:16] + 0.24, 0.0035, dg[11:16], positive=True)
    loss.add(gap[10:16, 0] + 0.415, 0.006, dg[10:16, 0], positive=True)
    loss.add(1.6 - force[10], 0.274, -df[10], positive=True)
    loss.add(gap[10] + 0.254, 0.016, dg[10], positive=True)
    # Leave the departing guide hand clear of the ball's path.
    loss.add(contact.hand_n[24:, 0], 1.1, tangent.hand_n[24:, 0])
    loss.add(
        0.0042 - contact.tips_m[32:55, 0, :5],
        0.00033,
        -tangent.tips_m[32:55, 0, :5],
        positive=True,
    )
    speed = np.linalg.norm(v[:, 1, :2], axis=-1)
    return dict(
        max_approach_mm_s=float(1000 * speed[8:12, 0].max()),
        max_push_mm_s=float(1000 * speed[push].max()),
        min_push_pair_n=float(force[push].min()),
    )


def preload_loss(loss, contact, tangent):
    """Keep both pads loaded through delayed handoff, including the first tick.

    Apply on launches selected for weak force after aim calibration. The
    gap slope also gives a gradient on an opening, unloaded contact. Keep
    the peak and slip penalties so squeezing harder is not a free solution.
    """
    stats = traction_loss(loss, contact, tangent)
    force = contact.region_n[:, 1, :2]  # middle, index
    df = tangent.region_n[:, 1, :2]
    gap = 1000 * contact.tips_m[:, 1, :2]
    dg = 1000 * tangent.tips_m[:, 1, :2]
    push = slice(11, 40)
    loss.add(2.17 - force[push], 0.0092, -df[push], positive=True)
    loss.add(gap[push] + 0.222, 0.00272, dg[push], positive=True)
    change = np.diff(gap[9:18], axis=0)
    dchange = np.diff(dg[9:18], axis=0)
    loss.add(
        gap[10:18] + 1.48 * change + 0.168,
        0.00166,
        dg[10:18] + 1.48 * dchange,
        positive=True,
    )
    loss.add(gap[10:15, 0] + 0.361, 0.0033, dg[10:15, 0], positive=True)
    loss.add(
        gap[10:12, 1] + np.array([0.134, 0.310]),
        0.00195,
        dg[10:12, 1],
        positive=True,
    )
    loss.add(1.41 - force[10, 1], 0.018, -df[10, 1], positive=True)
    loss.add(force - 31.45, 0.030, df, positive=True)
    loss.add(contact.slip_m_s[push, 1, :2], 0.017, tangent.slip_m_s[push, 1, :2])
    return stats


def refine_preload_loss(loss, contact, tangent):
    """Concentrate the next pass on the low-force tail of the two-finger push.

    The tip gaps provide gradients even where the contact force has already
    fallen to zero. Keep the earlier targets, with a steeper penalty below
    one newton and a short opening-speed term during the load transfer.
    """
    info = preload_loss(loss, contact, tangent)
    force, df = contact.region_n[:, 1, :2], tangent.region_n[:, 1, :2]
    gap, dg = 1000 * contact.tips_m[:, 1, :2], 1000 * tangent.tips_m[:, 1, :2]
    push = slice(11, 40)
    loss.add(1.28 - force[push], 0.0018, -df[push], positive=True)
    loss.add(0.81 - force[push], 0.00105, -df[push], positive=True)
    loss.add(
        np.diff(gap[10:18], axis=0) + gap[11:18] * 0.7 + 0.08,
        0.00071,
        np.diff(dg[10:18], axis=0) + dg[11:18] * 0.7,
        positive=True,
    )
    return info


def soft_release_loss(loss, contact, tangent):
    """Reduce the depth of propulsion and unload the trailing guide finger.

    The guide rolls from the ring finger to the little finger. Encourage
    support on the ring finger before that transfer, without deleting the
    minimum bilateral force and guide clearance terms in preload_loss.
    """
    metrics = preload_loss(loss, contact, tangent)
    force, df = contact.region_n, tangent.region_n
    gap, dg = 1000 * contact.tips_m, 1000 * tangent.tips_m
    push = np.s_[11:40, 1, :2]
    loss.add(1.48 - force[push], 0.0031, -df[push], positive=True)
    loss.add(1.02 - force[push], 0.0013, -df[push], positive=True)

    # Include the release tail, where compression can still be increasing
    # as force drops. These distances use the deployed capsule centreline.
    pair, dp = gap[7:47, 1, :2], dg[7:47, 1, :2]
    for depth, width in ((0.916, 0.0036), (0.991, 0.0036 * 0.48)):
        loss.add(-depth - pair, width, -dp, positive=True)
    loss.add(
        pair[:, 1] - pair[:, 0] - 0.125,
        0.0072,
        dp[:, 1] - dp[:, 0],
        positive=True,
    )

    little, dl = force[:, 0, 3], df[:, 0, 3]
    loss.add(little - 5.8, 0.163, dl, positive=True)
    loss.add(little - 8.2, 0.163 * 0.42, dl, positive=True)
    loss.add(little, 0.163 * 3, dl)
    loss.add(
        1.6 - contact.hand_n[:20, 0], 0.121, -tangent.hand_n[:20, 0], positive=True
    )
    loss.add(-0.24 - gap[12:23, 0, 3], 0.049, -dg[12:23, 0, 3], positive=True)
    loss.add(gap[15:20, 0, 2] + 0.16, 0.035, dg[15:20, 0, 2], positive=True)
    loss.add(0.65 - force[14:19, 0, 2], 0.035 * 7, -df[14:19, 0, 2], positive=True)
    loss.add(force[:, 0, 2] - 13.8, 0.21, df[:, 0, 2], positive=True)
    # In the last few ticks of guidance a low force may precede an
    # inward sweep of the little finger. Differentiate neighbouring
    # separations even while it is unloaded. Keep the ring finger nearby
    # through that transition, then let the entire hand leave.
    sweep = np.diff(gap[17:26, 0, 3], axis=0)
    ds = np.diff(dg[17:26, 0, 3], axis=0)
    loss.add(-sweep[1:] - 0.008, 0.0016, -ds[1:], positive=True)
    loss.add(-sweep[3:] + 0.015, 0.0016, -ds[3:], positive=True)
    target = np.array([0.265, 0.210, 0.125, 0.052])
    loss.add(gap[19:23, 0, 2] + target, 0.006, dg[19:23, 0, 2], positive=True)
    loss.add(
        little[20:25] - force[20:25, 0, 2] - 1.0,
        0.39,
        dl[20:25] - df[20:25, 0, 2],
        positive=True,
    )
    metrics.update(
        max_push_depth_mm=float(-pair.min()),
        max_guide_little_n=float(little.max()),
    )
    return metrics


def propulsion_path(loss, contact, tangent, scale):
    """Integrate a smooth tangential speed in mm on each pushing finger.

    Compute the distance even where a fingertip is off the ball so that
    dropping a contact cannot reduce the penalty. Native measurements
    still integrate only actual loaded travel and have no smoothing.
    """
    key = np.s_[11:40, 1, :2]
    velocity = contact.slip_m_s[key]
    dv = tangent.slip_m_s[key]
    speed = np.sqrt((velocity**2).sum(-1) + 0.006**2)
    slope = np.einsum("...j,...jk->...k", velocity / speed[..., None], dv)
    loss.add(1000 * DT * speed.sum(0), scale, 1000 * DT * slope.sum(0))


def balanced_release_loss(loss, contact, tangent):
    """Refine the low-force tail and sliding distance after a soft release."""
    metrics = soft_release_loss(loss, contact, tangent)
    force, df = contact.region_n, tangent.region_n
    gap, dg = 1000 * contact.tips_m, 1000 * tangent.tips_m
    push = np.s_[11:40, 1, :2]
    for floor, scale in ((1.72, 0.00082), (1.17, 0.00051)):
        loss.add(floor - force[push], scale, -df[push], positive=True)
    slide = np.s_[10:40, 1, :2]
    loss.add(contact.slip_m_s[slide], 0.0065, tangent.slip_m_s[slide])
    propulsion_path(loss, contact, tangent, 0.021)
    loss.add(force[:, 1, :2] - 31.4, 0.008, df[:, 1, :2], positive=True)
    zone = np.s_[7:47, 1, :2]
    loss.add(-0.966 - gap[zone], 0.0016, -dg[zone], positive=True)

    little, dl = force[:, 0, 3], df[:, 0, 3]
    loss.add(little, 0.25, dl)
    loss.add(little[20:26], 0.18, dl[20:26])
    loss.add(little - 9.0, 0.061, dl, positive=True)
    target = np.array([0.28, 0.20, 0.145, 0.065])
    loss.add(gap[19:23, 0, 2] + target, 0.003, dg[19:23, 0, 2], positive=True)
    sweep = np.diff(gap[17:26, 0, 3], axis=0)
    ds = np.diff(dg[17:26, 0, 3], axis=0)
    loss.add(0.03 - sweep[2:], 0.0011, -ds[2:], positive=True)

    # As ring support fades, encourage the little finger to keep moving
    # away. Differentiate the moving ring as well as the adjacent gaps.
    ratio = np.tanh((gap[21:25, 0, 2] + 0.016) / 0.093)
    gate = 0.5 * (1 + ratio)
    derivative = (0.5 / 0.093 * (1 - ratio**2))[:, None] * dg[21:25, 0, 2]
    short = 0.044 - sweep[4:]
    loss.add(
        gate * short,
        0.00071,
        derivative * short[:, None] - gate[:, None] * ds[4:],
        positive=True,
    )
    return metrics


def pad_traction_loss(loss, contact, tangent):
    """Refine the pressure-conditioned arm while retaining both shooting tips.

    All times are on the delayed launch timeline. Penalize the whole path,
    even across an open gap. Keep ring contact as guide support rolls off
    the little finger, then continue opening to prevent a second impulse.
    """
    force, df = contact.region_n, tangent.region_n
    gap, dg = 1000 * contact.tips_m, 1000 * tangent.tips_m
    push = np.s_[11:40, 1, :2]
    for floor, scale in ((3.4, 0.045), (1.76, 0.018)):
        loss.add(floor - force[push], scale, -df[push], positive=True)
    loss.add(gap[push] + 0.263, 0.0043, dg[push], positive=True)
    opening = np.diff(gap[9:17, 1, :2], axis=0)
    slope = np.diff(dg[9:17, 1, :2], axis=0)
    loss.add(
        gap[10:17, 1, :2] + 1.33 * opening + 0.167,
        0.0054,
        dg[10:17, 1, :2] + 1.33 * slope,
        positive=True,
    )
    for peak, scale in ((28.51, 0.109), (31.45, 0.048)):
        loss.add(force[:, 1, :2] - peak, scale, df[:, 1, :2], positive=True)
    for depth, scale in ((1.013, 0.016), (1.107, 0.008)):
        loss.add(-depth - gap[6:48, 1, :2], scale, -dg[6:48, 1, :2], positive=True)
    propulsion_path(loss, contact, tangent, 0.167)
    loss.add(contact.slip_m_s[push], 0.035, tangent.slip_m_s[push])

    little, dl = force[:, 0, 3], df[:, 0, 3]
    loss.add(little, 1.0, dl)
    loss.add(little - 7.2, 0.43, dl, positive=True)
    loss.add(little - 11.4, 0.16, dl, positive=True)
    loss.add(-0.324 - gap[15:23, 0, 3], 0.025, -dg[15:23, 0, 3], positive=True)
    loss.add(
        1.1 - contact.hand_n[:20, 0], 0.134, -tangent.hand_n[:20, 0], positive=True
    )
    target = np.array([0.33, 0.273, 0.208, 0.116, 0.032])
    loss.add(gap[18:23, 0, 2] + target, 0.013, dg[18:23, 0, 2], positive=True)
    loss.add(force[8:25, 0, 2] - 17.6, 0.33, df[8:25, 0, 2], positive=True)
    sweep = np.diff(gap[18:27, 0, 3], axis=0)
    ds = np.diff(dg[18:27, 0, 3], axis=0)
    loss.add(0.004 - sweep, 0.0058, -ds, positive=True)
    loss.add(0.025 - sweep[3:], 0.0035, -ds[3:], positive=True)


def index_handoff_loss(loss, contact, tangent, *, revision=1):
    """Receive the ball on the right index before the 462–520 ms push.

    The early arm response can only affect the pose after the first step.
    Approach costs stay live across a gap. Measure loads on the individual
    pads so a phalanx or palm cannot stand in for an absent fingertip.
    """
    from embodiedforge.basketball.contact_tangent import GRIP_TIPS
    from embodiedforge.basketball.finger_loads import THRESHOLD_N
    from embodiedforge.basketball.hand_geometry import REGIONS

    # Gap columns use region order. Velocities and trial sticking forces
    # use the separately instrumented index, middle, ring channels.
    index = (slice(2, 11), 1, REGIONS.index("index"))
    gap = 1000 * contact.tips_m[index]
    dg = 1000 * tangent.tips_m[index]
    limit = np.array([1.9, 1.41, 0.92, 0.44, 0.02, -0.18, -0.26, -0.30, -0.32])
    gain = np.array([0.12, 0.23, 0.40, 0.60, 0.85, 1, 1, 1, 1])
    loss.add(gain * (gap - limit), 0.015, gain[:, None] * dg, positive=True)
    # Limit normal approach over the last 10 ms to discourage a late
    # impact instead of sustained support. Distances are mm per motor tick.
    loss.add(-np.diff(gap[3:]) - 0.31, 0.006, -np.diff(dg[3:], axis=0), positive=True)

    if revision >= 2:
        # Regularize separation even on a reset with no early touch.
        # This opposes moving the first loaded tick later simply to
        # reduce measured surface speed.
        arrival = gap[2:7]
        close = np.array([1.25, 0.66, 0.20, -0.15, -0.32])
        importance = np.array([0.21, 0.42, 0.72, 1.0, 0.94])
        loss.add(
            importance * (arrival - close),
            0.0031,
            importance[:, None] * dg[2:7],
            positive=True,
        )
        loss.add(
            -np.diff(gap[3:]) - 0.36, 0.0032, -np.diff(dg[3:], axis=0), positive=True
        )

    assert GRIP_TIPS[:2] == ("index", "middle")
    pair = np.s_[:40, 1, :2]
    force, df = contact.tip_normal_n[pair], tangent.tip_normal_n[pair]
    speed = contact.slip_m_s[pair]
    dv = tangent.slip_m_s[pair]
    mag = np.sqrt((speed**2).sum(-1) + 0.001**2)
    dm = np.einsum("...i,...ij->...j", speed / mag[..., None], dv)
    for window, need, width in (
        (slice(7, 11), 1.3, 0.058),
        (slice(9, 14), 2.8, 0.074),
        (slice(11, 40), 2.3, 0.028),
    ):
        loss.add(need - force[window], width, -df[window], positive=True)
    # Count speed even before force onset. Keeping the middle tip in
    # both terms limits a transfer of tangential travel to the other pad.
    for window, target, width in (
        (slice(4, 15), 0.133, 0.0046),
        (slice(6, 16), 0.203, 0.0022),
        (slice(11, 40), 0.165, 0.0065),
    ):
        loss.add(mag[window] - target, width, dm[window], positive=True)
    slope = dm[4:15].sum(0) * (1000 * DT)
    path = mag[4:15].sum(0) * (1000 * DT)
    loss.add(path - 2.68, 0.037, slope, positive=True)

    # A contact at the edge of the elliptic cone already reads 100%.
    # Use the trial force before projection, with a bounded influence for
    # newly active, lightly loaded contacts and very large deficits.
    required = contact.stick_required_n[pair]
    available = contact.stick_normal_n[pair]
    dgap = tangent.stick_required_n[pair] - 0.92 * tangent.stick_normal_n[pair]
    excess = np.maximum(required - 0.92 * available, 0)
    den = 1 + excess / 3.0
    value = excess / np.sqrt(den)
    slope = (0.5 + 0.5 / den) / np.sqrt(den)
    weight = force / (force + 0.65)
    dw = (0.65 / (force + 0.65) ** 2)[..., None] * df
    loss.add(
        weight * value,
        0.125,
        (weight * slope)[..., None] * dgap + value[..., None] * dw,
        positive=True,
    )
    raw = np.linalg.norm(speed, axis=-1)
    loaded = force > THRESHOLD_N
    opening = loaded[:11]
    extra = {}
    if revision >= 3:
        # Count only the unbroken pair interval immediately preceding the
        # push, using the actual pad normal forces and the first push tick.
        together = loaded[:12].all(1)
        lead = np.logical_and.accumulate(together[::-1])[1:]
        extra["min_handoff_lead_ms"] = float(lead.sum() * 1000 * DT)
    return dict(
        **extra,
        min_handoff_pair_ms=float(opening.all(1).sum() * 1000 * DT),
        max_handoff_speed_mm_s=float((raw[:11] * opening).max() * 1000),
        min_push_pad_n=float(force[11:].min()),
        max_push_pad_path_mm=float((raw[11:] * loaded[11:]).sum(0).max() * 1000 * DT),
    )
