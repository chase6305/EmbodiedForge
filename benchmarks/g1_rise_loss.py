"""Differentiate a late wrist correction through pickup and release.

Optimize a short sequence of position targets with the original release
held fixed. New encoder histories, inverse aiming and full shots must be
recomputed before deployment. No loss term exerts a force in simulation.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import g1_rise_exchange as exchange_loss
import g1_rise_sharing as sharing
import g1_rise_sliding as roll
import numpy as np
from g1_contact_loss import NormalEquations
from g1_rise_design import PRE, START, STEPS
from g1_substep_release import free_flight, objective

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.contact_tangent import GRIP_TIPS
from embodiedforge.basketball.finger_loads import LIFT, PUSH, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT, SPEED

MIDDLE, INDEX, RING = (REGIONS.index(k) for k in ("middle", "index", "ring"))
SLIP = [GRIP_TIPS.index(k) for k in REGIONS[:3]]
LEFT, RIGHT = 0, 1


@dataclass(frozen=True)
class Reference:
    """Original shot in the same physical world, from the same prefix."""

    control: np.ndarray
    states: np.ndarray
    force: np.ndarray
    travel: np.ndarray
    flight: dict | None
    pad_travel_mm: np.ndarray | None = None
    finish_travel_mm: np.ndarray | None = None


def subset(contact, window):
    return type(contact)(*(array[window] for array in vars(contact).values()))


def speed(velocities):
    # A small smooth floor avoids a zero-speed cusp.
    return np.sqrt(np.sum(velocities**2, axis=-1) + 0.002**2)


def reference(cmd, states, contact, shift, factor, *, exchange=False):
    flight = None
    if not exchange:
        xy, _, apex, _ = free_flight(states[-1], np.empty((84, 0)), DT / factor)
        flight = dict(
            shift=shift,
            crossing=xy,
            horizontal_velocity=states[-1, 78:80],
            apex_m=apex,
        )
    window = slice(PRE * factor, STEPS * factor)
    force = contact.region_n
    v = speed(contact.slip_m_s[window, :, SLIP])
    use = force[window, :, :3] > THRESHOLD_N
    travel = (v * use).sum(axis=0) * (1000 * DT / factor)
    pad_travel = finish_travel = None
    if hasattr(contact, "tip_normal_n"):
        active = contact.tip_normal_n[window] > THRESHOLD_N
        exact = np.linalg.norm(contact.slip_m_s[window], axis=-1)
        paths = exact * active
        pad_travel = paths.sum(axis=0) * (1000 * DT / factor)
        start = (190 - START - PRE) * factor
        finish_travel = paths[start:].sum(axis=0) * (1000 * DT / factor)
    return Reference(cmd, states, force, travel, flight, pad_travel, finish_travel)


def support(loss, force, df, gap, dg, factor, *, share):
    """Share load with a second digit, including currently separated tips.

    Times below count 2 ms controller ticks from the first lift command.
    The two hands switch in opposite directions, at different instants.
    Positive separation has a gradient even when its current force is zero.
    """

    def target(side, part, start, stop, weight, *, hard=False):
        a = (slice(start * factor, stop * factor), side, part)
        level = 1.5 if hard else 2.2
        loss.add(
            level - force[a], (0.028 if hard else 0.076) / weight, -df[a], positive=True
        )
        loss.add(
            0.52 - force[a], (0.011 if hard else 0.017) / weight, -df[a], positive=True
        )
        loss.add(
            gap[a] + 0.00016,
            (4.4e-6 if hard else 8.1e-6) / weight,
            dg[a],
            positive=True,
        )
        loss.add(
            gap[a] + 0.000075,
            (3.2e-6 if hard else 6.6e-6) / weight,
            dg[a],
            positive=True,
        )

    for side in (LEFT, RIGHT):
        target(side, MIDDLE, 3, 53, 1.42 if side == RIGHT else 0.59)
        target(side, INDEX, 3, 19, 0.55)
    target(LEFT, RING, 2, 24, 0.52)
    target(LEFT, INDEX, 20, 54, 0.51)
    target(LEFT, RING, 58, 71, 0.52)
    target(RIGHT, RING, 2, 54, 1.1)
    target(RIGHT, INDEX, 51, 70, 0.36)

    # Select the second largest instantaneous load on each hand. Different
    # fingers may be responsible for carrying it from one instant to the next.
    digit = np.argsort(force, axis=-1)[..., 1:2]
    weak = np.take_along_axis(force, digit, axis=2).squeeze(2)
    dw = np.take_along_axis(df, digit[..., None], axis=2).squeeze(2)
    period = slice(5 * factor, 70 * factor)
    for level, scale in ((1.36, 0.031), (0.62, 0.016), (0.24, 0.0076)):
        loss.add(level - weak[period], scale, -dw[period], positive=True)
    if share:
        for args in (
            (RIGHT, MIDDLE, 22, 50, 1.3),
            (RIGHT, RING, 28, 50, 0.62),
            (RIGHT, RING, 50, 53, 0.74),
            (RIGHT, INDEX, 56, 59, 0.76),
            (RIGHT, INDEX, 59, 69, 1.25),
            (RIGHT, INDEX, 69, 72, 0.39),
            (LEFT, INDEX, 45, 55, 0.84),
            (LEFT, RING, 56, 59, 0.71),
            (LEFT, MIDDLE, 58, 73, 0.58),
            (LEFT, RING, 68, 76, 0.56),
        ):
            target(*args, hard=True)
        t = np.arange(47 * factor, 72 * factor)
        best = weak[t].argmax(axis=1)
        for level, scale in ((1.55, 0.017), (0.47, 0.0046)):
            loss.add(level - weak[t, best], scale, -dw[t, best], positive=True)


def sliding(loss, c, dc, old, factor):
    """Travel in mm under smoothly activated load and load-weighted speed."""
    f, df = c.region_n[..., :3], dc.region_n[:, :, :3]
    vel, dv = c.slip_m_s[:, :, SLIP], dc.slip_m_s[:, :, SLIP]
    v = speed(vel)
    ds = np.einsum("...i,...ij->...j", vel / v[..., None], dv)
    alpha = f / (f + THRESHOLD_N)
    da = (THRESHOLD_N / (f + THRESHOLD_N) ** 2)[..., None] * df
    ms = 1000 * DT / factor
    path = (v * alpha).sum(axis=0) * ms
    dp = (ds * alpha[..., None] + v[..., None] * da).sum(axis=0) * ms
    force = old.force[PRE * factor : STEPS * factor, :, :3]
    weights = np.sqrt(np.clip(force * 0.106, 0.22, 2.8))
    loss.add(v * weights, 0.0056, ds * weights[..., None])
    loss.add(v - 0.132, 0.0084, ds, positive=True)
    loss.add(path, 0.32, dp)
    loss.add(path - 11.5, 0.067, dp, positive=True)
    loss.add(path - old.travel - 0.08, 0.042, dp, positive=True)
    loss.add(path - 15, 0.021, dp, positive=True)
    error = ((v - 0.048) * f).sum()
    derivative = (ds * f[..., None] + df * (v - 0.048)[..., None]).sum((0, 1, 2))
    loss.add(np.array([error]), 0.022 * factor, derivative[None], positive=True)
    return (v * f).sum() / max(1e-12, f.sum())


def drive_demand(model, state, dx, control, du):
    """Recover normalized drive requests before MuJoCo clips the torque."""
    limit = model.actuator_forcerange[:, 1]
    kp = model.actuator_gainprm[:, 0] / limit
    kv = model.actuator_biasprm[:, 2] / limit
    demand = (control - state[:-1, 7:36]) * kp + state[:-1, 49:78] * kv
    de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kv[:, None]
    return demand, de


def motion(
    loss, model, old, state, dx, control, du, factor, *, tail=False, rolling=False
):
    """Bound unsaturated drive requests and return to the teacher's launch."""
    demand, de = drive_demand(model, state, dx, control, du)
    for level, scale in (
        (0.896, 0.0026),
        (0.938, 5.1e-4),
        (0.963, 8.9e-5),
        (0.982, 1.9e-5),
    ):
        loss.cap(demand, level, scale, de)
    after = slice((LIFT.stop - START) * factor, None)
    if tail:
        # An earlier peak is immutable. Penalize the wrist and shoulder
        # requests in the remaining part of the rise independently.
        for level, scale in (
            (0.920, 0.00031),
            (0.944, 0.000061),
            (0.958, 0.000013),
            (0.970, 0.0000055),
        ):
            loss.cap(demand[after], level, scale, de[after])
    loss.cap(state[:, 49:78] / SPEED, 0.82, 0.003, dx[:, 49:78] / SPEED[:, None])
    delta = state - old.states[: len(state)]
    margin = roll.ARM_MARGIN if rolling else 1.0
    for axis, distance, end in (
        (slice(36, 39), 0.005, 0.000016),
        (slice(78, 81), 0.145, 0.00047),
        (slice(81, 84), 1.1, 0.016),
        (slice(7, 36), 0.017, 0.00032 * margin),
        (slice(49, 78), 0.52, 0.0065 * margin),
    ):
        loss.add(delta[:, axis], distance * 0.8, dx[:, axis])
        for tick, scale in ((64, 0.44), (72, 0.2), (76, 0.1)):
            t = (PRE + tick) * factor
            loss.add(delta[t, axis], distance * scale, dx[t, axis])
        loss.add(delta[-1, axis], end * 0.7 / np.sqrt(factor), dx[-1, axis])
    for order, scale in enumerate((0.0035, 0.00073, 0.000235)):
        loss.add(
            np.diff(control[::factor] - old.control[:STEPS], n=order, axis=0),
            scale / np.sqrt(factor),
            np.diff(du[::factor], n=order, axis=0),
        )
    return np.max(np.abs(demand)), np.max(np.abs(demand[after]))


def launch(loss, model, ref, trace, dx, du, contact, tangent, factor, *, tail=False):
    """Penalize changes in the launch at the teacher's fixed motor targets."""
    start = STEPS * factor
    tx = slice(start, None)
    c, dc = subset(contact, tx), subset(tangent, tx)
    post = SimpleNamespace(states=trace.states[tx], steps=trace.steps[tx])
    values = objective(loss, model, ref.flight, post, dx[tx], du[tx], c, dc, factor)
    xy, dxy, _, _ = free_flight(post.states[-1], dx[-1], DT / factor)
    loss.add(xy - ref.flight["crossing"], 0.000053, dxy)

    push = (slice(*((t - grip.START) * factor for t in PUSH)), RIGHT, slice(2))
    f, df = c.region_n[push], dc.region_n[push]
    gap, dg = c.tips_m[push], dc.tips_m[push]
    if tail:
        # The frozen teacher has not been recalibrated for the pickup.
        # Track its changes and keep the common release objective above.
        loss.add(c.region_n - ref.force[tx], 0.20, dc.region_n)
    else:
        loss.add(3.35 - f, 0.0088, -df, positive=True)
        loss.add(1.70 - f, 0.0036, -df, positive=True)
        loss.add(gap + 0.00019, 1.2e-6, dg, positive=True)
        loss.add(gap + 0.000128, 6.1e-7, dg, positive=True)
        loss.add(-gap - 0.001235, 2.1e-6, -dg, positive=True)
        loss.add(c.region_n - ref.force[tx], 0.25, dc.region_n)
        loss.add(c.region_n - 28, 0.096, dc.region_n, positive=True)
        loss.add(c.region_n - 32, 0.026, dc.region_n, positive=True)
        loss.add(0.00062 - c.housing_m, 4e-6, -dc.housing_m, positive=True)
    for axis, scale in (
        (slice(36, 39), 0.0014),
        (slice(78, 81), 0.016),
        (slice(81, 84), 0.19),
    ):
        window = (slice(start, -1), axis)
        loss.add(trace.states[window] - ref.states[window], scale, dx[window])
    return values


def clock_penalty(model, trace, c, dx, dc, du, factor):
    """Protect the first 32 ms of the wrist transition on each solver clock."""
    loss = NormalEquations(du.shape[-1])
    width = 16 * factor
    f, df = c.region_n[:width, :, :3], dc.region_n[:width, :, :3]
    g, dg = c.tips_m[:width, :, :3], dc.tips_m[:width, :, :3]
    loss.add(0.49 - f, 0.0021, -df, positive=True)
    loss.add(0.26 - f, 0.00062, -df, positive=True)
    loss.add(g + 6.2e-5, 9.5e-7, dg, positive=True)
    end = STEPS * factor
    demand, jac = drive_demand(
        model,
        trace.states[: end + 1],
        dx[: end + 1],
        trace.steps[:end, 84:113],
        du[:end],
    )
    for level, width in (
        (0.907, 0.0011),
        (0.946, 0.00019),
        (0.964, 0.000038),
        (0.976, 0.000012),
    ):
        loss.cap(demand, level, width, jac)
    foot = c.foot_n[:end]
    loss.add(24 - foot, 0.25, -dc.foot_n[:end], positive=True)
    return loss, dict(
        min_early_n=float(f.min()),
        max_tip_gap_mm=float(1000 * g.max()),
        min_support_n=float(foot.min()),
    )


def score(
    model,
    old,
    trace,
    contact,
    dx,
    dc,
    du,
    factor,
    *,
    share,
    mixed=False,
    tail=False,
    rolling=False,
    share_load=False,
    steady_transfer=False,
    friction_margin=False,
    match_surface_speed=False,
    balance_transfer=False,
):
    """One physical shot. J is with respect to its own spline amplitudes."""
    if rolling and (not tail or old.flight is not None):
        raise ValueError("Rolling contact requires the short exchange fit")
    if balance_transfer and not match_surface_speed:
        raise ValueError("Transfer balance requires matched pad velocities")
    if match_surface_speed and not friction_margin:
        raise ValueError("Surface-speed matching requires measured pad loads")
    if friction_margin and not steady_transfer:
        raise ValueError("Friction margin requires steady transfer")
    if steady_transfer and not share_load:
        raise ValueError("A steady transfer needs the late load sharing fit")
    if share_load and not rolling:
        raise ValueError("Late load sharing requires rolling contact")
    loss = NormalEquations(du.shape[-1])
    end = STEPS * factor
    window = slice(PRE * factor, end)
    c, tangent = subset(contact, window), subset(dc, window)
    f, df = c.region_n[..., :3], tangent.region_n[:, :, :3]
    gap, dg = c.tips_m[..., :3], tangent.tips_m[:, :, :3]
    support(loss, f, df, gap, dg, factor, share=share)
    loss.add(4.4 - c.hand_n, 0.076, -tangent.hand_n, positive=True)
    loss.add(2.75 - c.hand_n, 0.008, -tangent.hand_n, positive=True)
    loss.add(c.hand_n - 20.8, 0.062, tangent.hand_n, positive=True)
    for level, scale in ((13.25, 0.153), (16.5, 0.032), (17.95, 0.009), (19, 0.003)):
        loss.add(f - level, scale, df, positive=True)
    loss.add(-0.000744 - gap, 1.1e-5, -dg, positive=True)
    loss.add(-0.00091 - gap, 3.5e-6, -dg, positive=True)
    rate, dr = (np.diff(v, axis=0) * factor / (DT * 1000) for v in (f, df))
    for level, scale in ((0.74, 0.168), (1.81, 0.054), (3.2, 0.015)):
        loss.cap(rate, level, scale, dr)
    for t, scale in ((0, 1.62), (60, 0.82), (70, 0.38)):
        a = slice(t * factor, None)
        loss.add(f[a] - old.force[window][a, :, :3], scale, df[a])

    # Start the wrist check before the 160 ms rise so that no contact can
    # be hidden by moving it to the preceding queue.
    g, dg = contact.housing_m[:end], dc.housing_m[:end]
    for margin, scale in (
        (0.00156, 5.7e-6),
        (0.00096, 1.9e-6),
        (0.00068, 9.4e-7),
        (0.00042, 4.9e-7),
        (0.000245, 1.7e-7),
    ):
        loss.add(margin - g, scale, -dg, positive=True)
    a = (slice(0, (PRE + 22) * factor), slice(None), slice(3))
    loss.add(
        np.minimum(old.force[a] * 0.9, 1.6) - contact.region_n[a],
        0.0126,
        -dc.region_n[a],
        positive=True,
    )
    loss.add(contact.region_n[a] - old.force[a], 0.43, dc.region_n[a])
    loss.add(38 - contact.foot_n[:end], 2.9, -dc.foot_n[:end], positive=True)
    slip = sliding(loss, c, tangent, old, factor)
    effort, tail_peak = motion(
        loss,
        model,
        old,
        trace.states[: end + 1],
        dx[: end + 1],
        trace.steps[:end, 84:113],
        du[:end],
        factor,
        tail=tail,
        rolling=rolling,
    )
    if old.flight is None:
        if not tail:
            raise ValueError("A short release prefix requires a late arm fit")
        release = exchange_loss.boundary(
            loss, old, trace.states, dx, contact, dc, factor, rolling=rolling
        )
        release["max_second_gap_mm"] = exchange_loss.transfer(loss, contact, dc, factor)
        if rolling:
            roll.slip_terms(
                loss, old, c, tangent, factor, strength=2.6 if share_load else 1.0
            )
            roll.approach(loss, contact, dc, factor)
        if share_load:
            sharing.duration(loss, old, contact, dc, factor)
            sharing.approach(loss, contact, dc, factor)
            sharing.transfer(loss, contact, dc, factor)
            if steady_transfer:
                sharing.reserve(loss, old, contact, dc, factor)
                sharing.index_approach(loss, contact, dc, factor)
                exchange_loss.displacement_margin(loss, old, trace.states, dx, factor)
                if friction_margin:
                    from g1_rise_friction import penalty as friction_loss

                    release.update(friction_loss(loss, old, contact, dc, factor))
                    if match_surface_speed:
                        from g1_rise_friction import receive

                        release.update(
                            receive(
                                loss, old, contact, dc, factor, balance=balance_transfer
                            )
                        )
                        if balance_transfer:
                            sharing.balance(loss, old, contact, dc, factor)
            # Maintain drive reserve through the first 16 ms of the
            # teacher's release too. Keep the rise-only peak comparable
            # to a native replay that ends before this continuation.
            after = slice((LIFT.stop - START) * factor, None)
            demand, jac = drive_demand(
                model,
                trace.states[after],
                dx[after],
                trace.steps[after, 84:113],
                du[after],
            )
            for level, width in (
                (0.89, 0.00074),
                (0.917, 0.000126),
                (0.938, 0.000035),
                (0.950, 0.000011),
                (0.963, 0.0000049),
            ):
                loss.cap(demand, level, width / 1.2, jac)
            if steady_transfer:
                for level, width in (
                    (0.969, 7.8e-6),
                    (0.983, 4.6e-6),
                    (0.994, 2.15e-6),
                ):
                    loss.cap(demand, level, width, jac)
            release["max_handoff_demand"] = float(np.max(np.abs(demand)))
    else:
        result = launch(loss, model, old, trace, dx, du, contact, dc, factor, tail=tail)
        release = dict(
            launch_change_mm=float(result[0]),
            max_release_demand=float(result[1]),
            min_push_n=float(result[3]),
        )
    loss.loss /= factor
    loss.gradient /= factor
    loss.gram /= factor
    extra = {}
    if mixed:
        penalty, extra = clock_penalty(model, trace, contact, dx, dc, du, factor)
        loss.loss += penalty.loss / factor
        loss.gradient += penalty.gradient / factor
        loss.gram += penalty.gram / factor
    if tail:
        extra["tail_peak_demand"] = float(tail_peak)
        extra["max_ball_shift_mm"] = float(
            1000 * np.linalg.norm(trace.states[end, 36:39] - old.states[end, 36:39])
        )
    return loss, dict(
        **release,
        max_rise_demand=float(effort),
        min_guard_mm=float(1000 * g.min()),
        min_hand_n=float(c.hand_n.min()),
        peak_digit_n=float(c.region_n.max()),
        weighted_speed_mm_s=float(1000 * slip),
        **extra,
    )
