"""Improve friction headroom on the pads that carry the ball into release."""

import numpy as np
from g1_rise_design import PRE, START, STEPS

from embodiedforge.basketball.contact_tangent import GRIP_TIPS
from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT, SIDES


def penalty(loss, old, contact, dc, factor):
    """Reduce the trial sticking deficit even on a saturated friction cone.

    A direct utilization penalty has zero slope on that whole branch.
    Weight by current load, bound the influence of extreme trial forces,
    and separately penalize losing the old supporting contacts. Use a
    fixed old mask for slip as well, so unloading cannot hide the travel.
    """
    t = slice((LIFT.stop - START) * factor, STEPS * factor)
    keys = [REGIONS.index(p) for p in GRIP_TIPS]
    prior = old.force[t][:, :, keys]
    n, dn = contact.tip_normal_n[t], dc.tip_normal_n[t]
    available, da = contact.stick_normal_n[t], dc.stick_normal_n[t]
    required, dr = contact.stick_required_n[t], dc.stick_required_n[t]
    dv, v = dc.slip_m_s[t], contact.slip_m_s[t]
    # Both factors and the deployed servo clock refer to the same 50 ms.
    first = 25 * factor
    gain = np.ones_like(n)
    gain[first:] *= 0.44
    gain[:first, SIDES.index("left"), GRIP_TIPS.index("index")] *= 1.25
    gain[:first, SIDES.index("right"), GRIP_TIPS.index("ring")] *= 1.17
    square = n * n + 0.24**2
    weight = gain * n * n / square
    dweight = (gain * 2 * n * 0.24**2 / square**2)[..., None] * dn
    excess = np.maximum(required - 0.91 * available, 0)
    den = 1 + excess / 2.4
    r = excess / np.sqrt(den)
    slope = (0.5 + 0.5 / den) / np.sqrt(den)
    jac = (weight * slope)[..., None] * (dr - 0.91 * da) + r[..., None] * dweight
    loss.add(weight * r, 0.0074, jac, positive=True)
    # Preserve an impulse floor instead of prescribing a particular
    # release tick. Use newtons averaged over 50 ms at all step sizes.
    need = np.minimum(0.62 * prior[:first].mean(0), 3.6)
    loss.add(need - n[:first].mean(0), 0.00121, -dn[:first].mean(0), positive=True)
    limit = np.minimum(0.36, 0.32 * prior[:first])
    loss.add(limit - n[:first], 0.00194, -dn[:first], positive=True)
    speed = np.sqrt(np.sum(v * v, axis=-1) + 0.00025**2)
    ds = np.einsum("...j,...jk->...k", v / speed[..., None], dv)
    ref = gain * (prior > THRESHOLD_N)
    loss.add(ref * (speed - 0.023), 0.00051, ref[..., None] * ds, positive=True)
    live = n > THRESHOLD_N
    at_limit = (required >= 0.99 * n) & live
    dt_ms = DT * 1000 / factor
    return dict(
        near_limit_pad_ms=float(at_limit.sum() * dt_ms),
        max_limit_travel_mm=float((speed * at_limit).sum(0).max() * dt_ms),
        near_limit_load_fraction=float(n[at_limit].sum() / max(1e-8, n[live].sum())),
    )


def receive(loss, old, contact, dc, factor, *, balance=False):
    """Match pad and ball surface velocities before, during and after contact.

    Approach costs apply on a fixed interval. Only loaded pads contribute
    to measured travel. Smooth the 0.1 N threshold in the local model and
    also report exact distances with the same mask as the native audit.
    """
    t = slice(PRE * factor, STEPS * factor)
    n, dn = contact.tip_normal_n[t], dc.tip_normal_n[t]
    v, dv = contact.slip_m_s[t], dc.slip_m_s[t]
    speed = np.sqrt(np.sum(v * v, axis=-1) + 1e-12)
    ds = np.einsum("...j,...jk->...k", v / speed[..., None], dv)
    first = START + PRE
    if old.pad_travel_mm is None or old.pad_travel_mm.shape != n.shape[1:]:
        raise ValueError("Missing reference travel for the six fingertips")
    # Match the receiving surface before its load turns on. A very short
    # fast grazing contact can otherwise disappear from a load-weighted cost.
    gain = np.zeros_like(speed)
    for side, finger, start, end, strength in (
        ("right", "index", 193, 217, 1.0),
        ("right", "middle", 185, 220, 0.54),
        ("left", "middle", 191, 220, 0.75),
        ("left", "ring", 196, 215, 0.66),
    ):
        j = slice((start - first) * factor, (end - first) * factor)
        gain[j, SIDES.index(side), GRIP_TIPS.index(finger)] = strength
    loss.add(gain * (speed - 0.027), 0.000174, gain[..., None] * ds, positive=True)

    # Limit fast encounters even outside those intervals. The initial
    # 50 ms of lift are fixed and must only enter whole-lift statistics.
    t = slice((LIFT.stop - first) * factor, None)
    den = n[t] ** 2 + THRESHOLD_N**2
    gate = n[t] ** 2 / den
    dg = (2 * n[t] * THRESHOLD_N**2 / den**2)[..., None] * dn[t]
    for target, width in ((0.106, 0.000122), (0.136, 0.000046)):
        gap = speed[t] - target
        jac = gate[..., None] * ds[t] + gap[..., None] * dg
        loss.add(gate * gap, width, jac, positive=True)

    # Protect each reset's own longest path. This remains active if the
    # worst pad changes or the fastest portion moves into the other hand.
    ms = DT * 1000 / factor
    den = n**4 + THRESHOLD_N**4
    active = n**4 / den
    da = (4 * n**3 * THRESHOLD_N**4 / den**2)[..., None] * dn
    estimate = (active * speed).sum(0) * ms
    derivative = (active[..., None] * ds + speed[..., None] * da).sum(0) * ms
    before = old.pad_travel_mm.max()
    for margin, width in (
        (-0.20, 0.0016),
        (0.10, 0.00029),
        (0.38, 0.000075),
        (0.60, 0.000025),
    ):
        loss.add(
            estimate - (before + margin),
            width / np.sqrt(factor),
            derivative,
            positive=True,
        )

    loaded = np.linalg.norm(v, axis=-1) * (n > THRESHOLD_N)
    end = (190 - first) * factor
    index = loaded[end:, SIDES.index("right"), GRIP_TIPS.index("index")]
    info = {}
    if balance:
        # The middle finger frequently travels farther as the index
        # slows down. Compare the same pad and the same 60 ms on each
        # reset even if the longest whole-lift path is on the other hand.
        previous = old.finish_travel_mm
        if previous is None or previous.shape != n.shape[1:]:
            raise ValueError("Missing final travel for the six fingertips")
        k = (slice(end, None), SIDES.index("right"), GRIP_TIPS.index("middle"))
        prior = previous[k[1:]]
        change = (speed[k] * active[k]).sum() * ms - prior
        slope = (ds[k] * active[k][:, None] + da[k] * speed[k][:, None]).sum(0) * ms
        for margin, width in ((0.12, 0.00070), (0.50, 0.00033), (1.0, 0.00016)):
            loss.add(
                np.array([change - margin]),
                width / np.sqrt(factor),
                slope[None],
                positive=True,
            )
        info["max_extra_middle_mm"] = float(loaded[k].sum() * ms - prior)
    return dict(
        **info,
        peak_pad_speed_mm_s=float(loaded[t].max() * 1000),
        right_index_travel_mm=float(index.sum() * ms),
        max_extra_travel_mm=float(loaded.sum(0).max() * ms - before),
    )
