"""Measure pickup and release loads on a replayed G1 basketball trajectory."""

import numpy as np

from . import grip_history
from .hand_geometry import PATCHES, REGIONS
from .scene import DT, SIDES

# Align the pushing phase to the motor queue. Separately measure the last
# 60 ms relative to the actual release, which can vary between controllers.
PUSH = (231, 260)
PAIR = [REGIONS.index(name) for name in ("middle", "index")]
THRESHOLD_N = 0.1
LIFT = slice(30, 165)  # 60 <= elapsed time < 330 ms, aligned to the motor queue.
SUPPORT = ("index", "middle", "ring")
RISE = slice(grip_history.LIFT.start, grip_history.START)


def longest_ms(mask):
    """Maximum uninterrupted True run on the last axis, in milliseconds."""
    tick = np.arange(1, mask.shape[-1] + 1)
    start = np.maximum.accumulate(np.where(mask, 0, tick), axis=-1)
    return (tick - start).max(axis=-1) * (DT * 1000)


def sustained(weak):
    """Durations and force margin for one or more weakest-tip time series."""
    if weak.shape[-1] != LIFT.stop - LIFT.start or not (
        np.isfinite(weak).all() and (weak >= 0).all()
    ):
        raise ValueError("Expected a complete nonnegative tip trace")
    active = weak > THRESHOLD_N
    spans = np.lib.stride_tricks.sliding_window_view(weak, round(0.150 / DT), axis=-1)
    return {
        "six_ms": DT * 1000 * active.sum(axis=-1),
        "longest_ms": longest_ms(active),
        "longest_over_half_n_ms": longest_ms(weak > 0.5),
        "longest_over_one_n_ms": longest_ms(weak > 1.0),
        "best_150ms_floor_n": spans.min(axis=-1).max(axis=-1),
    }


def hold_signals(tips, *, substeps=1):
    """Check continuous support on queue-aligned index, middle and ring tips.

    Time starts at command zero, after removing the motor queue. All six tips
    must share one uninterrupted 150 ms interval. On the shooting hand, keep
    the index and middle loaded from lift through push, including both steps
    between the historical handoff and push windows. Do not average substeps.
    """
    tips = np.asarray(tips)
    if (
        isinstance(substeps, (bool, np.bool_))
        or not isinstance(substeps, (int, np.integer))
        or substeps not in (1, 2, 4)
        or tips.ndim < 3
        or tips.shape[-3] < PUSH[1] * substeps
        or tips.shape[-2:] != (len(SIDES), len(SUPPORT))
        or not np.isfinite(tips).all()
        or (tips < 0).any()
    ):
        raise ValueError(
            "Expected six nonnegative tip measurements from pickup through push"
        )
    left = LIFT.start * substeps
    right = LIFT.stop * substeps
    weakest = tips[..., left:right, :, :].min(axis=(-2, -1))
    length = round(0.15 / DT) * substeps
    windows = np.lib.stride_tricks.sliding_window_view(weakest, length, axis=-1)
    floors = windows.min(axis=-1)
    pair = tips[
        ..., RISE.start * substeps : PUSH[1] * substeps, SIDES.index("right"), :2
    ]
    common = pair.min(axis=-1)
    ms = 1000 * DT / substeps
    return {
        "six_n": floors.max(axis=-1),
        "six_start_tick": LIFT.start + floors.argmax(axis=-1) / substeps,
        "six_longest_ms": longest_ms(weakest > THRESHOLD_N) / substeps,
        "pair_n": common.min(axis=-1),
        "pair_tick": RISE.start + common.argmin(axis=-1) / substeps,
        "pair_missing_ms": ms * (common <= THRESHOLD_N).sum(axis=-1),
        "pair_longest_ms": longest_ms(common > THRESHOLD_N) / substeps,
        "index_n": pair[..., 0].min(axis=-1),
        "middle_n": pair[..., 1].min(axis=-1),
        "push_n": common[..., (PUSH[0] - RISE.start) * substeps :].min(axis=-1),
    }


def tip_support(tips, grouped):
    """Count only six fingertip colliders, excluding loads from other patches.

    The strongest sustained load is the best lower bound across every tip
    and every 2 ms sample of a single 150 ms interval. Each shot is allowed
    to start that interval at a different point within the pickup.
    """
    shape = (LIFT.stop - LIFT.start, len(SIDES), len(SUPPORT))
    if tips.shape != shape or grouped.shape != shape:
        raise ValueError("Expected six measured fingertips over the whole lift")
    if (
        not np.isfinite(tips).all()
        or not np.isfinite(grouped).all()
        or np.any(tips < 0)
        or np.any(tips > grouped + 1e-10)
    ):
        raise ValueError("Inconsistent tip and finger loads")
    return {
        **{k: float(v) for k, v in sustained(tips.min((1, 2))).items()},
        "outside_tip_samples": int(
            np.sum((grouped > THRESHOLD_N) & (tips <= THRESHOLD_N))
        ),
    }


def lift_loads(regions, delay=0, *, both=True, patches=None):
    """Count simultaneous support, including stricter load thresholds.

    A finger includes all of its patches. Sum the normal forces, without
    including the thumb, palm, little finger or protective housing.
    """
    window = regions[delay + LIFT.start : delay + LIFT.stop]
    if delay < 0 or window.shape != (LIFT.stop - LIFT.start, 2, len(REGIONS)):
        raise ValueError("Expected both hands throughout the lift window")
    load = window[:, :, [REGIONS.index(x) for x in SUPPORT]]
    if not np.isfinite(load).all() or (load < 0).any():
        raise ValueError("Invalid lift force")
    result = {}
    for side, samples in zip(SIDES, load.transpose(1, 0, 2), strict=True):
        smallest, second, largest = np.sort(samples, axis=1).T
        result[side] = {
            "pair_or_more_ms": float(1000 * DT * (second > THRESHOLD_N).sum()),
            "three_ms": float(1000 * DT * (smallest > THRESHOLD_N).sum()),
            "three_over_half_n_ms": float(1000 * DT * (smallest > 0.5).sum()),
            "three_over_one_n_ms": float(1000 * DT * (smallest > 1.0).sum()),
            "mean_weakest_n": float(smallest.mean()),
            "peak_digit_n": float(largest.max()),
            "peak_three_n": float(samples.sum(axis=1).max()),
            "non_dominant_share": float(
                (smallest.sum() + second.sum()) / max(samples.sum(), 1e-12)
            ),
        }
    if both:
        # The earlier per-hand totals do not say whether both hands were
        # supporting together. Intersect their time series before reducing.
        weak = load.min((1, 2))
        active = weak > THRESHOLD_N
        result["both"] = {
            "six_ms": float((DT * 1000) * active.sum()),
            "longest_ms": float(longest_ms(active)),
            "six_over_half_n_ms": float((DT * 1000) * (weak > 0.5).sum()),
            "six_over_one_n_ms": float((DT * 1000) * (weak > 1.0).sum()),
        }
    if patches is not None:
        raw = patches[delay + LIFT.start : delay + LIFT.stop]
        if raw.shape != (LIFT.stop - LIFT.start, 2, len(PATCHES)):
            raise ValueError("Expected per-patch normal loads throughout the lift")
        result["tips"] = tip_support(
            raw[:, :, [list(PATCHES).index(k) for k in SUPPORT]], load
        )
    return result


def support_order(window):
    """Return sorted finger loads and a mask for one digit bearing the hand load."""
    if window.shape[-1:] != (len(REGIONS),):
        raise ValueError("Expected loads for every digit and the palm")
    digits = window[..., : REGIONS.index("palm")]
    order = np.sort(digits, axis=-1)
    peak = order[..., -1]
    # Sum the other patches directly to avoid subtracting two large loads
    # before the 0.1 N comparison. Include any load carried by the palm.
    other = order[..., :-1].sum(-1) + window[..., REGIONS.index("palm")]
    solo = (peak > THRESHOLD_N) & (other <= THRESHOLD_N)
    return order, solo


def rise_signals(window, *, substeps=1):
    """Measure the last 160 ms before the release commands on the motor clock.

    Accept one or several aligned traces, with one load per finger and palm.
    A sole supporting digit must exceed 0.1 N while all other regions combined
    contribute at most 0.1 N. Wrist guard forces never count as support.
    """
    if (
        isinstance(substeps, (bool, np.bool_))
        or not isinstance(substeps, (int, np.integer))
        or substeps not in (1, 2, 4)
        or window.shape[-3:]
        != ((RISE.stop - RISE.start) * substeps, len(SIDES), len(REGIONS))
        or not np.isfinite(window).all()
        or (window < 0).any()
    ):
        raise ValueError("Expected complete nonnegative hand loads through the rise")

    ms = 1000 * DT / substeps
    hands = window.sum(axis=-1)
    digits = window[..., : REGIONS.index("palm")]
    order, solo = support_order(window)
    peak = order[..., -1]
    values = {
        "both_single_ms": ms * solo.all(-1).sum(-1),
        "peak_single_n": np.where(solo, peak, 0.0).max(axis=(-2, -1)),
        "peak_digit_n": peak.max(axis=(-2, -1)),
        "min_hand_n": hands.min(axis=(-2, -1)),
    }
    for i, side in enumerate(SIDES):
        one = solo[..., i]
        values[f"{side}_single_ms"] = ms * one.sum(-1)
        values[f"{side}_longest_single_ms"] = longest_ms(one) / substeps
        values[f"{side}_single_impulse_mns"] = ms * np.where(
            one, peak[..., i], 0.0
        ).sum(-1)
        values[f"{side}_pair_ms"] = ms * (order[..., i, -2] > THRESHOLD_N).sum(-1)
        values[f"{side}_unloaded_ms"] = ms * (hands[..., i] <= THRESHOLD_N).sum(-1)
    ring = digits[..., SIDES.index("right"), REGIONS.index("ring")]
    values["right_ring_only_ms"] = ms * (
        solo[..., SIDES.index("right")] & (ring > THRESHOLD_N)
    ).sum(-1)
    return values


def rise_loads(regions, delay=0, *, substeps=1):
    """Apply the queue delay once, in motor ticks, before measuring the rise."""
    if (
        isinstance(delay, (bool, np.bool_))
        or not isinstance(delay, (int, np.integer))
        or delay < 0
        or regions.ndim != 3
        or not isinstance(substeps, (int, np.integer))
    ):
        raise ValueError("Invalid delayed rise")
    start = (RISE.start + delay) * substeps
    stop = (RISE.stop + delay) * substeps
    values = rise_signals(regions[start:stop], substeps=substeps)
    return {k: float(v) for k, v in values.items()}


def finger_loads(regions, release_s, delay=0):
    """Measure both fingers separately, excluding palm and housing forces."""
    right = regions[:, 1, : REGIONS.index("palm")]
    start, end = PUSH
    push = right[delay + start : delay + end]
    stop = round(release_s / DT)
    if stop < round(0.060 / DT) or stop > len(right) or len(push) != end - start:
        raise ValueError("Expected a complete contact trace through release")
    before = right[stop - round(0.060 / DT) : stop]
    share = np.min(push[:, PAIR], axis=1)
    late = np.min(before[:, PAIR], axis=1)
    impulse = push.sum(axis=0)
    return {
        "right_peak_digit_n": float(right.max()),
        "left_peak_little_n": float(regions[:, 0, REGIONS.index("little")].max()),
        "push_pair_ms": float(1000 * DT * (share >= THRESHOLD_N).sum()),
        "min_weaker_finger_n": float(share.min()),
        "last_60_pair_ms": float(1000 * DT * (late >= THRESHOLD_N).sum()),
        "index_share": float(impulse[PAIR[1]] / max(impulse.sum(), 1e-12)),
    }


HANDOFF_FIELDS = (
    "peak_guide_little_n",
    "guide_little_impulse_mns",
    "guide_little_only_ms",
    "peak_guide_ring_n",
    "last_guide_tick",
    "guide_recontacts",
    "early_guide_min_n",
)


def guide_signals(guide, ring, little, *, substeps=1, include_peak=False):
    """Measure the final guide load on an incoming, motor-aligned trace.

    Last touch uses a zero-based index relative to launch. Solo duration
    counts 0.1 N on the little finger with no more than 0.1 N in total on
    all other guide patches. A whole-hand recontact requires a prior
    touch, a fully unloaded integration step and force again, independent
    of digit. With include_peak, measure the largest load across all
    later contact intervals. Durations stay in ms at every step size.
    """
    if (
        isinstance(substeps, (bool, np.bool_))
        or not isinstance(substeps, (int, np.integer))
        or substeps not in (1, 2, 4)
        or guide.ndim < 1
        or guide.shape[-1] < 18 * substeps
        or ring.shape != guide.shape
        or little.shape != guide.shape
        or not all(
            np.isfinite(a).all() and np.min(a) >= 0 for a in (guide, ring, little)
        )
        or np.any(ring + little > guide + 1e-7)
    ):
        raise ValueError("Invalid guide force history")
    alone = (guide - little <= THRESHOLD_N) & (little > THRESHOLD_N)
    active = guide > 1e-6
    released = np.maximum.accumulate(active, axis=-1) & ~active
    returns = released[..., :-1] & active[..., 1:]
    ticks = np.arange(guide.shape[-1])
    if substeps != 1:
        ticks = ticks / substeps
    ms = 1000 * DT / substeps
    values = dict(
        peak_guide_little_n=little.max(-1),
        guide_little_impulse_mns=ms * little.sum(-1),
        guide_little_only_ms=ms * alone.sum(-1),
        peak_guide_ring_n=ring.max(-1),
        last_guide_tick=np.max(np.where(active, ticks, -1), axis=-1),
        guide_recontacts=returns.sum(-1),
        early_guide_min_n=guide[..., : 18 * substeps].min(-1),
    )
    if include_peak:
        after = np.maximum.accumulate(released, axis=-1)
        values["guide_return_peak_n"] = np.where(after & active, guide, 0.0).max(-1)
    return values


def guide_handoff(regions, delay):
    """Use the same 84-tick interval as the calibrated nominal launch."""
    from .grip_history import START
    from .motion import CUP_END

    if (
        delay < 0
        or regions.ndim != 3
        or regions.shape[1:] != (2, len(REGIONS))
        or len(regions) < CUP_END + delay
    ):
        raise ValueError("Expected both hands throughout the delayed release")
    left = regions[START + delay : CUP_END + delay, 0]
    values = guide_signals(
        left.sum(-1), left[:, REGIONS.index("ring")], left[:, REGIONS.index("little")]
    )
    return {k: v.item() for k, v in values.items()}
