"""Reproduce a three-finger force split on the same physical ticks of two pickups."""

from types import SimpleNamespace

import audit_g1_fixed_grip as audit
import g1_tip_sharing as sharing
import numpy as np
from g1_fixed_grip_replay import inputs, trial_for
from g1_lift_storage import verify_samples
from g1_pickup_slip import verify_contact, visible_gaps
from g1_support_sensors import TIPS, patch_forces, tip_motion

from embodiedforge.basketball.finger_loads import SUPPORT
from embodiedforge.basketball.scene import DT, SIDES


def select(shares, items):
    """Peak fraction on each hand, prolonged concentration, then a counterexample."""
    if shares.shape != (4, len(items), len(SIDES)) or not items:
        raise ValueError("Expected two references and two measured pickup variants")
    old, new = shares[2:]
    used, result = set(), []

    def choose(order, title):
        for i, side in order:
            case, slot = items[i]
            key = (case["kind"], case["profile"], slot, side)
            if key not in used and old["peak_at_ms"][i, side] >= 0:
                used.add(key)
                result.append((int(i), int(side), title))
                break

    for side in (1, 0):
        rank = np.argsort(-old["peak_fraction"][:, side], kind="stable")
        choose(((i, side) for i in rank), "原来最集中的一刻")

    def ordered(values):
        return (
            divmod(int(k), len(SIDES))
            for k in np.argsort(-values, axis=None, kind="stable")
        )

    choose(ordered(old["dominant_ms"]), "原来持续最久的样本")
    change = new["dominant_ms"] - old["dominant_ms"]
    if change.max() > 0:
        choose((p for p in ordered(change) if change[p] > 0), "高占比时间增加的样本")
    else:
        choose(ordered(new["dominant_ms"]), "调整后仍需复查的样本")
    if not result:
        raise ValueError("No loaded fingertips to replay")
    return result


def probe(source, weights, item, i, hand, title, arrays, g1):
    scores, extrema, shares = arrays
    case, slot = item
    factor = case["substeps"]
    step = 1000 * DT / factor
    trial, kind = trial_for(source, weights[0], case)
    start = float(extrema["start_ms"][2, i])
    focus = round((shares["peak_at_ms"][2, i, hand] - start) / step)
    ticks = round(start / step) + np.arange(75 * factor)
    samples, portions = [], []
    slots = case["slots"]
    row = slots.index(slot)

    def observe(model, lag, u, x, raw):
        if ticks[0] < 1 or ticks[-1] >= raw.shape[1] or lag[row] != trial.delay[slot]:
            raise ValueError("Different pickup timing")
        samples.append(
            (model, x[row, ticks - 1], u[row, ticks // factor], raw[row, ticks])
        )

    measured, events = audit.fixed(
        source, trial, slots, weights, factor, observer=observe, shares=portions
    )
    for a, b in zip((measured, events, np.stack(portions)), arrays, strict=True):
        if a.dtype != b.dtype:
            raise ValueError("Unexpected fingertip metrics")
        np.testing.assert_array_equal(a[:, row], b[:, i])
    model = samples[-1][0]
    x, u, raw = [np.stack([v[k] for v in samples[-2:]]) for k in (1, 2, 3)]
    pads = patch_forces(raw)[..., TIPS]
    velocity, gaps = tip_motion(model, raw)
    fingers = pads[:, :, hand]
    speed = velocity[:, :, hand]
    gap = gaps[:, :, hand] * 1000
    direct = np.empty_like(gap)
    errors = []
    poses = x[..., 1 : model.nq + 1]
    radius = float(model.geom("ball").size[0])
    for k in range(len(SUPPORT)):
        for j in range(2):
            errors.append(
                verify_contact(
                    model, x[j], u[j], hand, k, fingers[j, :, k], speed[j, :, k]
                )
            )
        finger = SimpleNamespace(
            radius=radius,
            side=hand,
            digit=k,
            poses=poses,
            gap_mm=gap[..., k],
            force=fingers[..., k],
        )
        direct[..., k] = visible_gaps(finger, g1, include_first=True)
    _, _, _, ratio, high = sharing.contribution(fingers)
    if not (
        np.isfinite(direct).all()
        and 0 <= focus < len(ticks)
        and focus == int(ratio[0].argmax())
        and start == ticks[0] * step
    ):
        raise ValueError("Cannot reproduce the original load peak and mesh distances")
    np.testing.assert_array_equal(
        high.sum(1) * step, shares["dominant_ms"][2:, i, hand]
    )
    return SimpleNamespace(
        index=i,
        side=hand,
        title=title,
        name=f"{kind} {case['profile']:04d} / {slot:02d}",
        clock=ticks * step,
        step=step,
        focus=focus,
        poses=poses,
        radius=radius,
        tips=pads,
        high=high,
        ratio=ratio,
        speed=np.linalg.norm(speed, axis=-1) * 1000,
        gaps=gap,
        mesh=direct,
        error=max(errors),
        travel=scores["early_span_loaded_travel_mm"][2:, i],
    )


def load(initial, anchor, before, after, measured, *, g1=None):
    source, weights, run, metrics, extrema, items = inputs(
        initial, anchor, before, after, measured
    )
    if run.get("dominant_fraction") != sharing.DOMINANT:
        raise ValueError("Expected a fixed support audit with --tip-shares")
    verify_samples(measured / "shares.npy", run["shares_sha256"])
    shares = np.load(measured / "shares.npy", allow_pickle=False)
    if (
        shares.dtype != sharing.FIELDS
        or shares.shape != (*extrema.shape, len(SIDES))
        or [sharing.summary(row) for row in shares] != run["tip_shares"]
    ):
        raise ValueError("Changed load distributions")
    np.testing.assert_array_equal(shares["weakest_n"].min(-1), extrema["floor_n"])
    arrays = metrics, extrema, shares
    return run, [
        probe(source, weights, items[i], i, hand, title, arrays, g1)
        for i, hand, title in select(shares, items)
    ]
