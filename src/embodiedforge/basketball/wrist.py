"""Optional wrist and two-arm follow-through after the guarded release."""

import io
import json
from dataclasses import replace
from hashlib import sha256

import numpy as np

from .recovery import FOLLOW, START

# The guarded release predicts demands through tick 198. Preserve all of
# those targets, including the wrist roll, which has little spare travel.
FIRST = 199
REJOIN = 10  # Resume the original targets 20 ms before ankle feedback.
JOINTS = (22, 23, 24, 25, 27, 28)

# Leave the next right-shoulder braking peak alone too. The two-arm hold
# crosses START, where additive corrections switch to absolute targets.
# Taper the leg reference back to its original trace after the arms rejoin.
HOLD_FIRST = 210
HOLD_STOP = 696
PITCH_STOP = 765
_WRIST = {"first", "joints", "change", "parent"}
_HOLD = {"hold_first", "hold", "pitch_change"}


def parent_id(manifest):
    # Both CPU schedules reproduce the same requests. Bind the adjustment
    # to the weights and base recovery, independent of the scheduling choice.
    parent = {
        k: v
        for k, v in manifest.items()
        if k not in ("wrist", "split_final", "spin", "jitter")
    }
    return sha256(json.dumps(parent, sort_keys=True).encode()).hexdigest()


def payload(change, manifest):
    out = io.BytesIO()
    np.savez_compressed(
        out, parent=parent_id(manifest), first=FIRST, joints=JOINTS, change=change
    )
    return out.getvalue()


def with_hold(previous, manifest, hold, pitch_change):
    """Package both stages so a deployment never needs stacked patches."""
    if sha256(previous).hexdigest() != manifest.get("wrist", {}).get("sha256"):
        raise ValueError("Hold requires the verified wrist adjustment")
    with np.load(io.BytesIO(previous), allow_pickle=False) as data:
        if set(data.files) != _WRIST or data["parent"].item() != parent_id(manifest):
            raise ValueError("Use a matching wrist adjustment without a hold")
        original = dict(data)
    out = io.BytesIO()
    np.savez_compressed(
        out, **original, hold_first=HOLD_FIRST, hold=hold, pitch_change=pitch_change
    )
    return out.getvalue()


def _apply_hold(recovery, hold, pitch):
    if (
        hold.shape != (HOLD_STOP - HOLD_FIRST, 29)
        or pitch.shape != (PITCH_STOP - START,)
        or any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (hold, pitch))
        or hold[0].any()
        or hold[-1].any()
        or pitch[-1] != 0
    ):
        raise ValueError("Invalid hold or transition")
    split = START - HOLD_FIRST
    follow = recovery.follow.copy()
    targets = recovery.targets.copy()
    expected = recovery.expected.copy()
    follow[HOLD_FIRST - FOLLOW :] += hold[:split]
    targets[: HOLD_STOP - START] += hold[split:]
    expected[: PITCH_STOP - START] += pitch
    for values in (follow, targets, expected):
        values.flags.writeable = False
    return replace(recovery, follow=follow, targets=targets, expected=expected)


def apply(payload, manifest, model, recovery):
    if recovery is None or recovery.follow is None:
        raise ValueError("Wrist adjustment requires an overhead follow-through")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        hold = set(data.files) == _WRIST | _HOLD
        if (
            (not hold and set(data.files) != _WRIST)
            or data["first"].item() != FIRST
            or not np.array_equal(data["joints"], JOINTS)
            or data["parent"].item() != parent_id(manifest)
        ):
            raise ValueError("Wrist adjustment does not match the base deployment")
        delta = data["change"]
        if hold:
            if data["hold_first"].item() != HOLD_FIRST:
                raise ValueError("Unexpected hold timing")
            motion, pitch = data["hold"], data["pitch_change"]
    if (
        delta.shape != (START - FIRST, len(JOINTS))
        or delta.dtype.kind != "f"
        or not np.isfinite(delta).all()
        or delta[0].any()
        or delta[-REJOIN:].any()
    ):
        raise ValueError("Invalid wrist adjustment or transition")
    updated = recovery.follow.copy()
    updated[FIRST - FOLLOW :, JOINTS] += delta
    updated.flags.writeable = False
    result = replace(recovery, follow=updated)
    if hold:
        result = _apply_hold(result, motion, pitch)
    result.check(model)
    return result
