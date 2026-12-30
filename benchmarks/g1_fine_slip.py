"""Load and surface motion on the native clock of a delayed G1 throw.

The trajectory starts at the arrival of the first lift command. Keep both
the fixed evaluation interval and the part up to final separation. Sliding
is the integral of relative material speed. It is not the displacement of
the centre of a collision capsule or the net distance between two contacts.
"""

import numpy as np

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import PUSH, RISE, SUPPORT, THRESHOLD_N
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.scene import DT, SIDES

DIGITS = SUPPORT[:2]
RIGHT = SIDES.index("right")
METRICS = (
    "index_mm",
    "middle_mm",
    "lift_mm",
    "release_mm",
    "after_push_mm",
    "through_release_mm",
    "pair_loaded_ms",
    "share",
    "pair_peak_n",
    "speed_mm_s",
)


def signals(force, velocity, *, substeps):
    """Measure the right index and middle tips, in that order.

    Input shapes end in (native samples, 2) and (native samples, 2, 3).
    The path of the longer-travelling tip is selected *after* integration
    for each window. Window maxima therefore need not add. Share is the
    time integral of the weaker load divided by that of the combined load.
    It is zero with unilateral support and 0.5 for perfect load sharing.
    """
    if type(substeps) is not int or substeps not in (2, 4):
        raise ValueError("Expected a 1 or 0.5 ms physics step")
    force = np.asarray(force)
    velocity = np.asarray(velocity)
    count = (CUP_END - RISE.start) * substeps
    if (
        force.shape[-2:] != (count, 2)
        or not force.size
        or velocity.shape != (*force.shape, 3)
        or not np.isfinite(velocity).all()
        or not np.isfinite(force).all()
        or np.any(force < 0)
    ):
        raise ValueError(
            "Expected a complete lift, push and release for two fingertips"
        )
    ms = 1000 * DT / substeps
    cut = (PUSH[1] - RISE.start) * substeps
    split = (grip.START - RISE.start) * substeps
    loaded = force > THRESHOLD_N
    speed = np.linalg.norm(velocity, axis=-1)
    slip = np.where(loaded, speed, 0.0) * ms
    per_tip = slip[..., :cut, :].sum(axis=-2)
    pair = force[..., :cut, :]
    impulse = pair.sum(axis=(-2, -1))
    divisor = np.where(impulse > 0, impulse, 1.0)
    return dict(
        index_mm=per_tip[..., 0],
        middle_mm=per_tip[..., 1],
        lift_mm=slip[..., :split, :].sum(-2).max(-1),
        release_mm=slip[..., split:cut, :].sum(-2).max(-1),
        after_push_mm=slip[..., cut:, :].sum(-2).max(-1),
        through_release_mm=slip.sum(-2).max(-1),
        pair_loaded_ms=ms * loaded[..., :cut, :].all(-1).sum(-1),
        share=pair.min(-1).sum(-1) / divisor,
        pair_peak_n=pair.max(axis=(-2, -1)),
        speed_mm_s=1000 * (speed[..., :cut, :] * pair).sum(axis=(-2, -1)) / divisor,
    )


def samples(rep):
    """Decode the two tips from an incoming-state ONNX replay, excluding its idle queue."""
    from g1_support_sensors import tip_motion

    interval = rep.interval(RISE.start, CUP_END)
    force = rep.tips()[:, interval, RIGHT, :2]
    vel, gap = tip_motion(rep.model, rep.readings[:, interval])
    vel = vel[:, :, RIGHT, :2]
    gap = gap[:, :, RIGHT, :2]
    if np.any(gap[force > 1e-6] > 1e-8):
        raise ArithmeticError("A separated finger cannot carry load")
    return force, vel, gap


def measure(rep, scores, *, verify=False):
    """Require agreement with the original full replay and optionally with solver rows."""
    force, vel, _ = samples(rep)
    metrics = signals(force, vel, substeps=rep.factor)
    if scores.shape != (len(force),) or not np.array_equal(
        scores["queue"], rep.launch["lag"]
    ):
        raise ValueError("Mismatched queue or number of shots")
    longest = np.maximum(metrics["index_mm"], metrics["middle_mm"])
    for expected, measured in [
        ("pair_travel_mm", longest),
        ("pair_speed_mm_s", metrics["speed_mm_s"]),
        (
            "pair_missing_ms",
            (PUSH[1] - RISE.start) * DT * 1000 - metrics["pair_loaded_ms"],
        ),
    ]:
        np.testing.assert_allclose(
            measured, scores[expected], rtol=0, atol=1e-10, err_msg=expected
        )
    if verify:
        from g1_pickup_slip import verify_contact

        w = rep.interval(RISE.start, CUP_END)
        metrics["max_speed_error_m_s"] = np.array(
            [
                max(
                    verify_contact(
                        rep.model,
                        rep.states[i, w],
                        rep.actions[i, w],
                        RIGHT,
                        j,
                        force[i, :, j],
                        vel[i, :, j],
                    )
                    for j in range(2)
                )
                for i in range(len(force))
            ]
        )
    out = np.empty(len(force), dtype=[(key, "<f8") for key in metrics])
    for k, v in metrics.items():
        if v.shape != scores.shape or not np.isfinite(v).all():
            raise ArithmeticError(f"Invalid finger measurement {k}")
        out[k] = v
    return out
