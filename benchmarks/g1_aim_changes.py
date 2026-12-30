"""Pair the first inverse epoch and ONNX on the same arena throws."""

from itertools import permutations

import numpy as np

from embodiedforge.basketball.finger_loads import PUSH, THRESHOLD_N
from embodiedforge.basketball.motion import STEPS
from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT

FPS = 50
MS = round(DT * 1000)
FIRST, STOP = 212, 284
PROBE = slice(PUSH[0] - FIRST, PUSH[1] - FIRST)


def changes(report):
    """Select both tails of the change in measured radial error.

    A shot can represent multiple extrema. Show it once and keep every
    reason. Never compare unpaired averages or replace a missing crossing.
    """
    entries = report["history"]
    n = len(report["trials"])
    if (
        n < 2
        or len(entries) < 2
        or entries[0]["epoch"] != 1
        or entries[-1]["epoch"] is not None
        or any(len(row["shots"]) != n for row in entries)
    ):
        raise ValueError("Expected the same trials in epoch 1 and ONNX")
    errors = 10 * np.asarray(
        [[s["radial_cm"] for s in row["shots"]] for row in entries], dtype=float
    )
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Missing descending crossing")
    for values, entry in zip(errors, entries, strict=True):
        summary = entry["summary"]
        if summary["crossings"] != n or not np.allclose(
            [values.mean(), values.max()],
            [summary["mean_mm"], summary["max_mm"]],
            atol=1e-10,
            rtol=0,
        ):
            raise ValueError("Trajectory errors differ from recorded summary")
    delta = errors[-1] - errors[0]
    labels = {}
    for j, label in (
        (errors[0].argmax(), "首轮偏差最大"),
        (delta.argmax(), "偏差增加最多" if delta.max() > 0 else "改善最少"),
        (delta.argmin(), "偏差减少最多" if delta.min() < 0 else "增加最少"),
        (errors[-1].argmax(), "部署偏差最大"),
    ):
        labels.setdefault(int(j), []).append(label)
    return dict(
        cases=[dict(index=j, reasons=tags) for j, tags in labels.items()],
        improved=int(np.sum(delta < 0)),
        worse=int(np.sum(delta > 0)),
        errors=errors.tolist(),
    )


def pressure(trace):
    """Index, middle and total guide-hand loads, all in command time."""
    if trace.ndim != 4 or trace.shape[1:] != (2, STOP - FIRST, 3):
        raise ValueError("Expected a 2 ms pressure trace for both policies")
    if not np.isfinite(trace).all() or (trace < 0).any():
        raise ValueError("Invalid measured pressure")
    pair = trace[:, :, PROBE, :2]
    return dict(
        min_n=pair.min((2, 3)).tolist(),
        duration_ms=(MS * (pair.min(-1) >= THRESHOLD_N).sum(-1)).tolist(),
        peak_n=pair.max((2, 3)).tolist(),
    )


def flight(release, report):
    """Account for the change in free-flight radial error in millimetres.

    Average over all orders of swapping the measured position, speed,
    elevation and bearing. These are kinematic contributions. A hybrid
    state does not imply that the corresponding motion is attainable.
    """
    if release.shape != (len(report["trials"]), 2, 6) or not np.isfinite(release).all():
        raise ValueError("Expected position and velocity at each release")
    pos, vel = release[..., :3], release[..., 3:]
    speed = np.linalg.norm(vel, axis=-1)
    elevation = np.arctan2(vel[..., 2], np.linalg.norm(vel[..., :2], axis=-1))
    bearing = np.arctan2(vel[..., 1], vel[..., 0])
    cache = {}

    def radial(mask):
        if mask not in cache:
            p, v, a, b = [
                q[:, (mask >> j) & 1]
                for j, q in enumerate((pos, speed, elevation, bearing))
            ]
            # Semi-implicit Euler uses the updated velocity to move the ball.
            w = v * np.sin(a) - DT * GRAVITY / 2
            disc = w * w + 2 * GRAVITY * (p[:, 2] - RIM_HEIGHT)
            if (w <= 0).any() or (disc <= 0).any():
                raise ValueError("Invalid hybrid trajectory")
            time = (w + np.sqrt(disc)) / GRAVITY
            reach = v * np.cos(a) * time
            xy = p[:, :2] + np.column_stack((reach * np.cos(b), reach * np.sin(b)))
            cache[mask] = 1000 * np.linalg.norm(xy, axis=1)
        return cache[mask]

    terms = np.zeros((len(release), 4))
    for order in permutations(range(4)):
        mask = 0
        for channel in order:
            more = mask | (1 << channel)
            terms[:, channel] += radial(more) - radial(mask)
            mask = more
    terms /= 24
    free = np.column_stack((radial(0), radial(15)))
    shots = [report["history"][j]["shots"] for j in (0, -1)]
    predicted = np.array([[s["free_radial_cm"] for s in row] for row in shots]).T * 10
    if not np.allclose(free, predicted, rtol=0, atol=1e-7):
        raise ValueError("Release differs from recorded free-flight error")
    measured = np.array([[s["radial_cm"] for s in row] for row in shots]).T * 10
    residual = np.diff(measured - free, axis=1)[:, 0]
    np.testing.assert_allclose(
        terms.sum(1) + residual, measured[:, 1] - measured[:, 0], rtol=0, atol=1e-7
    )
    return dict(
        speed=speed.tolist(),
        elevation=np.rad2deg(elevation).tolist(),
        yaw_delta=np.rad2deg(
            np.diff(np.unwrap(bearing, axis=1), axis=1)[:, 0]
        ).tolist(),
        terms=terms.tolist(),
        residual=residual.tolist(),
    )


def timeline(trial, pair, crosses, start):
    """Use the same command tick, camera and holds on both sides."""
    lag = trial["delay"]
    if len(crosses) != 2 or not 310 < min(crosses) <= max(crosses) < STEPS - lag:
        raise ValueError("Invalid crossing tick")
    release = min(round(s["release_s"] / DT) for s in pair) - lag
    focus = min(PUSH[1] - 1, release - 12)
    if focus < PUSH[0]:
        raise ValueError("Right hand released before the push")
    net = max(crosses)
    cursor = start
    segments = []
    for mode, ticks, hold, stop in (
        ("wide", range(0, FIRST, 10), 0, None),
        ("hand", range(FIRST, STOP), 55, focus),
        ("wide", range(STOP, min(crosses) - 68, 8), 0, None),
        ("net", range(min(crosses) - 68, min(STEPS - lag, net + 106), 2), 62, net),
    ):
        if not ticks:
            raise ValueError("Expected flight after release")
        if stop is not None:
            stop = min(ticks, key=lambda t: abs(t - stop))
        segments.append(
            dict(
                mode=mode,
                first=ticks.start,
                stop=ticks.stop,
                stride=ticks.step,
                start_frame=cursor,
                hold=hold,
                tick=stop,
                focus_frame=None if stop is None else cursor + ticks.index(stop),
            )
        )
        cursor += len(ticks) + hold
    return segments, cursor


def chapter(report, case, crosses, start):
    i = case["index"]
    pair = [report["history"][j]["shots"][i] for j in (0, -1)]
    segments, cursor = timeline(report["trials"][i], pair, crosses, start)
    return dict(
        **case, crosses=crosses, segments=segments, start_frame=start, end_frame=cursor
    )
