"""Calibrate a bounded right-arm response from the launch encoder readings.

The least squares fit uses training profiles only. The nominal 605 g
ball with a variation of 25 g defines the scale in the simulator. This is
a prediction of effective load, not a calibrated measurement of ball mass.
"""

import numpy as np
import torch
from g1_pad_trials import CENTER, DRIVE
from g1_substep_trials import SHOTS

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive import HANDOFF_LIMIT_RAD
from embodiedforge.basketball.wrist_clearance import PUSH_START, PUSH_STEPS


def fit(keys, rows):
    if (
        not keys
        or rows.shape != (len(keys), SHOTS)
        or any(
            k[2] not in ("train", "development") or k[-1] not in (2, 4) for k in keys
        )
        or len({(k[3], k[4], k[-1]) for k in keys}) != len(keys)
    ):
        raise ValueError("Unexpected load profile schedule")
    mask = np.repeat([k[2] == "train" for k in keys], SHOTS)
    if not mask.any():
        raise ValueError("Missing load training profiles")
    r = rows.ravel()
    raw = np.rint(r["angles"][mask].astype("f4") * 1.0e6).astype("f8")
    y = (r["dynamic"][mask] - CENTER) / DRIVE
    if not np.isfinite(raw).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite load inputs")
    center = raw.mean(0)
    x = np.column_stack((np.ones(len(raw)), (raw - center) * 0.001))
    w = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * 0.025, x.T @ y)
    return dict(center=center, w=w[:, 0].copy())


def estimate(regression, rows):
    x = np.rint(rows["angles"].astype("f4") * 1.0e6) - regression["center"]
    return x @ (regression["w"][1:] * 1.0e-3) + regression["w"][0]


def apply(regression, rows, light, heavy):
    gain = np.clip((estimate(regression, rows) + 0.1) / 0.75, 0.0, 1.0)
    return light + gain[..., None, None] * (heavy - light)


@torch.no_grad()
def install(actor, regression, light, heavy):
    center, w = regression["center"], regression["w"]
    waves = np.stack([light, heavy])
    if (
        center.shape != (grip.WIDTH,)
        or w.shape != (grip.WIDTH + 1,)
        or waves.shape != (2, PUSH_STEPS, 29)
        or np.any(waves[:, :, :PUSH_START])
        or np.any(waves[:, :, 26])
        or not all(
            a.dtype == np.float64 and np.isfinite(a).all() for a in [center, w, waves]
        )
    ):
        raise ValueError("Invalid finger pressure calibration")
    endpoints = actor.handoff_wave[
        :PUSH_STEPS, PUSH_START - 15 :
    ] + actor.base.new_tensor(waves[:, :, PUSH_START:])
    if endpoints.abs().max() > HANDOFF_LIMIT_RAD:
        raise ValueError("Pressure response exceeds the handoff bound")
    offset = (actor.center.flatten().double() * 1.0e6).round().cpu().numpy() - center
    params = w.copy()
    params[0] += (offset * 0.001) @ w[1:]
    g = actor.palm_feedback.avoidance
    g.enable_release()
    g.release.estimate.copy_(torch.tensor(params[:, None]))
    g.release.pulses.copy_(torch.tensor(waves[:, :, PUSH_START:]))
    g.validate()
