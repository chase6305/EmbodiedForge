"""Check and integrate actual ball-on-fingertip motion in a G1 simulation."""

import mujoco as mj
import numpy as np

from .finger_loads import LIFT, PUSH, SUPPORT, THRESHOLD_N, longest_ms
from .hand_geometry import PATCHES, contact_name, region
from .hand_geometry import TIPS as DISTAL
from .scene import DT, SIDES

TIPS = [list(PATCHES).index(name) for name in SUPPORT]
CORE = slice(65, 140)
WINDOWS = {"lift": LIFT, "middle": CORE, "push": slice(*PUSH)}


def velocities(
    model,
    states,
    commands,
    loads,
    *,
    delay=0,
    patches=None,
    steps=PUSH[1],
    parts=SUPPORT,
):
    """Return normal force, ball-on-tip tangent velocity and friction usage.

    Load arrays and incoming poses are on the simulation clock. Output
    starts when command zero reaches the motors. Use a rigid court model
    on the recorded states to avoid replaying the net. Verify normal
    forces against the original run before reducing any time series.
    """
    if (
        type(steps) is not int
        or steps <= 0
        or not parts
        or len(set(parts)) != len(parts)
        or any(name not in DISTAL for name in parts)
    ):
        raise ValueError("Expected distinct fingertip patches and a positive duration")
    tips = [tuple(PATCHES).index(name) for name in parts]
    stop = steps + delay
    if (
        type(delay) is not int
        or delay < 0
        or model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        or model.opt.timestep != DT
        or model.nflex
        or states.shape[1:] != (model.nq + model.nv,)
        or commands.shape[1:] != (model.nu,)
        or min(len(states), len(commands), len(loads)) < stop
    ):
        raise ValueError("Expected an elliptic rigid G1 model and full incoming states")
    data = mj.MjData(model)
    ball = model.geom("ball").id
    lookup = {
        model.geom(contact_name(side, part)).id: (i, j)
        for i, side in enumerate(SIDES)
        for j, part in enumerate(PATCHES)
    }
    normal = np.zeros((steps, len(SIDES), len(PATCHES)))
    slide = np.zeros((steps, len(SIDES), len(tips), 3))
    ratio = np.zeros(slide.shape[:-1])
    force = np.empty(6)
    jac = np.empty((2, 3, model.nv))
    worst = 0.0
    for t in range(steps):
        step = t + delay
        data.qpos[:] = states[step, : model.nq]
        data.qvel[:] = states[step, model.nq :]
        data.ctrl[:] = commands[step]
        mj.mj_forward(model, data)
        if data.warning.number.any():
            raise ArithmeticError("Unstable contact reconstruction")
        for j, c in enumerate(data.contact):
            a, b = c.geom
            pad = a + b - ball
            first = c.efc_address
            if first < 0 or ball not in (a, b) or pad not in lookup:
                continue
            mj.mj_contactForce(model, data, j, force)
            if force[0] <= 1e-6:
                continue
            side, part = lookup[pad]
            normal[t, side, part] += force[0]
            if part not in tips:
                continue
            if (
                c.dim < 3
                or normal[t, side, part] != force[0]
                or np.min(c.friction[:2]) <= 0
            ):
                raise ValueError("Expected one frictional contact per fingertip")
            frame = c.frame.reshape(3, 3)
            rel = data.efc_vel[first : first + 3]
            for out, geom in zip(jac, (a, b), strict=True):
                mj.mj_jac(model, data, out, None, c.pos, model.geom_bodyid[geom])
            measured = frame @ ((jac[1] - jac[0]) @ data.qvel)
            worst = max(worst, float(np.max(abs(measured - rel))))
            k = tips.index(part)
            slide[t, side, k] = (1 if b == ball else -1) * (frame[1:].T @ rel[1:])
            ratio[t, side, k] = np.linalg.norm(force[1:3] / c.friction[:2]) / force[0]
    if not (worst < 1e-9 and np.isfinite(slide).all() and ratio.max() <= 1 + 1e-6):
        raise ArithmeticError("Inconsistent contact point velocity or friction cone")
    if patches is not None:
        np.testing.assert_allclose(normal, patches[delay:stop], atol=3e-6, rtol=2e-6)
    grouped = np.zeros_like(loads[delay:stop], dtype=float)
    for j, name in enumerate(PATCHES):
        grouped[:, :, region(name)] += normal[:, :, j]
    np.testing.assert_allclose(grouped, loads[delay:stop], atol=3e-6, rtol=2e-6)
    return normal[:, :, tips], slide, ratio, worst


def path_stats(normal, slide):
    """Per-trial statistics over the same incoming time interval as the hold."""
    if (
        normal.shape[-3:] != (LIFT.stop - LIFT.start, len(SIDES), len(TIPS))
        or slide.shape != (*normal.shape, 3)
        or not np.isfinite(normal).all()
        or not np.isfinite(slide).all()
        or np.any(normal < 0)
    ):
        raise ValueError("Expected a full pickup force and velocity history")
    loaded = normal > THRESHOLD_N
    axes = (-3, -2, -1)
    n = loaded.sum(axis=axes)
    if np.any(n == 0):
        raise ValueError("Cannot report sliding without any loaded tips")
    speed = np.linalg.norm(slide, axis=-1) * 1000.0
    active = speed * loaded
    load = normal * loaded
    return {
        "loaded_tip_samples": n,
        "sliding_mean_mm_s": active.sum(axis=axes) / n,
        "sliding_weighted_mm_s": (active * load).sum(axis=axes) / load.sum(axis=axes),
        "sliding_peak_mm_s": active.max(axis=axes),
        "longest_tip_path_mm": (DT * active.sum(axis=-3)).max(axis=(-2, -1)),
    }


def metrics(normal, slide, ratio):
    """Integrate speed, not displacement. An unloaded tip has no mean speed."""
    if (
        slide.shape != (*normal.shape, 3)
        or ratio.shape != normal.shape
        or normal.ndim != 3
        or normal.shape[1:] != (len(SIDES), len(TIPS))
        or not normal.size
        or not np.isfinite(normal).all()
        or not np.isfinite(slide).all()
        or not np.isfinite(ratio).all()
        or (normal < 0).any()
        or (ratio < 0).any()
    ):
        raise ValueError("Expected six measured contact series")
    active = normal > THRESHOLD_N
    speed = np.linalg.norm(slide, axis=-1) * 1000.0

    def stats(v, n, x, ok):
        values = v[ok]
        return dict(
            loaded_samples=int(ok.sum()),
            path_mm=float(values.sum() * DT),
            near_limit_samples=int(np.count_nonzero(x[ok] >= 0.99)),
            mean_mm_s=float(values.mean()) if len(values) else None,
            weighted_mm_s=float(np.average(values, weights=n[ok]))
            if len(values)
            else None,
            peak_mm_s=float(values.max()) if len(values) else None,
        )

    return dict(
        six_longest_ms=float(longest_ms(active.all((1, 2)))),
        combined=stats(speed, normal, ratio, active),
        fingers={
            f"{side}_{tip}": stats(
                speed[:, i, j], normal[:, i, j], ratio[:, i, j], active[:, i, j]
            )
            for i, side in enumerate(SIDES)
            for j, tip in enumerate(SUPPORT)
        },
    )
