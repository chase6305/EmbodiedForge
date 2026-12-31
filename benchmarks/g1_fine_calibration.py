"""Fit the two encoder corrections for each simulated G1 pickup pulse.

The projection at tick 132 sees eight windows. Fit the launch projection
only after replaying the corrected lift. Both regressions use readings
from the same resets and original encoder noise as the frozen teacher.
"""

import g1_fine_grip_cases as cases
import numpy as np
import torch
from g1_ball_trials import deployed_lift, unpack
from g1_contact_trials import trial_model

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.wrist_clearance import (
    ARM,
    DELAY_START,
    DELAY_STOP,
    SUPPORT,
    WRIST,
    DelayedPickup,
)

RIDGE = {"delay": 0.5, "pressure": 0.45, "near": 0.4}


def codes(x):
    """Use the observed float32 port, including rounding half steps."""
    return np.rint(np.asarray(x, dtype=np.float32) * np.float32(1e6)).astype(np.float64)


@torch.no_grad()
def gains(actor, measured, mode):
    """The gates share the 30 values available before tick 44."""
    if mode not in RIDGE or measured.ndim != 2 or measured.shape[1] < SUPPORT.width:
        raise ValueError("Expected pickup readings")
    palm = actor.palm_feedback
    gate = palm.avoidance
    x = torch.from_numpy(codes(measured[:, : SUPPORT.width]))
    raw = (x - palm.reference_codes[:, : SUPPORT.width]) * grip.RESOLUTION_RAD
    queue = gate.queue_ticks(raw)
    g = DelayedPickup.gain(queue)
    if mode == "pressure":
        g = DelayedPickup.pressure_gain(g, gate.initial(raw * 1000.0)[:, :1])
    elif mode == "near":
        g = DelayedPickup.near_gain(queue, gate.initial(raw * 1000.0)[:, :1])
    return g.numpy().ravel()


def projection(measured, base, amp, center, ridge):
    """Ridge regression in milliradians on integer encoder readings."""
    n, width = measured.shape
    if (
        not n
        or width not in (grip.EARLY_WIDTH, grip.WIDTH)
        or base.shape != measured.shape
        or amp.shape != (n,)
        or center.shape != (grip.WIDTH,)
        or not np.isfinite(ridge)
        or ridge <= 0
        or not np.isfinite(amp).all()
        or amp.min() <= 0
        or amp.max() > 1
        or not np.array_equal(measured[:, : WRIST.width], base[:, : WRIST.width])
        or any(
            not np.isfinite(x).all() or not np.array_equal(x, np.rint(x))
            for x in (measured, base, center)
        )
    ):
        raise ValueError("Invalid paired encoder readings")
    v = (measured - center[:width]) * 0.001
    y = (measured[:, WRIST.width :] - base[:, WRIST.width :]) * 0.001
    z = np.column_stack((np.full((n, 1), 50.0), v)) * amp[:, None]
    reg = np.eye(z.shape[1]) * ridge
    reg[0, 0] = 1.0e-8
    w = np.linalg.solve(reg + z.T @ z, z.T @ y)
    w[0] *= 50
    return w


def predict(angles, w, amp, center):
    """Simulate the two quantizers in the observation pathway."""
    code = codes(angles)
    d = amp * (w[0] + ((code - center[: len(angles)]) * 0.001) @ w[1:])
    dx = code[WRIST.width :] - np.clip(d, -3.0, 3.0) * 1000.0
    return np.r_[angles[: WRIST.width], codes(dx * 1e-6) * 1e-6]


class Perturbed:
    """Collect paired readings for training, before exporting the new policy."""

    def __init__(self, teacher, pulse, center, readings, amp):
        self.teacher, self.pulse, self.center = teacher, pulse, center
        self.lift = None
        self.prefix = {}
        for x, a in zip(readings, amp, strict=True):
            sig = x[: SUPPORT.width].tobytes()
            if abs(self.prefix.setdefault(sig, a) - a) > 1e-12:
                raise ValueError("Inconsistent gain for identical encoder readings")

    def __getattr__(self, name):
        return getattr(self.teacher, name)

    def amount(self, x):
        return self.prefix[codes(x[: SUPPORT.width]).tobytes()]

    def support_action(self, x):
        a = self.teacher.support_action(x)
        start = DELAY_START - SUPPORT.start
        a[start : start + len(self.pulse)] += self.amount(x) * self.pulse
        return a

    def early_action(self, x):
        if self.lift is not None:
            x = predict(x, self.lift, self.amount(x), self.center)
        return self.teacher.early_action(x)


def measure(xml, items, teacher, pool):
    """Replay independently with the same command and integration clocks."""

    def one(pair):
        key, slots = pair
        f = key[-1]
        t, noise = cases.hold.hr.subset(cases.trial(key), slots)
        m = trial_model(xml, unpack(t.dynamics), t.shift)
        initial, base = _initial(m, t.positions)
        m.opt.timestep = DT / f
        return deployed_lift(
            m,
            initial,
            base,
            t.delay,
            teacher,
            sigma=t.sigma,
            seed=t.seed,
            substeps=f,
            noise=noise,
        )[0]

    return np.concatenate(list(pool.map(one, items)))


def alignment(xml, items, teacher, actor, pool, mode, pulse, data, remeasure):
    """Fit from recorded codes or verify them on freshly simulated resets."""
    center = actor.palm_feedback.reference_codes.numpy().ravel()
    n = sum(len(js) for _, js in items)
    base, delta, amp = (data[k] for k in ("base", "delta", "amp"))
    if (
        base.dtype != np.int32
        or delta.dtype != np.int16
        or base.shape != (n, grip.WIDTH)
        or delta.shape != base.shape
        or amp.dtype != np.float64
        or amp.shape != (n,)
    ):
        raise ValueError("Invalid calibration arrays")
    base = base.astype(np.float64)
    changed = base + delta
    np.testing.assert_allclose(amp, gains(actor, base * 1e-6, mode), rtol=0, atol=1e-11)
    w = grip.EARLY_WIDTH
    if remeasure:
        baseline = codes(measure(xml, items, teacher, pool))
        np.testing.assert_array_equal(base, baseline)
        controls = Perturbed(teacher, pulse, center, baseline, amp)
        first = codes(measure(xml, items, controls, pool))[:, :w]
        np.testing.assert_array_equal(first, changed[:, :w])
        base = baseline
    else:
        first = changed[:, :w]
    early = projection(first, base[:, :w], amp, center, RIDGE[mode])
    if remeasure:
        controls.lift = early
        second = codes(measure(xml, items, controls, pool))
        np.testing.assert_array_equal(second, changed)
    else:
        second = changed
    launch = projection(second, base, amp, center, RIDGE[mode])
    return early, launch


@torch.no_grad()
def install(actor, mode, pulse, early, launch):
    """Add only arm corrections. Validate the physical bounds on the full actor."""
    gate = actor.palm_feedback.avoidance
    if (
        mode not in RIDGE
        or pulse.shape != (DELAY_STOP - DELAY_START, 29)
        or pulse[:, :ARM].any()
        or early.shape != (1 + grip.EARLY_WIDTH, grip.EARLY_WIDTH - WRIST.width)
        or launch.shape != (1 + grip.WIDTH, grip.WIDTH - WRIST.width)
        or any(
            w.dtype != np.float64 or not np.isfinite(w).all()
            for w in (pulse, early, launch)
        )
    ):
        raise ValueError("Invalid pickup pulse or calibration")
    if mode == "delay":
        if gate.delayed is not None:
            raise ValueError("Pickup already installed")
        gate.enable_delayed()
        target = gate.delayed
    else:
        if gate.delayed is None or getattr(gate.delayed, mode) is not None:
            raise ValueError("Expected a long-queue pickup and an unused pulse")
        if mode == "pressure":
            gate.delayed.enable_pressure()
        else:
            gate.delayed.enable_near()
        target = getattr(gate.delayed, mode)
    target.pulse.copy_(torch.from_numpy(pulse[:, ARM:]))
    target.lift.copy_(torch.from_numpy(early))
    target.launch.copy_(torch.from_numpy(launch))
    actor.palm_feedback.validate()
