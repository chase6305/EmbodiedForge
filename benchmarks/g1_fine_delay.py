"""Differentiate bounded pickup corrections on the physical G1 clocks.

Start each world at the arrival of command 44. Penalize housing contact
using the actual wrist triangles, preserve the six-tip support interval,
and protect the shooting fingers into the lift. The encoder readouts
are sampled on the original motor grid even at 2 or 4 physics substeps.
"""

import g1_fine_grip_apg as apg
import g1_fine_lift as lift
import g1_shell_loss as shell
import numpy as np
from g1_fine_traction import symmetric
from g1_rise_loss import drive_demand
from scipy.interpolate import BSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.wrist_clearance import DELAY_START, DELAY_STOP, WIDTH

STEPS = DELAY_STOP - DELAY_START
MODES = ("delay", "pressure", "near")
SHELL_BANDS = (
    (0.00031, 1.5e-6),
    (0.000195, 3.1e-7),
    (0.000132, 8.0e-8),
    (0.000082, 1.7e-8),
    (0.000036, 5.2e-9),
)
WRIST_GOALS = (
    (0.46, 0.0013, 0.48),
    (0.253, 0.00016, 0.36),
    (0.175, 0.000025, 0.27),
    (0.137, 0.000005, 0.207),
)
PRESSURE_GOALS = (
    (0.32, 0.0023, 0.48),
    (0.22, 0.00031, 0.36),
    (0.161, 0.000045, 0.27),
    (0.132, 0.000007, 0.207),
)


def wrist_basis():
    """One smooth basis per arm drive. The endpoints have zero amplitude."""
    kin = []
    for j in range(15, 29):
        t = (
            [0] * 4
            + [
                3,
                6,
                9,
                12,
                15,
                18,
                21,
                25,
                28,
                32,
                37,
                42,
                47,
                53,
                57,
                61,
                65,
                70,
                75,
                81,
                88,
                95,
                101,
                109,
                115,
            ]
            + [120] * 4
            if j in (20, 21, 27, 28)
            else [0] * 4
            + [4, 8, 12, 16, 21, 27, 34, 41, 48, 56, 62, 69, 76, 84, 93, 100, 106, 113]
            + [120] * 4
        )
        y = BSpline(t, np.eye(len(t) - 4), 3)(np.arange(121))[:, 1:-1]
        out = np.zeros((STEPS, 29, y.shape[1]))
        out[:121, j] = y
        kin.append(out)
    return np.concatenate(kin, axis=-1)


def pressure_basis():
    """The later pulse holds the first three encoder windows unchanged."""
    kin = []
    for j in (15, 18, 19, 20, 21, 22, 25, 26, 27, 28):
        t = (
            [0] * 4
            + [6, 12, 18, 24, 30, 36, 42, 49, 56, 64, 72, 78, 85, 92, 99]
            + [106] * 4
        )
        y = BSpline(t, np.eye(len(t) - 4), 3)(np.arange(107))[:, 1:-1]
        out = np.zeros((STEPS, 29, y.shape[1]))
        out[12:119, j] = y
        kin.append(out)
    return np.concatenate(kin, axis=-1)


class Wrist(apg.Pickup):
    pressure = False
    goals = WRIST_GOALS

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        m = self.sim.model
        sh = shell.add(
            cost,
            self.meshes,
            m,
            s,
            dx,
            f,
            bands=SHELL_BANDS,
            anticipate=(0.00076, 0.00077),
        )
        tip = c.tip_normal_n[self.part]
        dt = dc.tip_normal_n[self.part]
        push = (grip.LIFT.start - DELAY_START) * f
        p = c.tip_normal_n[push:, 1, :2]
        dp = dc.tip_normal_n[push:, 1, :2]
        for z, tan in ((tip, dt), (p, dp)):
            for level, sigma, margin in self.goals:
                cost.hinge(level - z, sigma, -tan, margin)
        cost.hinge(0.00035 - c.housing_m, 1.32e-6, -dc.housing_m, 0.0006)
        cost.hinge(0.000218 - c.housing_m, 3.6e-7, -dc.housing_m, 0.00045)
        cost.hinge(c.tip_normal_n - 23.0, 0.018, dc.tip_normal_n, 4.0)
        cost.add(
            c.tip_normal_n - self.nom.tip_normal_n,
            0.018 if self.pressure else 0.054,
            dc.tip_normal_n,
        )
        cost.hinge(12.0 - c.foot_n, 0.086, -dc.foot_n, 9.0)
        a, b = drive_demand(m, s, dx, u, du)
        cost.limit(a, 0.955, 0.000071, b, 0.075)
        cost.limit(a, 0.977, 0.0000072, b, 0.05)
        cost.limit(a, 0.987, 0.0000014, b, 0.045)
        old = self.old
        limit = m.actuator_forcerange[:, 1]
        nom = (old.steps[:, 84:113] - old.states[:-1, 7:36]) * m.actuator_gainprm[
            :, 0
        ] / limit + old.states[:-1, 49:78] * m.actuator_biasprm[:, 2] / limit
        cost.limit(a, np.maximum(0.904, abs(nom) + 0.014), 0.000135, b, 0.09)
        cost.limit(a, np.maximum(0.945, abs(nom) + 0.008), 0.000017, b, 0.079)
        diff = s - old.states
        for sl, width, t in (
            (slice(0, 7), 0.00023, 3.0e-7),
            (slice(7, 22), 0.0004, 5.5e-7),
            (slice(22, 36), 0.0018, 4.7e-7),
            (slice(36, 39), 0.00029, 1.2e-7),
            (slice(43, 49), 0.035, 2.7e-5),
            (slice(49, 78), 0.34, 4.0e-5),
            (slice(78, 81), 0.037, 8.8e-6),
            (slice(81, 84), 1.0, 0.00036),
        ):
            cost.add(diff[:, sl], width, dx[:, sl])
            cost.add(diff[-1, sl], t, dx[-1, sl])
        z = []
        J = []
        # Windows are numbered by the actual reading, not the command in the queue.
        for lo in range(grip.WRIST.readout + 1, DELAY_STOP + 10, grip.SAMPLES):
            k = np.arange(lo, lo + grip.SAMPLES) - self.lag - DELAY_START
            k = k[(k >= 0) & (k < STEPS)] * f
            if not len(k):
                continue
            z.append(diff[k, 21:36].sum(0) / grip.SAMPLES)
            J.append(dx[k, 21:36].sum(0) / grip.SAMPLES)
        z, J = np.stack(z), np.stack(J)
        if self.pressure:
            cost.add(z, 1.7e-7, J)
            symmetric(cost, z, 0.000082, 4.3e-8, J)
        else:
            cost.add(z, 1.35e-6, J)
            symmetric(cost, z, 0.00075, 5.1e-7, J)
        return dict(
            max_effort=abs(a).max(),
            min_force=min(tip.min(), p.min()),
            min_six=tip.min(),
            min_pair=p.min(),
            min_guard=c.housing_m.min() * 1e3,
            min_shell=sh,
            max_drift=abs(z).max() * 1e6,
        )


class Pressure(Wrist):
    pressure = True
    goals = PRESSURE_GOALS


class SupportPressure(Pressure):
    """Hold a margin above the six-finger threshold on a wider approach."""

    goals = PRESSURE_GOALS + (
        (0.173, 5.45e-6, 0.207),
        (0.157, 1.79e-6, 0.194),
        (0.143, 8.62e-7, 0.167),
    )


def evaluate(pool, shots, z, initial, linear, B):
    w = B @ z
    J = B if linear else B[..., :0]
    c, info = lift.evaluate(pool, shots, z, initial, linear, B)
    a = w[:, 15:] + initial
    if shots[0].pressure:
        symmetric(c, a, 0.0062, 6.0e-7, J[:, 15:])
        smooth = [(1, 0.003, 1.15e-6), (2, 0.002, 1.4e-6)]
    else:
        symmetric(c, a, 0.032, 8.0e-7, J[:, 15:])
        smooth = [(1, 0.014, 2.1e-6), (2, 0.010, 2.55e-6)]
    for order, limit, scale in smooth:
        symmetric(
            c,
            np.diff(w[:, 15:], n=order, axis=0),
            limit,
            scale,
            np.diff(J[:, 15:], n=order, axis=0),
        )
    info.update(loss=c.loss / len(shots), slew=abs(np.diff(a, axis=0)).max())
    return c, info


WRIST_STEPS = 12
RESERVE_STEPS = 3


class Reserve(Wrist):
    """Reduce the right wrist yaw request before the second pickup peak."""

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        stats = super().clearance(cost, s, dx, u, du, c, dc, f)
        demand, slope = drive_demand(self.sim.model, s, dx, u, du)
        t = np.arange(len(demand)) / f + DELAY_START
        reserve = np.clip((9.5 - abs(t - 88.5)) / 7.5, 0.0, 1.0)
        ceiling = 0.986 - 0.18 * reserve
        cost.limit(demand[:, 28], ceiling, 0.0000022, slope[:, 28], 0.14)
        cost.limit(demand[:, 28], ceiling + 0.031, 0.00000075, slope[:, 28], 0.12)
        stats["max_request"] = abs(demand[reserve > 0.91, 28]).max()
        stats["max_shortfall"] = max(0.0, (abs(demand[:, 28]) - ceiling).max())
        return stats


def reserve_basis():
    """Change only arm commands near the wrist peak. Leave both ends untouched."""
    frames = np.arange(STEPS) + DELAY_START
    blocks = []
    for drive in (20, 21, 22, 23, 24, 25, 27, 28):
        centers = list(range(71, 112, 4 if drive in (27, 28) else 7))
        knots = [63] * 4 + centers + [121] * 4
        cols = BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)(frames)[
            :, 2:-2
        ]
        block = np.zeros((STEPS, 29, cols.shape[-1]))
        block[:, drive] = np.nan_to_num(cols)
        blocks.append(block)
    return np.concatenate(blocks, axis=-1)


class PickupReserve(Reserve):
    """Smooth the initial rise in guide-wrist demand."""

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        stats = super().clearance(cost, s, dx, u, du, c, dc, f)
        z, j = drive_demand(self.sim.model, s, dx, u, du)
        t = np.arange(len(z)) / f + DELAY_START
        rise = np.clip((4.75 - abs(t - 47.0)) / 3.0, 0.0, 1.0)
        ceiling = 0.981 - 0.081 * rise
        cost.limit(z[:, 21], ceiling, 1.5e-6, j[:, 21], 0.104)
        cost.limit(z[:, 21], ceiling + 0.010, 6.8e-7, j[:, 21], 0.096)
        stats["max_rise"] = abs(z[rise > 0.99, 21]).max()
        return stats


def rise_basis():
    """Confine the adjustment to the guide arm as the delay pulse engages."""
    frames = np.arange(STEPS) + DELAY_START
    blocks = []
    for drive in (18, 19, 20, 21):
        mid = [46, 47, 48, 50, 52, 55, 59] if drive == 21 else [47, 50, 54, 59]
        knots = [44] * 4 + mid + [64] * 4
        cols = BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)(frames)[
            :, 1:-2
        ]
        block = np.zeros((STEPS, 29, cols.shape[-1]))
        block[:, drive] = np.nan_to_num(cols)
        blocks.append(block)
    return np.concatenate(blocks, axis=-1)


class ShellReserve(PickupReserve):
    """Retain extra space for uncertainty of the casing near the ball."""

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        stats = super().clearance(cost, s, dx, u, du, c, dc, f)
        shell.add(
            cost,
            self.meshes,
            self.sim.model,
            s,
            dx,
            f,
            bands=(
                (0.000286, 3.70e-8),
                (0.000226, 1.58e-8),
                (0.000194, 5.8e-9),
                (0.000167, 2.74e-9),
            ),
            anticipate=(0.00066, 0.00078),
        )
        return stats


def shell_basis():
    """Reclaim wrist room between the first torque peak and the lift."""
    frames = np.arange(STEPS) + DELAY_START
    blocks = []
    for drive in (18, 19, 20, 21, 22, 23, 25, 26, 27, 28):
        knots = (
            [52] * 4
            + list(range(58, 119, 4 if drive in (20, 21, 27, 28) else 7))
            + [125] * 4
        )
        cols = BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)(frames)[
            :, 2:-2
        ]
        block = np.zeros((STEPS, 29, cols.shape[-1]))
        block[:, drive] = np.nan_to_num(cols)
        blocks.append(block)
    return np.concatenate(blocks, axis=-1)


class ApproachReserve(ShellReserve):
    """Protect both wrist drives when the avoidance command picks up speed."""

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        stats = super().clearance(cost, s, dx, u, du, c, dc, f)
        z, j = drive_demand(self.sim.model, s, dx, u, du)
        t = np.arange(len(z)) / f + DELAY_START
        band = np.clip((6.25 - abs(t - 57.25)) / 4.0, 0.0, 1.0)
        for motor, margin in ((21, 0.113), (28, 0.17)):
            bound = 0.985 - margin * band
            cost.limit(z[:, motor], bound, 1.58e-6, j[:, motor], 0.093)
            cost.limit(z[:, motor], bound + 0.019, 5.6e-7, j[:, motor], 0.12)
            stats[f"max_approach_{motor}"] = abs(z[band > 0.99, motor]).max()
        return stats


def approach_basis():
    """Avoid changing the earlier contact and later reach directly."""
    frames = np.arange(STEPS) + DELAY_START
    chunks = []
    for motor in (18, 20, 21, 25, 27, 28):
        mid = (
            [51, 53, 55, 56, 57, 58, 59, 60, 62, 65, 69]
            if motor in (21, 28)
            else [51, 54, 57, 60, 63, 67]
        )
        knots = [48] * 4 + mid + [74] * 4
        cols = BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)(frames)[
            :, 2:-2
        ]
        block = np.zeros((STEPS, 29, cols.shape[-1]))
        block[:, motor] = np.nan_to_num(cols)
        chunks.append(block)
    return np.concatenate(chunks, axis=-1)


class RingReserve(ApproachReserve):
    """Retain support as the guide hand rotates under the rising ball."""

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        stats = super().clearance(cost, s, dx, u, du, c, dc, f)
        t = np.arange(len(u)) / f + DELAY_START
        band = np.clip((7.5 - abs(t - 112.0)) / 4.5, 0.0, 1.0)
        ring = c.tip_normal_n[:, 0, 2]
        slope = dc.tip_normal_n[:, 0, 2]
        for floor, width in ((0.59, 4.1e-6), (0.51, 1.25e-6), (0.435, 5.9e-7)):
            cost.hinge(floor * band - ring, width, -slope, 0.23)
        tip = c.tip_normal_n[self.part]
        jac = dc.tip_normal_n[self.part]
        cost.hinge(0.145 - tip, 1.8e-6, -jac, 0.22)
        cost.hinge(0.131 - tip, 7.2e-7, -jac, 0.18)
        stats["min_guide_ring"] = ring[band > 0.99].min()
        return stats


def ring_basis():
    """Adjust the support transition between wrist avoidance and lift."""
    frames = np.arange(STEPS) + DELAY_START
    blocks = []
    for motor in (18, 19, 20, 21, 25, 27, 28):
        mid = (
            [102, 105, 108, 110, 112, 114, 116, 119, 123]
            if motor in (20, 21)
            else [102, 106, 110, 114, 118, 123]
        )
        knots = [98] * 4 + mid + [128] * 4
        cols = BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)(frames)[
            :, 2:-2
        ]
        block = np.zeros((STEPS, 29, cols.shape[-1]))
        block[:, motor] = np.nan_to_num(cols)
        blocks.append(block)
    return np.concatenate(blocks, axis=-1)


class WristLoadReserve(RingReserve):
    """Keep load headroom on both yaw drives across the entire pickup."""

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        stats = super().clearance(cost, s, dx, u, du, c, dc, f)
        torque, jac = drive_demand(self.sim.model, s, dx, u, du)
        t = np.arange(len(torque)) / f + DELAY_START
        for motor, mid, half, guard in (
            (28, 67.0, 12.0, 0.082),
            (21, 88.0, 11.0, 0.112),
        ):
            mask = np.clip((half - abs(t - mid)) / 6.0, 0.0, 1.0)
            width = np.clip((26.0 - abs(t - 78.0)) / 8.0, 0.0, 1.0)
            ceiling = 0.98 - 0.044 * width - guard * mask
            a = torque[:, motor]
            j = jac[:, motor]
            cost.limit(a, ceiling, 1.79e-6, j, 0.114)
            cost.limit(a, ceiling + 0.027, 7.1e-7, j, 0.099)
            stats[f"max_turn_{motor}"] = abs(a[mask > 0.87]).max()
        tip = c.tip_normal_n[self.part]
        dt = dc.tip_normal_n[self.part]
        cost.hinge(0.123 - tip, 3.4e-7, -dt, 0.15)
        cost.hinge(0.118 - tip, 1.35e-7, -dt, 0.12)
        return stats


def load_basis():
    """Change only the approach and rotation, fading to zero before the lift."""
    frames = np.arange(STEPS) + DELAY_START
    blocks = []
    for motor in (18, 20, 21, 25, 27, 28):
        if motor == 28:
            mid = [61, 62, 64, 65, 66, 67, 68, 69, 70, 72, 75, 79, 83, 88, 94, 99]
        elif motor == 21:
            mid = [61, 65, 69, 74, 79, 82, 84, 86, 87, 88, 89, 90, 91, 92, 94, 97, 100]
        else:
            mid = [61, 66, 71, 76, 81, 86, 91, 96, 101]
        knots = [60] * 4 + mid + [106] * 4
        cols = BSpline(knots, np.eye(len(knots) - 4), 3, extrapolate=False)(frames)[
            :, 2:-2
        ]
        block = np.zeros((STEPS, 29, cols.shape[-1]))
        block[:, motor] = np.nan_to_num(cols)
        blocks.append(block)
    return np.concatenate(blocks, axis=-1)


REFINEMENTS = (
    (WRIST_STEPS, Reserve, reserve_basis),
    (WRIST_STEPS + RESERVE_STEPS, PickupReserve, rise_basis),
    (WRIST_STEPS + RESERVE_STEPS + 1, ShellReserve, shell_basis),
    (WRIST_STEPS + RESERVE_STEPS + 4, ApproachReserve, approach_basis),
    (WRIST_STEPS + RESERVE_STEPS + 7, RingReserve, ring_basis),
    (WRIST_STEPS + RESERVE_STEPS + 10, WristLoadReserve, load_basis),
)
MAX_STEPS = {"delay": REFINEMENTS[-1][0] + 2, "pressure": 16, "near": 16}


def reserve_evaluation(pool, shots, pulse, J, initial):
    """Score the current physical correction, optionally with its Jacobian."""
    values = []
    cost = apg.Local(J.shape[-1])
    for c, info, _ in lift.contact_results(pool, lambda w: w.run(pulse, J), shots):
        values.append(info)
        cost.add_world(c)
    a = pulse[:, 15:]
    symmetric(cost, a, 0.032, 8.0e-7, J[:, 15:])
    for order, limit, scale in [(1, 0.014, 2.1e-6), (2, 0.010, 2.55e-6)]:
        symmetric(
            cost,
            np.diff(a, n=order, axis=0),
            limit,
            scale,
            np.diff(J[:, 15:], n=order, axis=0),
        )
    for i, scale in enumerate((0.00064, 0.0004, 0.00021)):
        cost.add(
            np.diff(a - initial, n=i, axis=0),
            scale / np.sqrt(len(shots)),
            np.diff(J[:, 15:], n=i, axis=0),
        )
    s = {
        k: float(getattr(np, k.split("_")[0])([a[k] for a in values]))
        for k in values[0]
    }
    s.update(
        loss=cost.loss / len(shots),
        sat=sum(int(a["max_effort"] >= 1) for a in values),
        weak=sum(int(a["min_force"] <= 0.1) for a in values),
        max_w=abs(pulse).max(),
        limit=abs(a).max(),
        slew=abs(np.diff(a, axis=0)).max(),
    )
    return cost, s


def refine_reserve(pool, shots, result, steps, start, basis):
    """Refit a smaller local basis once the wrist is clear of the ball."""
    hist, snapshots, checks = result
    if len(snapshots) != start + 1:
        raise ArithmeticError("Incomplete wrist initialization")
    waves = list(snapshots)
    base = waves[-1]
    B = basis()
    z = np.zeros(B.shape[-1])
    initial = base[:, 15:]

    def evaluate_step(v, linear):
        J = B if linear else B[..., :0]
        pulse = base + B @ v
        return reserve_evaluation(pool, shots, pulse, J, initial)

    for i in range(steps):
        cost, b = evaluate_step(z, True)
        if i == 0:
            print(basis.__name__, b, flush=True)
        dz, _ = cost.solve(8.0e6 * len(shots))
        del cost
        for frac in (1.0, 0.72, 0.46, 0.3, 0.18, 0.1, 0.05, 0.025, 0.012):
            y = z + frac * dz
            pulse = base + B @ y
            if abs(pulse).max() > 0.04:
                continue
            try:
                _, s = evaluate_step(y, False)
            except apg.UnsupportedContact:
                continue
            if (
                s["loss"] >= b["loss"] * 0.99998
                or s["max_effort"] >= 0.992
                or s["min_force"] < 0.115
                or s["min_shell"] < 0.019
                or s["min_guard"] < 0.11
            ):
                continue
            z = y
            waves.append(pulse)
            hist.append(dict(fraction=frac, **s))
            print("reserve step", i + 1, frac, s, flush=True)
            break
        else:
            break
    waves = np.stack(waves)
    if len(waves) > len(snapshots):
        for row in lift.audit(shots, waves[len(snapshots) - 1 :]):
            row["index"] += len(snapshots) - 1
            checks.append(row)
    return hist, waves, checks


def fit(xml, data, pool, steps, mode):
    """Replay accepted Gauss–Newton updates, checking each full nonlinear step."""
    if (
        mode not in MODES
        or type(steps) is not int
        or not 1 <= steps <= MAX_STEPS[mode]
        or set(data["factor"]) != {2, 4}
    ):
        raise ValueError("Unknown pickup pass, update count or clock")
    result = None
    if mode == "delay" and steps > WRIST_STEPS:
        # Restart from the previous accepted pulse for each local fit.
        start, world, basis = next(
            item for item in reversed(REFINEMENTS) if steps > item[0]
        )
        result = fit(xml, data, pool, start, mode)
    else:
        world = {"delay": Wrist, "pressure": SupportPressure, "near": Pressure}[mode]
    max_pulse = 0.04 if mode == "delay" else 0.0084
    programs = apg.ContactPrograms()
    meshes = shell.visible(None)
    shots = [
        world(xml, {k: v[i] for k, v in data.items()}, programs, meshes)
        for i in range(len(data["factor"]))
    ]
    if result is not None:
        return refine_reserve(pool, shots, result, steps - start, start, basis)
    B = wrist_basis() if mode == "delay" else pressure_basis()
    initial = np.zeros((STEPS, WIDTH))
    z = np.zeros(B.shape[-1])
    waves = [B @ z]
    hist = []
    print("pickup", mode, len(shots), B.shape, flush=True)
    for i in range(steps):
        cost, a = evaluate(pool, shots, z, initial, True, B)
        if not hist:
            hist.append(a)
            print("start", a, flush=True)
        dz, _ = cost.solve(len(shots) * max(6.0e6, 36.0e6 * 0.67**i))
        del cost
        for frac in (1.0, 0.72, 0.46, 0.3, 0.18, 0.1, 0.05, 0.025, 0.012):
            y = z + frac * dz
            w = B @ y
            if abs(w[:, 15:] + initial).max() > max_pulse:
                continue
            try:
                _, s = evaluate(pool, shots, y, initial, False, B)
            except apg.UnsupportedContact:
                continue
            if (
                s["loss"] >= a["loss"] * 0.99998
                or s["sat"] > a["sat"] + int(i < 2)
                or s["weak"] > a["weak"] + 2 * int(i < 3)
            ):
                continue
            z = y
            waves.append(w)
            hist.append(dict(fraction=frac, **s))
            print("step", i + 1, frac, s, flush=True)
            break
        else:
            break
    if len(waves) == 1:
        raise ValueError("No wrist correction")
    waves = np.stack(waves)
    return hist, waves, lift.audit(shots, waves)
