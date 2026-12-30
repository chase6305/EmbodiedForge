"""Differentiate a G1 lift on the 1 ms and 0.5 ms physical clocks.

All 80 arm commands are issued at 500 Hz. Match the measured encoder
windows and the terminal ball state while lowering peak drive demand.
"""

import g1_substep_release as rs
import numpy as np
from g1_contact_check import native_derivative
from g1_contact_loss import contact_results
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand
from scipy.interpolate import CubicSpline

from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactTangent


def design():
    ticks = np.arange(140, 220)
    t = [
        140,
        147,
        153,
        157,
        160,
        162,
        163,
        164,
        165,
        167,
        170,
        174,
        176,
        178,
        180,
        182,
        183,
        184,
        186,
        188,
        190,
        192,
        194,
        196,
        198,
        200,
        202,
        203,
        204,
        205,
        206,
        207,
        208,
        209,
        210,
        212,
        214,
        216,
        217,
        218,
        219,
        220,
    ]
    alt = [
        140,
        149,
        156,
        162,
        166,
        172,
        179,
        185,
        191,
        196,
        201,
        205,
        208,
        212,
        216,
        219,
        220,
    ]
    ans = []
    for joint in (15, 16, 17, 18, 20, 21, 22, 23, 25, 27, 28):
        nodes = t if joint in (15, 21, 22, 28) else alt
        y = np.eye(len(nodes))[:, 1:-1]
        spl = CubicSpline(nodes, y, axis=0, bc_type="clamped")(ticks)
        arr = np.zeros((len(ticks), 29, spl.shape[1]))
        arr[:, joint] = spl
        ans.append(arr)
    return np.concatenate(ans, axis=2)


class World:
    terminal_scale = 1.0
    window_scale = 0.000014

    def __init__(self, xml, launch, ctrl, state, f, programs):
        self.factor = f
        if (
            state.shape != (85,)
            or ctrl.shape != (80, 29)
            or not np.isfinite(ctrl).all()
            or not np.isfinite(state).all()
        ):
            raise ValueError("Incomplete lift trajectory")
        model = rs.native_model(xml, launch[None], f)
        self.sim = LaunchAdjoint(model)
        self.pad = ContactTangent(self.sim, compact=True, programs=programs)
        self.x = state[1:]
        self.ctrl = ctrl
        self.old = self.sim.forward(self.x, ctrl.repeat(f, axis=0)).states
        np.testing.assert_allclose(
            self.old[-1], launch["state"][1:], rtol=1e-8, atol=1e-8
        )
        self.lag = int(launch["lag"])

    def penalties(self, cost, a, b, c, dc, wave, basis):
        for level, scale in ((0.954, 0.0004), (0.966, 0.000093), (0.98, 0.000018)):
            cost.limit(a, level, scale, b, 0.12)
        gap = c.tips_m[:, 1, :2]
        dgap = dc.tips_m[:, 1, :2]
        normal = c.region_n[:, 1, :2]
        dnormal = dc.region_n[:, 1, :2]
        cost.hinge(gap + 0.00008, 3e-6, dgap, 0.00008)
        cost.hinge(0.235 - normal, 0.004, -dnormal, 0.6)
        return abs(a).max(), normal.min()

    def preserve_wrist(self, cost, diff, dx):
        pass

    def run(self, wave, basis):
        f = self.factor
        u = (self.ctrl + wave).repeat(f, axis=0)
        trace = self.sim.forward(self.x, u)
        n = basis.shape[-1]
        du = basis.repeat(f, axis=0)
        c = self.pad.measure(trace)
        s = trace.states
        if n:
            dx, dc = self.pad.push(trace, du)
        else:
            dx = np.empty((*s.shape, 0))
            dc = type(c)(*(np.empty((*a.shape, 0)) for a in vars(c).values()))
        cost = Local(n)
        a, b = drive_demand(self.sim.model, s, dx, u, du)
        peak, load = self.penalties(cost, a, b, c, dc, wave, basis)
        cost.hinge(1.0 - c.hand_n, 0.04, -dc.hand_n, 1.0)
        cost.hinge(c.region_n - 31.0, 0.21, dc.region_n, 4.0)
        cost.hinge(12.0 - c.foot_n, 0.11, -dc.foot_n, 9.0)
        cost.hinge(0.00079 - c.housing_m, 0.000053, -dc.housing_m, 0.0014)
        diff = s - self.old
        for key, width, end in [
            (slice(0, 7), 0.0004, 0.000045),
            (slice(7, 22), 0.001, 0.000037),
            (slice(22, 36), 0.002, 0.000038),
            (slice(36, 39), 0.00046, 0.000018),
            (slice(43, 49), 0.09, 0.0048),
            (slice(49, 78), 0.56, 0.006),
            (slice(78, 81), 0.074, 0.00036),
            (slice(81, 84), 2.0, 0.012),
        ]:
            cost.add(diff[:, key], width, dx[:, key])
            cost.add(diff[-1, key], end * self.terminal_scale, dx[-1, key])
        for start in (149, 165, 181, 197):
            t = slice(
                max(0, start - self.lag - 140) * f,
                max(0, 16 + start - self.lag - 140) * f,
                f,
            )
            cost.add(
                diff[t, 21:36].sum(0) / 16, self.window_scale, dx[t, 21:36].sum(0) / 16
            )
        self.preserve_wrist(cost, diff, dx)
        val = dict(
            max_effort=peak,
            min_force=load,
            min_foot=c.foot_n.min(),
            max_dpos=1e3 * abs(diff[-1, 36:39]).max(),
            max_dvel=1e3 * abs(diff[-1, 78:81]).max(),
            max_q=1e3 * abs(diff[-1, 21:36]).max(),
            max_load=c.region_n.max(),
        )
        return cost, val, trace.contacts


def evaluate(pool, shots, z, initial, linear, G):
    w = G @ z
    B = G if linear else G[..., :0]
    cost = Local(B.shape[-1])
    vals = []

    def run(s):
        return s.run(w, B)

    for local, v, _ in contact_results(pool, run, shots):
        cost.add_world(local)
        vals.append(v)
    a = initial + w[:, 15:]
    cost.limit(a, 0.046, 0.000004, B[:, 15:], 0.016)
    for order, scale in enumerate((0.002, 0.0012, 0.00073)):
        cost.add(
            np.diff(w, n=order, axis=0),
            scale / np.sqrt(len(shots)),
            np.diff(B, n=order, axis=0),
        )
    stats = {
        k: float(getattr(np, k.split("_")[0])([s[k] for s in vals])) for k in vals[0]
    }
    stats.update(
        loss=cost.loss / len(vals),
        sat=sum(int(r["max_effort"] >= 1.0) for r in vals),
        weak=sum(int(r["min_force"] <= 0.1) for r in vals),
        max_w=float(abs(w).max()),
        limit=float(abs(a).max()),
    )
    return cost, stats


def optimize(pool, shots, initial, n, *, basis=None):
    G = design() if basis is None else basis
    z = np.zeros(G.shape[-1])
    snapshots = [G @ z]
    hist = []
    for i in range(n):
        old, b = evaluate(pool, shots, z, initial, True, G)
        if i == 0:
            print("start", b)
            hist.append(b)
        step, _ = old.solve(len(shots) * max(1.2e6, 9.7e6 * 0.57**i))
        for frac in [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]:
            y = z + frac * step
            try:
                new, c = evaluate(pool, shots, y, initial, False, G)
            except UnsupportedContact:
                continue
            if new.loss < old.loss and c["limit"] < 0.05 and c["weak"] <= b["weak"]:
                print("step", i + 1, frac, c)
                z = y
                hist.append({**c, "fraction": frac})
                snapshots.append(G @ z)
                break
        else:
            break
    waves = np.stack(snapshots)
    return hist, waves, audit(shots, waves)


def audit(worlds, snapshots):
    """Check native directional derivatives at both ends on both clocks."""
    result = []
    for factor in (2, 4):
        world = next(w for w in worlds if w.factor == factor)
        v = snapshots[-1] - snapshots[0]
        length = np.linalg.norm(v)
        if not np.isfinite(length) or not length:
            raise ValueError("Empty lift update")
        v = v / length
        for index in (0, len(snapshots) - 1):
            w = snapshots[index]
            cost, _, contacts = world.run(w, v[..., None])
            analytic = float(cost.derivative()[0])

            def evaluate_step(h, world=world, w=w, v=v):
                trial, _, pairs = world.run(w + h * v, np.empty((*v.shape, 0)))
                return trial.loss, pairs

            checked = native_derivative(evaluate_step, contacts)
            native = checked["native"]
            error = abs(native - analytic) / max(1, abs(native), abs(analytic))
            if not np.isfinite(error) or error > rs.MAX_GRADIENT_ERROR:
                raise ArithmeticError(f"Unverified lift derivative {error}")
            result.append(
                dict(
                    factor=factor,
                    index=index,
                    analytic=analytic,
                    relative_error=error,
                    **checked,
                )
            )
    return result
