"""Train bounded, causal G1 pickup corrections with contact derivatives.

A wrist pass measures the visible surface of the joint housing at every
physics step. A separate pass optimizes the six supporting fingertips
and the right index and middle fingers. Both retain the measured queue.
"""

import g1_fine_lift as lift
import g1_shell_loss as shell
import g1_substep_release as rs
import numpy as np
import torch
from fit_g1_fine_contact import ContactPrograms
from g1_hinge_solver import Local
from g1_rise_loss import drive_demand
from scipy.interpolate import BSpline

from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.wrist_clearance import (
    CARRY_START,
    CARRY_STOP,
    DURATION,
    WIDTH,
)


def wrist_basis():
    ans = []
    for j in range(15, 29):
        kn = (
            [0] * 4
            + (
                [3, 7, 10, 14, 18, 23, 29, 35, 41, 47, 52, 56, 61, 66, 70, 74, 78, 82]
                if j % 7 in (0, 4, 5, 6)
                else [4, 10, 17, 25, 34, 45, 54, 62, 72, 81]
            )
            + [87] * 4
        )
        p = BSpline(kn, np.eye(len(kn) - 4), 3)(np.arange(88))[:, 1:-1]
        z = np.zeros((88, 29, p.shape[1]))
        z[:, j] = p
        ans.append(z)
    padded = np.pad(np.concatenate(ans, axis=-1), ((6, 0), (0, 0), (0, 0)))
    k = [0] * 4 + [3, 6, 9] + [15] * 4
    p = BSpline(k, np.eye(len(k) - 4), 3)(np.arange(16))[:, 1:-1]
    for j in range(15, 29):
        z = np.zeros((94, 29, p.shape[1]))
        z[:16, j] = p
        padded = np.concatenate((padded, z), axis=-1)
    return padded


def carry_basis():
    ans = []
    for j in range(15, 29):
        b = [79, 85, 91, 96, 101, 106, 111, 117, 123, 130, 137, 144, 151]
        if j in (20, 21, 27, 28):
            b = [
                76,
                80,
                83,
                86,
                89,
                92,
                94,
                96,
                98,
                99,
                100,
                101,
                102,
                103,
                104,
                105,
                106,
                108,
                112,
                116,
                120,
                124,
                128,
                132,
                136,
                140,
                144,
                148,
                152,
            ]
        k = [CARRY_START] * 4 + [61, 64, 67, 70, 74] + b + [158] * 4
        a = BSpline(k, np.eye(len(k) - 4), 3)(np.arange(CARRY_START, 159))[:, 1:-1]
        z = np.zeros((CARRY_STOP - CARRY_START, 29, a.shape[1]))
        z[: len(a), j] = a
        ans.append(z)
    return np.concatenate(ans, axis=-1)


class Pickup:
    def __init__(self, xml, data, programs, meshes):
        row = data["launch"]
        self.factor = f = int(data["factor"])
        m = rs.native_model(xml, row[None], f)
        self.sim = LaunchAdjoint(m)
        self.pad = ContactTangent(
            self.sim, compact=True, programs=programs, friction=True
        )
        self.ctrl = data["ctrl"]
        self.x = data["state"][1:]
        self.old = self.sim.forward(self.x, self.ctrl.repeat(f, axis=0))
        self.nom = self.pad.measure(self.old)
        self.lag = int(row["lag"])
        self.part = slice(int(data["lo"]), int(data["hi"]))
        self.meshes = meshes
        np.testing.assert_allclose(
            self.old.states[-1], data["target"][1:], rtol=1e-7, atol=3e-8
        )
        if meshes is not None:
            self.gain = data["gain"][:, None]
            np.testing.assert_allclose(
                self.nom.tip_normal_n.min(), data["force"], rtol=1e-6, atol=1e-6
            )
        else:
            self.gain = None
            np.testing.assert_allclose(
                self.nom.tip_normal_n,
                data["tips"][: (CARRY_STOP - CARRY_START) * f],
                rtol=1e-6,
                atol=1e-6,
            )

    def run(self, wave, basis):
        n = basis.shape[-1]
        f = self.factor
        if self.gain is not None:
            wave = self.gain * wave
            basis = self.gain[:, :, None] * basis
        u = (self.ctrl + wave).repeat(f, axis=0)
        du = basis.repeat(f, axis=0)
        trace = self.sim.forward(self.x, u)
        c = self.pad.measure(trace)
        s = trace.states
        if n:
            dx, dc = self.pad.push(trace, du)
        else:
            dx = np.empty((*s.shape, 0))
            dc = type(c)(*(np.empty((*a.shape, 0)) for a in vars(c).values()))
        cost = Local(n)
        fn = self.clearance if self.meshes is not None else self.carry
        stats = fn(cost, s, dx, u, du, c, dc, f)
        diff = s[-1] - self.old.states[-1]
        stats.update(
            max_dpos=1e3 * abs(diff[36:39]).max(),
            max_dvel=1e3 * abs(diff[78:81]).max(),
            max_q=1e3 * abs(diff[21:36]).max(),
            max_load=c.tip_normal_n.max(),
        )
        return cost, stats, trace.contacts

    def clearance(self, cost, s, dx, u, du, c, dc, f):
        bands = (
            (0.00039, 1.45e-6),
            (0.00026, 3.3e-7),
            (0.00017, 7.9e-8),
            (0.00011, 3.5e-8),
        )
        sh = shell.add(cost, self.meshes, self.sim.model, s, dx, f, bands=bands)
        m = c.housing_m
        cost.hinge(0.000304 - m, 1.1e-6, -dc.housing_m, 0.00035)
        cost.hinge(0.000206 - m, 3.8e-7, -dc.housing_m, 0.00021)
        a, b = drive_demand(self.sim.model, s, dx, u, du)
        cost.limit(a, 0.955, 0.000086, b, 0.064)
        cost.limit(a, 0.978, 0.000010, b, 0.04)
        cost.limit(a, 0.986, 0.0000019, b, 0.04)
        tip = c.tip_normal_n[self.part]
        dt = dc.tip_normal_n[self.part]
        cost.hinge(0.40 - tip, 0.00084, -dt, 0.5)
        cost.hinge(0.23 - tip, 0.000088, -dt, 0.26)
        cost.hinge(0.147 - tip, 0.000021, -dt, 0.20)
        cost.hinge(c.tip_normal_n - 23.0, 0.019, dc.tip_normal_n, 1.6)
        cost.add(c.tip_normal_n - self.nom.tip_normal_n, 0.044, dc.tip_normal_n)
        cost.hinge(12.0 - c.foot_n, 0.11, -dc.foot_n, 9.0)
        diff = s - self.old.states
        for key, width, end in [
            (slice(0, 7), 0.00043, 0.000018),
            (slice(7, 22), 0.001, 0.000046),
            (slice(22, 36), 0.002, 0.000075),
            (slice(36, 39), 0.00056, 0.000048),
            (slice(43, 49), 0.09, 0.0029),
            (slice(49, 78), 0.56, 0.0047),
            (slice(78, 81), 0.074, 0.0013),
            (slice(81, 84), 2.0, 0.038),
        ]:
            cost.add(diff[:, key], width * 0.36, dx[:, key])
            cost.add(diff[-1, key], end * 0.055, dx[-1, key])
        for begin in (53, 69, 85, 101, 117):
            t = slice(
                max(0, begin - self.lag - 46) * f,
                max(0, 16 + begin - self.lag - 46) * f,
                f,
            )
            cost.add(diff[t, 21:36].sum(0) / 16, 0.0000046, dx[t, 21:36].sum(0) / 16)
        return dict(
            max_effort=abs(a).max(),
            min_force=tip.min(),
            min_shell=sh,
            min_guard=1e3 * m.min(),
        )

    def carry(self, cost, s, dx, u, du, c, dc, f):
        a, b = drive_demand(self.sim.model, s, dx, u, du)
        for level, scale in ((0.967, 0.00021), (0.984, 0.000026), (0.991, 0.0000035)):
            cost.limit(a, level, scale, b, 0.05)
        force = c.tip_normal_n[self.part]
        df = dc.tip_normal_n[self.part]
        pair = slice((140 - CARRY_START) * f, None)
        index = c.tip_normal_n[pair, 1, :2]
        for p, q in [(force, df), (index, dc.tip_normal_n[pair, 1, :2])]:
            cost.hinge(0.22 - p, 0.00091, -q, 0.3)
            cost.hinge(0.161 - p, 0.000133, -q, 0.2)
            cost.hinge(0.126 - p, 0.0000065, -q, 0.15)
            cost.hinge(0.113 - p, 0.0000017, -q, 0.12)
        cost.hinge(0.0001 - c.housing_m, 0.000005, -dc.housing_m, 0.0003)
        cost.add(c.tip_normal_n - self.nom.tip_normal_n, 0.0037, dc.tip_normal_n)
        diff = s - self.old.states
        for key, width, end in [
            (slice(0, 7), 0.0004, 0.000044),
            (slice(7, 22), 0.001, 0.000037),
            (slice(22, 36), 0.002, 0.000038),
            (slice(36, 39), 0.00046, 0.000018),
            (slice(43, 49), 0.09, 0.0048),
            (slice(49, 78), 0.56, 0.006),
            (slice(78, 81), 0.074, 0.00036),
            (slice(81, 84), 2.0, 0.012),
        ]:
            cost.add(diff[:, key], width * 0.35, dx[:, key])
            cost.add(diff[-1, key], end * 0.035, dx[-1, key])
        for begin in (53, 69, 85, 101, 117, 133, 149):
            t = slice(
                max(0, begin - self.lag - CARRY_START) * f,
                max(0, 16 + begin - self.lag - CARRY_START) * f,
                f,
            )
            cost.add(diff[t, 21:36].sum(0) / 16, 3.2e-7, dx[t, 21:36].sum(0) / 16)
        return dict(
            max_effort=abs(a).max(),
            min_force=min(force.min(), index.min()),
            min_six=force.min(),
            min_pair=index.min(),
            min_guard=1e3 * c.housing_m.min(),
        )


def train(xml, samples, pool, *, seed=None):
    """Use the stored wrist initialization or fit a carry pulse from zero."""
    wrist = seed is not None
    programs = ContactPrograms()
    meshes = shell.visible(None) if wrist else None
    shots = [
        Pickup(xml, {k: v[i] for k, v in samples.items()}, programs, meshes)
        for i in range(len(samples["factor"]))
    ]
    G = wrist_basis() if wrist else carry_basis()
    z = seed.copy() if wrist else np.zeros(G.shape[-1])
    if z.shape != (G.shape[-1],) or not np.isfinite(z).all():
        raise ValueError("Invalid pickup initialization")
    old0 = np.zeros((G.shape[0], WIDTH))
    norm = np.sqrt(len(shots))

    def evaluate(v, linear):
        cost, a = lift.evaluate(pool, shots, v, old0, linear, G)
        if wrist:
            if linear:
                for cap in (0.026, 0.036):
                    cost.limit(G @ v, cap, 0.000031 if cap < 0.03 else 5e-6, G, 0.08)
                for sign in (1.0, -1.0):
                    cost.hinge(sign * (G @ v) - 0.0391, 1.35e-7, sign * G, 0.07)
        else:
            w = G @ v
            B = G if linear else G[..., :0]
            for sign in [-1.0, 1.0]:
                cost.hinge(
                    sign * w[:, 15:] - 0.008, 0.000003 / norm, sign * B[:, 15:], 0.009
                )
            cost.add(w, 0.000134 / norm, B)
            cost.add(np.diff(w, axis=0), 0.000061 / norm, np.diff(B, axis=0))
            a["loss"] = cost.loss / len(shots)
        return cost, a

    hist = []
    pulses = [G @ z]
    for i in range(5 if wrist else 4):
        old, a = evaluate(z, True)
        if not i:
            print("start", a, flush=True)
            hist.append(a)
        damping = max(4.5e6, 16e6 * 0.64**i) if wrist else max(1.2e6, 9.7e6 * 0.57**i)
        step, _ = old.solve(len(shots) * damping)
        del old
        for frac in (1.0, 0.67, 0.42, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            y = z + frac * step
            if abs(G @ y).max() > (0.03985 if wrist else 0.012):
                continue
            try:
                _, b = evaluate(y, False)
            except UnsupportedContact:
                continue
            if (
                b["loss"] < a["loss"]
                and b["sat"] <= a["sat"]
                and b["weak"] <= a["weak"] + int(wrist and i < 2)
            ):
                z = y
                hist.append({**b, "fraction": frac})
                pulses.append(G @ z)
                print("step", i + 1, frac, b, flush=True)
                break
        else:
            break
    waves = np.stack(pulses)
    return hist, waves, lift.audit(shots, waves)


@torch.no_grad()
def install(actor, wave, *, wrist):
    gate = actor.palm_feedback.avoidance
    expected = DURATION if wrist else CARRY_STOP - CARRY_START
    if (
        wave.shape != (expected, 29)
        or wave[:, :-WIDTH].any()
        or not np.isfinite(wave).all()
    ):
        raise ValueError("Invalid arm pulse")
    dest = gate.pulse if wrist else gate.carry
    dest.copy_(torch.from_numpy(wave[:, -WIDTH:]))
    gate.validate()
