"""Learn distance-dependent right-arm releases on a frozen G1 deployment."""

import argparse
import time
from pathlib import Path

import audit_g1_substeps as court
import g1_substep_release as rs
import numpy as np
from g1_contact_loss import NormalEquations, _flight
from g1_fine_traction import add_sliding
from g1_rise_loss import drive_demand

from embodiedforge.basketball.contact_tangent import (
    ContactEquilibriumError,
    ContactPrograms,
)
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.runtime.hashing import file_sha256

FLIGHT = _flight()
BASIS = rs.pulse_basis(knots=(0, 5, 10, 15, 20, 24, 28, 32, 36, 39, 42, 46, 51, 57, 65))
BASIS[:, :, :] *= np.clip(np.arange(rs.WINDOW)[:, None, None] / 6, 0, 1) ** 2
STYLES = {"high": (0.18, 0.0), "direct": (-0.105, 0.0), "spin": (0.0, 4.0)}


RESERVE = {"high": (0.125, 0.0), "direct": (-0.08, 0.0), "spin": (0.0, 2.4)}


class Launch:
    reserve = False
    recovery = False
    emphasize_spin = False

    def __init__(
        self, actor, distance, factor, lag, *, sample=None, programs=None, grip=False
    ):
        self.grip = grip
        self.varied = sample is not None
        trial = sample if self.varied else next(court.sample(0, 0, False))
        trial["spot"].update(distance=distance, angle=0, aim_error=0)
        trial["delay"] = lag
        result, tr = court.shoot(actor, trial, factor, record=True)
        start = rs.grip.START + lag
        self.state = tr.states[start * factor]
        self.commands = tr.commands[start : CUP_END + lag]
        self.follow = tr.commands[CUP_END + lag : CUP_END + lag + 20].repeat(
            factor, axis=0
        )
        self.distance = distance
        self.factor = factor
        _, cfg = court.parameters(trial)
        model = actor.model(
            mass=cfg["mass"], friction=cfg["friction"], radius=cfg["radius"]
        )
        for key in ("rubber", "dynamics"):
            if key in cfg:
                cfg[key].apply(model)
        model.opt.timestep = rs.DT / factor
        self.sim = rs.LaunchAdjoint(model)
        self.tangent = rs.ContactTangent(
            self.sim, compact=True, programs=programs, friction=grip
        )
        self.clearance = rs.ArmClearance(model)
        self.ref = self.flight(tr.states[(CUP_END + lag) * factor])[0]
        self.ref[2] = result["apex_m"]
        if not self.varied:
            self.ref[:2] = 0
        else:
            self.ref[:2] *= 0.85
        self.end = tr.states[(CUP_END + lag) * factor].copy()
        self.velocity = tr.states[(CUP_END + lag) * factor, 78:80]

    def flight(self, state):
        # The training court faces +X. Account for the semi-implicit substep.
        z = state.copy()
        z[80] += 0.5 * rs.GRAVITY * rs.DT * (1 - 1 / self.factor)
        value, jac = FLIGHT(z, [self.distance, 0])
        return value.full().ravel(), jac.full()

    def compute(self, wave, style, linear):
        f = self.factor
        trace = self.sim.forward(self.state, (self.commands + wave).repeat(f, axis=0))
        c = self.tangent.measure(trace)
        n = BASIS.shape[-1] if linear else 0
        du = BASIS[..., :n].repeat(f, axis=0)
        if linear:
            dx, dc = self.tangent.push(trace, du)
        else:
            dx = np.empty((*trace.states.shape, 0))
            dc = type(c)(*(np.empty((*a.shape, 0)) for a in vars(c).values()))
        loss = NormalEquations(n)
        states = trace.states
        row = dict(
            crossing=self.ref[:2],
            shift=[0],
            apex_m=self.ref[2] + style[0],
            horizontal_velocity=self.velocity,
        )
        metrics = rs.objective(loss, self.sim.model, row, trace, dx, du, c, dc, f)
        val, j = self.flight(states[-1])
        slope = j @ dx[-1]
        loss.add(val[:2] - self.ref[:2], 0.0035 if self.varied else 0.00055, slope[:2])
        loss.add(val[2:3] - row["apex_m"], 0.006 if self.varied else 0.0012, slope[2:3])
        loss.add(
            val[3:] - self.ref[3:] - style[1],
            (0.072 if self.varied else 0.021)
            if self.emphasize_spin
            else (0.15 if self.varied else 0.045)
            if style[1]
            else 0.27,
            slope[3:],
        )
        dist, dd = self.clearance(states, dx)
        loss.add(0.00125 - dist, 0.000004, -dd, positive=True)
        loss.add(16 - c.foot_n, 0.11, -dc.foot_n, positive=True)
        loss.add(c.sole_m + 0.000006, 0.0000006, dc.sole_m, positive=True)
        loss.add(c.region_n - 36, 0.04, dc.region_n, positive=True)
        if self.grip:
            sl = slice(0, (rs.PUSH[1] - rs.grip.START) * f)
            add_sliding(loss, c, dc, f, sl, 0.011, (7.4, 0.083, 0.155))
            pressure = c.tip_normal_n[sl, 1, :2]
            loss.add(1.3 - pressure, 0.08, -dc.tip_normal_n[sl, 1, :2], positive=True)
            loss.add(c.region_n - 33, 0.21, dc.region_n, positive=True)
        if self.reserve:
            # Freeze the baseline ankle feedback for the local derivative.
            # Penalize late changes in torso momentum before the recovery step.
            demand, de = drive_demand(
                self.sim.model, states, dx, trace.steps[:, 84:113], du
            )
            for threshold, width in ((0.89, 0.0016), (0.93, 0.00033), (0.96, 0.000045)):
                loss.cap(demand[:, 22:], threshold, width, de[:, 22:])
            loss.add(22 - c.foot_n, 0.10, -dc.foot_n, positive=True)
            loss.add(c.sole_m + 0.000035, 0.00000075, dc.sole_m, positive=True)
            loss.add(states[-1, 43:46] - self.end[43:46], 0.0025, dx[-1, 43:46])
            loss.add(states[-1, 46:49] - self.end[46:49], 0.009, dx[-1, 46:49])
            loss.add(c.region_n - 32, 0.11, dc.region_n, positive=True)
            loss.add(wave, 0.025, BASIS[..., :n])
            loss.add(
                np.diff(wave, n=2, axis=0), 0.0018, np.diff(BASIS[..., :n], n=2, axis=0)
            )
        if self.recovery:
            # The deepest unloading in development occurred 10 ms beyond the
            # release window. Carry the terminal state derivative through 40 ms
            # more of the frozen recovery, without adding control variables.
            tail = self.sim.forward(states[-1], self.follow)
            feet = self.tangent.measure(tail).foot_n
            derivative = np.empty((*feet.shape, n))
            if linear:
                _, response = self.tangent.push(
                    tail, np.zeros((*self.follow.shape, n)), initial=dx[-1]
                )
                derivative = response.foot_n
            loss.add(20 - feet, 0.045, -derivative, positive=True)
            loss.cap(demand[:, 22:], 0.91, 0.00065, de[:, 22:])
        return loss, np.r_[val, metrics, dist.min() * 1000, c.foot_n.min()]


def solve(worlds, style, count, initial=None):
    n = BASIS.shape[-1]
    x = np.zeros(n) if initial is None else initial.copy()

    def objective(x, linear):
        wave = BASIS @ x
        cost = NormalEquations(n if linear else 0)
        data = []
        for w in worlds:
            obj, row = w.compute(wave, style, linear)
            data.append(row)
            cost.loss += obj.loss
            cost.gradient += obj.gradient
            cost.gram += obj.gram
        cost.cap(wave, 0.083, 0.00055, BASIS[..., :n])
        cost.cap(np.diff(wave, axis=0), 0.018, 0.0004, np.diff(BASIS[..., :n], axis=0))
        reg = 600 * len(worlds)
        cost.loss += reg * (x @ x)
        if linear:
            cost.gradient += reg * x
            cost.gram += reg * np.eye(n)
        return cost, np.array(data)

    damp = 2e5
    # The next update must have a verified tangent. A good forward score
    # alone does not guarantee equilibrium on a new contact branch.
    try:
        obj, data = objective(x, True)
    except ContactEquilibriumError:
        if initial is None:
            raise
        print("Invalid warm start, restarting at the original release", flush=True)
        x.fill(0)
        obj, data = objective(x, True)
    for _step in range(count):
        yield x.copy(), obj.loss, data
        for _attempt in range(5):
            delta = np.linalg.solve(obj.gram + damp * np.eye(n), -obj.gradient)
            scale = min(1, 0.023 / max(1.0e-12, np.max(abs(delta))))
            for frac in (1, 0.45, 0.18, 0.065):
                proposal = x + frac * scale * delta
                if abs(BASIS @ proposal).max() > 0.103:
                    continue
                try:
                    updated, _ = objective(proposal, False)
                except rs.UnsupportedContact:
                    continue
                if updated.loss < obj.loss - 1e-7:
                    try:
                        obj_next, data_next = objective(proposal, True)
                    except ContactEquilibriumError:
                        print(
                            "Rejected proposal with an invalid contact derivative",
                            flush=True,
                        )
                        continue
                    obj, data = obj_next, data_next
                    x = proposal
                    damp = max(300, damp * (0.55 if frac == 1 else 1.3))
                    break
            else:
                damp *= 9
                continue
            break
        else:
            return
    yield x, obj.loss, data


def warm_start(folder, name, cm):
    if folder is None:
        return None
    low = cm // 10 * 10
    high = (cm + 9) // 10 * 10

    def read(k):
        with np.load(folder / f"{name}-{k}.npz", allow_pickle=False) as z:
            return z["parameters"][-1]

    return read(low) + (cm - low) * 0.1 * (read(high) - read(low))


def fit(
    bundle,
    output,
    distances,
    iterations,
    styles,
    queues,
    profiles=0,
    initial=None,
    grip=False,
    reserve=False,
    recovery=False,
    emphasize_spin=False,
):
    if (
        (emphasize_spin and (not recovery or list(styles) != ["spin"]))
        or (recovery and not reserve)
        or not 0 <= profiles <= 24
        or iterations < 1
        or any(not 200 <= cm <= 320 for cm in distances)
        or any(not 0 <= q <= 10 for q in queues)
    ):
        raise ValueError("Unsupported style training schedule")
    parent = file_sha256(bundle / "manifest.json")
    programs = ContactPrograms()
    actor = Deployment(bundle)
    output.mkdir(exist_ok=True, parents=True)
    for cm in distances:
        worlds = [
            Launch(actor, cm / 100, f, q, programs=programs, grip=grip)
            for q in queues
            for f in (2, 4)
        ]
        if profiles:
            for j, trial in enumerate(court.sample(profiles, 112619 + cm, False)):
                worlds.append(
                    Launch(
                        actor,
                        cm / 100,
                        (2, 4)[j % 2],
                        trial["delay"],
                        sample=trial,
                        programs=programs,
                        grip=grip,
                    )
                )

        if recovery:
            # Development set only. Reuse the physical parameters at every
            # distance, including two unloading and two wrist demand cases.
            for i, trial in enumerate(court.sample(512, 603431, False)):
                if i in (181, 203, 274, 402):
                    worlds.append(
                        Launch(
                            actor,
                            cm / 100,
                            (2, 4)[i % 2],
                            trial["delay"],
                            sample=trial,
                            programs=programs,
                            grip=grip,
                        )
                    )
        for world in worlds:
            world.reserve = reserve
            world.recovery = recovery
            world.emphasize_spin = emphasize_spin
        for name in styles:
            path = output / f"{name}-{cm}.npz"
            if path.exists():
                raise FileExistsError(path)
            start = time.monotonic()
            init = warm_start(initial, name, cm)
            if reserve and not recovery and init is not None:
                init *= 0.64
            goals = RESERVE if reserve else STYLES
            records = list(solve(worlds, goals[name], iterations, init))
            p, loss, rows = zip(*records, strict=True)
            np.savez_compressed(
                path,
                parameters=p,
                loss=loss,
                results=rows,
                wave=BASIS @ p[-1],
                distance_cm=cm,
                style=name,
                queues=queues,
                profiles=profiles,
                grip=grip,
                parent=parent,
                reserve=reserve,
                recovery=recovery,
                emphasize_spin=emphasize_spin,
            )
            print(
                cm,
                name,
                len(p),
                round(time.monotonic() - start, 2),
                round(loss[-1], 2),
                rows[-1].mean(axis=0).round(4).tolist(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cm", type=int, nargs="+", default=list(range(200, 321, 10)))
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--styles", nargs="+", choices=STYLES, default=list(STYLES))
    parser.add_argument("--queues", nargs="+", type=int, default=[0, 3])
    parser.add_argument("--profiles", type=int, default=0)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--grip", action="store_true")
    parser.add_argument("--reserve", action="store_true")
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--emphasize-spin", action="store_true")
    args = parser.parse_args()
    fit(
        args.bundle,
        args.output,
        args.cm,
        args.iterations,
        args.styles,
        args.queues,
        args.profiles,
        args.initial,
        args.grip,
        args.reserve,
        args.recovery,
        args.emphasize_spin,
    )
