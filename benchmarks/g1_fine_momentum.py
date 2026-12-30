"""Resolve all forces and torques on the G1 basketball in a substepped court.

Use the original incoming pose for lever arms. Check every velocity increment,
including free fall, contact with the rubber hand, and the flexible net.
"""

import audit_g1_ball_balance as balance
import mujoco as mj
import numpy as np

from embodiedforge.basketball.scene import DT, SIDES

SOURCES = (*SIDES, "guard", "rim", "board", "floor", "net", "other")


class BallLoads:
    def __init__(self, model, n, pads, guards, rim):
        self.model = model
        self.ball = model.geom("ball").id
        self.bins = {g: i for g, (i, _, _) in pads.items()}
        for name, geoms in (
            ("guard", guards),
            ("rim", rim),
            ("board", (model.geom("board").id,)),
            ("floor", (model.geom("floor").id,)),
            ("net", (-1,)),
        ):
            for g in geoms:
                if g in self.bins:
                    raise ValueError("Ambiguous court contact")
                self.bins[g] = SOURCES.index(name)
        self.wrenches = np.zeros((n, len(SOURCES), 3, 3))
        self.load = np.zeros((n, len(SOURCES)))
        self.tmp = np.empty(6)
        self.inferred = None

    def add(self, data, t, index):
        c = data.contact[index]
        a, b = c.geom
        if self.ball not in (a, b) or c.efc_address < 0:
            raise ValueError("Expected a resolved contact on the ball")
        other = a if b == self.ball else b
        mj.mj_contactForce(self.model, data, index, self.tmp)
        i = self.bins.get(other, len(SOURCES) - 1)
        self.wrenches[t, i] += balance.world_wrench(
            c.frame.reshape(3, 3),
            self.tmp,
            c.pos - data.geom_xpos[self.ball],
            b == self.ball,
        )
        self.load[t, i] += self.tmp[0]

    def forces(self):
        return self.wrenches[:, :, :2].sum(axis=2)

    def check(self, states, substeps, regions, release):
        force, torque = balance.momentum(
            self.model, states, substeps=substeps, packed=True
        )
        self.inferred = force
        np.testing.assert_allclose(
            self.load[:, :2], regions.sum(-1), atol=3e-6, rtol=2e-6
        )
        values = self.forces()
        n_res = float(np.linalg.norm(values.sum(1) - force, axis=-1).max())
        t_res = float(
            np.linalg.norm(self.wrenches[:, :, 2].sum(1) - torque, axis=-1).max()
        )
        if not (n_res <= balance.FORCE_TOL_N and t_res <= balance.TORQUE_TOL_NM):
            raise ArithmeticError(
                f"Unexplained basketball wrench {n_res:.6g} N, {t_res:.6g} Nm"
            )
        flight = self.load.sum(axis=1) <= balance.EPS_N
        if not flight[0] or not flight[release]:
            raise ArithmeticError("Expected a free start and free separation")
        start = np.flatnonzero(~flight)[0]
        airborne = np.flatnonzero(~flight[release:])
        free_steps = int(airborne[0]) if len(airborne) else len(force) - release
        dt = DT / substeps
        gravity = float(
            -self.model.opt.gravity[2] * self.model.body("basketball").mass[0]
        )
        nz = self.wrenches[:release, :, 0, 2].sum(axis=0) * dt
        fz = self.wrenches[:release, :, 1, 2].sum(axis=0) * dt
        impulse = self.load[:release].sum(axis=0) * dt
        return dict(
            first_touch_ms=float(start * dt * 1000),
            flight_ms=free_steps * dt * 1000,
            weight_n=gravity,
            max_force_error_n=n_res,
            max_moment_error_nm=t_res,
            free_peak_n=float(np.linalg.norm(force[flight], axis=-1).max()),
            to_release={
                name: dict(
                    load_ns=float(impulse[i]),
                    normal_z_ns=float(nz[i]),
                    friction_z_ns=float(fz[i]),
                )
                for i, name in enumerate(SOURCES)
            },
        )
