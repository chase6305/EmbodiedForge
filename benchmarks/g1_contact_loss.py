"""Least-squares residuals for the G1 fingertip and support calibration.

Each launch starts exactly when the first queued adaptive command arrives.
A world differentiates only the upper-body pulse amplitudes. The
outer optimizer later applies the chain rule for the encoder readout.
"""

from dataclasses import dataclass

import casadi as ca
import numpy as np
from g1_pressure_loss import (
    balanced_release_loss,
    clearance_loss,
    index_handoff_loss,
    onset_loss,
    pad_traction_loss,
    preload_loss,
    push_loss,
    refine_preload_loss,
    soft_release_loss,
    traction_loss,
)

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import (
    LaunchAdjoint,
    UnsupportedContact,
    _rotation,
)
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.motion import CUP_END, reference
from embodiedforge.basketball.scene import DT, GRAVITY, RIM_HEIGHT, SPEED

WINDOW = CUP_END - grip.START
FOLLOW = 20
UNLOADING = ("ease", "taper")
PAIR_STAGES = (*UNLOADING, "spacing", "balance", "entry")
# Minimum descent slope, height tolerance and release-position tolerance.
ENTRY_TARGETS = {
    "taper": (1.002, 0.0074, 0.009),
    "ease": (1.026, 0.0085, 0.009),
    "spacing": (1.037, 0.0105, 0.021),
    "entry": (1.157, 0.0055, 0.038),
}


def contact_results(pool, job, worlds):
    """Drain a rejected proposal before retrying the same mutable simulations.

    An exception in Executor.map can leave other jobs running. A line search
    catches UnsupportedContact and immediately reuses each world's MjData.
    Deliver that rejection only once every worker has returned. Keep normal
    results streaming in input order so large Jacobians can be freed early.
    """

    def evaluate(world):
        try:
            return job(world)
        except UnsupportedContact as exc:
            return exc

    rejected = None
    for result in pool.map(evaluate, worlds):
        if rejected is not None:
            continue
        if isinstance(result, UnsupportedContact):
            rejected = result
        else:
            yield result
    if rejected is not None:
        raise rejected


@dataclass(frozen=True)
class MatchedLift:
    """Reference launch for varied ball and pads, nominal or frozen-arm."""

    change: tuple[float, ...]
    states: np.ndarray
    balance: bool = False
    onset: bool = False
    forecast: bool = False


@dataclass(frozen=True)
class LaunchBatch:
    states: np.ndarray
    commands: np.ndarray
    targets: np.ndarray
    features: np.ndarray
    stage: str = "share"
    twin: MatchedLift | None = None
    pressure: int = 0
    traction: bool = False
    preload: bool = False
    refine_preload: bool = False
    soft_release: bool = False
    balanced_release: bool = False
    pad_traction: bool = False
    index_handoff: bool = False
    handoff_revision: int = 1


class NormalEquations:
    """Accumulate squared residuals, J.T @ r and J.T @ J without storing J."""

    def __init__(self, width):
        self.loss = 0.0
        self.gradient = np.zeros(width)
        self.gram = np.zeros((width, width))

    def add(self, value, scale, jac, *, positive=False):
        if positive:
            mask = value > 0
            if not mask.any():
                return
            value, jac = value[mask], jac[mask]
        residual = value.reshape(-1) / scale
        self.loss += float(residual @ residual)
        if self.gradient.size:
            rows = jac.reshape(len(residual), self.gradient.size) / scale
            self.gradient += rows.T @ residual
            self.gram += rows.T @ rows

    def derivative(self):
        return 2 * self.gradient

    def cap(self, value, limit, scale, jac):
        self.add(
            np.abs(value) - limit, scale, np.sign(value)[..., None] * jac, positive=True
        )


def _flight():
    """The same descending intersection and world backspin as launch.py."""
    state = ca.SX.sym("state", 84)
    target = ca.SX.sym("target", 2)
    vz = state[80] - 0.5 * GRAVITY * DT
    height = state[38] + ca.fmax(vz, 0) ** 2 / (2 * GRAVITY)
    t = vz / GRAVITY + ca.sqrt(2 * ca.fmax(height - RIM_HEIGHT, 1e-8) / GRAVITY)
    xy = state[36:38] + state[78:80] * t
    omega = _rotation(state[39:43]) @ state[81:84]
    spin = (target[1] * omega[0] - target[0] * omega[1]) / ca.norm_2(target)
    values = ca.vertcat(xy, height, spin)
    return ca.Function("arc", [state, target], [values, ca.jacobian(values, state)])


def entry_deficit(apex, velocity, d_apex, d_velocity, slope):
    """Shortfall in metres for a minimum descending angle above horizontal.

    In free flight v_down**2 = 2 g (apex - rim). A lower bound on the
    ratio v_down / |v_xy| translates to a required apex above the ring.
    This expression stays differentiable for a flat incoming arc.
    """
    desired = np.array([slope**2 * (velocity @ velocity) / (2 * GRAVITY)])
    direction = (slope**2 / GRAVITY) * (velocity[None] @ d_velocity)
    return desired - (apex - RIM_HEIGHT), direction - d_apex


def pulse_derivative(pulses):
    """Map row-major pulse amplitudes in radians to the 29 motor targets."""
    width = pulses.shape[1] * 17
    out = np.zeros((WINDOW + FOLLOW, 29, width))
    out[:WINDOW, 12:] = np.einsum("tk,ij->tikj", pulses, np.eye(17)).reshape(
        WINDOW, 17, width
    )
    return out


def _hand_loss(loss, contact, tangent, stage):
    load, grad = contact.region_n[:, :, :5], tangent.region_n[:, :, :5]
    right, dr = load[:, 1], grad[:, 1]
    left, dl = load[:, 0], grad[:, 0]
    gap, dg = contact.tips_m * 1000, tangent.tips_m * 1000
    push = slice(11, 39)
    pair, dp = right[push, :2], dr[push, :2]

    # Spread load on the middle and index fingers. Keep a stronger penalty
    # for isolated peaks above the nominal working band.
    if stage == "support" or stage in PAIR_STAGES:
        loss.add(right - 22.4, 2.0, dr, positive=True)
        if stage == "support":
            loss.add(right - 25.55, 0.74, dr, positive=True)
            loss.add(left - 14.75, 0.89, dl, positive=True)
        elif stage == "taper":
            loss.add(right - 29.4, 0.39, dr, positive=True)
            loss.add(right - 25.25, 0.95, dr, positive=True)
            loss.add(left - 14.0, 0.72, dl, positive=True)
        else:
            if stage == "ease":
                loss.add(right - 29.75, 0.45, dr, positive=True)
            loss.add(
                right - 25.25, 0.83 if stage == "ease" else 0.68, dr, positive=True
            )
            loss.add(left - 14.35, 0.91, dl, positive=True)
        max_force, tolerance = 44.8, 3.0
        balance = (2.5, 3.65 if stage == "taper" else 4.2)
    else:
        loss.add(right - 23.0, 2.25, dr, positive=True)
        peak, scale = (26.4, 0.87) if stage == "share" else (26.0, 0.81)
        loss.add(right - peak, scale, dr, positive=True)
        loss.add(left - 15.8, 1.8, dl, positive=True)
        max_force, tolerance = 46, 3.8
        balance = (2.6, 5.1)
    loss.add(left[:, 3] - 8, 1.8, dl[:, 3], positive=True)
    force, df = contact.hand_n, tangent.hand_n
    loss.add(force[:, 1] - max_force, tolerance, df[:, 1], positive=True)
    loss.add(force[:, 0] - 20, 3.4, df[:, 0], positive=True)
    loss.add(10 - pair, 5.7, -dp, positive=True)
    if stage in PAIR_STAGES:
        # Retain a distance gradient even if a finger loses its last contact.
        loss.add(6 - pair, 1.7 if stage == "taper" else 2.0, -dp, positive=True)
        loss.add(gap[push, 1, :2] + 0.23, 0.095, dg[push, 1, :2], positive=True)
    loss.cap(pair[:, 0] - pair[:, 1], *balance, dp[:, 0] - dp[:, 1])
    loss.add(np.diff(right, axis=0), 18, np.diff(dr, axis=0))
    loss.cap(
        np.diff(right, axis=0),
        9,
        1.9 if stage in UNLOADING else 3.1,
        np.diff(dr, axis=0),
    )
    loss.add(np.diff(left, axis=0), 18, np.diff(dl, axis=0))

    # An unloaded finger may have zero force gradient. Use the geometric
    # gap through the ring-to-little-finger transition, then allow release.
    sharing = stage == "share"
    if not sharing:
        loss.add(4.5 - force[9:17, 0], 0.47, -df[9:17, 0], positive=True)
    floor = 2.3 if stage in ("share", "transition") else 2.4
    loss.add(floor - force[:21, 0], 0.50, -df[:21, 0], positive=True)
    k = np.arange(21)
    nearest = gap[:21, 0, :4].argmin(1)
    depth, spread = (0.245, 0.072) if sharing else (0.338, 0.057)
    loss.add(gap[k, 0, nearest] + depth, spread, dg[k, 0, nearest], positive=True)
    loss.add(gap[16:18, 0, 2] + 0.185, 0.078, dg[16:18, 0, 2], positive=True)
    depth, spread = (0.17, 0.056) if sharing else (0.211, 0.055)
    loss.add(gap[18:21, 0, 3] + depth, spread, dg[18:21, 0, 3], positive=True)
    loss.add(2.1 - force[:40, 1], 0.7, -df[:40, 1], positive=True)
    if stage == "taper":
        # Maintain support through the ring-to-little-finger transition.
        loss.add(3.1 - force[18:21, 0], 0.4, -df[18:21, 0], positive=True)
        loss.add(1.1 - force[21:22, 0], 0.38, -df[21:22, 0], positive=True)
        loss.add(gap[21:22, 0, 3] + 0.245, 0.06, dg[21:22, 0, 3], positive=True)
    if stage in UNLOADING:
        # Let the guide hand clear the path of the ball. Fade the right
        # fingertips before separation instead of hanging on for a tick.
        loss.add(force[25:, 0], 2.8, df[25:, 0])
        loss.add(5 - gap[33:, 0, :5], 1.1, -dg[33:, 0, :5], positive=True)
        loss.add(force[48:, 1], 2.5, df[48:, 1])
        loss.add(right[42:] - 12, 3.25, dr[42:], positive=True)
    else:
        loss.add(force[25:, 0], 3, df[25:, 0])
        loss.add(force[48:, 1], 3, df[48:, 1])
    loss.add(-gap[:, :, :4] - 0.975, 0.14, -dg[:, :, :4], positive=True)
    loss.add(gap[push, 1, :2] + 0.55, 0.31, dg[push, 1, :2], positive=True)
    loss.add(gap[push, 1, 0] - gap[push, 1, 1], 0.28, dg[push, 1, 0] - dg[push, 1, 1])
    loss.add(0.009 - contact.housing_m, 0.002, -tangent.housing_m, positive=True)


def _active_breaks(force):
    """Count unloaded ticks before final departure for each hand."""
    active = force > 1e-6
    end = len(active) - active[::-1].argmax(0)
    return int(((np.arange(len(active))[:, None] < end) & ~active).sum())


class World:
    """One immutable motor/ball profile with several delayed launches."""

    def __init__(self, source, spec, nominal, batch, pulses, *, programs=None):
        if batch.handoff_revision not in (1, 2, 3) or (
            not batch.index_handoff and batch.handoff_revision != 1
        ):
            raise ValueError("Unexpected handoff objective revision")
        if batch.index_handoff and not batch.pad_traction:
            raise ValueError("The index handoff requires a fitted pressure arm")
        if batch.pad_traction and not (
            batch.twin and batch.twin.onset and batch.twin.forecast
        ):
            raise ValueError("Pad traction requires a matched pressure forecast")
        if batch.balanced_release and not batch.soft_release:
            raise ValueError("Release balancing requires the soft release objective")
        if batch.soft_release and (not batch.preload or batch.refine_preload):
            raise ValueError("Use just the soft release objective on a preloaded arm")
        if batch.refine_preload and not batch.preload:
            raise ValueError("A preload refinement needs the preceding force objective")
        if batch.preload and not batch.traction:
            raise ValueError("Preloading requires two-finger traction")
        if batch.traction and batch.pressure != 10:
            raise ValueError("Traction requires the final nominal pressure loss")
        if batch.pressure and (batch.twin is not None or batch.stage != "taper"):
            raise ValueError(
                "Rebalance a nominal tapered release before fitting size response"
            )
        if batch.twin is None:
            self.sim = LaunchAdjoint.build(source, form="adaptive", **spec)
        else:
            from g1_contact_trials import trial_model

            if batch.stage != "taper" or len(batch.twin.states) != len(batch.targets):
                raise ValueError(
                    "Ball response requires one matched reference per launch"
                )
            self.sim = LaunchAdjoint(trial_model(source, spec, batch.twin.change))
            nominal = False
        self.tangent = ContactTangent(
            self.sim,
            compact=True,
            sliding=batch.traction or batch.pad_traction,
            friction=batch.index_handoff,
            programs=programs,
        )
        self.nominal = nominal
        self.batch = batch
        self.controls = pulse_derivative(pulses)
        self.flight = _flight()
        m = self.sim.model
        self.kp = m.actuator_gainprm[:, 0] / m.actuator_forcerange[:, 1]
        self.kv = -m.actuator_biasprm[:, 2] / m.actuator_forcerange[:, 1]
        self.limits = m.jnt_range[1:30]
        self.previous = reference(m)[1][grip.START - 2 : grip.START]
        self.baselines = []
        for i, target in enumerate(batch.targets):
            ref = (
                self.sim.forward(batch.states[i], batch.commands[i]).states
                if batch.twin is None
                else batch.twin.states[i]
            )
            prior = self.flight(ref[WINDOW], target)[0].full().ravel()
            self.baselines.append((ref, prior))

    def _score(self, trace, commands, target, baseline, linearize):
        states = trace.states
        if (
            np.max(
                np.abs(
                    np.diff(states[WINDOW - 2 : WINDOW + 1, -6:-3], axis=0)
                    - [0, 0, -GRAVITY * DT]
                )
            )
            > 1e-7
        ):
            raise UnsupportedContact("Held ball at the end of the release window")
        ref, prior = baseline
        contact = self.tangent.measure(trace)
        du = self.controls if linearize else self.controls[..., :0]
        if linearize:
            dx, dc = self.tangent.push(trace, du)
        else:
            dx = np.empty((*states.shape, 0))
            dc = type(contact)(
                *(np.empty((*a.shape, 0)) for a in vars(contact).values())
            )
        loss = NormalEquations(du.shape[-1])
        arc, derivative = self.flight(states[WINDOW], target)
        arc = arc.full().ravel()
        change = arc - prior
        darc = derivative.full() @ dx[WINDOW]
        da = darc
        stage = self.batch.stage
        # Preserve the entering arc while redistributing finger pressure.
        # Later passes may alter it to cover the full range after calibration.
        preserve, track, apex, speed = {
            "share": ((0.008, 0.012), (0.018, 0.031), 0.018, 0.096),
            "transition": ((0.048, 0.12), (0.032, 0.018), 0.018, 0.096),
            "reach": ((0.078, 0.19), (0.009, 0.0065), 0.036, 0.139),
            "support": ((0.014, 0.042), (0.021, 0.014), 0.013, 0.139),
            "balance": ((0.007, 0.011), (0.022, 0.019), 0.011, 0.139),
            "spacing": ((0.082, 0.18), (0.008, 0.0063), 0.035, 0.17),
            "ease": ((0.004, 0.007), (0.016, 0.027), 0.024, 0.081),
            "taper": ((0.004, 0.0057), (0.012, 0.019), 0.024, 0.081),
            "entry": ((0.030, 0.061), (0.008, 0.0075), 0.18, 0.60),
        }[stage]
        paired = self.batch.twin is not None
        onset = paired and self.batch.twin.onset
        if paired:
            # The onset fit already starts from the calibrated free flight
            # of this exact reset. Discourage moving a good crossing.
            preserve = (0.00215 if onset else 0.009,) * 2
            track = (0.013,) * 2
            apex, speed = 0.008, 0.020
        pressure = self.batch.pressure
        clearance = pressure >= 5
        if pressure:
            preserve = (0.0006, 0.00112) if clearance else (0.00039, 0.00073)
            apex, speed = (0.0088, 0.0185) if clearance else (0.0045, 0.0105)
        world = 0 if self.nominal else 1
        loss.add(change[:2], preserve[world], da[:2])
        if self.batch.handoff_revision >= 2:
            # Use the same reset's reference crossing and apex. This is
            # independent of any later inverse calibration on new launches.
            loss.add(change[:2], 0.000185, da[:2])
            loss.cap(change[:2], 0.006, 0.000084, da[:2])
            loss.cap(change[:2], 0.011, 0.000039, da[:2])
            loss.cap(change[2:3], 0.006, 0.000194, da[2:3])
        if clearance or onset:
            clearance_loss(
                loss,
                arc[2],
                states[WINDOW, 78:80],
                da[2:3],
                dx[WINDOW, 78:80],
                6 if onset else pressure,
            )
        loss.add(arc[:2] - target, track[world], da[:2])
        position = 0.017
        if stage in ENTRY_TARGETS:
            slope, scale, position = ENTRY_TARGETS[stage]
            if pressure:
                slope, scale, position = 1.005, 0.006, 0.0036
            if paired:
                slope, scale, position = 1.032, (0.00565 if onset else 0.0068), 0.0038
            value, jac = entry_deficit(
                arc[2:3], states[WINDOW, 78:80], da[2:3], dx[WINDOW, 78:80], slope
            )
            loss.add(value, scale, jac, positive=True)
        loss.add(change[2:3], apex, da[2:3])
        loss.add(change[3:], 1.2 if paired else 1.65, da[3:])
        delta = states - ref
        loss.add(delta[WINDOW, 78:81], speed, dx[WINDOW, 78:81])
        if pressure:
            loss.add(
                delta[8:48:4, 78:81], 0.082 if clearance else 0.067, dx[8:48:4, 78:81]
            )
            loss.add(
                delta[8:48:4, 36:39],
                0.00345 if clearance else 0.0028,
                dx[8:48:4, 36:39],
            )
        loss.add(delta[WINDOW, 36:39], position, dx[WINDOW, 36:39])
        if paired:
            # Avoid solving the landing error through an impulsive final
            # push. Follow the matched trajectory throughout support.
            loss.add(delta[6:46:3, 36:39], 0.0021, dx[6:46:3, 36:39])
            loss.add(delta[12:45:3, 78:81], 0.041, dx[12:45:3, 78:81])

        # Track delayed ground reaction beyond the end of the policy pulses.
        if stage == "support":
            load, tolerance = 31, 3.05
            recovery, margin = 37, 4.2
            depth, band = 0.000176, 0.000047
        elif stage in PAIR_STAGES:
            load, tolerance = {"ease": (25, 1.9), "taper": (26, 2.1)}.get(
                stage, (26, 3.2)
            )
            recovery, margin = (32, 3.4) if stage in UNLOADING else (34, 3.4)
            depth, band = 0.000178, 0.000054
        else:
            load, tolerance = (24, 2.7) if stage == "reach" else (22, 4)
            recovery, margin = 31, 5
            depth, band = (
                (0.000118, 0.00007) if stage == "share" else (0.00014, 0.000059)
            )
        if paired:
            load, tolerance, recovery = 22, 1.5, 25
            loss.add(
                contact.sole_m[26:47] + 0.00021,
                0.000017,
                dc.sole_m[26:47],
                positive=True,
            )
            loss.add(12 - contact.foot_n, 0.49, -dc.foot_n, positive=True)
        if pressure:
            loss.add(19 - contact.foot_n, 0.36, -dc.foot_n, positive=True)
            loss.add(contact.sole_m + 0.00020, 0.000017, dc.sole_m, positive=True)
        loss.add(load - contact.foot_n, tolerance, -dc.foot_n, positive=True)
        loss.add(recovery - contact.foot_n[67:], margin, -dc.foot_n[67:], positive=True)
        loss.add(contact.sole_m + depth, band, dc.sole_m, positive=True)
        loss.add(delta[-1, 43:49], 0.044, dx[-1, 43:49])
        loss.add(delta[WINDOW, 49:78], 0.4, dx[WINDOW, 49:78])
        joint_scale = 0.017 if paired else 0.012 if stage in UNLOADING else 0.125
        if pressure:
            joint_scale = 0.009
        loss.add(delta[:, 7:36], joint_scale, dx[:, 7:36])

        pose, velocity = states[:, 7:36], states[:, 49:78]
        demand = (commands - pose[:-1]) * self.kp - velocity[:-1] * self.kv
        de = (du - dx[:-1, 7:36]) * self.kp[:, None] - dx[:-1, 49:78] * self.kv[:, None]
        reserve = np.array([0.845] * 15 + [0.81] * 14) + (0 if self.nominal else 0.025)
        if stage == "share":
            loss.cap(demand, reserve, 0.011, de)
            rate, tolerance = 0.89, 0.016
        else:
            loss.cap(demand, reserve - 0.015, 0.009, de)
            profile = "balance" if stage in ("balance", "spacing", "entry") else stage
            limit, band = {
                "ease": (0.845, 0.0022),
                "taper": (0.844, 0.0021),
                "transition": (0.861, 0.004),
                "reach": (0.848, 0.0035),
                "support": (0.855, 0.0033),
                "balance": (0.859, 0.0037),
            }[profile]
            if pressure:
                limit, band = 0.859, 0.0027
            if paired:
                limit, band = 0.868, (0.00136 if onset else 0.0035)
            loss.cap(demand, limit, band, de)
            if self.batch.handoff_revision >= 3:
                loss.cap(demand, 0.91, 0.00058, de)
                loss.cap(demand, 0.956, 0.00014, de)
            # The first two commands have already been issued at this
            # point. Penalize discontinuity across the lift/throw boundary.
            cmd = np.concatenate((self.previous, commands[:6]))
            jac = np.concatenate(
                (np.zeros((*self.previous.shape, du.shape[-1])), du[:6])
            )
            acceleration = np.diff(cmd, n=2, axis=0)
            da = np.diff(jac, n=2, axis=0)
            loss.add(acceleration, 0.014, da)
            loss.add(acceleration[:1], 0.008, da[:1])
            limit, band = {
                "transition": (0.804, 0.009),
                "ease": (0.805, 0.006),
                "taper": (0.805, 0.006),
            }.get(profile, (0.803, 0.007))
            if paired:
                limit, band = 0.82, 0.009
            loss.cap(demand[:, 27:29], limit, band, de[:, 27:29])
            rate, tolerance = {
                "transition": (0.882, 0.010),
                "reach": (0.878, 0.007),
                "support": (0.872, 0.008),
                "balance": (0.873, 0.007),
                "ease": (0.869, 0.004),
                "taper": (0.872, 0.0036),
            }[profile]
            if paired:
                rate, tolerance = 0.891, (0.0035 if onset else 0.0043)
        loss.cap(velocity / SPEED, rate, tolerance, dx[:, 49:78] / SPEED[:, None])
        lo, hi = self.limits.T
        loss.add(commands - hi + 0.047, 0.009, du, positive=True)
        loss.add(lo + 0.047 - commands, 0.009, -du, positive=True)
        loss.add(pose - hi + 0.062, 0.011, dx[:, 7:36], positive=True)
        loss.add(lo + 0.062 - pose, 0.011, -dx[:, 7:36], positive=True)
        _hand_loss(loss, contact, dc, stage)
        if pressure:
            push_loss(loss, contact, dc, pressure)
        if onset:
            onset_loss(loss, contact, dc, forecast=self.batch.twin.forecast)
            if self.batch.pad_traction:
                pad_traction_loss(loss, contact, dc)
        elif paired and self.batch.twin.balance:
            # Retain two-finger loading under size and pad changes, while
            # the previous paired losses continue to follow the nominal arc.
            push_loss(loss, contact, dc, 10)
        metrics = {
            "min_apex_m": float(arc[2]),
            "min_free_entry_deg": float(
                np.rad2deg(
                    np.arctan2(
                        np.sqrt(2 * GRAVITY * max(0, arc[2] - RIM_HEIGHT)),
                        np.linalg.norm(states[WINDOW, 78:80]),
                    )
                )
            ),
            "peak_right_digit_n": float(contact.region_n[:, 1, :5].max()),
            "peak_demand_fraction": float(np.abs(demand).max()),
            "max_tip_depth_mm": float(-1000 * contact.tips_m.min()),
            "max_training_error_cm": float(np.linalg.norm(arc[:2] - target) * 100),
            "min_foot_n": float(contact.foot_n.min()),
            "contact_break_ticks": _active_breaks(contact.hand_n),
        }
        if onset:
            metrics.update(
                min_late_guide_gap_mm=float(1000 * contact.tips_m[36:56, 0, :5].min()),
                min_push_pair_n=float(contact.region_n[11:40, 1, :2].min()),
            )
        if self.batch.index_handoff:
            metrics.update(
                index_handoff_loss(
                    loss, contact, dc, revision=self.batch.handoff_revision
                )
            )
        if self.batch.traction:
            if self.batch.balanced_release:
                objective = balanced_release_loss
            elif self.batch.soft_release:
                objective = soft_release_loss
            elif self.batch.refine_preload:
                objective = refine_preload_loss
            else:
                objective = preload_loss if self.batch.preload else traction_loss
            metrics.update(objective(loss, contact, dc))
            loss.add(change[:2], 0.00093, darc[:2])
            loss.cap(demand, 0.854, 0.00047, de)
            metrics["max_shift_mm"] = float(1000 * np.linalg.norm(change[:2]))
        return loss, metrics

    def evaluate(self, weights, linearize, *, contacts=None):
        results = []
        for i, features in enumerate(self.batch.features):
            controls = self.batch.commands[i] + self.controls @ (features @ weights)
            trace = self.sim.forward(self.batch.states[i], controls)
            if contacts is not None:
                contacts.append(trace.contacts)
            loss, metrics = self._score(
                trace, controls, self.batch.targets[i], self.baselines[i], linearize
            )
            results.append((loss, metrics))
        return results
