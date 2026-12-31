"""Native observations and least-squares penalties for the G1 arm transfer.

The two hands stay rigid. The fit changes arm commands, never contact
locations, integration clocks or the force threshold used for reporting.
Time windows refer to command ticks before the actuator queue.
"""

from dataclasses import dataclass

import numpy as np
from g1_arm_handoff import BEGIN, Motion
from g1_contact_loss import NormalEquations
from g1_entry_loss import aperture
from g1_rise_design import START
from g1_rise_loss import drive_demand
from g1_rise_sharing import other_load_gate
from g1_substep_release import free_flight

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.finger_loads import PUSH
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT, SPEED

INDEX = REGIONS.index("index")
MIDDLE = REGIONS.index("middle")
RING = REGIONS.index("ring")


@dataclass(frozen=True)
class Sample:
    motion: Motion
    factor: int
    prefix: int
    arm: np.ndarray
    darm: np.ndarray
    demand: np.ndarray
    ddemand: np.ndarray
    xy: np.ndarray
    dxy: np.ndarray
    apex: float
    dapex: np.ndarray
    clearance: np.ndarray
    dclearance: np.ndarray
    offset: np.ndarray
    travel: np.ndarray

    def ticks(self, first, stop):
        return slice((first - BEGIN) * self.factor, (stop - BEGIN) * self.factor)

    @property
    def step_ms(self):
        return DT * 1000 / self.factor


def measure(world, case, motion):
    """Include actuator demand before clipping and off-centre entry."""
    f = world.factor
    state, dx = motion.states, motion.dstate
    demand, ddemand = drive_demand(
        world.sim.model, state, dx, motion.commands, motion.dcommand
    )
    xy, dxy, apex, da = free_flight(state[-1], dx[-1], DT / f)
    offset = xy - case.readout.target
    gap, gx, gh, gv = aperture(offset, state[-1, 78:80], apex)
    gap -= world.radius_mm * 0.001
    dg = gx @ dxy + gh[:, None] * da + gv @ dx[-1, 78:80]
    c = motion.contact
    region = slice(0, (239 - BEGIN) * f)
    speed = np.linalg.norm(c.slip_m_s[region], axis=-1)
    travel = (speed * (c.tip_normal_n[region] > 0.1)).sum(0) * 2 / f
    arm, darm = world.arm(state, dx)
    return Sample(
        motion,
        f,
        len(case.readout.prefix),
        arm,
        darm,
        demand,
        ddemand,
        xy,
        dxy,
        apex,
        da,
        gap,
        dg,
        offset,
        travel,
    )


def metrics(x, old):
    """Report real 0.1 N loaded durations separately from signed distances."""
    ix = x.ticks
    motion = x.motion
    c = motion.contact
    force = c.region_n
    load = force[ix(BEGIN, 228)]
    single = (load > 0.1).sum(-1) == 1
    pair = c.tip_normal_n[ix(*PUSH), 1, :2]
    handoff = ix(201, 229)
    distance = c.tips_m[handoff, 1, INDEX]
    targets = motion.commands[ix(grip.START - 5, grip.START + 6)][:: x.factor, 15:]
    diff = np.diff(targets, axis=0)
    state = motion.states
    duration = x.step_ms
    speed = np.linalg.norm(c.slip_m_s[ix(BEGIN, 239)], axis=-1)
    normal = c.tip_normal_n[ix(BEGIN, 239)]
    return dict(
        min_arm_mm=x.arm.min() * 1000,
        max_command_jump_rad=np.linalg.norm(diff[4]),
        max_step_rad=np.abs(diff).max(),
        max_command_acceleration_rad=np.abs(np.diff(diff, axis=0)).max(),
        max_pose_acceleration_rad=np.abs(
            np.diff(state[:: x.factor, 22:36], axis=0, n=2)
        ).max(),
        mean_right_single_ms=single[:, 1].sum() * duration,
        mean_left_single_ms=single[:, 0].sum() * duration,
        mean_both_single_ms=single.all(1).sum() * duration,
        mean_unloaded_index_ms=(c.tip_normal_n[handoff, 1, 0] <= 0.1).sum() * duration,
        mean_opening_mm=max(0.0, distance.max() * 1000),
        max_opening_mm=max(0.0, distance.max() * 1000),
        mean_right_travel_mm=x.travel[1].sum(),
        mean_left_travel_mm=x.travel[0].sum(),
        mean_weighted_speed_mm_s=1000
        * (speed * normal).sum()
        / max(1e-12, normal.sum()),
        max_shift_mm=np.linalg.norm(x.xy - old.xy) * 1000,
        max_error_mm=np.linalg.norm(x.offset) * 1000,
        min_clearance_mm=x.clearance.min() * 1000,
        max_demand=np.abs(x.demand).max(),
        max_speed=np.max(np.abs(state[:, 49:78]) / SPEED),
        max_digit_n=force.max(),
        min_push_n=pair.min(),
        min_hand_n=load.sum(-1).min(),
        min_sole_n=c.foot_n.min(),
        min_guard_mm=c.housing_m.min() * 1000,
    )


def aggregate(rows):
    stats = {"mean": np.mean, "min": np.min, "max": np.max}
    return {
        k: float(stats[k.split("_", 1)[0]]([row[k] for row in rows])) for k in rows[0]
    }


def _support(loss, x, old):
    """Close the index gap gradually while preserving the guide hand."""
    ix = x.ticks
    c, dc = x.motion.contact, x.motion.tangent
    before = old.motion.contact
    force, df = c.region_n, dc.region_n
    handoff = ix(201, 229)
    delta = c.tips_m[handoff, 1, INDEX]
    dx = dc.tips_m[handoff, 1, INDEX]
    loss.add(delta + 0.00031, 0.0000075, dx, positive=True)
    loss.add(-delta - 0.001115, 0.000040, -dx, positive=True)
    # Region order is middle/index/ring. Tip channels are index/middle/ring.
    loss.add(
        3.7 - c.tip_normal_n[handoff, 1, 0],
        0.081,
        -dc.tip_normal_n[handoff, 1, 0],
        positive=True,
    )
    loss.add(
        2.2 - c.tip_normal_n[handoff, 1, 1],
        0.21,
        -dc.tip_normal_n[handoff, 1, 1],
        positive=True,
    )

    first = ix(BEGIN, 201)
    idx = np.argsort(before.tips_m[first, 1, :3], axis=-1)[:, 1]
    ids = np.arange(len(idx))
    loss.add(
        c.tips_m[ids, 1, idx] + 0.000156,
        0.000029,
        dc.tips_m[ids, 1, idx],
        positive=True,
    )
    active = ix(BEGIN, 227)
    for side in (0, 1):
        second = np.argsort(c.tips_m[active, side, :3], axis=-1)[:, 1]
        k = np.arange(len(second))
        loss.add(
            c.tips_m[k, side, second] + 0.00021,
            0.000040,
            dc.tips_m[k, side, second],
            positive=True,
        )
        hand = force[active, side].sum(-1)
        for level, scale in ((4.2, 0.044), (2.0, 0.003)):
            loss.add(level - hand, scale, -df[active, side].sum(-2), positive=True)
    loss.add(force - before.region_n, 2.85, df)
    loss.add(force - 28.0, 0.155, df, positive=True)
    loss.add(force - 34.0, 0.038, df, positive=True)
    push = ix(*PUSH)
    for level, width in (
        (6.4, 0.035),
        (4.0, 0.0098),
        (3.15, 0.0023),
        (2.0, 0.001),
        (1.0, 0.00035),
    ):
        loss.add(
            level - c.tip_normal_n[push, 1, :2],
            width,
            -dc.tip_normal_n[push, 1, :2],
            positive=True,
        )
    loss.add(
        -c.tips_m[:, :, :3] - 0.001235, 0.000018, -dc.tips_m[:, :, :3], positive=True
    )
    loss.add(0.001 - c.housing_m, 0.00002, -dc.housing_m, positive=True)
    loss.add(14.0 - c.foot_n, 0.35, -dc.foot_n, positive=True)


def _flight(loss, x, old, aim_scale):
    m = x.motion
    state, dx = m.states, m.dstate
    u, du = m.commands, m.dcommand
    before = old.motion
    for level, width in (
        (0.855, 0.00088),
        (0.900, 0.00022),
        (0.927, 0.000059),
        (0.951, 0.000014),
    ):
        loss.cap(x.demand, level, width, x.ddemand)
        loss.cap(state[:, 49:78] / SPEED, level, width, dx[:, 49:78] / SPEED[:, None])
    dist = x.xy - old.xy
    loss.add(dist, aim_scale, x.dxy)
    loss.add(x.offset, 0.00068, x.dxy)
    for target, tol in (
        (0.014, 0.00017),
        (0.009, 0.000039),
        (0.007, 0.0000075),
        (0.004, 0.0000029),
    ):
        loss.add(target - x.clearance, tol, -x.dclearance, positive=True)
    norm = np.sqrt(dist @ dist + 1e-10)
    for limit, width in ((0.014, 0.000032), (0.021, 0.000006)):
        loss.add(
            np.array([norm - limit]),
            width,
            ((dist / norm) @ x.dxy)[None],
            positive=True,
        )
    loss.add(state[-1, 78:80] - before.states[-1, 78:80], 0.007, dx[-1, 78:80])
    loss.add(np.array([x.apex - old.apex]), 0.007, x.dapex[None])
    loss.add(state[-1, 81:84] - before.states[-1, 81:84], 0.18, dx[-1, 81:84])
    loss.add(u - before.commands, 0.009, du)
    late = x.ticks(grip.START, 302)
    loss.add(u[late] - before.commands[late], 0.006, du[late])
    loss.add(state[:, 7:36] - before.states[:, 7:36], 0.031, dx[:, 7:36])
    early = x.ticks(BEGIN, 250)
    loss.add(
        state[early, 36:39] - before.states[early, 36:39], 0.0013, dx[early, 36:39]
    )


@dataclass(frozen=True)
class Slide:
    speed: np.ndarray
    dspeed: np.ndarray
    travel: np.ndarray
    dtravel: np.ndarray


def _sliding(loss, x, old, scale):
    """Use a fixed teacher mask as well as the current smooth load gate."""
    b = x.ticks(BEGIN, 239)
    step = x.step_ms
    c, dc = x.motion.contact, x.motion.tangent
    before = old.motion.contact
    relative = c.slip_m_s[b]
    speed = np.sqrt(np.sum(relative**2, axis=-1) + 0.00035**2)
    dspeed = np.einsum("...i,...ij->...j", relative / speed[..., None], dc.slip_m_s[b])
    w = c.tip_normal_n[b]
    dw = dc.tip_normal_n[b]
    fraction = w * w / (w * w + 0.25**2)
    dfraction = (2 * w * 0.25**2 / (w * w + 0.25**2) ** 2)[..., None] * dw
    travel = step * np.sum(speed * fraction, axis=0)
    dtravel = step * np.sum(
        dspeed * fraction[..., None] + speed[..., None] * dfraction, axis=0
    )
    mask = before.tip_normal_n[b] > 0.1
    fixed = step * np.sum(speed * mask, axis=0)
    dfixed = step * np.sum(dspeed * mask[..., None], axis=0)
    loss.add(fixed - 0.90 * old.travel, scale * 2.5, dfixed, positive=True)
    loss.add(travel - 0.94 * old.travel, scale * 3.1, dtravel, positive=True)
    loss.add(
        travel.sum(1) - 0.945 * old.travel.sum(1), scale, dtravel.sum(1), positive=True
    )
    loss.add(speed - 0.068, 0.010, dspeed, positive=True)
    factor = np.sqrt(np.maximum(0.0, before.tip_normal_n[b]) + 0.20)
    loss.add((speed - 0.041) * factor, 0.014, dspeed * factor[..., None], positive=True)
    return Slide(speed, dspeed, travel, dtravel)


def _readout(loss, x, old, scale):
    """Regularize encoder drift independently of the measured, rounded query."""
    motion = x.motion
    f = x.factor
    n = grip.WINDOWS * grip.SAMPLES - x.prefix
    stop = (n - (BEGIN - START)) * f + 1
    part = slice(f, stop, f)
    joints = (part, slice(7 + grip.JOINTS.start, 7 + grip.JOINTS.stop))
    delta = motion.states[joints] - old.motion.states[joints]
    slope = motion.dstate[joints]
    count = grip.WINDOWS - grip.EARLY_WINDOWS
    pad = (count * grip.SAMPLES - len(delta), 0)
    shape = (count, grip.SAMPLES, grip.CHANNELS)
    db = (
        np.pad(slope, (pad, (0, 0), (0, 0)))
        .reshape(*shape, slope.shape[-1])
        .mean(axis=1)
    )
    av = np.pad(delta, (pad, (0, 0))).reshape(shape).mean(axis=1)
    loss.add(av, scale, db)


def _smooth(loss, x, old):
    """Penalize steps and second differences on the motor clock."""
    f = x.factor
    ix = x.ticks
    u, du = x.motion.commands, x.motion.dcommand
    loss.add(
        np.diff(u[::f] - old.motion.commands[::f], axis=0),
        0.0026 / np.sqrt(f),
        np.diff(du[::f], axis=0),
    )
    area = ix(202, 239)
    delta = np.diff(u[area][::f, 15:], axis=0)
    ddelta = np.diff(du[area][::f, 15:], axis=0)
    acc = np.diff(delta, axis=0)
    dacc = np.diff(ddelta, axis=0)
    w = 0.00047
    loss.add(acc, w / np.sqrt(f), dacc)
    loss.cap(acc, 0.019, 0.43 * w / np.sqrt(f), dacc)
    loss.cap(delta, 0.085, 0.86 * w / np.sqrt(f), ddelta)
    loss.cap(delta, 0.11, 0.24 * w / np.sqrt(f), ddelta)


def _transfer(loss, x, old, slide, sharing):
    """Keep a second pad nearby as the strongest digit changes."""
    ix = x.ticks
    c, dc = x.motion.contact, x.motion.tangent
    force, df = c.region_n, dc.region_n
    active = ix(203, 229)
    loss.add(
        force[active, 1, MIDDLE] - 23.8, 0.115, df[active, 1, MIDDLE], positive=True
    )
    first = ix(195, 201)
    loss.add(
        c.tips_m[first, 1, INDEX] + 0.000205,
        0.000029,
        dc.tips_m[first, 1, INDEX],
        positive=True,
    )
    ring = ix(185, 191)
    loss.add(
        c.tips_m[ring, 1, RING] + 0.000155,
        0.000042,
        dc.tips_m[ring, 1, RING],
        positive=True,
    )
    for side, scale in enumerate((0.000031, 0.000023)):
        region = ix(BEGIN, 227)
        gaps = c.tips_m[region, side, :3]
        dgaps = dc.tips_m[region, side, :3]
        main = np.argmax(force[region, side, :3], axis=1)
        indices = np.argmin(
            np.where(np.arange(3) == main[:, None], np.inf, gaps), axis=1
        )
        ks = np.arange(len(gaps))
        loss.add(gaps[ks, indices] + 0.00028, scale, dgaps[ks, indices], positive=True)

    # Reopening during the approach or unloading both supporting pads.
    key = ix(204, 229)
    gate, dgate = other_load_gate(force[key, 1], df[key, 1])
    loss.add(gate, 0.0112, dgate)
    for start, end in ((192, 201), (212, 228)):
        g = c.tips_m[ix(start, end), 1, INDEX]
        dg = dc.tips_m[ix(start, end), 1, INDEX]
        loss.add(np.diff(g), 0.000004, np.diff(dg, axis=0), positive=True)

    later = ix(231, 264)
    ref = old.motion.contact.tip_normal_n[later, 1, :2]
    loss.add(c.tip_normal_n[later, 1, :2] - ref, 0.14, dc.tip_normal_n[later, 1, :2])
    m = x.demand[later]
    for level, width in ((0.021, 0.0008), (0.046, 0.00034), (0.068, 0.00017)):
        loss.add(
            abs(m) - abs(old.demand[later]) - level,
            width,
            x.ddemand[later] * np.sign(m)[..., None],
            positive=True,
        )
    loss.add(force - 32.0, 0.032, df, positive=True)
    limits = ((0.945, 0.0037), (0.994, 0.00198)) if sharing else ((0.968, 0.0054),)
    for level, width in limits:
        loss.add(
            slide.travel.sum(1) - level * old.travel.sum(1),
            width,
            slide.dtravel.sum(1),
            positive=True,
        )

    for first, last, level, width in (
        (190, 202, 0.00018, 0.000014),
        (210, 228, 0.00028, 0.0000053),
    ):
        active = ix(first, last)
        loss.add(
            c.tips_m[active, 1, INDEX] + level,
            width,
            dc.tips_m[active, 1, INDEX],
            positive=True,
        )
    seam = ix(grip.START, 228)
    loss.add(
        x.motion.commands[seam, 15:] - old.motion.commands[seam, 15:],
        0.0022,
        x.motion.dcommand[seam, 15:],
    )
    # Explicit clearance from the torso protects high reach and low lag.
    for limit, scale in (
        (0.0023, 0.000009),
        (0.00187, 0.0000031),
        (0.00153, 0.0000011),
        (0.001315, 0.00000041),
    ):
        loss.add(limit - x.arm, scale, -x.darm, positive=True)
    loss.add(old.arm - 0.00041 - x.arm, 0.000019, -x.darm, positive=True)


def _share(loss, x, old, slide):
    """Reduce loaded speed without simply lifting a finger off the ball."""
    ix = x.ticks
    c, dc = x.motion.contact, x.motion.tangent
    before = old.motion.contact
    b = ix(BEGIN, 239)
    for side in (0, 1):
        load = c.tip_normal_n[b, side]
        dl = dc.tip_normal_n[b, side]
        w0 = before.tip_normal_n[b, side]
        velocity = slide.speed[:, side]
        dv = slide.dspeed[:, side]
        total = load.sum()
        if total <= 0 or w0.sum() <= 0:
            raise UnsupportedContact("No loaded fingers during the handoff")
        v0 = np.sqrt((before.slip_m_s[b, side] ** 2).sum(-1) + 0.00035**2)
        vbar = (velocity * load).sum() / total
        vref = (v0 * w0).sum() / w0.sum()
        dbar = (dl * (velocity - vbar)[..., None] + dv * load[..., None]).sum(
            (0, 1)
        ) / total
        loss.add(np.array([vbar - vref * 0.91]), 0.000022, dbar[None], positive=True)
        loss.add(np.array([vbar - vref * 0.991]), 0.000009, dbar[None], positive=True)
        loss.add(
            (velocity - 0.055) * np.sqrt(w0 + 0.18),
            0.005,
            dv * np.sqrt(w0 + 0.18)[..., None],
            positive=True,
        )
    active = ix(184, 228)
    gate, dg = other_load_gate(c.region_n[active, 1], dc.region_n[active, 1])
    base = other_load_gate(before.region_n[active, 1])
    step = x.step_ms
    time = step * gate.sum()
    dtime = step * dg.sum(0)
    for ratio, scale in ((0.48, 0.061), (0.90, 0.025)):
        loss.add(
            np.array([time - ratio * step * base.sum()]),
            scale,
            dtime[None],
            positive=True,
        )
    loss.add(
        c.tips_m[active, 1, INDEX] + 0.00024,
        0.000018,
        dc.tips_m[active, 1, INDEX],
        positive=True,
    )
    final = ix(209, 229)
    loss.add(
        c.tips_m[final, 1, INDEX] + 0.000275,
        0.0000039,
        dc.tips_m[final, 1, INDEX],
        positive=True,
    )


def _reserve(loss, x, old, slide):
    """Keep difficult shots inside the same workspace and approach cone."""
    ix = x.ticks
    c, dc = x.motion.contact, x.motion.tangent
    handoff = ix(201, 229)
    gap = c.tips_m[handoff, 1, INDEX]
    derivative = dc.tips_m[handoff, 1, INDEX]
    loss.add(gap - 0.000028, 0.0000021, derivative, positive=True)
    loss.add(gap - 0.00042, 0.00000068, derivative, positive=True)
    dist = x.xy - old.xy
    norm = np.sqrt(dist @ dist + 1e-10)
    for limit, width in ((0.009, 0.000010), (0.014, 0.0000049)):
        loss.add(
            np.array([norm - limit]),
            width,
            ((dist / norm) @ x.dxy)[None],
            positive=True,
        )
    b = ix(*PUSH)
    loss.add(
        2.85 - c.tip_normal_n[b, 1, :2],
        0.00073,
        -dc.tip_normal_n[b, 1, :2],
        positive=True,
    )
    active = ix(BEGIN, 228)
    loss.add(
        2.6 - c.region_n[active].sum(-1),
        0.00178,
        -dc.region_n[active].sum(-2),
        positive=True,
    )
    loss.add(
        slide.travel.sum(1) - 0.990 * old.travel.sum(1),
        0.00130,
        slide.dtravel.sum(1),
        positive=True,
    )


def _bridge(loss, x, old):
    """Avoid briefly reopening after the index first catches the ball."""
    ix = x.ticks
    c, dc = x.motion.contact, x.motion.tangent
    force, df = c.region_n, dc.region_n
    bridge = ix(206, 227)
    gate, dgate = other_load_gate(force[bridge, 1], df[bridge, 1])
    g = c.tips_m[bridge, 1, INDEX]
    dg = dc.tips_m[bridge, 1, INDEX]
    loss.add(g + 0.00035, 0.0000021, dg, positive=True)
    loss.add(
        2.45 - c.tip_normal_n[bridge, 1, 0],
        0.0082,
        -dc.tip_normal_n[bridge, 1, 0],
        positive=True,
    )
    loss.add(gate, 0.0048, dgate)
    loss.add(
        c.tip_normal_n[bridge, 1, 1] - 20.5,
        0.063,
        dc.tip_normal_n[bridge, 1, 1],
        positive=True,
    )
    close = ix(208, 231)
    loss.add(
        np.diff(c.tip_normal_n[close, 1, :2], axis=0),
        0.080,
        np.diff(dc.tip_normal_n[close, 1, :2], axis=0),
    )
    loss.add(np.diff(g), 0.00000126, np.diff(dg, axis=0), positive=True)
    first = ix(190, 199)
    loss.add(
        c.tips_m[first, 1, INDEX] + 0.00028,
        0.000011,
        dc.tips_m[first, 1, INDEX],
        positive=True,
    )
    k = ix(BEGIN, 228)
    for side in (0, 1):
        active, ds = other_load_gate(force[k, side], df[k, side])
        base = other_load_gate(old.motion.contact.region_n[k, side])
        for desired, tol in ((0.805, 0.018), (0.95, 0.0075)):
            loss.add(
                np.array([active.sum() - desired * base.sum()]),
                tol,
                ds.sum(0)[None],
                positive=True,
            )


@dataclass(frozen=True)
class Stage:
    aim_m: float
    slip_mm: float
    readout_rad: float
    share: bool = False
    reserve: bool = False
    bridge: bool = False


CLOSE = Stage(0.000058, 0.016, 0.0000052)
SHARE = Stage(0.000058, 0.016, 0.000007, share=True)
RESERVE = Stage(0.000024, 0.014, 0.000005, share=True, reserve=True)


BRIDGE = Stage(0.000036, 0.014, 0.000005, share=True, reserve=True, bridge=True)


def residuals(x, old, stage):
    loss = NormalEquations(x.motion.dcommand.shape[-1])
    _support(loss, x, old)
    _flight(loss, x, old, stage.aim_m)
    slide = _sliding(loss, x, old, stage.slip_mm)
    _readout(loss, x, old, stage.readout_rad)
    _smooth(loss, x, old)
    _transfer(loss, x, old, slide, stage.share)
    if stage.share:
        _share(loss, x, old, slide)
    if stage.reserve:
        _reserve(loss, x, old, slide)
    if stage.bridge:
        _bridge(loss, x, old)
    loss.loss /= x.factor
    loss.gradient /= x.factor
    loss.gram /= x.factor
    return loss
