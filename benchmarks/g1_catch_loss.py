"""Jointly fit a queued catch and a subsequent correction on the G1.

All native trajectories start at the end of the second sensor window. A
clamped B-spline straddles the 16 ms inference interval. Only the constant
mode has nonzero coefficients on basis functions whose support intersects
that interval. A correction may depend on sensor readings from tick 44 on.
"""

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from g1_cradle_loss import Terms, wrist_angle
from g1_lift_loss import prefix
from g1_lift_readout import SUPPORT_MODES, UPPER, support_signals
from scipy.interpolate import BSpline

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.arm_clearance import ArmClearance
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N, longest_ms
from embodiedforge.basketball.scene import DT, SPEED

WINDOW = grip.PREPARED_SUPPORT
KNOTS = np.r_[
    [0.0] * 4, [4.0, 8.0, 13.0, 20.0, 29.0, 40.0, 56.0, 74.0, 94.0, 115.0], [142.0] * 4
]
NODES = len(KNOTS) - 4
WIDTH = NODES * UPPER
SHAPE = (SUPPORT_MODES, WIDTH)
FROZEN = np.zeros(SHAPE, dtype=bool)
FROZEN[1:, : np.count_nonzero(KNOTS[:NODES] < WINDOW.preset) * UPPER] = True


@dataclass(frozen=True)
class Stage:
    speed: float
    later: float
    contact: float
    weak_n: float
    guard_m: float
    regularization: float
    prior_rad: float | None = None
    clearance: tuple[float, float] = (0.00127, 0.0000048)
    preload: tuple[float, float] = (0.49, 0.007)
    effort_scale: float | None = None
    grip_speed: float | None = None
    effort_limit: float = 0.90
    shared: tuple[int, int] = (38, 115)
    gap_scale: float | None = None
    arm_clearance: tuple[float, float] | None = None
    midpoint: bool = False
    damped: bool = False

    @property
    def penalties(self):
        return [0.26] + [self.regularization] * (SUPPORT_MODES - 1)


STAGES = (
    Stage(0.0055, 0.0067, 0.96, 0.65, 0.00176, 0.91),
    Stage(0.0046, 0.00535, 0.73, 0.705, 0.00170, 0.88, 0.0018),
    Stage(
        0.0039,
        0.005,
        0.69,
        0.75,
        0.00165,
        0.90,
        0.0026,
        clearance=(0.00115, 0.0000065),
        preload=(0.54, 0.00575),
        effort_scale=0.00052,
        grip_speed=0.0039,
    ),
    Stage(
        0.0041,
        0.0047,
        0.68,
        0.76,
        0.00181,
        0.90,
        0.00180,
        clearance=(0.00134, 0.0000037),
        preload=(0.62, 0.00435),
        effort_scale=0.00045,
        grip_speed=0.00425,
    ),
    Stage(
        0.00355,
        0.00445,
        0.66,
        0.78,
        0.00167,
        0.91,
        0.00116,
        clearance=(0.00122, 0.0000036),
        preload=(0.595, 0.00192),
        effort_scale=0.00029,
        grip_speed=0.00395,
        effort_limit=0.894,
        shared=(36, 114),
        gap_scale=0.00000325,
    ),
    Stage(
        0.00326,
        0.0041,
        0.64,
        0.79,
        0.00167,
        0.91,
        0.00096,
        clearance=(0.00125, 0.000003),
        preload=(0.625, 0.0016),
        effort_scale=0.00034,
        grip_speed=0.0035,
        effort_limit=0.895,
        shared=(35, 116),
        gap_scale=0.0000031,
        arm_clearance=(0.0018, 0.000003),
        midpoint=True,
    ),
    Stage(
        0.00185,
        0.0024,
        0.69,
        0.78,
        0.00163,
        0.91,
        0.00115,
        clearance=(0.00131, 0.0000037),
        preload=(0.679, 0.00205),
        effort_scale=0.00039,
        grip_speed=0.0025,
        effort_limit=0.902,
        shared=(35, 116),
        gap_scale=0.0000031,
        arm_clearance=(0.00165, 0.000003),
    ),
    Stage(
        0.00219,
        0.00308,
        0.69,
        0.78,
        0.00163,
        0.91,
        0.00131,
        clearance=(0.00163, 0.000002),
        preload=(0.697, 0.0012),
        effort_scale=0.00033,
        grip_speed=0.00293,
        effort_limit=0.894,
        shared=(35, 116),
        gap_scale=0.0000031,
        arm_clearance=(0.0021, 0.000003),
        damped=True,
    ),
)
UPDATES = (10, 8, 9, 8)
FIRM_UPDATES = (*UPDATES, 10)
ARM_UPDATES = (*FIRM_UPDATES, 9)
TRACTION_UPDATES = (*ARM_UPDATES, 9)
DAMPED_UPDATES = (*ARM_UPDATES, 7)
DAMPED_LEVEL = len(STAGES) - 1
FRACTION = 0.32
SUSTAINED_UPDATES = (*DAMPED_UPDATES, 6, 6)
RISE_LEVEL, HOLD_LEVEL = len(STAGES), len(STAGES) + 1
INTERVAL_UPDATES = (*SUSTAINED_UPDATES, 6)
INTERVAL_LEVEL = HOLD_LEVEL + 1
SPAN = round(0.150 / DT)
HOLD_FRACTION = 0.73
HOLD_FROZEN = FROZEN.copy()
HOLD_FROZEN[:, : 7 * UPPER] = True
STAGES += (
    replace(
        STAGES[DAMPED_LEVEL],
        speed=0.0022,
        later=0.0031,
        grip_speed=0.00285,
        prior_rad=0.00069,
        preload=(0.727, 0.00091),
        effort_limit=0.889,
        effort_scale=0.00031,
    ),
    replace(
        STAGES[DAMPED_LEVEL],
        damped=False,
        contact=0.58,
        speed=0.00226,
        later=0.00248,
        gap_scale=0.00000179,
        grip_speed=0.00295,
        prior_rad=0.00088,
        preload=(0.756, 0.00054),
        effort_limit=0.896,
        effort_scale=0.00035,
        clearance=(0.0018, 0.00000165),
        arm_clearance=(0.0021, 0.0000025),
    ),
)
STAGES += (
    replace(
        STAGES[HOLD_LEVEL],
        speed=0.0022,
        later=0.00177,
        grip_speed=0.00275,
        prior_rad=0.00065,
        preload=(0.792, 0.00058),
        clearance=(0.00186, 0.00000145),
    ),
)

CHECKPOINTS = (
    2,
    len(UPDATES),
    len(FIRM_UPDATES),
    len(ARM_UPDATES),
    len(TRACTION_UPDATES),
    len(SUSTAINED_UPDATES),
    len(INTERVAL_UPDATES),
)


def levels(n, damped, sustained=False, interval=False):
    """The glide and damped fits branch from the same arm-constrained fit."""
    if interval:
        if n != len(INTERVAL_UPDATES) or not sustained:
            raise ValueError("Expected ten passes including the sustained catch")
        return (*levels(n - 1, damped, sustained), INTERVAL_LEVEL)
    if sustained:
        if n != len(SUSTAINED_UPDATES) or not damped:
            raise ValueError("Expected nine passes including the damped catch")
        return (*range(len(ARM_UPDATES)), DAMPED_LEVEL, RISE_LEVEL, HOLD_LEVEL)
    if n > len(TRACTION_UPDATES):
        raise ValueError("Extended catch requires the sustained schedule")
    if damped:
        if n != len(DAMPED_UPDATES):
            raise ValueError("Expected seven passes for the damped catch")
        return (*range(len(ARM_UPDATES)), DAMPED_LEVEL)
    return tuple(range(n))


def blend(start, proposal, fraction=FRACTION):
    """Limit the displacement of each spline coefficient from its prior."""
    validate(start)
    validate(proposal)
    if not 0 < fraction <= 1:
        raise ValueError("Expected a positive, bounded step fraction")
    return start + (proposal - start) * fraction


def anchor(level, history):
    """Use the previous fit for noise selection and a feasible APG start.

    On the first arm-constrained pass, a few readings cause a native
    shoulder contact at the preceding optimum. Halve the preceding update
    before linearizing. Forward simulation still rejects unsupported pairs.
    """
    required = level - int(level >= DAMPED_LEVEL)
    if required != len(history) or not 0 <= level < len(STAGES):
        raise ValueError("Expected the complete history of earlier catch passes")
    if level == 0:
        return np.zeros(SHAPE)
    validate(history[-1])
    if not STAGES[level].midpoint:
        return history[-1]
    validate(history[-2])
    return (history[-1] + history[-2]) * 0.5


@lru_cache(maxsize=1)
def directions():
    def ramp(t):
        t = t.clip(0.0, 1.0)
        return t * t * (3 - 2 * t)

    t = np.arange(WINDOW.steps)
    spline = BSpline(KNOTS, np.eye(NODES), 3)
    curve = spline(t) * ramp((t + 1) / 4)[:, None] * ramp((KNOTS[-1] - t) / 14)[:, None]
    out = np.zeros((WINDOW.steps, 29, WIDTH))
    out[:, 12:] = np.einsum("tk,ij->tikj", curve, np.eye(UPPER)).reshape(
        WINDOW.steps, UPPER, WIDTH
    )
    return out


def validate(nodes):
    if nodes.shape != SHAPE or not np.isfinite(nodes).all() or nodes[FROZEN].any():
        raise ValueError("Invalid spline or sensor-dependent prequeued coefficients")


def combine(waves, nodes):
    """Add the catch to the earlier feedback without changing its timing."""
    validate(nodes)
    if waves.shape != (SUPPORT_MODES, grip.QUICK_SUPPORT.steps, UPPER):
        raise ValueError("Expected a 72 ms support model")
    pulse = np.stack([(directions() @ row)[:, 12:] for row in nodes])
    if pulse[1:, : WINDOW.preset].any():
        raise ArithmeticError("The first rows must be precomputed at reset")
    pulse[:, WINDOW.preset :] += waves
    return pulse


def frozen(level):
    """Preserve the first seven knots during the final pressure fit."""
    return HOLD_FROZEN if level in (HOLD_LEVEL, INTERVAL_LEVEL) else FROZEN


def constrained(evaluate, level, previous):
    plan = STAGES[level]
    validate(previous)

    def step(x, linearize=False):
        validate(x)
        loss, gram, grad, stats = evaluate(x, linearize)
        prior = 0.0 if plan.prior_rad is None else 1 / plan.prior_rad**2
        diff = (x - previous).ravel()
        if prior:
            loss += diff @ diff / plan.prior_rad**2
        if linearize:
            if prior:
                grad += diff / plan.prior_rad**2
            block = frozen(level).ravel()
            grad[block] = 0.0
            gram[block, :] = 0.0
            gram[:, block] = 0.0
            if prior:
                gram.flat[:: len(gram) + 1] += prior
                if level in (HOLD_LEVEL, INTERVAL_LEVEL):
                    gram[block, block] = 1.0
            else:
                gram[block, block] = 1.0
        return loss, gram, grad, stats

    return step


def seat(loss, force, df, c, dc):
    """Favor a gradual pressure rise on all six tips at 78–142 ms.

    Keep a geometric gradient when a fingertip has just lost contact.
    The projected gap uses the last 2 ms displacement, so it also opposes
    a fast reopening before the next sensor-dependent correction arrives.
    """
    gap = 1000 * c.tips_m[:, :, :3]
    dg = 1000 * dc.tips_m[:, :, :3]
    v = np.diff(gap, axis=0, prepend=gap[:1])
    dv = np.diff(dg, axis=0, prepend=dg[:1])
    # First/last tick (exclusive), pressure in N, compression in mm, scales.
    for first, end, target, depth, scale in (
        (3, 7, 0.25, 0.045, 4.0),
        (7, 11, 0.35, 0.068, 2.3),
        (11, 17, 0.45, 0.088, 1.5),
        (17, 25, 0.50, 0.112, 1.0),
        (25, 36, 0.56, 0.126, 0.94),
    ):
        s = slice(first, end)
        loss.above("fill", target - force[s], scale * 0.0032, -df[s])
        loss.above("seat", gap[s] + depth, scale * 0.0034, dg[s])
        loss.above(
            "bounce",
            gap[s] + 2.4 * v[s] + depth,
            scale * 0.003,
            dg[s] + 2.4 * dv[s],
        )
    # A force trough between two loaded samples should not earn credit
    # for a large force spike on either side.
    f = force[4:35]
    delta = df[4:35]
    clipped = np.minimum(f, 0.57)
    dclip = (f < 0.57)[..., None] * delta
    loss.above(
        "trough",
        0.5 * (clipped[:-2] + clipped[2:]) - f[1:-1],
        0.0014,
        0.5 * (dclip[:-2] + dclip[2:]) - delta[1:-1],
    )
    loss.above("digit_peak", force[2:55] - 20.0, 0.021, df[2:55])
    loss.above("sharp", force[2:55] - 22.0, 0.009, df[2:55])
    loss.above("inner", 0.00113 - c.housing_m, 0.00000078, -dc.housing_m)


def objective(loss, st, ref, c, old, u, nom, dx, dc, du, model, plan):
    """Track support and velocity, leaving the original launch recoverable."""
    rel = st - ref
    force = c.region_n[:, :, :3]
    df = dc.region_n[:, :, :3]
    gap = 1000 * c.tips_m[:, :, :3]
    dg = 1000 * dc.tips_m[:, :, :3]
    z = slice(6, 66)
    # The index of st[0] and c[0] on the issued-command timeline is 36.
    # Measure speed through the contact transitions even for unloaded tips.
    loss.add("slip", c.slip_m_s[:34], plan.speed, dc.slip_m_s[:34])
    loss.add("slip_late", c.slip_m_s[34:126], plan.later, dc.slip_m_s[34:126])
    loss.above("stop", plan.guard_m - c.housing_m, 0.000023, -dc.housing_m)
    loss.above("hand", c.hand_n - 19.9, 0.16, dc.hand_n)
    loss.above("total", 5.0 - c.hand_n, 0.29, -dc.hand_n)
    loss.above("digit", force - 16.8, 0.21, df)
    loss.above("foot", 37.0 - c.foot_n, 2.0, -dc.foot_n)
    loss.above("deep", -gap[z] - 0.71, 0.055, -dg[z])
    for a, b, tolerance in [
        (6, 14, 9.0),
        (14, 23, 5.0),
        (23, 36, 2.0),
        (36, 117, 0.75),
    ]:
        scale = tolerance * plan.contact
        sl = slice(a, b)
        loss.above("far", gap[sl] + [0.26, 0.103, 0.105], 0.006 * scale, dg[sl])
        loss.above("apart", gap[sl] + [0.219, 0.067, 0.067], 0.00195 * scale, dg[sl])
        loss.above("weak", 0.95 - force[sl], 0.06 * scale, -df[sl])
        loss.above("threshold", plan.weak_n - force[sl], 0.018 * scale, -df[sl])
    angle, da = wrist_angle(st, dx)
    loss.above("angle", angle - 63, 0.42, da)
    q, vel = st[:-1, 7:36], st[:-1, 49:78]
    kp = model.actuator_gainprm[:, 0] / model.actuator_forcerange[:, 1]
    kv = model.actuator_biasprm[:, 2] / model.actuator_forcerange[:, 1]
    effort = (u - q) * kp + vel * kv
    de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kv[:, None]
    loss.limit("torque", effort, 0.81, 0.008, de)
    loss.limit("limit", effort, 0.89, 0.0024, de)
    loss.limit("top", vel / SPEED, 0.8, 0.016, dx[:-1, 49:78] / SPEED[:, None])
    for key, j, s in [
        ("ball", slice(36, 39), 0.0028),
        ("speed", slice(78, 81), 0.106),
        ("arm", slice(7, 36), 0.028),
        ("w", slice(49, 78), 0.56),
    ]:
        loss.add(key, rel[:, j], s, dx[:, j])
    for key, j, s in [
        ("handoff", slice(36, 39), 0.000095),
        ("hand_speed", slice(78, 81), 0.0020),
        ("spin", slice(81, None), 0.115),
        ("q0", slice(7, 36), 0.0016),
        ("w0", slice(49, 78), 0.042),
    ]:
        loss.add(key, rel[-1, j], s, dx[-1, j])
    loss.add("match", c.tips_m[-11:] - old.tips_m[-11:], 0.00011, dc.tips_m[-11:])
    delta = u - nom
    loss.add("pose", delta, 0.029, du)
    loss.add("waist", delta[:, 12:15], 0.006, du[:, 12:15])
    for n, scale in [(1, 0.0046), (2, 0.00093)]:
        loss.add(
            "smooth",
            np.diff(delta, n=n, axis=0, prepend=np.zeros((n, 29))),
            scale,
            np.diff(du, n=n, axis=0, prepend=np.zeros((n, 29, du.shape[-1]))),
        )
    if plan.prior_rad is not None:
        # A stiffer inner band keeps the ball off the housing even when
        # the weaker tips and the loaded sliding objective disagree.
        minimum, scale = plan.clearance
        loss.above("clear", minimum - c.housing_m, scale, -dc.housing_m)
        shared = slice(*plan.shared)
        if plan.gap_scale is not None:
            # Keep a derivative even if a fingertip has separated.
            loss.above(
                "bound",
                c.tips_m[shared, :, :3] + 0.000096,
                plan.gap_scale,
                dc.tips_m[shared, :, :3],
            )
        minimum, scale = plan.preload
        loss.above("firm", minimum - force[shared], scale, -df[shared])
    if plan.effort_scale is not None:
        loss.limit("upper", effort, plan.effort_limit, plan.effort_scale, de)
    if plan.grip_speed is not None:
        loss.add("regrip", c.slip_m_s[:20], plan.grip_speed, dc.slip_m_s[:20])
    if plan.damped:
        seat(loss, force, df, c, dc)
    loss.loss = sum(loss.groups.values())
    stop = LIFT.stop - WINDOW.start
    v = np.linalg.norm(c.slip_m_s[:stop], axis=-1)
    return dict(
        end_mm=float(np.linalg.norm(rel[-1, 36:39]) * 1000),
        min_continuous_ms=float(longest_ms(force[:stop].min((1, 2)) > THRESHOLD_N)),
        min_housing_mm=float(c.housing_m.min() * 1e3),
        peak_digit_n=float(force.max()),
        peak_demand_fraction=float(abs(effort).max()),
        max_kinematic_path_mm=float(v.sum(0).max() * (1000 * DT)),
        max_early_path_mm=float(v[:20].sum(0).max() * (1000 * DT)),
        peak_relative_m_s=float(v.max()),
    )


def keep_contact(term, c, dc, onset):
    """Retain all six fingertips from a fixed, reset-specific contact onset.

    Freeze the first contact index from the previous controller. Differentiate
    force, depth and a linear extrapolation of pad separation, including
    unloaded intervals where force alone has no useful derivative.
    """
    t = slice(onset, 33)
    prev = slice(onset - 1, 32)
    force = c.region_n[:, :, :3]
    df = dc.region_n[:, :, :3]
    gap = c.tips_m[:, :, :3] * 1000
    dg = dc.tips_m[:, :, :3] * 1000
    term.above("rise", 0.38 - force[t], 0.00074, -df[t])
    term.above("retain", gap[t] + 0.087, 0.00039, dg[t])
    term.above(
        "catch",
        gap[t] + 2.4 * (gap[t] - gap[prev]) + 0.076,
        0.00039,
        dg[t] + 2.4 * (dg[t] - dg[prev]),
    )
    term.above("weight", 0.631 - force[40:115], 0.00044, -df[40:115])
    term.loss = sum(term.groups.values())


def shared_interval(weak):
    """Select 150 ms on the previous native rollout for one physical reset.

    Penalize short troughs and the mean shortfall. Break near-ties in
    favor of the middle of pickup. Freeze the selection for the entire
    linearization and line search. Each deployed decision still uses only
    the measured encoder windows.
    """
    starts = np.arange(19, 40)
    if weak.ndim != 1 or len(weak) < starts[-1] + SPAN or not np.isfinite(weak).all():
        raise ValueError("Incomplete six-finger force history")
    windows = np.lib.stride_tricks.sliding_window_view(weak, SPAN)[starts]
    score = (
        np.square(np.maximum(0, 1.13 - windows)).mean(1)
        + 0.11 * np.square(np.maximum(0, 1.06 - windows.min(1)))
        + 0.000033 * (starts - 31) ** 2
    )
    return int(starts[score.argmin()])


def support_interval(term, c, dc, onset, start):
    """Raise the minimum force without rewarding a fast slide into contact."""
    force = c.region_n[:, :, :3]
    df = dc.region_n[:, :, :3]
    gap = 1000 * c.tips_m[:, :, :3]
    dg = 1000 * dc.tips_m[:, :, :3]
    early = max(onset, 8)
    t, previous = slice(early, 34), slice(early - 1, 33)
    term.above("rise", 0.315 - force[t], 0.00114, -df[t])
    term.above("stay", gap[t] + 0.081, 0.00082, dg[t])
    term.above(
        "edge",
        gap[t] + 0.071 + 1.7 * (gap[t] - gap[previous]),
        0.00097,
        dg[t] + 1.7 * (dg[t] - dg[previous]),
    )
    t = slice(start, start + SPAN)
    previous = slice(start - 1, start + SPAN - 1)
    for floor, scale in ((1.107, 0.00168), (0.84, 0.00058), (0.64, 0.00031)):
        term.above("share", floor - force[t], scale, -df[t])
    term.above("plateau", gap[t] + 0.136, 0.00162, dg[t])
    term.above(
        "lift",
        gap[t] + 0.106 + 1.9 * (gap[t] - gap[previous]),
        0.00148,
        dg[t] + 1.9 * (dg[t] - dg[previous]),
    )
    term.above("force_peak", force[:128] - 22.2, 0.008, df[:128])
    term.add("motion", c.slip_m_s[23:117], 0.00079, dc.slip_m_s[23:117])
    # Fade out before the following lift. The release is calibrated after
    # these waves are fixed, so keep its incoming state close to the prior.
    for i, j, low, depth, load_scale, depth_scale in (
        (112, 118, 0.625, 0.105, 0.0016, 0.0018),
        (118, 122, 0.408, 0.095, 0.0021, 0.0021),
        (122, 125, 0.237, 0.066, 0.004, 0.0035),
    ):
        term.above("endload", low - force[i:j], load_scale * 1.15, -df[i:j])
        term.above("endgap", gap[i:j] + depth, depth_scale * 1.15, dg[i:j])
    term.above("digit_peak", force[3:54] - 21.6, 0.013, df[3:54])
    term.loss = sum(term.groups.values())


class Catch:
    def __init__(
        self,
        source,
        index,
        radius,
        resets,
        readout,
        *,
        stage,
        rubber,
        teacher=None,
        programs=None,
    ):
        import g1_catch_cases as cases
        from g1_contact_trials import NOMINAL, spec, trial_model
        from g1_support_cases import CORNERS

        if teacher is not None:
            raise ValueError("The reference is the preceding support pulse")
        self.level = stage
        profile = NOMINAL if index == len(CORNERS) else CORNERS[index]
        model = trial_model(source, spec(profile), (radius, *rubber))
        self.sim = LaunchAdjoint(model)
        self.arm = ArmClearance(model) if STAGES[stage].arm_clearance else None
        self.contact = ContactTangent(
            self.sim, sliding=True, compact=True, programs=programs
        )
        self.shots = []
        base = readout["support_waves"].reshape(SUPPORT_MODES, -1)
        poses = []
        for j, reset in enumerate(resets):
            x, joints, u = prefix(model, reset, WINDOW)
            poses.append((x, joints, u))
            a = grip.measure(
                joints,
                first_step=1,
                windows=WINDOW.windows,
                sigma=0 if index == len(CORNERS) and j == 0 else 0.00020,
                seed=[j, index, 642413],
            )
            self.shots.append(self._reference(x, u, base, support_signals(a, readout)))
        if stage in cases.NOISE and index != len(CORNERS):
            choices = cases.select(source, index, radius, rubber, poses, readout, stage)
            ordinary = [self.shots[j] for j in cases.extra(len(poses))]
            self.shots = [
                self._reference(x, u, base, k)
                for (x, _, u), k in zip(poses, choices, strict=True)
            ]
            self.shots.extend(ordinary)
        self.onsets = []
        self.intervals = []
        if stage in (RISE_LEVEL, INTERVAL_LEVEL):
            previous = readout["anchor"]
            validate(previous)
            for x, nom, _, _, k in self.shots:
                control = nom + directions() @ (k @ previous)
                c = self.contact.measure(self.sim.forward(x, control))
                weak = c.region_n[:, :, :3].min((1, 2))
                if stage == INTERVAL_LEVEL:
                    self.intervals.append(shared_interval(weak))
                hit = np.flatnonzero(weak > THRESHOLD_N)
                self.onsets.append(int(np.clip(hit[0] if len(hit) else 28, 3, 29)))

    def close(self):
        """Release native workspaces in dependency order at worker shutdown."""
        if self.sim is None:
            return
        self.shots.clear()
        self.arm = None
        self.contact.clear_workspace()
        self.contact = None
        # MjData refers to the model owned by this launch simulator.
        self.sim.data = None
        self.sim = None

    def _reference(self, x, base, waves, features):
        controls = base.copy()
        controls[WINDOW.preset :, 12:] += (features @ waves).reshape(-1, UPPER)
        traj = self.sim.forward(x, controls)
        return x, controls, traj.states, self.contact.measure(traj), features

    def evaluate(self, nodes, linearize, *, contacts=None):
        validate(nodes)
        out = []
        jac = directions()
        du = jac if linearize else jac[..., :0]
        for x, nom, ref, old, k in self.shots:
            u = nom + jac @ (k @ nodes)
            step = self.sim.forward(x, u)
            if contacts is not None:
                contacts.append(step.contacts)
            c = self.contact.measure(step)
            if linearize:
                dx, dc = self.contact.push(step, du)
            else:
                dx = np.empty((*step.states.shape, 0))
                dc = type(c)(*(np.empty((*s.shape, 0)) for s in vars(c).values()))
            term = Terms(du.shape[-1])
            result = objective(
                term,
                step.states,
                ref,
                c,
                old,
                u,
                nom,
                dx,
                dc,
                du,
                self.sim.model,
                STAGES[self.level],
            )
            if self.intervals:
                index = len(out)
                support_interval(term, c, dc, self.onsets[index], self.intervals[index])
            elif self.onsets:
                keep_contact(term, c, dc, self.onsets[len(out)])
            if self.arm is not None:
                distance, derivative = self.arm(step.states, dx)
                clearance, scale = STAGES[self.level].arm_clearance
                term.above("arm", clearance - distance, scale, -derivative)
                term.loss = sum(term.groups.values())
                result["min_arm_mm"] = float(1000 * distance.min())
            out.append((term, k, result))
        return out
