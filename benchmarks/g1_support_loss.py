"""Three-finger pickup objective and active-contact derivatives.

A support pulse may translate and rotate either hand. The fingers remain
rigid links. Fit simultaneous fingertip loading without changing collision
geometry, ground support, wrist limits or the reference for the throw.
"""

from functools import lru_cache

import g1_support_continuity as continuity
import g1_support_robust as robust
import g1_support_slide as slide
import numpy as np
from fit_g1_cradle import CORNERS
from g1_contact_trials import NOMINAL, spec, trial_model
from g1_cradle_loss import Terms, wrist_angle
from g1_lift_loss import prefix
from g1_lift_readout import SUPPORT_NODES, UPPER, basis, support_signals, support_window

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.contact_tangent import ContactTangent
from embodiedforge.basketball.scene import SPEED

WINDOW = grip.SUPPORT
WIDTH = SUPPORT_NODES * UPPER


@lru_cache(maxsize=2)
def directions(window):
    jac = np.zeros((window.steps, 29, WIDTH))
    jac[:, 12:] = np.einsum(
        "tk,ij->tikj", basis(window.steps, SUPPORT_NODES), np.eye(UPPER)
    ).reshape(window.steps, UPPER, -1)
    return jac


# Target spread in mm, minimum housing gap in m and hand-off loss scale.
SCHEDULE = (
    (0.190, 0.00200, 0.85),
    (0.207, 0.00250, 0.73),
    (0.204, 0.00245, 0.68),
    (0.202, 0.00235, 0.62),
)


def objective(loss, x, ref, c, old, u, base, dx, dc, du, model, stage, timing=WINDOW):
    """Propagate signed pad gaps even when a detached finger has zero load."""
    quick = timing == grip.QUICK_SUPPORT
    count = (
        len(continuity.QUICK_SCHEDULE) + len(slide.SCHEDULE)
        if quick
        else len(SCHEDULE) + len(continuity.SCHEDULE)
    )
    if not 0 <= stage < count:
        raise ValueError("Invalid support stage")
    spread_mm, guard, scale = SCHEDULE[-1 if quick else min(stage, len(SCHEDULE) - 1)]
    rel = x - ref
    force, df = c.region_n[:, :, :5], dc.region_n[:, :, :5]
    gap, dg = c.tips_m * 1000, dc.tips_m * 1000
    angle, da = wrist_angle(x, dx)
    # Allow a 24 ms ramp. The transfer to the shooting hand starts at 330 ms.
    window = slice(12, 165 - timing.start)
    f, g = force[window, :, :3], gap[window, :, :3]
    d, h = df[window, :, :3], dg[window, :, :3]
    # The middle finger is naturally proud of its two neighbours.
    spread = g[:, :, 1:3].mean(2) - g[:, :, 0]
    ds = h[:, :, 1:3].mean(2) - h[:, :, 0]
    loss.above("cup", spread - spread_mm, 0.038, ds)
    loss.above("forward", 0.048 - spread, 0.077, -ds)
    loss.add("balance", g[:, :, 1] - g[:, :, 2], 0.097, h[:, :, 1] - h[:, :, 2])
    loss.above("seat", g + [0.44, 0.281, 0.281], 0.067, h)
    loss.above("deep", -g - 0.69, 0.08, -h)
    loss.above("weak", 1.74 - f, 0.98, -d)
    loss.above("upper", f - 10, 1.81, d)
    loss.above("guard", 0.00295 - c.housing_m, 0.000136, -dc.housing_m)
    loss.above("hard", guard - c.housing_m, 0.000038, -dc.housing_m)
    loss.above("cap", c.hand_n - 18.95, 0.40, dc.hand_n)
    loss.above("support", 5.12 - c.hand_n, 0.422, -dc.hand_n)
    loss.above("digit", force - 15, 0.86, df)
    loss.above("floor", 39 - c.foot_n, 2, -dc.foot_n)
    loss.above("angle", angle - 63, 0.47, da)
    # Match the unmodified trial's state on the way into launch.
    load_change = force - old.region_n[:, :, :5]
    loss.add("q", rel[:, 7:36], 0.047, dx[:, 7:36])
    loss.add("track", rel[-21:, 36:39], 0.00087, dx[-21:, 36:39])
    loss.add("transfer", rel[-15:, 78:81], 0.019, dx[-15:, 78:81])
    loss.add("late_loads", load_change[-14:], 2.52, df[-14:])
    loss.add("w", rel[:, 49:78], 1, dx[:, 49:78])
    loss.add("ball", rel[:, 36:39], 0.0057, dx[:, 36:39])
    loss.add("velocity", rel[:, 78:81], 0.146, dx[:, 78:81])
    loss.add("final", rel[-1, 36:39], 0.000118 * scale, dx[-1, 36:39])
    loss.add("speed", rel[-1, 78:81], 0.0033 * scale, dx[-1, 78:81])
    loss.add("spin", rel[-1, 81:], 0.23 * scale, dx[-1, 81:])
    loss.add("q0", rel[-1, 7:36], 0.0025 * scale, dx[-1, 7:36])
    loss.add("w0", rel[-1, 49:78], 0.069 * scale, dx[-1, 49:78])
    change = gap - old.tips_m * 1000
    loss.add("align", change[-15:, :, :4], 0.34 * scale, dg[-15:, :, :4])
    loss.add("roll", change[-3:, :, :3], 0.08 * scale, dg[-3:, :, :3])
    loss.add("force", load_change[-5:], 1.61 * scale, df[-5:])
    # Limit requested torque before clipping as well as actual speed.
    y, w = x[:-1, 7:36], x[:-1, 49:78]
    kp = model.actuator_gainprm[:, 0] / model.actuator_forcerange[:, 1]
    kv = model.actuator_biasprm[:, 2] / model.actuator_forcerange[:, 1]
    effort = (u - y) * kp + w * kv
    de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kv[:, None]
    loss.limit("torque", effort, 0.8, 0.007, de)
    loss.limit("top", w / SPEED, 0.8, 0.018, dx[:-1, 49:78] / SPEED[:, None])
    pulse = u - base
    loss.add("pose", pulse, 0.057, du)
    loss.add("smooth", np.diff(pulse, axis=0), 0.0069, np.diff(du, axis=0))
    loss.add("jerk", np.diff(pulse, n=2, axis=0), 0.00135, np.diff(du, n=2, axis=0))
    loss.add("waist", pulse[:, 12:15], 0.009, du[:, 12:15])
    loss.add("end", pulse[-3:], 0.002, du[-3:])
    extra = {}
    if quick or stage >= len(SCHEDULE):
        last = len(continuity.QUICK_SCHEDULE) - 1
        level = min(stage, last) if quick else stage - len(SCHEDULE)
        continuity.objective(loss, c, old, dc, level, timing)
        if quick and stage > last:
            extra = slide.objective(loss, c, dc, stage - last - 1, timing.start)
    loss.loss = sum(loss.groups.values())
    count = (f.min(-1) > 0.1).sum(0)
    return dict(
        min_left_three_ms=2 * float(count[0]),
        min_right_three_ms=2 * float(count[1]),
        min_both_three_ms=2 * float((f.min((1, 2)) > 0.1).sum()),
        end_mm=float(np.linalg.norm(rel[-1, 36:39]) * 1000),
        end_mm_s=float(np.linalg.norm(rel[-1, 78:81]) * 1000),
        min_housing_mm=float(c.housing_m.min() * 1000),
        peak_digit_n=float(force.max()),
        peak_demand_fraction=float(abs(effort).max()),
        max_delta_rad=float(abs(pulse).max()),
        **extra,
    )


class Support:
    """One physical profile with independent offsets, noise and actuator queues."""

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
        previous=None,
    ):
        if teacher is not None:
            raise ValueError("Support uses a matched reference lift")
        self.stage = stage
        self.window = support_window(readout)
        self.jac = directions(self.window)
        profile = NOMINAL if index == len(CORNERS) else CORNERS[index]
        model = trial_model(source, spec(profile), (radius, *rubber))
        self.sim = LaunchAdjoint(model)
        self.slide_level = None
        if self.window == grip.QUICK_SUPPORT and stage >= len(
            continuity.QUICK_SCHEDULE
        ):
            self.slide_level = stage - len(continuity.QUICK_SCHEDULE)
        self.contact = ContactTangent(
            self.sim,
            sliding=self.slide_level is not None,
            compact=True,
            programs=programs,
        )
        self.shots = []
        poses = []
        for i, reset in enumerate(resets):
            initial, joints, self.base = prefix(model, reset, self.window)
            poses.append(joints)
            ref = self.sim.forward(initial, self.base)
            angles = grip.measure(
                joints,
                first_step=1,
                windows=self.window.windows,
                sigma=0 if index == len(CORNERS) and i == 0 else 0.000186,
                seed=[i, index, 76, 323555],
            )
            self.shots.append(
                (
                    initial,
                    ref.states,
                    self.contact.measure(ref),
                    support_signals(angles, readout),
                )
            )
        if (
            self.slide_level is not None
            and slide.SCHEDULE[self.slide_level].select_noise
        ):
            self.shots = robust.augment(
                source,
                index,
                radius,
                rubber,
                self.base,
                readout,
                self.window,
                previous,
                self.shots,
                poses,
            )

    def evaluate(self, nodes, linearize, *, contacts=None):
        output = []
        for initial, ref, old, factors in self.shots:
            commands = self.base + self.jac @ (factors @ nodes)
            step = self.sim.forward(initial, commands)
            if contacts is not None:
                contacts.append(step.contacts)
            state, c = step.states, self.contact.measure(step)
            if linearize:
                du = self.jac
                dx, dc = self.contact.push(step, du)
            else:
                du = self.jac[..., :0]
                dx = np.empty((*state.shape, 0))
                dc = type(c)(*(np.empty((*s.shape, 0)) for s in vars(c).values()))
            terms = Terms(WIDTH if linearize else 0)
            stats = objective(
                terms,
                state,
                ref,
                c,
                old,
                commands,
                self.base,
                dx,
                dc,
                du,
                self.sim.model,
                self.stage,
                self.window,
            )
            output.append((terms, factors, stats))
        return output
