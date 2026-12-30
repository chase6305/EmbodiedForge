"""Differentiate paired pickups between the two causal sensor decisions.

Only the 80 ticks preceding the shot are variable. The nominal ball in the
same hand, at the same reset, supplies soft tracking targets. All forces
are measured on the actual MuJoCo contacts of each rollout.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np
from g1_contact_loss import _flight
from g1_contact_trials import trial_model
from g1_cradle_loss import Terms, wrist_angle
from g1_lift_readout import NODES, STEPS, UPPER, basis, encode
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint
from embodiedforge.basketball.contact_tangent import ContactSeries, ContactTangent
from embodiedforge.basketball.motion import reference
from embodiedforge.basketball.scene import SPEED, build_scene

WIDTH = NODES * UPPER
JAC = np.zeros((STEPS, 29, WIDTH))
JAC[:, 12:] = np.einsum("tk,ij->tikj", basis(), np.eye(UPPER)).reshape(STEPS, UPPER, -1)


def losses(loss, x, old, c, b, u, nom, ddx, dc, du, m, stage=2):
    gap = c.tips_m * 1000
    g0 = b.tips_m * 1000
    dg = dc.tips_m * 1000
    dx = x - old
    dr = gap - g0
    v = c.region_n[:, :, :5]
    v0 = b.region_n[:, :, :5]
    df = dc.region_n[:, :, :5]
    angle, da = wrist_angle(x, ddx)
    # Preserve the momentum of the nominal lift at hand-off.
    loss.add("q", dx[:, 7:36], 0.018, ddx[:, 7:36])
    loss.add("w", dx[:, 49:78], 0.40, ddx[:, 49:78])
    varied = stage >= 3
    position, speed = {
        3: (0.000073, 0.00175),
        4: (0.000112, 0.0024),
        5: (0.000135, 0.0028),
    }.get(stage, (0.000166, 0.003))
    loss.add("pos", dx[:, 36:39], 0.00225 if varied else 0.00180, ddx[:, 36:39])
    loss.add("vel", dx[:, 78:81], 0.050 if varied else 0.045, ddx[:, 78:81])
    loss.add("final", dx[-1, 36:39], position, ddx[-1, 36:39])
    loss.add("speed", dx[-1, 78:81], speed, ddx[-1, 78:81])
    loss.add("spin", dx[-1, 81:], 0.12, ddx[-1, 81:])
    loss.add("q0", dx[-1, 7:36], 0.00355 if varied else 0.0032, ddx[-1, 7:36])
    loss.add("w0", dx[-1, 49:78], 0.069 if varied else 0.065, ddx[-1, 49:78])
    # Track relative shape and support as the ball rolls.
    loss.add("trajectory", dr[:, :, 0:4], 0.82, dg[:, :, 0:4])
    loss.add("press", v - v0, 3.8, df)
    loss.add("tipgap", dr[-14:, :, :3], 0.28 if varied else 0.260, dg[-14:, :, :3])
    loss.add("tipend", dr[-3:, :, :4], 0.097 if varied else 0.086, dg[-3:, :, :4])
    loss.add("touch", v[-6:] - v0[-6:], 1.28 if varied else 1.13, df[-6:])
    loss.add(
        "slope",
        np.diff(dr[-11:, :, :4], axis=0),
        0.051,
        np.diff(dg[-11:, :, :4], axis=0),
    )
    if varied:
        loss.above("pressure", v - 15.4, 1.12, df)
        loss.above("peak", v - 17.95, 0.23, df)
    else:
        loss.above("pressure", v - 14.8, 0.85, df)
    loss.above("small", 5.4 - c.hand_n, 0.71, -dc.hand_n)
    loss.above("large", c.hand_n - 18.8, 0.64, dc.hand_n)
    loss.above("guard", 0.00260 - c.housing_m, 0.00019, -dc.housing_m)
    loss.above("arm", angle - 64.0, 0.42, da)
    loss.above("sole", 35.0 - c.foot_n, 3.0, -dc.foot_n)
    y = x[:-1, 7:36]
    w = x[:-1, 49:78]
    kp = m.actuator_gainprm[:, 0] / m.actuator_forcerange[:, 1]
    kv = m.actuator_biasprm[:, 2] / m.actuator_forcerange[:, 1]
    effort = (u - y) * kp + w * kv
    de = (du - ddx[:-1, 7:36]) * kp[:, None] + ddx[:-1, 49:78] * kv[:, None]
    loss.limit("demand", effort, 0.79, 0.008, de)
    loss.limit("top", w / SPEED, 0.8, 0.018, ddx[:-1, 49:78] / SPEED[:, None])
    change = u - nom
    loss.add("pose", change, 0.023, du)
    loss.add("smooth", np.diff(change, axis=0), 0.00255, np.diff(du, axis=0))
    loss.add("jerk", np.diff(change, n=2, axis=0), 0.00066, np.diff(du, n=2, axis=0))
    loss.add("end", change[-3:], 0.002, du[-3:])
    loss.add("waist", change[:, 12:15], 0.003, du[:, 12:15])
    loss.loss = sum(loss.groups.values())
    return dict(
        end_mm=np.linalg.norm(dx[-1, 36:39]) * 1000,
        end_mm_s=np.linalg.norm(dx[-1, 78:81]) * 1000,
        peak_digit_n=v.max(),
        peak_hand_n=c.hand_n.max(),
        min_hand_n=c.hand_n.min(),
        min_housing_mm=1000 * c.housing_m.min(),
        peak_demand_fraction=abs(effort).max(),
        tip_delta_mm=abs(dr[-1, :, :3]).max(),
        peak_wrist_deg=angle.max(),
        min_foot_n=c.foot_n.min(),
        max_delta_rad=abs(change).max(),
    )


def prefix(model, reset, window=grip.LIFT):
    """State before the first variable target, with the same motor queue."""
    q, commands = reference(model)
    lag, x, y, z = reset
    q[36:39] += 0.001 * np.array([x, y, z])
    ticks = np.arange(window.start + lag)
    initial = np.r_[0.0, q, np.zeros(model.nv)]
    controls = commands[np.maximum(0, ticks - lag)]
    state = rollout.rollout(model, mj.MjData(model), initial, controls)[0][0, :, 1:]
    return state[-1], state[:, 7:36], commands[window.start : grip.START]


def _window(series, selection):
    return ContactSeries(*(v[selection] for v in vars(series).values()))


@lru_cache(maxsize=2)
def _directions(follow):
    return np.pad(JAC, ((0, follow), (0, 0), (0, 0)))


def follow_loss(terms, stage, x, ref, c, b, dx, dc, delta, derivative):
    """Carry the pickup sensitivities through a fixed reference throw."""
    tight = stage == 5
    terms.add("impact", delta[:2], 0.00181 if tight else 0.0028, derivative[:2])
    terms.add("apex", delta[2:3], 0.0046, derivative[2:3])
    terms.add("spin2", delta[3:], 1.0, derivative[3:])
    change = x - ref
    terms.add("after", change[-1, 36:39], 0.00265, dx[-1, 36:39])
    terms.add("out", change[-1, 78:81], 0.009, dx[-1, 78:81])
    terms.add("last", change[:, 7:36], 0.022, dx[:, 7:36])
    force = c.region_n[:, :, :5]
    df = dc.region_n[:, :, :5]
    terms.add("track", force - b.region_n[:, :, :5], 5.5, df)
    terms.above("r_peak", force[:, 1] - 29, 0.53 if tight else 0.73, df[:, 1])
    terms.above("r_tail", force[:, 1] - 33, 0.22 if tight else 0.29, df[:, 1])
    terms.above("l_peak", force[:, 0] - 16, 1.15, df[:, 0])
    terms.above("floor", 19 - c.foot_n, 0.75, -dc.foot_n)
    if tight:
        terms.above("sole2", c.sole_m + 0.00020, 0.000024, dc.sole_m)
    terms.above("guard2", 0.005 - c.housing_m, 0.00065, -dc.housing_m)
    push = slice(11, 39)
    terms.above(
        "tip2", c.tips_m[push, 1, :2] + 0.00016, 0.000092, dc.tips_m[push, 1, :2]
    )
    terms.above("weak2", 4.5 - force[push, 1, :2], 1.65, -df[push, 1, :2])
    terms.above(
        "left", c.tips_m[18:21, 0, 3] + 0.00017, 0.00007, dc.tips_m[18:21, 0, 3]
    )
    terms.above("left2", 1.9 - c.hand_n[:21, 0], 0.52, -dc.hand_n[:21, 0])
    terms.above("right", 2.5 - c.hand_n[:40, 1], 0.64, -dc.hand_n[:40, 1])
    terms.loss = sum(terms.groups.values())
    return dict(
        crossing_shift_mm=np.linalg.norm(delta[:2]) * 1000,
        right_release_peak_n=force[:, 1].max(),
        min_release_foot_n=c.foot_n.min(),
    )


class MatchedPickup:
    def __init__(
        self,
        source,
        profile,
        index,
        radius,
        resets,
        readout,
        *,
        stage=2,
        rubber=(0.0, 0.0, 0.0, 0.0),
        teacher=None,
        programs=None,
    ):
        if (teacher is not None) != (stage in (4, 5)):
            raise ValueError(
                "The final pickup stages require a frozen reference release"
            )
        model = trial_model(source, profile, (radius, *rubber))
        self.sim = LaunchAdjoint(model)
        self.contact = ContactTangent(self.sim, compact=True, programs=programs)
        twin = LaunchAdjoint(build_scene(source, form="adaptive", **profile))
        contact = ContactTangent(twin, compact=True, programs=programs)
        self.stage = stage
        self.flight = _flight() if teacher is not None else None
        self.shots = []
        for k, reset in enumerate(resets):
            seed = [k, index, 323555]
            ref, early, base = prefix(twin.model, reset)
            nominal = twin.forward(ref, base)
            follow = np.empty((0, 29))
            target = arc = None
            if teacher is not None:
                # The complete nominal history is used only by the fixed
                # teacher. It is never available to the early policy.
                full = np.vstack((early, nominal.states[1:, 7:36]))
                means = grip.measure(full, first_step=1, sigma=0.00018, seed=seed)
                distances = (
                    (3.2, 2.0, 3.2, 2.6, 3.2)
                    if stage == 4
                    else (3.2, 3.2, 3.2, 3.2, 2.0, 2.6)
                )
                angle = np.deg2rad(1.35) * (-1) ** (index + k // 2)
                target = distances[k] * np.array([np.cos(angle), np.sin(angle)])
                follow = teacher(np.r_[target, means]).astype(float)
                nominal = twin.forward(ref, np.vstack((base, follow)))
                arc = self.flight(nominal.states[-1], target)[0].full().ravel()
            initial, joints, self.base = prefix(model, reset)
            obs = grip.measure(
                joints[: grip.EARLY_READOUT],
                first_step=1,
                sigma=0.00018,
                seed=seed,
                windows=grip.EARLY_WINDOWS,
            )
            self.shots.append(
                (
                    initial,
                    nominal.states,
                    contact.measure(nominal),
                    encode(obs, readout),
                    follow,
                    target,
                    arc,
                )
            )

    def evaluate(self, nodes, linearize):
        output = []
        pre = slice(STEPS)
        post = slice(STEPS, None)
        for initial, ref, b, factors, follow, target, arc in self.shots:
            features = factors[: len(nodes)]
            commands = self.base + JAC @ (features @ nodes)
            step = self.sim.forward(initial, np.vstack((commands, follow)))
            x = step.states
            c = self.contact.measure(step)
            du = _directions(len(follow))
            if linearize:
                dx, dc = self.contact.push(step, du)
            else:
                du = du[..., :0]
                dx = np.empty((*x.shape, 0))
                dc = ContactSeries(*(np.empty((*s.shape, 0)) for s in vars(c).values()))
            terms = Terms(WIDTH if linearize else 0)
            stats = losses(
                terms,
                x[: STEPS + 1],
                ref[: STEPS + 1],
                _window(c, pre),
                _window(b, pre),
                commands,
                self.base,
                dx[: STEPS + 1],
                _window(dc, pre),
                du[pre],
                self.sim.model,
                self.stage,
            )
            if self.flight is not None:
                values, jac = self.flight(x[-1], target)
                stats.update(
                    follow_loss(
                        terms,
                        self.stage,
                        x[post],
                        ref[post],
                        _window(c, post),
                        _window(b, post),
                        dx[post],
                        _window(dc, post),
                        values.full().ravel() - arc,
                        jac.full() @ dx[-1],
                    )
                )
            output.append((terms, features, stats))
        return output
