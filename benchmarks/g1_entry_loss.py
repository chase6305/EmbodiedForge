"""Calibrate the height of shallow entries without moving the goal.

Keep the original target, lift and follow-through. A single bounded pulse
changes the right arm only. Its amplitude comes from the frozen encoder
estimate. The actual trajectory and contact loads supervise training only.
"""

import numpy as np
from g1_ball_trials import unpack
from g1_contact_trials import trial_model
from g1_pressure_loss import FRONT, centered_clearance
from g1_substep_release import Release, free_flight

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.finger_loads import PAIR, PUSH
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    DT,
    GRAVITY,
    RIM_HEIGHT,
    SPEED,
    TUBE_RADIUS,
)


def aperture(offset, velocity, apex):
    """Distances to both sides of the inscribed circle near the crossing.

    Time is relative to the downward crossing. Find the stationary point
    of squared distance on either side. The time derivative vanishes there,
    so the partial derivatives give the full first variation. The physical
    evaluation separately sweeps the ball against the polygonal ring.
    """
    if apex <= RIM_HEIGHT:
        raise UnsupportedContact("No descending entry through the ring plane")
    fall = np.sqrt(2 * GRAVITY * (apex - RIM_HEIGHT))
    speed2 = velocity @ velocity
    side = np.array([-1.0, 1.0])
    time = side * FRONT * np.sqrt(speed2) / (speed2 + fall * fall)
    for i in range(7):
        xy = offset + time[:, None] * velocity
        length = np.linalg.norm(xy, axis=1)
        normal = xy / np.maximum(length[:, None], 1e-8)
        radial = length - FRONT
        z = -time * (fall + 0.5 * GRAVITY * time)
        vz = -fall - GRAVITY * time
        rate = normal @ velocity
        deriv = radial * rate + z * vz
        curvature = (
            rate**2
            + radial * (speed2 - rate**2) / np.maximum(length, 1e-8)
            + vz**2
            - GRAVITY * z
        )
        if i != 6:
            time = side * np.clip(
                side * (time - deriv / np.maximum(curvature, 1.0)), 0.008, 0.12
            )
    if (
        not np.isfinite(deriv).all()
        or np.any(length < 1e-8)
        or np.any(curvature <= 0)
        or np.max(np.abs(deriv)) > 1e-7
    ):
        raise UnsupportedContact("No stable minimum near the crossing")
    distance = np.hypot(radial, z)
    gradient = normal * (radial / distance)[:, None]
    return (
        distance - BALL_RADIUS - TUBE_RADIUS,
        gradient,
        -z * time * GRAVITY / (distance * fall),
        time[:, None] * gradient,
    )


def arc_loss(loss, row, state, jacobian, *, preserve, distal=False, guard_growth=False):
    """Protect the actual impact point along with both entry margins."""
    xy, dxy, apex, da = free_flight(state, jacobian, DT)
    v, dv = state[78:80], jacobian[78:80]
    center, dh, ds = centered_clearance(apex, v)
    radius_change = 0.001 * row["shift"][0]
    center -= radius_change
    dc = dh * da + ds @ dv
    offset = xy - row["target"]
    gap, gx, gh, gv = aperture(offset, v, apex)
    gap -= radius_change
    dg = gx @ dxy + gh[:, None] * da + gv @ dv
    loss.add(np.array([0.013 - center]), 0.00055, -dc[None], positive=True)
    loss.add(0.0125 - gap, 0.00036, -dg, positive=True)
    loss.add(0.0075 - gap, 0.00018, -dg, positive=True)
    diff = xy - row["crossing"]
    loss.add(diff, 0.00046, dxy)
    loss.add(offset, 0.00067, dxy)
    loss.cap(diff, 0.006, 0.00023, dxy)
    loss.add(v - row["horizontal_velocity"], 0.064, dv)
    loss.add(np.array([apex - row["apex_m"]]), 0.062, da[None])
    if preserve:
        radial = np.linalg.norm(offset)
        previous = np.linalg.norm(row["crossing"] - row["target"])
        dr = offset @ dxy / max(1e-12, radial)
        for margin, scale in ((0.0005, 0.00025), (0.0028, 0.000105)):
            loss.add(
                np.array([radial - previous - margin]), scale, dr[None], positive=True
            )
    if distal:
        if not preserve:
            raise ValueError(
                "The distal entry correction must preserve the original aim"
            )
        # The new pads permit sub-millimetre aim changes. Control both the
        # total error and growth on shots which are already near the centre.
        slope = offset @ dxy / max(1e-8, radial)
        loss.add(
            np.array([radial - previous + 0.000125]),
            0.000102,
            slope[None],
            positive=True,
        )
        loss.add(np.array([radial]), 0.000128, slope[None])
        loss.add(0.005 - gap, 0.000125, -dg, positive=True)
        loss.add(0.00335 - gap, 0.000022, -dg, positive=True)
    if guard_growth:
        if not distal:
            raise ValueError("Growth penalties require a calibrated distal entry")
        # Protect centred throws that are unusually sensitive to the common
        # pulse. These are soft penalties below the hard 3 mm acceptance limit.
        for allowance, scale in ((0.00088, 0.000021), (0.00198, 0.000008)):
            loss.add(
                np.array([radial - previous - allowance]),
                scale,
                slope[None],
                positive=True,
            )
    return np.linalg.norm(diff), center


def reentry(loss, gaps, dgaps):
    """Penalize a possible unloaded interval followed by little-finger contact.

    Distances are in mm. The minimum positive slack gives the shortest way
    out of the joint event. A separated ring alone is fine if the little
    finger is still supporting the ball or has already moved away. Only
    native force samples count recontacts in the selection test.
    """
    for length in (1, 2):
        i = np.arange(18, 24)
        j = i + length
        values = np.c_[gaps[i, 2] + 0.073, gaps[i, 3] + 0.023, 0.045 - gaps[j, 3]]
        slopes = np.stack([dgaps[i, 2], dgaps[i, 3], -dgaps[j, 3]], axis=1)
        index = (np.arange(len(i)), values.argmin(1))
        loss.add(values[index], 0.000125, slopes[index], positive=True)


class Entry(Release):
    """Fit on the native 500 Hz model, keeping each physical profile separate."""

    def __init__(
        self,
        source,
        actor,
        rows,
        gate,
        programs,
        *,
        preserve=False,
        distal=False,
        guard_growth=False,
    ):
        self.preserve = preserve
        self.distal = distal
        self.guard_growth = guard_growth
        super().__init__(source, actor, rows, gate, 1, programs)

    @staticmethod
    def make_model(source, rows, factor):
        if (
            factor != 1
            or not len(rows)
            or any(np.any(rows[k] != rows[k][0]) for k in ("dynamic", "shift"))
        ):
            raise ValueError("Expected one native entry profile")
        return trial_model(source, unpack(rows["dynamic"][0]), rows["shift"][0])

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        states = trace.states
        late = np.diff(states[-3:, 78:81], axis=0) + [0, 0, GRAVITY * DT]
        if np.max(np.abs(late)) > 1e-7:
            raise UnsupportedContact("Late contact at the end of the release")
        limit = model.actuator_forcerange[:, 1]
        kp = model.actuator_gainprm[:, 0] / limit
        kv = model.actuator_biasprm[:, 2] / limit
        commands = trace.steps[:, 84:113]
        demand = (commands - states[:-1, 7:36]) * kp + states[:-1, 49:78] * kv
        de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kv[:, None]
        for level, scale in ((0.910, 0.0011), (0.942, 0.00023), (0.976, 0.000071)):
            loss.cap(demand, level, scale, de)
        loss.cap(states[:, 49:78] / SPEED, 0.895, 0.0011, dx[:, 49:78] / SPEED[:, None])

        distance, center = arc_loss(
            loss,
            row,
            states[-1],
            dx[-1],
            preserve=self.preserve,
            distal=self.distal,
            guard_growth=self.guard_growth,
        )
        # The distance term supplies a derivative even after a foot lifts.
        for floor, scale in ((24, 0.73), (14, 0.16)):
            loss.add(floor - contact.foot_n, scale, -tangent.foot_n, positive=True)
        for depth, scale in ((0.00020, 0.000023), (0.00008, 0.000007)):
            loss.add(contact.sole_m + depth, scale, tangent.sole_m, positive=True)
        span = slice(*(tick - grip.START for tick in PUSH))
        f = contact.region_n[span, 1][:, PAIR]
        df = tangent.region_n[span, 1][:, PAIR]
        g = contact.tips_m[span, 1][:, PAIR]
        dg = tangent.tips_m[span, 1][:, PAIR]
        loss.add(3.4 - f, 0.146, -df, positive=True)
        loss.add(1.66 - f, 0.038, -df, positive=True)
        loss.add(g + 0.00026, 0.000027, dg, positive=True)
        loss.add(f - 28, 0.6, df, positive=True)
        loss.add(-g - 0.00114, 0.000041, -dg, positive=True)
        loss.add(contact.region_n - 31, 0.35, tangent.region_n, positive=True)
        loss.add(
            0.00085 - contact.housing_m, 0.00006, -tangent.housing_m, positive=True
        )
        return (
            1000 * distance,
            np.max(np.abs(demand)),
            1000 * center,
            f.min(),
            f.max(),
            -1000 * g.min(),
        )
