"""Differentiate tangential slip while the supporting fingers change.

All terms are costs on a native MuJoCo trajectory. The reference mask
stays fixed during the optimization. The current mask is a smooth gate
centred on the 0.1 N support threshold. Audit values use the real threshold.
"""

import numpy as np
from g1_rise_design import PRE, START, STEPS

from embodiedforge.basketball.contact_tangent import GRIP_TIPS
from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT, SIDES

SLIP = [GRIP_TIPS.index(k) for k in REGIONS[:3]]
RIGHT = SIDES.index("right")
MIDDLE = REGIONS.index("middle")
INDEX = REGIONS.index("index")
# Only widen the arm tracking penalties. Joint limits, ball-state margins,
# contact checks and actuator saturation tests keep the same thresholds.
ARM_TRACKING = 2.6
ARM_MARGIN = 1.32


def slip_terms(loss, old, c, dc, factor, *, strength=1.0):
    """Use a per-shot speed ratio, not an unnormalised load sum.

    The inputs cover the entire 280–440 ms controller window. Both the
    numerator and total normal load depend on the current action. Path
    lengths in mm use the native dt, even between encoder updates.
    """
    force, df = c.region_n[..., :3], dc.region_n[:, :, :3]
    vel, dv = c.slip_m_s[:, :, SLIP], dc.slip_m_s[:, :, SLIP]
    v = np.sqrt((vel**2).sum(-1) + 0.00025**2)
    ds = np.einsum("...i,...ij->...j", vel / v[..., None], dv)
    total = force.sum() + 1e-8
    mean = (v * force).sum() / total
    derivative = (ds * force[..., None] + df * (v - mean)[..., None]).sum(
        (0, 1, 2)
    ) / total
    # The outer loss divides the sum by factor. Keep the per-shot
    # residuals comparable to those evaluated at every physics step.
    scale = np.sqrt(factor) * strength
    rate = 0.000030
    for target, width in ((0.0395, rate), (0.048, rate * 0.61)):
        loss.add(
            np.array([mean - target]),
            width / scale,
            derivative[None],
            positive=True,
        )

    ms = 1000 * DT / factor
    width = 0.0024
    maximum = old.travel.max()
    reference = old.force[PRE * factor : STEPS * factor, :, :3]
    frozen = reference > THRESHOLD_N
    path = (v * frozen).sum(0) * ms
    dp = (ds * frozen[..., None]).sum(0) * ms
    for fraction, weight in ((0.87, 2.4), (0.985, 1.3)):
        loss.add(path - fraction * maximum, weight * width / scale, dp, positive=True)

    # Penalising both masks discourages gaming the path length by dropping
    # one finger, and still charges newly loaded pads for their travel.
    denom = force**2 + THRESHOLD_N**2
    active = force**2 / denom
    da = (2 * THRESHOLD_N**2 * force / denom**2)[..., None] * df
    travel = ms * (v * active).sum(0)
    derivative = ms * (v[..., None] * da + ds * active[..., None]).sum(0)
    for target, weight in (
        (0.90 * maximum, 1.75),
        (0.981 * maximum, 1.0),
        (maximum + 0.25, 0.55),
    ):
        loss.add(travel - target, width * weight / scale, derivative, positive=True)
    after = (LIFT.stop - START - PRE) * factor
    gain = 1 + 1.1 * np.sqrt(np.maximum(0, reference[after:]) * 0.2)
    loss.add(
        (v[after:] - 0.032) * gain,
        0.0043 / strength,
        ds[after:] * gain[..., None],
        positive=True,
    )


def approach(loss, contact, tangent, factor):
    """Bring the index towards the ball as the middle finger takes load."""
    strength = 1.11
    a = (slice((196 - START) * factor, STEPS * factor), RIGHT, INDEX)
    gap, dg = contact.tips_m[a], tangent.tips_m[a]
    force, df = contact.region_n[a], tangent.region_n[a]
    lead = 0.0014 * factor / DT
    for value, jac, width in (
        (gap, dg, 5.7e-6),
        (
            gap[1:] + lead * np.diff(gap),
            dg[1:] + lead * np.diff(dg, axis=0),
            8.1e-6,
        ),
    ):
        # The squared residual grows almost linearly at large gaps. Keep
        # a finite slope on a separated finger with zero force derivative.
        x = np.maximum(value + 0.00021, 0.0)
        w = 1 + x / 0.00071
        residual = x / np.sqrt(w)
        slope = (0.5 + 0.5 / w) / np.sqrt(w)
        loss.add(residual, width / strength, jac * slope[..., None], positive=True)
    for target, width in ((1.9, 0.008), (0.85, 0.0035)):
        loss.add(target - force, width / strength, -df, positive=True)

    late = (slice((201 - START) * factor, STEPS * factor), RIGHT, MIDDLE)
    for target, width in ((13.3, 0.017), (16.5, 0.0042)):
        loss.add(
            contact.region_n[late] - target,
            width,
            tangent.region_n[late],
            positive=True,
        )

    # Encourage the middle finger to share the load with the ring finger
    # through the first change of grip (354–386 ms before queue delay).
    early = (slice((177 - START) * factor, (193 - START) * factor), RIGHT, MIDDLE)
    loss.add(
        contact.tips_m[early] + 0.000135,
        1.46e-6 / strength,
        tangent.tips_m[early],
        positive=True,
    )
    loss.add(
        0.75 - contact.region_n[early],
        0.0028 / strength,
        -tangent.region_n[early],
        positive=True,
    )
