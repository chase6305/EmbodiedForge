"""Native contact sensors shared by the training grid and ONNX pickup audit."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from g1_contact_trials import spec
from g1_finger_loads import LIFT, SUPPORT, THRESHOLD_N, longest_ms
from g1_support_cases import CORNERS

from embodiedforge.basketball.hand_geometry import (
    HOUSING,
    PATCHES,
    REGIONS,
    contact_name,
    has_distal_capsules,
    has_middle_capsule,
    region,
)
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import (
    ARM_CAPSULES,
    BALL_RADIUS,
    DT,
    SIDES,
    SOLES,
    SPEED,
    scene_xml,
)

METRICS = (
    "left_ms",
    "right_ms",
    "both_ms",
    "left_half_n_ms",
    "right_half_n_ms",
    "left_one_n_ms",
    "right_one_n_ms",
    "left_pair_ms",
    "right_pair_ms",
    "min_hand_n",
    "peak_digit_n",
    "peak_hand_n",
    "peak_guard_n",
    "min_guard_mm",
    "peak_effort",
    "peak_speed",
    "loaded_outside_tips",
    "both_longest_ms",
)
PARTS = [contact_name(side, key) for side in SIDES for key in (*PATCHES, *HOUSING)]
GUARDS = [contact_name(side, key) for side in SIDES for key in HOUSING]
DIGITS = [region(s) for s in SUPPORT]
GROUPS = np.eye(len(REGIONS))[[region(s) for s in PATCHES]]
TIPS = [list(PATCHES).index(s) for s in SUPPORT]


MOTION_GEOMS = [
    "ball",
    *(contact_name(side, part) for side in SIDES for part in SUPPORT),
]
MOTION_START = 3 * len(PARTS) + 6 * len(GUARDS)
MOTION_END = MOTION_START + 9 * len(MOTION_GEOMS)
CAPSULE_END = MOTION_END + 3 * len(SIDES)
DISTAL = list(range(len(MOTION_GEOMS) - 1))
DISTAL_END = MOTION_END + 3 * len(DISTAL)
MIDDLE = [MOTION_GEOMS.index(contact_name(side, "middle")) - 1 for side in SIDES]


def instrumented(source, index, radius, pad_shifts, *, motion=False, arms=False):
    """Attach read-only force sensors and apply one physical profile."""
    return instrumented_profile(
        source, CORNERS[index], radius, pad_shifts, motion=motion, arms=arms
    )


def instrumented_profile(
    source, parameters, radius, pad_shifts, *, motion=False, arms=False, soles=False
):
    """Measure the same patches on a sampled or interpolated drive profile."""
    profile = spec(parameters)
    dynamics = profile.pop("dynamics")
    root = scene_xml(
        source, form="adaptive", radius=BALL_RADIUS + radius * 0.001, **profile
    )
    sensors = ET.SubElement(root, "sensor")
    for name in PARTS:
        ET.SubElement(sensors, "contact", data="force", geom1=name, geom2="ball")
    for name in GUARDS:
        for key in ("framepos", "framezaxis"):
            ET.SubElement(sensors, key, objtype="geom", objname=name)
    if motion:
        for name in MOTION_GEOMS:
            for key in ("framepos", "framelinvel", "frameangvel"):
                ET.SubElement(sensors, key, objtype="geom", objname=name)
        # Keep the same order as the position and velocity blocks above.
        # The rubber profiles extend all three support tips on each hand.
        if root.find("custom/numeric[@name='distal_capsules']") is not None:
            axes = DISTAL
        elif root.find("custom/numeric[@name='middle_capsule']") is not None:
            axes = MIDDLE
        else:
            axes = ()
        for i in axes:
            ET.SubElement(
                sensors, "framezaxis", objtype="geom", objname=MOTION_GEOMS[i + 1]
            )
    if arms:
        for name in ARM_CAPSULES:
            ET.SubElement(
                sensors, "distance", geom1="torso_collision", geom2=name, cutoff="1"
            )
    if soles:
        # The hold audit splits this suffix before calling arm_gaps_mm.
        for name in SOLES:
            ET.SubElement(sensors, "contact", data="force", geom1="floor", geom2=name)
        for name in SOLES:
            ET.SubElement(sensors, "framepos", objtype="geom", objname=name)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    dynamics.apply(model)
    RubberDynamics(*(1 + np.asarray(pad_shifts))).apply(model)
    return model


def patch_forces(sensor):
    """Contact sensor forces in the same hand and patch order as HandTrace."""
    return sensor[..., : 3 * len(PARTS)].reshape(*sensor.shape[:-1], 2, -1, 3)[..., 0]


def tip_motion(model, sensor):
    """Tangential velocity and signed gap of the same pre-step tip contact.

    Include both angular velocities. Values for separated tips are only
    kinematic predictions. Measure sliding using a separate load mask.
    """
    tail = sensor[..., MOTION_START:MOTION_END]
    if tail.shape[-1] != len(MOTION_GEOMS) * 9:
        raise ValueError("Missing frame sensors for fingertip motion")
    shape = tail.shape[:-1]
    pose = tail.reshape(*shape, len(MOTION_GEOMS), 3, 3)
    radii = np.array([model.geom(key).size[0] for key in MOTION_GEOMS])
    pos, linear, omega = (pose[..., i, :] for i in range(3))
    line = pos[..., :1, :] - pos[..., 1:, :]
    shift = None
    if has_distal_capsules(model) or has_middle_capsule(model):
        caps = DISTAL if has_distal_capsules(model) else MIDDLE
        axes = sensor[..., MOTION_END : MOTION_END + 3 * len(caps)]
        if axes.shape[-1] != 3 * len(caps):
            raise ValueError("Missing capsule axes for fingertip motion")
        axes = axes.reshape(*shape, len(caps), 3)
        half = np.array([model.geom(MOTION_GEOMS[i + 1]).size[1] for i in caps])
        shift = (
            axes
            * np.clip((line[..., caps, :] * axes).sum(axis=-1), -half, half)[..., None]
        )
        line[..., caps, :] -= shift
    dist = np.linalg.norm(line, axis=-1, keepdims=True)
    n = line / dist
    offset = (dist + (radii[1:] - radii[0])[:, None]) * 0.5
    lever = n * offset
    if shift is not None:
        # MuJoCo reports velocity at the geom centre, not the nearer end cap.
        lever[..., caps, :] += shift
    finger = linear[..., 1:, :] + np.cross(omega[..., 1:, :], lever)
    ball = linear[..., :1, :] + np.cross(omega[..., :1, :], n * (offset - dist))
    rel = ball - finger
    tangent = rel - n * np.sum(rel * n, axis=-1, keepdims=True)
    gap = dist[..., 0] - radii[0] - radii[1:]
    return (
        tangent.reshape(*shape, len(SIDES), len(TIPS), 3),
        gap.reshape(*shape, len(SIDES), len(TIPS)),
    )


def tip_velocity(model, sensor):
    return tip_motion(model, sensor)[0]


def arm_gaps_mm(sensor):
    """Signed native distances, in arm order, at the incoming poses."""
    width = sensor.shape[-1] - len(ARM_CAPSULES)
    if width not in (MOTION_START, MOTION_END, CAPSULE_END, DISTAL_END):
        raise ValueError("Missing arm-to-torso distance sensors")
    return 1000 * sensor[..., width:]


def housing_gap_mm(model, x, sensor):
    """Return signed clearances to each rigid housing before each control."""
    frames = sensor[..., 3 * len(PARTS) : MOTION_START].reshape(
        *x.shape[:2], len(GUARDS), 2, 3
    )
    sizes = np.stack([model.geom(name).size for name in GUARDS])
    center, axis = frames[..., 0, :], frames[..., 1, :]
    diff = x[:, :, None, 37:40] - center
    dist = np.clip((diff * axis).sum(-1), -sizes[:, 1], sizes[:, 1])
    return 1000 * (
        np.linalg.norm(diff - dist[..., None] * axis, axis=-1)
        - sizes[:, 0]
        - model.geom("ball").size[0]
    )


def effort_ratio(model, x, u):
    """Absolute demand before the actuator clips its output."""
    effort = (u - x[:, :, 8:37]) * model.actuator_gainprm[:, 0] + x[
        :, :, 50:79
    ] * model.actuator_biasprm[:, 2]
    return abs(effort / model.actuator_forcerange[:, 1])


def measures(model, x, u, sensor, *, with_tips=False):
    """Incoming pose and contact forces are both sampled before each step."""
    raw = patch_forces(sensor)
    patches = raw[..., : len(PATCHES)]
    load = np.where(patches > 1e-6, patches, 0) @ GROUPS
    v = load[:, LIFT][:, :, :, DIGITS]
    # Measure the actual tip, independent of the grouped phalanx forces.
    only_tips = patches[:, LIFT][:, :, :, TIPS]
    extra = ((v > THRESHOLD_N) & (only_tips <= THRESHOLD_N)).sum((1, 2, 3))
    weakest = v.min(-1)
    both = (weakest > THRESHOLD_N).all(-1)

    def duration(a):
        return a.sum(1) * (DT * 1000)

    housing = raw[..., len(PATCHES) :].max((1, 2, 3))
    gap = housing_gap_mm(model, x, sensor)
    demand = effort_ratio(model, x, u).max((1, 2))
    speed = abs(x[:, :, 50:79] / SPEED).max((1, 2))
    hands = load[:, LIFT.start :].sum(-1)
    result = np.column_stack(
        (
            duration(weakest > THRESHOLD_N),
            duration(both),
            duration(weakest > 0.5),
            duration(weakest > 1.0),
            duration((v > THRESHOLD_N).sum(-1) >= 2),
            hands.min((1, 2)),
            v.max((1, 2, 3)),
            hands.max((1, 2)),
            housing,
            gap.min((1, 2)),
            demand,
            speed,
            extra,
            longest_ms(both),
        )
    )
    return (result, only_tips) if with_tips else result
