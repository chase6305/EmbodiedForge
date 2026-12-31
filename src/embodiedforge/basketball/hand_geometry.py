"""Collision surfaces for the cupped shot with the rigid G1 rubber hands.

Coordinates are millimetres in the wrist yaw link. The table uses +Y into
the palm and is reflected for the left side. A sphere has a centre and a
radius. A capsule has two centreline endpoints and a radius. Each distal
cap approximates the local rounded end of the original visual mesh where
a 120 mm radius ball rolls. The adjoining capsules follow the curved digits.
The hand inertia stays on the original rigid link.
"""

import xml.etree.ElementTree as ET
from enum import IntEnum

import mujoco as mj
import numpy as np

# Keep the middle-finger marker used for wrist kinematics on both hands.
TIPS = {
    "middle": (170.18, 42.43, 6.65, 2.50),
    "index": (164.39, 41.08, 30.63, 2.51),
    "ring": (165.83, 40.47, -15.69, 2.48),
    "little": (157.41, 38.32, -38.02, 2.75),
    "thumb": (125.0, 18.2, 56.4, 7.25),
}
# Largest common radii rounded down to 0.01 mm for both rubber meshes.
# Rebuild with benchmarks/calibrate_g1_fingertips.py. Keep the original
# table above for the existing cupped and adaptive courts.
INSCRIBED_MM = {
    "middle": 2.40,
    "index": 2.39,
    "ring": 2.37,
    "little": 2.65,
    "thumb": 5.69,
    "middle_end": 3.88,
    "index_end": 3.88,
    "ring_end": 3.92,
    "little_end": 3.84,
    "thumb_end": 4.45,
}
_MARKER = "inscribed_fingertips"
_CAP_MARKER = "middle_capsule"
_DISTAL_MARKER = "distal_capsules"
# Endpoints and radius in millimetres, measured inside both rubber meshes.
# Only the distal-capsule court uses these shapes. The little fingertip
# remains spherical. The wrist reference and all shafts remain unchanged.
DISTAL_MM = {
    "index": (164.068, 41.109, 30.305, 164.454, 41.375, 30.822, 2.174),
    "middle": (169.878, 42.594, 6.667, 170.281, 42.671, 7.413, 2.127),
    "ring": (165.800, 40.460, -15.607, 165.537, 40.294, -15.519, 2.382),
    "little": (157.413, 38.372, -37.955, 2.631),
}
# The original tip centre remains one end. Only the side facing the index
# finger extends, along the contour over which the ball rolls at release.
# Both end caps and every generator are inside the OEM rubber triangles.
MIDDLE_END_MM = (170.18, 42.35, 7.30)
PALM = {
    "thenar": (69, -3.4, 22, 103, -3.6, 20, 13.35),
    "palm": (58, -5, 1, 103, -5, 2, 13.1),
    "hypothenar": (67, -3.65, -22, 100, -3.5, -23, 12.6),
    "base": (48, -3.8, -8, 48, -3.8, 8, 16.6),
}
PHALANGES = {
    "index_base": (103, 0, 24, 140, 3.2, 27, 7.16),
    "middle_base": (104, 0.4, 7, 145, 2.8, 6.7, 7.1),
    "ring_base": (103, 0, -12, 141, 3, -14, 7.1),
    "little_base": (101, -1, -30, 135, 3, -35, 6.86),
    "thumb_base": (87, -1, 38, 111, 6.5, 53, 7.77),
    "thumb_end": (109, 6.5, 53, 124.5, 17, 56, 7.64),
    "index_mid": (140, 3.2, 27, 158, 18, 30, 6.08),
    "middle_mid": (145, 2.8, 6.7, 163, 17.5, 6.7, 6.2),
    "ring_mid": (141, 3, -14, 159, 16, -15.2, 6.25),
    "little_mid": (135, 3, -35, 151.4, 16.5, -37, 5.92),
    "index_end": (158, 18, 30, 163.6, 35.68, 30.5, 4.3),
    "middle_end": (163, 17.5, 6.7, 169.4, 36.65, 6.7, 4.32),
    "ring_end": (159, 16, -15.2, 165, 34.8, -15.4, 4.37),
    "little_end": (151.4, 16.5, -37, 156.4, 33.1, -37.5, 4.38),
}
# These cover the housing. A collision with the housing must be reported
# as a body impact and may never count towards a successful grip.
HOUSING = {
    "base_guard": (28, -1, -4, 28, -1, 4, 23.5),
    "plate_guard": (34.45, 19.86, -6, 34.45, 19.86, 6, 4.07),
    "back_guard": (33, -24, -10, 33, -24, 10, 5.8),
    "rim_guard": (36, -3, -24, 36, -3, 24, 5.3),
}
PATCHES = {**TIPS, **PALM, **PHALANGES}
GEOMETRY = {**PATCHES, **HOUSING}
REGIONS = (*TIPS, "palm")


# Measured in the same reflected wrist frame. Each row has a separate
# centreline clearance certificate against both complete rubber meshes.
# The four wrist housing guards retain their existing geometry.
RUBBER_MM = {
    "middle": (169.8506, 42.5761, 6.5462, 170.2818, 42.6735, 7.4212, 2.1251),
    "index": (163.9082, 41.057, 30.2437, 164.4749, 41.44, 30.8198, 2.1165),
    "ring": (165.7989, 40.4517, -15.6078, 165.5904, 40.3072, -15.4422, 2.3899),
    "little": (157.4628, 38.4639, -37.8421, 2.5493),
    "thumb": (125.0, 18.2, 56.4, 5.69),
    "thenar": (69.379, -2.229, 20.437, 101.724, -2.155, 18.942, 11.576),
    "palm": (56.844, 2.655, -0.073, 103.08, 1.795, 0.002, 3.587),
    "hypothenar": (65.42, -2.737, -18.558, 96.636, -2.416, -17.523, 10.975),
    "base": (55.152, 5.276, -13.176, 48.567, 7.231, 7.432, 3.466),
    "index_base": (103.315, 0.487, 23.666, 140.09, 4.369, 27.406, 5.285),
    "middle_base": (107.512, 0.221, 6.945, 145.066, 3.837, 6.413, 5.159),
    "ring_base": (103.2, -0.358, -12.025, 141.117, 3.418, -14.127, 5.353),
    "little_base": (101.09, -0.719, -30.123, 135.034, 4.131, -35.044, 5.363),
    "thumb_base": (84.492, -1.463, 36.319, 110.752, 6.953, 52.594, 5.336),
    "thumb_end": (109.0, 6.5, 53.0, 124.5, 17.0, 56.0, 4.448),
    "index_mid": (140.291, 4.158, 27.821, 158.106, 19.414, 30.206, 5.333),
    "middle_mid": (145.257, 3.968, 6.676, 163.064, 19.029, 6.694, 5.455),
    "ring_mid": (141.424, 4.01, -14.258, 159.145, 17.433, -15.319, 5.315),
    "little_mid": (135.371, 4.018, -34.999, 151.494, 17.874, -37.271, 5.322),
    "index_end": (158.0, 18.0, 30.0, 163.6, 35.68, 30.5, 3.88),
    "middle_end": (163.0, 17.5, 6.7, 169.4, 36.65, 6.7, 3.88),
    "ring_end": (159.0, 16.0, -15.2, 165.0, 34.8, -15.4, 3.918),
    "little_end": (151.4, 16.5, -37.0, 156.4, 33.1, -37.5, 3.837),
}


class HandFit(IntEnum):
    """Numeric version in the court. Older True flags select tips only."""

    NONE = 0
    TIPS = 1
    RUBBER = 2

    @property
    def flag(self):
        """Preserve Boolean flags in older run manifests."""
        return int(self) if self == HandFit.RUBBER else bool(self)


def fitted_patches(profile):
    return {HandFit.NONE: {}, HandFit.TIPS: DISTAL_MM, HandFit.RUBBER: RUBBER_MM}[
        HandFit(profile)
    ]


def region(part):
    return REGIONS.index("palm" if part in PALM else part.split("_")[0])


def contact_name(side, part):
    if part == "middle":
        return f"{side}_hand_collision"
    return f"{side}_{part}_contact"


def region_loads(pairs, side):
    """Sum normal loads from the tip and all phalanges, excluding the housing."""
    loads = [0] * len(REGIONS)
    for part in PATCHES:
        loads[region(part)] += pairs[contact_name(side, part), "ball"][0]
    return loads


def _shape(side, part, *, distal=False):
    *coords, radius = (fitted_patches(distal) if distal else GEOMETRY)[part]
    points = np.asarray(coords).reshape(-1, 3) * (1, -1 if side == "left" else 1, 1)
    return points / 1000, radius / 1000


def attach(world, side):
    link = world.find(f".//body[@name='{side}_wrist_yaw_link']")
    original = link.find(f"geom[@name='{side}_hand_collision']")
    template = {k: v for k, v in original.attrib.items() if k not in ("pos", "fromto")}
    for part in GEOMETRY:
        geom = original if part == "middle" else ET.SubElement(link, "geom", template)
        points, radius = _shape(side, part)
        sphere = len(points) == 1
        geom.attrib.update(
            name=contact_name(side, part),
            type="sphere" if sphere else "capsule",
            size=str(radius),
            contype="18",
            solref=".004 1",
            solimp=".62 .95 .002",
            solmix="1.4",
        )
        geom.set("pos" if sphere else "fromto", " ".join(map(str, points.ravel())))
    # The pitch housing is 57 mm across and ends at the yaw joint. The
    # original broad capsule also covered this joint and projected through
    # the palm at high wrist bend. Its moving cover now has separate shapes.
    wrist = world.find(f".//geom[@name='{side}_wrist_collision']")
    wrist.attrib.update(size=".0286", fromto="-.012 0 0 .046 0 0")
    # The stock pitch and roll covers are visual-only. Bit 16 allows
    # hand-to-cover contact without adding internal constraints between
    # adjacent shoulder, neck and torso components. Bit 1 admits the ball.
    sign = -1 if side == "right" else 1
    for joint, name, radius, ends in (
        ("pitch", "mount", 0.030, (0, 17 * sign, 5, 0, 39 * sign, -17)),
        ("roll", "cap", 0.034, (-7, 0, 0, 7, 0, 0)),
        ("roll", "shell", 0.034, (0, 6 * sign, -11, 0, 6 * sign, -65)),
    ):
        parent = world.find(f".//body[@name='{side}_shoulder_{joint}_link']")
        ET.SubElement(
            parent,
            "geom",
            name=f"{side}_shoulder_{name}_guard",
            group="3",
            type="capsule",
            size=str(radius),
            fromto=" ".join(str(x / 1000) for x in ends),
            contype="0",
            conaffinity="17",
            condim="3",
            friction=".9 .001 .0001",
            solref=".008 1",
            solimp=".1 .95 .005",
        )


def inscribe_fingertips(root):
    """Apply the measured distal radii once, preserving centres and inertia."""
    custom = root.find("custom")
    if custom is None or custom.find("numeric[@name='adaptive']") is None:
        raise ValueError("Inscribed fingertips require an adaptive court")
    if custom.find(f"numeric[@name='{_MARKER}']") is not None:
        raise ValueError("This court already uses inscribed fingertips")
    ET.SubElement(custom, "numeric", name=_MARKER, data="1")
    world = root.find("worldbody")
    for side in ("left", "right"):
        for part, radius in INSCRIBED_MM.items():
            name = contact_name(side, part)
            world.find(f".//geom[@name='{name}']").set("size", str(radius / 1000))


def inscribed(model):
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, _MARKER) >= 0


def middle_endpoints(side):
    """Capsule endpoints in metres in the wrist frame."""
    mm = np.array([TIPS["middle"][:3], MIDDLE_END_MM])
    return mm * (1, -1 if side == "left" else 1, 1) / 1000


def extend_middle(root):
    """Fit one short capsule per middle finger, preserving the link inertia."""
    custom = root.find("custom")
    if (
        custom is None
        or custom.find(f"numeric[@name='{_MARKER}']") is None
        or custom.find("numeric[@name='relaxed_lift'][@data='3']") is None
        or custom.find(f"numeric[@name='{_CAP_MARKER}']") is not None
    ):
        raise ValueError("A middle capsule requires the original cradle court")
    ET.SubElement(custom, "numeric", name=_CAP_MARKER, data="1")
    for side in ("left", "right"):
        name = contact_name(side, "middle")
        geom = root.find(f"worldbody//geom[@name='{name}']")
        del geom.attrib["pos"]
        geom.set("type", "capsule")
        geom.set("fromto", " ".join(map(str, middle_endpoints(side).ravel())))


def has_middle_capsule(model):
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, _CAP_MARKER) >= 0


def has_distal_capsules(model):
    return mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, _DISTAL_MARKER) >= 0


def hand_fit(model):
    if not has_distal_capsules(model):
        return HandFit.NONE
    version = model.numeric(_DISTAL_MARKER).data
    if len(version) != 1 or version[0] not in (HandFit.TIPS, HandFit.RUBBER):
        raise ValueError("Unsupported rubber hand profile")
    return HandFit(version[0])


def distal_shape(side, part, *, profile=HandFit.TIPS):
    """Fitted centreline and radius in the wrist frame, in metres."""
    if side not in ("left", "right") or part not in DISTAL_MM:
        raise ValueError("Expected one of the four long fingertips")
    if not profile:
        raise ValueError("Missing fitted hand profile")
    return _shape(side, part, distal=profile)


def fit_distal_capsules(root, profile=HandFit.TIPS):
    """Apply one set of fitted rubber patches to a middle-capsule hand."""
    profile = HandFit(profile)
    custom = root.find("custom")
    if (
        custom is None
        or not profile
        or custom.find(f"numeric[@name='{_CAP_MARKER}']") is None
        or custom.find(f"numeric[@name='{_DISTAL_MARKER}']") is not None
    ):
        raise ValueError("Use the original middle-capsule court for distal fitting")
    ET.SubElement(custom, "numeric", name=_DISTAL_MARKER, data=str(int(profile)))
    for side in ("left", "right"):
        for part in fitted_patches(profile):
            geom = root.find(f"worldbody//geom[@name='{contact_name(side, part)}']")
            points, radius = _shape(side, part, distal=profile)
            for key in ("pos", "fromto"):
                geom.attrib.pop(key, None)
            geom.set("size", str(radius))
            geom.set("type", "sphere" if len(points) == 1 else "capsule")
            geom.set(
                "pos" if len(points) == 1 else "fromto",
                " ".join(map(str, points.ravel())),
            )


def fitted_contract(profile):
    """Fields shared by the fitted court, transfer audit and actor."""
    patches = fitted_patches(profile)
    if not patches:
        raise ValueError("Expected a fitted hand")
    contract = {
        "inscribed_radii_mm": {
            **INSCRIBED_MM,
            **{key: shape[-1] for key, shape in patches.items()},
        },
        "distal_tips_mm": {key: list(patches[key]) for key in DISTAL_MM},
    }
    if profile == HandFit.RUBBER:
        contract["rubber_patches_mm"] = {
            key: list(value) for key, value in patches.items() if key not in DISTAL_MM
        }
    return contract


def hand_contract(model):
    """Keep older weight manifests byte-compatible with their original courts."""
    if not inscribed(model):
        return {}
    profile = hand_fit(model)
    if profile:
        return fitted_contract(profile)
    contract = {"inscribed_radii_mm": dict(INSCRIBED_MM)}
    if has_middle_capsule(model):
        contract["middle_capsule_end_mm"] = list(MIDDLE_END_MM)
    return contract


def nearest_cap(model, data, geom, point):
    """Point on a sphere or capsule centreline nearest a world-space point."""
    center = data.geom_xpos[geom]
    if model.geom_type[geom] == mj.mjtGeom.mjGEOM_SPHERE:
        return center
    if model.geom_type[geom] != mj.mjtGeom.mjGEOM_CAPSULE:
        raise ValueError("Expected a sphere or capsule")
    axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
    half = model.geom_size[geom, 1]
    return center + axis * np.clip((point - center) @ axis, -half, half)


def validate_hand(model, side):
    """Ensure asset and collision-only models resolve the same hand frames."""
    link = model.body(f"{side}_wrist_yaw_link").id
    rotation = np.empty(9)
    fitted = inscribed(model)
    extended = has_middle_capsule(model)
    distal = hand_fit(model)
    if distal and not extended:
        raise ValueError("Distal capsules require a middle capsule")
    if extended and not fitted:
        raise ValueError("A middle capsule requires inscribed fingertips")
    for part in GEOMETRY:
        geom = model.geom(contact_name(side, part))
        points, radius = _shape(side, part)
        if extended and part == "middle":
            points = middle_endpoints(side)
        if fitted and part in INSCRIBED_MM:
            radius = INSCRIBED_MM[part] / 1000
        if part in fitted_patches(distal):
            points, radius = _shape(side, part, distal=distal)
        expected = mj.mjtGeom.mjGEOM_SPHERE
        ends = geom.pos[None, :]
        if len(points) == 2:
            expected = mj.mjtGeom.mjGEOM_CAPSULE
            mj.mju_quat2Mat(rotation, geom.quat)
            half = rotation.reshape(3, 3)[:, 2] * geom.size[1]
            ends = geom.pos + np.array([half, -half])
        if (
            model.geom_type[geom.id] != expected
            or model.geom_bodyid[geom.id] != link
            or geom.size[0] != radius
            or np.abs(ends - points).max() > 1e-10
        ):
            raise ValueError(f"Incompatible cupped hand geometry for {side} {part}")
