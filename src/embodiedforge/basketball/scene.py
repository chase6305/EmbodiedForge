"""A single free basketball, a free-base G1 and a rigid hoop at the world origin."""

import hashlib
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import mujoco as mj
import numpy as np

from . import pickup, relaxed_lift
from .court import RIM_HEIGHT, RIM_RADIUS, TUBE_RADIUS, _values
from .hand_geometry import (
    GEOMETRY,
    HandFit,
    attach,
    contact_name,
    extend_middle,
    fit_distal_capsules,
    inscribe_fingertips,
    validate_hand,
)

# mjlab 1.3.0, asset_zoo/robots/unitree_g1/xmls/g1.xml. No SDK imports.
G1_SHA256 = "8c3eedf5c2052915715ba793f274cf8e08b914a869234c01ab3a510f25cd1ca3"
# Canonical collision-only scenes generated from that exact asset. They
# already contain the robot, PD actuators, floor, free ball and rigid hoop.
# Do not run the conversion twice or accept an arbitrary model for the adjoint.
COURT_SHA256 = {
    "two-hand": "57674e43e2f245e278e20b83b7a7b2d57c43238eb6170750da79a8cc81319d43",
    "overhead": "f4f13a1af44cf3b6ddbb55f854f97326770ce662de5f555083d9e7b4b4a26827",
    "cupped": "3709f3ded6e42d1a9f67d014a215d6b1aac1bc47023374460352ffc859181079",
    "adaptive": "fbb8add6d9587859f21bfe6dc66389325bf048009ced8e3dbea41ad7d6154d7d",
}
INSCRIBED_COURT_SHA256 = (
    "c562e3d893c09cdc10fd0a32228f546de6a47a4af1d3d6f7cc1dbfa7709aadbc"
)
FREE_START_COURT_SHA256 = (
    "8236ce7e3143a1896b63802d9e0036694a8751b7ed99a99d065ff8e919669ff0"
)
RELAXED_COURT_SHA256 = (
    "86635a020894c27e06062c432eb78ca5c9a408af830a0de53d9babc7f6a95848"
)
SMOOTH_COURT_SHA256 = "c73b9c691be814f91b2edd61b0f0a6eecf1c5514c2c42b00d8dc7d2a69208daf"
CRADLE_COURT_SHA256 = "e1453ef20239e22d7aa131e37dcc6c2de24408a27872b140b05296d2e476519e"
MIDDLE_CAPSULE_SHA256 = (
    "ce8b41ab71523a9a3eb4d872888ea796bc47b412f61fa3c6c7c74fc9bf63726c"
)
DISTAL_CAPSULES_SHA256 = (
    "bdd9ea3269a65f3c3274993541b90d7ad9b22da66b2abf572541cf06c0ca3749"
)
RUBBER_CAPSULES_SHA256 = (
    "d2b92ae612738b36ec125ddd524c955d04d06985add97dc4e6a5e1d147a8bc4c"
)
DISTAL_COURTS = {
    DISTAL_CAPSULES_SHA256: HandFit.TIPS,
    RUBBER_CAPSULES_SHA256: HandFit.RUBBER,
}
CAPSULE_COURTS = frozenset((MIDDLE_CAPSULE_SHA256, *DISTAL_COURTS))
CRADLE_COURTS = CAPSULE_COURTS | {CRADLE_COURT_SHA256}
SMOOTH_COURTS = CRADLE_COURTS | {SMOOTH_COURT_SHA256}
RELAXED_COURTS = SMOOTH_COURTS | {RELAXED_COURT_SHA256}
FREE_START_COURTS = RELAXED_COURTS | {FREE_START_COURT_SHA256}
FITTED_COURTS = FREE_START_COURTS | {INSCRIBED_COURT_SHA256}
DT = 0.002
GRAVITY = 9.81
BALL_RADIUS = 0.12
BALL_MASS = 0.605

RIM_SEGMENTS = 48
PAD_RADIUS = 0.045
MULTI_FINGER = ("cupped", "adaptive")
FORMS = ("two-hand", "overhead", *MULTI_FINGER)
TIP_RADIUS = 0.009
# Distal contact centre in each fixed rubber hand's wrist-yaw frame.
# The fingers extend along +X, the palmar sides face -Y (left) and +Y (right).
TIP_CENTERS = ((0.166, -0.039, 0.0065), (0.166, 0.039, 0.0065))
SIDES = ("left", "right")
PADS = tuple(f"{side}_hand_collision" for side in SIDES)
ARM_CAPSULES = tuple(
    f"{side}_{part}_collision"
    for side in SIDES
    for part in ("shoulder_yaw", "elbow_yaw", "wrist")
)
BODY_CLEARANCE = (
    "torso_collision",
    "left_wrist_collision",
    "right_wrist_collision",
    "head_collision",
)
SOLES = tuple(
    f"{side}_sole{i}_{j}" for side in SIDES for i in range(2) for j in range(2)
)
LAUNCH_PAIRS = tuple(("floor", sole) for sole in SOLES) + tuple(
    (pad, "ball") for pad in PADS
)


def launch_pairs(form):
    """Each physical patch gets one contact bit, including in batch mode."""
    if form not in MULTI_FINGER:
        return LAUNCH_PAIRS
    return LAUNCH_PAIRS + tuple(
        (contact_name(side, part), "ball")
        for side in SIDES
        for part in GEOMETRY
        if part != "middle"
    )


# The order is part of the model contract. Rates are monitored during replay.
EFFORT = np.array(
    [88, 139, 88, 139, 50, 50] * 2 + [88, 50, 50] + ([25] * 5 + [5] * 2) * 2
)
SPEED = np.array(
    [32, 20, 32, 20, 37, 37] * 2 + [32, 37, 37] + ([37] * 5 + [22] * 2) * 2
)
_INERTIA = (
    [0.01018, 0.0251, 0.01018, 0.0251, 0.00722, 0.00722] * 2
    + [0.01018, 0.00722, 0.00722]
    + ([0.00361] * 5 + [0.0043238] * 2) * 2
)
_KP = (
    [350, 370, 215, 390, 350, 220] * 2
    + [180, 260, 310]
    + [145, 145, 95, 90, 50, 32, 32] * 2
)
_KV = [13, 12, 7, 13, 10, 6] * 2 + [6, 8, 9] + [5, 4, 3, 2.2, 1.2, 0.66, 0.66] * 2


def _read_source(source):
    """Resolve an existing model locally. Never fetch assets or import mjlab."""
    source = source or os.environ.get("EMBODIEDFORGE_G1_XML")
    if not source:
        spec = find_spec("mjlab")
        if spec is None or not spec.origin:
            raise FileNotFoundError(
                "Supply --g1 /path/to/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml "
                "from mjlab 1.3.0 or the matching bundle/court.xml for physics. "
                "EMBODIEDFORGE_G1_XML also accepts either path."
            )
        source = Path(spec.origin).parent / "asset_zoo/robots/unitree_g1/xmls/g1.xml"
    path = Path(source).expanduser().resolve()
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if (
        digest != G1_SHA256
        and digest not in FITTED_COURTS
        and digest not in COURT_SHA256.values()
    ):
        raise ValueError(
            "Unsupported G1 XML. Use the original mjlab 1.3.0 g1.xml "
            "or an unmodified collision-only court.xml from an exported bundle."
        )
    return path, payload, digest


def g1_path(source: str | Path | None = None) -> Path:
    """Resolve the original G1 asset for callers requiring the visual meshes."""
    path, _, digest = _read_source(source)
    if digest != G1_SHA256:
        raise ValueError("Rendering requires the original mjlab 1.3.0 G1 assets")
    return path


def shot_form(model):
    """Identify the motion from the compiled court, including standalone XML."""
    for form in MULTI_FINGER:
        if mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, form) >= 0:
            for side in SIDES:
                validate_hand(model, side)
            return form
    marker = mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, "overhead")
    if marker < 0:
        return "two-hand"
    for name, center in zip(PADS, TIP_CENTERS, strict=True):
        pad = model.geom(name)
        if pad.size[0] != TIP_RADIUS or not np.array_equal(pad.pos, center):
            raise ValueError("Incompatible overhead hand geometry")
    return "overhead"


def _robot(root, world, visuals, form):
    root.remove(root.find("sensor"))
    if not visuals:
        root.remove(root.find("asset"))
        for parent in root.iter():
            for child in list(parent):
                if child.get("class") == "visual":
                    parent.remove(child)
    # Preserve the model's self-collision exclusions. Masks are ball 1,
    # robot 2, static court 4, net 8 and hand-to-shoulder 16. The hands
    # are rigidly attached to the wrists.
    for g in world.iter("geom"):
        if g.get("class") != "visual":
            g.attrib.update(
                contype="2",
                conaffinity="3",
                condim="3",
                friction=".9 .001 .0001",
                solref=".008 1",
                solimp=".1 .95 .005",
            )
    if form in ("overhead", *MULTI_FINGER):
        ET.SubElement(ET.SubElement(root, "custom"), "numeric", name=form, data="1")
    for side, sign, tip in zip(SIDES, (1, -1), TIP_CENTERS, strict=True):
        pad = world.find(f".//geom[@name='{side}_hand_collision']")
        del pad.attrib["fromto"]
        pad.attrib.update(
            type="sphere", size=str(PAD_RADIUS), pos=f".116 {-sign * 0.01} 0"
        )
        if form == "overhead":
            pad.attrib.update(
                size=str(TIP_RADIUS),
                pos=_values(tip),
                solref=".004 1",
                solimp=".62 .95 .002",
            )
        elif form in MULTI_FINGER:
            attach(world, side)
        foot = world.find(f".//body[@name='{side}_ankle_roll_link']")
        for geom in foot.findall("geom[@class='foot_capsule']"):
            foot.remove(geom)
        for i, x in enumerate((-0.05, 0.128)):
            for j, y in enumerate((-0.026, 0.026)):
                ET.SubElement(
                    foot,
                    "geom",
                    name=f"{side}_sole{i}_{j}",
                    type="sphere",
                    group="3",
                    size=".01",
                    pos=f"{x} {y} -.025",
                    contype="2",
                    conaffinity="3",
                    condim="3",
                    friction="1 .005 .0001",
                    solref=".008 1",
                    solimp=".64 .95 .004",
                )
    actuator = ET.SubElement(root, "actuator")
    for joint, arm, limit, kp, kv in zip(
        world.iter("joint"), _INERTIA, EFFORT, _KP, _KV, strict=True
    ):
        joint.set("armature", str(arm))
        name = joint.attrib["name"]
        ET.SubElement(
            actuator,
            "position",
            name=name.removesuffix("_joint"),
            joint=name,
            kp=str(kp),
            kv=str(kv),
            forcerange=f"{-limit} {limit}",
        )


def _court(world):
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="8 8 .1",
        contype="4",
        conaffinity="3",
        condim="3",
        friction="1 .005 .0001",
        solref=".008 1",
        solimp=".64 .95 .004",
    )
    theta = np.arange(RIM_SEGMENTS + 1) * (2 * np.pi / RIM_SEGMENTS)
    hoop = np.column_stack(
        (
            RIM_RADIUS * np.cos(theta),
            RIM_RADIUS * np.sin(theta),
            np.full_like(theta, RIM_HEIGHT),
        )
    )
    metal = dict(
        contype="4",
        conaffinity="3",
        condim="3",
        solref=".004 1",
        solimp=".9 .95 .001",
        friction=".5 .005 .0001",
    )
    for i, (p, q) in enumerate(zip(hoop[:-1], hoop[1:], strict=True)):
        ET.SubElement(
            world,
            "geom",
            name=f"rim_{i}",
            type="capsule",
            size=str(TUBE_RADIUS),
            fromto=_values([*p, *q]),
            rgba=".96 .24 .04 1",
            **metal,
        )
    ET.SubElement(
        world,
        "geom",
        name="board",
        type="box",
        size=".012 .90 .525",
        pos=".393 0 3.425",
        rgba=".69 .87 1 .22",
        **metal,
    )
    body = ET.SubElement(world, "body", name="basketball", pos="0.4 0 1.45")
    ET.SubElement(body, "freejoint", name="ball_free")
    ET.SubElement(body, "inertial", pos="0 0 0")
    ET.SubElement(
        body,
        "geom",
        name="ball",
        type="sphere",
        size=str(BALL_RADIUS),
        rgba=".94 .28 .03 1",
        contype="1",
        conaffinity="2",
        condim="3",
        friction=".9 .001 .0001",
        solref=".008 1",
        solimp=".1 .95 .005",
    )


def scene_xml(
    source=None,
    *,
    visuals=False,
    mass=BALL_MASS,
    friction=0.9,
    radius=BALL_RADIUS,
    form="two-hand",
    inscribed=False,
    free_start=False,
    relaxed=False,
    smooth=False,
    cradle=False,
    middle_capsule=False,
    distal_capsules=False,
):
    distal_capsules = HandFit(distal_capsules)
    if distal_capsules:
        middle_capsule = True
    if middle_capsule:
        cradle = True
    if cradle:
        smooth = True
    if smooth:
        relaxed = True
    if form not in FORMS:
        raise ValueError(f"Unknown G1 shot form {form!r}")
    if relaxed:
        free_start = True
    if free_start:
        inscribed = True
    path, payload, digest = _read_source(source)
    root = ET.fromstring(payload)
    if digest != G1_SHA256:
        if visuals:
            raise ValueError("Rendering requires the original mjlab 1.3.0 G1 assets")
        fitted = digest in FITTED_COURTS and form == "adaptive"
        if not fitted and digest != COURT_SHA256.get(form):
            raise ValueError(f"This court.xml does not match the requested {form} form")
        if inscribed and not fitted:
            inscribe_fingertips(root)
        if free_start and digest not in FREE_START_COURTS:
            pickup.attach(root)
        if relaxed and digest not in RELAXED_COURTS:
            relaxed_lift.attach(root, smooth=smooth, cradle=cradle)
        elif smooth and digest not in SMOOTH_COURTS:
            raise ValueError("Use the original G1 asset to change the rubber profile")
        elif cradle and digest == SMOOTH_COURT_SHA256:
            root.find(f"custom/numeric[@name='{relaxed_lift.MARKER}']").set("data", "3")
        if middle_capsule and digest not in CAPSULE_COURTS:
            extend_middle(root)
        if distal_capsules and DISTAL_COURTS.get(digest) != distal_capsules:
            fit_distal_capsules(root, distal_capsules)
        set_ball(root, mass, friction, radius=radius)
        return root
    if visuals:
        root.find("compiler").set("meshdir", str(path.parent / "assets"))
    else:
        del root.find("compiler").attrib["meshdir"]
    ET.SubElement(
        root,
        "option",
        timestep=str(DT),
        gravity=f"0 0 {-GRAVITY}",
        integrator="Euler",
        iterations="30",
        tolerance="1e-14",
        ls_tolerance="1e-5",
        cone="elliptic",
        solver="Newton",
        jacobian="dense",
    )
    world = root.find("worldbody")
    _robot(root, world, visuals, form)
    if inscribed:
        inscribe_fingertips(root)
    if free_start:
        pickup.attach(root)
    if relaxed:
        relaxed_lift.attach(root, smooth=smooth, cradle=cradle)
    if middle_capsule:
        extend_middle(root)
    if distal_capsules:
        fit_distal_capsules(root, distal_capsules)
    _court(world)
    set_ball(root, mass, friction, radius=radius)
    return root


def set_ball(root, mass, friction, *, radius=BALL_RADIUS):
    """Apply physical changes before compiling the inertia and constraint data."""
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("The basketball must have a positive finite mass")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("The basketball must have a positive finite radius")
    world = root.find("worldbody")
    # Recompile the collision bounds along with the hollow shell inertia.
    # A later change to geom_size alone would leave stale broad-phase bounds.
    world.find("body[@name='basketball']/geom[@name='ball']").set("size", str(radius))
    inertia = 2 / 3 * mass * radius**2
    ball = world.find("body[@name='basketball']/inertial")
    ball.attrib.update(mass=str(mass), diaginertia=_values([inertia] * 3))
    if not np.isfinite(friction) or friction <= 0:
        raise ValueError("Expected positive sliding friction")
    pads = PADS
    if any(
        root.find(f"custom/numeric[@name='{name}']") is not None
        for name in MULTI_FINGER
    ):
        pads = tuple(contact_name(side, part) for side in SIDES for part in GEOMETRY)
    for name in (*pads, "ball"):
        world.find(f".//geom[@name='{name}']").set("friction", f"{friction} .001 .0001")


@dataclass(frozen=True)
class ArmDynamics:
    """Physical perturbations to apply once to the two arms of a fresh model.

    Extra derivative feedback is inside the actuator clamp. Passive damping
    is outside it and uses MuJoCo's implicit treatment during evaluation.
    """

    kp_scale: float = 1.0
    kv_scale: float = 1.0
    kv_add: float = 0.0
    torque_scale: float = 1.0
    mass_scale: float = 1.0
    armature_scale: float = 1.0
    damping: float = 0.0

    def apply(self, model):
        if (
            model.nu != 29
            or not np.isfinite(list(vars(self).values())).all()
            or min(
                self.kp_scale,
                self.kv_scale,
                self.torque_scale,
                self.mass_scale,
                self.armature_scale,
            )
            <= 0
            or min(self.damping, self.kv_add) < 0
        ):
            raise ValueError("Expected positive arm scales and nonnegative damping")
        arms = slice(15, 29)
        joints = model.actuator_trnid[arms, 0]
        dofs = model.jnt_dofadr[joints]
        model.actuator_gainprm[arms, 0] *= self.kp_scale
        model.actuator_biasprm[arms, 1] *= self.kp_scale
        model.actuator_biasprm[arms, 2] *= self.kv_scale
        model.actuator_biasprm[arms, 2] -= self.kv_add
        model.actuator_forcerange[arms] *= self.torque_scale
        model.dof_damping[dofs] += self.damping
        if self.mass_scale != 1 or self.armature_scale != 1:
            links = model.jnt_bodyid[joints]
            model.body_mass[links] *= self.mass_scale
            model.body_inertia[links] *= self.mass_scale
            model.dof_armature[dofs] *= self.armature_scale
            mj.mj_setConst(model, mj.MjData(model))


def build_scene(
    source=None,
    *,
    mass=BALL_MASS,
    friction=0.9,
    radius=BALL_RADIUS,
    contact_counts=False,
    dynamics=None,
    form="two-hand",
    court="original",
    inscribed=False,
    free_start=False,
    relaxed=False,
    smooth=False,
    cradle=False,
    middle_capsule=False,
    distal_capsules=False,
):
    from .court import configure

    root = scene_xml(
        source,
        mass=mass,
        friction=friction,
        radius=radius,
        form=form,
        inscribed=inscribed,
        free_start=free_start,
        relaxed=relaxed,
        smooth=smooth,
        cradle=cradle,
        middle_capsule=middle_capsule,
        distal_capsules=distal_capsules,
    )
    configure(root, court)
    if contact_counts:
        # mjbatch does not bind variable-length contact arrays. The first
        # sensor counts *all* contacts, including those outside the adjoint.
        sensors = ET.SubElement(root, "sensor")
        ET.SubElement(sensors, "contact", data="found")
        for first, second in launch_pairs(form):
            ET.SubElement(sensors, "contact", data="found", geom1=first, geom2=second)
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if dynamics is not None:
        dynamics.apply(model)
    return model
