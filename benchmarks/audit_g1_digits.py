"""Two simulated finger servos on the shooting hand, retaining the D21 arm policy."""

import xml.etree.ElementTree as ET

import audit_g1_substeps as court
import mujoco as mj
import numpy as np
from audit_g1_fine_arena import measured
from audit_g1_palm_pad import attach

from embodiedforge.basketball.hand_geometry import contact_name

DIGITS = ("index", "middle")


def values(a):
    return " ".join(map(str, a))


def shift(x):
    return (x @ x) * np.eye(3) - np.outer(x, x)


def articulate(root, side, kp=600):
    wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
    inertia = wrist.find("inertial")
    mass = float(inertia.get("mass"))
    center = np.fromstring(inertia.get("pos"), sep=" ")
    rotation = np.empty(9)
    quat = np.fromstring(inertia.get("quat"), sep=" ")
    mj.mju_quat2Mat(rotation, quat / np.linalg.norm(quat))
    rot = rotation.reshape(3, 3)
    moment = rot @ np.diag(
        np.fromstring(inertia.get("diaginertia"), sep=" ")
    ) @ rot.T + mass * shift(center)
    first = mass * center
    # Split the measured wrist inertia at neutral flexion. The mass allocation
    # and motor parameters are assumptions for simulation only.
    for digit in DIGITS:
        name = f"{side}_{digit}_flex"
        finger = ET.SubElement(wrist, "body", name=name)
        for suffix in ("_mid", "_end", ""):
            geom = wrist.find(f"geom[@name='{contact_name(side, digit + suffix)}']")
            wrist.remove(geom)
            finger.append(geom)
        pivot = np.fromstring(finger[0].get("fromto"), sep=" ")[:3]
        tip = np.fromstring(finger[2].get("fromto"), sep=" ")[:3]
        com = (pivot + tip) / 2
        dm = 0.004
        diag = np.array([0.00000065, 0.00000048, 0.00000092])
        mass -= dm
        first -= dm * com
        moment -= np.diag(diag) + dm * shift(com)
        ET.SubElement(
            finger, "inertial", pos=values(com), mass=str(dm), diaginertia=values(diag)
        )
        ET.SubElement(
            finger,
            "joint",
            name=name,
            type="hinge",
            axis="0 0 1" if side == "right" else "0 0 -1",
            pos=values(pivot),
            range="-.15 .25",
            armature=".0007",
        )
        ET.SubElement(
            root.find("actuator"),
            "position",
            name=name,
            joint=name,
            kp=str(kp),
            kv=".65",
            ctrlrange="-.15 .25",
            forcerange="-2 2",
        )
    center = first / mass
    tensor = moment - mass * shift(center)
    inertia.attrib.clear()
    inertia.attrib.update(
        pos=values(center),
        mass=str(mass),
        fullinertia=values(tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
    )


class Fingers:
    # Exclude passive hand coordinates from the original arm/ball/net layout.
    passive = ()

    def __init__(self, actor, targets, kp=600):
        self.actor = actor
        self.targets = targets
        self.kp = kp
        self.side = "left" if actor.left else "right"

    def attach_pad(self, root):
        return attach(root, self.side, 32)

    def build(self, arm, cfg, scene, n):
        root = ET.fromstring(
            self.actor.base.court_xml(
                mass=cfg["mass"],
                radius=cfg["radius"],
                friction=cfg["friction"],
                court=scene,
            )
        )
        self.attach_pad(root)
        articulate(root, self.side, self.kp)
        m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        if "rubber" in cfg:
            cfg["rubber"].apply(m)
        if "dynamics" in cfg:
            # Transfer the already perturbed 29 actuators by their joint mapping.
            for field in (
                "actuator_gainprm",
                "actuator_biasprm",
                "actuator_forcerange",
            ):
                getattr(m, field)[: arm.nu] = getattr(arm, field)
            old = arm.jnt_dofadr[arm.actuator_trnid[:, 0]]
            new = m.jnt_dofadr[m.actuator_trnid[: arm.nu, 0]]
            for field in ("dof_armature", "dof_damping"):
                getattr(m, field)[new] = getattr(arm, field)[old]
            links = m.jnt_bodyid[m.actuator_trnid[15:29, 0]].tolist()
            links.extend(m.body(f"{self.side}_{d}_flex").id for d in DIGITS)
            m.body_mass[links] *= cfg["dynamics"].mass_scale
            m.body_inertia[links] *= cfg["dynamics"].mass_scale
            mj.mj_setConst(m, mj.MjData(m))
        self.q = np.array([m.joint(f"{self.side}_{d}_flex").qposadr[0] for d in DIGITS])
        self.v = np.array([m.joint(f"{self.side}_{d}_flex").dofadr[0] for d in DIGITS])
        joints = [m.joint(name) for name in self.passive]
        self.qids = np.delete(
            np.arange(m.nq), [*self.q, *(j.qposadr[0] for j in joints)]
        )
        self.vids = np.delete(
            np.arange(m.nv), [*self.v, *(j.dofadr[0] for j in joints)]
        )
        ball = m.joint("ball_free")
        if (
            self.qids[36] != ball.qposadr[0]
            or self.vids[35] != ball.dofadr[0]
            or m.nu != arm.nu + 2
            or not np.array_equal(
                m.jnt_qposadr[m.actuator_trnid[: arm.nu, 0]],
                self.qids[arm.jnt_qposadr[arm.actuator_trnid[:, 0]]],
            )
        ):
            raise ValueError("Unexpected joint layout after adding finger servos")
        self.angle = np.empty((n, 2))
        self.torque = np.empty_like(self.angle)
        return m

    def capture(self, d, i):
        self.angle[i] = d.qpos[self.q]
        self.torque[i] = d.actuator_force[-2:]


def commands(weights, distance):
    """A distance-conditioned target in radians for each independent hinge."""
    if (
        weights.shape != (2, 14)
        or not np.isfinite(weights).all()
        or not 2 <= distance <= 3.2
    ):
        raise ValueError("Expected two rows of pulse weights and a valid distance")
    centers = np.array([35, 80, 125, 165, 200, 235, 253])
    widths = np.array([34, 44, 43, 38, 34, 25, 17])
    phase = (np.arange(court.STEPS)[:, None] - centers) / widths
    basis = np.where(abs(phase) < 1, np.cos(np.pi * phase * 0.5) ** 2, 0.0)
    coeff = weights[0] + weights[1] * ((distance - 2.6) / 0.6)
    wave = basis @ coeff.reshape(7, 2) * 0.001
    if abs(wave).max() > 0.02:
        raise ValueError("Finger targets exceed the experimental range")
    return wave


def simulate(actor, trial, f, weights, *, net=True, finger_offset=None):
    targets = commands(weights, trial["spot"]["distance"])
    if finger_offset is not None:
        if finger_offset.shape != targets.shape or not np.isfinite(finger_offset).all():
            raise ValueError("Invalid finger correction")
        targets += finger_offset
        if abs(targets).max() > 0.02:
            raise ValueError("Adjusted targets exceed the experimental range")
    hand = Fingers(actor, targets)
    result, trace = court.shoot(
        actor, trial, f, court="arena" if net else "original", record=True, fingers=hand
    )
    result.update(
        slip=measured(trace, trial["delay"], f),
        pad_ms=float((trace.pad_n[:, 1] >= 1).sum() * 2 / f),
        finger_peak_nm=abs(hand.torque).max(axis=0).tolist(),
        finger_angle_deg=np.rad2deg(abs(hand.angle).max(axis=0)).tolist(),
        finger_saturated_ms=float(
            (abs(hand.torque) >= 2 - 1e-9).any(axis=1).sum() * 2 / f
        ),
    )
    return result, trace, hand
