"""Optional passive palm insert. The simulated slider has no command channel."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import g1_cup_feedback as cup
import numpy as np


@dataclass(frozen=True)
class Insert:
    """Pad parameters in ms, N/m, g, N s/m, mm, dimensionless impedance and g."""

    tau: float
    stiffness: float
    mass: float
    damping: float
    extension: float
    impedance: float
    armature: float

    def __post_init__(self):
        if not (
            2 <= self.tau <= 20
            and 500 <= self.stiffness <= 3000
            and 1 <= self.mass <= 10
            and 0 < self.damping <= 12
            and -1 <= self.extension <= 1
            and 0.1 <= self.impedance <= 0.95
            and 0 <= self.armature <= 60
        ):
            raise ValueError("Invalid simulation insert parameters")


def variants():
    """Coarse response screen followed by a narrower mass and stiffness sweep."""
    for tau, imp, arm, mass in (
        (3, 0.9, 0, 5),
        (4, 0.8, 4, 5),
        (6, 0.8, 10, 4),
        (8, 0.8, 20, 4),
        (10, 0.8, 35, 4),
        (13, 0.8, 55, 4),
        (8, 0.5, 35, 4),
    ):
        for k, c in ((1000, 3), (1500, 4), (2000, 6)):
            for depth in (0, 0.25):
                yield Insert(tau, k, mass, c, depth, imp, arm)
    for k in (1000, 1200, 1400):
        for mass, c in ((2, 2), (3, 4), (5, 5)):
            for depth in (-0.1, 0.1, 0.25):
                yield Insert(3, k, mass, c, depth, 0.9, 0)


class PassiveFingers(cup.CupFingers):
    """One compliant, inward-positive slide under the shooting-hand capsule."""

    passive = ("compression",)

    def __init__(self, actor, targets, *, insert):
        super().__init__(actor, targets)
        self.insert = insert

    def attach_pad(self, root):
        geom = super().attach_pad(root)
        spec = self.insert
        inward = -1 if self.side == "right" else 1
        ends = np.fromstring(geom.get("fromto"), sep=" ").reshape(2, 3)
        ends[:, 1] -= inward * 0.001 * spec.extension
        geom.set("fromto", " ".join(map(str, ends.ravel())))
        geom.set("solref", f"{spec.tau * 0.001} 1")
        geom.set("solimp", f".0002 {spec.impedance} .001 .3 2")
        geom.set("mass", str(spec.mass * 0.001))
        wrist = root.find(f".//geom[@name='{self.side}_palm_pad']/..")
        wrist.remove(geom)
        carriage = ET.SubElement(wrist, "body", name="plunger")
        ET.SubElement(
            carriage,
            "joint",
            type="slide",
            axis=f"0 {inward} 0",
            name=self.passive[0],
            range="-.0003 .0035",
            stiffness=str(spec.stiffness),
            damping=str(spec.damping),
            armature=str(spec.armature * 0.001),
            solreflimit=".003 1",
        )
        carriage.append(geom)
        return geom

    def build(self, arm, cfg, scene, n):
        model = super().build(arm, cfg, scene, n)
        self.slider = model.joint(self.passive[0]).qposadr[0]
        self.travel = np.zeros(n + 1)
        return model

    def capture(self, d, i):
        super().capture(d, i)
        # Before substep i the pose, contact loads and slider share index i.
        self.travel[i + 1] = d.qpos[self.slider]
