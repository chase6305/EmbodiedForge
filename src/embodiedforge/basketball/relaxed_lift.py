"""Free-ball pickup with a fitted shoulder, wrist and waist trajectory.

The correction is relative to the free-start profile and stops before the
first target-conditioned command. The collision volumes, contact masks,
friction and ball properties are shared with the original free start.
"""

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files

import mujoco as mj
import numpy as np

from . import grip_history, pickup
from .hand_geometry import PATCHES, contact_name

MARKER = "relaxed_lift"
UPPER = slice(12, 29)
# A simulated contact profile for the rigid rubber surfaces. The housing
# keeps its own material. Both bodies still contribute to contact mixing.
MATERIAL = {"solmix": "20", "solref": ".00735 .855", "solimp": ".24 .76 .00076"}

# A gentler release at the rubber boundary. In combination with the ball,
# impedance rises from ~0.0012 to ~0.769 over the first millimetre.
# This is a simulation fit, not a measured rubber force law. Use the
# same material at every contact, including pickup and unloading.
SMOOTH_MATERIAL = {
    "solmix": "100",
    "solref": "0.007375 0.86",
    "solimp": "0.0002 0.767 0.00096 0.165 2",
}
# Version 3 changes only the upper-body commands. The contact geometry,
# progressive rubber and initial pose must match the version 2 court.
_PROFILES = {1: MATERIAL, 2: SMOOTH_MATERIAL, 3: SMOOTH_MATERIAL}


@dataclass(frozen=True)
class RubberDynamics:
    """Relative changes to the progressive pad response in a fresh trial.

    The two bodies still use MuJoCo's contact mixing throughout the shot.
    These coefficients apply to the rubber only and stay out of the policy.
    """

    time_scale: float = 1.0
    damping_scale: float = 1.0
    impedance_scale: float = 1.0
    width_scale: float = 1.0

    def apply(self, model):
        if not smooth(model):
            raise ValueError("Rubber variation requires the progressive G1 court")
        scale = np.array(
            [
                self.time_scale,
                self.damping_scale,
                self.impedance_scale,
                self.width_scale,
            ]
        )
        if not np.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("Expected positive finite rubber response scales")
        patches = [
            model.geom(contact_name(side, part)).id
            for side in ("left", "right")
            for part in PATCHES
        ]
        ref = model.geom_solref[patches] * scale[:2]
        imp = model.geom_solimp[patches].copy()
        imp[:, 1:3] *= scale[2:]
        if (
            np.any(ref[:, 0] < 2 * model.opt.timestep)
            or np.any(imp[:, 1] <= imp[:, 0])
            or np.any(imp[:, 1] > 0.9999)
        ):
            raise ValueError("Rubber scales exceed the modeled solver range")
        model.geom_solref[patches] = ref
        model.geom_solimp[patches] = imp


def attach(root, *, smooth=False, cradle=False):
    custom = root.find("custom")
    if (
        custom is None
        or custom.find(f"numeric[@name='{pickup.MARKER}']") is None
        or custom.find(f"numeric[@name='{MARKER}']") is not None
    ):
        raise ValueError("A relaxed lift needs an unmodified free-start court")
    version = 3 if cradle else 2 if smooth else 1
    ET.SubElement(custom, "numeric", name=MARKER, data=str(version))
    world = root.find("worldbody")
    for side in ("left", "right"):
        for part in PATCHES:
            name = contact_name(side, part)
            geom = world.find(f".//geom[@name='{name}']")
            if geom is None:
                raise ValueError(f"Missing rubber surface {name}")
            geom.attrib.update(_PROFILES[version])


def _version(model):
    ident = mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, MARKER)
    if ident < 0:
        return 0
    if (
        model.numeric_size[ident] != 1
        or model.numeric_data[model.numeric_adr[ident]] not in _PROFILES
        or pickup.program(model) is None
    ):
        raise ValueError("Invalid adaptive relaxed-lift profile")
    return int(model.numeric_data[model.numeric_adr[ident]])


def enabled(model):
    return _version(model) != 0


def smooth(model):
    return _version(model) in (2, 3)


def cradle(model):
    return _version(model) == 3


@lru_cache(maxsize=1)
def _load():
    payload = files(__package__).joinpath("relaxed_lift.json").read_bytes()
    data = json.loads(payload)
    pose = np.asarray(data["arm_delta_urad"])
    targets = np.asarray(data["upper_delta_urad"])
    if (
        pose.shape != (14,)
        or targets.shape != (grip_history.START, 17)
        or pose.dtype.kind != "i"
        or targets.dtype.kind != "i"
    ):
        raise ValueError("Invalid relaxed-lift motion")
    return sha256(payload).hexdigest(), pose * 1e-6, targets * 1e-6


@lru_cache(maxsize=1)
def _cradle():
    payload = files(__package__).joinpath("cradle_lift.json").read_bytes()
    data = json.loads(payload)
    delta = np.asarray(data["upper_delta_urad"])
    if (
        data["base_sha256"] != _load()[0]
        or delta.shape != (grip_history.START, 17)
        or delta.dtype.kind != "i"
        or delta[0].any()
        or delta[-1].any()
    ):
        raise ValueError("Invalid three-finger lift motion")
    return sha256(payload).hexdigest(), delta * 1e-6


def contract(model):
    version = _version(model)
    if not version:
        return {}
    return {
        "relaxed_lift": {
            "sha256": _load()[0],
            **({"cradle_sha256": _cradle()[0]} if version == 3 else {}),
            "ticks": grip_history.START,
            "rubber": dict(_PROFILES[version]),
        }
    }


def apply(model, qpos, controls):
    version = _version(model)
    if not version:
        return
    _, delta, targets = _load()
    qpos[22:36] += delta
    upper = controls[: grip_history.START, UPPER]
    upper += targets
    if version == 3:
        upper += _cradle()[1]
    limits = model.jnt_range[model.actuator_trnid[UPPER, 0]]
    angles = np.vstack((qpos[19:36], upper))
    if np.any((angles < limits[:, 0]) | (angles > limits[:, 1])):
        raise ValueError("Relaxed lift exceeds the upper-body joint limits")
