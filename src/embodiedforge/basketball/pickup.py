"""Ready pose and short arm command for the free-start adaptive shot.

The optional trajectory is part of an approved standalone court. The model
still uses a free ball, zero initial velocities and the original actuators.
Only the starting pose and a short prefix of the arm targets change. No
state is adjusted after the first physics step.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .hand_geometry import inscribed

MARKER = "free_start"
ARM = slice(15, 29)

# Calibrated by benchmarks/fit_g1_free_start.py. Use micrometres and
# microradians so the motion survives an MJCF round trip exactly.
# fmt: off
HEIGHT_UM = 8000
POSE = (5891, 3467, 5800, 3927, -30, -929, 12648,
        -3531, -248, -3511, -8923, 4231, -271, -20251)
INTERVALS = ((10, 30), (0, 14), (14, 41))
AMPS = (
    (272, 272, 320, 394, -488, -479, 492, -266, 261, -315, -389, 484, -450, -484),
    (271, 272, 318, 392, -369, -483, 486, -265, 254, -313, -387, 479, -379, -478),
    (272, 272, 320, 394, -490, -473, 492, -266, 262, -315, -390, 484, -471, -484),
)
# fmt: on
PROFILE = (
    HEIGHT_UM,
    *POSE,
    *(v for span, row in zip(INTERVALS, AMPS, strict=True) for v in (*span, *row)),
)


def attach(root):
    """Add metadata only. The inertias and contact model stay unchanged."""
    custom = root.find("custom")
    if custom is None or custom.find(f"numeric[@name='{MARKER}']") is not None:
        raise ValueError("Expected a fitted court without a free-start program")
    ET.SubElement(custom, "numeric", name=MARKER, data=" ".join(map(str, PROFILE)))


def program(model):
    """Decode the same integer-valued trajectory in training and deployment."""
    ident = mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, MARKER)
    if ident < 0:
        return None
    values = model.numeric_data[
        model.numeric_adr[ident] : model.numeric_adr[ident] + model.numeric_size[ident]
    ]
    if (
        not inscribed(model)
        or mj.mj_name2id(model, mj.mjtObj.mjOBJ_NUMERIC, "adaptive") < 0
        or not np.array_equal(values, PROFILE)
    ):
        raise ValueError("Invalid adaptive free-start motion")
    entries = values.astype(int)
    pulses = entries[15:].reshape(-1, 16)
    return {
        "height_um": int(entries[0]),
        "arm_delta_urad": entries[1:15].tolist(),
        "fade_ticks": pulses[:, :2].tolist(),
        "pulse_urad": pulses[:, 2:].tolist(),
    }


def basis(length, intervals):
    """A plateau followed by a cosine return to the original target."""
    start, end = np.asarray(intervals).T
    if not ((0 <= start) & (start < end) & (end < length)).all():
        raise ValueError("Free-start pulses must finish during the hold")
    phase = (np.arange(length)[:, None] - start) / (end - start)
    return 0.5 + 0.5 * np.cos(np.clip(phase, 0, 1) * np.pi)


def apply(model, qpos, hold):
    data = program(model)
    if data is None:
        return
    qpos[38] += data["height_um"] * 1e-6
    qpos[22:36] += np.asarray(data["arm_delta_urad"]) * 1e-6
    hold[:, ARM] += (basis(len(hold), data["fade_ticks"]) @ data["pulse_urad"]) * 1e-6
    limits = model.jnt_range[16:30]
    angles = np.vstack((qpos[22:36], hold[:, ARM]))
    if np.any((angles < limits[:, 0]) | (angles > limits[:, 1])):
        raise ValueError("Free-start motion exceeds the arm joint limits")
