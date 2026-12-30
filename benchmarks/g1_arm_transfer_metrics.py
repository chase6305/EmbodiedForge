"""Measure the right index and middle pads while the G1 switches control.

Use pre-step poses and the contact forces on the two distal patches only.
Keep a real separation distinct from a contact carrying less than 0.1 N.
Offset this whole window by the motor lag, never by the resulting release.
"""

from functools import lru_cache

import mujoco as mj
import numpy as np
from audit_g1_distal_surfaces import compare_caps, nearest_rubber
from audit_g1_hands import Surface

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT, THRESHOLD_N, longest_ms
from embodiedforge.basketball.hand_geometry import PATCHES, HandFit, hand_fit
from embodiedforge.basketball.scene import DT, SIDES

FIRST = 201
STOP = 229
FOCUS = grip.START
RIGHT = SIDES.index("right")
TIPS = ("index", "middle")
SLOTS = [list(PATCHES).index(k) for k in TIPS]


def window():
    return dict(
        right_patches=list(TIPS),
        start_tick=FIRST,
        stop_exclusive=STOP,
        focus_tick=FOCUS,
        threshold_n=THRESHOLD_N,
        step_ms=1000 * DT,
    )


def check_prefix(before, after, delay):
    """Require the same pickup up to the first possible arm change."""
    if type(delay) is not int or not 0 <= delay <= 10:
        raise ValueError("Expected an integer actuator delay")
    start = LIFT.stop + 1 + delay
    end = grip.START + delay
    np.testing.assert_array_equal(before.commands[:start], after.commands[:start])
    np.testing.assert_array_equal(before.states[: start + 1], after.states[: start + 1])
    np.testing.assert_array_equal(
        before.hand_patch_loads_n[:start], after.hand_patch_loads_n[:start]
    )
    np.testing.assert_array_equal(before.commands[:end, :15], after.commands[:end, :15])


def measure(force, mesh, collider, step):
    if (
        any(
            v.shape != (STOP - FIRST, 2) or not np.isfinite(v).all()
            for v in (force, mesh, collider)
        )
        or np.any(force < 0)
        or step.shape != (14,)
        or not np.isfinite(step).all()
    ):
        raise ValueError("Expected both pads and the arm command at the handoff")
    pair = (force > THRESHOLD_N).all(1)
    index = force[:, 0] > THRESHOLD_N
    loaded = force > 1e-6
    i = FOCUS - FIRST
    gap = mesh[:, 0]
    return dict(
        pair_ticks=int(pair.sum()),
        pair_continuous=int(pair.all()),
        index_ticks=int(index.sum()),
        longest_index_unloaded_ms=float(longest_ms(~index)),
        min_index_n=float(force[:, 0].min()),
        min_middle_n=float(force[:, 1].min()),
        peak_tip_n=float(force.max()),
        focus_index_n=float(force[i, 0]),
        focus_middle_n=float(force[i, 1]),
        focus_index_gap_mm=float(gap[i]),
        peak_index_opening_mm=float(max(0.0, gap.max())),
        index_open_ticks=int((gap > 0).sum()),
        peak_index_collider_opening_mm=float(max(0.0, collider[:, 0].max())),
        loaded_tip_samples=int(loaded.sum()),
        loaded_positive_gaps=int((loaded & (mesh > 1e-5)).sum()),
        loaded_positive_collider_gaps=int((loaded & (collider > 1e-5)).sum()),
        peak_overlap_mm=float(max(0.0, -mesh.min())),
        arm_step_norm_rad=float(np.linalg.norm(step)),
        max_joint_step_rad=float(abs(step).max()),
    )


@lru_cache(maxsize=1)
def surfaces(model):
    if hand_fit(model) != HandFit.RUBBER:
        raise ValueError("Expected the calibrated rubber hand")
    return [Surface(model, "right", distal=k) for k in TIPS]


def transfer(surface, shot, delay, radius):
    """Query the same clipped triangles and capsules as the fingertip film."""
    model, data = surface.model, surface.data
    body = model.body("right_wrist_yaw_link").id
    times = slice(FIRST + delay, STOP + delay)
    centers = np.empty((STOP - FIRST, 3))
    for k, state in enumerate(shot.states[times]):
        data.qpos[:] = state[: model.nq]
        mj.mj_kinematics(model, data)
        centers[k] = (data.qpos[36:39] - data.xpos[body]) @ data.xmat[body].reshape(
            3, 3
        )
    mesh = []
    cap = []
    for hand, part in zip(surfaces(model), TIPS, strict=True):
        mesh.append(nearest_rubber(model, hand, centers, radius=radius)[0])
        cap.append(
            compare_caps(
                centers, "right", part, radius=radius, distal_capsules=HandFit.RUBBER
            )[1]
        )
    load = shot.hand_patch_loads_n[times, RIGHT][:, SLOTS]
    t = FOCUS + delay
    step = shot.commands[t, 15:] - shot.commands[t - 1, 15:]
    return measure(load, np.column_stack(mesh), np.column_stack(cap), step)
