"""Reconstruct fingertip paths during the actual pressure-controlled release.

The range and pad perturbations are applied to a separate, rigid court.
The controller sees encoder history. These measurements are used only for
post-hoc comparison across accepted snapshots and the deployed controller.
"""

import numpy as np

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import (
    PUSH,
    THRESHOLD_N,
    guide_handoff,
    longest_ms,
)
from embodiedforge.basketball.motion import CUP_END
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import DT, ArmDynamics
from embodiedforge.basketball.tip_motion import velocities

TIPS = ("index", "middle", "ring", "little")
WINDOW = slice(PUSH[0] - grip.START, PUSH[1] - grip.START)
STEPS = CUP_END - grip.START
FRAME_MS = round(1000 * DT)


def rigid_model(actor, trial):
    """Rebuild the world with the trial's exact ball, pads and drive settings."""
    model = actor.model(**{k: trial[k] for k in ("mass", "friction", "radius")})
    RubberDynamics(**trial["rubber"]).apply(model)
    ArmDynamics(**trial["dynamics"]).apply(model)
    return model


def paths(force, velocity):
    """Return two cumulative loaded distances in mm on the command timeline."""
    if (
        force.shape != (STEPS, 2)
        or velocity.shape != (*force.shape, 3)
        or not np.isfinite(velocity).all()
        or not np.isfinite(force).all()
        or np.min(force) < 0
    ):
        raise ValueError("Expected both tips throughout the delayed release")
    active = np.zeros_like(force, dtype=bool)
    active[WINDOW] = force[WINDOW] > THRESHOLD_N
    speed = 1000 * np.linalg.norm(velocity, axis=2)
    return np.cumsum(speed * DT * active, axis=0)


def measure(model, shot, delay):
    """Check pre-step patch forces and both contact-point Jacobians."""
    if shot.hand_patch_loads_n is None or shot.hand_region_loads_n is None:
        raise ValueError("Missing pressure replay forces")
    start = grip.START + delay
    normal, speed, ratio, error = velocities(
        model,
        shot.states[start:],
        shot.commands[start:],
        shot.hand_region_loads_n[start:],
        steps=STEPS,
        parts=TIPS,
        patches=shot.hand_patch_loads_n[start:],
    )
    force = normal[:, 1, :2]
    travel = paths(force, speed[:, 1, :2])
    active = force[WINDOW] > THRESHOLD_N
    both = longest_ms(active.all(1))
    summary = dict(
        handoff=guide_handoff(shot.hand_region_loads_n, delay),
        loaded_ms=(active.sum(0) * FRAME_MS).tolist(),
        pair_ms=round(float(both)),
        weakest_n=float(force[WINDOW].min()),
        path_mm=travel[-1].tolist(),
        total_mm=float(travel[-1].sum()),
        max_friction_ratio=float(np.max(ratio[WINDOW, 1, :2], where=active, initial=0)),
        velocity_error_m_s=float(error),
    )
    return summary, normal, travel


def aggregate(items):
    """Keep changes in load duration alongside reductions in sliding."""
    if not items:
        raise ValueError("Missing pressure-motion trials")
    length = np.array([r["total_mm"] for r in items])
    duration = np.array([r["pair_ms"] for r in items])
    solo = np.array([r["handoff"]["guide_little_only_ms"] for r in items])
    impulse = np.array([r["handoff"]["guide_little_impulse_mns"] for r in items])
    return dict(
        shots=len(items),
        full=int(np.count_nonzero(duration == (PUSH[1] - PUSH[0]) * FRAME_MS)),
        shortest_ms=int(duration.min()),
        weakest_n=min(r["weakest_n"] for r in items),
        mean_mm=float(length.mean()),
        worst_mm=float(length.max()),
        mean_solo_ms=float(solo.mean()),
        mean_impulse_mns=float(impulse.mean()),
        peak_little_n=max(r["handoff"]["peak_guide_little_n"] for r in items),
        recontacts=sum(r["handoff"]["guide_recontacts"] for r in items),
        velocity_error_m_s=max(r["velocity_error_m_s"] for r in items),
    )


def select(table):
    """Freeze the first, final and adverse examples on the same trial list."""
    if len(table) < 3 or not table[0] or len({len(row) for row in table}) != 1:
        raise ValueError("Expected matched pressure and ONNX measurements")
    old, final = table[0], table[-1]
    impulse = np.array([r["handoff"]["guide_little_impulse_mns"] for r in old])
    initial = np.array([r["total_mm"] for r in old])
    result = dict(
        peak=int(np.argmax([r["handoff"]["peak_guide_little_n"] for r in old])),
        typical=int(np.argmin(abs(impulse - np.median(impulse)))),
        travel=int(initial.argmax()),
        adverse=int(np.argmax([r["total_mm"] for r in final] - initial)),
        weakest=int(np.argmin([r["weakest_n"] for r in final])),
    )
    returns = [r["handoff"]["guide_recontacts"] for r in final]
    if max(returns):
        result["return"] = int(np.argmax(returns))
    return result


def validate(history, pairs, manifest, pairs_sha256):
    """Recompute selections and denominators before displaying any example."""
    motion = history["motion"]
    table = motion["table"]
    if (
        "traction_from" not in history
        or motion["pickup"] != "teacher-onnx"
        or motion["policy_sha256"] != manifest["policy_sha256"]
        or motion["pairs_sha256"] != pairs_sha256
        or len(table) != len(history["history"]) + 1
        or any(len(row) != len(pairs) for row in table)
        or history["trials"] != [pair["trial"] for pair in pairs]
        or motion["groups"] != [aggregate(row) for row in table]
        or motion["selection"] != select(table)
    ):
        raise ValueError("Invalid pressure-motion stages or selections")
    for shot, pair in zip(table[-1], pairs, strict=True):
        if shot["handoff"] != pair["handoff"]["current"]:
            raise ValueError("Motion table differs from the current handoff")
    return motion


def chapters(selection):
    """Include the intermediate fit and the most adverse final changes."""
    for case, index in selection.items():
        for stage in (1, 2) if case in ("peak", "travel") else (2,):
            yield dict(
                case=case,
                trial_id=index,
                stage=stage,
                side=int(case in ("travel", "adverse", "weakest")),
            )
