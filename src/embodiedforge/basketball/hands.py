"""Measure how the two rigid hands load and release a free ball in MuJoCo."""

import mujoco as mj
import numpy as np

from .court import NQ
from .hand_geometry import HOUSING, PATCHES, REGIONS, TIPS, contact_name, region
from .scene import DT, MULTI_FINGER, PADS, SIDES, shot_form


def wrist_turn(model, states, release_s):
    """Resolve the first 250 ms of the shooting hand on the native time grid.

    This measures rotation of the wrist-to-pad line in world coordinates.
    It includes shoulder and elbow motion and has no finger joint model.
    """
    start = round(release_s / DT)
    count = round(0.250 / DT) + 1
    if start < 0 or start + count > len(states):
        raise ValueError("Wrist timing requires 250 ms after release")
    data = mj.MjData(model)
    pad = model.geom(PADS[1]).id
    link = model.geom_bodyid[pad]
    vector = model.geom_pos[pad]
    height = np.empty(count)
    for i in range(count):
        data.qpos[:NQ] = states[start + i, :NQ]
        mj.mj_kinematics(model, data)
        height[i] = data.xmat[link, 6:9] @ vector
    angle = np.degrees(np.arcsin(np.clip(height / np.linalg.norm(vector), -1, 1)))
    below = np.flatnonzero(height < 0)
    downward = -np.diff(angle) / DT
    return {
        "below_wrist_ms": round(int(below[0]) * DT * 1000) if len(below) else None,
        "peak_downward_deg_s": float(max(0, downward.max())),
        "peak_end_ms": round((int(downward.argmax()) + 1) * DT * 1000)
        if downward.max() > 0
        else None,
    }


def follow_metrics(model, states, release_s):
    """Measure the actual pose during wrist flexion and the subsequent hold.

    Sample the scorer's trajectory relative to release so that an actuator
    queue does not offset the comparison. Elevation is the angle of the
    wrist-to-pad vector above horizontal, independent of the shooter's yaw.
    """
    data = mj.MjData(model)
    pads = [model.geom(name).id for name in PADS]
    links = model.geom_bodyid[pads]
    samples = {}
    for ms in (80, 120, 250, 550):
        tick = round((release_s + ms * 0.001) / DT)
        if tick < 0 or tick >= len(states):
            raise ValueError("Follow-through samples require the recorded arm return")
        data.qpos[:NQ] = states[tick, :NQ]
        mj.mj_kinematics(model, data)
        rotation = data.xmat[links].reshape(2, 3, 3)
        direction = np.einsum("nij,nj->ni", rotation, model.geom_pos[pads])
        height = data.xpos[links, 2]
        elevation = np.degrees(
            np.arctan2(direction[:, 2], np.linalg.norm(direction[:, :2], axis=1))
        )
        samples[str(ms)] = {
            side: {
                "wrist_height_m": float(height[i]),
                "pad_height_m": float(height[i] + direction[i, 2]),
                "pad_elevation_deg": float(elevation[i]),
            }
            for i, side in enumerate(SIDES)
        }
    return samples


class HandTrace:
    """Record the contact frame *before* each corresponding velocity update.

    MuJoCo's Euler step leaves world transforms at the force evaluation pose.
    The positive normal points from the pad centre towards the sphere centre.
    Grip alignment is its cosine with the local palmar axis. The net impulse
    below is the integral of normal load, not the full tangential wrench.
    """

    def __init__(self, model, steps):
        self.pads = {model.geom(name).id: i for i, name in enumerate(PADS)}
        self._links = model.geom_bodyid[list(self.pads)]
        self._ball = model.geom("ball").id
        self.parts = {}
        self.guards = {}
        self.guard_load = np.zeros((steps, 2))
        self.by_patch = None
        self.by_region = None
        if shot_form(model) in MULTI_FINGER:
            self.by_region = np.zeros((steps, 2, len(REGIONS)))
            self.by_patch = np.zeros((steps, 2, len(PATCHES)))
            for i, side in enumerate(SIDES):
                for part in HOUSING:
                    self.guards[model.geom(contact_name(side, part)).id] = i
                for j, part in enumerate(PATCHES):
                    geom = model.geom(contact_name(side, part)).id
                    self.pads[geom] = i
                    self.parts[geom] = (j, region(part))
            self._half = model.geom_size[:, 1]
        self.load = np.zeros((steps, 2))
        self.alignment = np.zeros_like(self.load)
        self.finger_up = np.zeros_like(self.load)

    def record(self, data, step, pad, force):
        if force <= 1e-6:
            return
        i = self.pads[pad]
        line = data.geom_xpos[self._ball] - data.geom_xpos[pad]
        frame = data.xmat[self._links[i]].reshape(3, 3)
        if self.by_region is not None:
            patch, group = self.parts[pad]
            self.by_patch[step, i, patch] += force
            self.by_region[step, i, group] += force
            half = self._half[pad]
            if half:
                axis = data.geom_xmat[pad].reshape(3, 3)[:, 2]
                line -= np.clip(line @ axis, -half, half) * axis
        cosine = (2 * i - 1) * (line @ frame[:, 1]) / np.linalg.norm(line)
        if self.load[step, i]:
            cosine = min(cosine, self.alignment[step, i])
        self.load[step, i] += force
        self.alignment[step, i] = cosine
        self.finger_up[step, i] = frame[2, 0]

    def metrics(self, states):
        out = {}
        end = []
        for i, side in enumerate(SIDES):
            force = self.load[:, i]
            active = np.flatnonzero(force)
            end.append(int(active[-1]) + 1 if active.size else None)
            alignment = self.alignment[active, i]
            # Flexion of the finger axis away from forearm +X. Axial roll
            # rotates the palm but does not bend the wrist.
            pitch, yaw = states[:, 27 + 7 * i : 29 + 7 * i].T
            bend = np.arccos(np.clip(np.cos(pitch) * np.cos(yaw), -1, 1))
            out[side] = {
                "first_load_s": float(active[0] * DT) if active.size else None,
                "last_load_s": end[i] * DT if end[i] is not None else None,
                "normal_impulse_ns": float(force.sum() * DT),
                "peak_n": float(force.max()),
                "min_palm_cos": float(alignment.min()) if active.size else None,
                "min_finger_up": float(self.finger_up[active, i].min())
                if active.size
                else None,
                "backside_steps": int((alignment < 0).sum()),
                "contact_breaks": int((np.diff(active) > 1).sum()),
                "max_wrist_bend_deg": float(np.rad2deg(bend.max())),
            }
            if self.by_region is not None:
                regional = self.by_region[:, i]
                fingers = (regional[:, : len(TIPS)] >= 0.1).sum(axis=1)
                out[side].update(
                    guard_contact_steps=int(
                        np.count_nonzero(self.guard_load[:, i] > 1e-6)
                    ),
                    guard_peak_n=float(self.guard_load[:, i].max()),
                    region_impulse_ns={
                        region: float(impulse)
                        for region, impulse in zip(
                            REGIONS, regional.sum(axis=0) * DT, strict=True
                        )
                    },
                    multi_finger_steps=int((fingers >= 2).sum()),
                    three_finger_steps=int((fingers >= 3).sum()),
                )
        out["guide_lead_ms"] = None if None in end else (end[1] - end[0]) * DT * 1000
        return out
