"""Compare verified rigid-hand shots using the same visible palm cut.

The 105 mm cut through the wrist yaw link separates the proximal hand
from the long distal fingers. It is a geometric proxy, not a sensor.
Distances are signed three-dimensional triangle-to-sphere clearances.
"""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import Surface

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import (
    HOUSING,
    PALM,
    PATCHES,
    REGIONS,
    contact_name,
    region,
)
from embodiedforge.basketball.hands import HandTrace
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES, build_scene
from embodiedforge.runtime.artifacts import write_json

CUT = 0.105
THRESHOLD = 0.1


class CollisionClearance:
    """Closest signed ball gap per rigid part, in the deployment model."""

    def __init__(self, model, side):
        groups = {
            **{
                digit: [part for part in PATCHES if region(part) == i]
                for i, digit in enumerate(REGIONS[:-1])
            },
            "palm": PALM,
            "housing": HOUSING,
        }
        self.model = model
        self.ball = model.geom("ball").id
        self.parts = {
            f"{key}_collider_mm": tuple(
                model.geom(contact_name(side, part)).id for part in names
            )
            for key, names in groups.items()
        }

    def __call__(self, data):
        return {
            key: 1000
            * min(
                mj.mj_geomDistance(self.model, data, self.ball, g, 10.0, None)
                for g in pieces
            )
            for key, pieces in self.parts.items()
        }


class PalmProbe:
    """Nearest visible palm point and separate distances to physical parts.

    The visual model keeps its original hand meshes. Probe the collision
    primitives on the deployed model at those same incoming link poses.
    """

    channels = (
        "palm_gap_mm",
        "palm_collider_mm",
        "housing_collider_mm",
        "little_collider_mm",
        "thumb_collider_mm",
        "x",
        "y",
        "z",
    )

    def __init__(self, view, model):
        self.palms = [Surface(view, side, wrist_x_max=CUT) for side in SIDES]
        self.clearance = [CollisionClearance(model, side) for side in SIDES]
        self.model = model
        self.data = mj.MjData(model)
        self.bodies = []
        self.mesh_axes, self.mesh_offsets = [], []
        for side, palm in zip(SIDES, self.palms, strict=True):
            name = side + "_wrist_yaw_link"
            if view.body(name).id != palm.body:
                raise ValueError("Palm mesh has an unexpected parent")
            self.bodies.append(model.body(name).id)
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation, view.geom_quat[palm.geom])
            self.mesh_axes.append(rotation.reshape(3, 3))
            self.mesh_offsets.append(view.geom_pos[palm.geom].copy())

    def sample(self, states, whole_gap):
        steps = len(states)
        mesh_points = np.empty((steps, 2, 3))
        frames = np.empty((steps, 2, 3, 3))
        origins = np.empty((steps, 2, 3))
        values = np.empty((steps, 2, len(self.channels)))
        centers = states[:, 36:39]
        for k, state in enumerate(states):
            self.data.qpos[:] = state[: self.model.nq]
            mj.mj_fwdPosition(self.model, self.data)
            for j, clearance in enumerate(self.clearance):
                gaps = clearance(self.data)
                values[k, j, 1:5] = [gaps[key] for key in self.channels[1:5]]
                body = self.bodies[j]
                rot = self.data.xmat[body].reshape(3, 3)
                frames[k, j] = rot @ self.mesh_axes[j]
                origins[k, j] = self.data.xpos[body] + rot @ self.mesh_offsets[j]
                mesh_points[k, j] = (centers[k] - origins[k, j]) @ frames[k, j]
        for j, palm in enumerate(self.palms):
            distance, local = palm.distance(mesh_points[:, j], return_closest=True)
            values[:, j, 0] = 1000 * (distance - BALL_RADIUS)
            values[:, j, 5:] = origins[:, j] + np.einsum(
                "tij,tj->ti", frames[:, j], local
            )
        if not np.isfinite(values).all() or np.any(values[:, :, 0] + 1e-6 < whole_gap):
            raise ArithmeticError("Invalid visible palm distance")
        np.testing.assert_allclose(
            1000
            * (
                np.linalg.norm(values[:, :, 5:] - centers[:, None], axis=-1)
                - BALL_RADIUS
            ),
            values[:, :, 0],
            atol=1e-7,
            rtol=0,
        )
        return values


def sample(path, index, source=None):
    record = load_recording(path)
    form = record.run["form"]
    model = build_scene(
        source,
        form=form,
        inscribed=record.inscribed,
        free_start=record.free_start,
        relaxed=record.relaxed,
        smooth=record.smooth,
        cradle=record.cradle,
        middle_capsule=record.middle_capsule,
        distal_capsules=record.distal_capsules,
    )
    view = visual_model(
        source,
        80,
        60,
        form=form,
        inscribed=record.inscribed,
        middle_capsule=record.middle_capsule,
        distal_capsules=record.distal_capsules,
    )
    data, shown = mj.MjData(model), mj.MjData(view)
    ball = model.geom("ball").id
    count = round(record.shots[index]["release_s"] / DT) + 14
    hands = [Surface(view, side) for side in SIDES]
    points = np.empty((count, 2, 3))
    trace = HandTrace(model, count)
    clearance = (
        [CollisionClearance(model, side) for side in SIDES]
        if trace.by_patch is not None
        else []
    )
    gaps = []
    for tick in range(count):
        state = record.states[index, tick]
        data.qpos[:] = shown.qpos[:] = state[: model.nq]
        data.qvel[:] = state[model.nq :]
        data.ctrl[:] = record.commands[index, tick]
        mj.mj_forward(model, data)
        mj.mj_fwdPosition(view, shown)
        if clearance:
            gaps.append([get(data) for get in clearance])
        for j, hand in enumerate(hands):
            points[tick, j] = hand.local(shown, data.geom_xpos[ball])
        for contact in data.contact:
            a, b = contact.geom
            addr = contact.efc_address
            if addr < 0 or ball not in (a, b):
                continue
            pad = a if b == ball else b
            if pad in trace.pads:
                trace.record(data, tick, pad, data.efc_force[addr])
    if trace.by_region is None:
        # The legacy model had only one pad, below the middle fingertip.
        loads = np.zeros((count, 2, len(REGIONS)))
        loads[:, :, REGIONS.index("middle")] = trace.load
    else:
        loads = trace.by_region
        np.testing.assert_allclose(
            loads, record.hand_region_loads_n[index, :count], rtol=1e-5, atol=1e-5
        )
    summary = {
        "form": form,
        "recording_sha256": record.run["recordings"]["policy"]["sha256"],
    }
    rows = []
    for j, side in enumerate(SIDES):
        palm = Surface(view, side, wrist_x_max=CUT)
        gap = 1000 * (palm.distance(points[:, j]) - BALL_RADIUS)
        whole = 1000 * (hands[j].distance(points[:, j]) - BALL_RADIUS)
        digits = (loads[:, j, :-1] >= THRESHOLD).sum(1)
        last = int(np.flatnonzero(trace.load[:, j])[-1]) + 1
        if last != round(record.shots[index]["hands"][side]["last_load_s"] / DT):
            raise ValueError("Reconstructed hand release does not match recording")
        summary[side] = {
            "initial_palm_gap_mm": float(gap[0]),
            "initial_nearest_gap_mm": float(whole[0]),
            "initial_normal_n": dict(zip(REGIONS, loads[0, j].tolist(), strict=True)),
            "initial_loaded_digits": int(digits[0]),
            "two_or_more_ms": round((digits >= 2).sum() * DT * 1000),
            "off_ms": round(last * DT * 1000),
        }
        for k in range(count):
            rows.append(
                {
                    "form": form,
                    "hand": side,
                    "time_ms": round(k * DT * 1000),
                    "palm_gap_mm": gap[k],
                    "nearest_gap_mm": whole[k],
                    "normal_n": trace.load[k, j],
                    **(gaps[k][j] if clearance else {}),
                    "loaded_digits": digits[k],
                    **{
                        f"{name}_n": f
                        for name, f in zip(REGIONS, loads[k, j], strict=True)
                    },
                }
            )
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--spot", default="R-Elbow", choices=[s.name for s in SPOTS])
    parser.add_argument("--g1", type=Path)
    args = parser.parse_args()
    index = [s.name for s in SPOTS].index(args.spot)
    info = {"spot": args.spot, "palm_cut_m": CUT, "digit_threshold_n": THRESHOLD}
    table = []
    for key in ("previous", "current"):
        info[key], rows = sample(getattr(args, key), index, args.g1)
        table.extend({"version": key, **row} for row in rows)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "contact.csv").open(
        "x", newline="", encoding="utf-8"
    ) as stream:
        names = list(dict.fromkeys(k for row in table for k in row))
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(table)
    write_json(args.output / "comparison.json", info)
    print(info)


if __name__ == "__main__":
    main()
