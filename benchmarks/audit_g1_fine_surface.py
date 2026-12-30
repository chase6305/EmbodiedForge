"""Check loaded fingertips against the visible mesh on the native clock.

For each standard pose retain the contact-normal gap at each loaded
distal patch of all five digits. Measure the thumb and palm separately
against the unfilled, clipped hand triangles in the wrist frame.
"""

import argparse
from pathlib import Path

import audit_g1_substeps as audit
import mujoco as mj
import numpy as np
from audit_g1_grasp_clearance import Region
from audit_g1_patches import radial_gap
from compare_g1_substeps import read
from evaluate_g1_fine_contact import select

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import HandFit, hand_fit, validate_hand
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


class Surfaces:
    def __init__(self, model, g1):
        if hand_fit(model) != HandFit.RUBBER:
            raise ValueError("Expected the calibrated rubber surfaces")
        m = visual_model(g1, 80, 60, form="adaptive", distal_capsules=HandFit.RUBBER)
        if m.nq != model.nq or m.nv != model.nv:
            raise ValueError("Different visual and solver state sizes")
        self.m = m
        self.d = mj.MjData(m)
        self.sphere = m.geom("ball").id
        self.tips = {}
        self.proximal = {}
        for i, side in enumerate(audit.SIDES):
            validate_hand(m, side)
            validate_hand(model, side)
            for part in ("palm", "thumb"):
                self.proximal[i, part] = Region(m, side, part)
            for j, part in enumerate(audit.TIPS):
                self.tips[i, j] = m.geom(audit.contact_name(side, part)).id

    def measure(self, trace, factor, *, radius=audit.BALL_RADIUS, distances_mm=None):
        """Use the trial radius in mesh, sphere-to-capsule and proximal gaps."""
        if not np.isfinite(radius) or radius <= 0.0 or factor not in audit.FACTORS:
            raise ValueError("Expected a positive ball radius and native clock")
        m, d = self.m, self.d
        # The reference sphere and all distal shapes are rigid. Changing the
        # sphere radius simply translates each signed surface distance.
        radius_change_mm = 1000.0 * (m.geom_size[self.sphere, 0] - radius)
        values = []
        centers = np.empty((trace.release, 2, 3))
        for step in range(trace.release):
            d.qpos[:] = trace.states[step, : m.nq]
            mj.mj_fwdPosition(m, d)
            ball = d.geom_xpos[self.sphere]
            for i in range(2):
                surface = self.proximal[i, "palm"].surface
                wrist = surface.body
                centers[step, i] = (ball - d.xpos[wrist]) @ d.xmat[wrist].reshape(3, 3)
                for j in range(len(audit.TIPS)):
                    force = trace.distal_n[step, i, j]
                    if force <= audit.EPS_N:
                        continue
                    tip = self.tips[i, j]
                    gap = radial_gap(m, d, surface.geom, tip, ball, ball_radius=radius)
                    collider = 1000 * mj.mj_geomDistance(
                        m, d, self.sphere, tip, 10, None
                    )
                    values.append(
                        (
                            2 * step / factor,
                            i,
                            j,
                            force,
                            gap,
                            collider + radius_change_mm,
                        )
                    )
        samples = np.array(values, dtype=np.float64)
        if (
            len(samples) != np.sum(trace.distal_n > audit.EPS_N)
            or not len(samples)
            or not np.isfinite(samples).all()
        ):
            raise ArithmeticError("Missing native fingertip samples")
        closest = {}
        for (i, name), region in self.proximal.items():
            distances, _ = region.nearest(centers[:, i])
            label = audit.SIDES[i] + "_" + name
            gaps = (distances - radius) * 1000.0
            if not np.isfinite(gaps).all():
                raise ArithmeticError("Invalid palm or thumb distance")
            closest[label] = float(gaps.min())
            if distances_mm is not None:
                distances_mm[label] = gaps
        return samples, closest


def run(finger, output, factor, g1=None):
    actor = Deployment(select(finger, factor))
    asset = Surfaces(actor.model(), g1)
    folder = finger / "finer/audit/nominal" / ("primary" if factor == 1 else "fine")
    rows, _ = read(folder, actor, "nominal")
    records = []
    series = {}
    for row in rows:
        result, trace = audit.shoot(
            actor, row["trial"], factor, record=True, check=factor == 1
        )
        if result != row["factors"][str(factor)]:
            raise ValueError("Different on-court trajectory")
        samples, closest = asset.measure(trace, factor)
        name = row["trial"]["spot"]["name"]
        series[name] = samples
        records.append(dict(spot=name, closest_mm=closest, loaded=len(samples)))
    values = np.vstack(list(series.values()))
    summary = dict(
        shots=len(rows),
        loaded=len(values),
        positive_visible=int((values[:, 4] > 0).sum()),
        positive_collider=int((values[:, 5] > 0).sum()),
        minimum_visible_mm=float(values[:, 4].min()),
        maximum_visible_mm=float(values[:, 4].max()),
        closest_mm={
            k: min(x["closest_mm"][k] for x in records)
            for k in records[0]["closest_mm"]
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output / "tips.npz", **series)
    write_json(
        output / "run.json",
        dict(
            kind="g1-fine-surface",
            factor=factor,
            frozen=file_sha256(finger / "finer/frozen.json"),
            source=file_sha256(folder / "run.json"),
            columns=[
                "time_ms",
                "side",
                "part",
                "normal_force_n",
                "visible_mm",
                "collider_mm",
            ],
            sides=list(audit.SIDES),
            parts=list(audit.TIPS),
            sha256=file_sha256(output / "tips.npz"),
            summary=summary,
            records=records,
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--factor", required=True, type=int, choices=audit.FACTORS)
    parser.add_argument("--g1", type=Path)
    print(run(**vars(parser.parse_args())))
