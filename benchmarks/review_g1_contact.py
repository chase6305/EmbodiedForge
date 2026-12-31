"""Compare two recorded, gravity-started G1 shots with full mesh distances.

Display each physical court's own hand shapes and verify both recorded
trajectories against their respective actuator commands. Mesh distances
are measured in the visual asset coordinate frame at every catch and push
tick including times when the ball exerts no force.
"""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np
from audit_g1_hands import LoadedMesh
from audit_g1_patches import radial_gap
from compare_g1_grip import CUT, PalmProbe
from evaluate_g1_drive_transfer import _check_lifts
from g1_finger_loads import LIFT, PAIR, SUPPORT, THRESHOLD_N
from review_g1_3d import _spot_indices, encode, publish, track

from embodiedforge.basketball.hand_geometry import (
    PATCHES,
    TIPS,
    contact_name,
    nearest_cap,
)
from embodiedforge.basketball.motion import CUP_END, SPOTS, STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import BALL_RADIUS, DT, SIDES, build_scene
from embodiedforge.basketball.tip_motion import velocities
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def _record(folder):
    record = load_recording(folder / "arena")
    if (
        record.run["court"] != "arena"
        or record.run["form"] != "adaptive"
        or record.run.get("encoders_sha256")
        or record.net is None
        or record.hand_region_loads_n is None
    ):
        raise ValueError(
            "Expected an adaptive arena recording with finger loads and net"
        )
    deploy = folder / "deploy"
    manifest = json.loads((deploy / "manifest.json").read_bytes())
    for filename, key in (
        ("policy.onnx", "policy_sha256"),
        ("court.xml", "court_sha256"),
    ):
        if not file_sha256(deploy / filename) == manifest[key] == record.run[key]:
            raise ValueError(f"Deployment and recording differ for {filename}")
    return record, manifest


class TipProbe:
    """Measure the original mesh and the deployed fingertips on the same ray.

    The replay uses the same rigid wrist frames as the visual asset, even
    if the deployed court uses smaller inscribed radii. A side-on finger
    may hide an unloaded probe. Its signed mesh distance is then unknown.
    """

    def __init__(self, mesh, model, loads):
        self.mesh = mesh
        self.loads = loads
        self.probes = []
        self.samples = np.full((len(loads), 2, len(TIPS), 3), np.nan)
        if tuple(PATCHES)[: len(TIPS)] != tuple(TIPS):
            raise ValueError("Unexpected tip order")
        for i, side in enumerate(SIDES):
            for j, part in enumerate(TIPS):
                name = contact_name(side, part)
                visual, collider = mesh.model.geom(name), model.geom(name)
                np.testing.assert_array_equal(visual.pos, collider.pos)
                np.testing.assert_array_equal(visual.quat, collider.quat)
                if visual.size[1] != collider.size[1]:
                    raise ValueError(f"Different fingertip axes for {name}")
                self.probes.append((i, j, visual.id, float(collider.size[0])))

    def __call__(self, tick):
        mesh = self.mesh
        ball = mesh.data.geom_xpos[mesh.ball]
        for i, j, patch, radius in self.probes:
            gap = radial_gap(
                mesh.model,
                mesh.data,
                mesh.meshes[i].geom,
                patch,
                ball,
                allow_occluded=self.loads[tick, i, j] <= 1e-6,
            )
            separation = np.linalg.norm(
                ball - nearest_cap(mesh.model, mesh.data, patch, ball)
            )
            self.samples[tick, i, j] = (
                gap if gap is not None else 0.0,
                1000 * (separation - radius - BALL_RADIUS),
                gap is not None,
            )

    def report(self):
        if not np.isfinite(self.samples).all():
            raise ArithmeticError("Incomplete tip measurements")
        result = {side: {} for side in SIDES}
        for i, j, _, radius in self.probes:
            gap, separation, valid = self.samples[:, i, j].T
            force = self.loads[:, i, j]
            ticks = np.flatnonzero(force > 1e-6)
            if not valid[ticks].all():
                raise ValueError("Ambiguous loaded tip")
            info = {
                "radius_mm": 1000 * radius,
                "occluded_samples": int((valid == 0).sum()),
                "loaded_samples": len(ticks),
                "positive_loaded_samples": int((gap[ticks] > 0).sum()),
                "peak_n": float(force.max()),
            }
            if len(ticks):
                k = int(ticks[gap[ticks].argmax()])
                info.update(
                    max_gap_tick=k,
                    max_loaded_mm=float(gap[k]),
                    min_loaded_mm=float(gap[ticks].min()),
                    max_collider_mm=float(separation[ticks].max()),
                    peak_tick=int(force.argmax()),
                    last_tick=int(ticks[-1]),
                )
            result[SIDES[i]][tuple(TIPS)[j]] = info
        return result


def _surfaces(mesh, model, record, item, indices):
    rows = []
    distances = []
    tips = []
    motion = []
    palms = []
    palm_probe = PalmProbe(mesh.model, model)
    # Use the verified per-patch loads that the browser will actually display.
    raw = gzip.decompress(base64.b64decode(item["loads"], validate=True))
    loads = np.frombuffer(raw, dtype="<f4").reshape(
        len(indices), STEPS, 2, len(PATCHES)
    )
    for row, i, patches in zip(item["shots"], indices, loads, strict=True):
        probe = TipProbe(mesh, model, patches[: CUP_END + 1, :, : len(TIPS)])
        gap = mesh.gaps(record.states[i, : CUP_END + 1], on_loaded_step=probe)
        tips.append(probe.samples)
        palm = palm_probe.sample(record.states[i, : CUP_END + 1], gap)
        palms.append(palm)
        forces = record.hand_region_loads_n[i]
        normal, v, ratio, error = velocities(
            model,
            record.states[i],
            record.commands[i],
            forces,
            steps=CUP_END + 1,
            parts=tuple(TIPS),
            patches=patches,
        )
        motion.append(np.concatenate((1000 * v, ratio[..., None]), axis=-1))
        tip_stats = probe.report()
        for hand, side in enumerate(SIDES):
            for j, name in enumerate(TIPS):
                speed = np.linalg.norm(v[:, hand, j], axis=1) * 1000
                active_tip = normal[:, hand, j] > THRESHOLD_N
                info = tip_stats[side][name]
                info["path_mm"] = float(speed[active_tip].sum() * DT)
                if active_tip.any():
                    k = int(np.where(active_tip, speed, -1).argmax())
                    info.update(max_slide_tick=k, max_slide_mm_s=float(speed[k]))
        active = forces.sum(2) > 1e-6
        if active[CUP_END:].any() or not active.any(0).all():
            raise ValueError("Expected both hands to release within the pulse window")
        # Select the strongest simultaneous six-tip support, if observed.
        # Every take is measured independently at the un-delayed replay clock.
        lift = probe.loads[LIFT][:, :, [tuple(TIPS).index(p) for p in SUPPORT]]
        weak = lift.min(axis=(1, 2))
        if weak.max() > THRESHOLD_N:
            row["supportTick"] = LIFT.start + int(weak.argmax())
        push = probe.loads[:CUP_END, 1][:, PAIR].min(1)
        if push.max() >= THRESHOLD_N:
            row["pushTick"] = int(push.argmax())
        loaded = gap[:CUP_END][active[:CUP_END]]
        rows.append(
            {
                "spot": SPOTS[i].name,
                "tips": tip_stats,
                "palms": {
                    side: {
                        "min_tick": int(palm[:, j, 0].argmin()),
                        "min_gap_mm": float(palm[:, j, 0].min()),
                        "min_housing_mm": float(palm[:, j, 2].min()),
                        "min_housing_tick": int(palm[:, j, 2].argmin()),
                        "max_loaded_gap_mm": float(
                            palm[active[: len(palm), j], j, 0].max()
                        ),
                    }
                    for j, side in enumerate(SIDES)
                },
                "max_velocity_error_m_s": error,
                "start_mm": gap[0].tolist(),
                "min_loaded_mm": float(loaded.min()),
                "max_loaded_mm": float(loaded.max()),
                "positive_loaded_samples": int((loaded > 0).sum()),
                "loaded_samples": len(loaded),
                "support_tick": row.get("supportTick"),
                "push_tick": row.get("pushTick"),
            }
        )
        distances.append(gap)
    values = np.array(distances, dtype="<f4")
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite mesh gap")
    item["gapSteps"] = values.shape[1]
    item["meshGaps"] = encode(values.tobytes())
    item["palmGaps"] = encode(np.asarray(palms, dtype="<f4").tobytes())
    item["palmCutMm"] = CUT * 1000
    item["tipCount"] = len(TIPS)
    item["tipGaps"] = encode(np.asarray(tips, dtype="<f4").tobytes())
    item["tipMotion"] = encode(np.asarray(motion, dtype="<f4").tobytes())
    return rows


def export(current, previous, output, *, notices, g1=None, spots=None):
    if output.exists():
        raise FileExistsError(output)
    indices = _spot_indices(spots)
    new, now = _record(current)
    old, then = _record(previous)
    if then["court_sha256"] == now["court_sha256"]:
        if then["contract"] != now["contract"]:
            raise ValueError("Different deployment contracts for the same court")
        np.testing.assert_array_equal(new.states[:, 0], old.states[:, 0])
    else:
        _check_lifts(then, now)
    np.testing.assert_array_equal(new.states[:, 0, :22], old.states[:, 0, :22])
    np.testing.assert_array_equal(new.states[:, 0, 36:], old.states[:, 0, 36:])
    tracks = []
    evidence = {}
    for name, label, root, record in (
        ("current", "优化后", current, new),
        ("previous", "优化前", previous, old),
    ):
        model = build_scene(root / "deploy/court.xml", form="adaptive", court="arena")
        mesh = LoadedMesh(
            g1,
            middle_capsule=record.middle_capsule,
            distal_capsules=record.distal_capsules,
        )
        item = track(model, record, label, spots=spots)
        evidence[name] = {
            "policy_sha256": record.run["policy_sha256"],
            "recording_sha256": item["sha256"],
            "shots": _surfaces(
                mesh,
                build_scene(root / "deploy/court.xml", form="adaptive"),
                record,
                item,
                indices,
            ),
        }
        tracks.append(item)
    focus = indices.index(5) if 5 in indices else 0
    tick = tracks[0]["shots"][focus].get("pushTick", 250)
    initial = (
        f"take=0&spot={focus}&tick={tick}&view=ball&loads=hands&glass=1&tips=1"
        "&zoom=1.32&pan=0,0,-0.096&yaw=-37&pitch=-3&rate=.1"
    )
    result = publish(
        output,
        notices,
        g1,
        tracks,
        "arena",
        True,
        STEPS + 1,
        form="adaptive",
        initial_view=initial,
    )
    write_json(
        output / "gaps.json",
        {
            "viewer_sha256": result["sha256"],
            "dt_s": DT,
            "last_gap_tick": CUP_END,
            "slide_threshold_n": THRESHOLD_N,
            **evidence,
        },
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--notices", type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--spots", nargs="+", choices=[s.name for s in SPOTS])
    print(json.dumps(export(**vars(parser.parse_args())), ensure_ascii=False))
