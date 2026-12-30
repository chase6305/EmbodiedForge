"""Inspect the paired hand film at the incoming physical pose of each frame.

Run after the arena recording and the paired near/entry/clean movie. The
viewer works offline and reads no measurements during policy execution.
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from audit_g1_hands import LoadedMesh
from audit_g1_patches import radial_gap
from render_g1_training import FOCUS
from review_g1_shot import check, film, read

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import (
    RISE,
    THRESHOLD_N,
    rise_signals,
    support_order,
)
from embodiedforge.basketball.hand_geometry import (
    PATCHES,
    REGIONS,
    contact_name,
    hand_fit,
    has_middle_capsule,
    nearest_cap,
    region,
)
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import BALL_MASS, DT, G1_SHA256, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

PARTS = ("index", "middle", "ring", "little", "thumb", "palm")
PATCH_NAMES = tuple(PATCHES)
EPSILON = 1e-6


def aggregate(loads, gaps, visual):
    """Show the strongest loaded patch or the closest unloaded one.

    Sum all patch forces for each region. Preserve the individual force
    on the reported patch too. A ray obscured by another surface has no
    value and must never be shown as zero clearance.
    """
    if (
        loads.ndim != 3
        or loads.shape[1:] != (len(SIDES), len(PATCHES))
        or gaps.shape != loads.shape
        or visual.shape != loads.shape
        or not np.isfinite(loads).all()
        or not np.isfinite(gaps).all()
        or np.isinf(visual).any()
        or (loads < 0).any()
    ):
        raise ValueError("Expected finite contact loads and collider distances")
    carrying = loads > EPSILON
    if np.isnan(visual[carrying]).any():
        raise ValueError("Ambiguous normal on a loaded hand patch")
    groups = np.array([region(name) for name in PATCHES])
    values, keys = [], []
    for part in PARTS:
        ids = np.flatnonzero(groups == REGIONS.index(part))
        force = loads[..., ids]
        index = np.where(
            force.max(-1) > EPSILON,
            force.argmax(-1),
            gaps[..., ids].argmin(-1),
        )
        keys.append(ids[index])
        values.append(force.sum(-1))
    selected = np.stack(keys, axis=-1)
    normal = np.stack(values, axis=-1)
    mesh = np.take_along_axis(visual, selected, axis=-1)
    probe = mesh.round(6).astype(object)
    probe[np.isnan(mesh)] = None
    return dict(
        parts=PARTS,
        patches=PATCH_NAMES,
        selected=selected.tolist(),
        loads=normal.round(6).tolist(),
        patch_n=np.take_along_axis(loads, selected, axis=-1).round(6).tolist(),
        collider_mm=np.take_along_axis(gaps, selected, axis=-1).round(6).tolist(),
        mesh_mm=probe.tolist(),
        loaded_rays=int(carrying.sum()),
        positive_rays=int((visual[carrying] > 0).sum()),
        positive_colliders=int((gaps[carrying] > 0).sum()),
    )


def geometry(shot, count, physics, g1):
    """Probe every force-bearing patch, including the shafts and palm."""
    mesh = LoadedMesh(g1, middle_capsule=True, distal_capsules=hand_fit(physics))
    m, data = mesh.model, mesh.data
    native = mj.MjData(physics)
    sphere = physics.geom("ball").id
    radius = physics.geom_size[sphere, 0]
    patches = np.array(
        [[m.geom(contact_name(side, k)).id for k in PATCHES] for side in SIDES]
    )
    loads = shot.hand_patch_loads_n[:count]
    native_ids = np.array(
        [[physics.geom(contact_name(side, k)).id for k in PATCHES] for side in SIDES]
    )
    signed = np.empty_like(loads, dtype=float)
    visible = np.full_like(signed, np.nan)

    def record(tick):
        ball = data.geom_xpos[mesh.ball]
        native.qpos[: m.nq] = shot.states[tick, : m.nq]
        mj.mj_fwdPosition(physics, native)
        for i, row in enumerate(patches):
            for j, geom in enumerate(row):
                center = nearest_cap(m, data, geom, ball)
                distance = np.linalg.norm(center - ball) - radius - m.geom_size[geom, 0]
                actual = mj.mj_geomDistance(
                    physics, native, sphere, native_ids[i, j], 10.0, None
                )
                if abs(actual - distance) > 1e-8:
                    raise ArithmeticError("Mismatched visual and deployment colliders")
                signed[tick, i, j] = actual * 1000
                gap = radial_gap(
                    m,
                    data,
                    mesh.meshes[i].geom,
                    geom,
                    ball,
                    ball_radius=radius,
                    allow_occluded=loads[tick, i, j] <= EPSILON,
                )
                if gap is not None:
                    visible[tick, i, j] = gap

    whole = mesh.gaps(shot.states[:count], on_loaded_step=record, ball_radius=radius)
    result = aggregate(loads, signed, visible)
    result["hand_mm"] = whole.round(6).tolist()
    return result


def inspect(root, g1=None):
    entry = root / "near/entry"
    teacher = read(root / "deploy/manifest.json")
    clip = film(root, "near/entry/clean", teacher, None)
    hands = clip["hands"]
    record = load_recording(entry / "arena")
    actor = Deployment(entry / "deploy")
    model = actor.model(court="arena", mass=BALL_MASS, friction=0.9)
    if not has_middle_capsule(model):
        raise ValueError("Expected a middle capsule in the paired hand movie")
    shot = replay(model, SPOTS[FOCUS], applied_controls=record.commands[FOCUS])
    np.testing.assert_allclose(shot.states, record.states[FOCUS], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        shot.hand_region_loads_n, record.hand_region_loads_n[FOCUS], atol=1e-6, rtol=0
    )
    count = len(hands["loads"])
    regions = shot.hand_region_loads_n[:count]
    probes = geometry(shot, count, model, g1)
    np.testing.assert_allclose(hands["loads"], probes["loads"], rtol=0, atol=1e-6)
    order, single = support_order(regions)
    times = np.arange(count)
    in_rise = (times >= RISE.start) & (times < RISE.stop)
    risk = np.where(in_rise[:, None] & single, order[..., -1], 0)
    # Retain every right-hand interval, not just its largest force.
    solo = in_rise & single[:, 1]
    edges = np.flatnonzero(np.diff(np.r_[False, solo, False])).reshape(-1, 2)
    episodes = [
        dict(first=int(a), stop=int(b), peak=int(a + risk[a:b, 1].argmax()))
        for a, b in edges
    ]
    movie = read(entry / "clean/run.json")
    return dict(
        **probes,
        dt_ms=DT * 1000,
        fps=movie["fps"],
        start_frame=hands["start"],
        frames=movie["frames"],
        spot=SPOTS[FOCUS].name,
        video_sha256=movie["video_sha256"],
        evaluation_sha256=movie["evaluation_sha256"],
        policy_sha256=actor.manifest["policy_sha256"],
        court_sha256=actor.manifest["court_sha256"],
        g1_sha256=G1_SHA256,
        threshold_n=THRESHOLD_N,
        total=hands["total"],
        active=hands["active"],
        events=hands["events"],
        marks=clip["marks"],
        single=single.tolist(),
        right_intervals=episodes,
        rise=[RISE.start, RISE.stop],
        rise_metrics={k: float(v) for k, v in rise_signals(regions[RISE]).items()},
    )


def export_csv(stream, data):
    writer = csv.writer(stream)
    writer.writerow(
        [
            "tick",
            "time_ms",
            "movie_s",
            "side",
            "region",
            "region_n",
            "probe",
            "probe_n",
            "collider_mm",
            "mesh_mm",
            "nearest_hand_mm",
        ]
    )
    for t, hands in enumerate(data["loads"]):
        for i, values in enumerate(hands):
            for j, force in enumerate(values):
                writer.writerow(
                    [
                        t,
                        t * data["dt_ms"],
                        (data["start_frame"] + t) / data["fps"],
                        SIDES[i],
                        data["parts"][j],
                        force,
                        data["patches"][data["selected"][t][i][j]],
                        data["patch_n"][t][i][j],
                        data["collider_mm"][t][i][j],
                        data["mesh_mm"][t][i][j],
                        data["hand_mm"][t][i],
                    ]
                )


def build(root, *, g1=None):
    data = inspect(root, g1)
    entry = root / "near/entry"
    template = Path(__file__).with_name("g1_handoff.html").read_text(encoding="utf-8")
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    body = template.replace("__CONTACT__", payload.replace("<", "\\u003c"))
    check(entry / "clean/replay.mp4", data["video_sha256"])
    check(entry / "arena/run.json", data["evaluation_sha256"])
    output = entry / "contact"
    output.mkdir(exist_ok=False)
    with (output / "contact.csv").open("x", encoding="utf-8", newline="") as stream:
        export_csv(stream, data)
    (output / "index.html").write_text(body, encoding="utf-8")
    write_json(
        output / "run.json",
        dict(
            kind="g1-hand-contact",
            **{k: v for k, v in data.items() if k.endswith("_sha256")},
            frames=len(data["loads"]),
            loaded_rays=data["loaded_rays"],
            positive_rays=data["positive_rays"],
            positive_colliders=data["positive_colliders"],
            right_intervals=data["right_intervals"],
            rise_metrics=data["rise_metrics"],
            html_sha256=file_sha256(output / "index.html"),
            csv_sha256=file_sha256(output / "contact.csv"),
        ),
    )
    print(output / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--g1", type=Path)
    build(**vars(parser.parse_args()))
