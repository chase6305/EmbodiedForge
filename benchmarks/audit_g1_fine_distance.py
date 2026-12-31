"""Compare rubber geometry with force, even before contact and after release.

Use every incoming solver pose. A minimum over a clipped fingertip mesh differs
from a ray cast along a loaded capsule normal. Keep both measurements separate.
"""

import argparse
import json
from pathlib import Path

import audit_g1_fine_arena as arena
import numpy as np
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.finger_loads import SUPPORT
from embodiedforge.basketball.hand_geometry import GEOMETRY, REGIONS
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

DIGITS = (*SUPPORT, "little", "thumb")
INDEX = [REGIONS.index(k) for k in DIGITS]
CLOCK_MS = 0.5


def read(path):
    return json.loads(path.read_bytes())


def measure(model, poses, radius, shapes):
    """Minimum over original triangles only. No artificial faces at the cuts."""
    from audit_g1_grasp_clearance import Region
    from g1_fine_hand import collider_mm
    from g1_wrist_mesh import from_poses

    centers = from_poses(model, poses)
    gaps = np.empty((*centers.shape[:-1], len(DIGITS), 2))
    for i, side in enumerate(SIDES):
        ball = centers[:, :, i].reshape(-1, 3)
        for j, name in enumerate(DIGITS):
            part = Region(model, side, name)
            distance, nearest = part.nearest(ball)
            np.testing.assert_allclose(
                np.linalg.norm(ball - nearest, axis=1), distance, rtol=0, atol=1e-10
            )
            shape = shapes["shapes"][i * len(GEOMETRY) + INDEX[j]]
            values = gaps[:, :, i, j]
            values[..., 0] = (1000 * (distance - radius)).reshape(poses.shape[:2])
            values[..., 1] = collider_mm(centers[:, :, i], shape, radius)
            print("surveyed", side, name, len(ball), flush=True)
    return gaps


def statistics(gaps, force):
    """Compare geometric overlap with solver force independently per tip."""
    if (
        gaps.shape != (*force.shape, 2)
        or force.ndim != 4
        or force.shape[-2:] != (len(SIDES), len(DIGITS))
        or not np.isfinite(gaps).all()
        or not np.isfinite(force).all()
        or (force < 0).any()
    ):
        raise ValueError("Expected finite fingertip readings on the native clock")
    active = force > arena.court.EPS_N
    if not active.any():
        raise ValueError("No loaded tips")
    mesh, pad = gaps[..., 0], gaps[..., 1]
    idle = ~active & (mesh < 0)
    time = np.arange(force.shape[1])[None, :, None, None]
    last = np.where(active, time, -1).max(axis=1, keepdims=True)
    after = (time > last) & (last >= 0)
    initial = np.where(active, time, force.shape[1]).min(axis=1, keepdims=True)
    before = (time < initial) & (last >= 0)

    def worst(mask):
        if not mask.any():
            return None
        flat = np.where(mask, mesh, np.inf).argmin()
        index = np.unravel_index(flat, force.shape)
        s, t, i, j = map(int, index)
        return dict(
            spot=s,
            ms=t * CLOCK_MS,
            side=SIDES[i],
            digit=DIGITS[j],
            mesh_mm=float(mesh[index]),
            collider_mm=float(pad[index]),
            normal_n=float(force[index]),
        )

    return dict(
        samples=force.size,
        loaded=int(active.sum()),
        loaded_visible_gaps=int((active & (mesh > 0)).sum()),
        loaded_collider_gaps=int((active & (pad > 0)).sum()),
        unloaded_overlap=int(idle.sum()),
        unloaded_before=int((idle & before).sum()),
        unloaded_after=int((idle & after).sum()),
        never_loaded=int((idle & (last < 0)).sum()),
        unloaded_collider_overlap=int((~active & (pad < 0)).sum()),
        loaded_deepest=worst(active),
        unloaded_deepest=worst(idle),
        after_deepest=worst(idle & after),
        latest_overlap_ms=CLOCK_MS * int(np.where(idle & after, time - last, 0).max()),
    )


def verify(folder, report, values, hand):
    rec = report["records"]["q0_s4"]
    arena.verify_patches(folder, rec)
    # The thumb region has an independent measurement in the court audit.
    np.testing.assert_allclose(
        values[..., -1, 0], hand["proximal"][..., 1], rtol=0, atol=1e-8
    )
    with np.load(folder / rec["patches"]["file"], allow_pickle=False) as z:
        for spot in arena.FOCUS:
            rows = z[str(spot)]
            t = np.rint(rows[:, 0] / CLOCK_MS).astype(int)
            side, order = rows[:, 1:3].astype(int).T
            digit = np.array([INDEX.index(p) for p in order])
            np.testing.assert_array_equal(
                hand["distal"][spot, t, side, order], rows[:, 3]
            )
            measured = values[spot, t, side, digit]
            np.testing.assert_allclose(measured[:, 1], rows[:, 5], atol=1e-8, rtol=0)
            # The loaded radial hit must lie at least as far from the ball as
            # the closest point of the visible patch.
            if np.any(measured[:, 0] > rows[:, 4] + 1e-6):
                raise ValueError("Radial witness outside the selected visible patch")
    return statistics(values, hand["distal"][..., INDEX])


def inputs(path):
    report = read(path / "run.json")
    rec, poses, _ = arena.load_movie(path)
    return report, arena.load_hands(path, rec, poses)


def manifest(folder, report, file, summary):
    return dict(
        kind="g1-native-tip-distance",
        simulation_only=True,
        frozen=report["frozen"],
        recording=file_sha256(folder / "run.json"),
        step_ms=CLOCK_MS,
        delay_ticks=0,
        sides=list(SIDES),
        digits=list(DIGITS),
        columns=["closest_visible_mm", "tip_collider_mm"],
        values=file_sha256(file),
        summary=summary,
    )


def checked(folder, output):
    report, hand = inputs(folder)
    file = output / "distance.npy"
    values = np.load(file, allow_pickle=False)
    expected = manifest(folder, report, file, verify(folder, report, values, hand))
    if read(output / "run.json") != expected:
        raise ValueError("Changed mesh distances, timing or controller")
    return values, expected["summary"]


def run(model, folder, output, *, g1=None):
    from audit_g1_fine_surface import Surfaces
    from review_g1_3d import _hand_shapes

    from embodiedforge.basketball.deploy import Deployment

    report, hand = inputs(folder)
    if report["frozen"] != file_sha256(model / "frozen.json") or report[
        "source"
    ] != bundle_identity(model / "deploy"):
        raise ValueError("Different court model")
    actor = Deployment(model / "deploy").model()
    visual = Surfaces(actor, g1).m
    radius = float(actor.geom("ball").size[0])
    if radius != arena.court.BALL_RADIUS or _hand_shapes(actor) != _hand_shapes(visual):
        raise ValueError("Different fingertip geometry or radius")
    values = measure(visual, hand["qpos"], radius, _hand_shapes(actor))
    summary = verify(folder, report, values, hand)
    output.mkdir(parents=True, exist_ok=False)
    file = output / "distance.npy"
    np.save(file, values, allow_pickle=False)
    write_json(output / "run.json", manifest(folder, report, file, summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model", "folder", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--g1", type=Path)
    print(run(**vars(parser.parse_args())))
