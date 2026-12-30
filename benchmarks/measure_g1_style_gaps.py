"""Compare distal load with the visible rigid hand mesh at the actual film poses."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_g1_grasp_clearance import Region
from g1_wrist_mesh import from_poses

from embodiedforge.basketball.arena import visual_model
from embodiedforge.basketball.hand_geometry import HandFit
from embodiedforge.basketball.scene import BALL_RADIUS, SIDES
from embodiedforge.runtime.hashing import file_sha256


def measure(folder, g1=None):
    path = folder / "shots.jsonl"
    meta = json.loads((folder / "run.json").read_text())
    if file_sha256(path) != meta["shots"] or not meta["net"]:
        raise ValueError("Missing court records")
    visible = visual_model(
        g1, 80, 60, form="adaptive", middle_capsule=True, distal_capsules=HandFit.RUBBER
    )
    regions = {}
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["substeps"] != 4 or row["trial"]["delay"] != 0:
            continue
        i = row["slot"]
        side = row.get("hand", meta.get("hand"))
        if side not in regions:
            regions[side] = [
                Region(visible, side, part) for part in ("index", "middle", "palm")
            ]
        source = folder / (f"{i:03}.npz" if "hand" in row else f"{i:02}.npz")
        with np.load(source, allow_pickle=False) as z:
            if (
                z["release"] * 0.5 != row["shot"]["release_ms"]
                or row["trial"]["radius"] != BALL_RADIUS
                or i in result
            ):
                raise ValueError("Expected unique nominal film poses")
            centers = from_poses(visible, z["pose"][:64])[:, SIDES.index(side)]
            forces = z["distal"][:1280:20, 1][:, [1, 0]]
        gap = np.stack([region.nearest(centers)[0] for region in regions[side]], axis=1)
        mm = (gap - BALL_RADIUS) * 1000
        result[i] = dict(
            source=file_sha256(source),
            gap_mm=mm.round(4).tolist(),
            load_n=forces.round(4).tolist(),
        )
    if not result:
        raise ValueError("No recorded shots")
    return dict(shots=meta["shots"], samples=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--g1", type=Path)
    a = p.parse_args()
    data = measure(a.folder, a.g1)
    with a.output.open("x") as f:
        json.dump(data, f, allow_nan=False)
