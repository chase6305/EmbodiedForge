"""Replay only the shared encoder prefix, before any release modifier is active."""

import argparse
from pathlib import Path

import audit_g1_substeps as court
import numpy as np
from audit_g1_shot_styles import trials

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot
from embodiedforge.runtime.hashing import file_sha256


def collect(bundle, grid, output, hand, count, seed, boundary):
    actor = StyledShot(
        Deployment(bundle), ReleaseTable.load(grid, bundle), left=hand == "left"
    )
    features = []
    for i, f, trial in trials(count, seed, (2, 4), (), boundary):
        obs = court.shoot(actor, trial, f, court="arena", readout_only=True)
        features.append(obs)
        if i % 128 == 0:
            print(i, flush=True)
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            features=features,
            hand=hand,
            seed=seed,
            boundary=boundary,
            parent=file_sha256(bundle / "manifest.json"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "grid", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("hand", choices=["left", "right"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--boundary", action="store_true")
    collect(**vars(p.parse_args()))
