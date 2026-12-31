"""Follow standard shots still in the net at 1.9 s without changing the score log."""

import argparse
import json
from pathlib import Path

import audit_g1_substeps as court
import numpy as np
from audit_g1_bank import follow_net
from summarize_g1_shot_styles import load

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot
from embodiedforge.runtime.hashing import file_sha256


def check(bundle, root, models):
    parent = file_sha256(bundle / "manifest.json")
    base = Deployment(bundle)
    for name in ("direct", "spin", "high", "base"):
        grid = models / f"{name}.npz" if name != "base" else None
        table = ReleaseTable.load(grid, bundle) if grid else None
        for hand in ("right", "left"):
            meta, rows = load(root / name / f"{hand}-grid", parent)
            if (
                meta["grid"] != (file_sha256(grid) if grid else None)
                or meta["hand"] != hand
            ):
                raise ValueError("Wrong release or hand")
            actor = StyledShot(base, table, left=hand == "left")
            for i, row in enumerate(rows):
                if row["shot"]["net"]["cleared_below_net"]:
                    continue
                if row["substeps"] != 1:
                    raise ValueError("Expected a coarse replay")
                trial = row["trial"]
                shot, (tr, extra, _, below, last) = court.shoot(
                    actor, trial, 1, record=True, court="arena", continuation=follow_net
                )
                if shot != row["shot"]:
                    raise ValueError("Different original trajectory")
                path = np.concatenate(
                    [tr.states[tr.release :, 36:39], extra[1:, 36:39]]
                )
                extended = court.score(
                    path,
                    hit_board=shot["board_contact"],
                    hit_rim=shot["rim_contact"],
                    ball_radius=trial["radius"],
                )
                yield dict(
                    style=name,
                    hand=hand,
                    index=i,
                    source=meta["shots"],
                    made=shot["made"],
                    made_2400ms=extended["made"],
                    net_exit_2400ms=bool(
                        below
                        and (
                            last is not None
                            or shot["net"]["last_contact_s"] is not None
                        )
                    ),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "root", "models"):
        p.add_argument(key, type=Path)
    print(json.dumps(list(check(**vars(p.parse_args()))), indent=2, allow_nan=False))
