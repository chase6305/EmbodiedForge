"""Draw new physical models for fitting encoder-only shot-style corrections."""

import argparse
from pathlib import Path

import g1_substep_trials as trial
import numpy as np

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256

FIRST = 812544
BLOCK = 32


def profile(bundle, actor, index):
    factor = (2, 4, 4, 2)[index % 4]
    rows, _, seed = trial.sample(FIRST + index, boundary=index % 5 == 0)
    rng = np.random.default_rng([FIRST, index, 31])
    d = rng.uniform(2.0, 3.2, len(rows))
    angle = np.deg2rad(rng.uniform(-1.35, 1.35, len(rows)))
    if index % 5 == 0:
        d[:6] = [2.0, 2.6, 3.2] * 2
    else:
        rows["offset"] = rng.uniform(-1, 1, (len(rows), 3)) * [0.003, 0.002, 0.002]
        rows["lag"] = rng.integers(0, 11, len(rows))
    sigma = rng.choice([0.0, 0.00006, 0.00015, 0.0002])
    if index % 17 == 0:
        rows["dynamic"] = (0.605, 0.9, 1, 1, 1, 1, 0)
        rows["shift"] = 0.0
        rows["offset"][:12] = 0.0
        rows["lag"][:12] = np.repeat([0, 3], 6)
        angle[:12] = 0.0
        sigma = 0.0
    rows["target"] = d[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    model = trial.trial_model(
        bundle / "court.xml", trial.unpack(rows["dynamic"][0]), rows["shift"][0]
    )
    initial, base = trial._initial(model, rows["offset"])
    model.opt.timestep = DT / factor
    angles, state = trial.deployed_lift(
        model,
        initial,
        base,
        rows["lag"].astype(int),
        actor,
        sigma=sigma,
        seed=seed,
        substeps=factor,
    )
    obs = np.column_stack((rows["target"], angles))
    commands = np.stack([actor(x) for x in obs])
    result = np.zeros(len(rows), dtype=trial.LAUNCH_FORMAT)
    for key in rows.dtype.names:
        result[key] = rows[key]
    result["angles"] = angles
    trial.measure(model, state, commands, factor, result)
    return factor, result


def collect(bundle, output, first, blocks):
    actor = Deployment(bundle)
    output.mkdir(exist_ok=True, parents=True)
    for block in range(first, first + blocks):
        dest = output / f"{block:04}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        batch = [profile(bundle, actor, block * BLOCK + i) for i in range(BLOCK)]
        factors, rows = zip(*batch, strict=True)
        rows = np.stack(rows)
        err = np.linalg.norm(rows["crossing"] - rows["target"], axis=-1) * 1000
        if not np.isfinite(err).all():
            raise ValueError("Invalid crossing")
        with dest.open("xb") as f:
            np.savez_compressed(
                f,
                parent=file_sha256(bundle / "manifest.json"),
                rows=rows,
                factors=factors,
                block=block,
            )
        print(block, rows.shape, err.mean(), err.max(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--blocks", type=int, default=56)
    a = p.parse_args()
    collect(a.bundle, a.output, a.first, a.blocks)
