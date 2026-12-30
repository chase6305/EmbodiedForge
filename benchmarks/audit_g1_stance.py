"""Replay the left-hand low arc that briefly unloaded the opposite foot."""

import argparse
import json
from itertools import islice
from pathlib import Path

import audit_g1_substeps as court
import numpy as np

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot


def export_variant(source, bundle, dest, percent):
    """Reduce the learned pulse and its two aiming directions before clipping."""
    if percent not in (65, 75):
        raise ValueError("Expected a 65 or 75 percent diagnostic variant")
    table = ReleaseTable.load(source, bundle)
    with np.load(source, allow_pickle=False) as data:
        if data["style"].item() != "direct" or table.aim is None:
            raise ValueError("Expected a calibrated low arc")
        params = dict(data)
    params.update(
        style=f"direct{percent}",
        waves=table.waves * (percent / 100),
        axes=table.axes * (percent / 100),
    )
    with dest.open("xb") as file:
        np.savez_compressed(file, **params)


def disturbances():
    original = next(islice(court.sample(512, 295011, True), 260, None))
    yield original
    for i in range(1, 24):
        yield dict(original, noise_seed=3012850 + i)


def audit(bundle, source, output):
    output.mkdir()
    base = Deployment(bundle)
    actors = {"direct": StyledShot(base, ReleaseTable.load(source, bundle), left=True)}
    for percent in (75, 65):
        name = f"direct{percent}"
        path = output / f"{name}.npz"
        export_variant(source, bundle, path, percent)
        actors[name] = StyledShot(base, ReleaseTable.load(path, bundle), left=True)
    with (output / "shots.jsonl").open("x") as file:
        for trial in disturbances():
            for f in (2, 4):
                for style, actor in actors.items():
                    shot, _ = court.shoot(actor, trial, f, record=True, court="arena")
                    row = dict(style=style, trial=trial, substeps=f, shot=shot)
                    print(json.dumps(row), file=file, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("bundle", "source", "output"):
        cli.add_argument(arg, type=Path)
    audit(**vars(cli.parse_args()))
