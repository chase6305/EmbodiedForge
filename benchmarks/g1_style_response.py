"""Native launch labels and minimum-effort steering directions for release styles."""

import argparse
from pathlib import Path

import g1_substep_trials as trial
import numpy as np
from fit_g1_shot_styles import BASIS, Launch
from g1_rise_loss import drive_demand

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.scene import DT
from embodiedforge.basketball.shot_styles import ReleaseTable
from embodiedforge.runtime.hashing import file_sha256


def directions(bundle, grid, output):
    actor = Deployment(bundle)
    table = ReleaseTable.load(grid, bundle)
    programs = ContactPrograms()
    axes = []
    for d, wave in zip(table.distances, table.waves, strict=True):
        slopes = []
        gram = 1e5 * np.eye(BASIS.shape[-1])
        for q in (0, 3):
            for f in (2, 4):
                w = Launch(actor, d, f, q, programs=programs)
                u = (w.commands + wave).repeat(f, axis=0)
                tr = w.sim.forward(w.state, u)
                du = BASIS.repeat(f, axis=0)
                dx, dc = w.tangent.push(tr, du)
                _, jac = w.flight(tr.states[-1])
                j = jac @ dx[-1]
                slopes.append(j[:2])

                def restrict(z, scale, gram=gram):
                    flat = z.reshape(-1, len(gram)) / scale
                    gram[:] += flat.T @ flat

                restrict(j[2], 0.002)
                restrict(j[3], 0.09)
                effort, de = drive_demand(w.sim.model, tr.states, dx, u, du)
                restrict(de[abs(effort) > 0.88], 0.002)
                restrict(dc.foot_n[::f], 1.0)
                restrict(dc.region_n[::f, 1, :3], 0.8)
        mean = np.mean(slopes, axis=0)
        solve = np.linalg.solve(gram, mean.T)
        p = solve @ np.linalg.inv(mean @ solve)
        axes.append(np.einsum("ijk,kl->ijl", BASIS, p))
        print(
            d,
            abs(axes[-1]).max(),
            abs(np.array(slopes) @ p - np.eye(2)).max(),
            flush=True,
        )
    with output.open("xb") as out:
        np.savez_compressed(out, axes=axes, grid=file_sha256(grid))


def profile_model(bundle, rows, f):
    model = trial.trial_model(
        bundle / "court.xml", trial.unpack(rows["dynamic"][0]), rows["shift"][0]
    )
    model.opt.timestep = DT / f
    return model


def score(model, rows, f, commands):
    data = np.empty(len(rows), dtype=trial.LAUNCH_FORMAT)
    trial.measure(model, rows["state"].copy(), commands, f, data)
    diff = 1000 * (data["crossing"] - rows["target"])
    return np.column_stack(
        (diff, data["apex_m"], data["demand"].max(axis=1), data["speed"])
    )


def run(bundle, grid, profiles, output, first, blocks):
    actor = Deployment(bundle)
    table = ReleaseTable.load(grid, bundle)
    output.mkdir(exist_ok=True, parents=True)
    parent = file_sha256(bundle / "manifest.json")
    for i in range(first, first + blocks):
        path = profiles / f"{i:04}.npz"
        with np.load(path) as batch:
            if batch["parent"].item() != parent or batch["block"].item() != i:
                raise ValueError("Mismatched teacher profiles")
            groups = batch["rows"]
            factors = batch["factors"]
        scores = []
        for f, rows in zip(factors, groups, strict=True):
            model = profile_model(bundle, rows, int(f))
            cmd = np.stack(
                [
                    actor(np.r_[x["target"], x["angles"]]) + table.at(x["target"])
                    for x in rows
                ]
            )
            scores.append(score(model, rows, int(f), cmd))
        scores = np.array(scores)
        with (output / path.name).open("xb") as target:
            np.savez_compressed(
                target, grid=file_sha256(grid), source=file_sha256(path), scores=scores
            )
        err = np.linalg.norm(scores[..., :2], axis=-1)
        print(i, err.mean(), err.max(), (scores[..., 3] >= 1.0).sum(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("grid", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--profiles", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--blocks", type=int, default=56)
    a = p.parse_args()
    if a.profiles:
        run(a.bundle, a.grid, a.profiles, a.output, a.first, a.blocks)
    else:
        directions(a.bundle, a.grid, a.output)
