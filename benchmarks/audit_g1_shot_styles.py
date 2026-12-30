"""Replay a G1 release grid using only preselected distance, hand and live encoders."""

import argparse
import json
from pathlib import Path

import audit_g1_fine_arena as arena
import audit_g1_substeps as court
import numpy as np

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot
from embodiedforge.runtime.hashing import file_sha256


def export_grid(folder, bundle, name, output):
    distances = []
    waves = []
    parent = file_sha256(bundle / "manifest.json")
    recipe = None
    for path in sorted(folder.glob(f"{name}-[0-9][0-9][0-9].npz")):
        with np.load(path, allow_pickle=False) as z:
            cm = int(z["distance_cm"])
            if path.name != f"{name}-{cm}.npz" or str(z["style"]) != name:
                raise ValueError("Mismatched release data")
            if z["parent"].item() != parent:
                raise ValueError("Release sample belongs to another controller")
            current = (
                z["profiles"].item(),
                z["grip"].item(),
                tuple(z["queues"]),
                bool(z.get("reserve", False)),
                bool(z.get("recovery", False)),
                bool(z.get("emphasize_spin", False)),
            )
            if recipe is not None and current != recipe:
                raise ValueError("Inconsistent release training settings")
            recipe = current
            distances.append(cm / 100)
            waves.append(z["wave"])
    if len(distances) < 2 or not np.allclose(
        np.diff(distances), distances[1] - distances[0], rtol=0, atol=1e-10
    ):
        raise ValueError("Incomplete release grid")
    table = ReleaseTable(distances, waves)
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            distances=table.distances,
            waves=table.waves,
            parent=parent,
            style=name,
        )


def trials(count, seed, clocks, queues, boundary=False):
    if boundary and not count:
        raise ValueError("Boundary trials require --count")
    if count:
        for i, trial in enumerate(court.sample(count, seed, boundary)):
            yield i, clocks[i % len(clocks)], trial
    else:
        for f in clocks:
            for q in queues:
                for i, trial in enumerate(court.sample(0, 0, False)):
                    trial["delay"] = q
                    yield i, f, trial


def evaluate(actor, trial, f, net, save):
    shot, tr = court.shoot(
        actor, trial, f, record=True, court="arena" if net else "original"
    )
    if f > 1:
        shot["slip"] = arena.measured(tr, trial["delay"], f)
    if save:
        pose, mesh = arena.capture(tr, f)
        np.savez_compressed(
            save, pose=pose, net=mesh, distal=tr.distal_n[: 320 * f], release=tr.release
        )
    return shot


def audit(
    bundle,
    grid,
    output,
    left,
    count,
    seed,
    clocks,
    queues,
    net,
    save,
    boundary=False,
    guard=None,
):
    if save and (not net or count or len(clocks) != 1 or len(queues) != 1):
        raise ValueError("Record one standard court, clock and queue at a time")
    if not clocks or not queues or count < 0 or any(not 0 <= q <= 10 for q in queues):
        raise ValueError("Invalid replay schedule")
    if guard and not grid:
        raise ValueError("--guard requires --grid")
    table = ReleaseTable.load(grid, bundle, guard=guard) if grid else None
    actor = StyledShot(Deployment(bundle), table, left=left)
    if guard:
        unguarded = StyledShot(actor.base, ReleaseTable.load(grid, bundle), left=left)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "shots.jsonl").open("x") as log:
        for i, f, trial in trials(count, seed, clocks, queues, boundary):
            save_to = output / f"{i:02}.npz" if save else None
            shot = evaluate(actor, trial, f, net, save_to)
            row = dict(slot=i, substeps=f, trial=trial, shot=shot)
            if guard and shot["fallback"]:
                # Only switched shots need a second simulation. The other
                # branch issues exactly the original pulse at every tick.
                row["requested_shot"] = evaluate(unguarded, trial, f, net, None)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
    report = dict(
        parent=file_sha256(bundle / "manifest.json"),
        grid=file_sha256(grid) if grid else None,
        hand="left" if left else "right",
        seed=seed if count else None,
        clocks=clocks,
        queues=queues if not count else None,
        guard=file_sha256(guard) if guard else None,
        boundary=boundary,
        net=net,
        shots=file_sha256(log.name),
    )
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--grid", type=Path)
    p.add_argument("--guard", type=Path)
    p.add_argument(
        "--export", type=Path, help="Directory of training runs to convert into --grid"
    )
    p.add_argument("--name", choices=["high", "spin", "direct"])
    p.add_argument("--boundary", action="store_true")
    p.add_argument("--left", action="store_true")
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--seed", type=int, default=30122026)
    p.add_argument(
        "--clocks", type=int, nargs="+", choices=court.FACTORS, default=[2, 4]
    )
    p.add_argument("--queues", type=int, nargs="+", default=[0, 3])
    p.add_argument("--net", action="store_true")
    p.add_argument("--save", action="store_true")
    a = p.parse_args()
    if a.export:
        if not a.grid or not a.name:
            p.error("--export requires --grid and --name")
        export_grid(a.export, a.bundle, a.name, a.grid)
    audit(
        a.bundle,
        a.grid,
        a.output,
        a.left,
        a.count,
        a.seed,
        a.clocks,
        a.queues,
        a.net,
        a.save,
        a.boundary,
        a.guard,
    )
