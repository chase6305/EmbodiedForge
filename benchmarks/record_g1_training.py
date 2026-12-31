"""Replay saved G1 training checkpoints on the same sixteen independent courts.

The dense recordings are a local render cache. The compact progress.json and
the original weights suffice to reproduce each trial. The basketball net is
simulated for every shot, including the initial misses.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from g1_finger_loads import finger_loads
from g1_finger_loads import summary as finger_summary

from embodiedforge.basketball.court import KNOTS, NQ, NV
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.recording import Recording
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import DT, build_scene
from embodiedforge.basketball.snapshots import checkpoints
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

COURT = "arena"


def _record(task):
    import torch

    from embodiedforge.basketball.policy import read_policy

    index, snapshot, source, output, save = task
    torch.set_num_threads(1)
    model = build_scene(source, form="adaptive", court=COURT)
    actor = read_policy(build_scene(source, form="adaptive"), snapshot.file)
    if snapshot.digest != actor.source_sha256:
        raise ValueError("The checkpoint changed before replay")
    trajectories = [replay(model, spot, actor.act, record_net=save) for spot in SPOTS]
    scores = [shot.metrics for shot in trajectories]
    summary = summarize(scores)
    digits = [
        finger_loads(r.hand_region_loads_n, r.metrics["release_s"])
        for r in trajectories
    ]
    entry = {
        "index": index,
        "stage": snapshot.stage,
        "updates": snapshot.updates,
        "checkpoint_sha256": snapshot.digest,
        "summary": summary,
        "digits": finger_summary(digits),
        "shots": [
            {
                k: row[k]
                for k in (
                    "name",
                    "distance",
                    "angle",
                    "made",
                    "swish",
                    "motion_valid",
                    "rim_contact",
                    "board_contact",
                    "release_s",
                    "radial_cm",
                    "free_radial_cm",
                    "backspin_rad_s",
                    "net",
                )
            }
            for row in scores
        ],
    }
    if save:
        path = output / f"{index:04d}.npz"
        with path.open("xb") as file:
            np.savez_compressed(
                file,
                states=np.stack([s.states for s in trajectories]),
                commands=np.stack([s.commands for s in trajectories]),
                loads=np.stack([s.hand_region_loads_n for s in trajectories]),
                net=np.stack([s.net for s in trajectories]).astype(np.float32),
            )
        entry["recording_sha256"] = file_sha256(path)
    return entry


def chain(training, earlier=()):
    """Join resumed runs only at an exact weights-only checkpoint boundary."""
    snapshots = []
    for root in (*earlier, training):
        segment = checkpoints(root)
        if snapshots:
            parent = json.loads((root / "run.json").read_bytes())["initial_sha256"]
            if snapshots[-1].digest != parent or segment[0].digest != parent:
                raise ValueError("Discontinuous G1 training history")
            segment = segment[1:]
        snapshots.extend(segment)
    return snapshots


def record(training, output, *, g1=None, workers=1, keep=None, earlier=()):
    if type(workers) is not int or workers < 1:
        raise ValueError("Use a positive process count")
    snapshots = chain(training, earlier)
    if keep is not None and not set(keep).issubset(range(len(snapshots))):
        raise ValueError("Invalid checkpoint index")
    output.mkdir(parents=True, exist_ok=False)
    tasks = [
        (i, s, g1, output, keep is None or i in keep) for i, s in enumerate(snapshots)
    ]
    entries = []
    with ProcessPoolExecutor(
        max_workers=min(len(tasks), workers), mp_context=mp.get_context("spawn")
    ) as pool:
        for entry in pool.map(_record, tasks):
            entries.append(entry)
            row = entry["summary"]
            print(
                entry["index"],
                entry["stage"],
                row["made"],
                row["valid_swishes"],
                row["mean_free_radial_cm"],
                flush=True,
            )
    info = {
        "form": "adaptive",
        "court": COURT,
        "dt_s": DT,
        "mujoco": mj.__version__,
        "training_sha256": file_sha256(training / "run.json"),
        "steps": STEPS,
        "snapshots": entries,
    }
    if earlier:
        info["earlier_sha256"] = [file_sha256(p / "run.json") for p in earlier]
    write_json(output / "progress.json", info)
    return info


def load(directory, index):
    root = Path(directory)
    info = json.loads((root / "progress.json").read_bytes())
    if (
        info.get("form") != "adaptive"
        or info.get("court") != COURT
        or info.get("dt_s") != DT
        or info.get("steps") != STEPS
    ):
        raise ValueError("Unexpected training replay format")
    entry = info["snapshots"][index]
    path = root / f"{index:04d}.npz"
    if (
        entry["index"] != index
        or not entry.get("recording_sha256")
        or file_sha256(path) != entry["recording_sha256"]
    ):
        raise ValueError("Expected a matching training replay")
    if [s["name"] for s in entry["shots"]] != [s.name for s in SPOTS]:
        raise ValueError("Training shots do not match court locations")
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in ("states", "commands", "loads", "net")}
    shapes = {
        "states": (STEPS + 1, NQ + NV),
        "commands": (STEPS, 29),
        "loads": (STEPS, 2, len(REGIONS)),
        "net": (STEPS + 1, *KNOTS.shape),
    }
    for k, x in arrays.items():
        if x.shape != (len(SPOTS), *shapes[k]) or not np.isfinite(x).all():
            raise ValueError(f"Invalid training recording for {k}")
    return Recording(
        {"form": "adaptive", "court": COURT},
        entry["shots"],
        arrays["states"],
        arrays["commands"],
        arrays["net"],
        arrays["loads"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--earlier",
        type=Path,
        nargs="+",
        default=(),
        help="prepend earlier training runs in chronological order",
    )
    parser.add_argument(
        "--keep",
        nargs="*",
        type=int,
        help="only retain dense trajectories at these indices",
    )
    record(**vars(parser.parse_args()))
