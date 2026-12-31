"""Probe the G1 shot-to-recovery transition on a fresh 61,440-shot grid.

Use native MuJoCo, a delayed encoder stream and the restored checkpoint.
No hoop is present. This only checks the launch and the first part of
recovery. Pair the full ONNX shots separately on the instrumented court.
The sweep is diagnostic: keep failed events in the result, with their
exact reset and command clock so they can be replayed.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from g1_foot_load import CHECK_SEED, END, FIELDS, START, cases, domains, scan, summarize
from record_g1_response import inverse_policy

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.policy import read_policy
from embodiedforge.basketball.scene import DT, build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def details(values, onset):
    """Report mixed-drive failures without filtering any difficult domains."""
    profiles = domains(full=True)
    if (
        values.shape != (len(profiles), len(cases(0, full=True)[-1]), len(FIELDS))
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected a complete native foot sweep")
    result = summarize(values)
    unloaded = values[..., :2] <= 0
    ticks = values[..., 2:4]
    result["under_10_n"] = int(np.count_nonzero(values[..., :2].min(-1) < 10))
    result["before_adjustment"] = int(
        np.count_nonzero(np.any(unloaded & (ticks <= onset), axis=-1))
    )
    result["failures"] = []
    for p, slot, side in np.argwhere(unloaded):
        index, radius = profiles[p]
        offsets, lag, targets = cases(index, full=True)
        j = slot % len(lag)
        v = values[p, slot]
        tick = int(v[2 + side])
        result["failures"].append(
            dict(
                profile=index,
                radius_offset_mm=radius,
                slot=int(slot),
                offset_m=offsets[j].tolist(),
                delay=int(lag[j]),
                target_m=targets[slot].tolist(),
                foot=("left", "right")[side],
                tick=tick,
                time_s=(tick + int(lag[j])) * DT,
                max_gap_mm=float(v[4 + side]),
                last_hand_tick=int(v[12]),
            )
        )
    return result


@torch.no_grad()
def evaluate(source, trained, output, workers=1):
    if workers < 1:
        raise ValueError("Use a positive number of workers")
    torch.set_num_threads(1)
    info = json.loads((trained / "run.json").read_bytes())
    model = build_scene(source, form="adaptive")
    actor = read_policy(model, trained).eval().requires_grad_(False)
    if (
        info["kind"] != "g1-ball-response-inverse"
        or info["court_sha256"] != file_sha256(source)
        or info["checkpoint_sha256"] != actor.source_sha256
        or info["versions"]["mujoco"] != mj.__version__
        or actor.stance_near is None
        or actor.support_feedback is None
    ):
        raise ValueError("Expected a matching three-decision G1 policy")
    inverse_policy(model, trained, actor, info)
    onset = START if "foot_load" in info else grip.STANCE
    output.mkdir(parents=True, exist_ok=False)
    values = scan(source, actor, workers, full=True)
    result = details(values, onset)
    archive = output / "loads.npz"
    np.savez(archive, values=values, profiles=np.array(domains(full=True)))
    write_json(
        output / "summary.json",
        dict(
            kind="g1-foot-load-grid",
            seed=CHECK_SEED,
            dt=DT,
            fields=FIELDS,
            start_tick=grip.START,
            stop_exclusive=END,
            onset=onset,
            versions={"mujoco": mj.__version__},
            court_sha256=info["court_sha256"],
            checkpoint_sha256=actor.source_sha256,
            data_sha256=file_sha256(archive),
            **result,
        ),
    )
    print({k: v for k, v in result.items() if k != "failures"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trained", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    evaluate(**vars(parser.parse_args()))
