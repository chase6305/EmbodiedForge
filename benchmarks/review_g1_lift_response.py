"""Measure the lift fit on held-out motions and select repeatable film cases.

The reference for each case is the same drive, reset and lag on the
nominal ball. No observations from that reference enter the early policy.
Shot commands are outside this audit. Errors are 3D centre distances and
speed-vector differences at the end of the lift, before the first throw
command takes effect.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from g1_ball_trials import SHOTS, adjusted, load_trials
from g1_lift_readout import expand, load_weights

from embodiedforge.basketball import grip_history as grip
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def stages(folder, source):
    info = json.loads((folder / "run.json").read_bytes())
    if (
        info["court_sha256"] != file_sha256(source)
        or info["lift_sha256"] != file_sha256(folder / "lift.npz")
        or info["timing"] != grip.lift_contract()
        or len(info["stages"]) != 3
    ):
        raise ValueError("Expected matching three-stage pickup training")
    final = load_weights(folder / "lift.npz")
    readout = {k: final[k] for k in ("center", "projection")}
    snapshots = []
    for i, stage in enumerate(info["stages"]):
        path = folder / f"nodes-{i}.npy"
        if stage["sha256"] != file_sha256(path):
            raise ValueError(f"Modified pickup snapshot {i}")
        snapshots.append(expand(np.load(path, allow_pickle=False), readout))
    np.testing.assert_array_equal(snapshots[-1]["waves"], final["waves"])
    return info, snapshots


def errors(rows, nominal):
    difference = rows["state"] - nominal
    return np.stack(
        [
            1000 * np.linalg.norm(difference[..., span], axis=-1)
            for span in (slice(37, 40), slice(79, 82))
        ],
        axis=-1,
    )


def statistics(scores):
    return {
        "pairs": len(scores),
        "closer": int(np.count_nonzero(scores[:, -1, 0] < scores[:, 0, 0])),
        "farther": int(np.count_nonzero(scores[:, -1, 0] > scores[:, 0, 0])),
        "mm_p50_p95_p99_max": np.percentile(
            scores[:, :, 0], [50, 95, 99, 100], axis=0
        ).T.tolist(),
        "mm_s_p50_p95_p99_max": np.percentile(
            scores[:, :, 1], [50, 95, 99, 100], axis=0
        ).T.tolist(),
    }


def select(scores, radius):
    selected = {}
    for label, sign in (("smaller", -1), ("larger", 1)):
        group = np.flatnonzero(radius * sign > 1)
        if len(group):
            selected[label] = group[scores[group, 0, 0].argmax()]
    group = np.flatnonzero(abs(radius) > 1)
    if len(group):
        selected["largest_change_against"] = group[
            (scores[group, -1, 0] - scores[group, 0, 0]).argmax()
        ]
    return selected


def review(source, trials, trained, output, workers=1):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    data, provenance = load_trials(trials, source)
    info, snapshots = stages(trained, source)
    if info["pairs_sha256"] != provenance["pairs_sha256"]:
        raise ValueError("Validation split belongs to another fit")
    cut = provenance["training_profiles"]
    valid = data[cut:]
    output.mkdir(exist_ok=False, parents=True)

    def measure(index):
        old = data[index]
        nominal = old["nominal_state"]
        results = [errors(old, nominal)]
        for weights in snapshots:
            new = adjusted(source, index, old, weights)
            results.append(errors(new, nominal))
        return np.stack(results, axis=1)

    scores = np.empty((len(valid), SHOTS, len(snapshots) + 1, 2))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(valid), 64):
            stop = min(start + 64, len(valid))
            scores[start:stop] = list(pool.map(measure, range(cut + start, cut + stop)))
            if not start or stop % 256 == 0 or stop == len(valid):
                print(f"paired validation {stop}/{len(valid)}", flush=True)

    path = output / "validation.npy"
    np.save(path, scores)
    flat = scores.reshape(-1, len(snapshots) + 1, 2)
    rows = valid.reshape(-1)
    radius = rows["shift"][:, 0]
    groups = {}
    for name, mask in (
        ("all", np.ones(len(rows), dtype=bool)),
        ("over_1_mm", abs(radius) > 1),
        ("smaller", radius < -1),
        ("larger", radius > 1),
        ("same_radius", radius == 0),
    ):
        if mask.any():
            groups[name] = statistics(flat[mask])
    cases = {}
    for name, i in select(flat, radius).items():
        trial = rows[i]
        cases[name] = dict(
            profile=int(cut + i // SHOTS),
            shot=int(i % SHOTS),
            dynamic=trial["dynamic"].tolist(),
            offset=trial["offset"].tolist(),
            lag=int(trial["lag"]),
            change=trial["shift"].tolist(),
            early_means=trial["angles"][: grip.EARLY_WIDTH].tolist(),
            errors=flat[i].tolist(),
        )
    write_json(
        output / "run.json",
        dict(
            scores_sha256=file_sha256(path),
            lift_sha256=info["lift_sha256"],
            pairs_sha256=info["pairs_sha256"],
            court_sha256=info["court_sha256"],
            fit_sha256=file_sha256(trained / "run.json"),
            timing=grip.lift_contract(),
            groups=groups,
            cases=cases,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trials", "trained", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    review(**vars(parser.parse_args()))
