"""Continue the sensor-driven pickup through a frozen reference throw.

The nominal twin supplies the *same* 84 queued arm commands for both
worlds during fitting. Only the 80 pickup commands are variable. At
deployment the real shot will be determined by the second encoder readout.
The two post-pickup residuals here measure sensitivity, not hit rates.
"""

import argparse
from pathlib import Path

import numpy as np
from fit_g1_lift_feedback import ensemble, minimize
from g1_lift_readout import expand
from review_g1_lift_response import stages

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

UPDATES = (10, 10, 8)


def fit(source, pickup, teacher, output, workers, updates=UPDATES, share_graphs=False):
    if workers < 1 or len(updates) != 3 or min(updates) < 1:
        raise ValueError("Expected positive worker and update counts")
    report, snapshots = stages(pickup, source)
    prior = Deployment(teacher)
    if (
        prior.form != "adaptive"
        or prior.lift_feedback is not None
        or prior.manifest["court_sha256"] != report["court_sha256"]
    ):
        raise ValueError("Use a fixed nominal shot on the same court")
    readout = {k: snapshots[-1][k] for k in ("center", "projection")}
    nodes = np.load(pickup / "nodes-2.npy", allow_pickle=False)
    output.mkdir(parents=True, exist_ok=False)
    history = []
    for stage, count in enumerate(updates, start=3):
        reference = teacher if stage >= 4 else None
        with ensemble(
            source, stage, workers, readout, reference, share_graphs=share_graphs
        ) as evaluate:
            nodes, results = minimize(evaluate, stage, nodes, count)
        path = output / f"nodes-{stage - 3}.npy"
        np.save(path, nodes)
        history.append(dict(stage=stage, history=results, sha256=file_sha256(path)))
    final = output / "lift.npz"
    np.savez(final, **expand(nodes, readout))
    write_json(
        output / "run.json",
        dict(
            share_graphs=share_graphs,
            kind="g1-pickup-release",
            lift_sha256=file_sha256(final),
            initial_sha256=report["lift_sha256"],
            pairs_sha256=report["pairs_sha256"],
            court_sha256=report["court_sha256"],
            teacher_sha256=prior.manifest["policy_sha256"],
            timing=report["timing"],
            training_pairs=report["training_pairs"],
            updates=updates,
            stages=history,
        ),
    )


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for key in ("source", "pickup", "teacher", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, nargs=3, default=UPDATES)
    fit(**vars(parser.parse_args()))
