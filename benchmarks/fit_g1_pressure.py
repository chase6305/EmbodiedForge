"""Calibrate the G1 shooting fingers while keeping the guide hand loaded.

Use the same extended nominal checkpoint throughout. Each stage scores the
previous stage on a deterministic selection of reset corners, mines hard
cases, and differentiates the full delayed releases. The previous inverse
is kept for warm-up only. Recalibrate the inverse before export.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from fit_g1_contact import Adjustment, _batch, _solve, _worlds_map
from g1_pressure_trials import PROFILES, RESET_SEED, SENSOR_SEED, training_cases

from embodiedforge.basketball.motion import contract
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

REGULARIZATION = (7.0, 8.5, 11.5, 15.0, 10.5, 11.5, 14.0, 16.5, 18.0, 21.0)
STEPS = (1, 1, 1, 1, 2, 1, 1, 2, 2, 1)


def fit(source, initial, output, stage, workers, previous=None, share_graphs=False):
    """Write a complete intermediate checkpoint for each accepted stage."""
    import torch

    torch.set_num_threads(1)
    if workers < 1 or not 1 <= stage <= len(STEPS):
        raise ValueError("Invalid pressure training stage or worker count")
    if (stage == 1) != (previous is None):
        raise ValueError("Supply the preceding pressure checkpoint after stage one")
    model = build_scene(source, form="adaptive")
    base = read_policy(model, initial).requires_grad_(False)
    if not base.calibrated_rubber or base.ball_response is not None:
        raise ValueError("Fit pressure on a calibrated nominal release")
    actor = read_policy(model, previous or initial).requires_grad_(False)
    if previous is not None:
        run = json.loads((previous / "run.json").read_bytes())
        if (
            run.get("kind") != "g1-push-pressure"
            or run["stage"] != stage - 1
            or run["initial_sha256"] != base.source_sha256
            or run["checkpoint_sha256"] != actor.source_sha256
            or run["court_sha256"] != file_sha256(source)
        ):
            raise ValueError("Mismatched preceding pressure checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    profiles, settings = training_cases(source, base, actor, stage, workers)
    batches = [
        replace(
            _batch(actor, source, p, i, "taper", settings=setting),
            targets=setting[0],
            pressure=stage,
        )
        for i, (p, setting) in enumerate(zip(profiles, settings, strict=True))
    ]
    cases = output / "cases.npz"
    np.savez(
        cases,
        targets=np.stack([s[0] for s in settings]),
        offsets=np.stack([s[1] for s in settings]),
        delay=np.stack([s[2] for s in settings]),
        profiles=np.asarray(profiles),
    )
    features = np.vstack([b.features for b in batches])
    adjust = Adjustment(actor, model, len(features), "taper")
    adjust.margin, adjust.soft_limit, adjust.band = (
        0.0115,
        0.020,
        (0.00036 if stage == 10 else 0.0011),
    )
    adjust.regularizer *= REGULARIZATION[stage - 1]
    history = []
    with _worlds_map(
        source,
        profiles,
        batches,
        actor.pulses.numpy(),
        workers,
        share_graphs=share_graphs,
    ) as evaluate:
        for stats in _solve(adjust, features, evaluate, STEPS[stage - 1]):
            print(json.dumps(stats, allow_nan=False), flush=True)
            history.append(stats)
    if len(history) != STEPS[stage - 1]:
        raise ArithmeticError("Pressure calibration did not complete all steps")
    path = output / "checkpoint.json"
    write_json(path, checkpoint(actor, model))
    write_json(
        output / "run.json",
        dict(
            share_graphs=share_graphs,
            kind="g1-push-pressure",
            stage=stage,
            initial_sha256=base.source_sha256,
            previous_sha256=actor.source_sha256,
            court_sha256=file_sha256(source),
            contract=contract(model),
            checkpoint_sha256=file_sha256(path),
            cases_sha256=file_sha256(cases),
            history=history,
            command_bounds=actor.command_margin(model),
            training_corners=PROFILES[stage - 1],
            sensor_seed=SENSOR_SEED,
            reset_seed=RESET_SEED,
        ),
    )


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for name in ("source", "initial", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--stage", required=True, type=int, choices=range(1, len(STEPS) + 1)
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--previous", type=Path)
    fit(**vars(parser.parse_args()))
