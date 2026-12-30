"""Fit a wrist clearance controller on the calibrated G1 finger-balance entry.

Use --previous for the finger-balance experiment, --reference for its matched
arm-handoff parent and --data for a private training cache. The same two
controllers are frozen before any evaluation, including the dev replay.
With --surface-from, reuse a completed wrist fit and its training cache
in a new output directory to refine clearance on the visible triangle meshes.
"""

import argparse
from pathlib import Path

from train_g1_relaxed import run_steps
from train_g1_response import release_checks


def pipeline(
    previous,
    reference,
    output,
    data,
    *,
    workers=1,
    physics="mujoco",
    boundary=False,
    surface_from=None,
    videos=False,
):
    if type(workers) is not int or workers < 1:
        raise ValueError("Choose a positive worker count")
    if len({d.resolve() for d in (previous, reference, output, data)}) != 4:
        raise ValueError("Separate the wrist experiment, cache and both prior runs")
    if surface_from is not None and surface_from.resolve() in {
        d.resolve() for d in (previous, reference, output, data)
    }:
        raise ValueError("Keep the original wrist experiment separate")
    initial = previous / "entry"
    estimate = output / "estimate"
    motion = output / "staged"
    pickup = output / "pickup"
    entry = output / "entry"
    train = data / "pickups"
    dev = data / "development"
    pool = ["--workers", workers]
    yield "pickups", ["g1_wrist_trials.py", initial, train, *pool]
    record = data / "launch"
    if surface_from is None:
        yield "estimate", ["fit_g1_wrist_gate.py", initial, train, estimate]
        yield "pulse", ["fit_g1_wrist.py", "pulse", initial, estimate, motion, *pool]
    else:
        yield (
            "surface",
            ["fit_g1_wrist_surface.py", initial, surface_from, record, output, *pool],
        )
        record = data / "launch-surface"
    yield (
        "calibrate",
        [
            "fit_g1_wrist.py",
            "calibrate",
            initial,
            estimate,
            train,
            motion,
            pickup / "train",
            *pool,
        ],
    )
    yield (
        "pickup-export",
        [
            "export",
            "--g1",
            initial / "deploy/court.xml",
            "--checkpoint",
            pickup / "train",
            "--output",
            pickup / "deploy",
        ],
    )
    yield (
        "launch",
        [
            "fit_g1_wrist_aim.py",
            initial,
            output,
            train,
            entry / "train",
            "--record",
            record,
            *pool,
        ],
    )
    checks = release_checks("entry", initial, entry, workers, physics, boundary)
    yield next(checks)
    yield "freeze", ["freeze_g1_wrist.py", initial, output]
    yield "dev-pickups", ["g1_wrist_trials.py", initial, dev, "--development", *pool]
    audit = ["audit_g1_wrist_feedback.py", initial, output]
    yield "development", [*audit, output / "development", "--data", dev, *pool]
    yield "validation", [*audit, output / "validation", "--reference", reference, *pool]
    yield (
        "stress",
        [
            *audit,
            output / "stress_validation",
            "--reference",
            reference,
            "--stress",
            *pool,
        ],
    )
    yield from checks
    yield "points", ["audit_g1_contact_mesh.py", entry / "arena", entry / "points"]
    if videos:
        yield (
            "training-video",
            ["render_g1_wrist_feedback.py", initial, output, entry / "training"],
        )
        yield "training-review", ["review_g1_wrist_feedback.py", initial, output]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("previous", "reference", "output", "data"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    parser.add_argument(
        "--boundary", action="store_true", help="Also run 12,288 pad-edge cases"
    )
    parser.add_argument(
        "--surface-from",
        type=Path,
        help="Frozen wrist run for the additional mesh optimization",
    )
    parser.add_argument(
        "--videos",
        action="store_true",
        help="Render the APG history and paired arena shots",
    )
    parser.add_argument("--start")
    parser.add_argument("--until")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        steps = list(
            pipeline(
                args.previous,
                args.reference,
                args.output,
                args.data,
                workers=args.workers,
                physics=args.physics,
                boundary=args.boundary,
                surface_from=args.surface_from,
                videos=args.videos,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))
    run_steps(parser, args, steps)


if __name__ == "__main__":
    main()
