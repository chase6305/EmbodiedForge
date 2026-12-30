"""Train and audit the G1 shot after fitting its distal contact shapes.

Use a previous middle-pad entry with train, deploy, arena and distal.
--samples is the distal audit of the earlier motion used to fit geometry.
All contact and flight labels are recollected on the new court. Use --data
to place the larger native samples outside the deployment directory.
"""

import argparse
from pathlib import Path

from train_g1_relaxed import run_steps
from train_g1_response import release_checks


def pipeline(
    previous,
    samples,
    output,
    data,
    *,
    workers=1,
    physics="mujoco",
    boundary=False,
    videos=False,
    rubber_hand=False,
    stress_data=None,
    robust=False,
):
    if workers < 1:
        raise ValueError("At least one worker is required")
    if robust and stress_data is None:
        raise ValueError("Robust calibration requires an independent stress collection")
    if stress_data is not None and (
        not rubber_hand or stress_data.resolve() == data.resolve()
    ):
        raise ValueError("Choose a separate stress directory for the full rubber hand")
    base, apg = output / "base", output / "apg"
    first, second = output / "aim", output / "refined"
    entry = output / "entry"
    pool = ["--workers", workers]
    yield (
        "geometry",
        [
            "fit_g1_distal_capsules.py",
            previous,
            samples,
            base / "train",
            "--validation",
            previous / "distal",
            *(["--rubber-hand"] if rubber_hand else []),
        ],
    )
    if rubber_hand:
        # Rebuild the two hands independently of the transfer checkpoint.
        # The offline package verifies both certificates against each other.
        yield "certificate", ["g1_rubber_geometry.py", output / "geometry"]
    yield (
        "base-export",
        [
            "export",
            "--g1",
            base / "train/court.xml",
            "--checkpoint",
            base / "train",
            "--output",
            base / "deploy",
        ],
    )
    for shard in range(17):
        yield (
            f"collect-{shard:02d}",
            [
                "g1_rubber_trials.py" if rubber_hand else "g1_distal_trials.py",
                base / "deploy",
                data,
                "--start",
                shard,
                "--shards",
                1,
                *pool,
            ],
        )
    if stress_data is not None:
        for shard in range(12):
            yield (
                f"stress-collect-{shard:02d}",
                [
                    "g1_rubber_trials.py",
                    base / "deploy",
                    stress_data,
                    "--stress",
                    "--start",
                    shard,
                    "--shards",
                    1,
                    *pool,
                ],
            )
    learn = ["fit_g1_distal_policy.py", base, data]
    yield "contact", [*learn, apg, *pool]
    flags = [*pool, "--calibrate", apg]
    yield "aim", [*learn, first, *flags]
    flags += ["--refine", first]
    yield "refine", [*learn, second, *flags]
    flags += ["--entry", second]
    if robust:
        flags += ["--stress-data", stress_data]
        yield "robust", [*learn, output / "robust", *flags, "--fit-robust"]
        flags += ["--robust", output / "robust"]
    yield "entry-fit", [*learn, entry / "train", *flags]
    yield from release_checks(
        "entry", base, entry, workers, physics, boundary, compare_lifts_to=previous
    )
    yield from reviews(
        output, data, workers, videos, stress_data=stress_data, robust=robust
    )


def reviews(output, data, workers, videos, *, stress_data, robust, initial=None):
    """Measure the final court and render the matching calibration history."""
    entry = output / "entry"
    pool = ["--workers", workers]
    yield (
        "validate",
        ["audit_g1_distal_policy.py", output, data, output / "validation", *pool],
    )
    if stress_data is not None:
        yield (
            "validate-stress",
            [
                "audit_g1_distal_policy.py",
                output,
                stress_data,
                output / "stress_validation",
                "--stress",
                *pool,
            ],
        )
    yield "points", ["audit_g1_contact_mesh.py", entry / "arena", entry / "points"]
    yield "distal", ["audit_g1_distal_surfaces.py", entry, entry / "distal"]
    yield "balance", ["audit_g1_ball_balance.py", entry, entry / "balance"]
    if videos:
        yield (
            "clean",
            [
                "render_g1_training.py",
                entry,
                entry / "train",
                entry / "clean",
                "--paired-hands",
            ],
        )
        yield "forces", ["render_g1_balance.py", entry, entry / "forces"]
        yield (
            "shapes",
            [
                "render_g1_contact_shapes.py",
                entry,
                entry / "shapes",
                "--spot",
                5,
                "--transfer",
            ],
        )

        yield "section", ["render_g1_contact_section.py", entry, entry / "section"]
        yield "inside", ["render_g1_inside.py", entry, entry / "inside"]
        yield "finger-roll", ["render_g1_finger_roll.py", entry, entry / "finger_roll"]
        yield (
            "history",
            [
                "record_g1_distal_policy.py",
                output,
                data,
                entry / "history",
                *(["--stress-data", stress_data] if robust else []),
                *(["--initial", initial] if initial is not None else []),
            ],
        )
        yield (
            "training",
            [
                "render_g1_distal_policy.py",
                output,
                entry / "history",
                entry / "training",
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "samples", "output", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    parser.add_argument("--g1", type=Path)
    parser.add_argument(
        "--boundary", action="store_true", help="Include the 12,288 edge cases"
    )
    parser.add_argument("--videos", action="store_true")
    parser.add_argument(
        "--rubber-hand",
        action="store_true",
        help="Fit and certify both complete rubber hands before recollecting on the new court",
    )
    parser.add_argument(
        "--stress-data",
        type=Path,
        help="Also collect and validate high-mass, high-delay profiles on the full rubber court",
    )
    parser.add_argument(
        "--robust",
        action="store_true",
        help="Calibrate the aim and entry APG on high-delay training profiles as well",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--until")
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("Choose a positive worker count")
    steps = list(
        pipeline(
            options.previous,
            options.samples,
            options.output,
            options.data,
            workers=options.workers,
            physics=options.physics,
            boundary=options.boundary,
            videos=options.videos,
            rubber_hand=options.rubber_hand,
            stress_data=options.stress_data,
            robust=options.robust,
        )
    )
    run_steps(parser, options, steps)


if __name__ == "__main__":
    main()
