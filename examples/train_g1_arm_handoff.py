"""Train a G1 arm handoff from a full rubber-hand stress run.

Use --previous pointing to the experiment containing the parent entry.
--data holds the new regular and stress collections. Optionally provide
both prior collections to compare the union of the hardest arena shots.
A deployment is trained and exported before collecting validation data.
"""

import argparse
from pathlib import Path

from train_g1_distal import reviews
from train_g1_relaxed import run_steps
from train_g1_response import integration_pass, release_checks


def pipeline(
    previous,
    output,
    data,
    *,
    workers=1,
    physics="mujoco",
    boundary=False,
    videos=False,
    previous_data=None,
    previous_stress_data=None,
    rebalance=False,
    substeps=False,
    wrist_reserve=False,
):
    if wrist_reserve and not substeps:
        raise ValueError("Wrist reserve requires --substeps")
    if workers < 1:
        raise ValueError("Choose a positive number of workers")
    if (previous_data is None) != (previous_stress_data is None):
        raise ValueError("Supply both previous collections for paired trials")
    regular, stress = data / "regular", data / "stress"
    if previous_data is not None:
        sources = (regular, stress, previous_data, previous_stress_data)
        if len({p.resolve() for p in sources}) != len(sources):
            raise ValueError("Keep all four pickup collections in separate directories")
        if videos and previous.parent.resolve() != output.parent.resolve():
            raise ValueError("Paired videos refer to the previous run by sibling name")
    if previous.resolve() == output.resolve():
        raise ValueError("Use a fresh directory for arm training")
    initial, base, entry = previous / "entry", output / "base", output / "entry"
    pool = ["--workers", workers]
    mode = ["--rebalance"] if rebalance else []
    yield "arms", ["fit_g1_arm_handoff.py", initial, base / "train", *mode, *pool]
    yield (
        "base-export",
        [
            "export",
            "--g1",
            initial / "deploy/court.xml",
            "--checkpoint",
            base / "train",
            "--output",
            base / "deploy",
        ],
    )

    def collect(validation):
        for folder, total, reserved, label, args in (
            (regular, 17, (4, 15, 16), "", []),
            (stress, 12, (9, 10, 11), "stress-", ["--stress"]),
        ):
            for shard in range(total):
                if (shard in reserved) == validation:
                    yield (
                        f"{label}collect-{shard:02d}",
                        [
                            "g1_rubber_trials.py",
                            base / "deploy",
                            folder,
                            "--start",
                            shard,
                            "--shards",
                            1,
                            *args,
                            *pool,
                        ],
                    )

    yield from collect(False)
    for stage in ("aim", "refined", "robust", "entry"):
        yield (
            ("entry-fit" if stage == "entry" else stage),
            [
                "fit_g1_arm_release.py",
                output,
                data,
                stage,
                *pool,
            ],
        )
    # Both controllers use the same court and identical reset. In particular
    # there is no new geometry and no need for --compare-lifts.
    yield from release_checks(
        "entry", initial, entry, workers, physics, boundary, arm_transfer=True
    )
    yield from collect(True)
    yield from reviews(
        output,
        regular,
        workers,
        videos,
        stress_data=stress,
        robust=True,
        initial=initial,
    )
    if previous_data is not None:
        yield (
            "matched",
            [
                "compare_g1_distal_policy.py",
                previous,
                output,
                previous_data,
                previous_stress_data,
                output / "matched",
                "--current-data",
                data,
            ],
        )
        if videos:
            yield (
                "comparison",
                [
                    "render_g1_distal_comparison.py",
                    output,
                    previous.name,
                    entry / "comparison",
                ],
            )

    if substeps:
        yield from integration_pass(
            entry,
            workers,
            boundary=boundary,
            release=True,
            stance=True,
            videos=videos,
            arm_handoff=True,
            wrist_reserve=wrist_reserve,
            trials=data / "integration",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "output", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--previous-data", type=Path)
    parser.add_argument("--previous-stress-data", type=Path)
    parser.add_argument("--g1", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    parser.add_argument(
        "--boundary", action="store_true", help="Include the 12,288 edge cases"
    )
    parser.add_argument("--videos", action="store_true")
    parser.add_argument(
        "--rebalance",
        action="store_true",
        help="Refine the two-finger load on a previously calibrated arm handoff",
    )
    parser.add_argument(
        "--substeps",
        action="store_true",
        help="Train and audit a separate policy for 1 ms and 0.5 ms solver steps at 500 Hz control",
    )
    parser.add_argument(
        "--wrist-reserve",
        action="store_true",
        help="Fit right wrist yaw after release and before stance on the refined solver clocks",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--until")
    options = parser.parse_args()
    try:
        steps = list(
            pipeline(
                options.previous,
                options.output,
                options.data,
                previous_data=options.previous_data,
                previous_stress_data=options.previous_stress_data,
                workers=options.workers,
                physics=options.physics,
                boundary=options.boundary,
                videos=options.videos,
                rebalance=options.rebalance,
                substeps=options.substeps,
                wrist_reserve=options.wrist_reserve,
            )
        )
    except ValueError as exc:
        parser.error(str(exc))
    run_steps(parser, options, steps)


if __name__ == "__main__":
    main()
