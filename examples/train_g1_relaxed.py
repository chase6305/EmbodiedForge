"""Continue the G1 free-start shot with a relaxed catch and finger feedback.

Use --previous for a directory containing the earlier train/checkpoint.json
and deploy/manifest.json. The plant output of train_g1_fingertips.py with
--arm-effort provides both. All training directories under --output are new.
--videos needs the original G1 visuals. --boundary adds the complete
24,576-shot paired test. Use --dry-run to inspect commands before training.

--cradle continues from a completed relaxed experiment instead. In that
mode --previous contains pad, attune and final. The published lift is
included in the package. --fit-pickup can reproduce the three offline fits
in a new directory and include those training stages in the films.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def pipeline(
    output,
    previous,
    workers=1,
    physics="mujoco",
    videos=False,
    boundary=False,
    cradle=False,
    fit_pickup=False,
):
    """Keep each calibration and physical fit at an explicit checkpoint boundary."""
    if workers < 1:
        raise ValueError("Use a positive number of workers")
    if fit_pickup and not cradle:
        raise ValueError("--fit-pickup requires --cradle")
    if cradle:
        prior = output / "receive"
        final = output / "cradle"
        world = ["--g1", prior / "court.xml"]
        if fit_pickup:
            yield (
                "pickup-fit",
                [
                    "fit_g1_cradle.py",
                    previous / "pad/court.xml",
                    output / "fit",
                    "--workers",
                    workers,
                ],
            )
        yield (
            "receive",
            [
                "prepare_g1_relaxed.py",
                "--initial",
                previous / "attune",
                "--output",
                prior,
                "--threads",
                min(workers, 6),
                "--cradle",
            ],
        )
        previous = previous / "final"
    else:
        prior = output / "start"
        world = ["--g1", prior / "court.xml"]
        final = output / "final"
        yield (
            "start",
            [
                "prepare_g1_relaxed.py",
                "--initial",
                previous / "train",
                "--output",
                prior,
                "--threads",
                min(workers, 5),
            ],
        )

    def calibrate(name, feedback=0, *extra):
        nonlocal prior
        dest = final / "train" if name == "residual" else output / name
        args = [
            "train",
            *world,
            "--initial",
            prior,
            "--output",
            dest,
            "--form",
            "adaptive",
            "--vary-drives",
            "--snapshots",
            "--physics",
            physics,
            "--threads",
            1 if name == "pressure" else workers,
            "--aim-updates",
            0,
            "--feedback-updates",
            feedback,
            "--robust-updates",
            0,
            *extra,
        ]
        prior = dest
        return name, args

    def fit(stage, updates, name):
        nonlocal prior
        src, prior = prior, output / name
        return name, [
            "fit_g1_contact.py",
            *world,
            "--initial",
            src,
            "--output",
            prior,
            "--stage",
            stage,
            "--updates",
            updates,
            "--workers",
            workers,
        ]

    if cradle:
        yield calibrate("cbias", 2)
        yield fit("ease", 14, "cpress")
        yield calibrate("cfix", 2)
        yield fit("taper", 15, "ctaper")
        yield calibrate("caim", 2)
    else:
        yield calibrate("encoder", 2)
        yield calibrate("pressure", 0, "--arm-effort-updates", 50)

        for stage, updates, dest, calibration, steps in (
            ("share", 14, "sharing", "retarget", 3),
            ("transition", 22, "transition", "align", 2),
            ("reach", 16, "reach", "distance", 2),
            ("support", 18, "support", "guide", 2),
            ("balance", 16, "balance", "aim", 2),
            ("entry", 10, "entry", "high", 2),
            ("spacing", 7, "spacing", "air", 2),
        ):
            yield fit(stage, updates, dest)
            yield calibrate(calibration, steps)

        # Preserve the launch for a matched encoder deviation when switching
        # materials. The marker and physical contract change at this boundary.
        yield (
            "pad",
            [
                "prepare_g1_relaxed.py",
                "--initial",
                prior,
                "--output",
                output / "pad",
                "--smooth",
            ],
        )
        prior = output / "pad"
        world = ["--g1", prior / "court.xml"]
        yield calibrate("touch", 2)
        yield fit("ease", 12, "ease")
        yield calibrate("steady", 2)
        yield fit("taper", 13, "taper")
        yield calibrate("attune", 2)
    yield calibrate(
        "residual", 0, "--residual-epochs", 240, "--residual-profiles", 8192
    )
    bundle, arena = final / "deploy", final / "arena"
    yield "export", ["export", *world, "--checkpoint", prior, "--output", bundle]
    yield (
        "arena",
        [
            "evaluate",
            "--bundle",
            bundle,
            "--court",
            "arena",
            "--trials",
            0,
            "--record",
            "--output",
            arena,
        ],
    )
    yield (
        "audit",
        [
            "audit",
            "--bundle",
            bundle,
            "--evaluation",
            arena,
            "--physics",
            physics,
            "--threads",
            min(workers, 16) if physics == "mjbatch" else 1,
        ],
    )
    yield (
        "gradcheck",
        [
            "gradcheck",
            *world,
            "--checkpoint",
            prior,
            "--sweep",
            "--physics",
            physics,
            "--threads",
            workers,
        ],
    )

    def compare(name, seed, count, *extra):
        return name, [
            "evaluate_g1_drive_transfer.py",
            previous / "deploy",
            bundle,
            final / name,
            "--compare-lifts",
            "--seed",
            seed,
            "--count",
            count,
            "--workers",
            workers,
            *extra,
        ]

    yield compare("recheck", 985126763, 1024, "--hand-mesh")
    yield compare("holdout", 735184529, 1024, "--hand-mesh")
    yield (
        "phases",
        [
            "audit_g1_contact_phases.py",
            bundle,
            final / "holdout",
            final / "phases.json",
            "--workers",
            workers,
            "--patch-rays",
        ],
    )
    yield "points", ["audit_g1_contact_mesh.py", arena, final / "points"]
    if boundary:
        yield compare("boundary", 643527901, 24576, "--response", "boundary")
        yield (
            "steps",
            [
                "audit_g1_release_step.py",
                previous / "deploy",
                bundle,
                final / "steps",
                "--count",
                256,
                "--half",
                60,
                "--seed",
                98529733,
                "--workers",
                workers,
            ],
        )
    if videos:
        history = final / "history"
        if cradle:
            earlier = ("cbias", "cpress", "cfix", "ctaper", "caim")
            indices = (0, 2, 16, 18, 33, 35, 36, 40, 49)
            yield (
                "cradle",
                [
                    "render_g1_cradle.py",
                    "--previous",
                    previous,
                    "--current",
                    final,
                    "--output",
                    final / "cradle",
                ],
            )
            if fit_pickup:
                yield (
                    "pickup",
                    [
                        "render_g1_pickup_progress.py",
                        previous / "deploy/court.xml",
                        output / "fit",
                        final / "pickup",
                    ],
                )
        else:
            earlier = ("touch", "ease", "steady", "taper", "attune")
            indices = (0, 2, 14, 16, 29, 31, 32, 36, 45)
            yield "lift", ["render_g1_lift.py", "--output", final / "lift", "--smooth"]
        yield (
            "history",
            [
                "record_g1_training.py",
                prior,
                history,
                *world,
                "--earlier",
                *(output / name for name in earlier),
                "--workers",
                workers,
                "--keep",
                *indices,
            ],
        )
        yield (
            "training",
            [
                "render_g1_progress.py",
                history,
                final / "training",
                "--indices",
                *indices,
                "--precision-run",
                prior,
                "--every-tick",
            ],
        )
        yield (
            "clean",
            ["render_g1_training.py", final, history, final / "clean", "--clean"],
        )
        yield "section", ["render_g1_contact_section.py", final, final / "section"]
        yield (
            "shapes",
            ["render_g1_contact_shapes.py", final, final / "shapes", "--spot", 5],
        )


def command(args):
    """Build subprocess arguments without shell expansion."""
    operation, *flags = args
    if operation.endswith(".py"):
        script = BENCH / operation
        if not script.is_file():
            raise FileNotFoundError(script)
        return [sys.executable, str(script), *map(str, flags)]
    return [sys.executable, "-m", "embodiedforge", "basketball", *map(str, args)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--g1", type=Path, help="Original mjlab G1 XML with meshes")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    parser.add_argument("--videos", action="store_true")
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument(
        "--cradle",
        action="store_true",
        help="Continue from a progressive rubber experiment",
    )
    parser.add_argument(
        "--fit-pickup",
        action="store_true",
        help="Reproduce the saved pickup control fits",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--start", help="First stage to run, inclusive")
    parser.add_argument("--until", help="Last stage to run, inclusive")
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("Use a positive worker count")
    if options.fit_pickup and not options.cradle:
        parser.error("--fit-pickup requires --cradle")
    steps = list(
        pipeline(
            options.output,
            options.previous,
            options.workers,
            options.physics,
            options.videos,
            options.boundary,
            options.cradle,
            options.fit_pickup,
        )
    )
    run_steps(parser, options, steps)


def run_steps(parser, options, steps):
    """Select a contiguous part of a calibration pipeline and run it serially."""
    names = [name for name, _ in steps]
    start, end = options.start or names[0], options.until or names[-1]
    if start not in names or end not in names or names.index(start) > names.index(end):
        parser.error("Choose ordered stages from " + ", ".join(names))
    env = os.environ.copy()
    for pool in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "RAYON"):
        env[pool + "_NUM_THREADS"] = "1"
    if options.g1:
        env["EMBODIEDFORGE_G1_XML"] = str(options.g1.resolve())
    for name, args in steps[names.index(start) : names.index(end) + 1]:
        call = command(args)
        print(f"# {name}", shlex.join(call), sep="\n", flush=True)
        if not options.dry_run:
            subprocess.run(call, env=env, check=True)


if __name__ == "__main__":
    main()
