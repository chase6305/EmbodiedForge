"""Train and audit the G1 shot with geometry fitted to the rubber hands.

Run from a checkout with the original G1 visuals available. Use --dry-run
for the CLI sequence, --balance to begin at a previously fitted near-range
checkpoint, or --start / --until to rerun part of a local experiment.
Training uses MuJoCo unless --physics mjbatch is explicitly selected. The
feedback fits and ONNX evaluation always use native MuJoCo. --videos adds
two training views, a transparent hand contact view and a clean arena film.
--free-start continues from the held shot to a gravity-driven catch.
--wrist includes that stage, refines the right wrist and recalibrates aim.
--arm-effort also trains a sibling policy with both arms and a longer support
horizon. The two calibrated branches use the same 8192 profiles and 160 epochs.
A final near-range pass only changes leg targets after the ball has left.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def pipeline(
    output,
    *,
    balance=None,
    workers=1,
    physics="mujoco",
    videos=False,
    free_start=False,
    wrist=False,
    arm_effort=False,
):
    """Yield stage names and argument lists. Outputs are new directories."""
    prior = None
    world = []

    def fit(name, dest, limit=1, *extra, aim=0, feedback=0, robust=0, drives=True):
        nonlocal prior
        args = [
            "train",
            *world,
            "--form",
            "adaptive",
            "--physics",
            physics,
            "--threads",
            min(limit, workers),
            "--snapshots",
            "--aim-updates",
            aim,
            "--feedback-updates",
            feedback,
            "--robust-updates",
            robust,
        ]
        if prior is not None:
            args.extend(("--initial", prior))
        if drives:
            args.append("--vary-drives")
        prior = output / dest
        return name, [*args, *extra, "--output", prior]

    def deploy(folder, *, transfer=False):
        key = folder.name + ("-transfer" if transfer else "")
        bundle = folder / ("base" if transfer else "deploy")
        checkpoint = folder / ("fit" if transfer else "train")
        arena = folder / ("transfer" if transfer else "arena")
        yield (
            key + "-export",
            ["export", *world, "--checkpoint", checkpoint, "--output", bundle],
        )
        yield (
            key + "-arena",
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

    can_compare_hands = balance is None or all(
        (output / folder / "deploy/manifest.json").is_file()
        for folder in ("balance", "guide")
    )
    if balance is None:
        yield fit("aim", "arc/train", 4, aim=25, feedback=3, robust=2)
        yield fit("stance", "final/train", 1, "--stance-updates", 22, drives=False)
        yield fit("push", "push/train", 4, "--share-load", feedback=3, robust=2)
        yield fit("sensor", "grip/train", 3, "--stance-updates", 39)
        yield fit("release", "release/pressure", 1, "--release-updates", 72)
        yield fit("feedback", "release/physical", 5, feedback=3, robust=3)
        yield fit(
            "calibrate",
            "guide/calibration",
            6,
            "--residual-epochs",
            100,
            "--residual-profiles",
            3072,
        )
        yield fit("guide", "guide/train", 1, "--guide-updates", 60)
        yield fit("balance", "balance/train", 1, "--near-stance-updates", 52)
        balance = prior
        if arm_effort:
            for folder in ("guide", "balance"):
                yield from deploy(output / folder)
    surface, steady = output / "surface", output / "steady"
    prior = surface / "fit"
    yield (
        "geometry",
        ["calibrate_g1_fingertips.py", "--initial", balance, "--output", prior],
    )
    world = ["--g1", prior / "court.xml"]
    yield fit("pressure", "surface/pressure", 1, "--release-updates", 64)
    yield fit("physical", "surface/physical", 5, feedback=3, robust=3)
    yield fit(
        "residual",
        "surface/calibration",
        6,
        "--residual-epochs",
        120,
        "--residual-profiles",
        4096,
    )
    yield fit("withdraw", "surface/train", 1, "--guide-updates", 60)
    yield fit("steady", "steady/train", 1, "--stance-updates", 54)
    for folder in (surface, steady):
        yield from deploy(folder)
    yield (
        "audit",
        [
            "audit",
            "--bundle",
            steady / "deploy",
            "--evaluation",
            steady / "arena",
            "--physics",
            physics,
            "--threads",
            workers,
        ],
    )
    yield (
        "gradcheck",
        [
            "gradcheck",
            *world,
            "--checkpoint",
            steady / "train",
            "--sweep",
            "--physics",
            physics,
            "--threads",
            workers,
        ],
    )
    yield (
        "holdout",
        [
            "evaluate_g1_drive_transfer.py",
            surface / "deploy",
            steady / "deploy",
            steady / "holdout",
            "--post-release",
            "--hand-mesh",
            "--seed",
            806178983,
            "--count",
            1024,
            "--workers",
            workers,
        ],
    )
    yield (
        "phases",
        [
            "audit_g1_contact_phases.py",
            steady / "deploy",
            steady / "holdout",
            steady / "phases-holdout.json",
            "--workers",
            workers,
        ],
    )
    if videos:
        history = output / "recordings"
        yield (
            "history",
            [
                "record_g1_training.py",
                surface / "train",
                history,
                *world,
                "--earlier",
                surface / "pressure",
                surface / "physical",
                surface / "calibration",
                "--workers",
                workers,
            ],
        )
        yield (
            "film",
            [
                "render_g1_training.py",
                surface,
                history,
                surface / "film",
                "--hand-checkpoints",
            ],
        )
        yield (
            "grid",
            [
                "render_g1_progress.py",
                history,
                surface / "progress",
                "--precision-run",
                surface / "train",
                "--indices",
            ],
        )
        yield (
            "points",
            ["audit_g1_contact_mesh.py", steady / "arena", steady / "points"],
        )
        yield (
            "shapes",
            ["render_g1_contact_shapes.py", steady, steady / "shapes", "--spot", 12],
        )
        yield (
            "final-history",
            [
                "record_g1_training.py",
                steady / "train",
                steady / "progress",
                *world,
                "--workers",
                workers,
                "--keep",
            ],
        )
        yield (
            "clean",
            [
                "render_g1_training.py",
                steady,
                steady / "progress",
                steady / "clean",
                "--clean",
            ],
        )

    if not (free_start or wrist or arm_effort):
        return
    settle, catch, ready = (output / key for key in ("settle", "catch", "ready"))
    opening = settle / "opening.json"
    yield (
        "opening",
        ["fit_g1_free_start.py", opening, "--threads", 1, "--physics", physics],
    )
    prior = settle / "fit"
    yield (
        "rebase",
        [
            "prepare_g1_free_start.py",
            "--initial",
            steady / "train",
            "--opening",
            opening,
            "--output",
            prior,
        ],
    )
    world = ["--g1", prior / "court.xml"]
    yield from deploy(settle, transfer=True)
    yield (
        "approach",
        [
            "audit_g1_free_start.py",
            steady / "deploy",
            settle / "base",
            settle / "approach",
            "--workers",
            workers,
        ],
    )
    yield fit("settle-feedback", "settle/physical", 5, feedback=3, robust=3)
    calibration = ["--residual-epochs", 120, "--residual-profiles", 4096]
    yield fit("settle-calibrate", "settle/calibration", 7, *calibration)
    yield fit("settle-guide", "settle/train", 1, "--guide-updates", 60)
    yield from deploy(settle)
    yield fit("catch-release", "catch/pressure", 1, "--release-updates", 80)
    yield fit("catch-calibrate", "catch/train", 7, *calibration)
    yield from deploy(catch)
    yield fit("ready-stance", "ready/train", 1, "--stance-updates", 54)
    yield from deploy(ready)
    yield from free_start_checks(settle, catch, ready, workers, physics)
    if videos:
        yield from free_start_films(settle, catch, ready, workers)
    if not (wrist or arm_effort):
        return
    arm = output / "wrist"
    yield fit("wrist-torque", "wrist/train", 1, "--wrist-updates", 110)
    yield from deploy(arm)
    yield from verify_actor(arm, physics)
    yield from drive_checks(ready, arm, workers)
    if videos:
        yield (
            "wrist-history",
            [
                "record_g1_training.py",
                arm / "train",
                arm / "progress",
                *world,
                "--workers",
                workers,
                "--keep",
            ],
        )
        yield "wrist-film", ["render_g1_wrist.py", arm, ready, arm / "film"]
    recalibrate = ["--residual-epochs", 160, "--residual-profiles", 8192]
    aimed = output / "aimed"
    yield fit("aimed-fit", "aimed/train", 6, *recalibrate)
    yield from deploy(aimed)
    yield from verify_actor(aimed, physics)
    yield from drive_checks(arm, aimed, workers)
    if videos:
        yield from calibrated_films(aimed, workers, world)
    if not arm_effort:
        return
    # Branch at identical wrist weights, before either aim calibration.
    prior = arm / "train"
    arms, power = output / "arms", output / "power"
    yield fit("arms-fit", "arms/train", 1, "--arm-effort-updates", 160)
    yield from deploy(arms)
    yield fit("power-fit", "power/train", 6, *recalibrate)
    yield from deploy(power)
    yield from verify_actor(power, physics)
    yield from drive_checks(aimed, power, workers)
    pair = ["evaluate_g1_drive_transfer.py", aimed / "deploy", power / "deploy"]
    yield (
        "power-blind",
        [
            *pair,
            power / "blind",
            "--seed",
            48197137,
            "--count",
            1024,
            "--workers",
            workers,
        ],
    )
    for mode in ("fast", "slow"):
        yield (
            "power-blind-" + mode,
            [
                *pair,
                power / ("blind-" + mode),
                "--seed",
                90264379,
                "--count",
                256,
                "--workers",
                workers,
                "--response",
                mode,
                "--torque-scale",
                0.90,
            ],
        )
    if can_compare_hands:
        yield from patch_checks(output, workers, videos)
    if videos:
        yield from calibrated_films(power, workers, world, earlier=arms / "train")
        yield (
            "power-effort",
            ["render_g1_wrist.py", power, aimed, power / "effort", "--paired"],
        )
        # The standalone viewer embeds the visual asset attribution and licenses.
        if (output / "notices").is_dir():
            yield (
                "power-inspect",
                [
                    "review_g1_training.py",
                    output,
                    power / "inspect",
                    "--free-start",
                    "power",
                ],
            )

    plant = output / "plant"
    yield fit("plant-fit", "plant/train", 1, "--near-stance-updates", 52)
    yield from deploy(plant)
    yield from verify_actor(plant, physics)
    yield from plant_checks(output, workers, world, videos)


def plant_checks(output, workers, world, videos):
    """Test the new stance on the original failure group and fresh trials."""
    root = output / "plant"
    previous = output / "power/deploy"
    for name, seed, count, flags in (
        ("recheck", 48197137, 1024, []),
        ("holdout", 985126763, 1024, ["--hand-mesh"]),
        ("reduced", 85291, 256, ["--torque-scale", 0.9]),
        ("fast", 90264379, 256, ["--torque-scale", 0.9, "--response", "fast"]),
        ("slow", 90264379, 256, ["--torque-scale", 0.9, "--response", "slow"]),
    ):
        yield (
            "plant-" + name,
            [
                "evaluate_g1_drive_transfer.py",
                previous,
                root / "deploy",
                root / name,
                "--post-release",
                "--seed",
                seed,
                "--count",
                count,
                "--workers",
                workers,
                *flags,
            ],
        )
    yield from contact_checks(root, workers)
    if videos:
        yield (
            "plant-history",
            [
                "record_g1_training.py",
                root / "train",
                root / "progress",
                *world,
                "--workers",
                workers,
                "--keep",
            ],
        )
        yield (
            "plant-clean",
            [
                "render_g1_training.py",
                root,
                root / "progress",
                root / "clean",
                "--clean",
            ],
        )
        yield (
            "plant-feet",
            [
                "render_g1_support.py",
                root,
                previous,
                root / "feet",
                "--training",
                "--report-name",
                "recheck",
                "--indices",
            ],
        )
        if (output / "notices").is_dir():
            yield (
                "plant-support",
                [
                    "review_g1_training.py",
                    output,
                    root / "support",
                    "--stance",
                    "--plant",
                    "--indices",
                ],
            )


def patch_checks(root, workers, videos):
    """Measure two independently verified simulations with the same input draws."""
    original = root / "balance"
    power = root / "power"
    yield (
        "balance-padmatch",
        [
            "evaluate_g1_drive_transfer.py",
            root / "guide/deploy",
            original / "deploy",
            original / "padmatch",
            "--seed",
            64156231,
            "--count",
            512,
            "--workers",
            workers,
            "--hand-mesh",
        ],
    )
    for folder, name in ((original, "padmatch"), (power, "matched")):
        yield (
            folder.name + "-rays",
            [
                "audit_g1_contact_phases.py",
                folder / "deploy",
                folder / name,
                folder / f"phases-{name}.json",
                "--workers",
                workers,
                "--patch-rays",
            ],
        )
    yield "power-patches", ["compare_g1_hands.py", root, power / "patches", "--patches"]
    if videos:
        yield (
            "power-section",
            [
                "render_g1_fingertip_fit.py",
                root,
                power / "section",
                "--patches",
                "right:ring",
                "right:little",
                "left:index",
                "right:index",
            ],
        )


def calibrated_films(folder, workers, world, *, earlier=None):
    history = folder / "recordings"
    yield (
        folder.name + "-history",
        [
            "record_g1_training.py",
            folder / "train",
            history,
            *world,
            "--workers",
            workers,
            *(["--earlier", earlier] if earlier else []),
        ],
    )
    yield (
        folder.name + "-grid",
        [
            "render_g1_progress.py",
            history,
            folder / "progress",
            "--precision-run",
            folder / "train",
            "--indices",
            *([0, 1, 2, 5, 8, 10] if earlier is None else []),
        ],
    )
    if earlier:
        yield (
            "power-clean",
            ["render_g1_training.py", folder, history, folder / "clean", "--clean"],
        )


def verify_actor(folder, physics):
    bundle = folder / "deploy"
    backend = ["--physics", physics, "--threads", 1]
    yield (
        folder.name + "-audit",
        ["audit", "--bundle", bundle, "--evaluation", folder / "arena", *backend],
    )
    yield (
        folder.name + "-gradient",
        [
            "gradcheck",
            "--g1",
            bundle / "court.xml",
            "--checkpoint",
            folder / "train",
            "--sweep",
            *backend,
        ],
    )
    yield (
        folder.name + "-drives",
        [
            "evaluate",
            "--bundle",
            bundle,
            "--seed",
            703505,
            "--trials",
            32,
            "--encoder-only",
            "--drives",
            "--output",
            folder / "drives",
        ],
    )


def drive_checks(previous, folder, workers):
    """Rerun under the same actuator variations. These refinements affect the throw."""
    pair = ["evaluate_g1_drive_transfer.py", previous / "deploy", folder / "deploy"]
    for name, seed, count, flags in (
        ("matched", 64156231, 512, ["--hand-mesh"]),
        ("slow", 37136, 128, ["--response", "slow"]),
        ("fast", 37136, 128, ["--response", "fast"]),
        ("holdout", 806169133, 1024, ["--hand-mesh"]),
    ):
        yield (
            folder.name + "-" + name,
            [
                *pair,
                folder / name,
                "--seed",
                seed,
                "--count",
                count,
                *flags,
                "--workers",
                workers,
            ],
        )
    for suffix, count in (("", 256), ("-fast", 128), ("-slow", 128)):
        yield (
            folder.name + "-reduced" + suffix,
            [
                *pair,
                folder / ("reduced" + suffix),
                "--seed",
                85291,
                "--count",
                count,
                "--torque-scale",
                0.90,
                *(["--response", suffix[1:]] if suffix else []),
                "--workers",
                workers,
            ],
        )
    yield from contact_checks(folder, workers)


def contact_checks(folder, workers):
    yield (
        folder.name + "-points",
        ["audit_g1_contact_mesh.py", folder / "arena", folder / "points"],
    )
    yield (
        folder.name + "-phases",
        [
            "audit_g1_contact_phases.py",
            folder / "deploy",
            folder / "holdout",
            folder / "phases-holdout.json",
            "--workers",
            workers,
            *(["--patch-rays"] if folder.name in ("power", "plant") else []),
        ],
    )


def free_start_checks(settle, catch, ready, workers, physics):
    """Repeat the common trial stream and then run an independent holdout."""
    bundle = ready / "deploy"
    yield from verify_actor(ready, physics)
    parallel = ["--workers", workers]
    for folder, previous in (
        (settle, settle / "base"),
        (catch, settle / "deploy"),
        (ready, catch / "deploy"),
    ):
        pair = ["evaluate_g1_drive_transfer.py", previous, folder / "deploy"]
        flags = [*parallel, *(["--post-release"] if folder == ready else [])]
        yield (
            folder.name + "-matched",
            [
                *pair,
                folder / "matched",
                "--seed",
                64156231,
                "--count",
                512,
                "--hand-mesh",
                *flags,
            ],
        )
        for response in ("slow", "fast"):
            yield (
                folder.name + "-" + response,
                [
                    *pair,
                    folder / response,
                    "--seed",
                    37136,
                    "--count",
                    128,
                    "--response",
                    response,
                    *flags,
                ],
            )
    yield (
        "ready-holdout",
        [
            "evaluate_g1_drive_transfer.py",
            catch / "deploy",
            bundle,
            ready / "holdout",
            "--seed",
            806169133,
            "--count",
            1024,
            "--post-release",
            "--hand-mesh",
            *parallel,
        ],
    )
    for folder in (settle, catch):
        yield (
            folder.name + "-points",
            ["audit_g1_contact_mesh.py", folder / "arena", folder / "points"],
        )
    yield from contact_checks(ready, workers)


def free_start_films(settle, catch, ready, workers):
    history = catch / "recordings"
    source = ["--g1", settle / "fit/court.xml", "--workers", workers]
    yield "settle-contact", ["render_g1_free_start.py", settle, settle / "contact"]
    yield (
        "catch-history",
        [
            "record_g1_training.py",
            catch / "train",
            history,
            *source,
            "--earlier",
            settle / "physical",
            settle / "calibration",
            settle / "train",
            catch / "pressure",
        ],
    )
    yield (
        "catch-grid",
        [
            "render_g1_progress.py",
            history,
            catch / "progress",
            "--precision-run",
            catch / "train",
            "--indices",
        ],
    )
    yield (
        "catch-film",
        ["render_g1_training.py", catch, history, catch / "film", "--hand-checkpoints"],
    )
    yield (
        "ready-shapes",
        ["render_g1_contact_shapes.py", ready, ready / "shapes", "--spot", 5],
    )
    yield (
        "ready-feet",
        [
            "render_g1_support.py",
            ready,
            catch / "deploy",
            ready / "feet",
            "--report-name",
            "holdout",
            "--indices",
        ],
    )
    yield (
        "ready-history",
        [
            "record_g1_training.py",
            ready / "train",
            ready / "progress",
            *source,
            "--keep",
        ],
    )
    yield (
        "ready-clean",
        [
            "render_g1_training.py",
            ready,
            ready / "progress",
            ready / "clean",
            "--clean",
        ],
    )


def catch_highlights(progress):
    """Show the pressure update's initial regression as well as its recovery."""
    rows = progress["snapshots"]
    indices = {}
    for row in rows:
        indices.setdefault(row["stage"], []).append(row["index"])
    release = indices["drive-release"]
    guide = indices["drive-guide"][-1]
    residual = indices["drive-residual"]
    return sorted(
        {
            0,
            indices["drive-feedback"][0],
            indices["drive-robust"][-1],
            max(i for i in residual if i < guide),
            guide,
            release[0],
            release[-1],
            residual[-1],
        }
    )


def highlights(progress):
    """Keep stage boundaries even if the optimizer stopped at a different step."""
    stages = {}
    for row in progress["snapshots"]:
        stages.setdefault(row["stage"], []).append(row["index"])
    pressure = stages["drive-release"]
    residual = stages["drive-residual"]
    return sorted(
        {
            0,
            pressure[(len(pressure) - 1) // 2],
            pressure[-1],
            stages["drive-feedback"][0],
            stages["drive-robust"][-1],
            residual[(len(residual) - 1) // 2],
            residual[-1],
            stages["drive-guide"][-1],
        }
    )


def restored_support(path):
    """Only show cases in which post-release tuning actually restored contact."""
    indices = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            a, b = row["previous"], row["current"]
            if a["foot_min_n"] == 0 and b["foot_min_n"] > 0 and b["motion_valid"]:
                indices.append(i)
            if len(indices) == 2:
                break
    return indices


def command(step, args, output, dry_run):
    operation, *flags = args
    if step == "power-grid":
        progress = output / "power/recordings/progress.json"
        if dry_run and not progress.exists():
            indices = [0, 1, 2, 6, 7, 8, 12, 16]
        else:
            entries = json.loads(progress.read_bytes())["snapshots"]
            arms = [t["index"] for t in entries if t["stage"] == "drive-arm-effort"]
            aim = [t["index"] for t in entries if t["stage"] == "drive-residual"]
            indices = sorted(
                {
                    0,
                    arms[0],
                    max(
                        arms[1:-1] or arms,
                        key=lambda i: entries[i]["summary"]["mean_radial_cm"],
                    ),
                    arms[-1],
                    aim[0],
                    aim[1],
                    aim[len(aim) // 2],
                    aim[-1],
                }
            )
        flags.extend(indices)
    if step in ("plant-feet", "plant-support"):
        path = output / "plant/recheck/pairs.jsonl"
        indices = [636] if dry_run and not path.exists() else restored_support(path)[:1]
        if not indices:
            return None
        flags.extend(indices)
    if step == "ready-feet":
        path = output / "ready/holdout/pairs.jsonl"
        indices = (
            [352, 736] if dry_run and not path.exists() else restored_support(path)
        )
        if not indices:
            return None
        flags.extend(indices)
    if step in ("catch-film", "catch-grid"):
        progress = output / "catch/recordings/progress.json"
        if dry_run and not progress.exists():
            indices = [0, 1, 6, 14, 20, 21, 26, 34]
        else:
            indices = catch_highlights(json.loads(progress.read_bytes()))
        flags.extend(indices)
    if step in ("film", "grid"):
        # A dry run before training uses the published checkpoint indices.
        progress = output / "recordings/progress.json"
        if dry_run and not progress.exists():
            indices = [0, 2, 4, 5, 10, 14, 18, 23]
        else:
            indices = highlights(json.loads(progress.read_bytes()))
        flags.extend(indices)
    if operation.endswith(".py"):
        script = BENCH / operation
        if not script.is_file():
            raise FileNotFoundError(script)
        return [sys.executable, str(script), *map(str, flags)]
    return [
        sys.executable,
        "-m",
        "embodiedforge",
        "basketball",
        operation,
        *map(str, flags),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--balance",
        type=Path,
        help="Original-court checkpoint after near-stance training",
    )
    parser.add_argument(
        "--g1", type=Path, help="Original mjlab G1 XML with visual meshes"
    )
    parser.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum CPU workers per stage"
    )
    parser.add_argument("--videos", action="store_true")
    parser.add_argument(
        "--free-start",
        action="store_true",
        help="Fit a contact-free reset, retrain launch feedback and tune support after release",
    )
    parser.add_argument(
        "--wrist",
        action="store_true",
        help="Include the free start, refine right wrist torque and verify both drive tests",
    )
    parser.add_argument(
        "--arm-effort",
        action="store_true",
        help="Compare calibrated wrist and two-arm policies at nominal and reduced torque",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--start", help="First stage (inclusive)")
    parser.add_argument("--until", help="Last stage (inclusive)")
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("Use a positive worker count")
    steps = list(
        pipeline(
            options.output,
            balance=options.balance,
            physics=options.physics,
            workers=options.workers,
            videos=options.videos,
            free_start=options.free_start,
            wrist=options.wrist,
            arm_effort=options.arm_effort,
        )
    )
    names = [k for k, _ in steps]
    start, end = options.start or names[0], options.until or names[-1]
    if start not in names or end not in names or names.index(start) > names.index(end):
        parser.error("Choose ordered stages from " + ", ".join(names))
    env = os.environ.copy()
    if options.g1:
        env["EMBODIEDFORGE_G1_XML"] = str(options.g1.resolve())
    for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "RAYON"):
        env[key + "_NUM_THREADS"] = "1"
    for stage, args in steps[names.index(start) : names.index(end) + 1]:
        call = command(stage, args, options.output, options.dry_run)
        if call is None:
            print(
                f"# {stage} skipped because no support was lost and recovered",
                flush=True,
            )
            continue
        print(f"# {stage}", shlex.join(call), sep="\n", flush=True)
        if not options.dry_run:
            subprocess.run(call, env=env, check=True)


if __name__ == "__main__":
    main()
