"""Pack G1 motions, train and evaluate using Motphys' dedicated Uni-SuperMimic SDK."""

import argparse
import json
import subprocess
from pathlib import Path

from .runtime.artifacts import write_json
from .runtime.environment import child_environment
from .runtime.process import run_process, sdk_package_path
from .runtime.records import managed_run, run_identity
from .supermimic_run import positive_float, positive_int
from .workflows.supermimic_source import source_identity

REVISION = "25065f6e9b877fac683ecb1498e579c79edd119b"
ROBOT_XML = "tasks/g1_super_mimic/src/unisupermimic_g1/assets/robots/g1/supermimic.xml"
WORKER = Path(__file__).parent / "workflows" / "uni_supermimic_worker.py"


def run_sdk(options, output, record):
    root = Path(options["root"])
    record["source"] = source_identity(
        root,
        REVISION,
        ["uv.lock", "pyproject.toml", "tasks/g1_super_mimic/pyproject.toml"],
        generated_files=[ROBOT_XML],
    )
    env = child_environment(root / ".venv")
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    options["sdk_revision"] = record["source"]["revision"]
    options["robot_xml_sha256"] = record["source"]["generated_files"][ROBOT_XML]
    sdk_package_path(output)
    config = output / "options.json"
    write_json(config, options)
    run_process(
        [
            str(root / ".venv/bin/python"),
            "-I",
            "-X",
            "faulthandler",
            str(WORKER.resolve()),
            str(config),
        ],
        cwd=root,
        env=env,
        log_path=output / "command.log",
    )
    return json.loads((output / "result.json").read_text())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--root",
        type=Path,
        default=Path(".cache/external/uni-supermimic"),
        help="Pinned checkout containing the locked .venv",
    )
    common.add_argument("--output", required=True, type=Path, help="New run directory")
    pack = commands.add_parser("pack", parents=[common], help="Pack 50 Hz G1 NPZ clips")
    pack.add_argument("--motions", required=True, type=Path)
    pack.add_argument(
        "--include",
        metavar="GLOB",
        action="append",
        default=[],
        help="Select NPZ filenames matching any specified pattern (repeatable)",
    )
    pack.add_argument(
        "--exclude",
        metavar="GLOB",
        action="append",
        default=[],
        help="Exclude matching NPZ filenames before augmentation (repeatable)",
    )
    pack.add_argument(
        "--recovery-windows",
        action="store_true",
        help="Include contiguous training windows around low or tilted pelvis poses",
    )
    pack.add_argument(
        "--mirror",
        action="store_true",
        help="Include a sagittally reflected copy of each G1 training clip",
    )
    train = commands.add_parser(
        "train", parents=[common], help="Train or resume the G1 learner"
    )
    train.add_argument(
        "--iterations", type=positive_int, help="Cumulative iteration target"
    )
    train.add_argument(
        "--hours",
        type=positive_float,
        help="Training budget, checked after each checkpoint",
    )
    train.add_argument("--checkpoint-every", type=positive_int)
    train.add_argument(
        "--keep-checkpoints",
        type=positive_int,
        help="Keep this run's N newest numbered policies (default: 3 for timed runs, all otherwise)",
    )
    train.add_argument(
        "--actor",
        choices=("mlp", "mlp-compact", "joint"),
        help="Policy architecture (default: mlp)",
    )
    train.add_argument(
        "--lr-decay-iters",
        type=positive_int,
        help="Number of updates in the SDK's cosine learning rate schedule",
    )
    train.add_argument(
        "--curriculum",
        choices=("standard", "coverage-frontier", "exam-rewind"),
        help="Training clip selection (default: standard)",
    )
    train.add_argument(
        "--practice-from-eval",
        type=Path,
        help="On resume, rehearse the lead-in to failures of this checkpoint on its training library",
    )
    train.add_argument(
        "--practice-fraction",
        type=float,
        help="Fraction of resets near measured failures (0 disables, default 0.125 with a new evaluation)",
    )
    train.add_argument("--profile", choices=("standard", "smoke"))
    train.add_argument("--backend", choices=("mjwarp", "mujoco", "motrix"))
    train.add_argument("--num-envs", type=positive_int)
    train.add_argument("--seed", type=int)
    inputs = train.add_mutually_exclusive_group()
    inputs.add_argument(
        "--library",
        type=Path,
        help="Compact .pt library (default: upstream LAFAN1 CSVs)",
    )
    inputs.add_argument(
        "--resume", type=Path, help="Full last.pt with its run_config.json"
    )
    evaluate = commands.add_parser(
        "eval", parents=[common], help="Evaluate all clips from frame zero"
    )
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument(
        "--failure-details",
        action="store_true",
        help="Record simulated and reference pelvis height and tilt at hard termination",
    )
    evaluate.add_argument(
        "--failure-history",
        type=positive_int,
        metavar="STEPS",
        help="Include up to this many pre-reset pelvis measurements per failure",
    )
    evaluate.add_argument(
        "--library", type=Path, help="Evaluate a separate compact G1 motion library"
    )
    evaluate.add_argument("--num-envs", type=positive_int)
    evaluate.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Evaluation reset and Torch seed (default: 0)",
    )
    evaluate.add_argument("--backend", choices=("mjwarp", "mujoco", "motrix"))
    export = commands.add_parser(
        "export", parents=[common], help="Save the deployed G1 policy for inference"
    )
    export.add_argument("--checkpoint", required=True, type=Path)
    export.add_argument(
        "--average-from",
        type=positive_int,
        metavar="ITERATION",
        help="Average deployed weights with earlier numbered checkpoints in the same run, starting at this iteration",
    )
    compare = commands.add_parser(
        "compare", help="Compare two completed evaluations clip by clip"
    )
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "train":
        if (
            args.practice_from_eval is not None or args.practice_fraction is not None
        ) and args.resume is None:
            parser.error("Failure practice settings require --resume")
        if args.practice_fraction is not None and not 0 <= args.practice_fraction <= 1:
            parser.error("--practice-fraction must be a finite value in [0, 1]")
    if args.action == "eval" and not 0 <= args.seed < 2**63:
        parser.error("Evaluation --seed must be between 0 and 2^63 - 1")
    if (
        args.action == "train"
        and args.resume
        and any(
            value is not None
            for value in (
                args.profile,
                args.actor,
                args.lr_decay_iters,
                args.curriculum,
                args.backend,
                args.num_envs,
                args.seed,
            )
        )
    ):
        parser.error(
            "Resume restores the recorded model, optimizer, backend, seed and curriculum."
        )
    options = {
        k: str(v.expanduser().resolve()) if isinstance(v, Path) else v
        for k, v in vars(args).items()
    }
    output = Path(options["output"])
    try:
        output.mkdir(parents=True, exist_ok=False)
        with managed_run(
            output, run_identity("uni-supermimic", args.action, "G1")
        ) as record:
            if args.action == "compare":
                from .workflows.uni_supermimic_comparison import paired_comparison

                record.update(
                    baseline=options["baseline"], candidate=options["candidate"]
                )
                result = paired_comparison(
                    Path(options["baseline"]), Path(options["candidate"])
                )
                write_json(output / "result.json", result)
            else:
                result = run_sdk(options, output, record)
            record["result"] = "result.json"
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in result.items()
                        if k
                        not in (
                            "failed",
                            "failure_details",
                            "per_clip",
                            "recovery_windows",
                            "reference_steps",
                            "per_clip_step_delta",
                        )
                    },
                    indent=2,
                )
            )
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Uni-SuperMimic: {error}\n")
