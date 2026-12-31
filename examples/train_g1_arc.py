"""Reproduce the G1 Arc simulation controller from the previous release.

Pass the extracted g1-follow-20261224 directory to --previous. This recipe
uses its two calibrated checkpoints and its collision-only XML. It trains
the hand motion and feedback, exports two CPU schedules, and checks both
observation paths. Pass --initial-guard to reuse the archived pre-footing
calibration. Omit it to refit every stage. Add --refine-wrist to train
and evaluate a second follow-through with a smaller projected finger
drop. --hold includes that stage, keeps the guide arm high and trains
the return to flat feet. --spin includes --hold and adds a conditional
high-backspin release. --jitter adds a delayed high-noise correction
on the same hold and can be combined with --spin. --near extends
--jitter with a separate short-range fit. --reach includes --spin and
--near, then fits the long-range forecast on MuJoCo and checks the
complete controller. --dry-run prints the equivalent CLI calls.
Each stage uses a new directory.
"""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path


def recipe(
    previous,
    out,
    physics,
    threads,
    *,
    initial_guard=None,
    refine_wrist=False,
    hold=False,
    spin=False,
    jitter=False,
    near=False,
    reach=False,
):
    spin = spin or reach
    near = near or reach
    jitter = jitter or near
    hold = hold or spin or jitter
    base = previous / "bundle"
    xml = base / "court.xml"
    fast = previous / "training" / "fast"
    delayed = previous / "training" / "delayed"

    def fit(name, operation, parent, workers, *args):
        options = ["--bundle", parent, "--threads", min(threads, workers)]
        if operation != "calibrate-plan":
            options.extend(["--g1", xml, "--physics", physics])
        return name, [operation, *options, *args, "--output", out / name]

    def export(name, recovery, steering, *flags):
        return name, [
            "export",
            "--g1",
            xml,
            "--checkpoint",
            fast,
            "--delayed-checkpoint",
            delayed,
            "--recovery",
            out / recovery,
            "--steering",
            steering,
            *flags,
            "--output",
            out / name,
        ]

    # The first tracking pass learns the grip and continuation from the
    # original guide-arm return. The final wrist is fitted independently.
    yield fit("guide", "fit-follow", base, 2, "--updates", 240)
    yield export("guide-deploy", "guide", base)
    yield fit(
        "tracking",
        "fit-steering",
        out / "guide-deploy",
        6,
        "--track-release",
        "--updates",
        58,
        "--seed",
        2041728,
    )
    yield fit("flick", "fit-follow", base, 3, "--quick-wrist", "--updates", 240)

    # Repeat the arm effort calibration after fitting the leg support.
    # The effort labels depend on the complete deployed command sequence.
    for suffix, recovery, target in (
        ("flick", "flick", "wide-bundle"),
        ("anchor", "anchored", "aim-anchor"),
    ):
        first = "tracked-" + suffix
        guard = "guarded-" + suffix
        adapt = "adapt-" + suffix
        wide = "wide" if suffix == "flick" else "wide-anchor"
        # The archived first guard is specific to the original wrist motion.
        # Export verifies the recovery, parent and individual graph hashes.
        # Recalibrate after fitting the legs even if using that checkpoint.
        if suffix == "flick" and initial_guard is not None:
            calibration = initial_guard
        else:
            yield export(first, recovery, out / "tracking")
            yield fit(
                guard,
                "fit-steering",
                out / first,
                6,
                "--guard-release",
                "--seed",
                70126045,
                "--updates",
                64,
            )
            calibration = out / guard
        yield export(adapt, recovery, calibration, "--adaptive-inputs")
        yield fit(
            wide,
            "fit-steering",
            out / adapt,
            4,
            "--wide-aim",
            "--seed",
            145322,
            "--updates",
            144,
        )
        yield export(target, recovery, out / wide)
        if suffix == "flick":
            yield fit(
                "anchored",
                "fit-footing",
                out / target,
                3,
                "--updates",
                52,
                "--seed",
                831265,
            )

    yield fit(
        "plan-anchor",
        "calibrate-plan",
        out / "aim-anchor",
        4,
        "--batches",
        144,
        "--seed",
        731450,
    )
    yield export("anchor-bundle", "anchored", out / "plan-anchor")
    yield fit(
        "trim",
        "fit-trim",
        out / "anchor-bundle",
        4,
        "--seed",
        53637928,
        "--batches",
        336,
        "--updates",
        72,
    )
    yield export("trim-bundle", "anchored", out / "trim")
    yield fit(
        "range",
        "fit-range",
        out / "trim-bundle",
        4,
        "--seed",
        12461930,
        45169714,
        53921766,
        "--batches",
        720,
        "--updates",
        48,
    )
    yield export("deploy", "anchored", out / "range")
    yield export("deploy-split", "anchored", out / "range", "--split-final")
    yield from _evaluate(out, "deploy-split")
    if refine_wrist or hold:
        yield fit(
            "soft",
            "fit-wrist",
            out / "deploy",
            3,
            "--updates",
            72,
            "--seed",
            6617291,
        )
        yield export(
            "deploy-soft",
            "anchored",
            out / "range",
            "--split-final",
            "--wrist",
            out / "soft",
        )
        yield from _evaluate(out, "deploy-soft", prefix="soft-")
    if hold:
        yield fit("hold", "fit-hold", out / "deploy-soft", 2, "--updates", 240)
        yield export(
            "deploy-hold",
            "anchored",
            out / "range",
            "--split-final",
            "--wrist",
            out / "hold",
        )
        yield from _evaluate(out, "deploy-hold", prefix="hold-")
    if spin:
        yield fit("spin", "fit-spin", out / "deploy-hold", 2)
        yield export(
            "deploy-spin",
            "anchored",
            out / "range",
            "--split-final",
            "--wrist",
            out / "hold",
            "--spin",
            out / "spin",
        )
        yield from _evaluate(out, "deploy-spin", prefix="spin-")
    if jitter:
        yield fit("jitter", "fit-jitter", out / "deploy-hold", 2)
        name = "combined" if spin else "jitter"
        if near:
            yield fit(
                "near",
                "fit-jitter",
                out / "deploy-hold",
                2,
                "--extend",
                out / "jitter",
                "--samples",
                49152,
                "--seed",
                82405323,
            )
            name = "final" if spin else "near"
        yield export(
            f"deploy-{name}",
            "anchored",
            out / "range",
            "--split-final",
            "--wrist",
            out / "hold",
            "--jitter",
            out / ("near" if near else "jitter"),
            *(("--spin", out / "spin") if spin else ()),
        )
        yield from _evaluate(out, f"deploy-{name}", prefix=f"{name}-")
    if reach:
        # The forecast is a supervised calibration on the deployed v2 policy.
        # It uses the same stream sampling code as the benchmark.
        yield (
            "forecast",
            [
                "calibrate_g1_reach.py",
                "--bundle",
                out / "deploy-final",
                "--output",
                out / "forecast",
            ],
        )
        yield export(
            "deploy-guarded",
            "anchored",
            out / "range",
            "--split-final",
            "--wrist",
            out / "hold",
            "--jitter",
            out / "forecast",
            "--spin",
            out / "spin",
        )
        yield from _evaluate(out, "deploy-guarded", prefix="guarded-")


def _evaluate(out, controller, *, prefix=""):
    bundle = out / controller
    for mode, flags in (("eval", []), ("joints", ["--encoder-only"])):
        name = prefix + mode
        yield (
            name,
            [
                "evaluate",
                "--bundle",
                bundle,
                "--trials",
                0,
                "--record",
                "--court",
                "arena",
                *flags,
                "--output",
                out / name,
            ],
        )
        yield "audit-" + name, ["audit", "--bundle", bundle, "--evaluation", out / name]


def _command(command):
    if command[0] == "calibrate_g1_reach.py":
        # Both the checkout and the extracted experiment are self-contained.
        here = Path(__file__).resolve().parent
        script = here / "evidence" / command[0]
        if not script.is_file():
            script = here.parent / "benchmarks" / command[0]
        if not script.is_file():
            raise FileNotFoundError("The --reach recipe needs calibrate_g1_reach.py")
        return [sys.executable, str(script), *map(str, command[1:])]
    return [sys.executable, "-m", "embodiedforge", "basketball", *map(str, command)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    p.add_argument("--threads", type=int, default=1, help="maximum CPU workers")
    p.add_argument(
        "--initial-guard",
        type=Path,
        help="reuse the archived training/guarded-flick steering directory before fitting the legs",
    )
    p.add_argument(
        "--refine-wrist",
        action="store_true",
        help="also fit, export and check the gentler follow-through after the base run",
    )
    p.add_argument(
        "--hold",
        action="store_true",
        help="also train and check both arms and the heel landing after --refine-wrist",
    )
    p.add_argument(
        "--spin",
        action="store_true",
        help="also train and evaluate conditional backspin after --hold",
    )
    p.add_argument(
        "--jitter",
        action="store_true",
        help="fit high-noise compensation on --hold, optionally with --spin",
    )
    p.add_argument(
        "--near",
        action="store_true",
        help="extend --jitter with a short-range, off-axis correction",
    )
    p.add_argument(
        "--reach",
        action="store_true",
        help="include --spin and --near, then calibrate the negative-yaw forecast",
    )
    p.add_argument("--start", help="begin at this stage using existing parents")
    p.add_argument("--until", help="stop after this stage")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.threads < 1:
        p.error("Use a positive worker limit")
    steps = list(
        recipe(
            args.previous,
            args.output,
            args.physics,
            args.threads,
            initial_guard=args.initial_guard,
            refine_wrist=args.refine_wrist,
            hold=args.hold,
            spin=args.spin,
            jitter=args.jitter,
            near=args.near,
            reach=args.reach,
        )
    )
    names = [name for name, _ in steps]
    start, end = args.start or names[0], args.until or names[-1]
    if start not in names or end not in names or names.index(start) > names.index(end):
        p.error("Choose ordered stages from " + ", ".join(names))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS", "RAYON"):
        env[key + "_NUM_THREADS"] = "1"
    for name, command in steps[names.index(start) : names.index(end) + 1]:
        call = _command(command)
        print(f"# {name}", shlex.join(call), sep="\n", flush=True)
        if not args.dry_run:
            subprocess.run(call, env=env, check=True)


if __name__ == "__main__":
    main()
