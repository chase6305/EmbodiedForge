"""Lazy command dispatch for training and simulation-only deployment."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    from . import COURTS

    parser = argparse.ArgumentParser(
        prog="embodiedforge basketball", description=__doc__
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "gradcheck", help="compare the contact adjoint with native rollouts"
    )
    check.add_argument("--checkpoint", type=Path, help="check a fitted actor")
    check.add_argument(
        "--sweep",
        action="store_true",
        help="also vary distance, grip, mass and friction",
    )
    train = commands.add_parser(
        "train", help="fit a G1 joint policy by analytical policy gradients"
    )
    calibrate = commands.add_parser(
        "calibrate", help="fit the optional late release correction"
    )
    encoders = commands.add_parser(
        "fit-encoders",
        help="fit an optional controller that uses only joint angles and the hoop target",
    )
    encoders.add_argument(
        "--checkpoint", type=Path, required=True, help="calibrated shot checkpoint"
    )
    encoders.add_argument(
        "--batch", type=int, default=64, help="shots per encoder calibration setting"
    )
    encoders.add_argument("--seed", type=int, default=2480)
    encoders.add_argument(
        "--refine-delayed",
        action="store_true",
        help="calibrate a fitted overhead arm estimator for the delayed branch only",
    )
    encoders.add_argument(
        "--widen-grip",
        action="store_true",
        help="add an early placement estimate, retaining the fitted controller unless --derate",
    )
    encoders.add_argument(
        "--derate",
        action="store_true",
        help="refit encoder feedback for lower peak torques and variable arm inertia",
    )
    for cmd in (calibrate, encoders):
        cmd.add_argument(
            "--long-delays",
            action="store_true",
            help="include 6–20 ms motor delays in overhead calibration",
        )
    recovery = commands.add_parser(
        "fit-recovery",
        help="fit the overhead arm return through differentiable foot contacts",
    )
    recovery.add_argument("--checkpoint", type=Path, required=True)
    recovery.add_argument("--updates", type=int, default=100)
    follow = commands.add_parser(
        "fit-follow",
        help="use APG to lower the guide arm and smooth wrist follow-through",
    )
    follow.add_argument("--bundle", type=Path, required=True)
    follow.add_argument(
        "--high-wrist",
        action="store_true",
        help="keep the shooting wrist high and penalize torso tilt and abrupt braking",
    )
    follow.add_argument(
        "--compact-guide",
        action="store_true",
        help="keep the shooting wrist high, lower the guide arm and maintain torso clearance",
    )
    follow.add_argument(
        "--quick-wrist",
        action="store_true",
        help="advance right hand flexion with a rate penalty and the compact guide arm",
    )
    follow.add_argument(
        "--updates", type=int, default=240, help="LBFGS iterations per stage"
    )
    footing = commands.add_parser(
        "fit-footing",
        help="refine foot support after a fitted follow-through using contact APG",
    )
    footing.add_argument("--bundle", type=Path, required=True)
    footing.add_argument("--updates", type=int, default=52)
    footing.add_argument("--seed", type=int, default=831265)
    wrist = commands.add_parser(
        "fit-wrist",
        help="reduce peak downward finger rotation after the guarded release",
    )
    wrist.add_argument("--bundle", type=Path, required=True)
    wrist.add_argument("--updates", type=int, default=72)
    wrist.add_argument("--seed", type=int, default=6617291)
    hold = commands.add_parser(
        "fit-hold",
        help="refine the two-arm hold and heel landing after fit-wrist",
    )
    hold.add_argument("--bundle", type=Path, required=True)
    hold.add_argument("--updates", type=int, default=240)
    spin = commands.add_parser(
        "fit-spin",
        help="train a conditional high-backspin release from a fit-hold controller",
    )
    spin.add_argument("--bundle", type=Path, required=True)
    spin.add_argument("--updates", type=int, default=182)
    spin.add_argument(
        "--polish",
        type=int,
        default=204,
        help="max L-BFGS steps per hand-turn refinement round (0 for the original spin fit)",
    )
    spin.add_argument("--samples", type=int, default=16384)
    spin.add_argument(
        "--steady",
        type=int,
        help="L-BFGS steps per upright release round, with extended support (default 147 with aim refinement, 0 disables)",
    )
    spin.add_argument(
        "--aim-samples",
        type=int,
        help="fresh launches for the last correction (default 1.5 x samples with --polish, 0 disables)",
    )
    spin.add_argument("--seed", type=int, default=3035346)
    jitter = commands.add_parser(
        "fit-jitter",
        help="fit a delayed high-noise release on a guarded fit-hold controller",
    )
    jitter.add_argument("--bundle", type=Path, required=True)
    jitter.add_argument("--samples", type=int, default=65536)
    jitter.add_argument("--seed", type=int, default=90415831)
    jitter.add_argument(
        "--extend",
        type=Path,
        help="fit a nearby off-axis predictor onto this earlier jitter calibration",
    )
    steering = commands.add_parser(
        "fit-steering",
        help="fit load redistribution and a second aiming adjustment for overhead shots",
    )
    steering.add_argument("--bundle", type=Path, required=True)
    steering.add_argument(
        "--updates", type=int, default=55, help="APG updates per stage"
    )
    steering.add_argument("--seed", type=int, default=143990)
    refinement = steering.add_mutually_exclusive_group()
    refinement.add_argument(
        "--refine-release",
        action="store_true",
        help="fit the final adjustment and high-jitter branch on a two-stage steering bundle",
    )
    refinement.add_argument(
        "--track-release",
        action="store_true",
        help="fit phase-aware grip and four APG corrections on an adaptive steering bundle",
    )
    refinement.add_argument(
        "--guard-release",
        action="store_true",
        help="fit arm effort guards and a later APG correction on a tracking bundle",
    )
    refinement.add_argument(
        "--wide-aim",
        action="store_true",
        help="fit off-axis APG and early load feedback on an adaptive-input bundle",
    )
    plan = commands.add_parser(
        "calibrate-plan",
        help="calibrate shooting-arm effort on the complete off-axis command plan",
    )
    plan.add_argument("--bundle", type=Path, required=True)
    plan.add_argument("--threads", type=int, default=1)
    plan.add_argument("--seed", type=int, default=731450)
    plan.add_argument(
        "--batches", type=int, default=128, help="training batches of 128 native throws"
    )
    trim = commands.add_parser(
        "fit-trim",
        help="fit the final off-axis aim and foot support on a plan-guarded bundle",
    )
    trim.add_argument("--bundle", type=Path, required=True)
    trim.add_argument("--seed", type=int, default=53637928)
    trim.add_argument("--batches", type=int, default=336, help="batches of 128 throws")
    trim.add_argument(
        "--updates", type=int, default=72, help="APG iterations per stage"
    )
    reach = commands.add_parser(
        "fit-range",
        help="fit the range and arc correction on noisy off-axis throws",
    )
    reach.add_argument("--bundle", type=Path, required=True)
    reach.add_argument(
        "--seed", type=int, nargs="+", default=(12461930, 45169714, 53921766)
    )
    reach.add_argument("--batches", type=int, default=720, help="batches of 128 throws")
    reach.add_argument("--updates", type=int, default=48)
    export = commands.add_parser(
        "export", help="verify ONNX inference and package the court"
    )
    evaluate = commands.add_parser(
        "evaluate", help="replay the ONNX policy in native MuJoCo"
    )
    audit = commands.add_parser(
        "audit",
        help="repeat all 16 shots with streaming ONNX inference and check every tick",
    )
    audit.add_argument("--bundle", type=Path, required=True)
    audit.add_argument("--evaluation", type=Path, required=True)
    audit.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    audit.add_argument("--threads", type=int, default=1, help="mjbatch worker count")
    render = commands.add_parser(
        "render", help="render a verified evaluation with G1 meshes"
    )
    render.add_argument("--evaluation", type=Path, required=True)
    render.add_argument("--spot", default="R-Elbow", help="spot used for the close-up")
    render.add_argument("--width", type=int, default=1600)
    render.add_argument("--fps", type=int, default=30)
    render.add_argument("--language", choices=("zh", "en"), default="zh")
    render.add_argument(
        "--still-only", action="store_true", help="write only a single PNG"
    )
    report = commands.add_parser(
        "report", help="build an offline interactive shot report"
    )
    report.add_argument("--bundle", type=Path, required=True)
    report.add_argument("--evaluation", type=Path, required=True)
    report.add_argument(
        "--compare", type=Path, help="paired --first-pass-only evaluation"
    )
    report.add_argument(
        "--encoders", type=Path, help="paired --encoder-only evaluation with --record"
    )
    report.add_argument(
        "--film", type=Path, help="include a rendered video of the same run"
    )
    for cmd in (
        check,
        train,
        calibrate,
        encoders,
        recovery,
        follow,
        footing,
        wrist,
        hold,
        spin,
        jitter,
        steering,
        trim,
        reach,
        export,
        render,
    ):
        cmd.add_argument(
            "--g1",
            type=Path,
            help="mjlab 1.3.0 g1.xml or matching bundle/court.xml for physics (or EMBODIEDFORGE_G1_XML)",
        )
    for cmd in (check, train):
        cmd.add_argument(
            "--form",
            choices=("two-hand", "overhead", "cupped", "adaptive"),
            help="shot reference and hand geometry (default: checkpoint form or two-hand)",
        )
    for cmd in (
        check,
        train,
        calibrate,
        encoders,
        recovery,
        follow,
        footing,
        wrist,
        hold,
        spin,
        jitter,
        steering,
        trim,
        reach,
    ):
        cmd.add_argument(
            "--physics",
            choices=("mujoco", "mjbatch"),
            default="mujoco",
            help="physical launch backend. Use the mjbatch extra for native batched steps",
        )
        cmd.add_argument(
            "--threads",
            type=int,
            default=1,
            help="upper bound for mjbatch simulation and batched adjoint workers",
        )
    for cmd in (
        train,
        calibrate,
        encoders,
        recovery,
        follow,
        footing,
        wrist,
        hold,
        spin,
        jitter,
        steering,
        trim,
        reach,
        export,
        evaluate,
        plan,
        render,
        report,
    ):
        cmd.add_argument(
            "--output", type=Path, required=True, help="new output directory"
        )
    train.add_argument(
        "--aim-updates", type=int, help="aim steps (two-hand 55, overhead 18)"
    )
    train.add_argument(
        "--feedback-updates", type=int, help="grip steps (two-hand 70, overhead 12)"
    )
    train.add_argument(
        "--robust-updates", type=int, help="robustness steps (two-hand 80, overhead 16)"
    )
    train.add_argument(
        "--share-load",
        action="store_true",
        help="fit adaptive arm motion to share the push between index and middle fingers",
    )
    train.add_argument(
        "--release-updates",
        type=int,
        help="refine the adaptive push with five arm and ball profiles before feedback fitting",
    )
    train.add_argument(
        "--wrist-updates",
        type=int,
        help="reduce adaptive right wrist demand while tracking the fitted shot (default 0)",
    )
    train.add_argument(
        "--arm-effort-updates",
        type=int,
        help="reduce adaptive arm torque and track foot support after braking (default 0)",
    )
    train.add_argument(
        "--residual-epochs",
        type=int,
        help="train a final aim correction from the existing encoder and drive features",
    )
    train.add_argument(
        "--guide-updates",
        type=int,
        help="refine the left-hand withdrawal across shooting distances after aim calibration",
    )
    train.add_argument(
        "--residual-profiles",
        type=int,
        help="independent dynamics profiles for residual fitting (default 512, 28 shots each)",
    )
    train.add_argument(
        "--stance-updates",
        type=int,
        help="post-release adaptive leg updates using sole loads and gaps (default 0)",
    )
    train.add_argument(
        "--near-stance-updates",
        type=int,
        help="fit a complementary near-range leg response after the ball leaves both hands",
    )
    train.add_argument(
        "--widen-grip",
        action="store_true",
        help="train extra feedback for longitudinal ball placement up to ±5.3 mm",
    )
    train.add_argument(
        "--reserve",
        action="store_true",
        help="fine-tune waist and arm controls to reduce motor saturation",
    )
    train.add_argument(
        "--stabilize",
        action="store_true",
        help="refit overhead hand support under 3-D grip offsets or two-hand controls across friction settings",
    )
    train.add_argument(
        "--derate",
        action="store_true",
        help="reduce torque demand and, for overhead, stabilize fingertip contact across ball variants",
    )
    train.add_argument(
        "--initial", type=Path, help="initialize weights only, with a fresh optimizer"
    )
    train.add_argument(
        "--snapshots",
        action="store_true",
        help="save initial and per-log checkpoints for verified training replays",
    )
    train.add_argument(
        "--vary-drives",
        action="store_true",
        help="vary arm drives for long-range aim, grip and optional leg feedback",
    )
    calibrate.add_argument("--checkpoint", type=Path, required=True)
    calibrate.add_argument(
        "--batch", type=int, default=44, help="shots per calibration setting"
    )
    calibrate.add_argument("--seed", type=int, default=26353)
    calibrate.add_argument(
        "--drives",
        action="store_true",
        help="vary arm PD gains and use robust regression for the late controller",
    )
    calibrate.add_argument(
        "--curvature",
        action="store_true",
        help="model nonlinear distance and placement effects on late feedback",
    )
    export.add_argument(
        "--checkpoint", type=Path, required=True, help="training run or checkpoint.json"
    )
    export.add_argument(
        "--delayed-checkpoint",
        type=Path,
        help="use a second overhead calibration for slower lifts, with identical actor weights",
    )
    export.add_argument(
        "--steering",
        type=Path,
        help="attach load and aim ONNX graphs from fit-steering",
    )
    export.add_argument(
        "--adaptive-inputs",
        action="store_true",
        help="select grip and release feedback using both measured noise sources with --guard-release weights",
    )
    export.add_argument(
        "--split-final",
        action="store_true",
        help="split the final aim and effort graphs over CPU ticks 178 and 179",
    )
    export.add_argument(
        "--recovery",
        type=Path,
        help="attach an adaptive arm return or a fit-recovery, fit-follow or fit-footing result for this checkpoint",
    )
    export.add_argument(
        "--wrist",
        type=Path,
        help="apply a fit-wrist or fit-hold result to the matching unmodified base",
    )
    export.add_argument(
        "--spin",
        type=Path,
        help="attach the optional fit-spin release with its matching --wrist hold",
    )
    export.add_argument(
        "--jitter",
        type=Path,
        help="attach an optional fit-jitter calibration to its matching --wrist hold",
    )
    evaluate.add_argument("--bundle", type=Path, required=True)
    evaluate.add_argument(
        "--court",
        choices=COURTS,
        default="original",
        help="test ball-floor rebound (bounce), a physical net (net) or both (arena)",
    )
    evaluate.add_argument(
        "--trials", type=int, default=64, help="random holdout shots per scenario"
    )
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.add_argument(
        "--stress", action="store_true", help="add paired perturbation tests"
    )
    evaluate.add_argument(
        "--limits", action="store_true", help="probe beyond the training envelope"
    )
    evaluate.add_argument(
        "--cameras",
        action="store_true",
        help="test sampled and delayed ball-position measurements",
    )
    evaluate.add_argument(
        "--encoder-only",
        action="store_true",
        help="use joint angles and a fixed hoop target, without any ball measurements",
    )
    evaluate.add_argument(
        "--drives",
        action="store_true",
        help="test arm gains, motor limits, damping, inertia and mass perturbations",
    )
    evaluate.add_argument(
        "--record",
        action="store_true",
        help="save reference and ONNX trajectories for rendering and audit",
    )
    evaluate.add_argument(
        "--first-pass-only",
        action="store_true",
        help="disable both bias estimation and late feedback for comparison",
    )
    evaluate.add_argument(
        "--raw-sensors",
        action="store_true",
        help="disable bias estimation while keeping late feedback",
    )
    args = parser.parse_args(argv)
    if args.command == "gradcheck":
        from .diagnostics import gradient_check

        result = gradient_check(
            args.g1,
            physics=args.physics,
            threads=args.threads,
            checkpoint=args.checkpoint,
            sweep=args.sweep,
            form=args.form,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result["passed"]:
            raise SystemExit(1)
    elif args.command == "report":
        from .report import report as build_report

        print(
            build_report(
                args.bundle,
                args.evaluation,
                args.output,
                compare=args.compare,
                film=args.film,
                encoders=args.encoders,
            )
        )
    elif args.command == "render":
        from .render import render as make_video

        root = make_video(
            args.evaluation,
            args.output,
            args.g1,
            spot=args.spot,
            width=args.width,
            fps=args.fps,
            language=args.language,
            still_only=args.still_only,
        )
        print(root)
    elif args.command == "audit":
        from .audit import audit as verify

        result = verify(
            args.bundle, args.evaluation, physics=args.physics, threads=args.threads
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        if not result["passed"]:
            raise SystemExit(1)
    elif args.command == "train":
        from .policy import checkpoint_form
        from .training import Schedule
        from .training import train as fit

        schedule = Schedule.for_form(
            checkpoint_form(args.initial, args.form),
            aim=args.aim_updates,
            feedback=args.feedback_updates,
            robust=args.robust_updates,
            stance=args.stance_updates,
            near_stance=args.near_stance_updates,
            share_load=args.share_load,
            release=args.release_updates,
            wrist=args.wrist_updates,
            arm_effort=args.arm_effort_updates,
            residual=args.residual_epochs,
            residual_profiles=args.residual_profiles,
            guide=args.guide_updates,
            widen_grip=args.widen_grip,
            reserve=args.reserve,
            stabilize=args.stabilize,
            derate=args.derate,
        )
        fit(
            args.output,
            args.g1,
            schedule=schedule,
            initial=args.initial,
            snapshots=args.snapshots,
            vary_drives=args.vary_drives,
            form=args.form,
            physics=args.physics,
            threads=args.threads,
        )
    elif args.command == "calibrate":
        from .correction import calibrate_run

        report = calibrate_run(
            args.checkpoint,
            args.output,
            args.g1,
            batch=args.batch,
            seed=args.seed,
            drives=args.drives,
            curvature=args.curvature,
            long_delays=args.long_delays,
            physics=args.physics,
            threads=args.threads,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
    elif args.command == "fit-encoders":
        from .encoder_training import fit_encoders

        result = fit_encoders(
            args.checkpoint,
            args.output,
            args.g1,
            batch=args.batch,
            seed=args.seed,
            widen_grip=args.widen_grip,
            refine_delayed=args.refine_delayed,
            derate=args.derate,
            long_delays=args.long_delays,
            physics=args.physics,
            threads=args.threads,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "fit-recovery":
        from .recovery_training import fit_recovery

        result = fit_recovery(
            args.checkpoint,
            args.output,
            args.g1,
            physics=args.physics,
            threads=args.threads,
            updates=args.updates,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "fit-follow":
        from .follow_training import fit_follow

        result = fit_follow(
            args.bundle,
            args.output,
            args.g1,
            physics=args.physics,
            threads=args.threads,
            updates=args.updates,
            high_wrist=args.high_wrist,
            compact_guide=args.compact_guide,
            quick_wrist=args.quick_wrist,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "fit-jitter":
        from .jitter_training import fit_jitter

        result = fit_jitter(
            args.bundle,
            args.output,
            args.g1,
            physics=args.physics,
            threads=args.threads,
            samples=args.samples,
            seed=args.seed,
            extend=args.extend,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "fit-spin":
        from .spin_training import fit_spin

        result = fit_spin(
            args.bundle,
            args.output,
            args.g1,
            physics=args.physics,
            threads=args.threads,
            updates=args.updates,
            polish=args.polish,
            steady=args.steady,
            samples=args.samples,
            aim_samples=args.aim_samples,
            seed=args.seed,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command in ("fit-footing", "fit-wrist", "fit-hold"):
        if args.command == "fit-footing":
            from .footing_training import fit_footing as refine
        elif args.command == "fit-hold":
            from .hold_training import fit_hold as refine
        else:
            from .wrist_training import fit_wrist as refine

        result = refine(
            args.bundle,
            args.output,
            args.g1,
            physics=args.physics,
            threads=args.threads,
            updates=args.updates,
            **({"seed": args.seed} if args.command != "fit-hold" else {}),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "fit-steering":
        from .steering_training import fit_steering

        result = fit_steering(
            args.bundle,
            args.output,
            args.g1,
            physics=args.physics,
            threads=args.threads,
            updates=args.updates,
            seed=args.seed,
            refine_release=args.refine_release,
            track_release=args.track_release,
            guard_release=args.guard_release,
            wide_aim=args.wide_aim,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command in ("fit-trim", "fit-range"):
        if args.command == "fit-range":
            from .range_training import fit_range as fit_release
        else:
            from .trim_training import fit_trim as fit_release

        result = fit_release(
            args.bundle,
            args.output,
            args.g1,
            physics=args.physics,
            threads=args.threads,
            updates=args.updates,
            seed=args.seed,
            batches=args.batches,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "calibrate-plan":
        from .plan_training import calibrate_plan

        result = calibrate_plan(
            args.bundle,
            args.output,
            threads=args.threads,
            seed=args.seed,
            batches=args.batches,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.command == "export":
        from .deploy import export as publish

        result = publish(
            args.checkpoint,
            args.output,
            args.g1,
            delayed_checkpoint=args.delayed_checkpoint,
            recovery=args.recovery,
            steering=args.steering,
            adaptive_inputs=args.adaptive_inputs,
            split_final=args.split_final,
            wrist=args.wrist,
            spin=args.spin,
            jitter=args.jitter,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        from .evaluation import evaluate as run

        run(
            args.bundle,
            args.output,
            trials=args.trials,
            seed=args.seed,
            stress=args.stress,
            limits=args.limits,
            cameras=args.cameras,
            encoder_only=args.encoder_only,
            drives=args.drives,
            record=args.record,
            court=args.court,
            first_pass_only=args.first_pass_only,
            raw_sensors=args.raw_sensors,
        )
