"""Train a two- or three-decision G1 shot from the cradle checkpoint.

Use --three-stage to learn a support pulse from the first three encoder
windows. Use --steady-grip for the extra passes on interrupted fingertip
contacts. Use --quick-grip to act on just the first two windows (72 ms).
Use --low-slip to continue that fit with a penalty on the tangential
speed of the fingertip pads relative to the ball. Use --early-catch
to also queue the 16 ms of motion before sensor feedback can take
effect. Use --smooth-lift to follow that fit with a compensated ramp
at the 280 ms decision. --arm-guard adds two passes for stronger
contacts and arm clearance. --glide-grip adds a further pass on sliding
while keeping those clearance terms. --damped-catch instead shapes the first
rise in contact force with a bounded update. --sustained-catch follows it with
pressure onset and hold passes. --interval-catch fixes the first seven
knots and optimizes a continuous 150 ms interval for each physical reset.
--traction fits the shooting fingertips
against paired lifts, then recalibrates the aim. It can be combined
with any three-decision pickup. --preload then revisits low-force
handoffs after the first aim fit. Each enables the bounded nominal/varied
aim mixture. --middle-capsule transfers the preloaded motion to fitted
middle fingertips and remeasures all lift and release observations.
--soft-release then limits tip compression and trailing guide pressure.
--balanced-release adds a second scan of all training lifts for weak
propulsion, recontact and tangential travel after recalibrating aim.
--pad-traction additionally refines the pressure-conditioned pulses on that
court. The preceding arm is the reference for both the solve and its film.
--encoder-trim learns a bounded correction from the same joint averages,
after freezing the two calibrated launch heads. --foot-load adds a separately
audited leg correction after the hands release. Use --specialize alone on
the two-decision shot. --substeps distils finer solver clocks into a separate
500 Hz encoder-based deployment and measures both policies on paired shots.
--near-reach tests bounded near-target extensions on training lifts. Keep this
calibration and its paired ONNX audits separate from the base and clock fits.
--shallow-entry also learns a bounded right-arm release on low arcs. Its
paired reference is the near-range export, with an unchanged calibrated aim.
--substep-corners records native push and support data at each solver rate.
--rise starts from a balanced deployment and fits a prequeued wrist
and finger transfer. It records fresh paired and supplementary lifts,
then rebuilds both aim heads, the pressure model and the deployment.
--share-rise increases the incentive to keep a second finger loaded.
--mixed-rise refits that pickup across three physical step sizes.
--prepared-support adds early wrist and fingertip training, requiring fresh
readings at both later decisions. Use --support-selection with the rows from
mine_g1_prepared.py and --support-warm-start with the preceding support fit.
--rise-tail also refits the wrist and shoulder motion after the six-tip
support window, checking the frozen interval on all three solver clocks.
--rolling-exchange also penalises tangential speed and loaded travel.
--tail-ridge fits the late response on all ten existing encoder features.
--share-load uses finer arm splines and limits time on a single finger.
--finger-exchange adds a second-tip objective. The local fit ends after 16 ms
of the old launch. All release decisions are calibrated again afterwards.

Supply --previous pointing to the cradle directory with train, deploy and
arena. The source court, including the progressive pad model, comes from
that deployment. --g1 selects the original G1 meshes for rendering. Use
--dry-run to list the commands and --start / --until to split a run.
The profile caches are the largest artifacts. Retain them to resume a fit.
"""

import argparse
import math
from pathlib import Path

from train_g1_relaxed import run_steps


def pipeline(
    output,
    previous,
    workers=1,
    physics="mujoco",
    videos=False,
    boundary=False,
    notices=None,
    guide_reference=None,
    withdrawal_reference=None,
    three_stage=False,
    specialize=False,
    support_reference=None,
    steady_grip=False,
    quick_grip=False,
    low_slip=False,
    early_catch=False,
    smooth_lift=False,
    arm_guard=False,
    traction=False,
    share_graphs=False,
    preload=False,
    foot_load=False,
    glide_grip=False,
    damped_catch=False,
    encoder_trim=False,
    middle_capsule=False,
    sustained_catch=False,
    interval_catch=False,
    depth_reference=None,
    soft_release=False,
    balanced_release=False,
    pad_traction=False,
    index_handoff=False,
    substeps=False,
    substep_release=False,
    near_reach=False,
    shallow_entry=False,
    substep_corners=False,
    rise=False,
    share_rise=False,
    mixed_rise=False,
    prepared_support=False,
    support_selection=None,
    support_warm_start=None,
    support_updates=None,
    support_reserve=False,
    balance_tips=False,
    limit_tip_slip=False,
    retain_support=False,
    spread_tip_load=False,
    guard_lift=False,
    shell_clearance=False,
    rise_tail=False,
    finger_exchange=False,
    rolling_exchange=False,
    share_load=False,
    steady_transfer=False,
    refresh_release=False,
    guide_release=False,
    guard_release=False,
    friction_margin=False,
    match_surface_speed=False,
    balance_transfer=False,
    tail_ridge=None,
    tail_center=False,
    tail_selection=None,
    tail_updates=None,
    tail_keep=None,
):
    """Each directory stands for a complete fit, recording or evaluation."""
    if workers < 1:
        raise ValueError("Use a positive number of workers")
    source = previous / "deploy/court.xml"
    world = ["--g1", source]
    pool = ["--workers", workers]
    fit_pool = [*pool, "--share-graphs"] if share_graphs else pool
    teacher = output / "extended"
    pairs = output / "pairs"
    pickup = output / "pickup"
    carry = output / "carry"
    observed = output / "observed"
    readout = output / "readout"
    nominal = output / "nominal"
    near_reach = near_reach or shallow_entry
    substeps = substeps or substep_release
    sustained_catch = sustained_catch or interval_catch
    damped_catch = damped_catch or sustained_catch
    if glide_grip and damped_catch:
        raise ValueError("Select one final catch pass, --glide-grip or --damped-catch")
    arm_guard = arm_guard or glide_grip or damped_catch
    early_options = []
    retain_support = retain_support or spread_tip_load
    limit_tip_slip = limit_tip_slip or retain_support
    if support_reserve:
        early_options.append("--drive-reserve")
    if balance_tips or limit_tip_slip:
        early_options.append("--balance-tips")
    if limit_tip_slip:
        early_options.append("--limit-tip-slip")
    if retain_support:
        early_options.append("--retain-support")
    if spread_tip_load:
        early_options.append("--spread-tip-load")
    if guard_lift or shell_clearance:
        early_options.append("--guard-lift")
    if shell_clearance:
        early_options.append("--shell-clearance")
    if support_selection is not None:
        early_options.extend(["--selection", support_selection])
    if support_warm_start is not None:
        early_options.extend(["--warm-start", support_warm_start])
    if support_updates is not None:
        if type(support_updates) is not int or support_updates < 1:
            raise ValueError("Use a positive support update count")
        early_options.extend(["--updates", support_updates])
    if tail_ridge is not None:
        if (
            type(tail_ridge) not in (float, int)
            or not math.isfinite(tail_ridge)
            or tail_ridge <= 0
        ):
            raise ValueError("Use a positive finite tail ridge")
        rolling_exchange = True
    match_surface_speed = match_surface_speed or balance_transfer
    friction_margin = friction_margin or match_surface_speed
    guide_release = guide_release or guard_release
    refresh_release = refresh_release or guide_release
    steady_transfer = steady_transfer or refresh_release or friction_margin
    share_load = share_load or steady_transfer
    rolling_exchange = rolling_exchange or share_load
    finger_exchange = finger_exchange or rolling_exchange
    tail_options = ["--exchange"] if finger_exchange else []
    if rolling_exchange:
        tail_options.append("--rolling")
    if share_load:
        tail_options.append("--share-load")
    if steady_transfer:
        tail_options.append("--steady-transfer")
    if refresh_release:
        tail_options.append("--refresh-release")
    if guide_release:
        tail_options.append("--guide-release")
    if guard_release:
        tail_options.append("--guard-release")
    if friction_margin:
        tail_options.append("--friction-margin")
    if match_surface_speed:
        tail_options.append("--match-surface-speed")
    if balance_transfer:
        tail_options.append("--balance-transfer")
    if tail_ridge is not None:
        tail_options.extend(["--tail-ridge", tail_ridge])
    if tail_selection is not None:
        tail_options.extend(["--selection", tail_selection])
    if tail_center:
        tail_options.append("--tail-center")
    for key, count in (("--updates", tail_updates), ("--keep", tail_keep)):
        if count is not None:
            if type(count) is not int or count < 1:
                raise ValueError(f"Use a positive late rise count for {key}")
            tail_options.extend([key, count])
    rise_tail = rise_tail or bool(tail_options)
    prepared_support = prepared_support or bool(early_options) or rise_tail
    mixed_rise = mixed_rise or prepared_support
    share_rise = share_rise or mixed_rise
    rise = rise or share_rise
    balanced_release = balanced_release or rise
    soft_release = soft_release or balanced_release
    pad_traction = pad_traction or index_handoff
    middle_capsule = middle_capsule or soft_release or pad_traction
    smooth_lift = smooth_lift or arm_guard or middle_capsule
    preload = preload or middle_capsule
    early_catch = early_catch or smooth_lift
    low_slip = low_slip or early_catch
    quick_grip = quick_grip or low_slip
    if steady_grip and quick_grip:
        raise ValueError(
            "Select one support timing. --steady-grip conflicts with --quick-grip, --low-slip, --early-catch, --smooth-lift, --arm-guard, --glide-grip and --damped-catch"
        )
    traction = traction or preload
    three_stage = (
        three_stage
        or steady_grip
        or quick_grip
        or traction
        or foot_load
        or substeps
        or near_reach
        or substep_corners
    )
    specialize = specialize or three_stage or encoder_trim
    if glide_grip:
        variants = ("glide_grip", "glide_roll", "glide_preload")
    elif interval_catch:
        variants = ("interval_grip", "interval_roll", "interval_preload")
    elif sustained_catch:
        variants = ("sustained_grip", "sustained_roll", "sustained_preload")
    elif damped_catch:
        variants = ("stable_grip", "stable_roll", "stable_preload")
    elif arm_guard:
        variants = ("arm_guard", "guarded_roll", "guarded_preload")
    else:
        variants = (None, "roll_grip", "preloaded")
    variant = variants[2 if preload else 1 if traction else 0]
    final = output / (
        variant
        or (
            "early_catch"
            if early_catch
            else "low_slip"
            if low_slip
            else "quick_grip"
            if quick_grip
            else "steady_grip"
            if steady_grip
            else "three_stage"
            if three_stage
            else "balanced"
            if specialize
            else "predictive"
        )
    )
    if middle_capsule:
        final = output / f"{final.name}_cap"
    if balanced_release:
        final = output / f"{final.name}_balanced"
    elif soft_release:
        final = output / f"{final.name}_soft"
    if pad_traction:
        final = output / f"{final.name}_drag"
    if encoder_trim:
        name = "roll" if final.name == "roll_grip" else final.name
        final = output / f"{name}_trim"
    if foot_load:
        final = output / (
            "settled_grip" if final.name == "low_slip" else f"{final.name}_stance"
        )
    # Keep the earlier court's pickup and traction films with their own
    # geometry. Only the remeasured stages belong to the new deployment.
    lift_review = output / "before_capsule" if middle_capsule else final
    yield "extend", ["extend_g1_aim.py", source, previous / "train", teacher / "train"]
    yield (
        "teacher",
        [
            "export",
            *world,
            "--checkpoint",
            teacher / "train",
            "--output",
            teacher / "deploy",
        ],
    )
    yield "pairs", ["g1_ball_trials.py", source, pairs, "--profiles", 8192, *pool]
    yield "pickup", ["fit_g1_lift_feedback.py", source, pairs, pickup, *fit_pool]
    yield (
        "carry",
        [
            "fit_g1_lift_release.py",
            source,
            pickup,
            teacher / "deploy",
            carry,
            *fit_pool,
        ],
    )
    active = carry
    if three_stage:
        seat = output / ("quick_seat" if quick_grip else "seat")
        active = output / ("quick_seated" if quick_grip else "seated")
        flags = ["--quick"] if quick_grip else []
        yield "support", ["fit_g1_support.py", source, pairs, seat, *fit_pool, *flags]
        if steady_grip or low_slip:
            initial = seat
            prefix = "slide" if low_slip else "steady"
            seat, active = output / f"{prefix}_seat", output / f"{prefix}_seated"
            yield (
                "refine-support",
                [
                    "fit_g1_support.py",
                    source,
                    pairs,
                    seat,
                    *fit_pool,
                    *flags,
                    "--refine-from",
                    initial,
                ],
            )
        if early_catch:
            initial = seat
            seat, active = output / "catch_seat", output / "catch_seated"
            updates = ["--updates", 10, 8, 9, 8, 10, 9] if arm_guard else []
            if glide_grip:
                updates.append(9)
            elif sustained_catch:
                updates.extend([7, 6, 6, "--sustained"])
            elif damped_catch:
                updates.extend([7, "--damped"])
            if interval_catch:
                sustained = output / "sustained_seat"
                yield (
                    "sustained-catch",
                    [
                        "fit_g1_catch.py",
                        source,
                        initial,
                        sustained,
                        *fit_pool,
                        *updates,
                    ],
                )
                updates = ["--interval", "--resume-from", sustained]
            yield (
                "catch",
                ["fit_g1_catch.py", source, initial, seat, *fit_pool, *updates],
            )
        yield (
            "support-gradient",
            ["audit_g1_support_gradient.py", source, seat, seat / "gradient.json"],
        )
        yield (
            "calibrate",
            [
                "calibrate_g1_support.py",
                source,
                pairs,
                seat,
                carry,
                active,
                *pool,
                "--cache-readings",
            ],
        )
        if smooth_lift:
            original, active = active, output / "catch_smooth"
            yield (
                "transition",
                ["fit_g1_transition.py", source, original, active, *fit_pool],
            )
        yield (
            "support-trials",
            [
                "record_g1_support.py",
                source,
                seat,
                carry,
                active,
                lift_review / "support_trials",
                *pool,
                *(["--sliding"] if low_slip else []),
            ],
        )
        if videos:
            if interval_catch:
                yield (
                    "wrist-film",
                    [
                        "render_g1_wrist_clearance.py",
                        source,
                        sustained,
                        seat,
                        lift_review / "wrist_clearance",
                    ],
                )
            yield (
                "support-film",
                [
                    "render_g1_six_fingers.py",
                    source,
                    seat,
                    carry,
                    active,
                    lift_review / "support_trials",
                    lift_review / "support",
                ],
            )
            if low_slip:
                yield (
                    "sliding-film",
                    [
                        "render_g1_sliding.py",
                        source,
                        seat,
                        carry,
                        active,
                        lift_review / "support_trials",
                        lift_review / "sliding",
                    ],
                )
    yield (
        "observed",
        [
            "g1_ball_trials.py",
            source,
            observed,
            "--reuse",
            pairs,
            "--lift",
            active,
            *pool,
        ],
    )
    yield "readout", ["g1_ball_readout.py", source, observed, readout]
    prior = []
    for stage in range(1, 11):
        pressure = output / f"push{stage}"
        yield (
            pressure.name,
            [
                "fit_g1_pressure.py",
                source,
                teacher / "train",
                pressure,
                "--stage",
                stage,
                *prior,
                *fit_pool,
            ],
        )
        prior = ["--previous", pressure]
    yield (
        "nominal",
        [
            "fit_g1_nominal_inverse.py",
            source,
            pressure,
            pairs,
            nominal,
            "--epochs",
            240,
            *pool,
        ],
    )
    if three_stage:
        prior_nominal = nominal
        nominal = output / "transferred"
        yield (
            "transfer",
            [
                "fit_g1_nominal_inverse.py",
                source,
                prior_nominal,
                observed,
                nominal,
                "--original-trials",
                pairs,
                "--epochs",
                240,
                *pool,
            ],
        )
    passes = ["traction"] if traction else []
    if preload:
        passes.append("preload")
    for name in passes:
        extra = name == "preload"
        original, nominal = nominal, output / ("preload_aim" if extra else "retuned")
        pulses = output / f"{name}_fit"
        validation = pulses / "validation"
        release = [source, original, observed, pulses]
        options = ["--preload"] if extra else []
        yield name, ["fit_g1_traction.py", *release, *fit_pool, *options]
        yield (
            f"{name}-gradient",
            ["audit_g1_traction.py", *release, pulses / "gradient.json"],
        )
        yield (
            "preload-aim" if extra else "retune",
            [
                "fit_g1_nominal_inverse.py",
                source,
                pulses,
                observed,
                nominal,
                "--retune-release",
                "--epochs",
                240,
                *pool,
            ],
        )
        yield (
            f"{name}-validation",
            [
                "evaluate_g1_traction.py",
                *release,
                validation,
                "--calibrated",
                nominal,
                *pool,
            ],
        )
        if videos:
            yield (
                f"{name}-film",
                [
                    "render_g1_traction.py",
                    *release,
                    validation,
                    lift_review
                    / ("traction" if name == passes[-1] else "first_traction"),
                    "--calibrated",
                    nominal,
                ],
            )
    if middle_capsule:
        initializer = output / "cap_nominal"
        yield (
            "middle-capsule",
            ["prepare_g1_middle_capsule.py", source, nominal, active, initializer],
        )
        source = initializer / "court.xml"
        world = ["--g1", source]
        observed, readout = output / "cap_observed", output / "cap_read"
        nominal = output / "cap_retuned"
        # A geometry change affects the queued launch even when every
        # encoder average happens to agree. Do not reuse old trial rows.
        yield (
            "cap-observed",
            [
                "g1_ball_trials.py",
                source,
                observed,
                "--profiles",
                8192,
                "--transfer-lift",
                active,
                *pool,
            ],
        )
        yield "cap-readout", ["g1_ball_readout.py", source, observed, readout]
        yield (
            "cap-retune",
            [
                "fit_g1_nominal_inverse.py",
                source,
                initializer,
                observed,
                nominal,
                "--retune-middle",
                "--epochs",
                240,
                *pool,
            ],
        )
        # Use a closed-loop baseline with the same lift and geometry.
        previous = output / "fixed"
    release_stages = ["soft"] if soft_release else []
    if balanced_release:
        release_stages.append("balanced")
    for pass_name in release_stages:
        pulses = output / f"cap_{pass_name}_fit"
        release = [source, nominal, observed, pulses]
        nominal = output / f"cap_{pass_name}_nominal"
        validation = pulses / "validation"
        yield (
            f"{pass_name}-release",
            ["fit_g1_traction.py", *release, *fit_pool, f"--{pass_name}-release"],
        )
        yield (
            f"{pass_name}-gradient",
            ["audit_g1_traction.py", *release, pulses / "gradient.json"],
        )
        yield (
            f"{pass_name}-aim",
            [
                "fit_g1_nominal_inverse.py",
                source,
                pulses,
                observed,
                nominal,
                "--retune-release",
                "--epochs",
                240,
                *pool,
            ],
        )
        yield (
            f"{pass_name}-validation",
            [
                "evaluate_g1_traction.py",
                *release,
                validation,
                "--calibrated",
                nominal,
                *pool,
            ],
        )
        if videos:
            # The deployment review checks the final calibrated policy.
            # Retain earlier comparisons alongside their own fit.
            film = final if pass_name == release_stages[-1] else pulses
            yield (
                f"{pass_name}-film",
                [
                    "render_g1_soft_release.py",
                    *release,
                    validation,
                    film / "handoff",
                    "--calibrated",
                    nominal,
                ],
            )

    def calibrate(
        output, final, observed, readout, nominal, *, update=None, prior_lifts=None
    ):
        """Relearn the aim, including the pressure forecast, for one fixed pickup."""
        training, bundle = final / "train", final / "deploy"
        fixed = output / "fixed"
        supplement = output / "supplement"
        projection = output / "projection"
        arm = output / "pressure"
        before = output / "before_stance"
        calibrated = before / "train" if foot_load else training
        inverse_output = output / "before_trim" if encoder_trim else calibrated
        labels = output / "paired.npy"
        extra_labels = output / "extra.npy"
        inverse = ["fit_g1_ball_inverse.py", source, nominal, readout, observed]
        yield "fixed", [*inverse, fixed / "train", "--epochs", 300, "--material", *pool]
        yield (
            "supplement",
            [
                "g1_pad_trials.py",
                source,
                update if update is not None else readout,
                supplement,
                "--profiles",
                8192,
                "--boundary-profiles",
                6144,
                *(["--previous-lifts", prior_lifts] if update is not None else []),
                *pool,
            ],
        )
        yield (
            "projection",
            [
                "g1_pad_pressure.py",
                source,
                fixed / "train",
                supplement,
                projection,
                "--profiles",
                14336,
                "--training-profiles",
                13056,
                "--forecast-epochs",
                178,
                *pool,
            ],
        )
        yield (
            "pressure",
            [
                "fit_g1_pad_pressure.py",
                source,
                nominal,
                readout,
                fixed / "train",
                projection,
                arm,
                "--updates",
                9 if three_stage else 6,
                *(["--guide-mm", 4.85] if three_stage else []),
                *fit_pool,
            ],
        )
        yield (
            "pressure-gradient",
            [
                "audit_g1_pad_gradient.py",
                source,
                nominal,
                readout,
                fixed / "train",
                projection,
                arm,
                arm / "gradient.json",
            ],
        )
        if pad_traction:
            parent = arm
            arm = output / "pad_traction"
            inputs = [source, nominal, readout, fixed / "train", projection]
            yield (
                "pad-traction",
                [
                    "fit_g1_pad_pressure.py",
                    *inputs,
                    arm,
                    "--traction-from",
                    parent,
                    "--updates",
                    5,
                    *(["--index-handoff"] if index_handoff else []),
                    *fit_pool,
                ],
            )
            yield (
                "pad-gradient",
                ["audit_g1_pad_gradient.py", *inputs, arm, arm / "gradient.json"],
            )
        yield (
            "inverse",
            [
                *inverse,
                arm,
                inverse_output,
                "--epochs",
                320 if specialize else 340,
                "--clearance",
                *(["--specialize"] if specialize else []),
                *(
                    ["--save-examples", labels, "--save-supplement", extra_labels]
                    if encoder_trim
                    else []
                ),
                *pool,
                "--supplement",
                supplement,
                "--reserve-mm",
                58,
            ],
        )
        if encoder_trim:
            yield (
                "encoder-trim",
                [
                    "fit_g1_encoder_trim.py",
                    source,
                    inverse_output,
                    observed,
                    supplement,
                    labels,
                    extra_labels,
                    calibrated,
                ],
            )
        if foot_load:
            yield (
                "before-stance",
                [
                    "export",
                    *world,
                    "--checkpoint",
                    calibrated,
                    "--output",
                    before / "deploy",
                ],
            )
            yield (
                "foot-load",
                [
                    "fit_g1_foot_load.py",
                    source,
                    calibrated,
                    training,
                    *pool,
                ],
            )
        yield (
            "fixed-export",
            [
                "export",
                *world,
                "--checkpoint",
                fixed / "train",
                "--output",
                fixed / "deploy",
            ],
        )
        if middle_capsule:
            yield (
                "fixed-arena",
                [
                    "evaluate",
                    "--bundle",
                    fixed / "deploy",
                    "--court",
                    "arena",
                    "--trials",
                    0,
                    "--record",
                    "--output",
                    fixed / "arena",
                ],
            )
        yield "export", ["export", *world, "--checkpoint", training, "--output", bundle]

    work = output
    yield from calibrate(work, final, observed, readout, nominal)
    if rise:
        # First build a complete teacher. The rise optimizer sees its true
        # launch, held fixed. No test or validation rows enter this pass.
        parent = final
        folder = "rise_shared" if share_rise else "rise_wrist"
        mixed_args = []
        if mixed_rise:
            warm = parent / folder
            yield (
                "rise-shared",
                [
                    "fit_g1_rise.py",
                    parent,
                    observed,
                    warm / "updates",
                    *pool,
                    "--share",
                ],
            )
            yield (
                "rise-shared-corners",
                [
                    "audit_g1_rise.py",
                    parent,
                    observed,
                    warm / "updates",
                    warm / "corners-2",
                    "--factor",
                    2,
                    *pool,
                ],
            )
            mixed_args = [
                "--warm-start",
                warm / "updates",
                "--mixed-audit",
                warm / "corners-2",
                "--updates",
                11,
            ]
            folder = "rise_clock"
        experiment = parent / folder
        if prepared_support:
            folder = "rise_prepared"
        update = experiment / "updates"
        prior, prior_nominal = observed, nominal
        work = output / folder
        observed, readout, nominal = (
            work / "observed",
            work / "readout",
            work / "nominal",
        )
        final = output / f"{parent.name}_{folder}"
        yield (
            "rise",
            [
                "fit_g1_rise.py",
                parent,
                prior,
                update,
                *pool,
                *(["--share"] if share_rise else []),
                *mixed_args,
            ],
        )
        for factor in (1, 2, 4):
            yield (
                f"rise-corners-{factor}",
                [
                    "audit_g1_rise.py",
                    parent,
                    prior,
                    update,
                    experiment / f"corners-{factor}",
                    "--factor",
                    factor,
                    *pool,
                ],
            )
        if videos:
            yield (
                "rise-progress",
                [
                    "record_g1_rise.py",
                    parent,
                    prior,
                    update,
                    experiment / "progress",
                    *pool,
                ],
            )
            yield (
                "rise-training",
                [
                    "render_g1_rise_progress.py",
                    parent,
                    update,
                    experiment / "progress",
                    experiment / "training",
                ],
            )
            yield (
                "rise-wrist-film",
                [
                    "render_g1_wrist_clearance.py",
                    source,
                    prior,
                    update,
                    experiment / "wrist",
                    "--rise",
                ],
            )
            yield (
                "rise-film",
                [
                    "render_g1_rise.py",
                    source,
                    update / "previous.npz",
                    update / "lift.npz",
                    experiment / "comparison",
                ],
            )
        if prepared_support:
            combined = parent / folder
            yield (
                "early-support",
                [
                    "fit_g1_early_support.py",
                    source,
                    prior,
                    update,
                    combined / "support",
                    *pool,
                    *early_options,
                ],
            )
            yield (
                "prepared-support",
                [
                    "g1_prepared_support.py",
                    source,
                    combined / "support",
                    update,
                    combined / "updates",
                    "--gain",
                    1.0,
                ],
            )
            yield (
                "prepared-matched",
                [
                    "audit_g1_prepared.py",
                    parent,
                    prior,
                    update,
                    combined / "updates",
                    combined / "matched",
                    *pool,
                ],
            )
            update = combined / "updates"
            yield (
                "prepared-onset",
                [
                    "audit_g1_catch_onset.py",
                    parent,
                    prior,
                    combined,
                    combined / "onset",
                    *pool,
                    *(["--hand-mesh"] if videos else []),
                ],
            )
            if videos:
                yield (
                    "prepared-catch",
                    [
                        "render_g1_catch_onset.py",
                        parent,
                        combined,
                        combined / "catch",
                    ],
                )
                if notices is not None:
                    yield (
                        "prepared-catch-inspect",
                        [
                            "review_g1_catch_onset.py",
                            parent,
                            combined,
                            combined / "catch_inspect",
                            "--notices",
                            notices,
                        ],
                    )
                yield (
                    "prepared-progress",
                    [
                        "record_g1_prepared.py",
                        parent,
                        prior,
                        combined,
                        combined / "progress",
                        *pool,
                        *(["--sliding"] if limit_tip_slip else []),
                    ],
                )
                yield (
                    "prepared-training",
                    [
                        "render_g1_prepared.py",
                        parent,
                        combined,
                        combined / "training",
                    ],
                )
                if limit_tip_slip:
                    yield (
                        "prepared-slip",
                        [
                            "render_g1_pickup_slip.py",
                            parent,
                            combined,
                            combined / "progress",
                            combined / "slide",
                        ],
                    )
            for factor in (1, 2, 4):
                yield (
                    f"prepared-corners-{factor}",
                    [
                        "audit_g1_rise.py",
                        parent,
                        prior,
                        update,
                        combined / f"corners-{factor}",
                        "--factor",
                        factor,
                        "--prepared",
                        *pool,
                    ],
                )
            if rise_tail:
                update = combined / "tail"
                yield (
                    "rise-tail",
                    [
                        "fit_g1_rise_tail.py",
                        parent,
                        prior,
                        combined,
                        update,
                        *pool,
                        *tail_options,
                    ],
                )
                if refresh_release:
                    yield (
                        "rise-tail-prefix",
                        [
                            "audit_g1_release_prefix.py",
                            parent,
                            prior,
                            update,
                            combined / "release_prefix",
                            *pool,
                        ],
                    )
                yield (
                    "rise-tail-progress",
                    [
                        "record_g1_rise_tail.py",
                        parent,
                        prior,
                        update,
                        combined / "tail_progress",
                        *pool,
                    ],
                )
                if videos:
                    yield (
                        "rise-tail-training",
                        [
                            "render_g1_rise_tail.py",
                            parent,
                            update,
                            combined / "tail_progress",
                            combined / "tail_training",
                        ],
                    )
                    if share_load:
                        yield (
                            "rise-tail-window",
                            [
                                "render_g1_transfer_window.py",
                                parent,
                                update,
                                combined / "window",
                            ],
                        )
                    if finger_exchange and notices is not None:
                        yield (
                            "rise-tail-inspect",
                            [
                                "review_g1_rise_tail.py",
                                parent,
                                update,
                                combined / "tail_progress",
                                combined / "tail_inspect",
                                "--notices",
                                notices,
                            ],
                        )
                for factor in (1, 2, 4):
                    yield (
                        f"rise-tail-corners-{factor}",
                        [
                            "audit_g1_rise.py",
                            parent,
                            prior,
                            update,
                            combined / f"tail-corners-{factor}",
                            "--factor",
                            factor,
                            "--prepared",
                            *pool,
                        ],
                    )
        yield (
            "rise-observed",
            [
                "g1_ball_trials.py",
                source,
                observed,
                "--reuse",
                prior,
                "--prepared-lift" if prepared_support else "--rise-lift",
                update,
                *pool,
            ],
        )
        yield "rise-readout", ["g1_ball_readout.py", source, observed, readout]
        yield (
            "rise-aim",
            [
                "fit_g1_nominal_inverse.py",
                source,
                prior_nominal,
                observed,
                nominal,
                "--previous-prepared" if prepared_support else "--previous-rise",
                prior,
                "--epochs",
                240,
                *pool,
            ],
        )
        for name, args in calibrate(
            work,
            final,
            observed,
            readout,
            nominal,
            update=update,
            prior_lifts=output / "supplement",
        ):
            yield f"rise-{name}", args
        previous = work / "fixed"

    fixed, before, supplement = (
        work / "fixed",
        work / "before_stance",
        work / "supplement",
    )
    arm = work / ("pad_traction" if pad_traction else "pressure")
    training, bundle, arena = final / "train", final / "deploy", final / "arena"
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
        "pickup-graphs",
        ["audit_g1_pickup_graphs.py", bundle, final / "pickup-graphs.json"],
    )
    yield (
        "gradcheck",
        [
            "gradcheck",
            *world,
            "--checkpoint",
            training,
            "--sweep",
            "--physics",
            physics,
            "--threads",
            workers,
        ],
    )

    def compare(name, seed, count, *flags, reference=None):
        if (
            middle_capsule
            and support_reference is not None
            and reference == support_reference
        ):
            flags = (*flags, "--compare-lifts")
        return name, [
            "evaluate_g1_drive_transfer.py",
            reference if reference is not None else previous / "deploy",
            bundle,
            final / name,
            "--seed",
            seed,
            "--count",
            count,
            *pool,
            *flags,
        ]

    varied = ["--radius-jitter-mm", 1.5, "--rubber-jitter", 0.04]
    if three_stage:
        yield compare(
            "support_grid",
            72928,
            6144,
            "--response",
            "support-grid",
            *varied,
            reference=support_reference,
        )
        if low_slip:
            yield compare(
                "support_stress",
                5751897,
                12288,
                "--response",
                "support-stress",
                *varied,
                reference=support_reference,
            )
        if (steady_grip or quick_grip) and videos and support_reference is not None:
            if low_slip:
                yield compare(
                    "support_boundary",
                    947337216,
                    1024,
                    "--response",
                    "boundary",
                    *varied,
                    reference=support_reference,
                )
                yield (
                    "restarts",
                    [
                        "render_g1_continuity.py",
                        final,
                        support_reference.parent,
                        final / "restarts",
                        "--restarts",
                    ],
                )
            yield (
                "continuity",
                [
                    "render_g1_continuity.py",
                    final,
                    support_reference.parent,
                    final / "continuity",
                ],
            )
            yield (
                "firmness",
                [
                    "render_g1_continuity.py",
                    final,
                    support_reference.parent,
                    final / "firmness",
                    "--firmness",
                    *(["--stress"] if low_slip else []),
                ],
            )
    if rise:
        # Identical court, initial pose, observation noise and command queue.
        # Compare the complete ONNX policies, including the refitted release.
        yield compare(
            "rise_holdout",
            735184529,
            1024,
            "--hand-mesh",
            reference=parent / "deploy",
        )
        yield compare(
            "rise_extreme",
            947337216,
            1024,
            "--response",
            "boundary",
            *varied,
            "--hand-mesh",
            reference=parent / "deploy",
        )
    yield compare("holdout", 735184529, 1024, "--hand-mesh")
    yield compare("recheck", 985126763, 1024)
    yield compare("reduced", 985126763, 1024, "--torque-scale", 0.9)
    for speed in ("fast", "slow"):
        yield compare(speed, 985126763, 1024, "--response", speed)
    yield compare("rubber", 749162351, 1024, "--rubber-jitter", 0.04)
    yield compare(
        "jitter", 32254401, 1024, "--radius-jitter-mm", 1, "--rubber-jitter", 0.03
    )
    yield compare(
        "extreme",
        947337216,
        1024,
        "--response",
        "boundary",
        *varied,
        *(["--hand-mesh"] if three_stage else []),
    )
    yield compare(
        "tight",
        2346915,
        128,
        "--response",
        "pad-random",
        *varied,
        reference=fixed / "deploy",
    )
    if foot_load:
        yield (
            "recovery-grid",
            ["evaluate_g1_foot_load.py", source, training, final / "foot_grid", *pool],
        )
        for name, mode, seed, count in (
            ("stance", "pad-random", 2346915, 128),
            ("stance_extreme", "boundary", 947337216, 1024),
        ):
            yield compare(
                name,
                seed,
                count,
                "--response",
                mode,
                *varied,
                "--post-release",
                reference=before / "deploy",
            )
    if guide_reference is not None:
        yield compare(
            "guide_cases",
            2346915,
            64,
            "--response",
            "pad-edge",
            *varied,
            reference=guide_reference,
        )
    if withdrawal_reference is not None:
        yield compare(
            "withdrawal_case",
            1472980063,
            1,
            "--response",
            "pad-random",
            *varied,
            "--pad-indices",
            15292,
            "--hand-mesh",
            reference=withdrawal_reference,
        )
    yield (
        "phases",
        [
            "audit_g1_contact_phases.py",
            bundle,
            final / "holdout",
            final / "phases.json",
            *pool,
            "--patch-rays",
        ],
    )
    if three_stage:
        yield (
            "extreme-phases",
            [
                "audit_g1_contact_phases.py",
                bundle,
                final / "extreme",
                final / "extreme-phases.json",
                *pool,
                "--patch-rays",
            ],
        )
    yield "points", ["audit_g1_contact_mesh.py", arena, final / "points"]
    yield "slide", ["audit_g1_tip_slide.py", final, final / "slide"]
    if middle_capsule:
        yield "distal", ["audit_g1_distal_surfaces.py", final, final / "distal"]
    yield "balance", ["audit_g1_ball_balance.py", final, final / "balance"]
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
            *pool,
        ],
    )
    if boundary:
        yield (
            "support-edges",
            [
                "audit_g1_support_edges.py",
                bundle,
                final / "support_edges",
                *pool,
            ],
        )
        yield compare("boundary", 643527901, 24576, "--response", "boundary")
        yield compare("challenge", 368576619, 24576, "--response", "boundary", *varied)
        yield compare(
            "random_pads",
            527419853,
            24576,
            "--response",
            "pad-random",
            *varied,
            reference=fixed / "deploy",
        )
        yield compare("edges", 2346915, 12288, "--response", "pad-edge", *varied)
        yield compare(
            "opposite",
            2346915,
            12288,
            "--response",
            "pad-edge",
            *varied,
            "--opposite-bearing",
        )
        yield compare(
            "nominal_pads",
            817906531,
            24576,
            "--response",
            "pad-random",
            "--rubber-jitter",
            0.04,
            "--opposite-bearing",
        )
    if depth_reference is not None:
        yield (
            "depth",
            [
                "review_g1_depth.py",
                depth_reference,
                final,
                final / "depth",
                "--group",
                "extreme" if three_stage else "holdout",
            ],
        )
    if notices is not None:
        yield (
            "inspect",
            [
                "review_g1_contact.py",
                final,
                previous,
                final / "inspect",
                "--notices",
                notices,
            ],
        )
    if videos and not three_stage:
        for label, folder in (("pickup", pickup), ("carry", carry)):
            yield (
                f"{label}-audit",
                [
                    "review_g1_lift_response.py",
                    source,
                    pairs,
                    folder,
                    output / f"{label}_audit",
                    *pool,
                ],
            )
        yield (
            "feedback",
            [
                "render_g1_lift_response.py",
                source,
                carry,
                output / "carry_audit",
                final / "feedback",
                "--pickup",
                pickup,
                output / "pickup_audit",
            ],
        )
    if videos and foot_load:
        yield (
            "recovery-film",
            [
                "render_g1_foot_load.py",
                final,
                before / "deploy",
                final / "recovery",
            ],
        )
    if videos:
        yield "force-film", ["render_g1_balance.py", final, final / "forces"]
        yield (
            "pressure-progress",
            [
                "record_g1_pad_training.py",
                fixed,
                arm,
                final / "pressure_progress",
                *(["--deployment", bundle] if pad_traction else []),
                "--count",
                128,
                "--seed",
                2346915,
                *pool,
            ],
        )
        yield (
            "pressure-film",
            [
                "render_g1_pad_training.py",
                fixed,
                arm,
                final,
                final / "pressure",
            ],
        )
        if pad_traction:
            yield (
                "pad-paths",
                [
                    "render_g1_pad_traction.py",
                    fixed,
                    arm,
                    final,
                    final / "pad_paths",
                ],
            )
        if low_slip:
            yield (
                "push-grid",
                ["render_g1_push_grid.py", fixed, arm, final, final / "push_grid"],
            )
        if traction:
            yield (
                "pressure-margin",
                ["render_g1_pressure_margin.py", fixed, arm, final, final / "margin"],
            )
        # This specific 12-shot reel is bound to the original fixed-arm
        # calibration. The new lift changes the uncorrected trajectories.
        if not three_stage:
            yield "rim", ["render_g1_rim.py", fixed, arm, final, final / "rim"]
        if guide_reference is not None:
            yield (
                "guide",
                [
                    "render_g1_guide.py",
                    final,
                    guide_reference,
                    final / "guide",
                    "--report-name",
                    "guide_cases",
                ],
            )
        if withdrawal_reference is not None:
            yield (
                "withdrawal",
                [
                    "render_g1_guide.py",
                    final,
                    withdrawal_reference,
                    final / "withdrawal",
                    "--report-name",
                    "withdrawal_case",
                ],
            )
        yield (
            "progress",
            ["record_g1_response.py", final, final / "progress", "--count", 96, *pool],
        )
        yield (
            "response",
            ["render_g1_response.py", final, final / "progress", final / "response"],
        )
        if low_slip:
            yield (
                "aim-pairs",
                ["render_g1_aim_changes.py", final, final / "aim_pairs"],
            )
        yield (
            "clean",
            ["render_g1_training.py", final, training, final / "clean", "--clean"],
        )
        yield (
            "push",
            [
                "render_g1_push.py",
                final,
                final / "push",
                "--previous",
                previous / "deploy",
                "--report-name",
                "extreme",
            ],
        )
        yield "inside", ["render_g1_inside.py", final, final / "inside", "--spot", 5]
        yield "section", ["render_g1_contact_section.py", final, final / "section"]
        if middle_capsule:
            yield (
                "finger-roll",
                ["render_g1_finger_roll.py", final, final / "finger_roll"],
            )
        yield (
            "shapes",
            ["render_g1_contact_shapes.py", final, final / "shapes", "--spot", 5],
        )
        yield "review", ["review_g1_shot.py", output, final.name]
    if near_reach:
        yield from near_pass(
            final,
            observed,
            supplement,
            workers,
            physics=physics,
            videos=videos,
            boundary=boundary,
            entry=shallow_entry,
            middle_capsule=middle_capsule,
            entry_shots=176 if pad_traction else 128,
        )
        if videos:
            yield "release-review", ["review_g1_shot.py", output, final.name]
    if substep_corners:
        for factor in (1, 2, 4):
            yield (
                f"corners-{factor}",
                [
                    "g1_substep_corners.py",
                    bundle,
                    final / "integration" / f"corners-{factor}",
                    "--factor",
                    factor,
                    *pool,
                ],
            )
    if substeps:
        yield from integration_pass(
            final,
            workers,
            boundary=boundary,
            release=substep_release,
            stance=substep_release and foot_load,
            videos=videos,
        )
        if videos and substep_release and foot_load:
            yield "substep-review", ["review_g1_shot.py", output, final.name]


def near_pass(
    final,
    observed,
    supplement,
    workers,
    *,
    physics="mujoco",
    videos=False,
    boundary=False,
    entry=False,
    middle_capsule=False,
    entry_shots=128,
):
    """Keep the two calibrations and both of their reference policies."""
    pool = ["--workers", workers]
    near = final / "near"
    yield (
        "near-fit",
        ["fit_g1_near_reach.py", final, observed, supplement, near / "train", *pool],
    )
    yield from release_checks("near", final, near, workers, physics, boundary)
    if videos:
        yield (
            "near-film",
            [
                "render_g1_near_reach.py",
                final,
                near,
                near / "comparison",
                *(["--from-edges"] if boundary else []),
            ],
        )
    if entry:
        target = near / "entry"
        shots = entry_shots
        yield (
            "entry-fit",
            [
                "fit_g1_entry.py",
                near,
                observed,
                supplement,
                target / "train",
                *pool,
                "--shots",
                shots,
                "--refine",
                shots + 32,
            ],
        )
        yield from release_checks("entry", near, target, workers, physics, boundary)
        if videos:
            yield (
                "entry-clean",
                [
                    "render_g1_training.py",
                    target,
                    target / "train",
                    target / "clean",
                    "--paired-hands",
                ],
            )
            yield (
                "entry-balance",
                ["audit_g1_ball_balance.py", target, target / "balance"],
            )
            yield (
                "entry-forces",
                ["render_g1_balance.py", target, target / "forces"],
            )
            if middle_capsule:
                yield "entry-contact", ["review_g1_handoff.py", final]
            yield (
                "entry-points",
                ["audit_g1_contact_mesh.py", target / "arena", target / "points"],
            )
            yield (
                "entry-distal",
                ["audit_g1_distal_surfaces.py", target, target / "distal"],
            )
            yield (
                "entry-shapes",
                [
                    "render_g1_contact_shapes.py",
                    target,
                    target / "shapes",
                    "--spot",
                    5,
                    "--transfer",
                ],
            )
            yield (
                "entry-film",
                ["render_g1_entry.py", near, target, target / "comparison"],
            )
            yield (
                "entry-challenge-film",
                [
                    "render_g1_entry.py",
                    near,
                    target,
                    target / "challenge",
                    "--challenge",
                ],
            )


def release_checks(
    label,
    previous,
    current,
    workers,
    physics,
    boundary,
    *,
    compare_lifts_to=None,
    arm_transfer=False,
):
    """Export on the training court. Optionally compare two distinct pickups.

    A change to contact geometry requires an independent pickup from the
    matched reset for each controller. Keep the unmodified reference for
    evaluation separate from the court supplying the export.
    """
    pool = ["--workers", workers]
    initial = previous / "deploy"
    bundle = current / "deploy"
    yield (
        f"{label}-export",
        [
            "export",
            "--g1",
            initial / "court.xml",
            "--checkpoint",
            current / "train",
            "--output",
            bundle,
        ],
    )
    yield (
        f"{label}-pickup",
        ["audit_g1_pickup_graphs.py", bundle, current / "pickup-graphs.json"],
    )
    yield (
        f"{label}-arena",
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
            current / "arena",
        ],
    )
    yield (
        f"{label}-audit",
        [
            "audit",
            "--bundle",
            bundle,
            "--evaluation",
            current / "arena",
            "--physics",
            physics,
            "--threads",
            min(workers, 16) if physics == "mjbatch" else 1,
        ],
    )
    varied = ["--radius-jitter-mm", 1.5, "--rubber-jitter", 0.04]
    reference = initial if compare_lifts_to is None else compare_lifts_to / "deploy"
    paired = ["evaluate_g1_drive_transfer.py", reference, bundle]
    if compare_lifts_to is not None:
        varied.append("--compare-lifts")
    if arm_transfer:
        varied.append("--arm-transfer")
    evaluations = [
        ("mixed", 73195744, []),
        ("boundary", 347215608, ["--response", "boundary"]),
        ("stress", 982751711, ["--response", "near-fast"]),
    ]
    if label == "entry":
        evaluations.append(("shallow", 99153714, ["--response", "shallow"]))
    for name, seed, group in evaluations:
        yield (
            f"{label}-{name}",
            [
                *paired,
                current / name,
                "--seed",
                seed,
                "--count",
                1024,
                *pool,
                *varied,
                *group,
                "--hand-mesh",
            ],
        )
        yield (
            f"{label}-{name}-phases",
            [
                "audit_g1_contact_phases.py",
                bundle,
                current / name,
                current / f"{name}-phases.json",
                *pool,
                "--patch-rays",
            ],
        )
    if boundary:
        yield (
            f"{label}-edges",
            [
                *paired,
                current / "edges",
                "--seed",
                2346915,
                "--count",
                12288,
                *pool,
                *varied,
                "--response",
                "pad-edge",
            ],
        )


def integration_pass(
    final,
    workers,
    *,
    boundary,
    release=False,
    stance=False,
    videos=False,
    arm_handoff=False,
    wrist_reserve=False,
    trials=None,
):
    """Keep the original policy available for paired audits and comparison."""
    if stance and not release:
        raise ValueError("Refined stance requires the preceding substep release")
    if arm_handoff and not release:
        raise ValueError("Arm handoff timing requires the substep release")
    if wrist_reserve and not (arm_handoff and stance):
        raise ValueError("Wrist reserve requires an arm handoff followed by stance")
    data = final / "integration/trials" if trials is None else trials
    refined = final.with_name(final.name + "_rates")
    source = final / "deploy/court.xml"
    yield (
        "substep-trials",
        [
            "g1_substep_trials.py",
            source,
            final / "deploy",
            data,
            "--profiles",
            6050 if arm_handoff else 4800,
            "--workers",
            workers,
            *(["--record-launch"] if release else []),
        ],
    )
    extra = []
    if release:
        root = refined / "release"
        yield (
            "substep-release",
            [
                "fit_g1_substep_release.py",
                final,
                data,
                root,
                "--workers",
                workers,
                *(
                    ["--arm-handoff", "--profiles", 52, "--updates", 14]
                    if arm_handoff
                    else []
                ),
            ],
        )
        extra = ["--release", root]
    aim = refined / ("aim" if stance else "train")
    yield ("substep-fit", ["fit_g1_substeps.py", final, data, aim, *extra])
    release_path = refined / "release"
    if wrist_reserve:
        refined = refined / "followthrough"
        yield (
            "substep-wrist",
            [
                "fit_g1_substep_wrist.py",
                final,
                aim,
                refined / "aim",
                "--workers",
                workers,
            ],
        )
        aim = refined / "aim"
    if stance:
        yield (
            "substep-stance",
            [
                "fit_g1_substep_stance.py",
                final,
                aim,
                refined / "train",
                "--workers",
                workers,
            ],
        )
    yield (
        "substep-export",
        [
            "export",
            "--g1",
            source,
            "--checkpoint",
            refined / "train",
            "--output",
            refined / "deploy",
        ],
    )
    yield (
        "substep-pickup",
        [
            "audit_g1_pickup_graphs.py",
            refined / "deploy",
            refined / "pickup-graphs.json",
        ],
    )
    yield (
        "substep-arena",
        [
            "evaluate",
            "--bundle",
            refined / "deploy",
            "--court",
            "arena",
            "--trials",
            0,
            "--record",
            "--output",
            refined / "arena",
        ],
    )
    samples = {
        "nominal": [],
        "random": ["--count", 512, "--seed", 8573419],
    }
    if boundary:
        samples["boundary"] = ["--count", 512, "--seed", 6749208, "--boundary"]
    for label, options in samples.items():
        for step, root in (("teacher", final), ("policy", refined)):
            yield (
                f"substep-{step}-{label}",
                [
                    "audit_g1_substeps.py",
                    root / "deploy",
                    root / "integration" / label,
                    *options,
                ],
            )
    yield (
        "substep-compare",
        [
            "compare_g1_substeps.py",
            final,
            refined,
            refined / "integration/study",
            *samples,
        ],
    )
    if videos and stance:
        # The three policy stages in the video share a separate development
        # stream. Never pick showcase examples from the held-out study.
        dev = refined / "integration/development"
        yield (
            "substep-arm-export",
            ["export", "--g1", source, "--checkpoint", aim, "--output", dev / "deploy"],
        )
        for label, root in (("teacher", final), ("arm", dev), ("policy", refined)):
            yield (
                f"substep-film-{label}",
                [
                    "audit_g1_substeps.py",
                    root / "deploy",
                    dev / label,
                    "--count",
                    192,
                    "--seed",
                    85202763,
                    "--boundary",
                ],
            )
        yield (
            "substep-film",
            [
                "render_g1_substep_training.py",
                final,
                data,
                release_path,
                aim,
                refined,
                (refined if wrist_reserve else final) / "integration/training",
                "--development",
                dev,
            ],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--g1", type=Path, help="Original G1 mesh XML for rendering")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--physics", choices=("mujoco", "mjbatch"), default="mujoco")
    parser.add_argument("--videos", action="store_true")
    parser.add_argument(
        "--share-graphs",
        action="store_true",
        help="Reuse analytic contact graphs within each training worker",
    )
    parser.add_argument(
        "--three-stage",
        action="store_true",
        help="Add the 104 ms support decision and transfer the aim to its measured lift",
    )
    parser.add_argument(
        "--quick-grip",
        action="store_true",
        help="Act on the 72 ms encoder prefix with a learned support estimator. Includes --three-stage.",
    )
    parser.add_argument(
        "--low-slip",
        action="store_true",
        help="Reduce tangential motion at the six fingertips during pickup. Includes --quick-grip.",
    )
    parser.add_argument(
        "--early-catch",
        action="store_true",
        help="Fit a fixed 72–88 ms catch jointly with the 88 ms feedback. Includes --low-slip.",
    )
    parser.add_argument(
        "--smooth-lift",
        action="store_true",
        help="Smooth the 280 ms decision and fit the lift correction. Includes --early-catch.",
    )
    parser.add_argument(
        "--arm-guard",
        action="store_true",
        help="Train firmer support while protecting arm-to-torso clearance. Includes --smooth-lift.",
    )
    parser.add_argument(
        "--glide-grip",
        action="store_true",
        help="Add a six-finger sliding pass on the guarded pickup. Includes --arm-guard.",
    )
    parser.add_argument(
        "--interval-catch",
        action="store_true",
        help="Train a continuous 150 ms load interval per reset. Includes --sustained-catch.",
    )
    parser.add_argument(
        "--sustained-catch",
        action="store_true",
        help="Preserve contact from each previous onset and rebalance the hold. Includes --damped-catch.",
    )
    parser.add_argument(
        "--damped-catch",
        action="store_true",
        help="Limit re-opening during the initial six-finger catch. Includes --arm-guard.",
    )
    parser.add_argument(
        "--traction",
        action="store_true",
        help="Fit two-finger contact and sliding before material feedback. Includes --three-stage.",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Scan training lifts for weak load transfer and retune again. Includes --traction.",
    )
    parser.add_argument(
        "--index-handoff",
        action="store_true",
        help="Train the shooting hand from 440 ms through the two-finger push. Includes --pad-traction.",
    )
    parser.add_argument(
        "--pad-traction",
        action="store_true",
        help="Refine sliding, compression and guide release after pressure feedback. Includes --middle-capsule.",
    )
    parser.add_argument(
        "--balanced-release",
        action="store_true",
        help="After --soft-release, reduce slip across both fingers and check every training lift",
    )
    parser.add_argument(
        "--soft-release",
        action="store_true",
        help="Limit compression of the right tips and the left little-finger load after --middle-capsule",
    )
    parser.add_argument(
        "--middle-capsule",
        action="store_true",
        help="Fit inscribed middle capsules and retrain from fresh measurements. "
        "Includes --smooth-lift and --preload. Use the cradle court for --support-reference.",
    )
    parser.add_argument(
        "--encoder-trim",
        action="store_true",
        help="Fit a bounded aim residual from the 195 existing encoders. Includes --specialize.",
    )
    parser.add_argument(
        "--foot-load",
        action="store_true",
        help="Refine the post-release leg motion and check paired ONNX flights. Includes --three-stage.",
    )
    parser.add_argument(
        "--steady-grip",
        action="store_true",
        help="Add support refinement for uninterrupted six-fingertip contact. Includes --three-stage.",
    )
    parser.add_argument(
        "--specialize",
        action="store_true",
        help="Blend bounded nominal and varied aim predictions",
    )
    parser.add_argument(
        "--near-reach",
        action="store_true",
        help="Calibrate short-range clipping on training lifts and compare a separate ONNX export in the arena. Includes --three-stage.",
    )
    parser.add_argument(
        "--shallow-entry",
        action="store_true",
        help="Learn a clearance-dependent right-arm correction and compare it with the near-range ONNX. Includes --near-reach.",
    )
    parser.add_argument(
        "--substep-corners",
        action="store_true",
        help="Audit the base ONNX release over 6,144 high-inertia development shots per solver clock. Includes --three-stage.",
    )
    parser.add_argument(
        "--substeps",
        action="store_true",
        help="Train an extra joint-only aim correction for 1 and 0.5 ms solver clocks. Includes --three-stage.",
    )
    parser.add_argument(
        "--substep-release",
        action="store_true",
        help=(
            "Differentiate held commands to fit a bounded arm pulse before "
            "--substeps aim calibration. With --foot-load, also refine the "
            "post-release pitch response on each finer solver clock."
        ),
    )
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument(
        "--notices",
        type=Path,
        help="Asset notice directory for the optional 3D inspector",
    )
    parser.add_argument(
        "--depth-reference",
        type=Path,
        help="Prior run directory with the same trial set and mesh phases for paired contact sections.",
    )
    parser.add_argument(
        "--guide-reference",
        type=Path,
        help="Optional earlier deployment exhibiting the two guide-hand recontacts",
    )
    parser.add_argument(
        "--withdrawal-reference",
        type=Path,
        help="Optional deployment with the #15292 guide-hand recontact",
    )
    parser.add_argument(
        "--support-reference",
        type=Path,
        help="Reference deployment for the support grid. For --steady-grip or --quick-grip with --videos, point to the earlier three_stage/deploy to film interruptions.",
    )
    parser.add_argument(
        "--rise",
        action="store_true",
        help="Refit the queued wrist transfer after --balanced-release, then relearn the launch",
    )
    parser.add_argument(
        "--mixed-rise",
        action="store_true",
        help="Refit support using 2, 1 and 0.5 ms steps after --share-rise",
    )
    parser.add_argument(
        "--prepared-support",
        action="store_true",
        help="Include the early pickup in the multi-clock fit and remeasure both subsequent decisions",
    )
    parser.add_argument(
        "--rise-tail",
        action="store_true",
        help="Fit arm motion after 330 ms. Includes --prepared-support.",
    )
    parser.add_argument(
        "--tail-updates",
        type=int,
        help="Maximum late rise iterations. Includes --rise-tail.",
    )
    parser.add_argument(
        "--tail-keep",
        type=int,
        help="Top late motor demands per integration clock. Includes --rise-tail.",
    )
    parser.add_argument(
        "--finger-exchange",
        action="store_true",
        help="Keep a second supporting finger as the ball rolls. Includes --rise-tail.",
    )
    parser.add_argument(
        "--rolling-exchange",
        action="store_true",
        help="Limit fingertip slip during the late load transfer. Includes --finger-exchange.",
    )
    parser.add_argument(
        "--share-load",
        action="store_true",
        help="Reduce time on a single finger during the rise. Includes --rolling-exchange.",
    )
    parser.add_argument(
        "--balance-transfer",
        action="store_true",
        help="Keep a second finger close and limit middle pad travel. Includes --match-surface-speed.",
    )
    parser.add_argument(
        "--match-surface-speed",
        action="store_true",
        help="Match surface speed as a finger takes load. Includes --friction-margin.",
    )
    parser.add_argument(
        "--friction-margin",
        action="store_true",
        help="Give finger pads friction reserve through lift. Includes --steady-transfer.",
    )
    parser.add_argument(
        "--guard-release",
        action="store_true",
        help="Protect drive limits on the measured release. Includes --guide-release.",
    )
    parser.add_argument(
        "--guide-release",
        action="store_true",
        help="Propose the late fit with the continuous checkpoint. Includes --refresh-release.",
    )
    parser.add_argument(
        "--refresh-release",
        action="store_true",
        help="Fit and recheck the teacher's response to the updated pickup history.",
    )
    parser.add_argument(
        "--steady-transfer",
        action="store_true",
        help="Keep hand support during the late wrist transition. Includes --share-load.",
    )
    parser.add_argument(
        "--tail-selection",
        type=Path,
        help="Select explicit late rise training resets, independently of --support-selection.",
    )
    parser.add_argument(
        "--tail-center",
        action="store_true",
        help="Also train the clean and near-nominal throws. Includes --rise-tail.",
    )
    parser.add_argument(
        "--tail-ridge",
        type=float,
        help="Penalty per shot on five extra late support modes. Includes --rolling-exchange.",
    )
    parser.add_argument(
        "--balance-tips",
        action="store_true",
        help="Limit force peaks and slip on the six supporting tips. Includes --prepared-support.",
    )
    parser.add_argument(
        "--shell-clearance",
        action="store_true",
        help="Check the visible wrist triangles in the pickup fit. Includes --guard-lift.",
    )
    parser.add_argument(
        "--guard-lift",
        action="store_true",
        help="Check the wrist and drive requests for 50 ms after the second decision in the support fit.",
    )
    parser.add_argument(
        "--spread-tip-load",
        action="store_true",
        help="Limit concentration of grip force on one finger. Includes --retain-support.",
    )
    parser.add_argument(
        "--retain-support",
        action="store_true",
        help="Preserve every initially supported 150 ms window at 0.15 N or higher. Includes --limit-tip-slip.",
    )
    parser.add_argument(
        "--limit-tip-slip",
        action="store_true",
        help="Limit individual pad motion in the same 150 ms support interval. Includes --balance-tips.",
    )
    parser.add_argument(
        "--support-reserve",
        action="store_true",
        help="Increase the early drive reserve. Includes --prepared-support.",
    )
    parser.add_argument(
        "--support-selection",
        type=Path,
        help="Training slots from mine_g1_prepared.py. Includes --prepared-support.",
    )
    parser.add_argument(
        "--support-warm-start",
        type=Path,
        help="Continue from a previous early support fit. Includes --prepared-support.",
    )
    parser.add_argument(
        "--support-updates",
        type=int,
        help="Number of early support iterations. Includes --prepared-support.",
    )
    parser.add_argument(
        "--share-rise",
        action="store_true",
        help="Increase load sharing during --rise",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--until")
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("Use a positive worker count")
    steps = list(
        pipeline(
            options.output,
            options.previous,
            options.workers,
            options.physics,
            options.videos,
            options.boundary,
            options.notices,
            options.guide_reference,
            options.withdrawal_reference,
            three_stage=options.three_stage,
            specialize=options.specialize,
            support_reference=options.support_reference,
            depth_reference=options.depth_reference,
            steady_grip=options.steady_grip,
            quick_grip=options.quick_grip,
            low_slip=options.low_slip,
            early_catch=options.early_catch,
            smooth_lift=options.smooth_lift,
            arm_guard=options.arm_guard,
            glide_grip=options.glide_grip,
            damped_catch=options.damped_catch,
            sustained_catch=options.sustained_catch,
            interval_catch=options.interval_catch,
            traction=options.traction,
            preload=options.preload,
            encoder_trim=options.encoder_trim,
            middle_capsule=options.middle_capsule,
            soft_release=options.soft_release,
            balanced_release=options.balanced_release,
            pad_traction=options.pad_traction,
            index_handoff=options.index_handoff,
            substeps=options.substeps,
            substep_release=options.substep_release,
            near_reach=options.near_reach,
            shallow_entry=options.shallow_entry,
            substep_corners=options.substep_corners,
            rise=options.rise,
            share_rise=options.share_rise,
            mixed_rise=options.mixed_rise,
            prepared_support=options.prepared_support,
            support_selection=options.support_selection,
            support_warm_start=options.support_warm_start,
            support_updates=options.support_updates,
            support_reserve=options.support_reserve,
            balance_tips=options.balance_tips,
            limit_tip_slip=options.limit_tip_slip,
            retain_support=options.retain_support,
            spread_tip_load=options.spread_tip_load,
            guard_lift=options.guard_lift,
            shell_clearance=options.shell_clearance,
            rise_tail=options.rise_tail,
            finger_exchange=options.finger_exchange,
            rolling_exchange=options.rolling_exchange,
            share_load=options.share_load,
            steady_transfer=options.steady_transfer,
            refresh_release=options.refresh_release,
            guide_release=options.guide_release,
            guard_release=options.guard_release,
            friction_margin=options.friction_margin,
            match_surface_speed=options.match_surface_speed,
            balance_transfer=options.balance_transfer,
            tail_ridge=options.tail_ridge,
            tail_selection=options.tail_selection,
            tail_center=options.tail_center,
            tail_updates=options.tail_updates,
            tail_keep=options.tail_keep,
            foot_load=options.foot_load,
            share_graphs=options.share_graphs,
        )
    )
    run_steps(parser, options, steps)


if __name__ == "__main__":
    main()
