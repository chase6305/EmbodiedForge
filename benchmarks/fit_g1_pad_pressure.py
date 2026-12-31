"""Fit two banks of G1 arm pulses with contact derivatives.

Start each launch at the state reached by the frozen two-decision teacher.
Use its measured crossing as the reference for the same ball and drive.
Only the pulses change. The inverse is recalibrated on new launches later.
With --traction-from, measure a new reference with the first arm installed.
Optimize an incremental correction against that fixed reference.
--index-handoff adds the 22 ms of transfer before sustained propulsion.
"""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
from fit_g1_ball_response import ResponseAdjustment, _launch, load_actor
from fit_g1_contact import _solve, _worlds_map
from fit_g1_cradle import CORNERS
from g1_contact_loss import FOLLOW, LaunchBatch, MatchedLift
from g1_contact_trials import spec, trial_model
from g1_pressure_trials import OFFSETS

from embodiedforge.basketball.motion import CUP_END, contract
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# Development profiles selected for late onset, high load or low foot
# reaction. The extra set changes the pad signs independently of the drive.
SMALL = (16, 20, 22, 104, 40, 48, 105, 17, 56, 121, 80, 83, 91, 87, 71, 27)
LARGE = (8, 41, 9, 12, 13, 15, 40, 44, 75, 67, 79, 71, 83, 82, 91, 59)

# Drive, radius sign, pad signs, forward range and lateral direction.
# Cover both lateral directions with new encoder draws. The far groups
# include a second approach after separation. The near groups have
# exceptionally shallow arcs. A negative lateral offset can briefly
# unload the middle finger during the transfer to the index.
BOUNDARIES = (
    (79, 1, (-1, -1, 1, -1), 3.20, 1),
    (79, 1, (-1, -1, -1, -1), 3.20, 1),
    (75, 1, (-1, -1, 1, -1), 3.20, 1),
    (46, 1, (-1, 1, -1, 1), 2.00, -1),
    (47, 1, (1, 1, -1, -1), 2.00, -1),
    (42, 1, (1, -1, -1, 1), 2.00, -1),
    (75, 1, (-1, -1, 1, -1), 3.20, -1),
    (79, 1, (-1, -1, -1, -1), 2.60, -1),
    (79, 1, (-1, -1, 1, 1), 2.00, -1),
    (79, -1, (-1, -1, -1, 1), 3.20, 1),
    (75, -1, (-1, -1, -1, 1), 2.60, -1),
    (44, 1, (1, 1, 1, -1), 3.20, 1),
    (45, 1, (-1, -1, 1, -1), 2.00, 1),
    (70, 1, (-1, -1, 1, -1), 2.60, -1),
)


def varied():
    for sign, group, extra in (
        (-1, SMALL, (82, 85, 86, 88, 20, 22)),
        (1, LARGE, (39, 53, 14, 37, 69, 71)),
    ):
        for i in group:
            pads = [0.03997 * (-1) ** (i // 2**j) for j in range(4)]
            yield CORNERS[i], (sign * 1.502, *pads)
        for i in extra:
            rng = np.random.default_rng([i, sign + 1, 76508])
            pads = rng.choice([-1, 1], 4) * 0.0405
            yield CORNERS[i], (sign * 1.49, *pads)
    # Revisit late pointer contact and subsequent middle-finger unloading
    # with independent sensor draws and a different sampling of ranges.
    for sign, group in ((-1, (71, 83)), (1, (79, 102, 100, 109))):
        for i in group:
            pads = [0.0401 * (-1) ** (i // 2**j) for j in range(4)]
            yield CORNERS[i], (sign * 1.51, *pads)


def forecast_cases():
    """Vary direction independently of pad response, including the nominal ball."""
    for i, setting in enumerate(varied()):
        if i < 12 or 22 <= i < 34:
            yield setting
    for i in (16, 44, 46, 70, 79, 102):
        yield CORNERS[i], (0.0, 0.0, 0.0, 0.0, 0.0)
    for index, i in enumerate((44, 45, 46, 67, 71, 75, 79, 82, 102, 109)):
        signs = 11 if index % 3 != 2 else 9
        pads = tuple(0.0401 * (-1) ** (signs // 2**j) for j in range(4))
        yield CORNERS[i], (0.0, *pads)
    for j, i in enumerate((4, 44, 71, 79)):
        rng = np.random.default_rng([i, 7691821])
        pads = rng.choice([-0.039, 0.039], 4)
        yield CORNERS[i], (0.736 * (-1) ** j, *pads)


def scenarios(forecast=False):
    for profile, change in forecast_cases() if forecast else varied():
        yield profile, change, None
    if forecast:
        for i, sign, distance, side, queues in (
            (44, 1, 2.60, 1, (0, 4)),
            (46, 1, 3.20, 1, (0, 4)),
            (67, 1, 2.60, -1, (0, 4)),
            (71, 1, 3.20, -1, (0, 4)),
            (71, 1, 3.20, 1, (7, 10)),
            (102, -1, 3.20, -1, (7, 10)),
        ):
            change = (sign * 1.508, -0.0401, -0.0401, 0.0401, -0.0401)
            yield CORNERS[i], change, (distance, side, queues)
    for i, sign, signs, distance, side in BOUNDARIES:
        change = (sign * 1.508, *(0.0401 * s for s in signs))
        queues = (0, 4) if i in (44, 45, 70) else (7, 10)
        yield CORNERS[i], change, (distance, side, queues)


def batch(
    source,
    actor,
    index,
    profile,
    change,
    target=None,
    *,
    guide=None,
    pad_traction=False,
    index_handoff=False,
    handoff_revision=1,
):
    import torch
    from g1_ball_trials import actor_lift

    from embodiedforge.basketball.adaptive_fit import _initial

    rng = np.random.default_rng([index, 5622801])
    lag = np.repeat([0, 10], len(OFFSETS))
    if index % 5 == 1:
        lag[6:10] = [4, 7, 4, 7]
    if target is not None:
        lag = np.repeat(target[2], len(OFFSETS))
    offsets = np.tile(OFFSETS, (2, 1))
    offsets *= rng.uniform(0.983, 1.004, offsets.shape)
    n = len(lag)
    model = trial_model(source, spec(profile), change)
    initial, base = _initial(model, offsets)
    joints, states = actor_lift(
        model, initial, base, lag, actor, sigma=0.000193, seed=194587 + index
    )
    distance = np.array([2.0, 2.6, 3.2])[rng.permutation(n) % 3]
    y = rng.choice([-0.0235, 0.0235], n)
    if actor.ball_response.forecast is not None:
        # Load-transfer stress is highest when the lateral reset and
        # target point in the same direction. Also retain random bearings.
        if abs(change[0]) < 1.0:
            y[:] = 0.0235 * np.sign(offsets[:, 1])
    if target is not None:
        distance[:] = target[0]
        y[:] = target[1] * 0.0235
    targets = np.column_stack((distance, distance * y))
    obs = torch.from_numpy(np.column_stack((targets, joints)))
    aim = actor.corrected_aim(obs)
    release = actor.commands_for_aim(obs, aim).numpy()
    tail = np.tile(base[CUP_END : CUP_END + FOLLOW], (n, 1, 1))
    commands = np.concatenate((release, tail), axis=1)
    reference = commands
    if guide is not None:
        from g1_guide_start import reference_commands

        reference = reference_commands(commands, actor.pulses.numpy(), guide)
    trace, crossing = _launch(model, states, reference)
    response = actor.ball_response
    x = obs[:, 2:] - actor.center
    _, mm, shift = response.observe(x)
    drive = actor.drive_signal(obs[:, 2:] - shift)
    signals = response.features(
        *actor.aim_coordinates(aim), drive, x, mm, target=obs[:, :2]
    )
    return LaunchBatch(
        states[:, 1:],
        commands,
        crossing.numpy(),
        signals.numpy(),
        "taper",
        MatchedLift(change, trace, onset=True, forecast=response.forecast is not None),
        pad_traction=pad_traction,
        index_handoff=index_handoff,
        handoff_revision=handoff_revision,
    )


def load_teacher(source, initial, readout, teacher, projection):
    import torch
    from fit_g1_ball_inverse import install_pressure

    from embodiedforge.basketball.policy import read_policy

    model, base, expected, info = load_actor(source, initial, readout)
    actor = read_policy(model, teacher).requires_grad_(False)
    run = json.loads((teacher / "run.json").read_bytes())
    meta = json.loads((projection / "run.json").read_bytes())
    if (
        run["kind"] != "g1-ball-response-inverse"
        or run["initial_sha256"] != base.source_sha256
        or run.get("pulses_sha256") is not None
        or actor.ball_response is None
        or actor.ball_response.pressure is not None
        or actor.lift_feedback is None
        or any(
            run[k] != info[k]
            for k in ("court_sha256", "lift_sha256", "readout_sha256", "pairs_sha256")
        )
        or meta["kind"] != "g1-encoder-pressure"
        or meta["teacher_sha256"] != actor.source_sha256
        or meta["court_sha256"] != info["court_sha256"]
        or meta["lift_sha256"] != info["lift_sha256"]
    ):
        raise ValueError("Projection, inverse, pickup and court must match")
    weights = dict(actor.named_parameters())
    for name, value in expected.named_parameters():
        if name.startswith("ball_response.inverse."):
            continue
        if name not in weights or not torch.equal(weights[name], value):
            raise ValueError(f"Teacher changed a frozen parameter: {name}")
    install_pressure(actor.ball_response, projection, meta["pressure_sha256"])
    return model, base, actor, info, meta


def guide_profiles():
    """Check support on opposite sides of the long-range shot."""
    for i, size, pads, side, delays in (
        (7, -1, 7, 1, (0, 4)),
        (23, -1, 7, 1, (0, 7)),
        (77, 1, 11, -1, (4, 7)),
        (79, 1, 11, -1, (4, 7)),
        (77, 1, 15, 1, (7, 10)),
        (75, 1, 15, 1, (4, 7)),
    ):
        rubber = tuple(0.04025 * (-1) ** (pads // 2**j) for j in range(4))
        yield CORNERS[i], (1.501 * size, *rubber), (3.20, side, delays)


def rise_guide_profiles():
    """Stress guide-hand separation after a change of lift.

    A heavy ball with nominal diameter can meet the withdrawing little
    finger a second time on long shots. Include the two shorter command
    queues and both lateral directions, with independent training noise.
    """
    for i, radius, pads, side, queues in (
        (79, 0.0, None, 1, (0, 4)),
        (79, 0.0, 5, 1, (0, 7)),
        (79, 0.0, 10, 1, (4, 10)),
        (79, 0.0, 5, -1, (0, 4)),
        (79, 1.50, 5, 1, (0, 4)),
        (79, -1.50, 10, 1, (0, 7)),
        (75, 0.0, 5, 1, (0, 4)),
        (77, 0.0, 10, -1, (0, 7)),
    ):
        rubber = (
            (0.0,) * 4
            if pads is None
            else tuple(0.04 * (-1) ** (pads // 2**j) for j in range(4))
        )
        yield CORNERS[i], (radius, *rubber), (3.20, side, queues)


def arm_values(path, digest, shape):
    if file_sha256(path) != digest:
        raise ValueError("The fitted pressure arm has changed")
    weights = np.load(path, allow_pickle=False)
    if (
        weights.dtype != np.float64
        or weights.shape != tuple(shape)
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Malformed pressure arm")
    return weights


def restore_anchor(directory, report, actor):
    """Use the same full pulse table for both training and replay at step zero."""
    import torch

    arm = actor.ball_response.arm
    prior = report.get("traction_from")
    if prior is None:
        if arm.count_nonzero():
            raise ValueError("Expected a fixed arm before the first pressure fit")
        return np.zeros(tuple(arm.shape))
    if report.get("guide_mm") or not report.get("pressure_forecast"):
        raise ValueError("Pad traction must start from an existing forecast arm")
    values = arm_values(directory / "anchor.npy", prior["arm_sha256"], arm.shape)
    arm.copy_(torch.from_numpy(values))
    return values


def start_traction(directory, projection, model, base, actor, info, meta):
    """Bind a refinement to one previous pressure fit with the identical readout."""
    from fit_g1_ball_inverse import pressure_path

    from embodiedforge.basketball.hand_geometry import has_middle_capsule

    prior = json.loads((directory / "run.json").read_bytes())
    if (
        not has_middle_capsule(model)
        or actor.ball_response.forecast is None
        or prior["kind"] != "g1-pad-pressure"
        or "traction_from" in prior
        or not prior["stages"]
        or not prior["pressure_forecast"]
        or prior["initial_sha256"] != base.source_sha256
        or prior["teacher_sha256"] != actor.source_sha256
        or prior["contract"] != contract(model)
        or prior["pressure_sha256"] != meta["pressure_sha256"]
        or prior["pressure_sha256"] != file_sha256(pressure_path(directory))
        or prior["projection_sha256"] != file_sha256(projection / "run.json")
        or any(
            prior[key] != info[key]
            for key in ("court_sha256", "lift_sha256", "readout_sha256", "pairs_sha256")
        )
    ):
        raise ValueError("Expected the original pressure fit on the same capsule court")
    path = directory / f"arm-{len(prior['stages']) - 1}.npy"
    digest = prior["stages"][-1]["sha256"]
    values = arm_values(path, digest, actor.ball_response.arm.shape)
    return values, dict(
        arm_sha256=digest,
        run_sha256=file_sha256(directory / "run.json"),
        accepted=len(prior["stages"]),
    )


def accepts_handoff(old, new):
    """Check unrounded physical metrics from complete contact rollouts.

    Permit recovery from an initially weak pad, and preserve the minimum
    continuous lead up to 6 ms. Keep the teacher's aim within 17 mm on the
    descending crossing. These are proposal checks, not a swish test.
    """
    return (
        new["peak_demand_fraction"] < 1.0
        and new["min_push_pad_n"] >= min(1.5, old["min_push_pad_n"])
        and new["min_handoff_lead_ms"] >= min(6.0, old["min_handoff_lead_ms"])
        and new["max_training_error_cm"] <= max(1.7, old["max_training_error_cm"])
        and new["contact_break_ticks"] <= old["contact_break_ticks"]
        and new["min_foot_n"] >= min(5.0, old["min_foot_n"])
        and new["min_late_guide_gap_mm"] >= min(0.45, old["min_late_guide_gap_mm"])
    )


def fit(
    source,
    initial,
    readout,
    teacher,
    projection,
    output,
    workers,
    updates,
    guide_mm=0.0,
    share_graphs=False,
    traction_from=None,
    index_handoff=False,
    handoff_revision=None,
):
    import torch

    if handoff_revision is not None and (
        not index_handoff
        or type(handoff_revision) is not int
        or handoff_revision not in (1, 2, 3)
    ):
        raise ValueError("Expected a known --index-handoff revision")
    revision = handoff_revision or (3 if index_handoff else 1)
    if index_handoff and traction_from is None:
        raise ValueError("Index handoff needs --traction-from with a pressure arm")
    if min(workers, updates) < 1:
        raise ValueError("Use positive worker and update counts")
    if not np.isfinite(guide_mm) or guide_mm < 0:
        raise ValueError("Expected a finite nonnegative guide clearance")
    torch.set_num_threads(1)
    model, base, actor, info, meta = load_teacher(
        source, initial, readout, teacher, projection
    )
    forecast = actor.ball_response.forecast is not None
    if guide_mm and not forecast:
        raise ValueError("Guide initialization requires a pressure forecast")
    refining = traction_from is not None
    prior = {}
    if refining:
        if guide_mm:
            raise ValueError("Do not apply the guide proposal twice")
        values, parent = start_traction(
            traction_from, projection, model, base, actor, info, meta
        )
        prior["traction_from"] = parent
        if index_handoff:
            prior["index_handoff"] = True
            if revision > 1:
                prior["handoff_revision"] = revision
    output.mkdir(parents=True, exist_ok=False)
    if refining:
        np.save(output / "anchor.npy", values, allow_pickle=False)
        restore_anchor(output, dict(prior, pressure_forecast=forecast), actor)
    from fit_g1_ball_inverse import pressure_path

    inputs = pressure_path(projection)
    copyfile(inputs, output / inputs.name)
    settings = list(scenarios(forecast))
    guide = None
    if guide_mm:
        from g1_guide_start import propose

        first = len(settings) - len(BOUNDARIES)
        probes = (
            (settings[i][0], batch(source, actor, i, *settings[i]))
            for i in range(first, first + 3)
        )
        guide = propose(source, actor, probes, guide_mm)
    rise_guide = False
    if guide_mm or refining:
        settings.extend(guide_profiles())
        nominal = json.loads((initial / "run.json").read_bytes())
        rise_guide = bool(nominal.get("rise_run_sha256"))
        if rise_guide:
            settings.extend(rise_guide_profiles())
    profiles = [profile for profile, _, _ in settings]
    batches = [
        batch(
            source,
            actor,
            i,
            *setting,
            guide=guide,
            pad_traction=refining,
            index_handoff=index_handoff,
            handoff_revision=revision,
        )
        for i, setting in enumerate(settings)
    ]
    features = np.vstack([b.features for b in batches])
    adjust = ResponseAdjustment(base, actor, model, len(features))
    adjust.margin = 0.0085 if forecast else 0.0105
    adjust.regularizer *= 11 if forecast else 16
    if refining:
        adjust.margin = 0.010
        adjust.regularizer *= 2
    if forecast:
        adjust.regularizer[1:] *= 1.25
        adjust.regularizer[:, 13::17] *= 6
    else:
        # The first component in each bank is the radius gate itself.
        adjust.regularizer[1:7] *= 1.35
        adjust.regularizer[8:] *= 1.35
    reports = []
    with _worlds_map(
        source,
        profiles,
        batches,
        actor.pulses.numpy(),
        workers,
        share_graphs=share_graphs,
    ) as evaluate:
        for step in _solve(
            adjust,
            features,
            evaluate,
            updates,
            first_step=guide,
            accept=accepts_handoff if revision >= 3 else None,
        ):
            path = output / f"arm-{len(reports)}.npy"
            np.save(path, actor.ball_response.arm.numpy(), allow_pickle=False)
            reports.append(dict(history=[step], sha256=file_sha256(path)))
            print(json.dumps(step, allow_nan=False), flush=True)
    margin = actor.command_margin(model)
    if not reports or margin["min_margin_rad"] <= adjust.margin:
        raise ArithmeticError("Inadequate margin on pressure-corrected arm commands")
    write_json(
        output / "run.json",
        dict(
            share_graphs=share_graphs,
            kind="g1-pad-pressure",
            initial_sha256=base.source_sha256,
            teacher_sha256=actor.source_sha256,
            contract=contract(model),
            pairs_sha256=info["pairs_sha256"],
            readout_sha256=info["readout_sha256"],
            lift_sha256=info["lift_sha256"],
            court_sha256=info["court_sha256"],
            pressure_sha256=meta["pressure_sha256"],
            pressure_forecast=forecast,
            guide_mm=guide_mm,
            rise_guide=rise_guide,
            projection_sha256=file_sha256(projection / "run.json"),
            stages=reports,
            updates=updates,
            command_bounds=margin,
            **prior,
        ),
    )


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for name in ("source", "initial", "readout", "teacher", "projection", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--updates", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--index-handoff",
        action="store_true",
        help="Refine contact onset and velocity before the right fingertips push together",
    )
    parser.add_argument(
        "--handoff-revision",
        type=int,
        choices=(1, 2, 3),
        help="Reproduce the speed (1), crossing (2), or guarded (3, default) fit",
    )
    parser.add_argument(
        "--traction-from",
        type=Path,
        help="Refine the given pressure fit with sliding and guide transfer losses",
    )
    parser.add_argument(
        "--guide-mm",
        type=float,
        default=0.0,
        help="Propose a common guide withdrawal from the gap gradient",
    )
    fit(**vars(parser.parse_args()))
