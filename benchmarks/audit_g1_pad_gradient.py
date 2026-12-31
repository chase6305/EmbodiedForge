"""Compare the pressure objective's analytic derivatives to native rollouts.

Probe both size banks and two positions along the accepted arm update.
Hold observed encoder windows and aims fixed, just as in the pulse fit.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from fit_g1_ball_inverse import pressure_path
from fit_g1_pad_pressure import (
    BOUNDARIES,
    arm_values,
    batch,
    guide_profiles,
    load_teacher,
    restore_anchor,
    rise_guide_profiles,
    scenarios,
)
from g1_contact_check import native_derivative
from g1_contact_loss import World
from g1_contact_trials import spec

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def _relative(a, b):
    return abs(a - b) / max(1.0, abs(a), abs(b))


def compare(world, weights, direction, step, *, equilibrium=False):
    """Retain the single-step deployment check alongside any solver study."""

    def center():
        contacts = [] if equilibrium else None
        rows = world.evaluate(weights, True, contacts=contacts)
        # NormalEquations accumulates J.T @ r for squared residuals.
        slopes = [
            loss.gradient @ (features @ direction)
            for (loss, _), features in zip(rows, world.batch.features, strict=True)
        ]
        return (
            float(2 * sum(slopes)),
            float(sum(loss.loss for loss, _ in rows)),
            float(2 * sum(map(abs, slopes))),
            np.stack(contacts) if equilibrium else None,
        )

    def total(scale):
        contacts = [] if equilibrium else None
        rows = world.evaluate(weights + scale * direction, False, contacts=contacts)
        add = math.fsum if refined else sum
        return (
            float(add(loss.loss for loss, _ in rows)),
            np.stack(contacts) if equilibrium else None,
        )

    refined = False
    analytic, loss, norm, active = center()
    positive, right = total(step)
    negative, left = total(-step)
    measured = (positive - negative) / (2 * step)
    direct = dict(
        analytic=analytic,
        measured=measured,
        relative_error=_relative(analytic, measured),
        loss=loss,
    )
    if not equilibrium:
        return direct

    # When individual slopes nearly cancel, subtracting large objective
    # values can amplify small changes in where the solver stops. Only
    # the numerical reference is refined. Preserve the deployed tangent
    # and require both center traces to use the very same contact pairs.
    opt = world.sim.model.opt
    original = opt.tolerance, opt.iterations
    refined = True
    try:
        opt.tolerance = min(original[0], 1e-18)
        opt.iterations = max(original[1], 80)
        strict, strict_loss, _, reference = center()
        if not np.array_equal(active, reference):
            raise ArithmeticError("Solver refinement changed the contact set")
        native = native_derivative(total, reference, scale=20.0)
        solver = dict(tolerance=opt.tolerance, iterations=opt.iterations)
    finally:
        opt.tolerance, opt.iterations = original
    return dict(
        analytic=analytic,
        loss=loss,
        measured=native["native"],
        relative_error=_relative(analytic, native["native"]),
        nominal=dict(
            **direct,
            sum_abs_slopes=norm,
            same_contacts=np.array_equal(right, active)
            and np.array_equal(left, active),
            tolerance=original[0],
            iterations=original[1],
            step=step,
        ),
        reference=dict(
            **native,
            **solver,
            loss=strict_loss,
            analytic=strict,
            relative_error=_relative(strict, native["native"]),
        ),
    )


def audit(
    source,
    initial,
    readout,
    teacher,
    projection,
    pulses,
    output,
    *,
    step=2e-7,
    equilibrium=False,
):
    import torch

    if not np.isfinite(step) or step <= 0:
        raise ValueError("Use a finite positive finite-difference step")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    _, base, actor, _, bank = load_teacher(
        source, initial, readout, teacher, projection
    )
    fit = json.loads((pulses / "run.json").read_bytes())
    path = pulses / f"arm-{len(fit['stages']) - 1}.npy"
    if (
        fit["kind"] != "g1-pad-pressure"
        or fit["teacher_sha256"] != actor.source_sha256
        or fit["initial_sha256"] != base.source_sha256
        or fit["pressure_sha256"] != bank["pressure_sha256"]
        or fit["pressure_sha256"] != file_sha256(pressure_path(pulses))
        or fit["projection_sha256"] != file_sha256(projection / "run.json")
    ):
        raise ValueError("Verify the same court, teacher, readout and arm fit")
    anchor = restore_anchor(pulses, fit, actor)
    # The native commands already include the anchor. Both the evaluated
    # weights and the direction of the solve are relative corrections.
    arm = arm_values(path, fit["stages"][-1]["sha256"], anchor.shape) - anchor
    if not np.any(arm):
        raise ValueError("A nonzero pressure update is required for the sweep")
    refining = "traction_from" in fit
    guide = None
    if fit.get("guide_mm"):
        guide_path = pulses / "arm-0.npy"
        if file_sha256(guide_path) != fit["stages"][0]["sha256"]:
            raise ValueError("Verify the guide clearance step used during fitting")
        guide = np.load(guide_path, allow_pickle=False)
    settings = list(scenarios(actor.ball_response.forecast is not None))
    records = []
    first = len(settings) - len(BOUNDARIES)
    indices = [0, 14, 22, 31, first, first + 3]
    if refining:
        indices.extend((len(settings), len(settings) + 2))
    if refining or guide is not None:
        settings.extend(guide_profiles())
    if fit.get("rise_guide"):
        if not (refining or guide is not None):
            raise ValueError("A rise guide audit needs the original training cases")
        indices.extend((len(settings), len(settings) + 1))
        settings.extend(rise_guide_profiles())
    for i in indices:
        profile, change, target = settings[i]
        launches = batch(
            source,
            actor,
            i,
            profile,
            change,
            target,
            guide=guide,
            pad_traction=refining,
            index_handoff=fit.get("index_handoff", False),
            handoff_revision=fit.get("handoff_revision", 1),
        )
        world = World(source, spec(profile), False, launches, actor.pulses.numpy())
        rng = np.random.default_rng([862375, i])
        directions = (arm, rng.normal(size=arm.shape))
        for t, direction in zip((0.0, 1.0), directions, strict=True):
            normalized = direction / np.linalg.norm(direction)
            check = compare(world, t * arm, normalized, step, equilibrium=equilibrium)
            print(i, t, check, flush=True)
            records.append(dict(profile=i, radius_mm=change[0], progress=t, **check))
        del world
    errors = np.array([r["relative_error"] for r in records])
    if not np.isfinite(errors).all() or errors.max() > 0.001:
        raise ArithmeticError("Derivative differs from the native rollout")
    metadata = dict(kind="g1-pressure-gradient", step=step)
    if equilibrium:
        strict = np.array([r["reference"]["relative_error"] for r in records])
        if not np.isfinite(strict).all() or strict.max() > 0.001:
            raise ArithmeticError("Refined derivative differs from the native rollout")
        metadata = dict(
            kind="g1-pressure-gradient-equilibrium",
            method="median of three same-contact central differences",
            max_reference_error=float(strict.max()),
            max_nominal_error=max(r["nominal"]["relative_error"] for r in records),
        )
    write_json(
        output,
        dict(
            **metadata,
            pressure_run_sha256=file_sha256(pulses / "run.json"),
            max_relative_error=float(errors.max()),
            checks=records,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "source",
        "initial",
        "readout",
        "teacher",
        "projection",
        "pulses",
        "output",
    ):
        parser.add_argument(name, type=Path)
    parser.add_argument("--step", type=float, default=2e-7)
    parser.add_argument(
        "--equilibrium",
        action="store_true",
        help="Also use a tighter numerical solver and three contact-preserving steps. "
        "Keep the single-step diagnostic in the separate equilibrium report.",
    )
    audit(**vars(parser.parse_args()))
