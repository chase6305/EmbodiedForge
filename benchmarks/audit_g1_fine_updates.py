"""Replay accepted G1 pickup pulses on every training window.

Recheck contact-aware directional derivatives at each local fit boundary.
By default only scores and derivatives are recomputed. Use --refit to
repeat the optimization on selected passes, including step selection.
Use --wrist-range to restart individual long-delay fits at their recorded
boundaries. All paths use the frozen upstream calibrations and training resets.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fit_g1_fine_delay as train
import g1_fine_delay as apg
import g1_fine_grip_apg as pickup
import g1_fine_lift as lift
import g1_shell_loss as shell
import numpy as np
import torch

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def stages(mode, steps):
    """List the objective used at every accepted pulse and its starting point."""
    if (
        mode not in apg.MODES
        or type(steps) is not int
        or not 1 <= steps <= apg.MAX_STEPS[mode]
    ):
        raise ValueError("Invalid pickup pass")
    initial = {
        "delay": apg.Wrist,
        "pressure": apg.SupportPressure,
        "near": apg.Pressure,
    }
    boundaries = [(0, initial[mode])]
    if mode == "delay":
        boundaries.extend((i, world) for i, world, _ in apg.REFINEMENTS if i < steps)
    return [
        (i, j, world)
        for (i, world), j in zip(
            boundaries, [v[0] for v in boundaries[1:]] + [steps], strict=True
        )
    ]


def check_values(actual, archived):
    # The accepted line-search fraction is a training decision. Re-evaluate
    # every measured field, including the objective and action regularizers.
    expected = {k: v for k, v in archived.items() if k != "fraction"}
    if actual.keys() != expected.keys():
        raise ValueError(
            f"Different objective fields: {actual.keys() ^ expected.keys()}"
        )
    for k, v in expected.items():
        if not np.isfinite(actual[k]) or not np.isfinite(v):
            raise ArithmeticError(f"Nonfinite score for {k}")
        np.testing.assert_allclose(actual[k], v, rtol=1e-12, atol=1e-12, err_msg=k)
    return max(abs(actual[k] - v) / max(1.0, abs(v)) for k, v in expected.items())


def audit(pool, xml, mode, data, waves, history, checks, *, gradients_only=False):
    programs = pickup.ContactPrograms()
    meshes = shell.visible(None)
    expected = len(waves)
    if expected != len(history):
        raise ValueError("Inconsistent trajectory count")
    snapshots = []
    derivatives = []
    for first, last, world in stages(mode, expected - 1):
        # The derivative audit selects the first window on each clock.
        indices = range(len(data["factor"]))
        if gradients_only:
            indices = [int(np.flatnonzero(data["factor"] == f)[0]) for f in (2, 4)]
        shots = [
            world(xml, {name: v[i] for name, v in data.items()}, programs, meshes)
            for i in indices
        ]
        print(mode, world.__name__, first, last, len(shots), flush=True)
        reports = lift.audit(shots, waves[first : last + 1])
        for row in reports:
            row["index"] += first
            if row != checks[len(derivatives)]:
                raise ArithmeticError(
                    f"Changed directional derivative for {mode} at {row['index']}"
                )
            derivatives.append(row)
        if not gradients_only:
            for i in range(first + bool(first), last + 1):
                pulse = waves[i]
                if first:
                    _, actual = apg.reserve_evaluation(
                        pool,
                        shots,
                        pulse,
                        np.empty((*pulse.shape, 0)),
                        waves[first, :, 15:],
                    )
                else:
                    # Supply the exact archived pulse as a single column.
                    # No tangent columns or linear solve are needed here.
                    _, actual = apg.evaluate(
                        pool,
                        shots,
                        np.ones(1),
                        np.zeros_like(pulse[:, 15:]),
                        False,
                        pulse[..., None],
                    )
                error = check_values(actual, history[i])
                snapshots.append(
                    dict(
                        index=i,
                        objective=world.__name__,
                        measurements=actual,
                        error=error,
                    )
                )
                print(mode, i, "checks", len(derivatives), "error", error, flush=True)
        del shots
    if derivatives != checks or (
        not gradients_only and [r["index"] for r in snapshots] != list(range(expected))
    ):
        raise ArithmeticError("Incomplete pickup replay")
    return dict(
        windows=len(data["factor"]), snapshots=snapshots, derivatives=derivatives
    )


def wrist_stages(total, bounds):
    """Select full local fits. Each cell spans one objective and one basis."""
    if len(bounds) != 2 or any(type(i) is not int for i in bounds):
        raise ValueError("Expected two wrist indices")
    start, stop = bounds
    selected = [
        (block, i, j, world)
        for block, (i, j, world) in enumerate(stages("delay", total))
        if start <= i and j <= stop
    ]
    if not selected or selected[0][1] != start or selected[-1][2] != stop:
        raise ValueError("Wrist indices must delimit complete optimization stages")
    return selected


def refit_wrist(pool, xml, data, waves, history, checks, bounds, digest):
    """Repeat each line search independently from its verified boundary pulse."""
    result = []
    for block, i, j, world in wrist_stages(len(waves) - 1, bounds):
        if i == 0:
            scores, actual, reports = apg.fit(xml, data, pool, j, "delay")
        else:
            basis = next(
                b for begin, cls, b in apg.REFINEMENTS if begin == i and cls is world
            )
            programs = pickup.ContactPrograms()
            meshes = shell.visible(None)
            shots = [
                world(xml, {k: v[m] for k, v in data.items()}, programs, meshes)
                for m in range(len(data["factor"]))
            ]
            # Only the last pulse of this prefix is used for the next fit.
            # Copy it so the reference remains immutable during the comparison.
            prefix = history[: i + 1], waves[: i + 1].copy(), []
            scores, actual, reports = apg.refine_reserve(
                pool, shots, prefix, j - i, i, basis
            )
            del shots
        np.testing.assert_array_equal(actual, waves[: j + 1])
        # The beginning and end are checked at both native integration rates.
        if (
            scores != history[: j + 1]
            or len(reports) != 4
            or reports != checks[4 * block : 4 * block + 4]
        ):
            raise ArithmeticError(f"Changed wrist optimization at {i} to {j}")
        result.append(
            dict(
                stage=world.__name__,
                first=i,
                last=j,
                windows=len(data["factor"]),
                history=scores[i + 1 :],
                checks=reports,
                pulses=digest,
                matched=True,
            )
        )
    return result


def refit_pass(pool, xml, mode, data, epochs, archive, output):
    """Repeat a whole local optimization, including trial step selection."""
    history, waves, checks = apg.fit(xml, data, pool, epochs, mode)
    train.validate_waves(waves, epochs)
    train.record(output, (history, waves, checks))
    digest = file_sha256(output / "pulses.npy")
    if digest != file_sha256(archive / "pulses.npy"):
        raise ArithmeticError(f"Changed {mode} pulse trajectory")
    for name in ("checks.json", "history.json"):
        if train.fit.read(output / name) != train.fit.read(archive / name):
            raise ArithmeticError(f"Changed {mode} {name}")
    return dict(
        windows=len(data["factor"]),
        updates=len(waves) - 1,
        fractions=[row["fraction"] for row in history[1:]],
        checks=len(checks),
        history=train.fit.hashes(output),
    )


def run(
    finger,
    output,
    *,
    plan,
    workers=1,
    gradients_only=False,
    refit=False,
    modes=None,
    wrist_range=None,
):
    if sum((gradients_only, refit, wrist_range is not None)) > 1:
        raise ValueError("Choose one update audit or refit method")
    if wrist_range is not None:
        if modes is not None:
            raise ValueError("A wrist range only applies to the delay pass")
        modes = ("delay",)
    if type(workers) is not int or workers < 1:
        raise ValueError("Positive worker count required")
    parent, source = finger / "traction", finger / "delay"
    manifest = train.validate(finger, parent, source)
    available = manifest["epochs"]
    if wrist_range is not None:
        wrist_stages(available["delay"], wrist_range)
    if modes is None:
        modes = tuple(available)
    if not modes or len(set(modes)) != len(modes) or not set(modes) <= set(available):
        raise ValueError("Select distinct recorded pickup passes")
    digest = file_sha256(source / "frozen.json")
    actor = train.fit.load_actor(
        Deployment(parent / "deploy"), parent / "train/checkpoint.json"
    )
    xml = finger / "clearance/deploy/court.xml"
    training = {k for k in train.schedule(finger, plan, "complete") if k[2] == "train"}
    output.mkdir(parents=True, exist_ok=False)
    result = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for mode in apg.MODES:
            if mode not in available:
                continue
            history = source / "history" / mode
            pulses, early, launch = (
                np.load(history / (k + ".npy"), allow_pickle=False)
                for k in ("pulses", "lift", "launch")
            )
            train.validate_waves(pulses, available[mode])
            if mode in modes:
                inputs = source / "inputs" / mode
                rows, _ = train.selection(inputs, training)
                samples = train.samples(inputs, rows, actor, mode)
                if wrist_range is not None:
                    result[mode] = refit_wrist(
                        pool,
                        xml,
                        samples,
                        pulses,
                        train.fit.read(history / "history.json")["history"],
                        train.fit.read(history / "checks.json")["reports"],
                        wrist_range,
                        file_sha256(history / "pulses.npy"),
                    )
                elif refit:
                    result[mode] = refit_pass(
                        pool,
                        xml,
                        mode,
                        samples,
                        available[mode],
                        history,
                        output / mode,
                    )
                else:
                    result[mode] = audit(
                        pool,
                        xml,
                        mode,
                        samples,
                        pulses,
                        train.fit.read(history / "history.json")["history"],
                        train.fit.read(history / "checks.json")["reports"],
                        gradients_only=gradients_only,
                    )
            train.calibration.install(actor, mode, pulses[-1], early, launch)
    if (
        digest != file_sha256(source / "frozen.json")
        or train.validate(finger, parent, source) != manifest
    ):
        raise ValueError("Changed pickup history")
    kind = "g1-pickup-refit" if refit else "g1-pickup-update-audit"
    report = dict(
        kind="g1-wrist-search" if wrist_range is not None else kind,
        simulation_only=True,
        frozen=digest,
        plan=file_sha256(plan),
        gradients_only=gradients_only,
        records=result,
    )
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("finger", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--gradients-only", action="store_true")
    method.add_argument("--refit", action="store_true")
    method.add_argument(
        "--wrist-range",
        type=int,
        nargs=2,
        metavar=("START", "STOP"),
        help="Recompute complete long-delay fits between two saved pulse indices",
    )
    parser.add_argument("--modes", nargs="+", choices=apg.MODES)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
