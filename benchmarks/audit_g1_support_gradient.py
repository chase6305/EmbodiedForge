"""Check active-contact directional derivatives of the early support fit.

Use the same pre-step loads and signed gaps as training. Compare the loss
with two independent native MuJoCo trajectories for each direction. Each
profile includes motor queueing before the active control interval.
"""

import argparse
import json
from pathlib import Path

import g1_catch_cases as cases
import g1_catch_loss as catch
import g1_support_slide as slide
import numpy as np
from fit_g1_lift_feedback import system
from fit_g1_support import PENALTIES, UPDATES, domains, shot_count
from g1_ball_trials import SHOTS
from g1_contact_check import native_derivative as _native_derivative
from g1_lift_readout import SUPPORT_MODES, support_waves, support_window
from g1_support_continuity import QUICK_UPDATES
from g1_support_continuity import UPDATES as REFINEMENTS
from g1_support_loss import WIDTH, Support

from embodiedforge.basketball import grip_history as grip
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

CATCH_START = len(QUICK_UPDATES) + len(slide.UPDATES)


def stage_waves(history, stage, window):
    """Reconstruct a training snapshot, preserving the prequeue's time origin."""
    if window.preset and stage >= CATCH_START:
        base = support_waves(history[CATCH_START - 1], grip.QUICK_SUPPORT)
        return catch.combine(base, history[stage])
    return support_waves(history[stage], window)


def _levels(info, window):
    damped = info.get("damped_catch", False)
    sustained = info.get("sustained_catch", False)
    interval = info.get("interval_catch", False)
    if (
        not isinstance(damped, bool)
        or (damped and not window.preset)
        or not isinstance(sustained, bool)
        or (sustained and not damped)
        or not isinstance(interval, bool)
        or (interval and not sustained)
    ):
        raise ValueError("Incompatible catch settings")
    return (
        catch.levels(len(info["stages"]) - CATCH_START, damped, sustained, interval)
        if window.preset
        else ()
    )


def _count(i, window, levels):
    if window.preset:
        if i >= CATCH_START:
            level = levels[i - CATCH_START]
            return cases.shot_count(level, cases.domains(level))
        window = grip.QUICK_SUPPORT
    return shot_count(i, window, domains(i, window))


def snapshots(source, folder):
    info = json.loads((folder / "run.json").read_bytes())
    path = folder / "support.npz"
    window = grip.support_from_contract(info["timing"])
    quick = window.windows == grip.QUICK_SUPPORT.windows
    if window.preset:
        counts = tuple(CATCH_START + n for n in catch.CHECKPOINTS)
    elif quick:
        counts = (len(QUICK_UPDATES), CATCH_START)
    else:
        counts = (len(UPDATES), len(UPDATES) + len(REFINEMENTS))
    if (
        info["kind"] != "g1-three-finger-support"
        or quick != ("encoder" in info)
        or (
            quick
            and info["encoder"]["training_pairs"] != info["training_profiles"] * SHOTS
        )
        or info["court_sha256"] != file_sha256(source)
        or info["support_sha256"] != file_sha256(path)
        or len(info["stages"]) not in counts
    ):
        raise ValueError("Incompatible support calibration")
    with np.load(path, allow_pickle=False) as data:
        weights = dict(data)
    if support_window(weights) != window:
        raise ValueError("Support estimator disagrees with the timing contract")
    levels = _levels(info, window)
    stages = []
    for i, stage in enumerate(info["stages"]):
        path = folder / f"nodes-{i}.npy"
        if (
            stage["stage"] != i
            or stage["sha256"] != file_sha256(path)
            or stage["shots"] != _count(i, window, levels)
        ):
            raise ValueError("Unexpected support snapshot")
        nodes = np.load(path, allow_pickle=False)
        if window.preset and i >= CATCH_START:
            catch.validate(nodes)
            if levels[i - CATCH_START] == catch.DAMPED_LEVEL:
                proposal = folder / "proposal.npy"
                if (
                    stage.get("fraction") != catch.FRACTION
                    or stage.get("proposal_sha256") != file_sha256(proposal)
                    or not np.array_equal(
                        nodes,
                        catch.blend(stages[-1], np.load(proposal, allow_pickle=False)),
                    )
                ):
                    raise ValueError("Damped catch differs from the saved proposal")
            if levels[i - CATCH_START] == catch.INTERVAL_LEVEL:
                frozen = catch.frozen(catch.INTERVAL_LEVEL)
                if not np.array_equal(nodes[frozen], stages[-1][frozen]):
                    raise ValueError("Interval fit changed a frozen catch coefficient")
            if levels[i - CATCH_START] == catch.HOLD_LEVEL:
                path = folder / "hold-proposal.npy"
                proposal = np.load(path, allow_pickle=False)
                catch.validate(proposal)
                if (
                    stage.get("fraction") != catch.HOLD_FRACTION
                    or stage.get("proposal_sha256") != file_sha256(path)
                    or not np.array_equal(
                        proposal[catch.HOLD_FROZEN], stages[-1][catch.HOLD_FROZEN]
                    )
                    or not np.array_equal(
                        nodes, catch.blend(stages[-2], proposal, catch.HOLD_FRACTION)
                    )
                ):
                    raise ValueError(
                        "Sustained catch differs from its parent or proposal"
                    )
        elif nodes.shape != (SUPPORT_MODES, WIDTH) or not np.isfinite(nodes).all():
            raise ValueError("Malformed support response")
        stages.append(nodes)
    np.testing.assert_array_equal(
        weights["support_waves"], stage_waves(stages, len(stages) - 1, window)
    )
    return info, weights, stages


def compare(problem, nodes, seed, previous=None):
    """Use two seeded joint-space directions and a fixed native step schedule."""
    rng = np.random.default_rng(seed)
    queued = isinstance(problem, catch.Catch)
    penalties = catch.STAGES[problem.level].penalties if queued else PENALTIES

    contacts = []

    def cost(x, linearize=False):
        contacts.clear()
        rows = problem.evaluate(x, linearize, contacts=contacts)
        return system(x, rows, linearize, regularization=penalties)

    if queued:
        cost = catch.constrained(cost, problem.level, previous)
    elif problem.slide_level is not None:
        if previous is None:
            raise ValueError(
                "The sliding objective requires the preceding support snapshot"
            )
        cost = slide.anchored(cost, previous, problem.slide_level)
    _, _, grad, _ = cost(nodes, True)
    center = np.stack(contacts)
    probes = []
    for vector in rng.standard_normal((2, *nodes.shape)):
        if queued:
            vector[catch.frozen(problem.level)] = 0
        vector /= np.linalg.norm(vector)

        def evaluate(step, direction=vector):
            loss = cost(nodes + step * direction)[0]
            return loss, np.stack(contacts)

        native = _native_derivative(evaluate, center)
        measured = native["native"]
        analytic = 2 * grad @ vector.ravel()
        if not np.isfinite(analytic):
            raise ArithmeticError("Non-finite analytic support objective derivative")
        probes.append(
            dict(
                analytic=float(analytic),
                **native,
                scaled_error=float(
                    abs(analytic - measured) / max(abs(analytic), abs(measured), 1.0)
                ),
            )
        )
    return probes


def audit(source, folder, output):
    if output.exists():
        raise FileExistsError(output)
    info, weights, history = snapshots(source, folder)
    window = grip.support_from_contract(info["timing"])
    checks = []
    base = grip.QUICK_SUPPORT if window.preset else window
    if window.preset:
        weights = dict(
            weights, support_waves=support_waves(history[CATCH_START - 1], base)
        )
    levels = _levels(info, window)
    for stage, nodes in enumerate(history):
        previous = history[stage - 1] if stage else None
        if window.preset and stage >= CATCH_START:
            level = levels[stage - CATCH_START]
            settings = list(cases.domains(level))
            previous = catch.anchor(level, history[CATCH_START:stage])
            proposal = history[stage - 1] if level else previous
            readout = dict(
                weights,
                candidate=catch.combine(weights["support_waves"], proposal),
                anchor=previous,
            )
            factory = catch.Catch
            kwargs = dict(stage=level)
            # Include all radii and the last profile, including selected noise.
            indices = [
                next(k for k, ((_, r, _), _) in enumerate(settings) if r == radius)
                for radius in (0.0, -1.5, 1.5)
            ]
        else:
            settings = list(domains(stage, base))
            readout = weights
            factory = Support
            kwargs = dict(stage=stage, previous=previous)
            indices = [0, 1, 2]
        for index in (*indices, len(settings) - 1):
            (i, radius, resets), pads = settings[index]
            problem = factory(
                source, i, radius, resets[:1], readout, rubber=pads, **kwargs
            )
            checks.append(
                dict(
                    stage=stage,
                    profile=i,
                    radius_shift_mm=radius,
                    probes=compare(
                        problem,
                        nodes,
                        [5710041, stage, index],
                        previous,
                    ),
                )
            )
    worst = max(p["scaled_error"] for row in checks for p in row["probes"])
    passed = bool(np.isfinite(worst) and worst < 2e-3)
    report = dict(
        kind="g1-support-derivatives",
        support_sha256=info["support_sha256"],
        court_sha256=info["court_sha256"],
        training_sha256=file_sha256(folder / "run.json"),
        checks=checks,
        max_scaled_error=worst,
        passed=passed,
    )
    write_json(output, report)
    print("maximum scaled error", worst, flush=True)
    if not passed:
        raise ArithmeticError(
            "Support objective derivative disagrees with native rollouts"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "folder", "output"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
