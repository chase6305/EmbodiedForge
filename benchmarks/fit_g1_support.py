"""Fit a causal three-finger support response before the pickup correction."""

import argparse
from functools import partial
from pathlib import Path

import g1_support_continuity as continuity
import g1_support_robust as robust
import g1_support_slide as slide
import numpy as np
from fit_g1_lift_feedback import REGULARIZATION, ensemble, minimize
from g1_lift_readout import SUPPORT_MODES, fit_readout, support_waves
from g1_support_loss import WIDTH, Support

from embodiedforge.basketball import grip_history as grip
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

UPDATES = (20, 14, 13, 14)
PENALTIES = [*REGULARIZATION, 2.0, 2.0, 2.0]

# Motor/ball profile, radius shift in mm, delay ticks and initial xyz in mm.
# Profile 128 is the clean nominal lift. Later stages revisit difficult
# transfers and add simultaneous changes in pad stiffness and motor gain.
CASES = (
    (128, 0, 0, 0, 0, 0),
    (105, 1.5, 10, 3, 2, 2),
    (91, -1.5, 0, 3, -2, 2),
    (44, -1.5, 0, 3, 2, 2),
    (107, 1.5, 0, -3, 2, -2),
    (66, -1.5, 10, -3, 2, -2),
    (86, -1.5, 10, 3, 2, -2),
    (71, -1.5, 0, 3, 2, -2),
    (79, -1.48, 10, 3, -2, -2),
    (107, -1.49, 10, -3, 2, -2),
    (79, 1.49, 0, -3, -2, -2),
    (71, 1.5, 10, 3, -2, -2),
    (16, 0.01, 0, -3, -2, 2),
    (127, -1.5, 7, 3, -2, 2),
    (15, 1.49, 0, -3, 2, 2),
    (44, 0, 7, -3, 2, -2),
    (67, 0.0, 0, -3, -2, 2),
    (87, 1.5, 10, -3, -2, -2),
    (98, 1.45, 4, 3, 2, 2),
    (0, -1.45, 4, -3, -2, 2),
    (36, -1.47, 7, 3, -2, 2),
    (122, 0, 10, -3, 2, 2),
    (114, 0, 7, 3, -2, -2),
    (54, 0.79, 10, 3, 2, -2),
)
TRANSFER = (
    (44, 1.5, 10, -3, 2, 2),
    (74, 1.5, 10, -3, 2, 2),
    (64, -1.5, 10, 3, -2, -2),
    (68, -1.5, 10, 3, -2, -2),
    (61, -1.5, 0, 3, -2, -2),
    (19, -1.5, 10, 3, 2, -2),
    (3, -1.5, 10, 3, 2, -2),
    (56, 1.5, 10, 3, -2, 2),
)
OFF_CENTER = (
    (74, -1.5, 10, 3, 2, 2),
    (14, -1.5, 10, 3, 2, 2),
    (99, -1.5, 10, 3, 2, -2),
    (69, -1.5, 10, -3, -2, 2),
    (49, -1.5, 0, 3, -2, -2),
    (10, 0, 10, 3, 2, 2),
    (97, -1.5, 10, -3, -2, -2),
    (8, -1.5, 10, -3, 2, -2),
)


def _corners(rng, j, n):
    for k in range(n):
        bits = np.unpackbits(np.uint8((5 * j + 3 * k) % 8))[-3:].astype(float)
        shift = (2 * bits - 1) * [3, 2, 2]
        yield int(rng.choice([0, 4, 7, 10])), *shift


def _pads(i):
    return np.random.default_rng([9, i, 83]).choice([-1.0, 1.0], 4) * 0.04


def domains(stage, window=grip.SUPPORT):
    """Deterministic motor/reset combinations, independent of worker layout."""
    if window == grip.QUICK_SUPPORT:
        first = len(continuity.QUICK_UPDATES)
        if first <= stage < first + len(slide.SCHEDULE):
            previous = list(domains(first - 1, window))
            yield from slide.domains(stage - first, previous)
            return
        yield from continuity.quick_domains(
            stage, list(domains(len(UPDATES) - 1)), _pads
        )
        return
    if window != grip.SUPPORT or not 0 <= stage < len(UPDATES) + len(
        continuity.UPDATES
    ):
        raise ValueError("Invalid support stage")
    if stage >= len(UPDATES):
        previous = list(domains(len(UPDATES) - 1))
        yield from continuity.domains(stage - len(UPDATES), previous, _pads)
        return
    rng = np.random.default_rng(151923)
    for j, (i, r, lag, x, y, z) in enumerate(CASES):
        resets = [(lag, x, y, z), *_corners(rng, j, 2 if stage == 0 else 3)]
        yield (
            (i, r, resets),
            np.zeros(4) if i == 128 else rng.choice([-1.0, 1.0], 4) * 0.04,
        )
    if stage < 2:
        return
    rng = np.random.default_rng(324111)
    for j, (i, r, lag, x, y, z) in enumerate(TRANSFER):
        yield (
            (i, r, [(lag, x, y, z), (10 - lag, x, y, z), *_corners(rng, j, 2)]),
            _pads(i),
        )
    if stage < 3:
        return
    for i, r, lag, x, y, z in OFF_CENTER:
        resets = [(lag, x, y, z), (10 - lag, x, -y, z), (7, -x, y, z), (4, x, y, -z)]
        yield (i, r, resets), _pads(i) if r else np.zeros(4)
    rng = np.random.default_rng(746393)
    for j, i in enumerate(
        (0, 5, 9, 17, 20, 25, 32, 41, 47, 58, 60, 72, 80, 95, 106, 127)
    ):
        resets = [(k, *([3, 2, 2] * rng.choice([-1, 1], 3))) for k in (0, 4, 7, 10)]
        shift = [-1.50, 1.50, 0.1, -0.875][(j * 7) % 4]
        yield (i, shift, resets), rng.choice([-1, 1], 4) * 0.042


def shot_count(stage, window, groups):
    """Count scored trajectories, including repeated resets with fresh noise."""
    level = stage - len(continuity.QUICK_UPDATES)
    selected = (
        window == grip.QUICK_SUPPORT
        and level >= 0
        and slide.SCHEDULE[level].select_noise
    )
    return sum(
        len(resets) + (len(robust.extra(len(resets))) if selected else 0)
        for (_, _, resets), _ in groups
    )


def resume(source, info, previous, window):
    """Resume after the base fit, retaining every snapshot for replay."""
    from audit_g1_support_gradient import snapshots

    base, weights, history = snapshots(source, previous)
    expected = continuity.QUICK_UPDATES if window == grip.QUICK_SUPPORT else UPDATES
    if (
        len(history) != len(expected)
        or base["timing"] != window.contract()
        or any(base[k] != info[k] for k in ("training_profiles", "pairs_sha256"))
    ):
        raise ValueError("Expected the matching base stages on the same paired lifts")
    readout = {k: v for k, v in weights.items() if k != "support_waves"}
    return base, history, readout


def fit(
    source,
    trials,
    output,
    workers,
    updates=None,
    refine_from=None,
    quick=False,
    share_graphs=False,
):
    from g1_ball_trials import load_trials

    window = grip.QUICK_SUPPORT if quick else grip.SUPPORT
    schedule = UPDATES if refine_from is None else continuity.UPDATES
    if quick:
        schedule = continuity.QUICK_UPDATES if refine_from is None else slide.UPDATES
    if updates is None:
        updates = schedule
    if workers < 1 or len(updates) != len(schedule) or min(updates) < 1:
        raise ValueError("Expected positive worker and update counts")
    rows, info = load_trials(trials, source)
    if "lift_sha256" in info:
        raise ValueError("Use the original paired lifts for the first decision")
    cut = info["training_profiles"]
    extra = {}
    stages, original = [], []
    if refine_from is not None:
        base, original, readout = resume(source, info, refine_from, window)
        stages = base["stages"]
        if quick:
            extra["encoder"] = base["encoder"]
        else:
            for k, v in fit_readout(rows[:cut], window).items():
                np.testing.assert_array_equal(readout[k], v)
    elif quick:
        from g1_support_encoder import fit as fit_encoder

        readout, extra["encoder"] = fit_encoder(rows[:cut], rows[cut:])
    else:
        readout = fit_readout(rows[:cut], window)
    output.mkdir(parents=True, exist_ok=False)
    nodes = np.zeros((SUPPORT_MODES, WIDTH))
    for stage, nodes in enumerate(original):
        path = output / f"nodes-{stage}.npy"
        np.save(path, nodes, allow_pickle=False)
        if file_sha256(path) != stages[stage]["sha256"]:
            raise ValueError("Unable to reproduce the initial support snapshot")
    for stage, iterations in enumerate(updates, start=len(original)):
        groups = list(domains(stage, window))
        with ensemble(
            source,
            stage,
            workers,
            readout,
            groups=groups,
            factory=partial(Support, previous=nodes) if original else Support,
            regularization=PENALTIES,
            share_graphs=share_graphs,
        ) as evaluate:
            if quick and refine_from is not None:
                evaluate = slide.anchored(
                    evaluate, nodes, stage - len(continuity.QUICK_UPDATES)
                )
            nodes, history = minimize(
                evaluate, stage, nodes, iterations, shape=nodes.shape
            )
        path = output / f"nodes-{stage}.npy"
        np.save(path, nodes, allow_pickle=False)
        stages.append(
            dict(
                stage=stage,
                shots=shot_count(stage, window, groups),
                history=history,
                sha256=file_sha256(path),
            )
        )
    weights = output / "support.npz"
    np.savez(weights, **readout, support_waves=support_waves(nodes, window))
    write_json(
        output / "run.json",
        dict(
            share_graphs=share_graphs,
            kind="g1-three-finger-support",
            timing=window.contract(),
            **extra,
            court_sha256=info["court_sha256"],
            pairs_sha256=info["pairs_sha256"],
            training_profiles=info["training_profiles"],
            support_sha256=file_sha256(weights),
            stages=stages,
        ),
    )


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for name in ("source", "trials", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--refine-from",
        type=Path,
        help="Continue the four-stage fit for longer support, or the three-stage --quick fit for reduced fingertip sliding",
    )
    parser.add_argument("--updates", type=int, nargs="+")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Read encoders at 72 ms and start the first correction at 88 ms",
    )
    fit(**vars(parser.parse_args()))
