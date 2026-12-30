"""Re-evaluate different pickups on exactly the same 150 ms support spans.

Use each anchor training shot's warm start to choose the integration steps
once. Never re-select those steps after a control update. Keep the later,
independently searched 150 ms statistic as a separate diagnostic.
With --challenge, pick fresh profiles from anchor screens and also measure
both complete wrist meshes. Include previous support fits via --exclude.
With --tip-shares, measure how much load the leading fingertip takes on each side.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_rise_cases as cases
import g1_tip_sharing as sharing
import mujoco as mj
import numpy as np
import record_g1_prepared as progress
from audit_g1_rise import summary
from g1_early_loss import support_span
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import WINDOW, load_prepared
from g1_support_sensors import GROUPS, TIPS, patch_forces

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def weakest(force, start, factor):
    """The limiting tick, side and actual fingertip on the frozen interval."""
    if (
        factor not in (1, 2, 4)
        or force.shape != (75 * factor, len(SIDES), len(SUPPORT))
        or not np.isfinite(force).all()
        or force.min() < 0
    ):
        raise ValueError("Expected one native 150 ms tip force trace")
    t, j, k = map(int, np.unravel_index(force.argmin(), force.shape))
    return (
        start,
        start + t * (1000 * DT / factor),
        j,
        k,
        force[t, j, k],
        (force.min(axis=(1, 2)) <= THRESHOLD_N).sum() * (1000 * DT / factor),
    )


def fixed(source, trial, slots, weights, factor, *, observer=None, shares=None):
    spans = []
    history = []

    def observe(model, lag, u, path, raw):
        if observer:
            observer(model, lag, u, path, raw)
        clock = np.arange(WINDOW.start * factor, grip.LIFT.start * factor)
        ticks = clock + lag[:, None] * factor
        pad = patch_forces(raw[np.arange(len(slots))[:, None], ticks])
        if len(history) == 1:
            regions = pad[..., : len(PATCHES)] @ GROUPS
            spans.extend(
                support_span(f[..., :3], factor, continuous=True) for f in regions
            )
        if history:
            group, portions = [], []
            for row, z in enumerate(spans):
                start = ticks[row, z.start] * (1000 * DT / factor)
                force = pad[row, z][..., TIPS]
                group.append(weakest(force, start, factor))
                if shares is not None:
                    portions.append(sharing.distribution(force, start, factor))
            if shares is not None:
                shares.append(np.stack(portions))
            history.append(group)
        else:
            history.append(None)

    metrics = progress.measure(
        source,
        trial,
        slots,
        weights,
        factor=factor,
        observer=observe,
        continuous=True,
        sliding=True,
    )[1:]
    extrema = np.array(
        history[1:],
        dtype=[
            ("start_ms", "<f8"),
            ("at_ms", "<f8"),
            ("hand", "<i4"),
            ("tip", "<i4"),
            ("floor_n", "<f8"),
            ("interrupted_ms", "<f8"),
        ],
    )
    np.testing.assert_allclose(
        metrics["early_span_floor_n"], extrema["floor_n"], rtol=0, atol=0
    )
    np.testing.assert_allclose(
        metrics["early_span_six_ms"] + extrema["interrupted_ms"], 150, rtol=0, atol=1e-9
    )
    if np.any(extrema["start_ms"] != extrema["start_ms"][0]):
        raise ValueError("Changed the support clock while comparing pickups")
    return metrics, extrema


def compare(audit, reference):
    """Compare each trial to the fitted anchor, including any lost support."""
    floor = audit["early_span_floor_n"]
    distance = audit["early_span_loaded_travel_mm"]
    retained = reference["early_span_floor_n"] > THRESHOLD_N
    lost = (floor <= THRESHOLD_N) & retained
    weighted = audit["early_span_weighted_mm_s"]
    if not np.isfinite(weighted).all():
        raise ArithmeticError("Invalid weighted slip")
    return dict(
        interrupted_fixed=int((floor <= THRESHOLD_N).sum()),
        below_anchor=int((floor < reference["early_span_floor_n"]).sum()),
        lost_fixed=np.flatnonzero(lost).tolist(),
        lost_but_other_span=int(
            (lost & (audit["best_150ms_floor_n"] > THRESHOLD_N)).sum()
        ),
        shorter=int((distance < reference["early_span_loaded_travel_mm"]).sum()),
        longer=int((distance > reference["early_span_loaded_travel_mm"]).sum()),
        weakest_index=int(floor.argmin()),
        **summary(audit),
    )


def audit(
    initial,
    trials,
    anchor,
    output,
    updates,
    *,
    workers=1,
    challenge=(),
    exclude=(),
    keep=24,
    tip_shares=False,
):
    if workers < 1 or not updates:
        raise ValueError("Expected pickup runs and a positive worker count")
    if exclude and not challenge:
        raise ValueError("Profile exclusions require challenge screens")
    source = initial / "deploy/court.xml"
    rows, _, meta = cases.training(source, trials)
    teacher = cases.teacher_info(initial, meta)
    prior, fit, config = progress.snapshots(anchor, source, meta["lift_sha256"])
    weights = [prior[0], prior[1], prior[-1]]
    files = [anchor / "support/run.json", anchor / "updates/run.json"] + [
        p / "run.json" for p in updates
    ]
    hashes = list(map(file_sha256, files))
    if (
        not fit.get("continuous_span")
        or fit["pairs_sha256"] != meta["pairs_sha256"]
        or config["teacher_policy_sha256"] != teacher["policy_sha256"]
    ):
        raise ValueError("Expected a continuous-span picked batch from this teacher")
    fits = {files[0]: hashes[0]}
    for update in updates:
        (_, v), stage = load_prepared(update, source, meta["lift_sha256"])
        if any(
            config[k] != stage[k]
            for k in (
                "pairs_sha256",
                "court_sha256",
                "teacher_policy_sha256",
                "rise_run_sha256",
            )
        ):
            raise ValueError("Cannot mix calibration branches on the fixed clock")
        if challenge:
            if "tail" in stage:
                raise ValueError("Expected an early support fit before tail refinement")
            fits[update.parent / "support/run.json"] = stage["support_run_sha256"]
        weights.append(v)

    extra, meshes = {}, None
    selected = fit["cases"]
    if challenge:
        from audit_g1_wrist_mesh import physical
        from g1_grip_challenge import collect
        from g1_shell_loss import identity, library
        from g1_wrist_mesh import summarize

        for prior_fit in exclude:
            path = prior_fit / "run.json"
            fits.setdefault(path, file_sha256(path))
        lineage = dict(
            pairs_sha256=meta["pairs_sha256"],
            court_sha256=config["court_sha256"],
            update_sha256=hashes[1],
        )
        selected, extra["challenge"] = collect(challenge, fits, lineage, keep=keep)
        meshes = library()
        extra["shell_sha256"] = identity(meshes)

    def group(case):
        trial = cases.training_trial(rows, case)
        wrists = []
        portions = [] if tip_shares else None

        def inspect(model, lag, ctrl, path, raw):
            # Skip the original controller preceding the anchor's warm start.
            if not wrists:
                wrists.append(None)
                return
            wrists.append(physical(model, lag, path, raw, case["substeps"], meshes))

        scores, time = fixed(
            source,
            trial,
            case["slots"],
            weights,
            case["substeps"],
            observer=inspect if challenge else None,
            shares=portions,
        )
        return scores, time, wrists[1:], portions

    scores, events, wrist_rows, shares = [], [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (a, b, wrists, portions) in enumerate(pool.map(group, selected), 1):
            scores.append(a)
            events.append(b)
            if tip_shares:
                shares.append(np.stack(portions))
            if challenge:
                wrist_rows.append(np.stack(wrists))
            if k % 128 == 0 or k == len(selected):
                print("Matched windows", k, len(selected), flush=True)
    values = np.concatenate(scores, axis=1)
    times = np.concatenate(events, axis=1)
    shots = sum(len(item["slots"]) for item in selected)
    if values.shape != times.shape or values.shape != (2 + len(updates), shots):
        raise ArithmeticError("Missing matched support trace")
    reports = [compare(a, values[1]) for a in values]
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if (
        hashes != list(map(file_sha256, files))
        or cases.teacher_info(initial, meta) != teacher
        or progress.snapshots(anchor, source, meta["lift_sha256"])[1] != fit
        or any(
            load_prepared(p, source, meta["lift_sha256"])[1]["pairs_sha256"]
            != meta["pairs_sha256"]
            for p in updates
        )
    ):
        raise ValueError("Changed fixed support inputs during replay")
    if challenge:
        for path, digest in fits.items():
            verify_samples(path, digest)
        wrist = np.concatenate(wrist_rows, axis=1)
        if wrist.shape != (*values.shape, len(SIDES)):
            raise ArithmeticError("Missing wrist samples")
        extra["wrists"] = [summarize(row) for row in wrist]
    if tip_shares:
        distribution = np.concatenate(shares, axis=1)
        if distribution.shape != (*values.shape, len(SIDES)):
            raise ArithmeticError("Missing fingertip load distribution")
        np.testing.assert_array_equal(
            distribution["weakest_n"].min(-1), times["floor_n"]
        )
        extra["tip_shares"] = [sharing.summary(row) for row in distribution]
        extra["dominant_fraction"] = sharing.DOMINANT
    output.mkdir(parents=True, exist_ok=False)
    if tip_shares:
        extra["shares_sha256"] = write_array(output / "shares.npy", distribution)
    if challenge:
        extra["wrists_sha256"] = write_array(output / "wrists.npy", wrist)
    write_json(
        output / "run.json",
        dict(
            kind="g1-grip-challenge" if challenge else "g1-fixed-grip",
            development=True,
            population="training",
            dt=DT,
            mujoco=mj.__version__,
            threshold_n=THRESHOLD_N,
            span_ms=150,
            teacher_policy_sha256=teacher["policy_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            court_sha256=config["court_sha256"],
            support_run_sha256=hashes[0],
            update_hashes=hashes[1:],
            anchor_warm_sha256=fit.get("warm_start_sha256"),
            labels=["warm", "anchor", *[f"{p.parent.name}/{p.name}" for p in updates]],
            metrics_sha256=write_array(output / "metrics.npy", values),
            extrema_sha256=write_array(output / "extrema.npy", times),
            hands=SIDES,
            tips=SUPPORT,
            cases=selected,
            shots=shots,
            scores=reports,
            **extra,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "trials", "anchor", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("updates", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tip-shares", action="store_true")
    parser.add_argument(
        "--challenge",
        type=Path,
        nargs="+",
        default=(),
        help="Rank unused profiles in these early support screens on all clocks",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="+",
        default=(),
        help="Exclude profiles from these additional support or rise fits",
    )
    parser.add_argument(
        "--keep", type=int, default=24, help="Fresh profiles per screen and metric"
    )
    audit(**vars(parser.parse_args()))
