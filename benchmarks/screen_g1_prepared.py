"""Find weak fingers, wrist contacts and high motor demand in G1 training resets.

By default stop before the second controller acts. With --through-rise,
recompute the later decision from the new pickup and track requests to
440 ms. Both modes preserve the original sensor clock, noise and queue.
With --shell-clearance also measure the visible wrist triangles on both
sides. Record all overlaps, including those with zero guard force.
With --tip-shares measure per-hand load concentration on the earliest
interval attaining each reset's best minimum fingertip load.
Only training profiles are eligible, including when integration is finer.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import g1_rise_cases as cases
import g1_tip_sharing as sharing
import mujoco as mj
import numpy as np
from g1_ball_trials import delayed_lift
from g1_lift_readout import support_delta
from g1_lift_storage import verify_samples, write_array
from g1_pad_trials import load as load_supplement
from g1_prepared_support import WINDOW, load_prepared
from g1_rise import observe
from g1_support_sensors import (
    GROUPS,
    GUARDS,
    TIPS,
    effort_ratio,
    housing_gap_mm,
    instrumented_profile,
    patch_forces,
)
from record_g1_support import commands

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.finger_loads import LIFT, RISE, THRESHOLD_N, rise_signals
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SEED = 896433
DTYPE = np.dtype(
    [
        ("min_guard_mm", "<f8"),
        ("peak_guard_n", "<f8"),
        ("peak_demand", "<f8"),
        ("motor", "<i4"),
        ("peak_tick", "<i4"),
        ("peak_substep", "<i4"),
        ("tips_at_peak_n", "<f8", (2, 3)),
        ("early_tip_floor_n", "<f8"),
        ("peak_tip_n", "<f8"),
        ("guard_id", "<i4"),
        ("nearest_tick", "<i4"),
        ("nearest_substep", "<i4"),
    ]
)


RISE_DTYPE = np.dtype(
    [
        *DTYPE.descr,
        ("best_150ms_floor_n", "<f8"),
        ("tail_peak_demand", "<f8"),
        ("tail_motor", "<i4"),
        ("tail_tick", "<i4"),
        ("tail_substep", "<i4"),
        ("tail_tips_n", "<f8", (2, 3)),
        ("tail_min_guard_mm", "<f8"),
        ("min_hand_n", "<f8"),
        ("left_single_ms", "<f8"),
        ("right_single_ms", "<f8"),
        ("both_single_ms", "<f8"),
        ("right_single_impulse_mns", "<f8"),
    ]
)


SHARE_FIELDS = ("dominant_ms", "strongest_fraction", "peak_fraction")


def record_type(through_rise, meshes, *, tip_shares=False):
    base = RISE_DTYPE if through_rise else DTYPE
    if tip_shares:
        base = np.dtype(
            [
                *base.descr,
                ("share_tick", "<i4"),
                ("share_substep", "<i4"),
                *[(f"{side}_{key}", "<f8") for side in SIDES for key in SHARE_FIELDS],
            ]
        )
    if meshes is None:
        return base
    fields = [
        ("min_shell_mm", "<f8"),
        ("guard_at_shell_mm", "<f8"),
        ("shell_tick", "<i4"),
        ("shell_substep", "<i4"),
        ("shell_side", "<i4"),
        ("shell_overlaps", "<i4"),
        ("unloaded_overlaps", "<i4"),
    ]
    if through_rise:
        fields.append(("tail_min_shell_mm", "<f8"))
    return np.dtype([*base.descr, *fields])


def add_shares(values, tips, starts, factor):
    """Use the same early interval for both hands, before the lift correction."""
    ticks = starts[:, None] + np.arange(75 * factor)
    force = tips[np.arange(len(values))[:, None], ticks]
    if force.min() < 0 or not np.isfinite(force).all():
        raise ValueError("Invalid tip load during pickup")
    peak, total, _, ratio, high = sharing.contribution(force)
    normal = total.sum(1)
    strongest = np.divide(
        peak.sum(1), normal, out=np.zeros_like(normal, dtype=float), where=normal > 0
    )
    values["share_tick"] = WINDOW.start + starts // factor
    values["share_substep"] = starts % factor
    for j, side in enumerate(SIDES):
        values[f"{side}_dominant_ms"] = high[:, :, j].sum(1) * (1000 * DT / factor)
        values[f"{side}_strongest_fraction"] = strongest[:, j]
        values[f"{side}_peak_fraction"] = ratio[:, :, j].max(1)


def add_shell(values, meshes, model, states, sensors, guards, pad, factor):
    """Measure both wrists at every delayed physics tick, with no extra rollout.

    Shell times follow the same command-relative convention as guard times.
    Split at the first command that can change in a late fit. Its training
    set should not contain an earlier minimum that the fit cannot influence.
    """
    from g1_wrist_mesh import from_sensors, statistics

    centers = from_sensors(model, states, sensors)
    gaps = guards.reshape(*states.shape[:2], 2, -1).min(-1)
    force = pad[..., len(PATCHES) :].max(-1)
    clock = np.broadcast_to(np.arange(states.shape[1]), states.shape[:2])
    radius = float(model.geom("ball").size[0])

    def segment(t):
        return statistics(
            meshes,
            centers[:, t],
            radius,
            gaps[:, t],
            force[:, t],
            clock[:, t] * (1000 * DT / factor),
        )

    if "tail_min_shell_mm" in values.dtype.names:
        split = (LIFT.stop - WINDOW.start) * factor
        early = segment(slice(None, split))
        late = segment(slice(split, None))
        values["tail_min_shell_mm"] = late["shell_mm"].min(1)
        stats = np.concatenate((early, late), axis=1)
    else:
        stats = segment(slice(None))
    col = stats["shell_mm"].argmin(1)
    near = stats[np.arange(len(stats)), col]
    tick = np.rint(near["shell_ms"] * factor / (1000 * DT)).astype(int)
    values["min_shell_mm"] = near["shell_mm"]
    values["guard_at_shell_mm"] = near["guard_at_shell_mm"]
    values["shell_tick"] = WINDOW.start + tick // factor
    values["shell_substep"] = tick % factor
    values["shell_side"] = col % 2
    values["shell_overlaps"] = stats["penetrations"].sum(1)
    values["unloaded_overlaps"] = stats["penetrations_unloaded"].sum(1)


def add_rise(values, raw, pad, gap, demand, lag, factor):
    """Measure the frozen six-tip span and the independent late correction."""
    idx = np.arange(len(lag))
    support = np.arange(LIFT.start * factor, LIFT.stop * factor) + lag[:, None] * factor
    loads = patch_forces(raw[idx[:, None], support])[..., TIPS]
    weak = loads.min((2, 3))
    spans = np.lib.stride_tricks.sliding_window_view(weak, 75 * factor, axis=1)
    values["best_150ms_floor_n"] = spans.min(-1).max(1)
    # Include the whole 160 ms interval for single-finger time, but the
    # late extrema are over only the 110 ms affected by the tail fit.
    part = slice((RISE.start - WINDOW.start) * factor, None)
    hands = rise_signals(pad[:, part, :, : len(PATCHES)] @ GROUPS, substeps=factor)
    for name in (
        "min_hand_n",
        "left_single_ms",
        "right_single_ms",
        "both_single_ms",
        "right_single_impulse_mns",
    ):
        values[name] = hands[name]
    start = (LIFT.stop - WINDOW.start) * factor
    late = demand[:, start:]
    tick, motor = np.unravel_index(late.reshape(len(lag), -1).argmax(1), late.shape[1:])
    values["tail_peak_demand"] = late[idx, tick, motor]
    values["tail_motor"] = motor
    values["tail_tick"] = tick // factor + LIFT.stop
    values["tail_substep"] = tick % factor
    values["tail_tips_n"] = pad[idx, tick + start][..., TIPS]
    values["tail_min_guard_mm"] = gap[:, start:].min((1, 2))


def measure(
    source,
    trial,
    first,
    weights,
    *,
    factor=1,
    slots=None,
    through_rise=False,
    meshes=None,
    tip_shares=False,
    observe_tips=None,
):
    """Recompute a whole profile or the original noisy slots of a past screen."""
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError("Use 1, 2 or 4 physics steps per motor update")
    model = instrumented_profile(
        source, trial.dynamics, trial.shift[0], trial.shift[1:]
    )
    if slots is None:
        slots = list(range(len(trial.delay)))
    if (
        not slots
        or len(set(slots)) != len(slots)
        or not all(type(j) is int and 0 <= j < len(trial.delay) for j in slots)
    ):
        raise ValueError("Expected distinct early support slots from one profile")
    init, base = _initial(model, trial.positions[slots])
    model.opt.timestep = DT / factor
    lag = trial.delay[slots]
    noise = (
        trial.sigma
        * grip.encoder_noise(
            (len(trial.delay),),
            deepcopy(trial.seed),
            windows=grip.LIFT.windows if through_rise else WINDOW.windows,
        )[slots]
    )

    def read(path):
        return cases.measure_prefix(path, noise, WINDOW.windows, factor)

    if factor != 1 or first is None:
        # The paired rows were generated with a 2 ms solver. Their angle
        # values are invalid even for the first decision at another dt.
        clock = np.maximum(0, np.arange(WINDOW.readout) - lag[:, None])
        prefix, _ = observe(model, init, base[clock], substeps=factor)
        first = read(prefix)
    else:
        first = first[slots]
    u = delayed_lift(base, lag, None, support=support_delta(first, weights))
    stop = RISE.stop if through_rise else grip.LIFT.start
    if through_rise:
        # The first support wave has changed the next encoder window.
        prefix, _ = observe(model, init, u[:, : grip.LIFT.readout], substeps=factor)
        angles = cases.measure_prefix(prefix, noise, grip.LIFT.windows, factor)
        np.testing.assert_array_equal(angles[:, : WINDOW.width], first)
        u = commands(base, angles, weights, lag=lag)
    ctrl = u[:, : stop + int(lag.max())]
    path, raw = observe(model, init, ctrl, substeps=factor)
    np.testing.assert_array_equal(read(path), first)
    if through_rise:
        np.testing.assert_array_equal(prefix, path[:, : grip.LIFT.readout * factor])
    i = np.arange(len(lag))[:, None]
    t = np.arange(WINDOW.start * factor, stop * factor) + lag[:, None] * factor
    x, sensors = path[i, t - 1], raw[i, t]
    gap = housing_gap_mm(model, x, sensors)
    demand = effort_ratio(model, x, ctrl[i, t // factor])
    pad = patch_forces(sensors)
    tips = pad[..., TIPS]
    early_tips = tips[:, : (grip.LIFT.start - WINDOW.start) * factor]
    floor = early_tips.min((2, 3))
    if observe_tips is not None:
        observe_tips(early_tips.copy())
    spans = np.lib.stride_tricks.sliding_window_view(floor, 75 * factor, axis=1)
    values = np.empty(
        len(lag), record_type(through_rise, meshes, tip_shares=tip_shares)
    )
    if tip_shares:
        add_shares(values, tips, spans.min(-1).argmax(1), factor)
    if meshes is not None:
        add_shell(values, meshes, model, x, sensors, gap, pad, factor)
    if through_rise:
        add_rise(values, raw, pad, gap, demand, lag, factor)
    values["min_guard_mm"] = gap.min((1, 2))
    values["peak_guard_n"] = pad[..., len(PATCHES) :].max((1, 2, 3))
    values["peak_demand"] = demand.max((1, 2))
    values["early_tip_floor_n"] = spans.min(-1).max(1)
    values["peak_tip_n"] = tips.max((1, 2, 3))
    for matrix, key, event in (
        (demand, "motor", "peak"),
        (-gap, "guard_id", "nearest"),
    ):
        k, j = np.unravel_index(
            matrix.reshape(len(lag), -1).argmax(1), matrix.shape[1:]
        )
        values[event + "_tick"] = k // factor + WINDOW.start
        values[event + "_substep"] = k % factor
        values[key] = j
    peak = (values["peak_tick"] - WINDOW.start) * factor + values["peak_substep"]
    values["tips_at_peak_n"] = tips[np.arange(len(lag)), peak]
    if any(not np.isfinite(values[k]).all() for k in values.dtype.names):
        raise ArithmeticError("Nonfinite pickup measurement")
    return values


def extreme_cases(measured, groups, count):
    """Stable, per-metric top-k with each shot kept at most once."""
    if count < 1 or len(groups) != len(measured):
        raise ValueError("Expected one profile per batch and a positive count")
    slots = defaultdict(dict)
    metrics = (
        ("early_tip_floor_n", 1),
        ("peak_demand", -1),
        ("min_guard_mm", 1),
        ("peak_tip_n", -1),
    )
    if "tail_peak_demand" in measured.dtype.names:
        metrics = (
            ("tail_peak_demand", -1),
            ("right_single_impulse_mns", -1),
            ("tail_min_guard_mm", 1),
            ("min_hand_n", 1),
        )
    if "min_shell_mm" in measured.dtype.names:
        metrics += (("min_shell_mm", 1),)
        if "tail_min_shell_mm" in measured.dtype.names:
            metrics += (("tail_min_shell_mm", 1),)
    if "share_tick" in measured.dtype.names:
        metrics += tuple((f"{side}_{k}", -1) for side in SIDES for k in SHARE_FIELDS)
    for key, sign in metrics:
        order = np.argsort(sign * measured[key], axis=None, kind="stable")
        for k in order[:count]:
            i, j = divmod(int(k), measured.shape[1])
            slots[i][j] = None
    return [dict(**groups[i], slots=list(v)) for i, v in slots.items()]


def summarize(measured):
    late = {}
    if "tail_peak_demand" in measured.dtype.names:
        late = dict(
            tail_saturations=int((measured["tail_peak_demand"] >= 1).sum()),
            max_tail_demand=float(measured["tail_peak_demand"].max()),
            tail_min_guard_mm=float(measured["tail_min_guard_mm"].min()),
            interrupted_six=int((measured["best_150ms_floor_n"] <= THRESHOLD_N).sum()),
            min_floor_n=float(measured["best_150ms_floor_n"].min()),
            min_hand_n=float(measured["min_hand_n"].min()),
            mean_left_single_ms=float(measured["left_single_ms"].mean()),
            mean_right_single_ms=float(measured["right_single_ms"].mean()),
            mean_both_single_ms=float(measured["both_single_ms"].mean()),
        )
    if "min_shell_mm" in measured.dtype.names:
        late.update(
            min_shell_mm=float(measured["min_shell_mm"].min()),
            shell_overlap_shots=int((measured["shell_overlaps"] > 0).sum()),
            shell_overlap_ticks=int(measured["shell_overlaps"].sum()),
            unloaded_overlap_ticks=int(measured["unloaded_overlaps"].sum()),
        )
        if "tail_min_shell_mm" in measured.dtype.names:
            late["tail_min_shell_mm"] = float(measured["tail_min_shell_mm"].min())
    if "share_tick" in measured.dtype.names:
        late["tip_shares"] = {
            side: dict(
                mean_dominant_ms=float(measured[f"{side}_dominant_ms"].mean()),
                full_span=int((measured[f"{side}_dominant_ms"] == 150).sum()),
                mean_strongest_fraction=float(
                    measured[f"{side}_strongest_fraction"].mean()
                ),
                max_peak_fraction=float(measured[f"{side}_peak_fraction"].max()),
            )
            for side in SIDES
        }
    return dict(
        **late,
        shots=measured.size,
        guard_contacts=int((measured["peak_guard_n"] > 1e-6).sum()),
        min_guard_mm=float(measured["min_guard_mm"].min()),
        saturations=int((measured["peak_demand"] >= 1).sum()),
        max_demand=float(measured["peak_demand"].max()),
        weak_early=int((measured["early_tip_floor_n"] <= THRESHOLD_N).sum()),
        min_tip_floor_n=float(measured["early_tip_floor_n"].min()),
        peak_tip_n=float(measured["peak_tip_n"].max()),
    )


def training_order(size, *, count=None, profiles=None):
    """Use the usual seeded training split or revisit named profiles in order."""
    if profiles is not None:
        if (
            count is not None
            or not len(profiles)
            or any(type(i) is not int or not 0 <= i < size for i in profiles)
            or len(set(profiles)) != len(profiles)
        ):
            raise ValueError("Expected distinct training profiles without a count")
        return np.asarray(profiles, dtype=int)
    if count is not None and not 1 <= count <= size:
        raise ValueError("Expected in-range profile count")
    return np.random.default_rng(SEED).permutation(size)[:count]


def screen(
    source,
    trials,
    prepared,
    output,
    *,
    workers=1,
    count=None,
    profiles=None,
    keep=80,
    nominal=False,
    supplement=None,
    factor=1,
    through_rise=False,
    shell_clearance=False,
    tip_shares=False,
):
    if min(workers, keep) < 1 or (nominal and supplement is not None):
        raise ValueError("Invalid early support screening options")
    if type(factor) is not int or factor not in (1, 2, 4):
        raise ValueError("Use 1, 2 or 4 physics steps per motor update")
    rows, _, meta = cases.training(source, trials)
    digest = file_sha256(prepared / "run.json")
    (_, current), fit = load_prepared(prepared, source, meta["lift_sha256"])
    if fit["pairs_sha256"] != meta["pairs_sha256"]:
        raise ValueError("Mismatched early support training pairs")
    extra = {}
    if tip_shares:
        extra["dominant_fraction"] = sharing.DOMINANT
    meshes = None
    if shell_clearance:
        from g1_shell_loss import identity, library

        meshes = library()
        extra["shell_sha256"] = identity(meshes)
        extra["shell_sides"] = [m.side for m in meshes]
    if supplement is not None:
        rows, info = load_supplement(source, meta, supplement)
        extra["supplement_sha256"] = info["lift_data_sha256"]
        boundary = len(rows) - info.get("boundary_profiles", 0)
        if not 0 <= boundary <= len(rows):
            raise ValueError("Invalid number of supplementary boundary profiles")
    order = training_order(len(rows), count=count, profiles=profiles)
    if profiles is not None:
        extra["requested_profiles"] = order.tolist()
    groups = []
    for i in map(int, order):
        if supplement is not None:
            case = dict(kind="supplement", profile=i, boundary=i >= boundary)
        else:
            case = dict(kind="paired", profile=i, nominal=nominal)
        groups.append(dict(case, substeps=factor))

    def one(item):
        trial = cases.training_trial(rows, item)
        batch = rows[item["profile"]]
        if supplement is not None:
            for key, value in (
                ("lag", trial.delay),
                ("offset", trial.positions),
                ("target", trial.targets),
                ("dynamic", trial.dynamics),
                ("shift", trial.shift),
            ):
                np.testing.assert_array_equal(
                    batch[key], np.broadcast_to(value, batch[key].shape)
                )
        first = batch["nominal_angles" if nominal else "angles"][:, : WINDOW.width]
        return measure(
            source,
            trial,
            first,
            current,
            factor=factor,
            through_rise=through_rise,
            meshes=meshes,
            tip_shares=tip_shares,
        )

    output.mkdir(exist_ok=False, parents=True)
    measured = np.empty(
        (len(groups), rows.shape[1]),
        record_type(through_rise, meshes, tip_shares=tip_shares),
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, len(groups), 128):
            block = groups[i : i + 128]
            for j, values in enumerate(pool.map(one, block), start=i):
                measured[j] = values
            done = i + len(block)
            if done % 512 == 0 or done == len(groups):
                print(
                    "Through rise" if through_rise else "Early support",
                    done,
                    len(groups),
                    summarize(measured[:done]),
                    flush=True,
                )
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if supplement is not None:
        verify_samples(supplement / "lifts.npy", extra["supplement_sha256"])
    if (
        digest != file_sha256(prepared / "run.json")
        or load_prepared(prepared, source, meta["lift_sha256"])[1] != fit
    ):
        raise ValueError("Prepared support changed during screening")
    selected = extreme_cases(measured, groups, keep)
    write_json(output / "selection.json", selected)
    write_json(
        output / "run.json",
        dict(
            kind="g1-rise-screen" if through_rise else "g1-early-screen",
            population="training",
            mujoco=mj.__version__,
            dt_s=DT / factor,
            control_dt_s=DT,
            factor=factor,
            first_tick=WINDOW.start,
            stop_tick=RISE.stop if through_rise else grip.LIFT.start,
            seed=SEED,
            threshold_n=THRESHOLD_N,
            groups=groups,
            guard_ids=GUARDS,
            keep=keep,
            update_sha256=digest,
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            metrics_sha256=write_array(output / "metrics.npy", measured),
            selection_sha256=file_sha256(output / "selection.json"),
            **summarize(measured),
            **extra,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "trials", "prepared", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--factor", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument(
        "--keep", type=int, default=80, help="Selected shots per metric"
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--count", type=int, help="Limit the number of profiles")
    subset.add_argument(
        "--profiles",
        type=int,
        nargs="+",
        help="Revisit an ordered subset of training profiles on another solver clock",
    )
    parser.add_argument(
        "--through-rise",
        action="store_true",
        help="Remeasure the lift decision and rank late motor and single-finger extremes",
    )
    parser.add_argument(
        "--shell-clearance",
        action="store_true",
        help="Measure both visible wrist meshes and rank the smallest clearances",
    )
    parser.add_argument(
        "--tip-shares",
        action="store_true",
        help="Rank the load concentration on each hand over the best early 150 ms",
    )
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument("--supplement", type=Path)
    source_group.add_argument("--nominal", action="store_true")
    screen(**vars(parser.parse_args()))
