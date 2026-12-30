"""Measure the handoff on the physical corners used for stance calibration.

Start each lift at rest and use only the three deployed ONNX calls. Record
every force and pre-limit request on the solver clock. The window begins
when the queued release reaches the joints and stops before follow-through.
A free-flight error is a prediction, never a scored basket.

The default 96 profiles are training data. --full changes the noise stream
and covers every drive corner, four delays and five target settings. Full
reports cannot be loaded as APG training examples.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_foot_load as feet
import mujoco as mj
import numpy as np
from g1_ball_trials import deployed_lift
from g1_lift_storage import check_readings, verify_samples, write_array, write_trials
from g1_pressure_loss import centered_clearance
from g1_substep_trials import CYCLE, LAUNCH_FORMAT, annotate
from g1_support_cases import CORNERS
from g1_support_sensors import GROUPS, effort_ratio, patch_forces
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import PAIR, PUSH, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.basketball.scene import DT, SOLES
from embodiedforge.runtime.artifacts import write_json

EPS_N = 1e-6
METRICS = np.dtype(
    [
        (key, "<f8")
        for key in (
            "max_demand",
            "demand_tick",
            "motor",
            "min_pair_n",
            "min_pair_tick",
            "weaker_digit",
            "dual_ms",
            "peak_digit_n",
            "peak_tick",
            "side",
            "digit",
            "max_speed",
            "guard_n",
            "guide_recontacts",
            "margin_mm",
            "forward_mm",
            "lateral_mm",
            "error_mm",
            "min_sole_n",
        )
    ]
)


def measure(model, rows, commands, factor):
    """Use pre-step loads at the actual motor queue origin, including lag."""
    if factor not in CYCLE or model.opt.timestep != DT / factor:
        raise ValueError("Unexpected integration clock")
    n = len(rows)
    state = rows["state"]
    u = commands.repeat(factor, axis=1)
    path, sensors = rollout.rollout(model, mj.MjData(model), state, u)
    result = annotate(model, state, u, path, factor, rows.copy())
    score = np.empty(n, dtype=METRICS)
    incoming = np.concatenate((state[:, None], path[:, :-1]), axis=1)
    demand = effort_ratio(model, incoming, u)
    peak = demand.reshape(n, -1).argmax(1)
    score["max_demand"] = result["demand"].max(1)
    score["motor"] = peak % model.nu
    score["demand_tick"] = grip.START + (peak // model.nu) / factor
    score["max_speed"] = result["speed"]

    end = 3 * len(SOLES)
    sole = sensors[:, :, :end:3].reshape(n, -1, 2, 4).sum(-1)
    score["min_sole_n"] = sole.min((1, 2))
    patches = patch_forces(sensors[..., 2 * end :])
    score["guard_n"] = patches[..., len(PATCHES) :].max((1, 2, 3))
    regions = patches[..., : len(PATCHES)] @ GROUPS
    guide = regions[:, :, 0].sum(2) > EPS_N
    prior = np.maximum.accumulate(guide, axis=1)
    score["guide_recontacts"] = (prior[:, :-1] & ~guide[:, :-1] & guide[:, 1:]).sum(1)
    window = slice(*(factor * (tick - grip.START) for tick in PUSH))
    pair = regions[:, window, 1][:, :, PAIR]
    weak = pair.min(2)
    score["dual_ms"] = (weak >= THRESHOLD_N).sum(1) * (1000 * DT / factor)
    score["min_pair_n"] = weak.min(1)
    k = pair.reshape(n, -1).argmin(1)
    score["min_pair_tick"] = PUSH[0] + (k // len(PAIR)) / factor
    score["weaker_digit"] = np.take(PAIR, k % len(PAIR))

    # Include late pickup of the load by another finger after PUSH ends.
    digits = regions[..., :-1]
    score["peak_digit_n"] = digits.max((1, 2, 3))
    t, side, digit = np.unravel_index(digits.reshape(n, -1).argmax(1), digits.shape[1:])
    score["peak_tick"] = grip.START + t / factor
    score["side"], score["digit"] = side, digit
    gap = centered_clearance(result["apex_m"], result["horizontal_velocity"])[0]
    score["margin_mm"] = gap * 1000 - result["shift"][:, 0]
    miss = (result["crossing"] - result["target"]) * 1000
    score["forward_mm"], score["lateral_mm"] = miss.T
    score["error_mm"] = np.linalg.norm(miss, axis=1)
    if not np.isfinite(score.view(np.float64)).all():
        raise ArithmeticError("Invalid native release")
    return result, score


def collect(source, teacher, profile, factor, *, full=False):
    index, radius = profile
    seed = feet.CHECK_SEED if full else feet.SEED
    model = feet.instrumented(source, index, radius, seed)
    offsets, lag, targets = feet.cases(index, full=full)
    initial, base = _initial(model, offsets)
    model.opt.timestep = DT / factor
    angles, state = deployed_lift(
        model,
        initial,
        base,
        lag,
        teacher,
        sigma=0.000225 if full else 0.000203,
        seed=seed + index * 951,
        substeps=factor,
    )
    rows = np.empty(len(targets), dtype=LAUNCH_FORMAT)
    rows["target"] = targets
    rows["dynamic"] = CORNERS[index]
    rows["shift"] = np.r_[radius, feet.pad_offsets(index, radius, seed)]
    for key, value in (
        ("state", state),
        ("angles", angles),
        ("lag", lag),
        ("offset", offsets),
    ):
        rows[key] = np.tile(
            value, (len(targets) // len(state),) + (1,) * (value.ndim - 1)
        )
    obs = np.column_stack((targets, rows["angles"]))
    commands = np.stack([teacher(x) for x in obs])
    return measure(model, rows, commands, factor)


def summarize(scores):
    x = scores.ravel()

    def event(key, highest=True):
        i = int(x[key].argmax() if highest else x[key].argmin())
        group, slot = np.unravel_index(i, scores.shape)
        return dict(profile=int(group), slot=int(slot), value=float(x[key][i]))

    return dict(
        launches=len(x),
        saturated=int((x["max_demand"] >= 1 - 1e-9).sum()),
        weak=int((x["min_pair_n"] < THRESHOLD_N).sum()),
        below_half_n=int((x["min_pair_n"] < 0.5).sum()),
        over_35n=int((x["peak_digit_n"] > 35).sum()),
        guard=int((x["guard_n"] > EPS_N).sum()),
        guide_recontacts=int((x["guide_recontacts"] > 0).sum()),
        unloaded=int((x["min_sole_n"] <= EPS_N).sum()),
        free_error_mean_mm=float(x["error_mm"].mean()),
        extrema={
            **{
                k: event(k)
                for k in ("max_demand", "max_speed", "peak_digit_n", "error_mm")
            },
            **{k: event(k, False) for k in ("min_pair_n", "margin_mm", "min_sole_n")},
        },
    )


def lineage(actor, factor, full):
    return dict(
        kind="g1-release-corners",
        mujoco=mj.__version__,
        factor=factor,
        full=full,
        seed=feet.CHECK_SEED if full else feet.SEED,
        control_dt_s=DT,
        policy_sha256=actor.manifest["policy_sha256"],
        checkpoint_sha256=actor.manifest["checkpoint_sha256"],
        court_sha256=actor.manifest["court_sha256"],
    )


def generate(bundle, output, workers=1, factor=4, full=False):
    if workers < 1 or factor not in CYCLE:
        raise ValueError("Use positive workers and a supported solver clock")
    actor = Deployment(bundle)
    if actor.support_feedback is None:
        raise ValueError("Expected a three-decision pickup")
    profiles = feet.domains(full=full)
    slots = len(feet.cases(profiles[0][0], full=full)[-1])
    output.mkdir(parents=True, exist_ok=False)
    values = np.empty((len(profiles), slots), dtype=METRICS)

    def one(profile):
        return collect(bundle / "court.xml", actor, profile, factor, full=full)

    def batches():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, (rows, stats) in enumerate(pool.map(one, profiles)):
                values[i] = stats
                if (i + 1) % 16 == 0:
                    print("Native launches", i + 1, len(profiles), flush=True)
                yield rows[None]

    report = lineage(actor, factor, full)
    if full:
        for _ in batches():
            pass
    else:
        report["data_sha256"] = write_trials(
            output / "launches.npy", LAUNCH_FORMAT, values.shape, batches()
        )
    report["metrics_sha256"] = write_array(output / "metrics.npy", values)
    report["summary"] = summarize(values)
    write_json(output / "run.json", report)
    print(report["summary"], flush=True)


def load(teacher, folder, factor=4):
    info = json.loads((folder / "run.json").read_bytes())
    expected = lineage(teacher, factor, False)
    if factor not in CYCLE or any(info.get(k) != v for k, v in expected.items()):
        raise ValueError(
            "Expected training corners for this ONNX release and solver clock"
        )
    shape = (len(feet.domains()), len(feet.cases(0)[-1]))
    arrays = []
    for stem, key, dtype in (
        ("launches", "data", LAUNCH_FORMAT),
        ("metrics", "metrics", METRICS),
    ):
        path = folder / f"{stem}.npy"
        verify_samples(path, info[f"{key}_sha256"])
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            x.dtype != dtype
            or x.shape != shape
            or not np.isfinite(x.view(np.float64)).all()
        ):
            raise ValueError("Invalid corner samples")
        arrays.append(x)
    rows, scores = arrays
    check_readings(rows)
    if info["summary"] != summarize(scores):
        raise ValueError("Inconsistent corner report")
    return rows, scores, info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--factor", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--full", action="store_true")
    generate(**vars(parser.parse_args()))
