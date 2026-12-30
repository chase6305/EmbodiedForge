"""Recheck a frozen hold evaluation on full courts with a flexible net.

Select all rejected shots, groupwise extremes and a seeded sample before
running any arena trials. Rebuild every queue and sensor reading from the
original reset. Predictions never enter the arena controller.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import audit_g1_distal_policy as distal
import evaluate_g1_hold as evaluation
import g1_wrist_equivalence as paired
import g1_wrist_mesh as wrist
import numpy as np
from g1_ball_trials import SHOTS, unpack
from g1_support_sensors import TIPS

from embodiedforge.basketball.arm_return import return_contract
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import (
    THRESHOLD_N,
    guide_handoff,
    hold_signals,
)
from embodiedforge.basketball.motion import STEPS, Spot
from embodiedforge.basketball.recovery import settling_metrics
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import BALL_RADIUS, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

LOW = (
    "six_n",
    "six_longest_ms",
    "pair_n",
    "shell_mm",
    "guard_mm",
    "arm_mm",
    "foot_n",
    "swept_mm",
)
HIGH = (
    "demand",
    "speed",
    "peak_digit_n",
    "pair_speed_mm_s",
    "pair_travel_mm",
    "error_mm",
)


def choose(scores, extremes=2, controls=12, seed=16161):
    """Per-family selection, with a reason for every selected row."""
    if (
        type(extremes) is not int
        or extremes < 1
        or type(controls) is not int
        or controls < 0
    ):
        raise ValueError("Expected positive extremes and nonnegative control count")
    rows = scores.ravel()
    flags = evaluation.failures(rows)
    reasons = defaultdict(list)
    for name, mask in flags.items():
        for i in np.flatnonzero(mask):
            reasons[int(i)].append("failure/" + name)
    guide = tuple(
        name
        for name in (
            "guide_return_peak_n",
            "peak_guide_little_n",
            "guide_little_only_ms",
        )
        if name in rows.dtype.names
    )
    for key in LOW + HIGH + guide:
        values = rows[key] if key in LOW else -rows[key]
        for i in values.argsort(kind="stable")[:extremes]:
            reasons[int(i)].append(key)
    for i in np.random.default_rng(seed).permutation(len(rows))[:controls]:
        reasons[int(i)].append("sample")
    return dict(sorted(reasons.items()))


def condition(kind, profile, split, slot, row):
    trial = evaluation.draw(kind, profile, split)
    for field, entry in dict(
        lag=trial.delay[slot],
        target=trial.targets[slot],
        dynamic=trial.dynamics,
        offset=trial.positions[slot],
        shift=trial.shift,
    ).items():
        np.testing.assert_array_equal(row[field], entry)
    target = row["target"]
    angle = float(np.degrees(np.arctan2(target[1], target[0])))
    spot = Spot(f"{kind}-{profile}-{slot}", float(np.linalg.norm(target)), angle, angle)
    delta, *pads = trial.shift
    return spot, dict(
        court="arena",
        **unpack(trial.dynamics),
        delay=int(row["lag"]),
        offset=row["offset"],
        radius=BALL_RADIUS + delta * 0.001,
        rubber=RubberDynamics(*(1 + np.asarray(pads))),
        encoder_sigma=trial.sigma,
        noise_seed=trial.seed,
        noise_batch=SHOTS,
        noise_slot=slot,
    )


def return_identity(bundle, return_bundle):
    """Bind the extra motion to the exact, previously scored throw."""
    base = json.loads((bundle / "manifest.json").read_bytes())
    extra = json.loads((return_bundle / "manifest.json").read_bytes())
    recovery = extra.pop("recovery", None)
    old = evaluation.identity(bundle)
    files = evaluation.identity(return_bundle)
    if (
        "recovery" in base
        or base != extra
        or not isinstance(recovery, dict)
        or recovery.get("contract") != return_contract()
        or not recovery.get("sha256")
        or recovery["sha256"] != files.get("recovery.npz")
        or {
            k: v for k, v in files.items() if k not in ("manifest.json", "recovery.npz")
        }
        != {k: v for k, v in old.items() if k != "manifest.json"}
    ):
        raise ValueError(
            "Use the same deployment with only an adaptive arm return added"
        )
    return files


def return_metrics(shot, radius, delay, surfaces):
    """Use generalized coordinates in the arena to recheck both housing meshes."""
    model, meshes = surfaces
    centers = wrist.from_poses(model, shot.states[: evaluation.hr.END + delay])
    gaps = np.column_stack(
        [m.nearest(centers[None, :, i], radius)[0][0] for i, m in enumerate(meshes)]
    )
    tick, side = np.unravel_index(np.nanargmin(gaps), gaps.shape)
    return dict(
        **settling_metrics(shot, shot.commands[-1]),
        tail_foot_n=float(shot.foot_loads_n[STEPS:].min()),
        foot_n=float(shot.foot_loads_n.min()),
        shell_mm=float(gaps[tick, side]),
        shell_tick=int(tick) - delay,
        shell_side=SIDES[side],
    )


def return_summary(results):
    metrics = [r["metrics"] for r in results]
    return dict(
        stable=sum(m["stable_return"] for m in metrics),
        stable_swishes=sum(m["stable_return"] and m["swish"] for m in metrics),
        peak_rest_speed_m_s=max(m["rest_speed_m_s"] for m in metrics),
        peak_rest_rate_rad_s=max(m["rest_rate_rad_s"] for m in metrics),
        peak_arm_error_rad=max(m["arm_error_rad"] for m in metrics),
        min_tail_foot_n=min(m["tail_foot_n"] for m in metrics),
        min_foot_n=min(m["foot_n"] for m in metrics),
        shell_touch=sum(m["shell_mm"] <= 0.0 for m in metrics),
        min_shell_mm=min(m["shell_mm"] for m in metrics),
    )


def rerun(actor, source, split, record, *, surfaces=None):
    info, entry = record
    row = entry["launch"]
    profile = info["profile"]
    slot = info["slot"]
    spot, params = condition(info["group"], profile, split, slot, row)
    if surfaces is not None:
        params["settle"] = True
    result = distal.measure_trial(actor, profile, slot, row, spot, params)
    shot, detail = paired.paired_pickup(source, actor, row, *result)
    del detail["shard"], detail["index"]
    hands = shot.metrics["hands"]
    detail["metrics"].update(
        guard_peak_n=max(hands[side]["guard_peak_n"] for side in SIDES),
        unloaded_steps=shot.metrics["unloaded_steps"],
    )
    delay = params["delay"]
    if surfaces is not None:
        detail["metrics"].update(
            return_metrics(shot, params["radius"], delay, surfaces)
        )
    contact = hold_signals(shot.hand_patch_loads_n[delay:, :, TIPS])
    guide = guide_handoff(shot.hand_region_loads_n, delay)
    contact.update(guide)
    return dict(
        **info,
        **detail,
        hold={key: float(x) for key, x in contact.items()},
        prediction={
            key: float(entry["score"][key]) for key in entry["score"].dtype.names
        },
    )


def aggregate(results):
    metrics = [r["metrics"] for r in results]
    loops = [r["pickup_replay"] for r in results]
    flags = [r["hold"] for r in results]
    return dict(
        shots=len(results),
        made=sum(bool(m["made"]) for m in metrics),
        swishes=sum(bool(m["swish"]) for m in metrics),
        valid_swishes=sum(bool(m["swish"] and m["motion_valid"]) for m in metrics),
        rejections=sum(
            any(s.startswith("failure/") for s in r["reasons"]) for r in results
        ),
        rim_contacts=sum(bool(m["rim_contact"]) for m in metrics),
        board_contacts=sum(bool(m["board_contact"]) for m in metrics),
        guard_load=sum(m["guard_peak_n"] > 1.0e-6 for m in metrics),
        guide_recontact=sum(a["guide_recontacts"] > 0 for a in flags),
        peak_demand=max(m["peak_demand_fraction"] for m in metrics),
        min_clearance_mm=min(m["clearance_lower_mm"] for m in metrics),
        weak_six=sum(a["six_n"] <= THRESHOLD_N for a in flags),
        weak_pair=sum(a["pair_n"] <= THRESHOLD_N for a in flags),
        weak_either=sum(min(a["six_n"], a["pair_n"]) <= THRESHOLD_N for a in flags),
        changed_encoders=sum(bool(r["observation_changes"]) for r in loops),
        changed_pickups=sum(r["first_different_command"] is not None for r in loops),
        paired_qpos_error=max(r["same_commands_launch_qpos_error"] for r in loops),
        command_error_rad=max(r["max_command_rad"] for r in results),
    )


def select(bundle, data, extremes=2, controls=12, seed=16161):
    report = json.loads((data / "run.json").read_bytes())
    proposed = json.loads((data / "selection.json").read_bytes())
    if (
        report["kind"] != "g1-continuous-hold-evaluation"
        or report["files"] != evaluation.identity(bundle)
        or not report["keep_launch"]
        or report["substeps"] != 1
        or report["threshold_n"] != THRESHOLD_N
        or any(report.get(k) != v for k, v in proposed.items())
    ):
        raise ValueError("Use a matching native evaluation with --keep-launch")
    groups = report["groups"]
    split = report["split"]
    if groups != evaluation.select(split, list(groups), report["limit"]):
        raise ValueError("Reset IDs do not match the chosen split")
    records = []
    for number, (name, profiles) in enumerate(groups.items()):
        path = data / (name + ".npy")
        if file_sha256(path) != report["sha256"][name]:
            raise ValueError(f"Unverified {name} evaluation")
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
        if (
            rows.shape != (len(profiles), SHOTS)
            or evaluation.summary(rows["score"]) != report["details"][name]
        ):
            raise ValueError("Mismatched hold scores")
        picks = choose(rows["score"], extremes, controls, seed + number)
        for i, reasons in picks.items():
            p, j = divmod(i, SHOTS)
            records.append(
                (
                    dict(group=name, profile=profiles[p], slot=j, reasons=reasons),
                    rows[p, j].copy(),
                )
            )
    return report, records


def audit(
    bundle,
    data,
    output,
    *,
    workers=1,
    extremes=2,
    controls=12,
    seed=16161,
    return_bundle=None,
    g1=None,
):
    if type(workers) is not int or workers <= 0:
        raise ValueError("Expected positive worker count")
    report, records = select(bundle, data, extremes, controls, seed)
    config = dict(
        kind="g1-continuous-hold-arena",
        policy=report["policy"],
        split=report["split"],
        evaluation_sha256=file_sha256(data / "run.json"),
        controls=controls,
        extremes=extremes,
        seed=seed,
    )
    surfaces = None
    source = bundle
    if return_bundle is not None:
        files = return_identity(bundle, return_bundle)
        config.update(kind="g1-arm-return-arena", return_files=files)
        source = return_bundle
    actor = Deployment(source)
    if return_bundle is not None:
        meshes = evaluation.shell.visible(g1)
        if evaluation.shell.identity(meshes) != report["mesh_sha256"]:
            raise ValueError("Use the wrist shells from the hold evaluation")
        surfaces = actor.model(), meshes
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "selection.json", dict(**config, cases=[x for x, _ in records]))

    def run(record):
        return rerun(
            actor, source / "court.xml", report["split"], record, surfaces=surfaces
        )

    trials = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(run, records)):
            trials.append(row)
            if i % 24 == 0:
                print(i, len(records), row["group"], flush=True)
    if report["files"] != evaluation.identity(bundle) or config[
        "evaluation_sha256"
    ] != file_sha256(data / "run.json"):
        raise ValueError("Inputs changed during arena verification")
    total = aggregate(trials)
    if return_bundle is not None:
        if config["return_files"] != return_identity(bundle, return_bundle):
            raise ValueError("Arm return changed during arena verification")
        total.update(return_summary(trials))
    result = dict(**config, total=total, cases=trials)
    write_json(output / "run.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--return-bundle",
        type=Path,
        help="Also run the arm return and verify the 2.7 s hold",
    )
    parser.add_argument(
        "--g1", type=Path, help="Original wrist meshes for the arm return audit"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--extremes", type=int, default=2)
    parser.add_argument("--controls", type=int, default=12)
    parser.add_argument("--seed", type=int, default=16161)
    print(audit(**vars(parser.parse_args()))["total"])
