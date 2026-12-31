"""Audit unseen contact profiles and rerun the most demanding shots in the arena.

All gates are frozen before these trials. Full ONNX windows start from
the saved native lift on the new court. Independently rerun selected resets
with all three graphs, encoder noise, delayed commands and the flexible net.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import g1_distal_entry as entry
import g1_distal_stress as challenge
import g1_rubber_trials as samples
import mujoco as mj
import numpy as np
import torch
from evaluate_g1_ball_transfer import rollout
from fit_g1_distal_policy import TRAIN, VALIDATION, parent, read
from fit_g1_near_reach import FIELDS, report
from g1_ball_trials import SHOTS, unpack
from g1_entry_cases import replay
from g1_lift_storage import verify_samples, write_array

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.court import NQ
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.motion import Spot
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import BALL_RADIUS, DT, RUBBER_CAPSULES_SHA256
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

COLUMNS = np.dtype([("base", FIELDS), ("final", FIELDS)])


def verified(root):
    """Saved release states are interchangeable only for identical pickups."""
    base = root / "base"
    if read(base / "train/run.json")["kind"] == "g1-arm-handoff":
        from fit_g1_arm_release import prepared

        teacher, model, _ = prepared(base)
    else:
        teacher, model, _ = parent(base)
    folder = root / "entry"
    final = Deployment(folder / "deploy")
    a, b = teacher.manifest, final.manifest
    fit = read(folder / "train/run.json")
    if (
        a["court_sha256"] != b["court_sha256"]
        or a["pickup_graphs"]["outputs"] != b["pickup_graphs"]["outputs"]
        or set(b["pickup_graphs"]["outputs"]) != {"support_delta", "lift_delta"}
        or fit["court_sha256"] != b["court_sha256"]
        or fit["checkpoint_sha256"] != b["checkpoint_sha256"]
        or fit["base"] != samples.provenance(base / "deploy", teacher)
    ):
        raise ValueError("Different distal pickups, hand model or entry checkpoint")
    prior = root / ("robust" if "stress_training" in fit else "refined")
    entry.verify(folder / "train", fit, TRAIN, prior=prior, model=model)
    for directory in (base, folder):
        for name, digest in b["pickup_graphs"]["outputs"].items():
            verify_samples(directory / "deploy" / f"{name}.onnx", digest)
    return teacher, final


def trial_profile(shard, profile, *, stress=False):
    """Keep material draws and encoder noise on their original clocks."""
    if stress:
        challenge.population(shard)
        return challenge.PROFILES * shard + profile
    return samples.FIRST + shard * samples.PER_SHARD + profile


def condition(shard, index, row, *, stress=False):
    """Recreate the noisy batch before taking a slot, with its original delay."""
    size = challenge.PROFILES if stress else samples.PER_SHARD
    if (
        type(shard) is not int
        or shard < 0
        or type(index) is not int
        or not 0 <= index < size * SHOTS
    ):
        raise ValueError("Invalid distal release index")
    p, k = divmod(index, SHOTS)
    generator = challenge if stress else samples
    reset, sigma, seed = generator.reset(trial_profile(shard, p, stress=stress))
    for name in ("target", "dynamic", "shift", "lag", "offset"):
        np.testing.assert_array_equal(reset[k][name], row[name])
    delta, *pads = row["shift"]
    target = row["target"]
    angle = float(np.degrees(np.arctan2(target[1], target[0])))
    label = "stress" if stress else "distal"
    spot = Spot(f"{label}-{shard}-{index}", float(np.linalg.norm(target)), angle, angle)
    parameters = dict(
        court="arena",
        **unpack(row["dynamic"]),
        delay=int(row["lag"]),
        offset=row["offset"],
        radius=BALL_RADIUS + delta * 0.001,
        rubber=RubberDynamics(*(1 + np.asarray(pads))),
        encoder_sigma=sigma,
        noise_seed=seed,
        noise_batch=SHOTS,
        noise_slot=k,
    )
    return spot, parameters


LAUNCH_TOLERANCE = 1e-8


def assert_launch_match(delta):
    # Bound the velocity contribution over a single native step.
    np.testing.assert_allclose(delta[..., :NQ], 0, rtol=0, atol=LAUNCH_TOLERANCE)
    np.testing.assert_allclose(delta[..., NQ:] * DT, 0, rtol=0, atol=LAUNCH_TOLERANCE)


def arena(actor, shard, index, row, *, stress=False):
    shot, info, delta, _, _ = arena_measurement(actor, shard, index, row, stress=stress)
    assert_launch_match(delta)
    return shot, info


def arena_measurement(actor, shard, index, row, *, stress=False):
    """Keep the raw coordinate delta when comparing independent feedback paths."""
    spot, parameters = condition(shard, index, row, stress=stress)
    return measure_trial(actor, shard, index, row, spot, parameters)


def measure_trial(actor, shard, index, row, spot, parameters):
    """Run an independently specified shot and retain its launch discrepancy."""
    shot, diff = rollout(actor, spot, **parameters)
    start = grip.START + parameters["delay"]
    expected = actor(np.r_[row["target"], row["angles"]])
    err = np.max(np.abs(shot.commands[start : start + len(expected)] - expected))
    delta = shot.states[start] - row["state"][1:]
    delta[:2] -= spot.origin
    delta[36:38] -= spot.origin
    if not err < 2e-5:
        raise ValueError("Mismatched release command in arena")
    keys = (
        "made",
        "swish",
        "rim_contact",
        "board_contact",
        "motion_valid",
        "clearance_lower_mm",
        "free_radial_cm",
        "free_entry_deg",
        "peak_demand_fraction",
    )
    info = dict(
        shard=shard,
        index=index,
        spot=asdict(spot),
        delay_ticks=parameters["delay"],
        rollout_error=diff,
        launch_qpos_error=float(abs(delta[:NQ]).max()),
        launch_qvel_error=float(abs(delta[NQ:]).max()),
        max_command_rad=float(err),
        metrics={k: shot.metrics[k] for k in keys},
    )
    return shot, info, delta, spot, parameters


def native_pickups(source, actor, shard, indices, launches, *, stress=False):
    """Recollect the complete noisy batches and check both states bit for bit."""
    profiles = sorted({index // SHOTS for index in indices})
    generator = challenge if stress else samples
    for p in profiles:
        batch = generator.collect(source, actor, trial_profile(shard, p, stress=stress))
        original = launches[p * SHOTS : (p + 1) * SHOTS]
        for key in ("angles", "state", "lag", "target", "dynamic", "offset", "shift"):
            np.testing.assert_array_equal(batch["launch"][key], original[key])
    return len(profiles) * SHOTS


def choose(scores):
    """A fixed set of extremes plus every failed/unsafe release, without repeats."""
    reject = (
        (scores["swept_mm"] <= 0)
        | (scores["max_demand"] >= 1)
        | (scores["max_speed"] >= 1)
        | (scores["min_sole_n"] <= 1e-6)
        | (scores["guard_n"] > 1e-6)
        | (scores["guide_recontacts"] > 0)
        | (scores["min_pair_n"] <= 0.1)
    )
    ids = np.flatnonzero(reject).tolist()
    for v in (
        scores["swept_mm"],
        -scores["error_mm"],
        -scores["max_demand"],
        -scores["max_speed"],
        scores["min_sole_n"],
        scores["min_pair_n"],
        -scores["peak_digit_n"],
    ):
        ids.extend(v.argsort(kind="stable")[:3].tolist())
    return list(dict.fromkeys(ids))


def audit(root, data, output, *, workers=1, stress=False):
    if workers < 1:
        raise ValueError("Need a positive number of workers")
    teacher, actor = verified(root)
    base, folder = root / "base/deploy", root / "entry/deploy"
    meta = samples.provenance(base, teacher)
    final = samples.provenance(folder, actor)
    records, blocks, trials = [], [], []
    if stress and meta["court_sha256"] != RUBBER_CAPSULES_SHA256:
        raise ValueError(
            "Stress validation requires base lifts from the full rubber court"
        )
    shards = challenge.VALIDATION if stress else VALIDATION
    sampler = challenge if stress else samples
    sampler_sha = file_sha256(Path(sampler.__file__))
    for shard in shards:
        values, digest = samples.load(
            base, teacher, data, shard, stress=stress, split="validation"
        )
        flat = values.reshape(-1)
        rows = flat["launch"]
        _, scores = replay(folder / "court.xml", actor, rows, workers)
        block = np.empty(len(scores), dtype=COLUMNS)
        block["base"], block["final"] = flat["metrics"], scores
        report1 = report(scores, flat["metrics"])
        blocks.append(block)
        print("Held-out release windows", shard, report1, flush=True)
        indices = choose(scores)
        matched = native_pickups(
            folder / "court.xml", actor, shard, indices, rows, stress=stress
        )
        print("Identical native pickups", shard, matched, flush=True)
        for i in indices:
            _, detail = arena(actor, shard, i, rows[i], stress=stress)
            detail["predicted_clearance_mm"] = float(scores["swept_mm"][i])
            detail["predicted_error_mm"] = float(scores["error_mm"][i])
            trials.append(detail)
        verify_samples(samples.part(data, shard) / "release.npy", digest)
        records.append(
            dict(
                shard=shard,
                releases_sha256=digest,
                count=len(scores),
                exact_pickups=matched,
                summary=report1,
            )
        )

    if (
        file_sha256(Path(sampler.__file__)) != sampler_sha
        or samples.provenance(base, Deployment(base)) != meta
        or samples.provenance(folder, Deployment(folder)) != final
    ):
        raise ValueError("Changed distal controller during evaluation")
    all_scores = np.concatenate(blocks)
    before = all_scores["base"]
    after = all_scores["final"]
    result = report(after, before)
    arena_summary = dict(
        count=len(trials),
        valid_swishes=sum(
            bool(m["metrics"]["swish"] and m["metrics"]["motion_valid"]) for m in trials
        ),
        rim_contacts=sum(bool(m["metrics"]["rim_contact"]) for m in trials),
        min_clearance_mm=min(float(m["metrics"]["clearance_lower_mm"]) for m in trials),
        max_command_rad=max(m["max_command_rad"] for m in trials),
        max_qpos_error=max(m["launch_qpos_error"] for m in trials),
        max_qvel_error=max(m["launch_qvel_error"] for m in trials),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-rubber-stress-validation" if stress else "g1-distal-validation",
            sampler_sha256=sampler_sha,
            population="held-out",
            base=meta,
            controller=final,
            mujoco=mj.__version__,
            dt=DT,
            profiles=records,
            baseline=report(before, before),
            final=result,
            window_scores_sha256=write_array(output / "scores.npy", all_scores),
            arena=arena_summary,
            trials=trials,
        ),
    )
    print("Release windows", result, flush=True)
    print("Selected arena rollouts", arena_summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "data", "output"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Use held-out high-delay and heavy-ball profiles",
    )
    torch.set_num_threads(1)
    audit(**vars(parser.parse_args()))
