"""Paired streaming benchmark for two adaptive G1 ONNX controllers.

The world receives the perturbations, while each actor sees a target and
delayed-motion joint measurements. All issued commands are queued, then
replayed independently to score each shot. By default, the prefix must match
bit for bit. The explicit lift comparison changes only the certified arm
start, its reference and the rubber material, with the same disturbances.
"""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from itertools import chain, islice
from pathlib import Path

import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import rollout, samples
from g1_finger_loads import (
    LIFT,
    PUSH,
    RISE,
    THRESHOLD_N,
    finger_loads,
    guide_handoff,
    lift_loads,
    rise_loads,
    tip_intervals,
)
from g1_finger_loads import summary as finger_summary

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.evaluation import summarize
from embodiedforge.basketball.motion import CUP_END, Spot
from embodiedforge.basketball.recovery import PITCH
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    CAPSULE_COURTS,
    CRADLE_COURT_SHA256,
    DISTAL_COURTS,
    DT,
    FREE_START_COURT_SHA256,
    MIDDLE_CAPSULE_SHA256,
    RELAXED_COURT_SHA256,
    RELAXED_COURTS,
    RUBBER_CAPSULES_SHA256,
    SIDES,
    SMOOTH_COURT_SHA256,
    ArmDynamics,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

LABELS = ("previous", "current")
METRICS_VERSION = 2

# Four servo/link scales, passive damping, ball, reset, queue and aim.
# A complete pass is 128 physical profiles x 8 reset corners x 4 delays
# x 3 ranges x 2 bearings. A shorter pass draws without replacement.
_AXES = (
    *((-1, 1),) * 4,
    (0, 1),
    (0.580, 0.630),
    (0.75, 1.10),
    (-0.003, 0.003),
    (-0.002, 0.002),
    (-0.002, 0.002),
    (0, 4, 7, 10),
    (2.0, 2.6, 3.2),
    (-1.35, 1.35),
)
_GRID = tuple(map(len, _AXES))
BOUNDARY_COUNT = int(np.prod(_GRID))


def _corner(index):
    return tuple(
        axis[i] for axis, i in zip(_AXES, np.unravel_index(index, _GRID), strict=True)
    )


def cases(
    seed,
    count,
    scale=1.0,
    *,
    response=None,
    torque_scale=1.0,
    radius_mm=BALL_RADIUS * 1000,
    radius_jitter_mm=0.0,
    rubber_jitter=0.0,
    pad_indices=None,
    opposite_bearing=False,
):
    """Use the same ball and pose samples at every disturbance level."""
    if count < 1 or not (0 <= scale <= 2):
        raise ValueError("Expected a positive shot count and scale in [0, 2]")
    if not 0 < torque_scale <= 1:
        raise ValueError("Arm torque scale must be in (0, 1]")
    if (
        not np.isfinite([radius_mm, radius_jitter_mm]).all()
        or not 0 <= radius_jitter_mm < radius_mm
    ):
        raise ValueError("The full range of ball radii must be positive and finite")
    if not 0 <= rubber_jitter < 1:
        raise ValueError("Expected a nonnegative fractional rubber jitter below one")
    if response in ("pad-edge", "pad-random"):
        from g1_pad_edges import stress_cases

        yield from stress_cases(
            seed,
            count,
            scale,
            torque_scale,
            radius_mm,
            radius_jitter_mm,
            rubber_jitter,
            random_pads=response == "pad-random",
            indices=pad_indices,
            opposite_bearing=opposite_bearing,
        )
        return
    if pad_indices is not None or opposite_bearing:
        raise ValueError(
            "Explicit indices and opposite bearings require a pad stress test"
        )
    if response in ("support-grid", "support-stress"):
        from g1_support_cases import COUNT, SEED, STRESS_COUNT, STRESS_SEED, trial

        stress = response == "support-stress"
        size, expected = (STRESS_COUNT, STRESS_SEED) if stress else (COUNT, SEED)
        if (
            count > size
            or seed != expected
            or (scale, torque_scale, radius_mm, radius_jitter_mm, rubber_jitter)
            != (1.0, 1.0, BALL_RADIUS * 1000, 1.5, 0.04)
        ):
            raise ValueError(
                f"Support grid {response} requires seed {expected}, up to {size} cases, original drive, 120 ± 1.5 mm radius and 0.04 pad jitter"
            )
        for i in range(count):
            yield trial(i, stress=stress)
        return
    # Keep motor, mass, reset and noise draws identical across tolerance tests.
    sizes = np.random.default_rng([seed, 486391])
    pads = np.random.default_rng([seed, 596217])
    rng = np.random.default_rng([seed, 314159])
    if response not in (None, "fast", "slow", "boundary", "near-fast", "shallow"):
        raise ValueError("Unknown drive-response group")
    edge = np.random.default_rng([seed, 391213])
    if response == "boundary":
        if count > BOUNDARY_COUNT:
            raise ValueError(f"At most {BOUNDARY_COUNT} distinct boundary trials")
        order = edge.permutation(BOUNDARY_COUNT)
    for i, (spot, options) in enumerate(samples(seed, count)):
        p, v, m, a, d = rng.uniform(-1, 1, 5) * scale
        location = asdict(spot)
        if response == "boundary":
            p, v, m, a, d, mass, mu, x, y, z, delay, distance, angle_error = _corner(
                order[i]
            )
            p, v, m, a, d = (sign * scale for sign in (p, v, m, a, d))
            location.update(distance=distance, aim_error=angle_error)
            options.update(
                offset=np.array((x, y, z)), mass=mass, friction=mu, delay=delay
            )
        elif response == "shallow":
            # Selected from training physics alone. Keep both bearings, two
            # distance bands and independent pad draws, including the lower
            # friction corner where heavy balls approach the front rim.
            distance = (
                edge.uniform(2.0, 2.04) if i % 2 == 0 else edge.uniform(2.52, 2.82)
            )
            location.update(
                distance=float(distance),
                aim_error=float(edge.choice((-1, 1)) * edge.uniform(1.17, 1.35)),
            )
            p = -scale * edge.uniform(0.975, 1)
            v = scale * edge.uniform(0.975, 1)
            m = scale * edge.uniform(0.97, 1) * edge.choice((-1, 1, 1, 1))
            a = scale * edge.uniform(0.97, 1) * edge.choice((-1, 1))
            d = scale * (
                edge.uniform(0.96, 1)
                if edge.uniform() < 0.75
                else edge.uniform(0, 0.04)
            )
            signs = edge.choice((-1, 1), 3)
            if edge.uniform() < 0.5:
                signs[2] = -1
            options.update(
                mass=float(edge.uniform(0.6285, 0.63)),
                friction=float(edge.uniform(0.75, 0.76)),
                offset=edge.uniform(0.96, 1, 3) * signs * [0.003, 0.002, 0.002],
                delay=int(edge.choice((0, 4, 7, 10))),
            )
        elif response == "near-fast":
            # Deliberately target the clipped branch of the short-range inverse.
            # These conditional draws are a stress test, not a population rate.
            location.update(
                distance=float(edge.uniform(2.0, 2.02)),
                aim_error=float(edge.choice((-1, 1)) * edge.uniform(1.17, 1.35)),
            )
            p, v = scale * edge.uniform(0.96, 1), -scale * edge.uniform(0.96, 1)
            m, a = scale * edge.uniform(0.95, 1, 2) * edge.choice((-1, 1), 2)
            d = scale * edge.uniform(0, 0.04)
            options.update(
                mass=float(edge.uniform(0.628, 0.63)),
                friction=float(edge.uniform(0.75, 0.76)),
                offset=edge.uniform(0.94, 1, 3)
                * edge.choice((-1, 1), 3)
                * [0.003, 0.002, 0.002],
                delay=int(edge.choice((0, 4, 7, 10))),
            )
        elif response:
            # Keep all nuisance parameters identical across response groups.
            location["distance"] = float(edge.uniform(3.02, 3.20))
            direction = 1 if response == "fast" else -1
            p = direction * scale * edge.uniform(0.7, 1.0)
            v = -direction * scale * edge.uniform(0.7, 1.0)
        dynamics = ArmDynamics(
            kp_scale=1 + p * 0.03,
            kv_scale=1 + v * 0.03,
            torque_scale=torque_scale,
            mass_scale=1 + m * 0.01,
            armature_scale=1 + a * 0.025,
            damping=abs(d) * 0.02,
        )
        if radius_mm != BALL_RADIUS * 1000 or radius_jitter_mm:
            options["radius"] = float(
                (
                    radius_mm
                    + radius_jitter_mm
                    * sizes.uniform(
                        0.92 if response in ("near-fast", "shallow") else -1, 1
                    )
                )
                / 1000
            )
        if rubber_jitter:
            shifts = (
                pads.uniform(0.87, 1, 4) * pads.choice((-1, 1), 4)
                if response in ("near-fast", "shallow")
                else pads.uniform(-1, 1, 4)
            )
            factors = 1 + rubber_jitter * shifts
            options["rubber"] = asdict(RubberDynamics(*map(float, factors)))
        yield {
            "spot": location,
            **options,
            "offset": options["offset"].tolist(),
            "dynamics": asdict(dynamics),
            "encoder_sigma": 0.0002 * scale,
            "noise_seed": int(rng.integers(0, 2**32)),
        }


def _check_lifts(before, after):
    """Compare approved pickup and material changes on the same G1 asset."""
    old, new = (manifest["court_sha256"] for manifest in (before, after))
    if new in DISTAL_COURTS:
        from embodiedforge.basketball.hand_geometry import (
            INSCRIBED_MM,
            MIDDLE_END_MM,
            fitted_contract,
        )

        expected = dict(before["contract"])
        if (
            old != MIDDLE_CAPSULE_SHA256
            or expected.pop("middle_capsule_end_mm", None) != list(MIDDLE_END_MM)
            or expected.get("inscribed_radii_mm") != INSCRIBED_MM
            or "distal_tips_mm" in expected
            or "rubber_patches_mm" in expected
        ):
            raise ValueError("Expected the original middle capsule court")
        expected.update(fitted_contract(DISTAL_COURTS[new]))
        if expected != after["contract"]:
            raise ValueError(
                "Only the fitted distal tips and approved rubber patches may change"
            )
        return
    if new == MIDDLE_CAPSULE_SHA256:
        from embodiedforge.basketball.hand_geometry import MIDDLE_END_MM

        expected = {**before["contract"], "middle_capsule_end_mm": list(MIDDLE_END_MM)}
        if (
            old != CRADLE_COURT_SHA256
            or "middle_capsule_end_mm" in before["contract"]
            or after["contract"] != expected
        ):
            raise ValueError("Only the fitted middle fingertip may change")
        return
    if new not in RELAXED_COURTS or not (
        old == FREE_START_COURT_SHA256
        or (old == RELAXED_COURT_SHA256 and new == SMOOTH_COURT_SHA256)
        or (old == SMOOTH_COURT_SHA256 and new == CRADLE_COURT_SHA256)
    ):
        raise ValueError("Expected the free-start and relaxed-lift deployments")
    first, second = (dict(manifest["contract"]) for manifest in (before, after))
    a = first.pop("relaxed_lift", None)
    b = second.pop("relaxed_lift", None)
    if not b or (old == FREE_START_COURT_SHA256) != (a is None) or first != second:
        raise ValueError("Different contracts outside the lift")
    if old == SMOOTH_COURT_SHA256:
        if (
            not b.get("cradle_sha256")
            or {**a, "cradle_sha256": b["cradle_sha256"]} != b
        ):
            raise ValueError(
                "Different material or base motion in a three-finger trial"
            )
    elif a is not None and {**a, "rubber": b["rubber"]} != b:
        raise ValueError("Different lift motions while comparing rubber profiles")


@lru_cache(maxsize=2)
def _actors(previous, current, compare_lifts=False):
    actors = [Deployment(root) for root in (previous, current)]
    if any(actor.form != "adaptive" for actor in actors):
        raise ValueError("Expected two adaptive deployments")
    if compare_lifts:
        _check_lifts(actors[0].manifest, actors[1].manifest)
        return actors
    for field in ("court_sha256", "contract"):
        if actors[0].manifest[field] != actors[1].manifest[field]:
            raise ValueError(f"Different deployment {field}")
    return actors


def pair(previous, current, shot, court="arena", *, compare_lifts=False):
    """Return both measured trials so a selected pair can be filmed again."""
    actors = _actors(previous, current, compare_lifts)
    options = dict(shot)
    spot = Spot(**options.pop("spot"))
    options["dynamics"] = ArmDynamics(**options["dynamics"])
    if "rubber" in options:
        options["rubber"] = RubberDynamics(**options["rubber"])
    launched = [rollout(a, spot, court=court, **options) for a in actors]
    # Early controllers may only diverge after the first scheduled pickup
    # pulse and motor queue. With no pickup feedback the entire lift is common.
    early = any(a.lift_feedback is not None for a in actors)
    first = grip_history.EARLY_START if early else grip_history.START
    for actor in actors:
        if actor.support_feedback is not None:
            first = min(first, actor.support_window.start)
    prefix = first + options["delay"]
    before, after = [x[0] for x in launched]
    if compare_lifts:
        if actors[1].manifest["court_sha256"] in CAPSULE_COURTS:
            np.testing.assert_array_equal(before.states[0], after.states[0])
            np.testing.assert_array_equal(
                before.commands[:prefix], after.commands[:prefix]
            )
            return launched
        # Only the fourteen arm angles may differ at reset. In particular
        # the free ball starts in the same place with identical velocity.
        np.testing.assert_array_equal(before.states[0, :22], after.states[0, :22])
        np.testing.assert_array_equal(before.states[0, 36:], after.states[0, 36:])
        return launched
    np.testing.assert_array_equal(before.commands[:prefix], after.commands[:prefix])
    np.testing.assert_array_equal(
        before.states[: prefix + 1], after.states[: prefix + 1]
    )
    return launched


def replay_metrics(shot, error, version):
    """Recreate every recorded metric in the specified pair log version."""
    if version not in (1, METRICS_VERSION):
        raise ValueError("Unknown paired replay metrics version")
    measured = {**shot.metrics, "stream_max_state_error": error}
    if version == 1:
        # The earlier reports predate the descending-angle measurement.
        measured.pop("free_entry_deg", None)
    return json.loads(json.dumps(measured, allow_nan=False))


def verified_pairs(root, indices, *, previous=None, report_name="paired"):
    """Regenerate selected trials with the exact actors and verify every metric."""
    report = json.loads((root / report_name / "summary.json").read_bytes())
    log = root / report_name / "pairs.jsonl"
    if report["court"] != "arena" or file_sha256(log) != report["pairs_sha256"]:
        raise ValueError("Expected a matching paired arena evaluation")
    folders = (previous or root / "baseline", root / "deploy")
    compare = report.get("compare_lifts") is True
    for actor, name in zip(_actors(*folders, compare), LABELS, strict=True):
        if any(
            actor.manifest[k] != report[name][k]
            for k in ("policy_sha256", "court_sha256")
        ):
            raise ValueError("Pair belongs to a different deployment")
    keep = {}
    with log.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            if i in indices:
                keep[i] = json.loads(line)
    if not indices or len(keep) != len(indices):
        raise ValueError("Choose distinct indices in the paired log")
    records = []
    for i in indices:
        row = keep[i]
        trial = row["trial"]
        if report.get("response") == "paired-row":
            from g1_ball_trials import paired_condition

            if not report.get("development") or trial != paired_condition(
                *report["paired_rows"][i]
            ):
                raise ValueError("Different paired reset, slot or sensor noise")
        data = []
        for label, (r, error) in zip(
            LABELS, pair(*folders, trial, compare_lifts=compare), strict=True
        ):
            check = replay_metrics(r, error, report.get("metrics_version", 1))
            if check != row[label]:
                raise ValueError(f"Replay mismatch for {label} trial {i}")
            if "digits" in row and row["digits"][label] != finger_loads(
                r.hand_region_loads_n, r.metrics["release_s"], trial["delay"]
            ):
                raise ValueError(f"Finger load mismatch for {label} trial {i}")
            if "rise_window" in report or "rise" in row:
                if row.get("rise", {}).get(label) != rise_loads(
                    r.hand_region_loads_n, trial["delay"]
                ):
                    raise ValueError(f"Rise load mismatch for {label} trial {i}")
            if "handoff" in row and row["handoff"][label] != guide_handoff(
                r.hand_region_loads_n, trial["delay"]
            ):
                raise ValueError(f"Guide handoff mismatch for {label} trial {i}")
            if "lift" in row and row["lift"][label] != lift_loads(
                r.hand_region_loads_n,
                trial["delay"],
                both="both" in report[label]["lift"],
                patches=r.hand_patch_loads_n
                if "tips" in report[label]["lift"]
                else None,
            ):
                raise ValueError(f"Lift support mismatch for {label} trial {i}")
            if report.get("tip_intervals") and row["tip_intervals"][
                label
            ] != tip_intervals(r.hand_patch_loads_n, trial["delay"]):
                raise ValueError(f"Fingertip timing mismatch for {label} trial {i}")
            data.append(r)
        if "arm_window" in report or "transfer" in row:
            from g1_arm_transfer_metrics import window

            if report.get("arm_window") != window() or row.get(
                "transfer"
            ) != _arm_transfer(data, trial):
                raise ValueError(f"Different transfer window or loads for trial {i}")
        records.append((i, trial, data))
    return report, records


def stance_check(before, after, delay):
    """Require identical loaded motion and a freely flying ball in both runs."""
    first, stop = grip_history.STANCE + delay, CUP_END + delay
    change = after.commands - before.commands
    allowed = np.zeros_like(change, dtype=bool)
    allowed[first:stop, PITCH] = True
    if np.any(change[~allowed]):
        raise ValueError("Changed commands outside the post-release leg window")
    # A late balance fit may freeze the first few pitch pulses. Check the
    # whole unchanged prefix through the actual onset, including any late
    # hand contacts. Identical commands retain the original window check.
    changed = np.flatnonzero(change.any(axis=1))
    if changed.size:
        first = int(changed[0])
    np.testing.assert_array_equal(before.states[: first + 1], after.states[: first + 1])
    np.testing.assert_array_equal(before.hand_region_loads_n, after.hand_region_loads_n)
    release = before.metrics["release_s"]
    if (
        release is None
        or release >= first * DT
        or before.hand_loads_n[first:].any()
        or after.hand_loads_n[first:].any()
    ):
        raise ValueError("Incomplete release at start of stance adjustment")
    # Free body pose and velocity including rotation. Require the same net
    # response as well, allowing for float32 knot recording precision.
    ball = np.r_[36:43, 78:84]
    np.testing.assert_allclose(
        before.states[:, ball], after.states[:, ball], rtol=0, atol=1e-8
    )
    if before.net is not None:
        np.testing.assert_allclose(before.net, after.net, rtol=0, atol=1e-6)
    return {
        "leg_change_rad": float(np.abs(change).max()),
        "release_margin_ms": 1000 * (first * DT - release),
        "ball_position_difference_m": float(
            np.linalg.norm(
                before.states[:, 36:39] - after.states[:, 36:39], axis=1
            ).max()
        ),
        "net_difference_m": float(np.abs(before.net - after.net).max())
        if before.net is not None
        else None,
    }


@lru_cache(maxsize=2)
def _surface(middle_capsule=False, distal_capsules=False):
    from audit_g1_hands import LoadedMesh

    return LoadedMesh(middle_capsule=middle_capsule, distal_capsules=distal_capsules)


def _arm_transfer(shots, trial):
    from g1_arm_transfer_metrics import check_prefix, transfer

    delay = trial["delay"]
    check_prefix(*shots, delay)
    surface = _surface(True, DISTAL_COURTS[RUBBER_CAPSULES_SHA256])
    return {
        label: transfer(surface, shot, delay, trial.get("radius", BALL_RADIUS))
        for label, shot in zip(LABELS, shots, strict=True)
    }


def _score(task):
    (
        previous,
        current,
        trial,
        court,
        post_release,
        hand_mesh,
        compare_lifts,
        arm_transfer,
    ) = task
    results = pair(previous, current, trial, court, compare_lifts=compare_lifts)
    row = {
        "trial": trial,
        "tip_intervals": {
            label: tip_intervals(r.hand_patch_loads_n, trial["delay"])
            for label, (r, _) in zip(LABELS, results, strict=True)
        },
        "lift": {
            label: lift_loads(
                r.hand_region_loads_n, trial["delay"], patches=r.hand_patch_loads_n
            )
            for label, (r, _) in zip(LABELS, results, strict=True)
        },
        "rise": {
            label: rise_loads(r.hand_region_loads_n, trial["delay"])
            for label, (r, _) in zip(LABELS, results, strict=True)
        },
        "handoff": {
            label: guide_handoff(r.hand_region_loads_n, trial["delay"])
            for label, (r, _) in zip(LABELS, results, strict=True)
        },
        "digits": {
            label: finger_loads(
                r.hand_region_loads_n, r.metrics["release_s"], trial["delay"]
            )
            for label, (r, _) in zip(LABELS, results, strict=True)
        },
        **{
            label: {**r.metrics, "stream_max_state_error": error}
            for label, (r, error) in zip(LABELS, results, strict=True)
        },
    }
    if arm_transfer:
        row["transfer"] = _arm_transfer([shot for shot, _ in results], trial)
    if post_release:
        row["stance"] = stance_check(results[0][0], results[1][0], trial["delay"])
    if hand_mesh:
        actors = _actors(previous, current, compare_lifts)
        row["hand_mesh"] = {
            label: _surface(
                actor.manifest["court_sha256"] in CAPSULE_COURTS,
                DISTAL_COURTS.get(actor.manifest["court_sha256"], False),
            ).trace(shot, ball_radius=trial.get("radius", BALL_RADIUS))[0]
            for label, (shot, _), actor in zip(LABELS, results, actors, strict=True)
        }
    return row


def _mesh_summary(rows):
    result = {}
    for side in SIDES:
        values = [r[side] for r in rows]
        largest = max(range(len(values)), key=lambda i: values[i]["max_signed_gap_mm"])
        counts = Counter()
        for value in values:
            counts.update(value["patch_steps"])
        result[side] = {
            "patch_steps": dict(counts),
            "shots_with_positive_gap": sum(v["positive_gap_steps"] > 0 for v in values),
            "loaded_steps": sum(v["loaded_steps"] for v in values),
            "positive_gap_steps": sum(v["positive_gap_steps"] for v in values),
            "min_signed_gap_mm": min(v["min_signed_gap_mm"] for v in values),
            "max_signed_gap_mm": values[largest]["max_signed_gap_mm"],
            "max_gap_trial": largest,
            "max_gap_tick": values[largest]["max_gap_tick"],
            "max_separated_force_n": max(v["max_separated_force_n"] for v in values),
        }
    return result


def pressure_summary(rows, digits):
    """Keep physical motion, saturation and hand contact distinct in comparisons."""

    def continuous(shot):
        return shot["unloaded_steps"] == 0 and all(
            shot["hands"][side]["contact_breaks"] == 0
            and shot["hands"][side]["guard_contact_steps"] == 0
            and shot["hands"][side]["backside_steps"] == 0
            for side in SIDES
        )

    expected_ms = 1000 * DT * (PUSH[1] - PUSH[0])
    full = [row["push_pair_ms"] == expected_ms for row in digits]
    kept = [continuous(shot) for shot in rows]
    return {
        "start_tick": PUSH[0],
        "stop_exclusive": PUSH[1],
        "threshold_n": THRESHOLD_N,
        "full_push_shots": sum(full),
        "continuous_contact_shots": sum(kept),
        "continuous_full_push_swishes_without_saturation": sum(
            int(
                p
                and c
                and shot["motion_valid"]
                and shot["swish"]
                and shot["saturated_joints"] == 0
            )
            for p, c, shot in zip(full, kept, rows, strict=True)
        ),
    }


def _summary(rows):
    free = [r["free_radial_cm"] for r in rows if r["free_radial_cm"] is not None]
    return {
        **summarize(rows),
        "p95_free_radial_cm": float(np.quantile(free, 0.95)) if free else None,
        "max_free_radial_cm": max(free, default=None),
        "shots_with_contact_breaks": sum(
            any(row["hands"][s]["contact_breaks"] for s in SIDES) for row in rows
        ),
        "max_state_error": max(r["stream_max_state_error"] for r in rows),
    }


def _pairs(pool, tasks, workers):
    """Keep outstanding native replays bounded on the largest stress grids."""
    pending = iter(tasks)
    while batch := list(islice(pending, max(32, workers * 12))):
        yield from pool.map(_score, batch)


def paired_conditions(rows):
    """Recover selected development shots with no randomized substitutions."""
    from g1_ball_trials import paired_condition

    if (
        not rows
        or any(len(row) != 2 for row in rows)
        or len(set(map(tuple, rows))) != len(rows)
    ):
        raise ValueError("Expected distinct paired profile and slot combinations")
    return [paired_condition(*indices) for indices in rows]


def evaluate(
    previous,
    current,
    output,
    *,
    count=512,
    seed=94062731,
    scale=1.0,
    workers=1,
    court="arena",
    post_release=False,
    response=None,
    hand_mesh=False,
    torque_scale=1.0,
    compare_lifts=False,
    radius_mm=BALL_RADIUS * 1000,
    radius_jitter_mm=0.0,
    rubber_jitter=0.0,
    pad_indices=None,
    opposite_bearing=False,
    paired_rows=None,
    arm_transfer=False,
):
    if type(workers) is not int or workers < 1:
        raise ValueError("Use a positive worker count")
    if post_release and compare_lifts:
        raise ValueError("Post-release invariance requires an identical lift")
    actors = _actors(previous, current, compare_lifts)
    contact = {}
    if arm_transfer:
        from g1_arm_transfer_metrics import window

        if compare_lifts or any(
            a.manifest["court_sha256"] != RUBBER_CAPSULES_SHA256 for a in actors
        ):
            raise ValueError("Arm transfer requires matching full rubber courts")
    if radius_mm != BALL_RADIUS * 1000 or radius_jitter_mm:
        contact.update(radius_mm=radius_mm, radius_jitter_mm=radius_jitter_mm)
    if rubber_jitter:
        contact["rubber_jitter"] = rubber_jitter
        for actor in actors:
            # Check both extrema before scheduling any rollouts.
            for z in (-1, 1):
                RubberDynamics(*([1 + z * rubber_jitter] * 4)).apply(actor.model())
    if opposite_bearing:
        contact["opposite_bearing"] = True
    if pad_indices is not None:
        count = len(pad_indices)
        contact["pad_indices"] = list(pad_indices)
    if paired_rows is None:
        trials = cases(
            seed, count, scale, response=response, torque_scale=torque_scale, **contact
        )
    else:
        if (
            contact
            or response is not None
            or seed != 94062731
            or scale != 1.0
            or torque_scale != 1.0
            or court != "arena"
        ):
            raise ValueError(
                "Paired rows require the original arena reset and noise settings"
            )
        trials = iter(paired_conditions(paired_rows))
        count = len(paired_rows)
        seed = None
        response = "paired-row"
        contact.update(paired_rows=paired_rows, development=True)
    # Validate the full setting before creating any paths or worker processes.
    first = next(trials)
    tasks = (
        (
            previous,
            current,
            trial,
            court,
            post_release,
            hand_mesh,
            compare_lifts,
            arm_transfer,
        )
        for trial in chain((first,), trials)
    )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "pairs.jsonl"
    rows = {name: [] for name in LABELS}
    digits = {name: [] for name in LABELS}
    rises = {name: [] for name in LABELS}
    handoffs = {name: [] for name in LABELS}
    transfers = {name: [] for name in LABELS}
    lifts = {name: [] for name in LABELS}
    meshes = {name: [] for name in LABELS}
    checks = []
    with (
        ProcessPoolExecutor(
            max_workers=min(count, workers), mp_context=mp.get_context("spawn")
        ) as pool,
        path.open("x", encoding="utf-8") as file,
    ):
        for i, result in enumerate(_pairs(pool, tasks, workers)):
            print(json.dumps(result, allow_nan=False), file=file)
            for name in LABELS:
                rows[name].append(result[name])
                digits[name].append(result["digits"][name])
                rises[name].append(result["rise"][name])
                handoffs[name].append(result["handoff"][name])
                if arm_transfer:
                    transfers[name].append(result["transfer"][name])
                lifts[name].append(result["lift"][name])
                if hand_mesh:
                    meshes[name].append(result["hand_mesh"][name])
            if post_release:
                checks.append(result["stance"])
            if (i + 1) % 32 == 0:
                file.flush()
                print(i + 1, flush=True)
    flags = np.array(
        [[r["motion_valid"] and r["swish"] for r in rows[name]] for name in LABELS]
    )
    report = {
        "seed": seed,
        "metrics_version": METRICS_VERSION,
        "trials": count,
        "tip_intervals": True,
        "rise_window": {
            "start_tick": RISE.start,
            "stop_exclusive": RISE.stop,
            "threshold_n": THRESHOLD_N,
        },
        "lift_window": {
            "start_tick": LIFT.start,
            "stop_exclusive": LIFT.stop,
            "threshold_n": THRESHOLD_N,
        },
        "scale": scale,
        "response": response,
        **contact,
        **({"arm_window": window()} if arm_transfer else {}),
        **({"compare_lifts": True} if compare_lifts else {}),
        **({"torque_scale": torque_scale} if torque_scale != 1.0 else {}),
        "mujoco": mj.__version__,
        "court": court,
        "pairs_sha256": file_sha256(path),
        "new_valid_swishes": int((~flags[0] & flags[1]).sum()),
        "lost_valid_swishes": int((flags[0] & ~flags[1]).sum()),
    }
    if checks:
        net = [
            c["net_difference_m"] for c in checks if c["net_difference_m"] is not None
        ]
        report["stance"] = {
            "verified": len(checks),
            "adjusted": sum(c["leg_change_rad"] > 0 for c in checks),
            "peak_change_rad": max(c["leg_change_rad"] for c in checks),
            "min_release_margin_ms": min(c["release_margin_ms"] for c in checks),
            "max_ball_position_difference_m": max(
                c["ball_position_difference_m"] for c in checks
            ),
            "max_net_difference_m": max(net, default=None),
        }
    for name, actor in zip(LABELS, actors, strict=True):
        report[name] = {
            "policy_sha256": actor.manifest["policy_sha256"],
            "court_sha256": actor.manifest["court_sha256"],
            "digits": finger_summary(digits[name]),
            "rise": finger_summary(rises[name]),
            "handoff": finger_summary(handoffs[name]),
            "push": pressure_summary(rows[name], digits[name]),
            "lift": {
                side: finger_summary([x[side] for x in lifts[name]])
                for side in (*SIDES, "both", "tips")
            },
            **_summary(rows[name]),
        }
        if arm_transfer:
            report[name]["transfer"] = finger_summary(transfers[name])
        if hand_mesh:
            report[name]["hand_mesh"] = _mesh_summary(meshes[name])
    write_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=94062731)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument(
        "--opposite-bearing",
        action="store_true",
        help="Reverse the pad trial's lateral aim only. Keep its reset, motors and encoder noise.",
    )
    parser.add_argument(
        "--pad-indices",
        type=int,
        nargs="+",
        help="Replay only the specified pad trial IDs in order, overriding --count",
    )
    parser.add_argument(
        "--paired-row",
        type=int,
        action="append",
        dest="paired_rows",
        nargs=2,
        metavar=("PROFILE", "SLOT"),
        help="Replay this varied development lift from reset. Repeat for another pair. Overrides --count.",
    )
    parser.add_argument(
        "--response",
        choices=(
            "fast",
            "slow",
            "boundary",
            "near-fast",
            "shallow",
            "pad-edge",
            "pad-random",
            "support-grid",
            "support-stress",
        ),
        help="Long shots with opposing gains, fast or shallow heavy-ball shots, reset extremes, or the development pad stress test",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--radius-mm",
        type=float,
        default=BALL_RADIUS * 1000,
        help="Test a fixed physical basketball radius in both courts",
    )
    parser.add_argument(
        "--radius-jitter-mm",
        type=float,
        default=0.0,
        help="Half-width about --radius-mm. Pad tests use the endpoints, other tests sample uniformly.",
    )
    parser.add_argument(
        "--rubber-jitter",
        type=float,
        default=0.0,
        help="Independent relative half-width for progressive pad response coefficients",
    )
    parser.add_argument(
        "--torque-scale",
        type=float,
        default=1.0,
        help="Fraction of nominal arm actuator torque available in both worlds",
    )
    parser.add_argument(
        "--arm-transfer",
        action="store_true",
        help="Check the common early pickup and measure both distal pads through handoff",
    )
    parser.add_argument(
        "--hand-mesh",
        action="store_true",
        help="audit loaded frames against both visual hand meshes (local G1 meshes, SciPy, trimesh)",
    )
    parser.add_argument("--court", choices=("arena", "original"), default="arena")
    parser.add_argument(
        "--post-release", action="store_true", help=stance_check.__doc__
    )
    parser.add_argument(
        "--compare-lifts", action="store_true", help=_check_lifts.__doc__
    )
    report = evaluate(**vars(parser.parse_args()))
    print({name: report[name]["valid_swishes"] for name in LABELS})
