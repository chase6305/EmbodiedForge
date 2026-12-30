"""Cross every rubber setting with every motor profile during the ONNX pickup.

Run a native MuJoCo prefix, querying the exported policy only at closed
encoder windows. Keep encoder draws fixed across changes of material and
radius. Replay selected extrema as complete streaming throws in the arena.
The grid measures support. Only the replayed extrema have shot outcomes.
"""

import argparse
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import rollout as throw
from g1_support_cases import CORNERS, NOISE, OFFSETS, make_trial
from g1_support_sensors import (
    METRICS,
    arm_gaps_mm,
    instrumented,
    measures,
    tip_velocity,
)
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.control import (
    pickup_actions,
    prepare_pickup,
    update_pickup,
)
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import LIFT, lift_loads, sustained
from embodiedforge.basketball.motion import Spot, place, reference
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import ARM_CAPSULES, DT, ArmDynamics
from embodiedforge.basketball.tip_motion import path_stats, velocities
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

SHIFTS = (-1.5, 1.5)
PADS = tuple(itertools.product((-0.04, 0.04), repeat=4))
DELAYS = (0, 4, 7, 10)
LAG = np.repeat(DELAYS, len(OFFSETS))
SHAPE = (len(CORNERS), len(SHIFTS), len(PADS), len(LAG))
COUNT = int(np.prod(SHAPE))
SEED = 552398541
SLOT = np.arange(len(LAG))[:, None]
CLOCK = np.maximum(0, np.arange(grip.START + max(DELAYS)) - LAG[:, None])
ALIGNED = LAG[:, None] + np.arange(grip.START)


def trial(index, seed=SEED):
    """Map a row in the compact grid back to the entire arena reset."""
    if type(index) is not int or not 0 <= index < COUNT:
        raise ValueError("Expected a support edge index")
    i, side, pad, slot = map(int, np.unravel_index(index, SHAPE))
    return make_trial(
        dict(
            profile=i,
            slot=slot,
            shift=(SHIFTS[side], *PADS[pad]),
            delay=int(LAG[slot]),
            offset=OFFSETS[slot % len(OFFSETS)].tolist(),
            seed=seed + i,
        ),
        len(LAG),
    )


def prefix(model, actor, spot, seed):
    """Measured joint histories come from the previously queued commands."""
    data = mj.MjData(model)
    q, base = reference(model)
    reset = []
    for offset in OFFSETS:
        start = q.copy()
        start[36:39] += offset
        reset.append(np.r_[0.0, place(start, spot), np.zeros(model.nv)])
    initial = np.tile(reset, (len(DELAYS), 1))
    pickups = pickup_actions(actor)
    queued = prepare_pickup(model, base, pickups)
    plan = np.tile(base[: grip.START], (len(LAG), 1, 1))
    # Ten extra rows let delayed motors finish the prefix. They are never
    # measured after the nominal pickup end for that particular delay.
    clock = CLOCK.clip(max=grip.START - 1)
    observations = []

    def observe(path, window):
        return grip.measure(
            path[:, :, 8:37],
            first_step=1,
            sigma=NOISE,
            seed=seed,
            windows=window.windows,
        )

    for tick, (window, action) in sorted(pickups.items()):
        path = rollout.rollout(model, data, initial, plan[SLOT, clock[:, :tick]])[0]
        angles = observe(path, window)
        observations.append((window, angles))
        for commands, row in zip(plan, angles, strict=True):
            update_pickup(
                model, commands, action, row, window=window, queued=queued.get(window)
            )
    control = plan[SLOT, clock]
    path, sensor = rollout.rollout(model, data, initial, control)
    for window, earlier in observations:
        if not np.array_equal(observe(path, window), earlier):
            raise ArithmeticError("Pickup changed its own observation")
    # Contact sensors measure the incoming state, not the integrated pose.
    states = np.concatenate((initial[:, None], path[:, :-1]), axis=1)
    values, tips = measures(
        model,
        states[SLOT, ALIGNED],
        control[SLOT, ALIGNED],
        sensor[SLOT, ALIGNED],
        with_tips=True,
    )
    if not np.isfinite(values).all() or not np.isfinite(path).all():
        raise ArithmeticError("Nonfinite support prefix")
    stats = dict(zip(METRICS, values.T, strict=True))
    # Match the motor clock, excluding the additional constant command
    # padding on shorter queues. Sensors report the pre-integration pose.
    arms = arm_gaps_mm(sensor)[SLOT, ALIGNED]
    if not np.isfinite(arms).all():
        raise ArithmeticError("Nonfinite arm clearance")
    stats["min_arm_torso_mm"] = arms.min((1, 2))
    stats.update(sustained(tips.min(axis=(2, 3))))
    motion = tip_velocity(model, sensor[SLOT, ALIGNED[:, LIFT]])
    stats.update(path_stats(tips, motion))
    return stats


def summarize(rows):
    """Preserve paired comparisons across pads as well as per-shot minima."""
    spans = rows["longest_ms"]
    if spans.size == 0 or spans.size % int(np.prod(SHAPE[1:])):
        raise ValueError("Expected complete material sweeps")
    by_pad = spans.reshape(-1, len(PADS), len(LAG))
    worst = by_pad.min(axis=1)
    result = dict(
        count=int(spans.size),
        metrics={
            name: dict(
                min=float(values.min()),
                mean=float(values.mean()),
                max=float(values.max()),
            )
            for name, values in rows.items()
        },
        outside_tip_samples=int(rows["loaded_outside_tips"].sum()),
        guard_contacts=int(np.count_nonzero(rows["peak_guard_n"] > 1e-6)),
        paired_resets=int(worst.size),
        paired_span_ms=dict(
            mean=float(np.ptp(by_pad, axis=1).mean()),
            max=float(np.ptp(by_pad, axis=1).max()),
        ),
        thresholds={},
    )
    if "min_arm_torso_mm" in rows:
        result["arm_contacts"] = int(np.count_nonzero(rows["min_arm_torso_mm"] <= 0.0))
    for key in ("longest_ms", "longest_over_half_n_ms", "longest_over_one_n_ms"):
        data = rows[key].reshape(by_pad.shape)
        result["thresholds"][key] = {
            str(k): dict(
                shots=int(np.count_nonzero(data >= k)),
                every_pad=int(np.count_nonzero(data.min(axis=1) >= k)),
            )
            for k in (100, 150, 180, 200)
        }
    return result


def recheck(actor, index, seed, rows):
    """Replay both 500 Hz controller and independent contact scoring pass."""
    settings = trial(index, seed)
    options = dict(settings)
    spot = Spot(**options.pop("spot"))
    options["dynamics"] = ArmDynamics(**options["dynamics"])
    options["rubber"] = RubberDynamics(**options["rubber"])
    shot, error = throw(actor, spot, court="arena", **options)
    tips = lift_loads(
        shot.hand_region_loads_n, options["delay"], patches=shot.hand_patch_loads_n
    )["tips"]
    for k, value in tips.items():
        field = "loaded_outside_tips" if k == "outside_tip_samples" else k
        np.testing.assert_allclose(rows[field][index], value, rtol=0, atol=1e-7)
    # Independent check against the two tangent rows of the friction
    # constraint, on the complete controller's recorded trajectory.
    model = actor.model(**{k: options[k] for k in ("mass", "friction", "radius")})
    options["rubber"].apply(model)
    options["dynamics"].apply(model)
    # Independently compare the read-only distance sensor to closest
    # points recomputed from actual arena poses without any added sensors.
    pose = mj.MjData(model)
    trunk = model.geom("torso_collision").id
    links = [model.geom(name).id for name in ARM_CAPSULES]
    gap = np.inf
    start = settings["delay"]
    for state in shot.states[start : start + grip.START]:
        pose.qpos[:] = state[: model.nq]
        mj.mj_fwdPosition(model, pose)
        gap = min(
            gap,
            *(
                mj.mj_geomDistance(model, pose, trunk, part, 1.0, None)
                for part in links
            ),
        )
    np.testing.assert_allclose(
        1000 * gap, rows["min_arm_torso_mm"][index], atol=1e-5, rtol=0
    )
    normal, slip, _, mismatch = velocities(
        model,
        shot.states,
        shot.commands,
        shot.hand_region_loads_n,
        delay=settings["delay"],
        patches=shot.hand_patch_loads_n,
    )
    checked = {k: float(v) for k, v in path_stats(normal[LIFT], slip[LIFT]).items()}
    # The arena adds the flex net to the solve. Keep counts exact and
    # measure the small differences from the rigid prefix explicitly.
    delta = {k: float(abs(rows[k][index] - v)) for k, v in checked.items()}
    for k, value in checked.items():
        atol = (
            0.0 if k == "loaded_tip_samples" else (1e-5 if k.endswith("_mm") else 1e-4)
        )
        np.testing.assert_allclose(
            rows[k][index], value, rtol=0, atol=atol, err_msg=f"{k} at {index}"
        )
    return dict(
        index=index,
        trial=settings,
        sliding=checked,
        measured_arm_torso_mm=1000 * gap,
        absolute_difference=delta,
        max_velocity_error_m_s=mismatch,
        tips=tips,
        metrics=shot.metrics,
        stream_max_state_error=error,
    )


def audit(bundle, output, *, workers=1, profiles=SHAPE[0], seed=SEED):
    if workers < 1 or not 1 <= profiles <= len(CORNERS) or seed < 0:
        raise ValueError("Invalid support edge sweep")
    actor = Deployment(bundle)
    if actor.form != "adaptive" or actor.lift_feedback is None:
        raise ValueError("Expected a deployed adaptive pickup")
    source = bundle / "court.xml"
    spot = Spot(**trial(0, seed)["spot"])

    def group(job):
        i, radius, pads = job
        model = instrumented(source, i, radius, pads, motion=True, arms=True)
        return prefix(model, actor, spot, seed + i)

    count = int(profiles * np.prod(SHAPE[1:]))
    rows = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = itertools.product(range(profiles), SHIFTS, PADS)
        cursor = 0
        while jobs := list(itertools.islice(groups, max(32, 2 * workers))):
            for block in pool.map(group, jobs):
                for key, column in block.items():
                    if key not in rows:
                        rows[key] = np.empty(count)
                    rows[key][cursor : cursor + len(LAG)] = column
                cursor += len(LAG)
            if cursor % 8192 == 0 or cursor == count:
                print("pickup edges", cursor, count, flush=True)
    result = summarize(rows)
    extrema = {
        key: int(rows[key].argmin())
        for key in (
            "longest_ms",
            "longest_over_half_n_ms",
            "longest_over_one_n_ms",
            "best_150ms_floor_n",
            "min_guard_mm",
            "min_arm_torso_mm",
        )
    }
    for key in (
        "peak_digit_n",
        "peak_effort",
        "longest_tip_path_mm",
        "sliding_weighted_mm_s",
    ):
        extrema[key] = int(rows[key].argmax())
    checks = [recheck(actor, k, seed, rows) for k in sorted(set(extrema.values()))]
    output.mkdir(parents=True, exist_ok=False)
    path = output / "grid.npz"
    np.savez_compressed(path, **rows)
    write_json(
        output / "run.json",
        dict(
            kind="g1-support-edges",
            manifest_sha256=file_sha256(bundle / "manifest.json"),
            grid_sha256=file_sha256(path),
            seed=seed,
            encoder_sigma=NOISE,
            profiles=profiles,
            order=["profile", "radius_mm_shift", "rubber_shift", "delay", "offset"],
            radius_mm_shift=SHIFTS,
            rubber_shift=PADS,
            delay=DELAYS,
            offset=OFFSETS.tolist(),
            dt=DT,
            lift_ticks=[LIFT.start, LIFT.stop],
            extrema=extrema,
            checks=checks,
            **result,
        ),
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--profiles", type=int, default=len(CORNERS))
    parser.add_argument("--seed", type=int, default=SEED)
    report = audit(**vars(parser.parse_args()))
    print(report["metrics"]["longest_ms"])
