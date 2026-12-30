"""Replay a multi-finger G1 throw at 500 Hz using only the ONNX simulation bundle.

Pass the run directory containing deploy/, or the directory of a completed
fit_g1_ball_profile.py calibration. No training tools or robot meshes are used.
Use --hand-csv to inspect the incoming pose's actual normal forces tick by tick.
Use --settle to run a further 2.7 seconds at the last target and score balance.
"""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from embodiedforge.basketball import grip_history
from embodiedforge.basketball.court import NQ, NV
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import (
    LIFT,
    PUSH,
    RISE,
    SUPPORT,
    THRESHOLD_N,
    finger_loads,
    guide_handoff,
    hold_signals,
    lift_loads,
    rise_loads,
    support_order,
)
from embodiedforge.basketball.hand_geometry import PATCHES, REGIONS, TIPS
from embodiedforge.basketball.motion import (
    CUP_END,
    SENSE,
    SPOTS,
    STEPS,
    Spot,
    place,
    reference,
)
from embodiedforge.basketball.recovery import HOLD_STEPS, settling_metrics
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.replay import observation, replay
from embodiedforge.basketball.scene import BALL_MASS, DT, MULTI_FINGER, SIDES


def load_run(root):
    actor = Deployment(root / "deploy")
    if actor.form not in MULTI_FINGER:
        raise ValueError("Use a cupped or adaptive G1 simulation bundle")
    physical = dict(mass=BALL_MASS, friction=0.9)
    if (root / "ball.json").exists():
        profile = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        params = json.loads((root / "ball.json").read_text(encoding="utf-8"))
        if profile["policy_sha256"] != actor.manifest["policy_sha256"] or any(
            profile.get(k) != v for k, v in params.items()
        ):
            raise ValueError("Calibration and ONNX identity mismatch")
        physical = {k: profile[k] for k in physical}
    return actor, physical


def rise_report(regions, delay):
    """Locate one-digit intervals on the same clock as the hand camera."""
    start, stop = RISE.start + delay, RISE.stop + delay
    stats = rise_loads(regions, delay)
    window = regions[start:stop]
    _, single = support_order(window)
    strongest = window[..., : REGIONS.index("palm")].argmax(-1)
    runs = {}
    for j, side in enumerate(SIDES):
        digit = np.where(single[:, j], strongest[:, j], -1)
        cuts = np.flatnonzero(np.diff(np.r_[-1, digit, -1]))
        rows = []
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            if digit[a] < 0:
                continue
            load = window[a:b, j, digit[a]]
            rows.append(
                dict(
                    finger=REGIONS[digit[a]],
                    start_tick=int(start + a),
                    stop_exclusive=int(start + b),
                    peak_tick=int(start + a + load.argmax()),
                    peak_n=float(load.max()),
                )
            )
        runs[side] = rows
    return dict(start_tick=start, stop_exclusive=stop, single_intervals=runs, **stats)


def hold_report(patches, delay):
    """Check actual tip loads on the incoming-pose clock used by the CSV."""
    if (
        type(delay) is not int
        or not 0 <= delay <= 10
        or patches.ndim != 3
        or patches.shape[1:] != (len(SIDES), len(PATCHES))
    ):
        raise ValueError("Expected hand patches and a motor queue of 0 to 10 ticks")
    ids = [list(PATCHES).index(part) for part in SUPPORT]
    tips = patches[delay:, :, ids]
    scores = hold_signals(tips)
    # Include release rows before the final push. A brief drop between
    # the rise and the push counts even when both windows pass separately.
    right = tips[RISE.start : PUSH[1], SIDES.index("right"), :2]
    intervals = []
    for j, name in enumerate(SUPPORT[:2]):
        low = right[:, j] <= THRESHOLD_N
        edges = np.flatnonzero(np.diff(np.r_[False, low, False])).reshape(-1, 2)
        for first, end in edges:
            intervals.append(
                dict(
                    finger=name,
                    start_tick=delay + RISE.start + int(first),
                    stop_exclusive=delay + RISE.start + int(end),
                    min_n=float(right[first:end, j].min()),
                )
            )
    return {
        "start_tick": RISE.start + delay,
        "stop_exclusive": PUSH[1] + delay,
        "threshold_n": THRESHOLD_N,
        "passed": bool(
            scores["six_n"] > THRESHOLD_N and scores["pair_n"] > THRESHOLD_N
        ),
        "weak_intervals": sorted(intervals, key=lambda r: r["start_tick"]),
        **{
            k: (int(v) + delay if k.endswith("_tick") else float(v))
            for k, v in scores.items()
        },
    }


def write_hands(stream, traces):
    """Each region sums its patches. Tip columns are a subset, never added twice."""
    writer = csv.writer(stream)
    parts = (*SUPPORT, *(name for name in REGIONS if name not in SUPPORT))
    # Append the two outer fingers after the original CSV columns.
    extra = tuple(k for k in TIPS if k not in SUPPORT)
    tips = [(side, k) for group in (SUPPORT, extra) for side in SIDES for k in group]
    hands = [SIDES.index(side) for side, _ in tips]
    ids = [list(PATCHES).index(k) for _, k in tips]
    fields = [f"{side}_{part}_n" for side in SIDES for part in parts] + [
        f"{side}_{key}_tip_n" for side, key in tips
    ]
    writer.writerow(["spot", "tick", "time_ms", "command_tick", *fields])
    for name, delay, regions, patches in traces:
        loads = regions[..., [REGIONS.index(k) for k in parts]]
        digits = patches[:, hands, ids]
        for tick, (row, pads) in enumerate(zip(loads, digits, strict=True)):
            writer.writerow(
                [
                    name,
                    tick,
                    round(1000 * DT * tick),
                    max(0, tick - delay),
                    *row.flat,
                    *pads.flat,
                ]
            )


def throw(
    actor,
    model,
    spot,
    *,
    delay=0,
    offset_mm=(0.0, 0.0, 0.0),
    motion_model=None,
    traces=None,
    settle=False,
):
    # The adaptive model observes only joint angles during the lift.
    # The original cupped model uses 20 early ball readings.
    controller = actor.controller(spot.target)
    data = mj.MjData(model)
    q, _ = reference(model)
    q[36:39] += np.asarray(offset_mm) * 0.001
    data.qpos[:] = place(q, spot)
    horizon = STEPS + (HOLD_STEPS if settle else 0)
    controls = np.empty((horizon, model.nu))
    trajectory = np.empty((horizon, NQ + NV))
    for tick in range(horizon):
        ball = None
        if not controller.encoder_only and SENSE.start <= tick < SENSE.stop:
            ball = observation(spot, data.qpos[36:39])[2:]
        # Hold the issued target before applying the motor queue. Even the
        # last delayed commands must arrive in the extended simulation.
        controls[tick] = (
            controller.step(tick, ball, data.qpos[7:36])
            if tick < STEPS
            else controls[STEPS - 1]
        )
        data.ctrl[:] = controls[max(0, tick - delay)]
        mj.mj_step(model, data)
        trajectory[tick, :NQ] = data.qpos[:NQ]
        trajectory[tick, NQ:] = data.qvel[:NV]
    if not controller.finished or data.warning.number.any():
        raise ArithmeticError("Incomplete throw or MuJoCo warning")
    # Independent resimulation with the motor commands supplies contact
    # metrics. Nothing from this pass is fed back to the controller.
    applied = controls[np.maximum(0, np.arange(horizon) - delay)]
    measured = replay(
        model, spot, applied_controls=applied, offset=np.asarray(offset_mm) * 0.001
    )
    np.testing.assert_allclose(trajectory, measured.states[1:], rtol=0, atol=1e-9)
    stats = measured.metrics
    lift = lift_loads(
        measured.hand_region_loads_n, delay, patches=measured.hand_patch_loads_n
    )
    hands = {}
    for j, side in enumerate(SIDES):
        loads = measured.hand_region_loads_n[:, j]
        fingers = (loads[:, :-1] > THRESHOLD_N).sum(1)
        hands[side] = {
            "normal_at_reset_n": dict(
                zip(REGIONS, loads[0].round(4).tolist(), strict=True)
            ),
            "multi_finger_ms": round(float((fingers >= 2).sum()) * DT * 1000),
            "three_finger_ms_60_to_330": round(lift[side]["three_ms"]),
            "peak_finger_n": float(loads[:, :-1].max()),
            "breaks": stats["hands"][side]["contact_breaks"],
            "first_load_s": stats["hands"][side]["first_load_s"],
            "wrist_housing_peak_n": stats["hands"][side]["guard_peak_n"],
            "off_ms": round(stats["hands"][side]["last_load_s"] * 1000),
        }
    result = {
        "spot": spot.name,
        "made": stats["made"],
        "swish": stats["swish"],
        "motion_valid": stats["motion_valid"],
        "violations": stats["motion_violations"],
        "radial_cm": stats["radial_cm"],
        "hands": hands,
        "six_tips": lift["tips"],
    }
    if settle:
        result["settling"] = settling_metrics(measured, controls[-1])
    if actor.form == "adaptive":
        # Compute these from the independent replay only, after closing
        # the loop. No contact measurements are inputs to inference.
        guide = guide_handoff(measured.hand_region_loads_n, delay)
        push = finger_loads(measured.hand_region_loads_n, stats["release_s"], delay)
        result["rise"] = rise_report(measured.hand_region_loads_n, delay)
        result["continuous_hold"] = hold_report(measured.hand_patch_loads_n, delay)
        result["handoff"] = {
            "start_tick": grip_history.START + delay,
            "stop_exclusive": CUP_END + delay,
            "push_pair_ms": push["push_pair_ms"],
            "min_weaker_finger_n": push["min_weaker_finger_n"],
            **guide,
        }
    if motion_model is not None:
        from embodiedforge.basketball.tip_motion import WINDOWS, metrics, velocities

        normal, slide, ratio, error = velocities(
            motion_model,
            measured.states,
            applied,
            measured.hand_region_loads_n,
            delay=delay,
            patches=measured.hand_patch_loads_n,
        )
        result["sliding"] = {
            "max_velocity_error_m_s": error,
            **{
                name: metrics(normal[t], slide[t], ratio[t])
                for name, t in WINDOWS.items()
            },
        }
    if traces is not None:
        traces.append(
            (
                spot.name,
                delay,
                measured.hand_region_loads_n,
                measured.hand_patch_loads_n,
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--court", choices=("arena", "original"), default="arena")
    parser.add_argument("--mass", type=float, help="simulated ball mass in kg")
    parser.add_argument("--friction", type=float, help="simulated sliding friction")
    parser.add_argument(
        "--radius-mm", type=float, help="simulated ball radius in millimetres"
    )
    parser.add_argument(
        "--rubber-scales",
        nargs=4,
        type=float,
        metavar=("TIME", "DAMPING", "IMPEDANCE", "WIDTH"),
        help="relative pad response scales in the progressive rubber simulation",
    )
    parser.add_argument(
        "--sliding",
        action="store_true",
        help="Reconstruct loaded fingertip speeds and paths after the shot",
    )
    parser.add_argument(
        "--settle",
        action="store_true",
        help="Hold the final command for 2.7 s and measure the last 0.5 s",
    )
    parser.add_argument("--delay-ticks", type=int, default=0, choices=range(11))
    parser.add_argument(
        "--hand-csv",
        type=Path,
        help="Write a new CSV of per-tick finger, palm and fingertip loads after replay.",
    )
    parser.add_argument(
        "--offset-mm",
        nargs=3,
        type=float,
        default=(0.0, 0.0, 0.0),
        metavar=("X", "Y", "Z"),
    )
    positions = parser.add_mutually_exclusive_group()
    positions.add_argument(
        "--range-m", type=float, help="straight-ahead throw distance"
    )
    positions.add_argument(
        "--spot", choices=["all", *[s.name for s in SPOTS]], default="R-Elbow"
    )
    args = parser.parse_args()
    actor, physical = load_run(args.run)
    for name in physical:
        value = getattr(args, name)
        if value is not None:
            if actor.form != "adaptive":
                parser.error(
                    "Change ball properties with an adaptive simulation bundle"
                )
            physical[name] = value
    if args.radius_mm is not None:
        if actor.form != "adaptive" or not 0 < args.radius_mm < np.inf:
            parser.error(
                "Use a positive finite radius with an adaptive simulation bundle"
            )
        physical["radius"] = args.radius_mm * 0.001
    model = actor.model(**physical, court=args.court)
    motion_model = None
    if args.sliding:
        if actor.form != "adaptive" or model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC:
            parser.error("Sliding requires an adaptive bundle with elliptic friction")
        motion_model = actor.model(**physical) if model.nflex else model
    if args.rubber_scales is not None:
        try:
            pads = RubberDynamics(*args.rubber_scales)
            pads.apply(model)
            if motion_model is not None and motion_model is not model:
                pads.apply(motion_model)
        except ValueError as exc:
            parser.error(str(exc))
    spots = [s for s in SPOTS if args.spot in ("all", s.name)]
    if args.range_m is not None:
        if not 2.0 <= args.range_m <= 3.2:
            parser.error("Use a forward distance from 2.0 to 3.2 m")
        spots = [Spot("center", args.range_m, 0.0)]
    if not np.isfinite(args.offset_mm).all():
        parser.error("Placement offsets must be finite")
    if args.hand_csv is not None and args.hand_csv.exists():
        parser.error("Choose a new file for --hand-csv")
    traces = [] if args.hand_csv is not None else None
    shots = [
        throw(
            actor,
            model,
            s,
            delay=args.delay_ticks,
            offset_mm=args.offset_mm,
            motion_model=motion_model,
            traces=traces,
            settle=args.settle,
        )
        for s in spots
    ]
    result = {
        "simulation_only": True,
        "mujoco": mj.__version__,
        "court": args.court,
        "form": actor.form,
        "delay_ticks": args.delay_ticks,
        "offset_mm": args.offset_mm,
        "tick_ms": 1000 * DT,
        "support_window": dict(
            start_tick=LIFT.start,
            stop_exclusive=LIFT.stop,
            threshold_n=THRESHOLD_N,
            motor_delay_aligned=True,
        ),
        "policy_sha256": actor.manifest["policy_sha256"],
        **physical,
        "valid_swishes": sum(row["swish"] and row["motion_valid"] for row in shots),
        "shots": shots,
    }
    if actor.recovery_sha256 is not None:
        result["recovery_sha256"] = actor.recovery_sha256
    if args.settle:
        result["hold_ticks"] = HOLD_STEPS
        result["stable_swishes"] = sum(
            row["swish"] and row["settling"]["stable_return"] for row in shots
        )
    if args.rubber_scales is not None:
        result["rubber_scales"] = args.rubber_scales
    if actor.form == "adaptive":
        result["continuous_holds"] = sum(
            row["continuous_hold"]["passed"] for row in shots
        )
        result["decision_ticks"] = (
            [grip_history.EARLY_READOUT, grip_history.READOUT]
            if actor.lift_feedback is not None
            else [grip_history.READOUT]
        )
        if actor.wrist_feedback is not None:
            result["decision_ticks"].insert(0, grip_history.WRIST.readout)
        if actor.support_feedback is not None:
            window = actor.support_window
            result["decision_ticks"].insert(0, window.readout)
            if window.preset:
                result["prequeued_ticks"] = window.contract()["prequeued_ticks"]
        result["command_ticks"] = [
            tick + grip_history.START - grip_history.READOUT
            for tick in result["decision_ticks"]
        ]
        result["radius_mm"] = float(model.geom("ball").size[0] * 1000)
    if traces is not None:
        with args.hand_csv.open("x", encoding="utf-8", newline="") as stream:
            write_hands(stream, traces)
        result["hand_csv"] = str(args.hand_csv)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
