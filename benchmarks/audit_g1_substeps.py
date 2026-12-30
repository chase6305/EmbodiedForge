"""Evaluate time-step sensitivity with the 500 Hz ONNX controller unchanged.

The original court has a physical ring and board, without a deformable net.
The clock for sensor noise, pickup decisions, command updates and motor lag
stays at 2 ms. All contacts and hoop scores use the finer integration clock.
"""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import encoder_error, rollout
from evaluate_g1_drive_transfer import cases

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.court import NQ, NV, NetTrace, has_net
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import (
    LIFT,
    PAIR,
    PUSH,
    SUPPORT,
    THRESHOLD_N,
    hold_signals,
    rise_loads,
)
from embodiedforge.basketball.hand_geometry import (
    HOUSING,
    PATCHES,
    REGIONS,
    TIPS,
    contact_name,
    region,
)
from embodiedforge.basketball.motion import SPOTS, STEPS, Spot, place, reference
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.replay import _release, actuator_demand, score
from embodiedforge.basketball.scene import (
    BALL_MASS,
    BALL_RADIUS,
    DT,
    RIM_SEGMENTS,
    SIDES,
    SOLES,
    SPEED,
    ArmDynamics,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FACTORS = (1, 2, 4)
EPS_N = 1.0e-6


def sample(count, seed, boundary):
    if count:
        yield from cases(
            seed,
            count,
            response="boundary" if boundary else None,
            radius_jitter_mm=1.5,
            rubber_jitter=0.04,
        )
    else:
        for spot in SPOTS:
            yield dict(
                spot=asdict(spot),
                mass=BALL_MASS,
                friction=0.9,
                delay=0,
                offset=[0.0] * 3,
                encoder_sigma=0.0,
                noise_seed=0,
                radius=BALL_RADIUS,
            )


def parameters(trial):
    settings = dict(trial)
    spot = Spot(**settings.pop("spot"))
    if "dynamics" in settings:
        settings["dynamics"] = ArmDynamics(**settings["dynamics"])
    if "rubber" in settings:
        settings["rubber"] = RubberDynamics(**settings["rubber"])
    return spot, settings


def contact_metrics(regions, tips, delay, substeps):
    """Measure duration and impulse on native substeps, with no force resampling."""
    if (
        substeps not in FACTORS
        or not 0 <= delay <= 10
        or regions.shape != (STEPS * substeps, 2, len(REGIONS))
        or tips.shape != (STEPS * substeps, 2, 3)
        or not np.isfinite(regions).all()
        or not np.isfinite(tips).all()
        or np.any(tips < 0)
        or np.any(tips > regions[:, :, :3] + 1e-8)
    ):
        raise ValueError("Expected complete substep measurements for both hands")
    ms = 1000 * DT / substeps

    def at(tick):
        return (tick + delay) * substeps

    # The court stores middle, index, ring in geometry order. hold_signals
    # expects the sensor order index, middle, ring for its named minima.
    ordered = tips[at(0) :, :, [REGIONS.index(name) for name in SUPPORT]]
    lift = tips[at(LIFT.start) : at(LIFT.stop)].min(axis=(1, 2))
    span = np.lib.stride_tricks.sliding_window_view(lift, round(150 / ms))
    push = regions[at(PUSH[0]) : at(PUSH[1]), 1][:, PAIR].min(axis=1)
    hands = regions.sum(axis=2)
    guide = hands[at(grip.START) :, 0]
    little = regions[at(grip.START) :, 0, REGIONS.index("little")]
    alone = (guide - little <= THRESHOLD_N) & (little > THRESHOLD_N)
    release = np.flatnonzero(hands.sum(axis=1) > EPS_N)
    rising = (guide[1:] > EPS_N) & (guide[:-1] <= EPS_N)
    returns = np.maximum.accumulate(guide > EPS_N)[:-1] & rising
    return dict(
        rise=rise_loads(regions, delay, substeps=substeps),
        hold={
            key: float(value)
            for key, value in hold_signals(ordered, substeps=substeps).items()
        },
        six_floor_150ms_n=float(span.min(axis=1).max()),
        dual_ms=float(ms * (push >= THRESHOLD_N).sum()),
        weaker_n=float(push.min()),
        peak_digit_n=float(regions[:, :, :-1].max()),
        guide_little_only_ms=float(ms * alone.sum()),
        guide_little_impulse_mns=float(ms * little.sum()),
        guide_recontacts=int(returns.sum()),
        release_ms=float(ms * (release[-1] + 1)) if release.size else None,
    )


@dataclass(frozen=True)
class SubstepTrace:
    """States include the initial pose. Loads and demands use incoming poses."""

    states: np.ndarray
    commands: np.ndarray
    regions: np.ndarray
    tips: np.ndarray
    feet: np.ndarray
    demand: np.ndarray
    release: int
    distal_n: np.ndarray
    guard_peak_n: np.ndarray
    net: np.ndarray | None = None
    # Solver tangents on the two distal pads in SUPPORT order (index, middle).
    right_slip_m_s: np.ndarray | None = None
    ball_forces_n: np.ndarray | None = None
    inferred_force_n: np.ndarray | None = None
    pad_n: np.ndarray | None = None
    pad_overlap_m: np.ndarray | None = None


def shoot(
    actor,
    trial,
    substeps,
    *,
    check=False,
    record=False,
    continuation=None,
    court="original",
    balance=False,
    perturb_plant=None,
    fingers=None,
    court_events=False,
    readout_only=False,
):
    """An optional continuation receives the live state after the scored prefix.

    A plant perturbation acts only in the simulation, after the original
    deployment has supplied the reference pose on its validated court.
    """
    if continuation is not None and not record:
        raise ValueError("A continuation requires a recorded trajectory")
    spot, cfg = parameters(trial)
    m = actor.model(
        mass=cfg["mass"], friction=cfg["friction"], radius=cfg["radius"], court=court
    )
    if (
        actor.form != "adaptive"
        or substeps not in FACTORS
        or m.opt.timestep != DT
        or m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        or ((m.nq, m.nv, m.nflex) != (NQ, NV, 0) and not has_net(m))
    ):
        raise ValueError(
            "Expected the adaptive fixed-hand court and 1, 2 or 4 substeps"
        )
    for name in ("rubber", "dynamics"):
        if name in cfg:
            cfg[name].apply(m)
    q, _ = reference(m)
    left = getattr(actor, "left", False)
    if left:
        from embodiedforge.basketball.shot_styles import mirror_ready

        if check or balance:
            raise ValueError("Reference and momentum checks require native hand order")
        q = mirror_ready(q)
    # Preserve physical pose and control order. Contact channels are indexed
    # by role (guide, shooting hand), including the distal slip recording.
    hands_by_role = SIDES[::-1] if left else SIDES
    if perturb_plant is not None:
        if check:
            raise ValueError("The rollout comparison requires an unmodified plant")
        m = perturb_plant(m)
    # The policy, PD audit and recorded state keep their original G1 layout.
    arm = m
    qids = slice(None)
    qcore, vcore = slice(NQ), slice(NV)
    if fingers is not None:
        if (
            check
            or balance
            or readout_only
            or continuation is not None
            or perturb_plant is not None
            or substeps == 1
        ):
            raise ValueError("Expected a complete fine-clock finger replay")
        m = fingers.build(arm, cfg, court, STEPS * substeps)
        qids = fingers.qids
        qcore, vcore = qids[:NQ], fingers.vids[:NV]
    q[36:39] += cfg["offset"]
    controller = actor.controller(spot.target)
    m.opt.timestep = DT / substeps
    d = mj.MjData(m)
    d.qpos[qids] = place(q, spot)
    ball, floor, board = (m.geom(k).id for k in ("ball", "floor", "board"))
    rim = {m.geom(f"rim_{k}").id for k in range(RIM_SEGMENTS)}
    pads = {
        m.geom(contact_name(side, part)).id: (i, region(part), part in TIPS)
        for i, side in enumerate(hands_by_role)
        for part in PATCHES
    }
    cushions = {
        m.geom(name).id: i
        for i, side in enumerate(hands_by_role)
        if mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, name := f"{side}_palm_pad") >= 0
    }
    guards = {
        m.geom(contact_name(s, name)).id: i
        for i, s in enumerate(hands_by_role)
        for name in HOUSING
    }
    soles = {m.geom(s).id: int(s.startswith("right")) for s in SOLES}
    # A saved pressure trial can belong to a batched encoder stream. Preserve
    # its slot so that the reference clock replays the same measured lift.
    noise = encoder_error(
        cfg["encoder_sigma"],
        cfg["noise_seed"],
        cfg.get("noise_slot"),
        cfg.get("noise_batch", 16),
    )
    delay = cfg["delay"]
    n = STEPS * substeps
    issued = np.empty((STEPS, arm.nu))
    # Keep the original G1 and ball ordering for all metrics and renderers.
    # The additional flex coordinates belong to the net, after the free ball.
    net = NetTrace(m, n, record) if m.nflex else None
    states = np.empty((n + 1, NQ + NV))
    states[0] = np.r_[d.qpos[qcore], d.qvel[vcore]]
    efforts = np.empty((n, arm.nu))
    ankles = [m.body(f"{s}_ankle_roll_link").id for s in SIDES]
    torso = m.body("torso_link").id
    track = np.empty((n, 2, 2))
    upright = np.empty(n)
    regions = np.zeros((n, 2, len(REGIONS)))
    pad_load = np.zeros((n, 2)) if cushions else None
    overlap = np.zeros_like(pad_load) if record and cushions else None
    distal_n = np.zeros((n, 2, len(TIPS)))
    tips = distal_n[:, :, :3]
    slip = np.zeros((n, 2, 3)) if record else None
    pair = {REGIONS.index(name): i for i, name in enumerate(SUPPORT[:2])}
    shooting = 1
    feet = np.zeros((n, 2))
    board_hit = rim_hit = body_hit = floor_hit = self_hit = False
    board_tick = rim_tick = None
    guard = 0.0
    guard_peak_n = np.zeros((n if record else 0, len(SIDES)))
    impulses = None
    if balance:
        from g1_fine_momentum import BallLoads

        impulses = BallLoads(m, n, pads, guards, rim)
    # Optional simulated fingertip sensors. A control tick sees only contact
    # impulses from completed physics intervals, in shooting-hand order.
    observe = getattr(controller, "observe_tips", None)
    palm = getattr(controller, "observe_palm", None)
    if palm is not None and (pad_load is None or observe is None):
        raise ValueError("Palm feedback requires a shooting pad and both fingers")
    for k in range(STEPS):
        if observe is not None and 0 < k <= grip.READOUT:
            previous = distal_n[(k - 1) * substeps : k * substeps, shooting]
            if palm is not None:
                last = pad_load[(k - 1) * substeps : k * substeps, shooting]
                palm(k, last.mean())
            observe(k, previous[:, list(pair)].mean(axis=0))
        joints = states[k * substeps, 7:36].copy()
        if noise is not None and grip.FIRST <= k <= grip.READOUT:
            joints[grip.JOINTS] += noise[k - grip.FIRST]
        issued[k] = controller.step(k, None, joints)
        if readout_only and k == grip.READOUT:
            return np.r_[controller.target, grip.means(controller.history)]
        applied = max(0, k - delay)
        d.ctrl[: arm.nu] = issued[applied]
        if fingers is not None:
            d.ctrl[arm.nu :] = fingers.targets[applied]
        for sub in range(substeps):
            i = k * substeps + sub
            mj.mj_step(m, d)
            if fingers is not None:
                fingers.capture(d, i)
            states[i + 1, :NQ] = d.qpos[qcore]
            states[i + 1, NQ:] = d.qvel[vcore]
            if net is not None:
                net.step(d, i)
            efforts[i] = d.actuator_force[: arm.nu]
            track[i] = d.xpos[ankles, :2]
            upright[i] = d.xmat[torso, 8]
            force = d.efc_force
            for contact, ((a, b), idx) in enumerate(
                zip(d.contact.geom, d.contact.efc_address, strict=True)
            ):
                if idx < 0:
                    continue
                if a == ball or b == ball:
                    other = b if a == ball else a
                    if impulses is not None:
                        impulses.add(d, i, contact)
                    if other == -1 and net is not None:
                        net.touch(i, force[idx], d.contact.dist[contact])
                    elif other in cushions:
                        side = cushions[other]
                        pad_load[i, side] += force[idx]
                        if overlap is not None:
                            overlap[i, side] = max(
                                overlap[i, side], -d.contact.dist[contact]
                            )
                        regions[i, side, region("palm")] += force[idx]
                    elif other in pads:
                        side, digit, tip = pads[other]
                        regions[i, side, digit] += force[idx]
                        if tip:
                            if (
                                record
                                and side == shooting
                                and digit in pair
                                and force[idx] > EPS_N
                            ):
                                c = d.contact[contact]
                                if c.dim < 3 or distal_n[i, side, digit] > EPS_N:
                                    raise ArithmeticError(
                                        "Expected one frictional contact per fingertip"
                                    )
                                axes = c.frame.reshape(3, 3)[1:]
                                sign = 1 if b == ball else -1
                                slip[i, pair[digit]] = sign * (
                                    axes.T @ d.efc_vel[idx + 1 : idx + 3]
                                )
                            distal_n[i, side, digit] += force[idx]
                    elif other in rim:
                        if not rim_hit:
                            rim_tick = i
                        rim_hit = True
                    elif other == board:
                        if not board_hit:
                            board_tick = i
                        board_hit = True
                    elif other != floor:
                        body_hit = True
                        if other in guards:
                            guard = max(guard, force[idx])
                            if record:
                                j = guards[other]
                                guard_peak_n[i, j] = max(guard_peak_n[i, j], force[idx])
                elif a == floor or b == floor:
                    foot = soles.get(b if a == floor else a)
                    if foot is not None:
                        feet[i, foot] += force[idx]
                    else:
                        floor_hit = True
                else:
                    self_hit = True
    if (
        not controller.finished
        or d.warning.number.any()
        or not np.isfinite(states).all()
    ):
        raise ArithmeticError("Invalid or incomplete substepped shot")
    touches = np.flatnonzero(regions.sum(axis=(1, 2)) > EPS_N)
    if not len(touches) or touches[-1] + 2 > n:
        raise ValueError("No physical release within the scoring horizon")
    release = touches[-1] + 1
    path = states[release:, 36:39]
    commands = issued[np.maximum(np.arange(STEPS) - delay, 0)]
    demand = actuator_demand(arm, states, commands.repeat(substeps, axis=0))
    lower, upper = arm.actuator_forcerange.T
    np.testing.assert_allclose(
        np.clip(demand, lower, upper), efforts, rtol=0, atol=1e-9
    )
    angles = states[:, 7:36]
    low, high = arm.jnt_range[1:30].T
    ratio = abs(demand) / upper
    tick, motor = np.unravel_index(ratio.argmax(), ratio.shape)
    saturated = ratio >= 1 - 1e-9
    result = score(
        path, hit_rim=rim_hit, hit_board=board_hit, ball_radius=cfg["radius"]
    )
    result.update(
        **_release(states[release], spot, dt=m.opt.timestep, components=True),
        apex_m=float(path[:, 2].max()),
        peak_demand_fraction=float(ratio[tick, motor]),
        peak_demand_joint=m.actuator(int(motor)).name,
        peak_demand_ms=float(1000 * tick * m.opt.timestep),
        saturated_ms=float(1000 * saturated.any(axis=1).sum() * m.opt.timestep),
        speed_fraction=float((abs(states[:, NQ + 6 : NQ + 35]) / SPEED).max()),
        joint_margin_rad=float(min((high - angles).min(), (angles - low).min())),
        tilt_deg=float(np.degrees(np.arccos(np.clip(upright.min(), -1, 1)))),
        foot_slip_mm=float(1000 * np.linalg.norm(track - track[:1], axis=2).max()),
        self_contact=self_hit,
        body_floor_contact=floor_hit,
        commands_sha256=hashlib.sha256(
            commands.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        states_sha256=hashlib.sha256(
            states.astype("<f8", copy=False).tobytes()
        ).hexdigest(),
        **contact_metrics(regions, tips, delay, substeps),
        body_ball_contact=body_hit,
        peak_guard_n=float(guard),
        min_foot_load_n=float(feet.min()),
    )
    if getattr(getattr(controller, "table", None), "gate", None) is not None:
        result["fallback"] = bool(
            controller.table.gate(
                np.r_[controller.target, grip.means(controller.history)]
            )
        )
    if court_events:
        result.update(first_board_tick=board_tick, first_rim_tick=rim_tick)
    if impulses is not None:
        result["momentum"] = impulses.check(states, substeps, regions, release)
    if net is not None:
        if fingers is not None:
            from types import SimpleNamespace

            result["net"] = net.finish(SimpleNamespace(qpos=d.qpos[qids]), states)
        else:
            result["net"] = net.finish(d, states)
    if check:
        if substeps != 1:
            raise ValueError("Compare only matching integration clocks")
        original, _ = rollout(actor, spot, court=court, **cfg)
        np.testing.assert_allclose(states, original.states, atol=1e-9, rtol=0)
        np.testing.assert_array_equal(commands, original.commands)
        for key in (
            "release_speed_m_s",
            "free_entry_deg",
            "free_radial_cm",
            "peak_demand_fraction",
            "foot_slip_mm",
        ):
            a, b = original.metrics[key], result[key]
            if a != b and (a is None or b is None or abs(a - b) > 1e-8):
                raise ValueError(f"Inconsistent release or actuator metric {key}")
        for field in ("swish", "made", "rim_contact", "board_contact"):
            if original.metrics[field] != result[field]:
                raise ValueError(f"Inconsistent outcome for {field}")
        result["max_state_error"] = float(np.max(abs(states - original.states)))
    if record:
        trace = SubstepTrace(
            states,
            commands,
            regions,
            tips,
            feet,
            ratio,
            release,
            distal_n,
            guard_peak_n,
            net.positions if net is not None else None,
            slip,
            impulses.forces() if impulses is not None else None,
            impulses.inferred if impulses is not None else None,
            pad_load,
            overlap,
        )
        if continuation is not None:
            return result, continuation(m, d, issued, delay, substeps, trace)
        return result, trace
    return result


def summarize(rows):
    # Retain the summary contract of archived audits that predate rise loads.
    from g1_finger_loads import summary as finger_summary

    rises = [row["rise"] for row in rows if "rise" in row]
    if rises and len(rises) != len(rows):
        raise ValueError("Incomplete rise measurements")
    holds = [row["hold"] for row in rows if "hold" in row]
    extra = {}
    nets = [row["net"] for row in rows if "net" in row]
    if nets:
        if len(nets) != len(rows):
            raise ValueError("Incomplete flex net measurements")
        extra["net"] = dict(
            contacted=sum(r["first_contact_s"] is not None for r in nets),
            cleared=sum(r["cleared_below_net"] for r in nets),
            max_impulse_ns=max(r["normal_impulse_ns"] for r in nets),
        )
    if holds:
        if len(holds) != len(rows):
            raise ValueError("Incomplete continuous fingertip measurements")
        extra["hold"] = dict(
            weak_six=sum(r["six_n"] <= THRESHOLD_N for r in holds),
            weak_pair=sum(r["pair_n"] <= THRESHOLD_N for r in holds),
            min_pair_n=min(r["pair_n"] for r in holds),
            max_missing_ms=max(r["pair_missing_ms"] for r in holds),
        )
    radial = [10 * r["radial_cm"] for r in rows if r["radial_cm"] is not None]
    free = [r for r in rows if r["free_radial_cm"] is not None]
    return dict(
        shots=len(rows),
        free_crossings=len(free),
        mean_free_radial_mm=float(10 * np.mean([r["free_radial_cm"] for r in free]))
        if free
        else None,
        max_free_radial_mm=max((10 * r["free_radial_cm"] for r in free), default=None),
        mean_free_forward_mm=float(np.mean([r["free_forward_mm"] for r in free]))
        if free
        else None,
        min_free_entry_deg=min((r["free_entry_deg"] for r in free), default=None),
        min_release_speed_m_s=min(r["release_speed_m_s"] for r in rows),
        max_release_speed_m_s=max(r["release_speed_m_s"] for r in rows),
        peak_demand_fraction=max(r["peak_demand_fraction"] for r in rows),
        peak_saturated_ms=max(r["saturated_ms"] for r in rows),
        peak_speed_fraction=max(r["speed_fraction"] for r in rows),
        min_joint_margin_rad=min(r["joint_margin_rad"] for r in rows),
        peak_tilt_deg=max(r["tilt_deg"] for r in rows),
        max_foot_slip_mm=max(r["foot_slip_mm"] for r in rows),
        min_foot_load_n=min(r["min_foot_load_n"] for r in rows),
        saturated_shots=sum(r["peak_demand_fraction"] >= 1 - 1e-9 for r in rows),
        self_contacts=sum(r["self_contact"] for r in rows),
        body_floor_contacts=sum(r["body_floor_contact"] for r in rows),
        made=sum(r["made"] for r in rows),
        swishes=sum(r["swish"] for r in rows),
        rim_contacts=sum(r["rim_contact"] for r in rows),
        guard_loads=sum(r["peak_guard_n"] > EPS_N for r in rows),
        body_ball_contacts=sum(r["body_ball_contact"] for r in rows),
        hand_returns=sum(r["guide_recontacts"] > 0 for r in rows),
        unloaded_feet=sum(r["min_foot_load_n"] <= EPS_N for r in rows),
        min_clearance_mm=min(r["clearance_lower_mm"] for r in rows),
        min_six_floor_n=min(r["six_floor_150ms_n"] for r in rows),
        min_dual_ms=min(r["dual_ms"] for r in rows),
        min_weaker_n=min(r["weaker_n"] for r in rows),
        peak_digit_n=max(r["peak_digit_n"] for r in rows),
        **({"rise": finger_summary(rises)} if rises else {}),
        **extra,
        crossings=len(radial),
        mean_radial_mm=float(np.mean(radial)) if radial else None,
        max_radial_mm=max(radial, default=None),
    )


def audit(bundle, output, count=0, seed=52769319, boundary=False):
    if count < 0 or (boundary and not count):
        raise ValueError("Use a positive case count for boundary tests")
    actor = Deployment(bundle)
    output.mkdir(parents=True, exist_ok=False)
    data = output / "shots.jsonl"
    results = {s: [] for s in FACTORS}
    with data.open("x", encoding="utf8") as stream:
        for i, trial in enumerate(sample(count, seed, boundary)):
            shots = {}
            for factor in FACTORS:
                row = shoot(actor, trial, factor, check=factor == 1)
                shots[factor] = row
                results[factor].append(row)
            row = dict(index=i, trial=trial, factors=shots)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            if (i + 1) % 16 == 0:
                print(i + 1, flush=True)
    report = dict(
        kind="g1-integration-substeps",
        policy_sha256=actor.manifest["policy_sha256"],
        recovery_sha256=actor.recovery_sha256,
        court_sha256=actor.manifest["court_sha256"],
        court="original",
        mujoco=mj.__version__,
        seed=seed if count else None,
        sample="boundary" if boundary else "random" if count else "nominal",
        control_dt_s=DT,
        shots_sha256=file_sha256(data),
        factors={k: dict(dt_s=DT / k, **summarize(v)) for k, v in results.items()},
    )
    write_json(output / "run.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--count", type=int, default=0, help="Use 0 for the 16 standard poses"
    )
    parser.add_argument("--seed", type=int, default=52769319)
    parser.add_argument("--boundary", action="store_true")
    print(audit(**vars(parser.parse_args()))["factors"])
