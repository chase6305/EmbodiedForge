"""Diagnose a G1 guide-hand return using the original noise slot and ball.

Keep the reset unchanged between integration clocks, including when the
adjacent row in the study used a different seed. The guide's normal force
is a scalar sum over patches. Its time integral is not the net impulse on
the ball, which also depends on contact directions and friction.
"""

import argparse
from pathlib import Path

import audit_g1_fine_arena as arena
import evaluate_g1_fine_traction as study
import numpy as np
from audit_g1_fine_grip_surface import condition
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import SUPPORT, hold_signals
from embodiedforge.basketball.grip_history import START
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def contact_runs(guide, factor, first_sample):
    """Half-open contact episodes, bounded by the same threshold as court scoring."""
    x = np.asarray(guide)
    if (
        type(factor) is not int
        or factor not in (2, 4)
        or type(first_sample) is not int
        or first_sample < 0
        or x.ndim != 2
        or x.shape[1] != len(REGIONS)
        or not np.isfinite(x).all()
        or np.any(x < 0)
    ):
        raise ValueError("Invalid native guide force or clock")
    load = x.sum(axis=-1)
    present = load > arena.court.EPS_N
    edges = np.flatnonzero(np.diff(present, prepend=False, append=False))
    ms = DT * 1000 / factor
    previous = None
    windows = []
    for lo, hi in edges.reshape(-1, 2).tolist():
        v = load[lo:hi]
        peak = lo + int(v.argmax())
        windows.append(
            dict(
                start_ms=(first_sample + lo) * ms,
                stop_ms=(first_sample + hi) * ms,
                duration_ms=(hi - lo) * ms,
                free_before_ms=None if previous is None else (lo - previous) * ms,
                peak_ms=(first_sample + peak) * ms,
                peak_n=float(load[peak]),
                peak_by_region_n=dict(zip(REGIONS, x[peak].tolist(), strict=True)),
                normal_integral_ns=float(v.sum() * DT / factor),
            )
        )
        previous = hi
    return windows


def limiting_tips(distal, factor, delay, hold):
    """Locate the bottlenecks in the two scoring windows on the incoming pose."""
    ids = [REGIONS.index(name) for name in SUPPORT]
    support = distal[factor * delay :, :, ids]
    checked = hold_signals(support, substeps=factor)
    for k in (
        "six_n",
        "pair_n",
        "six_start_tick",
        "pair_tick",
        "six_longest_ms",
        "pair_missing_ms",
    ):
        np.testing.assert_allclose(checked[k], hold[k], rtol=0, atol=1e-9, err_msg=k)
    ms = DT * 1000 / factor
    start = int(factor * hold["six_start_tick"])
    span = round(150 / ms)
    part = support[start : start + span]
    tick, side, digit = map(int, np.unravel_index(part.argmin(), part.shape))
    push = int(factor * hold["pair_tick"])
    pair = support[push, SIDES.index("right"), :2]
    return dict(
        window_start_ms=(delay * factor + start) * ms,
        six_weakest_ms=(delay * factor + start + tick) * ms,
        six_side=SIDES[side],
        six_digit=SUPPORT[digit],
        six_loads_n=part[tick].tolist(),
        pair_weakest_ms=(delay * factor + push) * ms,
        pair_digit=SUPPORT[int(pair.argmin())],
        pair_loads_n=pair.tolist(),
    )


def wrist_gaps(model, meshes, trace, factor, radius):
    """Match each visible wrist surface to the undeformed ball on incoming poses."""
    from g1_wrist_mesh import from_poses

    centers = from_poses(model, trace.states[None, :-1, :43])
    gaps = {}
    for i, (side, surface) in enumerate(zip(SIDES, meshes, strict=True)):
        if surface.side != side:
            raise ValueError("Mismatched wrist side")
        gap, _ = surface.nearest(centers[:, :, i], radius)
        tick = int(np.nanargmin(gap[0]))
        gaps[side] = dict(
            minimum_mm=float(gap[0, tick]),
            time_ms=tick * 2 / factor,
            overlap_ms=int((gap[0] <= 0).sum()) * 2 / factor,
            guard_n=float(trace.guard_peak_n[tick, i]),
        )
    return gaps


def run(finger, model, output, *, plan, name, index, slot, delays, wrist=False):
    keys = study.schedule(finger, plan, name)
    if (
        type(index) is not int
        or not 0 <= index < len(keys)
        or not delays
        or any(type(t) is not int or not 0 <= t <= 10 for t in delays)
        or len(set(delays)) != len(delays)
    ):
        raise ValueError(
            "Expected an existing profile and unique queues from zero to ten"
        )
    key = keys[index]
    trial = condition(key, slot)
    digest = file_sha256(model / "frozen.json")
    spec = study.read(model / "frozen.json")
    if (
        spec.get("simulation_only") is not True
        or spec["control_period_us"] != 2000
        or spec["integration_us"] != [1000, 500]
        or spec["deploy"] != bundle_identity(model / "deploy")
    ):
        raise ValueError("Expected a frozen fine-step simulation policy")
    actor = Deployment(model / "deploy")
    if wrist:
        from g1_shell_loss import visible

        meshes = visible()
        body = actor.model()
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    forces = {}
    for t in delays:
        for f in (2, 4):
            tag = f"q{t}_s{f}"
            shot, trace = arena.court.shoot(
                actor, dict(trial, delay=t), f, record=True, court="arena", balance=True
            )
            first = (START + t) * f
            guide = trace.regions[first:, SIDES.index("left")]
            episodes = contact_runs(guide, f, first)
            if max(0, len(episodes) - 1) != shot["guide_recontacts"]:
                raise ArithmeticError("Guide return count differs from the court trace")
            forces[tag] = guide.copy()
            records[tag] = dict(
                delay_ticks=t,
                integration_us=round(DT * 1e6 / f),
                first_sample=first,
                limiting_tips=limiting_tips(trace.distal_n, f, t, shot["hold"]),
                episodes=episodes,
                shot=shot,
            )
            if wrist:
                records[tag]["wrist"] = wrist_gaps(
                    body, meshes, trace, f, trial["radius"]
                )
            print(
                tag,
                shot["made"],
                shot["swish"],
                round(shot["hold"]["six_n"], 6),
                round(shot["hold"]["pair_n"], 6),
                shot["guide_recontacts"],
                [e["peak_n"] for e in episodes[1:]],
                flush=True,
            )
    if file_sha256(model / "frozen.json") != digest or spec[
        "deploy"
    ] != bundle_identity(model / "deploy"):
        raise ValueError("Changed model during handoff replay")
    source = output / "guide.npz"
    np.savez_compressed(source, **forces)
    doc = dict(
        kind="g1-guide-contact",
        simulation_only=True,
        plan=study.PLAN_SHA256,
        study=name,
        index=index,
        slot=slot,
        profile=key,
        original_trial=trial,
        frozen=digest,
        regions=REGIONS,
        support_order=SUPPORT,
        sides=SIDES,
        threshold_n=arena.court.EPS_N,
        forces_sha256=file_sha256(source),
        records=records,
    )
    write_json(output / "run.json", doc)
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("finger", "model", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--study", dest="name", choices=study.STUDIES, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--slot", type=int, required=True)
    p.add_argument("--delays", type=int, nargs="+", default=list(range(11)))
    p.add_argument(
        "--wrist",
        action="store_true",
        help="Measure wrist mesh clearance throughout each shot",
    )
    run(**vars(p.parse_args()))
