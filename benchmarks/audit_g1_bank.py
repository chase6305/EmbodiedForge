"""Measure backboard-first makes with pre-aligned, stationary G1 feet."""

import argparse
import json
from pathlib import Path

import audit_g1_fine_arena as arena
import audit_g1_substeps as court
import mujoco as mj
import numpy as np

from embodiedforge.basketball.court import KNOTS, NQ, NV, NetTrace
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.shot_styles import BankShot
from embodiedforge.runtime.hashing import file_sha256


def follow_net(model, data, issued, delay, f, tr):
    """Keep the live court and drain the actuator queue for 500 ms after scoring."""
    n = 250 * f
    extension = NetTrace(model, n, True)
    states = np.empty((n + 1, NQ + NV))
    states[0] = tr.states[-1]
    ball = model.geom("ball").id
    for i in range(n):
        data.ctrl[:] = issued[min(len(issued) - 1, len(issued) + i // f - delay)]
        mj.mj_step(model, data)
        states[i + 1, :NQ] = data.qpos[:NQ]
        states[i + 1, NQ:] = data.qvel[:NV]
        extension.step(data, i)
        for contact in data.contact:
            if contact.efc_address >= 0 and set(contact.geom) == {ball, -1}:
                extension.touch(i, data.efc_force[contact.efc_address], contact.dist)
    if data.warning.number.any() or not np.isfinite(states).all():
        raise ArithmeticError("Invalid court continuation")
    extension.finish(data, states)
    start = 0 if extension.last is None else extension.last + 1
    below = states[start:, 38] < KNOTS[-1, 2] - extension.ball_radius
    return tr, states, extension.positions, bool(below.any()), extension.last


def board_first(shot):
    board = shot["first_board_tick"]
    rim = shot["first_rim_tick"]
    return bool(shot["made"] and board is not None and (rim is None or board < rim))


def schedule(count, seed):
    if count:
        rng = np.random.default_rng([seed, 31])
        for i, trial in enumerate(court.sample(count, seed, False)):
            trial["spot"].update(
                distance=float(rng.uniform(2, 2.6)), angle=float(rng.uniform(-60, 60))
            )
            yield (2, 4)[i % 2], trial
        return
    for d in (2.1, 2.3, 2.5):
        for a in (-55, -45, -30, -15, 0, 15, 30, 45, 55):
            for lag in (0, 3):
                for f in (2, 4):
                    trial = next(court.sample(0, 0, False))
                    trial["spot"].update(name=f"bank-{d}-{a}", distance=d, angle=a)
                    trial["delay"] = lag
                    yield f, trial


def audit(bundle, output, count=0, seed=30122026, net=True):
    actor = Deployment(bundle)
    output.mkdir(exist_ok=False, parents=True)
    with (output / "shots.jsonl").open("x") as log:
        for i, (f, trial) in enumerate(schedule(count, seed)):
            spot = trial["spot"]
            shot = BankShot(actor, spot["distance"], spot["angle"])
            setup = dict(trial, spot=shot.align(spot))
            result, tr = court.shoot(
                shot,
                setup,
                f,
                record=True,
                court="arena" if net else "original",
                court_events=True,
                continuation=follow_net if net else None,
            )
            if net:
                tr, extra, knots, below, last = tr
                # A slow roll can still straddle the hoop at 1.9 s. Keep
                # both decisions, using the same descending-crossing rule.
                path = np.concatenate(
                    [tr.states[tr.release :, 36:39], extra[1:, 36:39]]
                )
                extended = court.score(
                    path,
                    hit_board=result["board_contact"],
                    hit_rim=result["rim_contact"],
                    ball_radius=trial["radius"],
                )
                result["bank_made_2400ms"] = board_first(
                    dict(result, made=extended["made"])
                )
                result["net_exit_2400ms"] = bool(
                    result["net"]["cleared_below_net"]
                    or (
                        below
                        and (
                            result["net"]["last_contact_s"] is not None
                            or last is not None
                        )
                    )
                )
            result["bank_made"] = board_first(result)
            result["slip"] = arena.measured(tr, trial["delay"], f)
            board = result["first_board_tick"]
            result["board_center_m"] = (
                None if board is None else tr.states[board, 36:39].tolist()
            )
            if net and not count and trial["delay"] == 0 and f == 4:
                poses, mesh = arena.capture(tr, f)
                step = arena.STEP * f
                poses = np.concatenate([poses, extra[step::step, :NQ]])
                mesh = np.concatenate([mesh, knots[step::step]])
                np.savez_compressed(
                    output / f"{i:03}.npz",
                    pose=poses,
                    net=mesh,
                    distal=tr.distal_n[: 320 * f],
                    release=tr.release,
                )
            row = dict(
                slot=i,
                substeps=f,
                trial=trial,
                hand="left" if shot.left else "right",
                heading=shot.heading,
                range_m=shot.aim_range,
                board_y=shot.board_y,
                shot=result,
            )
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
    report = dict(
        parent=file_sha256(bundle / "manifest.json"),
        seed=seed if count else None,
        net=net,
        shots=file_sha256(log.name),
    )
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=0)
    p.add_argument("--seed", type=int, default=30122026)
    p.add_argument("--no-net", action="store_true")
    a = p.parse_args()
    audit(a.bundle, a.output, a.count, a.seed, not a.no_net)
