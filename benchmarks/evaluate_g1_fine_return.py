"""Continue scored G1 shots to 4.6 s without resetting the native solver.

Check the exact recorded prefix. Include the remaining delayed targets
before holding the final command. Distinguish a stable terminal pose from
uninterrupted foot support throughout the shot and hold.
"""

import argparse
from pathlib import Path

import audit_g1_substeps as audit
import mujoco as mj
import numpy as np
from compare_g1_substeps import read
from evaluate_g1_fine_contact import select

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.recovery import HOLD_STEPS
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def zero_loads(feet, substeps):
    """One half-open time interval per contiguous loss of normal force."""
    if (
        feet.ndim != 2
        or feet.shape[1] != 2
        or not len(feet)
        or not np.isfinite(feet).all()
        or substeps not in audit.FACTORS
    ):
        raise ValueError("Expected a force pair per physical step")
    events = []
    for i, side in enumerate(audit.SIDES):
        edges = np.flatnonzero(np.diff(np.r_[False, feet[:, i] <= audit.EPS_N, False]))
        for start, end in edges.reshape(-1, 2):
            events.append(
                dict(
                    side=side,
                    start_ms=float(2 * start / substeps),
                    duration_ms=float(2 * (end - start) / substeps),
                )
            )
    return events


def hold(m, d, issued, delay, substeps, trace):
    if (
        m.opt.timestep != audit.DT / substeps
        or abs(d.time - audit.STEPS * audit.DT) > 1e-9
    ):
        raise ValueError("Incorrect solver position")
    steps = HOLD_STEPS * substeps
    indices = np.minimum(len(issued) - 1, np.arange(HOLD_STEPS) + len(issued) - delay)
    ctrl = issued[indices].repeat(substeps, axis=0)
    feet = np.zeros((steps, 2))
    soles = {m.geom(k).id: int(k.startswith("right")) for k in audit.SOLES}
    floor = m.geom("floor").id
    states = np.empty((steps + 1, m.nq + m.nv))
    states[0] = trace.states[-1]
    for i, command in enumerate(ctrl):
        d.ctrl[:] = command
        mj.mj_step(m, d)
        states[i + 1, : m.nq] = d.qpos
        states[i + 1, m.nq :] = d.qvel
        force = d.efc_force
        for (a, b), index in zip(d.contact.geom, d.contact.efc_address, strict=True):
            if index >= 0 and (a == floor or b == floor):
                foot = soles.get(b if a == floor else a)
                if foot is not None:
                    feet[i, foot] += force[index]
    if d.warning.number.any() or not np.isfinite(states).all():
        raise ArithmeticError("Invalid extended shot")
    end = states[-(250 * substeps + 1) :]
    speed = float(np.linalg.norm(end[:, 43:46], axis=1).max())
    rate = float(np.linalg.norm(end[:, 46:49], axis=1).max())
    error = float(abs(end[:, 22:36] - issued[-1, 15:29]).max())
    demand = abs(audit.actuator_demand(m, states, ctrl)) / m.actuator_forcerange[:, 1]
    return dict(
        rest_speed_m_s=speed,
        rest_rate_rad_s=rate,
        arm_error_rad=error,
        rest_pass=speed < 0.01 and rate < 0.02 and error < 0.05,
        min_hold_n=float(feet.min()),
        peak_hold_demand=float(demand.max()),
        peak_hold_speed=float((abs(states[:, 49:78]) / audit.SPEED).max()),
        unload=zero_loads(np.vstack([trace.feet, feet]), substeps),
    )


def run(finger, folder, series, factor, output):
    actor = Deployment(select(finger, factor))
    config = finger / "finer/frozen.json"
    results = []
    for label in ["nominal"] if series == "nominal" else ["random", "boundary"]:
        src = folder / series
        if series != "nominal":
            src = src / label
        src = src / ("primary" if factor == 1 else "fine")
        rows, _ = read(src, actor, label)
        for case in rows:
            scored, result = audit.shoot(
                actor,
                case["trial"],
                factor,
                record=True,
                continuation=hold,
                check=factor == 1,
            )
            if scored != case["factors"][str(factor)]:
                raise ValueError("Different shot before final hold")
            results.append(dict(index=case["index"], label=label, **result))
            if len(results) % 32 == 0:
                print(len(results), flush=True)
    summary = dict(
        shots=len(results),
        settled=sum(v["rest_pass"] for v in results),
        unloaded_shots=sum(bool(v["unload"]) for v in results),
        min_hold_n=min(r["min_hold_n"] for r in results),
        **{
            key: max(r[key] for r in results)
            for key in (
                "rest_speed_m_s",
                "rest_rate_rad_s",
                "arm_error_rad",
                "peak_hold_demand",
                "peak_hold_speed",
            )
        },
    )
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            kind="g1-fine-return",
            frozen=file_sha256(config),
            factor=factor,
            series=series,
            summary=summary,
            shots=results,
        ),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("finger", "folder", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument(
        "--series", required=True, choices=["nominal", "comparison", "fresh"]
    )
    parser.add_argument("--factor", required=True, type=int, choices=audit.FACTORS)
    print(run(**vars(parser.parse_args())))
