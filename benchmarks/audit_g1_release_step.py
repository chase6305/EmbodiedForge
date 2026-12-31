"""Audit sensitivity of a G1 release to 1 mm changes in requested range.

For each pose, keep the physical target, lift and measured encoder history
fixed. Vary only the controller's calibrated range, at fixed bearing. The
central shot is checked against independent 500 Hz streaming execution.
Report free-flight crossings, not physical hoop scores. All traces stop
before contact with the rim, board or net can affect the ball.
"""

import argparse
import json
import multiprocessing as mp
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from evaluate_g1_ball_transfer import rollout as streaming
from evaluate_g1_drive_transfer import LABELS, cases
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.control import (
    pickup_actions,
    prepare_pickup,
    update_commands,
    update_pickup,
)
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import PATCHES, contact_name
from embodiedforge.basketball.motion import CUP_END, Spot, place, reference
from embodiedforge.basketball.relaxed_lift import RubberDynamics
from embodiedforge.basketball.scene import (
    BALL_RADIUS,
    DT,
    GRAVITY,
    RIM_HEIGHT,
    ArmDynamics,
)
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def crossing_mm(state):
    """Descending intersection of MuJoCo's free, symplectic trajectories."""
    xyz, v = state[:, 36:39], state[:, -6:-3]
    up = v[:, 2] - 0.5 * DT * GRAVITY
    disc = up * up + 2 * GRAVITY * (xyz[:, 2] - RIM_HEIGHT)
    if not ((disc > 0) & (up > 0)).all():
        raise ValueError("No ascending arc through hoop height")
    flight = (up + np.sqrt(disc)) / GRAVITY
    return (xyz[:, :2] + flight[:, None] * v[:, :2]) * 1000


@lru_cache(maxsize=2)
def _actor(bundle):
    actor = Deployment(bundle)
    if actor.form != "adaptive":
        raise ValueError("Expected an adaptive G1 deployment")
    return actor


def _model(actor, options):
    xml = actor.court_xml(
        mass=options["mass"],
        friction=options["friction"],
        radius=options.get("radius", BALL_RADIUS),
    )
    root = ET.fromstring(xml)
    sensors = ET.SubElement(root, "sensor")
    for part in PATCHES:
        ET.SubElement(
            sensors,
            "contact",
            data="force",
            geom1=contact_name("right", part),
            geom2="ball",
        )
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if "rubber" in options:
        options["rubber"].apply(model)
    options["dynamics"].apply(model)
    if model.nsensordata != 3 * len(PATCHES):
        raise ValueError("Unexpected hand force channels")
    return model


def launch(actor, spot, options, offsets_mm):
    """One shared physical prefix, followed by independent simulated shots."""
    model = _model(actor, options)
    delay = options["delay"]
    q, base = reference(model)
    q[36:39] += options["offset"]
    initial = np.r_[0.0, place(q, spot), np.zeros(model.nv)]
    first = grip.START + delay
    data = mj.MjData(model)
    indices = np.maximum(np.arange(first) - delay, 0)
    observed = []
    pickups = pickup_actions(actor)
    queued = prepare_pickup(model, base, pickups)
    for window, action in pickups.values():
        prefix = rollout.rollout(model, data, initial, base[indices[: window.readout]])[
            0
        ][0]
        early = grip.measure(
            prefix[:, 8:37],
            first_step=1,
            sigma=options["encoder_sigma"],
            seed=options["noise_seed"],
            windows=window.windows,
        )
        observed.append(early)
        update_pickup(
            model, base, action, early, window=window, queued=queued.get(window)
        )
    path = rollout.rollout(model, data, initial, base[indices])[0][0]
    joints = grip.measure(
        path[:, 8:37],
        first_step=1,
        sigma=options["encoder_sigma"],
        seed=options["noise_seed"],
    )
    for early in observed:
        np.testing.assert_array_equal(joints[: len(early)], early)
    direction = spot.target / spot.distance
    commands = []
    for offset in offsets_mm:
        observation = np.r_[spot.target + offset * 0.001 * direction, joints]
        update_commands(model, base, actor(observation))
        commands.append(base[grip.START : CUP_END].copy())
    window = np.stack(commands)
    # MuJoCo keeps the last acceleration as the constraint solver's
    # initial guess. Fork it alongside the prefix positions and velocities.
    warmstart = np.repeat(data.qacc_warmstart[None], len(commands), axis=0)
    states, forces = rollout.rollout(
        model,
        data,
        np.repeat(path[-1:], len(commands), axis=0),
        window,
        initial_warmstart=warmstart,
    )
    load = forces.reshape(*forces.shape[:2], len(PATCHES), 3)[..., 0].sum(-1)
    on = load > 1e-6
    if not on.any(axis=1).all() or on[:, -3:].any():
        raise ValueError("Expected loaded fingertips then separation")
    final = len(load[0]) - 1 - on[:, ::-1].argmax(axis=1)
    last_n = load[np.arange(len(load)), final]
    # Time is column zero of every MuJoCo rollout state.
    np.testing.assert_allclose(
        np.diff(states[:, -3:, -6:-3], axis=1),
        np.broadcast_to([0.0, 0.0, -GRAVITY * DT], (len(commands), 2, 3)),
        atol=1e-9,
        rtol=0,
    )
    xy = crossing_mm(states[:, -1, 1:])
    central = len(commands) // 2
    check, error = streaming(actor, spot, **options)
    np.testing.assert_array_equal(
        window[central], check.commands[first : CUP_END + delay]
    )
    np.testing.assert_allclose(
        states[central, :, 1:],
        check.states[first + 1 : CUP_END + delay + 1],
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        check.metrics["free_radial_cm"] * 10,
        np.linalg.norm(xy[central]),
        rtol=0,
        atol=1e-5,
    )
    assert_tick = round(check.metrics["release_s"] / DT)
    if first + final[central] + 1 != assert_tick:
        raise ValueError("Release tick disagrees with streamed replay")
    # Express x along the nominal shot direction, which is also the axis
    # of the request sweep. Keep y to account for sideways deviations.
    a = np.deg2rad(spot.angle)
    xy = xy @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return xy, first + final, last_n, error


def _pair(task):
    folders, spec, offsets = task
    options = dict(spec)
    spot = Spot(**options.pop("spot"))
    options["dynamics"] = ArmDynamics(**options["dynamics"])
    if "rubber" in options:
        options["rubber"] = RubberDynamics(**options["rubber"])
    return [launch(_actor(path), spot, options, offsets) for path in folders]


def statistics(xy, steps, forces, errors, offsets):
    motion = np.diff(xy, axis=1)
    amount = np.linalg.norm(motion, axis=2)
    mismatch = np.linalg.norm(motion - [1, 0], axis=2)
    if not all(np.isfinite(v).all() for v in (amount, forces, errors)):
        raise ArithmeticError("Nonfinite range sweep")
    i, j = np.unravel_index(np.argmax(amount), amount.shape)
    return {
        "pairs": amount.size,
        "mean_movement_mm": float(amount.mean()),
        "p99_movement_mm": float(np.quantile(amount, 0.99)),
        "max_movement_mm": float(amount.max()),
        "max_error_from_one_mm": float(mismatch.max()),
        "more_than_5_mm": int((amount > 5).sum()),
        "more_than_10_mm": int((amount > 10).sum()),
        "mean_last_load_n": float(forces.mean()),
        "max_last_load_n": float(forces.max()),
        "stream_max_state_error": float(np.max(errors)),
        "largest_movement": {
            "trial": int(i),
            "offsets_mm": offsets[j : j + 2].tolist(),
            "crossing_mm": xy[i, j : j + 2].tolist(),
            "last_loaded_ticks": steps[i, j : j + 2].tolist(),
            "last_load_n": forces[i, j : j + 2].tolist(),
        },
    }


def review(directory):
    """Render an offline plot from the exact same pairs used by the audit."""
    report = json.loads((directory / "summary.json").read_bytes())
    data = directory / "sweeps.npz"
    if report["kind"] != "g1-range-sensitivity" or report["data_sha256"] != file_sha256(
        data
    ):
        raise ValueError("Unverified G1 launch sweeps")
    offsets = np.asarray(report["offsets_mm"])
    n = report["count"]
    if (
        n < 1
        or n != len(report["trials"])
        or offsets.ndim != 1
        or len(offsets) < 3
        or not np.all(np.diff(offsets) == 1)
        or offsets[len(offsets) // 2] != 0
    ):
        raise ValueError("Expected a central sweep at 1 mm intervals")
    chart = dict(offsets=offsets.tolist(), dt_ms=1000 * DT)
    chart["distances"] = [float(r["spot"]["distance"]) for r in report["trials"]]
    with np.load(data, allow_pickle=False) as rows:
        for name in LABELS:
            xy, tick, load = (
                rows[f"{name}_{key}"]
                for key in ("crossing_mm", "last_tick", "last_load_n")
            )
            shape = (n, len(offsets))
            if not (xy.shape == (*shape, 2) and tick.shape == load.shape == shape):
                raise ValueError("Wrong G1 launch sweep shapes")
            stats = statistics(xy, tick, load, [0], offsets)
            for key in (
                "pairs",
                "more_than_5_mm",
                "max_movement_mm",
                "largest_movement",
            ):
                if stats[key] != report[name][key]:
                    raise ValueError(f"Launch sweep mismatch in {name} {key}")
            chart[name] = dict(
                xy=xy.round(6).tolist(),
                tick=tick.tolist(),
                load=load.round(6).tolist(),
                worst=stats["largest_movement"],
                peak=stats["max_movement_mm"],
                large=stats["more_than_5_mm"],
            )
    page = Path(__file__).with_name("g1_release_step.html").read_text(encoding="utf-8")
    blob = json.dumps(chart, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    (directory / "index.html").write_text(
        page.replace("__SWEEPS__", blob), encoding="utf-8"
    )


def audit(
    previous,
    current,
    output,
    *,
    count=64,
    half=45,
    workers=1,
    seed=20395702,
    radius_jitter_mm=0.0,
    rubber_jitter=0.0,
    response=None,
):
    if min(count, workers, half) < 1 or half > 100:
        raise ValueError("Expected positive counts and a half-width up to 100 mm")
    if output.exists():
        raise FileExistsError(output)
    folders = previous, current
    actors = [_actor(path) for path in folders]
    margin = 0.001 * half
    offsets = np.arange(-half, half + 1)
    variations = dict(
        response=response,
        radius_jitter_mm=radius_jitter_mm,
        rubber_jitter=rubber_jitter,
    )
    trials = list(cases(seed, count, **variations))
    for job in trials:
        where = job["spot"]
        where["distance"] = float(np.clip(where["distance"], 2 + margin, 3.2 - margin))
    tasks = [(folders, spec, offsets) for spec in trials]
    if workers == 1:
        results = list(map(_pair, tasks))
    else:
        with ProcessPoolExecutor(
            max_workers=min(workers, count), mp_context=mp.get_context("spawn")
        ) as pool:
            results = list(pool.map(_pair, tasks))
    report = dict(
        kind="g1-range-sensitivity",
        mujoco=mj.__version__,
        seed=seed,
        count=count,
        offsets_mm=offsets.tolist(),
        trials=trials,
        **variations,
    )
    arrays = {}
    for ix, (name, actor) in enumerate(zip(LABELS, actors, strict=True)):
        xy, steps, last, err = map(
            np.stack, zip(*(x[ix] for x in results), strict=True)
        )
        report[name] = dict(
            policy_sha256=actor.manifest["policy_sha256"],
            court_sha256=actor.manifest["court_sha256"],
            **statistics(xy, steps, last, err, offsets),
        )
        for k, values in (
            ("crossing_mm", xy),
            ("last_tick", steps),
            ("last_load_n", last),
        ):
            arrays[f"{name}_{k}"] = values
    output.mkdir(parents=True)
    data = output / "sweeps.npz"
    np.savez_compressed(data, **arrays)
    report["data_sha256"] = file_sha256(data)
    write_json(output / "summary.json", report)
    review(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--half", type=int, default=45)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20395702)
    parser.add_argument("--radius-jitter-mm", type=float, default=0.0)
    parser.add_argument("--rubber-jitter", type=float, default=0.0)
    parser.add_argument("--response", choices=("fast", "slow", "boundary"))
    info = audit(**vars(parser.parse_args()))
    for name in LABELS:
        print(name, info[name])
