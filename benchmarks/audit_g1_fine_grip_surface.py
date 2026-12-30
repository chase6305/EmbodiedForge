"""Replay a G1 shot at its actual ball radius and verify the visible finger mesh.

The pressure study uses batches of 28 resets. Reproduce the original
encoder stream and motor delay on the physical court, including the slot
within its batch. The two clocks use separate incoming states and forces.
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import audit_g1_substeps as court
import g1_fine_grip_cases as cases
import numpy as np
from audit_g1_fine_surface import Surfaces
from g1_lift_storage import bundle_identity
from g1_substep_trials import SHOTS, unpack

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.grip_history import START
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256


def condition(key, slot):
    if type(slot) is not int or not 0 <= slot < SHOTS or key[-1] not in (2, 4):
        raise ValueError("Expected a paired fine shot")
    t = cases.trial(key)
    if t.previous is not None:
        raise ValueError("Unexpected history before reset")
    profile = unpack(t.dynamics)
    target = t.targets[slot]
    angle = float(np.degrees(np.arctan2(target[1], target[0])))
    spot = court.Spot(
        f"{key[3]}-{key[4]}-{slot}", float(np.linalg.norm(target)), angle, angle
    )
    seed = t.seed
    if isinstance(seed, np.random.Generator):
        seed = seed.bit_generator.state
    elif not isinstance(seed, dict):
        seed = int(seed)
    r, *pads = t.shift
    return dict(
        spot=asdict(spot),
        offset=t.positions[slot].tolist(),
        delay=int(t.delay[slot]),
        mass=float(profile["mass"]),
        friction=float(profile["friction"]),
        dynamics=asdict(profile["dynamics"]),
        radius=float(court.BALL_RADIUS + r * 0.001),
        rubber=asdict(court.RubberDynamics(*(1 + np.asarray(pads)))),
        encoder_sigma=float(t.sigma),
        noise_seed=seed,
        noise_slot=slot,
        noise_batch=SHOTS,
    )


def check_pose(trace, trial, f, r):
    spot, _ = court.parameters(trial)
    tick = (START + trial["delay"]) * f
    x = trace.states[tick].copy()
    for i in (0, 36):
        x[i : i + 2] -= spot.origin
    return float(abs(x - r["state"][1:]).max())


def shot(actor, trial, factor, *, reference=None):
    result, trace = court.shoot(actor, trial, factor, record=True)
    if reference is not None:
        err = check_pose(trace, trial, factor, reference)
        actual_mm = result["free_radial_cm"] * 10.0
        expected_mm = 1000.0 * np.linalg.norm(
            reference["crossing"] - reference["target"]
        )
        if not err < 2.0e-8 or not abs(actual_mm - expected_mm) < 0.001:
            raise ArithmeticError("Physical trial and saved release state differ")
    return result, trace


def select(keys, values):
    """Probe extrema on both clocks and every flagged profile in the study."""
    for f in (2, 4):
        keep = np.array([k[-1] == f for k in keys])[:, None]
        if not keep.any():
            raise ValueError("Missing physics clock")
        worst = {}

        def mark(i, j, kind, worst=worst):
            worst.setdefault((int(i), int(j)), []).append(kind)

        for name in [
            "six_n",
            "pair_n",
            "shell_mm",
            "guard_mm",
            "foot_n",
            "arm_mm",
            "swept_mm",
            "demand",
            "speed",
            "error_mm",
        ]:
            sign = -1 if name in ("demand", "speed", "error_mm") else 1
            rank = np.where(keep, sign * values[name], np.inf)
            mark(*np.unravel_index(rank.argmin(), rank.shape), name)
        for risk, mask in [
            ("guide", values["guide_recontacts"] > 0),
            ("pair", values["pair_n"] <= court.THRESHOLD_N),
            ("swish", values["swept_mm"] < 0),
            ("shell", values["shell_mm"] <= 0),
            ("limit", values["demand"] >= 1.0 - 1.0e-9),
            ("weak", values["six_n"] <= court.THRESHOLD_N),
        ]:
            for i, j in zip(*np.where(keep & mask), strict=True):
                mark(i, j, risk)
        for (i, j), labels in worst.items():
            yield i, j, labels


def scenes(study, model, scan):
    if study == "nominal":
        if scan is not None:
            raise ValueError("The standard poses require no pressure grid")
        for factor in (2, 4):
            for trial in court.sample(0, None, False):
                yield trial, factor, dict(name=trial["spot"]["name"]), None
        return
    if scan is None:
        raise ValueError("Expected the complete grip study for this deployment")
    report = cases.read(scan / "run.json")
    keys = [tuple(k) for k in report["cases"]]
    if any(
        k[2]
        not in (("validation",) if study == "validation" else ("train", "development"))
        for k in keys
    ):
        raise ValueError("Different grip grid")
    v, r = cases.load(scan, keys, bundle_identity(model / "deploy"))
    selected = list(select(keys, v))
    if study == "development":
        # Documented difficult transitions and the former rim contact.
        requested = [(1345, 25), (1339, 13), (1996, 12), (657, 8), (101, 17)]
        existing = {(i, j) for i, j, _ in selected}
        selected.extend(
            (i, j, ["comparison"]) for i, j in requested if (i, j) not in existing
        )
    for i, j, labels in selected:
        key = keys[i]
        trial = condition(key, j)
        yield trial, key[-1], dict(index=i, case=key, slot=j, extrema=labels), r[i, j]


def summarize(records):
    return dict(
        shots=len(records),
        loaded=sum(x["loaded"] for x in records),
        made=sum(x["shot"]["made"] for x in records),
        swishes=sum(x["shot"]["swish"] for x in records),
        positive_visible=sum(x["positive_visible"] for x in records),
        positive_collider=sum(x["positive_collider"] for x in records),
        minimum_visible_mm=min(x["minimum_visible_mm"] for x in records),
        maximum_visible_mm=max(x["maximum_visible_mm"] for x in records),
        minimum_collider_mm=min(x["minimum_collider_mm"] for x in records),
        maximum_collider_mm=max(x["maximum_collider_mm"] for x in records),
        closest_mm={
            k: min(x["closest_mm"][k] for x in records)
            for k in records[0]["closest_mm"]
        },
        minimum_clearance_mm=min(x["shot"]["clearance_lower_mm"] for x in records),
    )


def run(model, output, *, study="nominal", scan=None, g1=None):
    frozen = file_sha256(model / "frozen.json")
    identity = bundle_identity(model / "deploy")
    if cases.read(model / "frozen.json")["deploy"] != identity or study not in (
        "nominal",
        "development",
        "validation",
    ):
        raise ValueError("Expected a frozen pressure study")
    actor = Deployment(model / "deploy")
    asset = Surfaces(actor.model(), g1)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    source = None if scan is None else file_sha256(scan / "run.json")
    for index, (trial, f, tag, row) in enumerate(scenes(study, model, scan)):
        result, trace = shot(actor, trial, f, reference=row)
        proximal = {}
        samples, closest = asset.measure(
            trace, f, radius=trial["radius"], distances_mm=proximal
        )
        filename = f"shot-{index:03d}.npz"
        np.savez_compressed(output / filename, distal=samples, **proximal)
        records.append(
            dict(
                **tag,
                trial=trial,
                factor=f,
                shot=result,
                release=int(trace.release),
                loaded=len(samples),
                closest_mm=closest,
                positive_visible=int((samples[:, 4] > 0.0).sum()),
                positive_collider=int((samples[:, 5] > 0.0).sum()),
                minimum_visible_mm=float(samples[:, 4].min()),
                maximum_visible_mm=float(samples[:, 4].max()),
                minimum_collider_mm=float(samples[:, 5].min()),
                maximum_collider_mm=float(samples[:, 5].max()),
                data=filename,
                sha256=file_sha256(output / filename),
            )
        )
        print(
            index,
            study,
            f,
            len(samples),
            result["swish"],
            round(float(samples[:, 4].max()), 4),
            flush=True,
        )
    if (
        frozen != file_sha256(model / "frozen.json")
        or identity != bundle_identity(model / "deploy")
        or (scan is not None and source != file_sha256(scan / "run.json"))
    ):
        raise ValueError("Changed experiment")
    report = dict(
        kind="g1-fine-grip-surface",
        simulation_only=True,
        study=study,
        frozen=frozen,
        source=source,
        sides=list(court.SIDES),
        parts=list(court.TIPS),
        distal_columns=["ms", "side", "part", "normal_n", "visible_mm", "collider_mm"],
        eps_n=court.EPS_N,
        records=records,
        summary=summarize(records),
    )
    write_json(output / "run.json", report)
    return report["summary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--study", choices=["nominal", "development", "validation"], default="nominal"
    )
    p.add_argument("--scan", type=Path)
    p.add_argument("--g1", type=Path)
    print(run(**vars(p.parse_args())))
