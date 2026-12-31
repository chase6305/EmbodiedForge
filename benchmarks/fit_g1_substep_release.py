"""Train a right-arm release pulse with a fixed motor clock.

Fit against pre-launch states on refined solver clocks. Derivatives use
the same PD requests and active MuJoCo contacts as the physical rollouts.
Afterward, refresh the crossing labels on the accepted motion, before
fitting the aim correction. The physical parameters never enter the graph.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from g1_contact_loss import NormalEquations, contact_results
from g1_lift_storage import verify_samples, write_trials
from g1_pressure_loss import centered_clearance
from g1_substep_release import (
    MAX_GRADIENT_ERROR,
    MAX_PULSE_RAD,
    WINDOW,
    HandoffRelease,
    Release,
    check_gradient,
    commands,
    native_model,
    pulse_basis,
    summary,
    validate_pulse,
)
from g1_substep_trials import CYCLE, LAUNCH_FORMAT, SHOTS, basis, load, measure

from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.ball_response import SUBSTEP_GATE
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

REFRESH = np.dtype(
    [
        (name, LAUNCH_FORMAT.fields[name][0])
        for name in ("crossing", "apex_m", "horizontal_velocity", "demand", "speed")
    ]
)
SEED = 7271


def activation(data, split, factors):
    """Use only training profiles to compute the sensor and reference."""
    train = data["angles"][:split].reshape(split * SHOTS, -1)
    origin, projection, _ = basis(train, np.repeat(factors[:split], SHOTS), 1)
    score = (data["angles"] - origin) @ projection
    low, high = SUBSTEP_GATE
    amount = np.clip((score - low) / (high - low), 0, 1)
    if amount[factors == 1].any():
        raise ValueError("The proposed arm pulse changes original-clock control")
    return amount**2 * (3 - 2 * amount)


def select(data, factors, count, *, arm_handoff=False):
    """Rank profiles by centred clearance, motor demand and a random anchor.

    The finest integration exposes the highest PD requests. The intermediate
    clock is included to preserve the quality of its original handoff.
    """
    if count < 2 or count > np.count_nonzero(factors == 4):
        raise ValueError("Invalid number of training worlds")
    rng = np.random.default_rng(SEED)
    chosen = []
    # Right wrist yaw can saturate on the finest clock after the joined pickup.
    motors = (22, 27, 23, 28) if arm_handoff else (22, 27, 23)
    for factor, number in ((2, max(1, count // 5)), (4, count)):
        ids = np.flatnonzero(factors == factor)
        group = data[ids]
        gap = centered_clearance(group["apex_m"], group["horizontal_velocity"])[0]
        gap -= group["shift"][..., 0] / 1000
        effort = group["demand"]
        ranking = np.array(
            [
                gap.min(1),
                *(-effort[:, :, j].max(1) for j in motors),
                rng.uniform(size=len(group)),
            ]
        )
        order = dict.fromkeys(np.argsort(ranking, axis=1, kind="stable").T.ravel())
        for index in list(order)[:number]:
            slots = [
                gap[index].argmin(),
                *(effort[index, :, j].argmax() for j in motors),
                rng.integers(SHOTS),
            ]
            chosen.append(
                dict(
                    profile=int(ids[index]),
                    slots=sorted(set(map(int, slots))),
                    factor=factor,
                )
            )
    return chosen


def evaluate(pool, worlds, wave, design, *, linearize):
    total = NormalEquations(design.shape[-1] if linearize else 0)
    values = []

    def run(world):
        return world.evaluate(wave, design, linearize=linearize)

    for loss, stats in contact_results(pool, run, worlds):
        total.loss += loss.loss
        total.gradient += loss.gradient
        total.gram += loss.gram
        values.append(stats)
    metrics = summary(np.vstack(values))
    for order, scale in enumerate((0.022, 0.0105, 0.0071)):
        total.add(
            np.diff(wave, n=order, axis=0),
            scale / np.sqrt(metrics["shots"]),
            np.diff(design, n=order, axis=0),
        )
    if not np.isfinite(total.loss):
        raise ArithmeticError("Invalid release objective")
    return total, dict(loss=total.loss / metrics["shots"], **metrics)


def keeps_handoff(base, report):
    """Keep a support floor while allowing recovery from a weak warm start."""
    for key, floor in (("min_arm_mm", 1.1), ("min_sole_n", 6.0), ("min_push_n", 0.24)):
        if report[key] < min(base[key], floor) - 1e-9:
            return False
    return True


def optimize(
    pool,
    worlds,
    updates,
    *,
    max_pulse_rad=MAX_PULSE_RAD,
    pulse_offset=None,
    arm_handoff=False,
):
    """Keep every accepted residual and the deployed sum within the same bound."""
    if pulse_offset is not None:
        validate_pulse(pulse_offset)
        if np.max(abs(pulse_offset)) > max_pulse_rad:
            raise ValueError("Initial pulse exceeds the release limit")
    design = pulse_basis()
    params = np.zeros(design.shape[-1])
    wave = design @ params
    history = []
    snapshots = []
    for i in range(updates):
        old, base = evaluate(pool, worlds, wave, design, linearize=True)
        if i == 0:
            history.append(dict(update=0, **base))
            snapshots.append(wave)
            print(history[-1], flush=True)
        # The joined arm fit has very flat directions near initial contact.
        # Dampen the first steps without changing the measured score.
        ridge = 1e-4
        if arm_handoff:
            ridge += base["shots"] * max(2.1e6, 1.4e7 * 0.76**i)
        direction = -np.linalg.solve(
            old.gram + np.eye(len(params)) * ridge, old.gradient
        )
        for fraction in (1.0, 0.6, 0.3, 0.15, 0.075, 0.035, 0.018, 0.009):
            trial = params + fraction * direction
            pulse = design @ trial
            if np.max(abs(pulse)) > max_pulse_rad or (
                pulse_offset is not None
                and np.max(abs(pulse_offset + pulse)) > max_pulse_rad
            ):
                continue
            try:
                new, report = evaluate(pool, worlds, pulse, design, linearize=False)
            except UnsupportedContact:
                continue
            if arm_handoff and not keeps_handoff(base, report):
                continue
            if new.loss < old.loss:
                params, wave = trial, pulse
                snapshots.append(wave)
                history.append(dict(update=i + 1, fraction=fraction, **report))
                print(history[-1], flush=True)
                break
        else:
            break
    before, after = history[0], history[-1]
    if (
        len(history) < 2
        or after["saturated"] > before["saturated"]
        or after["max_demand"] >= 1
        or after["min_push_n"] <= 0.1
        or (arm_handoff and (after["min_arm_mm"] < 1.1 or after["min_sole_n"] < 6.0))
        or after["mean_centered_clearance_mm"] <= before["mean_centered_clearance_mm"]
    ):
        raise ValueError(
            "Release did not preserve propulsion and improve torque or entry margin"
        )
    return history, np.stack(snapshots)


def audit(worlds, snapshots, *, design=None):
    """One directional check for each clock at both endpoints."""
    rng = np.random.default_rng(11519)
    if design is None:
        design = pulse_basis()
    checks = []
    for factor in (2, 4):
        world = next(w for w in worlds if w.factor == factor)
        for i in (0, len(snapshots) - 1):
            direction = design @ rng.normal(size=design.shape[-1])
            checks.append(
                dict(
                    factor=factor,
                    update=i,
                    **check_gradient(world, snapshots[i], direction),
                )
            )
    return checks


def relabel(pool, source, teacher, data, amplitudes, factors, pulse):
    def update(i):
        rows = data[i]
        refreshed = np.empty(SHOTS, dtype=REFRESH)
        if factors[i] == 1:
            for name in REFRESH.names:
                refreshed[name] = rows[name]
        else:
            # Match ONNX output precision. The final deployed actor is
            # independently simulated again after learning the new aim.
            model = native_model(source, rows, int(factors[i]))
            cmd = commands(teacher, rows) + amplitudes[i, :, None, None] * pulse
            out = measure(
                model,
                rows["state"],
                cmd.astype(np.float32),
                int(factors[i]),
                rows.copy(),
            )
            for name in REFRESH.names:
                refreshed[name] = out[name]
        if not np.isfinite(refreshed.view(np.float64)).all():
            raise ArithmeticError(f"Invalid updated release at {i}")
        return refreshed

    for i in range(0, len(data), 64):
        end = min(i + 64, len(data))
        for batch in pool.map(update, range(i, end)):
            yield batch[None]
        if end % 512 == 0 or end == len(data):
            print("Recalibrated launches", end, len(data), flush=True)


def attach(actor, pulse):
    validate_pulse(pulse)
    response = actor.ball_response
    response.enable_substep_pulse(WINDOW)
    with torch.no_grad():
        response.substep_wave.copy_(torch.from_numpy(pulse[:, 22:].copy()))


def load_release(folder, teacher, profiles):
    """Require the measured labels and optimized pulse to have the same source."""
    report = json.loads((folder / "run.json").read_bytes())
    if (
        report.get("kind") != "g1-substep-release"
        or report.get("teacher") != teacher
        or profiles.dtype != LAUNCH_FORMAT
    ):
        raise ValueError("Substep release belongs to a different dataset")
    for stem in ("waves", "labels"):
        verify_samples(folder / f"{stem}.npy", report[f"{stem}_sha256"])
    waves = np.load(folder / "waves.npy", allow_pickle=False)
    new = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
    if (
        waves.shape != (len(report["history"]), WINDOW, 29)
        or len(waves) < 2
        or np.any(waves[0])
        or not np.isfinite(waves).all()
        or np.abs(waves).max() > MAX_PULSE_RAD
        or new.shape != profiles.shape
        or new.dtype != REFRESH
    ):
        raise ValueError("Incompatible substep release shapes or pulse")
    for wave in waves:
        validate_pulse(wave)
    checks = report["gradient"]
    expected = [(k, i) for k in (2, 4) for i in (0, len(waves) - 1)]
    if [(r["factor"], r["update"]) for r in checks] != expected or any(
        not 0 <= r["relative_error"] <= MAX_GRADIENT_ERROR for r in checks
    ):
        raise ValueError("Missing or invalid substep release gradient checks")
    for start in range(0, len(new), 64):
        if not np.isfinite(new[start : start + 64].view(np.float64)).all():
            raise ValueError("Nonfinite updated release")
    original = np.resize(CYCLE, len(profiles)) == 1
    for key in REFRESH.names:
        if not np.array_equal(new[key][original], profiles[key][original]):
            raise ValueError("Updated labels do not preserve the original solver")
    return new.reshape(-1), waves[-1], report


def diagnostics(data, refreshed, factors, split):
    def metrics(rows):
        gap = centered_clearance(rows["apex_m"], rows["horizontal_velocity"])[0]
        gap = 1000 * gap - rows["shift"][..., 0]
        demand = rows["demand"].max(axis=-1)
        return dict(
            shots=gap.size,
            saturated=int((demand >= 1 - 1e-9).sum()),
            peak_demand=float(demand.max()),
            peak_speed=float(rows["speed"].max()),
            mean_margin_mm=float(gap.mean()),
            min_margin_mm=float(gap.min()),
            below_10mm=int((gap < 10).sum()),
        )

    results = {}
    for key, selected in (
        ("training", np.arange(len(data)) < split),
        ("validation", np.arange(len(data)) >= split),
    ):
        groups = {}
        for factor in (1, 2, 4):
            mask = selected & (factors == factor)
            rows = data[mask]
            before = metrics(rows)
            for name in REFRESH.names:
                rows[name] = refreshed[name][mask]
            groups[factor] = dict(before=before, after=metrics(rows))
        results[key] = groups
    return results


def fit(initial, trials, output, workers=1, profiles=44, updates=7, arm_handoff=False):
    if min(workers, updates) < 1:
        raise ValueError("Use positive workers and updates")
    torch.set_num_threads(1)
    source = initial / "deploy/court.xml"
    teacher = Deployment(source.parent)
    model = teacher.model()
    actor = read_policy(model, initial / "train").eval().requires_grad_(False)
    if (
        teacher.manifest["checkpoint_sha256"] != actor.source_sha256
        or actor.ball_response is None
        or actor.ball_response.nominal is None
        or actor.ball_response.substep_head is not None
    ):
        raise ValueError("Use the initial specialized deployment and its checkpoint")
    if arm_handoff and actor.handoff_wave is None:
        raise ValueError("Expected an arm handoff checkpoint for this release fit")
    data, info = load(teacher, trials)
    if data.dtype != LAUNCH_FORMAT:
        raise ValueError("Collect profiles with --record-launch")
    split = info["training_profiles"]
    factors = np.resize(CYCLE, len(data))
    gate = activation(data, split, factors)
    chosen = select(data[:split], factors[:split], profiles, arm_handoff=arm_handoff)
    release_type = HandoffRelease if arm_handoff else Release
    programs = ContactPrograms()
    worlds = []
    for case in chosen:
        i, j = case["profile"], case["slots"]
        worlds.append(
            release_type(
                source, teacher, data[i, j], gate[i, j], case["factor"], programs
            )
        )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        history, snapshots = optimize(pool, worlds, updates, arm_handoff=arm_handoff)
    checks = audit(worlds, snapshots)
    actor.ball_response.enable_substep_correction()
    attach(actor, snapshots[-1])
    bounds = actor.command_margin(model)
    if bounds["min_margin_rad"] <= 0:
        raise ArithmeticError("Refined pulse leaves the command envelope")
    output.mkdir(exist_ok=False, parents=True)
    weights = output / "waves.npy"
    np.save(weights, snapshots, allow_pickle=False)
    wave_hash = file_sha256(weights)
    verify_samples(weights, wave_hash)
    if not np.array_equal(np.load(weights, allow_pickle=False), snapshots):
        raise ValueError("Mismatched release snapshots")
    path = output / "labels.npy"
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batches = relabel(pool, source, teacher, data, gate, factors, snapshots[-1])
        digest = write_trials(path, REFRESH, data.shape, batches)
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    stats = diagnostics(data, values, factors, split)
    verify_samples(trials / "launches.npy", info["data_sha256"])
    print("Held-out launches before fitting aim", stats["validation"], flush=True)
    write_json(
        output / "run.json",
        dict(
            kind="g1-substep-release",
            teacher=info,
            seed=SEED,
            selected=chosen,
            arm_handoff=arm_handoff,
            updates=updates,
            history=history,
            gradient=checks,
            command_bounds=bounds,
            labels_sha256=digest,
            waves_sha256=wave_hash,
            groups=stats,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "trials", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--profiles",
        type=int,
        default=44,
        help="Number of finest-clock training profiles",
    )
    parser.add_argument("--updates", type=int, default=7)
    parser.add_argument(
        "--arm-handoff",
        action="store_true",
        help="Protect the torso, feet and both pushing fingers after joint pickup training",
    )
    fit(**vars(parser.parse_args()))
