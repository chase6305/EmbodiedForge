"""Fit a prequeued G1 wrist and finger transfer through contact dynamics.

Use the teacher's initial launch as a reference. A late refit can also
request a new release after reading the actual encoder trajectory.
Train new nominal and varied-ball readouts on fresh rollouts afterwards.
The exported lift uses the existing two-window and eight-window graphs.
"""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

import g1_rise_cases as cases
import g1_rise_loss as cost
import mujoco as mj
import numpy as np
from g1_contact_check import native_derivative
from g1_contact_loss import NormalEquations, contact_results
from g1_lift_readout import support_signals
from g1_lift_storage import verify_samples, write_array
from g1_rise import WINDOW, load_update
from g1_rise_design import (
    GAINS,
    LIMIT,
    MODES,
    PRE,
    START,
    STEPS,
    design,
    expand,
    tail_design,
)
from g1_rise_exchange import CONTINUATION
from g1_substep_release import WINDOW as RELEASE

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adjoint import LaunchAdjoint, UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms, ContactTangent
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import rise_signals
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# Measured wrist contacts in the training partition. Keep their original
# 28-shot noise batches, including the larger lateral approach errors.
REGRESSIONS = (
    (342, 14),
    (2798, 16),
    (5517, 25),
    (3291, 19),
    (1458, 15),
    (5258, 16),
    (4502, 15),
    (2223, 27),
    (1962, 20),
)
SEED = 495214
PENALTY = 0.32e6
DAMPING = 0.30e6


def select(count, training, slots=4):
    """Keep test rows inaccessible, even for small calibration runs."""
    if not 2 <= count <= 2 * min(len(cases.CORNERS), training) or not 1 <= slots <= 28:
        raise ValueError("Choose a supported training profile and slot count")
    rng = np.random.default_rng(SEED)
    profiles = np.random.default_rng(22995).permutation(len(cases.CORNERS))
    for k in range(count // 2):
        yield dict(
            kind="corner",
            profile=int(profiles[(13 * k + 7) % len(profiles)]),
            radius_mm=(-1.5, 0.0, 1.5)[(k + 1) % 3],
            slots=rng.choice(32, slots, replace=False).tolist(),
        )
    priority = {i: j for i, j in REGRESSIONS if i < training}
    order = dict.fromkeys([*priority, *rng.permutation(training).tolist()])
    for k, i in enumerate(list(order)[: count - count // 2]):
        indices = rng.permutation(28).tolist()
        if i in priority:
            indices.remove(priority[i])
            indices.insert(0, priority[i])
        yield dict(
            kind="paired",
            profile=i,
            nominal=i not in priority and k % 4 == 3,
            slots=indices[:slots],
        )


def mixed_cases(directory, warm_start, earlier):
    """Select pressure and effort extremes in a full 1 ms development audit."""
    audit = json.loads((directory / "run.json").read_bytes())
    path = directory / "metrics.npy"
    verify_samples(path, audit["metrics_sha256"])
    records = np.load(path, allow_pickle=False)
    ids = audit["groups"]
    corners = {(i, r) for i in range(len(cases.CORNERS)) for r in cases.RADII}
    if (
        audit.get("kind") != "g1-rise-audit"
        or audit.get("development") is not True
        or audit.get("population") != "corners"
        or audit.get("factor") != 2
        or audit.get("update_sha256") != file_sha256(warm_start / "run.json")
        or any(
            audit.get(k) != earlier[k]
            for k in ("court_sha256", "teacher_policy_sha256", "pairs_sha256", "mujoco")
        )
        or audit["labels"] != ["previous", "current"]
        or len(ids) != len(corners)
        or set(map(tuple, ids)) != corners
        or records.shape != (len(ids), 2, 32)
        or audit["shots"] != 32 * len(ids)
    ):
        raise ValueError("Need a full, matching 1 ms development audit")
    data = records[:, 1]

    def worst(values, n):
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite development extreme")
        return [
            tuple(map(int, item))
            for item in np.stack(
                np.unravel_index(
                    values.argsort(axis=None, kind="stable")[:n], values.shape
                ),
                axis=-1,
            )
        ]

    force = worst(data["best_150ms_floor_n"], 24)
    effort = worst(-data["peak_demand"], 36)
    shells = worst(data["min_guard_mm"], 6)
    pressure = worst(-data["peak_digit_n"], 6)
    for factor, items in (
        (2, force + effort + shells + pressure),
        (4, force[:14] + effort[:16] + shells[:5]),
        (1, force[:9] + effort[:5]),
    ):
        groups = defaultdict(list)
        for i, j in items:
            if j not in groups[i]:
                groups[i].append(j)
        for i, slots in groups.items():
            profile, radius = ids[i]
            yield dict(
                kind="corner",
                profile=profile,
                radius_mm=radius,
                slots=slots,
                substeps=factor,
            )
    rng = np.random.default_rng(37750)
    previous = earlier["cases"]
    count = 0
    for i in rng.permutation(len(previous)):
        case = previous[i]
        if case["kind"] == "paired":
            yield dict(case, substeps=1)
            count += 1
            if count == 52:
                break


class World:
    def __init__(
        self,
        source,
        teacher,
        rows,
        weights,
        case,
        programs,
        *,
        factor=1,
        share=False,
        mixed=False,
        tail=False,
        exchange=False,
        rolling=False,
        full_modes=False,
        share_load=False,
        steady_transfer=False,
        refresh_release=False,
        release_guide=None,
        guard_release=False,
        friction_margin=False,
        match_surface_speed=False,
        balance_transfer=False,
    ):
        if full_modes and not tail:
            raise ValueError("Use the expanded support modes only for a tail fit")
        modes = list(MODES if full_modes else MODES[:GAINS])
        if rolling and not exchange:
            raise ValueError("Rolling contact requires the exchange horizon")
        self.rolling = rolling
        if share_load and not rolling:
            raise ValueError("Late load sharing requires the rolling contact fit")
        if steady_transfer and not share_load:
            raise ValueError("A steady transfer requires late load sharing")
        if guard_release and release_guide is None:
            raise ValueError("A guarded release requires a guide checkpoint")
        self.guard_release = guard_release
        if release_guide is not None and not refresh_release:
            raise ValueError("Release guidance requires the refreshed policy")
        if refresh_release and not steady_transfer:
            raise ValueError("A refreshed release requires steady transfer")
        if friction_margin and not steady_transfer:
            raise ValueError("Friction margin requires steady transfer")
        if match_surface_speed and not friction_margin:
            raise ValueError("Surface-speed matching requires measured pad loads")
        if balance_transfer and not match_surface_speed:
            raise ValueError("Transfer balance requires matched pad velocities")
        self.balance_transfer = balance_transfer
        self.match_surface_speed = match_surface_speed
        self.friction_margin = friction_margin
        self.release_inputs = None
        self.encoder_width = grip.WIDTH if refresh_release else 0
        self.steady_transfer = steady_transfer
        self.share_load = share_load
        if exchange and not tail:
            raise ValueError("Finger transfer requires a measured prepared pickup")
        self.release = CONTINUATION if exchange else RELEASE
        trial = cases.training_trial(rows, case)
        self.tail = tail
        self.matrix = tail_design(share_load=share_load) if tail else design()
        slots = case["slots"]
        if tail:
            model, commands, path, history = cases.tail_inputs(
                source, trial, slots, weights, factor=factor
            )
        else:
            model, init, base, history = cases.setup(source, trial, weights, factor)
            commands, path, _, measured = cases.run(
                model, init, base, trial, history, weights, factor
            )
            np.testing.assert_array_equal(measured, history)
        if refresh_release:
            from g1_rise_handoff import readouts

            self.release_inputs = readouts(
                teacher, trial, slots, path, history, factor, guide=release_guide
            )
        features = support_signals(history[:, : WINDOW.width], weights)
        self.share = share
        self.mixed = mixed
        self.factor = factor
        self.sim = LaunchAdjoint(model)
        self.tangent = ContactTangent(
            self.sim,
            sliding=True,
            compact=True,
            programs=programs,
            friction=friction_margin,
        )
        self.shots = []
        for n, j in enumerate(slots):
            row = n if tail else j
            start = START + int(trial.delay[j])
            x = path[row, start * factor - 1, 1:].copy()
            shoot = teacher(np.r_[trial.targets[j], history[row]])
            ctrl = np.concatenate(
                (commands[row, start : start + STEPS], shoot[: self.release])
            )
            trace = self.sim.forward(x, ctrl.repeat(factor, axis=0))
            contact = self.tangent.measure(trace)
            previous = cost.reference(
                ctrl, trace.states, contact, trial.shift, factor, exchange=exchange
            )
            self.shots.append((x, features[row, modes], previous))

    def run(self, z, *, linearize, contacts=None, proposal=False):
        # The encoder features do not depend on z. Differentiate only
        # the much smaller per-shot control basis and lift J.T J below.
        factor = self.factor
        matrix = self.matrix
        width = matrix.shape[-1] if linearize else 0
        du = np.pad(matrix[..., :width], ((0, self.release), (0, 0), (0, 0)))
        if factor > 1:
            du = du.repeat(factor, axis=0)
        results = []
        for x, features, previous in self.shots:
            ctrl = previous.control.copy()
            ctrl[:STEPS] += matrix @ (features @ z)
            trace = self.sim.forward(x, ctrl.repeat(factor, axis=0))
            if contacts is not None and self.release_inputs is None:
                contacts.append(trace.contacts.copy())
            contact = self.tangent.measure(trace)
            if linearize:
                dx, dc = self.tangent.push(trace, du)
            else:
                dx = np.empty((*trace.states.shape, 0))
                dc = type(contact)(
                    *(np.empty((*a.shape, 0)) for a in vars(contact).values())
                )
            loss, report = cost.score(
                self.sim.model,
                previous,
                trace,
                contact,
                dx,
                dc,
                du,
                factor,
                share=self.share,
                mixed=self.mixed,
                tail=self.tail,
                rolling=self.rolling,
                share_load=self.share_load,
                steady_transfer=self.steady_transfer,
                friction_margin=self.friction_margin,
                match_surface_speed=self.match_surface_speed,
                balance_transfer=self.balance_transfer,
            )
            if self.release_inputs is not None:
                from g1_rise_handoff import extend

                extend(
                    self.sim,
                    self.tangent,
                    self.release_inputs[len(results)],
                    trace,
                    dx,
                    factor,
                    loss,
                    report,
                    contacts,
                    proposal=proposal,
                    guard_release=self.guard_release,
                )
            force = contact.region_n[PRE * factor : STEPS * factor]
            loaded = rise_signals(force, substeps=factor)
            for key in (
                "right_single_ms",
                "right_ring_only_ms",
                "left_single_ms",
                "both_single_ms",
            ):
                report[key] = float(loaded[key])
            results.append((loss, features, report))
        return results


def check(world, z):
    """Compare the analytic objective slope to MuJoCo with contact checks."""
    paths = []
    rows = world.run(z, linearize=True, contacts=paths)
    direction = np.random.default_rng(3105).normal(size=z.shape)
    direction /= np.linalg.norm(direction)
    analytic = 2 * sum((h @ direction) @ loss.gradient for loss, h, _ in rows)

    def at(delta):
        contacts = []
        result = world.run(z + delta * direction, linearize=False, contacts=contacts)
        return sum(r.loss for r, _, _ in result), np.stack(contacts)

    info = native_derivative(at, np.stack(paths), encoder_width=world.encoder_width)
    error = abs(info["native"] - analytic) / max(1, abs(analytic), abs(info["native"]))
    if not np.isfinite(error) or error > 5e-4:
        raise ArithmeticError(f"Rise contact gradient mismatch {error:.6g}")
    return dict(**info, analytic=float(analytic), relative_error=float(error))


def evaluate(pool, worlds, z, *, linearize, penalty_rate=None, proposal=False):
    # Only the late fit proposes a step across encoder bins. The early
    # support replay and the native checks have no smooth release actor.
    options = {"proposal": True} if linearize and proposal else {}
    result = NormalEquations(z.size if linearize else 0)
    shots = []
    for group in contact_results(
        pool, lambda w: w.run(z, linearize=linearize, **options), worlds
    ):
        for part, h, row in group:
            result.loss += part.loss
            if linearize:
                result.gradient += np.outer(h, part.gradient).ravel()
                result.gram += np.kron(np.outer(h, h), part.gram)
            shots.append(row)
    penalty = (PENALTY if penalty_rate is None else penalty_rate) * len(shots)
    result.loss += penalty * (z * z).sum()
    if linearize:
        result.gradient += penalty * z.ravel()
        result.gram.flat[:: z.size + 1] += penalty
    stats = dict(shots=len(shots), objective=float(result.loss / len(shots)))
    # Only the additional fixed-clock pickup cases carry these scores.
    # Do not mix independently selected spans into the fixed denominator.
    clocks = [s.pop("clock_metrics") for s in shots if "clock_metrics" in s]
    if clocks:
        stats.update(
            clock_shots=len(clocks),
            min_clock_margin_n=min(r["min_clock_margin_n"] for r in clocks),
            min_clock_n=min(r["min_clock_n"] for r in clocks),
            max_clock_missing_ms=max(r["max_clock_missing_ms"] for r in clocks),
            clock_interrupted=sum(r["clock_interrupted"] for r in clocks),
        )
    for key in shots[0]:
        values = [r[key] for r in shots]
        if key.startswith("min_"):
            stats[key] = min(values)
        elif key.endswith("_ms") or key == "weighted_speed_mm_s":
            stats["mean_" + key] = float(np.mean(values))
        else:
            stats[key] = max(values)
    if not np.isfinite(list(stats.values())).all():
        raise ArithmeticError("Nonfinite rise fit")
    return result, stats


def optimize(worlds, z, pool, updates, *, damping=None, penalty_rate=None):
    initial, history, nodes = None, [], [z]
    for step in range(1, updates + 1):
        old, baseline = evaluate(
            pool, worlds, z, linearize=True, penalty_rate=penalty_rate
        )
        if initial is None:
            initial = baseline
            print("Start", baseline, flush=True)
        old.gram.flat[:: z.size + 1] += (DAMPING if damping is None else damping) * len(
            worlds
        )
        direction = -np.linalg.solve(old.gram, old.gradient).reshape(z.shape)
        for alpha in (
            1.0,
            0.68,
            0.45,
            0.31,
            0.19,
            0.13,
            0.08,
            0.05,
            0.03,
            0.02,
            0.01,
            0.005,
        ):
            trial = z + direction * alpha
            if np.max(np.abs(trial)) > LIMIT:
                continue
            try:
                new, stats = evaluate(
                    pool, worlds, trial, linearize=False, penalty_rate=penalty_rate
                )
            except UnsupportedContact:
                continue
            if new.loss < old.loss and stats["launch_change_mm"] < max(
                34, baseline["launch_change_mm"] * 1.08
            ):
                history.append(dict(update=step, alpha=alpha, **stats))
                print(history[-1], flush=True)
                nodes.append(trial)
                z = trial
                break
        else:
            break
    if not history:
        raise ArithmeticError("No improving wrist update at this initialization")
    return initial, history, np.stack(nodes)


def fit(
    initial,
    trials,
    output,
    *,
    workers=1,
    profiles=64,
    slots=4,
    updates=19,
    warm_start=None,
    share=False,
    factor=1,
    mixed_audit=None,
):
    if workers < 1 or updates < 1:
        raise ValueError("Expected a positive number of workers and updates")
    source = initial / "deploy/court.xml"
    rows, weights, meta = cases.training(source, trials)
    manifest = cases.teacher_info(initial, meta)
    teacher = Deployment(source.parent)
    z = np.zeros((GAINS, design().shape[-1]))
    lineage = {}
    if warm_start is not None:
        _, earlier = load_update(warm_start, source, meta["lift_sha256"])
        if (
            earlier.get("pairs_sha256") != meta["pairs_sha256"]
            or earlier["teacher_policy_sha256"] != manifest["policy_sha256"]
        ):
            raise ValueError("Different teacher or training data at warm start")
        saved = np.load(warm_start / "nodes.npy", allow_pickle=False)[-1]
        if saved.shape != z.shape or np.max(np.abs(saved)) > LIMIT:
            raise ValueError("Incompatible rise warm start")
        z = saved.copy()
        lineage["warm_start_sha256"] = file_sha256(warm_start / "run.json")
    mixed = mixed_audit is not None
    if mixed:
        if warm_start is None or factor != 1:
            raise ValueError(
                "Use a matching warm start and omit --factor for multi-clock fitting"
            )
        selected = list(mixed_cases(mixed_audit, warm_start, earlier))
        lineage["mixed_audit_sha256"] = file_sha256(mixed_audit / "run.json")
        share = True
    else:
        selected = list(select(profiles, len(rows), slots))
    programs = ContactPrograms()
    worlds = [
        World(
            source,
            teacher,
            rows,
            weights,
            item,
            programs,
            factor=item["substeps"] if mixed else factor,
            share=share,
            mixed=mixed,
        )
        for item in selected
    ]
    print(
        "Rise training",
        len(worlds),
        "profiles",
        sum(len(w.shots) for w in worlds),
        "shots",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        options = dict(penalty_rate=0.31e6, damping=1.43e6) if mixed else {}
        baseline, history, nodes = optimize(worlds, z, pool, updates, **options)
    if mixed:
        checks = [
            dict(factor=s, **check(next(w for w in worlds if w.factor == s), nodes[-1]))
            for s in (1, 2, 4)
        ]
    else:
        checks = [check(w, nodes[-1]) for w in (worlds[0], worlds[-1])]
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    if cases.teacher_info(initial, meta) != manifest:
        raise ValueError("Teacher changed during the contact fit")
    output.mkdir(parents=True, exist_ok=False)
    path = output / "lift.npz"
    copyfile(trials / "lift.npz", output / "previous.npz")
    np.savez(path, **expand(weights, nodes[-1]))
    nodes_hash = write_array(output / "nodes.npy", nodes)
    write_json(
        output / "run.json",
        dict(
            kind="g1-rise-experiment",
            deployment=False,
            mujoco=mj.__version__,
            timing=grip.lift_contract(),
            support_timing=WINDOW.contract(),
            teacher_policy_sha256=manifest["policy_sha256"],
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            before_sha256=meta["lift_sha256"],
            lift_sha256=file_sha256(path),
            nodes_sha256=nodes_hash,
            seed=SEED,
            profiles=len(worlds),
            shots=baseline["shots"],
            cases=selected,
            **({} if mixed else {"substeps": factor}),
            share=share,
            baseline=baseline,
            history=history,
            checks=checks,
            gradient_relative_error=max(x["relative_error"] for x in checks),
            **lineage,
        ),
    )
    load_update(output, source, meta["lift_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "trials", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--profiles", type=int, default=64)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--updates", type=int, default=19)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--factor", type=int, default=1, choices=(1, 2, 4))
    p.add_argument("--warm-start", type=Path)
    p.add_argument(
        "--mixed-audit",
        type=Path,
        help="Mine the warm start’s 1 ms corner audit and fit on all three integration clocks",
    )
    p.add_argument(
        "--share",
        action="store_true",
        help="Increase pressure on the second load-bearing finger during the handoff",
    )
    fit(**vars(p.parse_args()))
