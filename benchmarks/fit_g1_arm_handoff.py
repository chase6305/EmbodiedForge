"""Fit a G1 arm handoff through the deployed, quantized release policy.

Every proposed step is rolled out again with the actual encoder codes,
queue delays and ONNX teacher. Only the search directions use the
continuous launch model. An independent native check keeps all contact
pairs and all encoder codes unchanged on both sides of every perturbation.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import g1_arm_balance as balance
import g1_arm_handoff as arm
import g1_arm_handoff_loss as objective
import g1_distal_entry as entry
import mujoco as mj
import numpy as np
import torch
from fit_g1_distal_policy import TRAIN, save
from g1_contact_check import native_derivative
from g1_contact_loss import NormalEquations, contact_results
from g1_lift_storage import verify_samples, write_array
from g1_release_guide import LaunchGuide
from g1_substep_release import MAX_GRADIENT_ERROR, WINDOW
from scipy.linalg import solve

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive import HANDOFF_LIMIT_RAD
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import RUBBER_CAPSULES_SHA256

KIND = "g1-arm-handoff"
RIDGE = 3.2e6
STAGES = (
    ("close", objective.CLOSE, 6),
    ("share", objective.SHARE, 12),
    ("reserve", objective.RESERVE, 6),
    ("bridge", objective.BRIDGE, 6),
)
ALPHAS = (1.0, 0.60, 0.36, 0.20, 0.10, 0.05, 0.025, 0.012, 0.006, 0.003)
CHECKS = (("center", 0, 0), ("regular", 33, 4), ("stress", 751, 23))


def parent(initial, *, rebalance=False):
    teacher = Deployment(initial / "deploy")
    model = teacher.model()
    path = initial / "train"
    record = json.loads((path / "run.json").read_bytes())
    entry.verify(path, record, TRAIN)
    actor = read_policy(model, path).eval().requires_grad_(False)
    if (
        "stress_training" not in record
        or record["court_sha256"] != RUBBER_CAPSULES_SHA256
        or record["checkpoint_sha256"] != teacher.manifest["checkpoint_sha256"]
        or actor.source_sha256 != record["checkpoint_sha256"]
        or (actor.handoff_wave is not None) != rebalance
        or actor.entry_wave is None
        or actor.support_window != grip.PREPARED_SUPPORT
        or not actor.calibrated_rubber
    ):
        raise ValueError(
            "Expected a calibrated rubber policy with the requested handoff stage"
        )
    return teacher, model, actor


@dataclass(frozen=True)
class Batch:
    world: arm.World
    keys: tuple
    parents: tuple


def prepare(initial, teacher, basis, guide, *, cases=None):
    programs = ContactPrograms()
    zero = basis @ np.zeros(basis.shape[-1])
    source = initial / "deploy/court.xml"
    result = []
    for kind, index, slots in arm.CASES if cases is None else cases:
        trial = arm.training_reset(kind, index)
        world = arm.World(source, teacher, trial, slots, programs, guide)
        before = tuple(
            objective.measure(world, case, world.motion(case, zero, basis[:, :, :0]))
            for case in world.cases
        )
        keys = tuple((kind, index, slot) for slot in slots)
        result.append(Batch(world, keys, before))
    return result


def _regularize(cost, basis, wave, params, stage):
    cost.loss += RIDGE * (params @ params)
    n = cost.gradient.size
    if stage.reserve:
        for level, width in (
            (0.098, 0.000094),
            (0.1025, 0.000012),
            (0.1044, 0.0000021),
        ):
            above = np.abs(wave) > level
            if above.any():
                values = wave[above]
                cost.add(
                    abs(values) - level,
                    width,
                    basis[above, :n] * np.sign(values)[:, None],
                )
    if n:
        cost.gradient += RIDGE * params
        cost.gram.flat[:: n + 1] += RIDGE


def evaluate(pool, batches, basis, params, stage, *, linearize):
    wave = basis @ params
    arm.validate(wave)
    scores = balance if isinstance(stage, balance.Stage) else objective
    tangent = basis if linearize else basis[:, :, :0]

    def run(batch):
        result = []
        world = batch.world
        for case, old in zip(world.cases, batch.parents, strict=True):
            trace = world.motion(case, wave, tangent, proposal=linearize)
            x = objective.measure(world, case, trace)
            cost = scores.residuals(x, old, stage)
            result.append((cost, scores.metrics(x, old)))
        return result

    total = NormalEquations(tangent.shape[-1])
    rows = []
    for group in contact_results(pool, run, batches):
        for value, row in group:
            total.loss += value.loss
            total.gradient += value.gradient
            total.gram += value.gram
            rows.append(row)
    total.loss /= len(rows)
    total.gradient /= len(rows)
    total.gram /= len(rows)
    _regularize(total, basis, wave, params, stage)
    summary = objective.aggregate(rows)
    if not np.isfinite([total.loss, *summary.values()]).all():
        raise ArithmeticError("Invalid native arm rollout")
    return total, summary


def feasible(stats):
    return (
        stats["min_hand_n"] > 1.5
        and stats["max_demand"] < 1.0
        and stats["max_speed"] < 1.0
        and stats["min_sole_n"] > 0.0
        and stats["min_guard_mm"] > 0.0
        and stats["min_push_n"] > 0.1
        and stats["min_clearance_mm"] > 0.0
        and stats["min_arm_mm"] > 0.0
        and stats["max_digit_n"] < 36.0
        and stats["max_shift_mm"] < 33.0
    )


def check(batches, basis, params, stage, *, update):
    """Finite differences on three native worlds. The guide is disabled."""
    rows = {
        key: (b.world, c, p)
        for b in batches
        for key, c, p in zip(b.keys, b.world.cases, b.parents, strict=True)
    }
    return [
        _check_case(*rows[key], key, i, basis, params, stage, update)
        for i, key in enumerate(CHECKS)
    ]


def _check_case(world, case, old, key, i, basis, params, stage, update):
    scores = balance if isinstance(stage, balance.Stage) else objective
    seed = (34673 if update else 5543) + i
    direction = np.random.default_rng(seed).standard_normal(len(params))
    direction /= np.linalg.norm(direction)

    def loss(z, jac):
        path = world.motion(case, basis @ z, jac)
        sample = objective.measure(world, case, path)
        return scores.residuals(sample, old, stage), path.signature

    current, mask = loss(params, basis)

    def native(t):
        cost, signature = loss(params + t * direction, basis[:, :, :0])
        return cost.loss, signature

    exact = native_derivative(native, mask, encoder_width=grip.WIDTH)
    pred = float(2 * current.gradient @ direction)
    actual = exact["native"]
    rel = abs(actual - pred) / max(1.0, abs(actual), abs(pred))
    if not np.isfinite(rel) or rel > MAX_GRADIENT_ERROR:
        raise ArithmeticError(f"Native handoff derivative mismatch {rel:.5g}")
    return dict(
        case=key,
        update=update,
        seed=seed,
        analytic=pred,
        relative_error=rel,
        **exact,
    )


def advance(pool, batches, basis, params, stage, *, prior=None, damping=None):
    current, stats = evaluate(pool, batches, basis, params, stage, linearize=True)
    if prior is None:
        delta = solve(current.gram, -current.gradient, assume_a="pos")
        if not np.isfinite(delta).all():
            raise ArithmeticError("Non-finite handoff search direction")
        choices = ((params + alpha * delta, alpha, None) for alpha in ALPHAS)
    else:
        choices = balance.proposals(current, params, basis, prior, stage, damping)
    for choice, alpha, regularizer in choices:
        if (
            np.max(np.abs(choice)) > 0.16
            or abs(basis @ choice).max() > HANDOFF_LIMIT_RAD
        ):
            continue
        try:
            value, result = evaluate(
                pool, batches, basis, choice, stage, linearize=False
            )
        except UnsupportedContact:
            continue
        if prior is None:
            accepted = feasible(result) and value.loss < (1.0 - 1e-6) * current.loss
            extra = {}
        else:
            accepted = (
                balance.keeps_limits(result, stats)
                and value.loss < (1.0 - 1e-7) * current.loss
            )
            extra = {"damping": regularizer}
        if accepted:
            return (
                choice,
                dict(loss=current.loss, **stats),
                dict(loss=value.loss, scale=alpha, **result, **extra),
            )
    raise ArithmeticError("No feasible decrease in the handoff loss")


def optimize(pool, batches, basis, *, prior=None):
    params = np.zeros(basis.shape[-1])
    series = [params]
    stages = []
    checks = []
    schedule = STAGES if prior is None else balance.STAGES
    for label, stage, steps in schedule:
        damping = None if prior is None else stage.damping
        history = []
        start = len(series) - 1
        checks.extend(check(batches, basis, params, stage, update=start))
        for i in range(steps):
            params, initial, after = advance(
                pool, batches, basis, params, stage, prior=prior, damping=damping
            )
            if prior is not None:
                damping = balance.next_damping(after)
            if not history:
                history.append(initial)
            else:
                np.testing.assert_allclose(
                    initial["loss"], history[-1]["loss"], rtol=1e-13
                )
            series.append(params)
            history.append(after)
            print(label, i + 1, after, flush=True)
        checks.extend(check(batches, basis, params, stage, update=start + steps))
        stages.append(
            dict(name=label, settings=asdict(stage), start=start, history=history)
        )
    return np.stack(series), stages, checks


def previous_release(report):
    if "prior_release_rad" not in report:
        return None
    prior = np.asarray(report["prior_release_rad"], dtype=np.float64)
    if (
        prior.shape != (arm.HANDOFF_STEPS, 14)
        or not np.isfinite(prior).all()
        or np.max(abs(prior)) > balance.BOUND
    ):
        raise ValueError("Invalid previous handoff")
    return prior


def verify_series(series, report):
    prior = previous_release(report)
    if prior is None:
        width, cases, schedule, scales = arm.design(), arm.CASES, STAGES, ALPHAS
    else:
        width, cases, schedule, scales = (
            balance.design(),
            balance.CASES,
            balance.STAGES,
            balance.ALPHAS,
        )
    n = sum(count for _, _, count in schedule)
    if (
        series.dtype != np.float64
        or series.shape != (n + 1, width.shape[-1])
        or not np.isfinite(series).all()
        or np.max(np.abs(series)) > 0.16
        or np.any(series[0])
        or report["cases"] != json.loads(json.dumps(cases))
        or report["ridge"] != RIDGE
        or report["limit_rad"] != HANDOFF_LIMIT_RAD
        or len(report["stages"]) != len(schedule)
    ):
        raise ValueError("Unexpected handoff design, training cases or parameters")
    for z in series:
        arm.validate(width @ z)
    offset = 0
    expected = []
    for record, (label, stage, steps) in zip(report["stages"], schedule, strict=True):
        history = record["history"]
        if (
            record["name"] != label
            or record["settings"] != asdict(stage)
            or record["start"] != offset
            or len(history) != steps + 1
            or not all(
                np.isfinite(list(row.values())).all() and row["loss"] > 0
                for row in history
            )
            or not all(row["scale"] in scales for row in history[1:])
            or not np.all(np.diff([row["loss"] for row in history]) < 0)
        ):
            raise ValueError("Invalid handoff training history")
        if prior is None:
            if not all(feasible(row) for row in history[1:]):
                raise ValueError("Invalid handoff training history")
        else:
            damping = stage.damping
            for j, row in enumerate(history[1:], 1):
                wave = width @ series[offset + j]
                if (
                    not balance.keeps_limits(row, history[j - 1])
                    or row["damping"]
                    not in (damping, damping * 7, damping * 7 * 7, damping * 7 * 7 * 7)
                    or np.max(abs(wave)) > stage.change_rad
                    or np.max(abs(prior + wave[balance.RELEASE]))
                    > balance.BOUND + 1e-10
                ):
                    raise ValueError("Invalid balanced handoff step")
                damping = balance.next_damping(row)
        expected.extend(
            (list(key), i) for i in (offset, offset + steps) for key in CHECKS
        )
        offset += steps
    if prior is not None and (
        not feasible(history[-1])
        or history[-1]["min_index_n"] <= 0.1
        or history[-1]["min_middle_n"] <= 0.1
        or history[-1]["mean_fraction"] != 1.0
        or history[-1]["mean_missing"] != 0.0
        or history[-1]["max_opening_mm"] > 0.0
    ):
        raise ValueError("Lost shared fingertip load on the balance trials")
    checks = report["checks"]
    if [(row["case"], row["update"]) for row in checks] != expected:
        raise ValueError("Unexpected handoff gradient cases")
    for row in checks:
        valid = sorted(
            [t for t in row["trials"] if t["same_contacts"] and t["same_encoders"]],
            key=lambda t: t["native"],
        )
        actual = row["native"]
        pred = row["analytic"]
        relative = abs(actual - pred) / max(1.0, abs(actual), abs(pred))
        if (
            len(valid) != 3
            or valid[1]["native"] != actual
            or valid[1]["step"] != row["step"]
            or relative != row["relative_error"]
            or not relative <= MAX_GRADIENT_ERROR
        ):
            raise ValueError("Invalid native handoff derivative")
    return width @ series[-1]


def verify(initial, train):
    meta = json.loads((train / "run.json").read_bytes())
    prior = previous_release(meta)
    teacher, model, actor = parent(initial, rebalance=prior is not None)
    if prior is not None:
        np.testing.assert_array_equal(prior, actor.handoff_wave.detach().numpy())
    if (
        meta["kind"] != KIND
        or meta["court_sha256"] != teacher.manifest["court_sha256"]
        or meta["parent_sha256"] != teacher.manifest["policy_sha256"]
        or meta["guide"]["teacher_checkpoint_sha256"]
        != teacher.manifest["checkpoint_sha256"]
    ):
        raise ValueError("Handoff checkpoint does not match the original teacher")
    verify_samples(train / "updates.npy", meta["updates_sha256"])
    series = np.load(train / "updates.npy", allow_pickle=False)
    wave = verify_series(series, meta)
    arm.fold(actor, wave, rebalance=prior is not None)
    verify_samples(train / "checkpoint.json", meta["checkpoint_sha256"])
    if checkpoint(actor, model) != json.loads((train / "checkpoint.json").read_bytes()):
        raise ValueError("Unexpected handoff parameters or actor")
    if actor.command_margin(model) != meta["command_bounds"]:
        raise ValueError("Inconsistent handoff command bounds")
    return series


def fit(initial, output, *, workers=1, rebalance=False):
    if output.exists() or workers < 1:
        raise ValueError("Expected positive workers and a fresh training directory")
    torch.set_num_threads(1)
    teacher, model, actor = parent(initial, rebalance=rebalance)
    if rebalance:
        cases, basis = balance.CASES, balance.design()
        prior = actor.handoff_wave.detach().numpy().copy()
        extra = dict(prior_release_rad=prior.tolist())
    else:
        cases, basis, prior, extra = arm.CASES, arm.design(), None, {}
    guide = LaunchGuide(initial, teacher.manifest, horizon=WINDOW)
    batches = prepare(initial, teacher, basis, guide, cases=cases)
    print("Prepared", sum(len(b.keys) for b in batches), "handoff cases", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sequence, stages, checks = optimize(pool, batches, basis, prior=prior)
    wave = basis @ sequence[-1]
    arm.fold(actor, wave, rebalance=rebalance)
    output.mkdir(parents=True)
    save(
        output,
        actor,
        model,
        dict(
            kind=KIND,
            court_sha256=teacher.manifest["court_sha256"],
            parent_sha256=teacher.manifest["policy_sha256"],
            guide=guide.report(),
            cases=cases,
            **extra,
            checks=checks,
            stages=stages,
            ridge=RIDGE,
            limit_rad=HANDOFF_LIMIT_RAD,
            updates_sha256=write_array(output / "updates.npy", sequence),
            torch=torch.__version__,
            mujoco=mj.__version__,
        ),
    )
    np.testing.assert_array_equal(sequence, verify(initial, output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--rebalance",
        action="store_true",
        help="Continue from a calibrated arm handoff using two-finger pressure trials",
    )
    fit(**vars(parser.parse_args()))
