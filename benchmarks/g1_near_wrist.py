"""Continuous wrist reserve for the G1 near-range calibration.

Use integer solver ticks after the lift and differentiate the actual MuJoCo
contact trace. A fifth-degree polynomial gates a short right-arm adjustment
by the policy's *already available* range coordinate. Folding it into the
existing weight table keeps inference, encoder windows and queue unchanged.
Only training lifts enter the gradient calculation or sample selection.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import torch
from fit_g1_substep_release import evaluate
from g1_entry_cases import groups, replay
from g1_entry_loss import Entry, aperture, reentry
from g1_substep_release import JOINTS, check_gradient, free_flight

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive import _D_LIMIT
from embodiedforge.basketball.adjoint import UnsupportedContact
from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.finger_loads import PAIR, PUSH
from embodiedforge.basketball.scene import DT, GRAVITY, SPEED

FIT_LIMIT_M = 0.045
DEGREE = 5
RIDGE = 1_200_000
MAX_WAVE_RAD = 0.043


class Wrist(Entry):
    """Add torque penalties before any actuator clipping and protect near-misses."""

    protect_guide = False

    def score(self, loss, model, row, trace, dx, du, contact, tangent, factor):
        s = trace.states
        if (
            factor != 1
            or abs(np.diff(s[-3:, 78:81], axis=0) + [0, 0, GRAVITY * DT]).max() > 1e-7
        ):
            raise UnsupportedContact(
                "Expected a free arc at the end of a 500 Hz release"
            )
        # Pair pre-step q, qdot with this step's request and active contacts.
        lim = model.actuator_forcerange[:, 1]
        kp = model.actuator_gainprm[:, 0] / lim
        kd = model.actuator_biasprm[:, 2] / lim
        effort = (trace.steps[:, 84:113] - s[:-1, 7:36]) * kp + s[:-1, 49:78] * kd
        de = (du - dx[:-1, 7:36]) * kp[:, None] + dx[:-1, 49:78] * kd[:, None]
        for limit, width in ((0.959, 0.0019), (0.979, 0.00032), (0.989, 0.000097)):
            loss.cap(effort, limit, width, de)
        loss.cap(s[:, 49:78] / SPEED, 0.893, 0.00125, dx[:, 49:78] / SPEED[:, None])
        xy, dxy, apex, da = free_flight(s[-1], dx[-1], DT)
        diff = xy - row["crossing"]
        loss.add(diff, 0.00039, dxy)
        loss.add(xy - row["target"], 0.00146, dxy)
        v, dv = s[-1, 78:80], dx[-1, 78:80]
        gap, gx, gh, gv = aperture(xy - row["target"], v, apex)
        initial = aperture(
            row["crossing"] - row["target"], row["horizontal_velocity"], row["apex_m"]
        )[0]
        aim = np.minimum(0.00115 + 0.001 * row["shift"][0], initial + 0.00048)
        dg = gx @ dxy + gh[:, None] * da + gv @ dv
        loss.add(aim - gap, 0.000083, -dg, positive=True)
        # Preserve the margin of both sides of the rim when the reference
        # is close to a free crossing. The fitted sphere follows this row.
        risky = initial.min() - 0.001 * row["shift"][0]
        if risky >= -0.00025:
            level = np.minimum(0.00080 + 0.001 * row["shift"][0], initial + 0.00026)
            loss.add(level - gap, 0.000008, -dg, positive=True)
        loss.cap(diff, 0.00165, 0.00010, dxy)
        loss.add(s[-1, 78:80] - row["horizontal_velocity"], 0.018, dx[-1, 78:80])
        loss.add(np.array([apex - row["apex_m"]]), 0.012, da[None])
        span = slice(*(k - grip.START for k in PUSH))
        f = contact.region_n[span, 1][:, PAIR]
        df = tangent.region_n[span, 1][:, PAIR]
        g = contact.tips_m[span, 1][:, PAIR]
        dg = tangent.tips_m[span, 1][:, PAIR]
        loss.add(1.67 - f, 0.0135, -df, positive=True)
        loss.add(g + 0.00008, 0.000018, dg, positive=True)
        loss.add(-g - 0.00121, 0.000025, -dg, positive=True)
        loss.add(contact.region_n - 33, 0.31, tangent.region_n, positive=True)
        loss.add(
            0.00082 - contact.housing_m, 0.000065, -tangent.housing_m, positive=True
        )
        loss.add(12 - contact.foot_n, 0.48, -tangent.foot_n, positive=True)
        if self.protect_guide:
            reentry(loss, contact.tips_m[:, 0] * 1000, tangent.tips_m[:, 0] * 1000)
        return (
            1000 * np.linalg.norm(diff),
            abs(effort).max(),
            1000 * (gap.min() - 0.001 * row["shift"][0]),
            f.min(),
            f.max(),
            -1000 * g.min(),
        )


def basis(actor):
    """Use exactly the pulse timing of this policy, including a transition bank."""
    pulses = actor.pulses.detach().numpy()
    design = np.zeros((len(pulses), 29, pulses.shape[1], len(JOINTS)))
    for i, j in enumerate(JOINTS):
        design[:, j, :, i] = pulses
    return design.reshape(len(pulses), 29, -1)


@torch.no_grad()
def fold(actor, weights):
    """Fold ((D - d) / (2D))**5 into PulsePolicy.weights without a new branch.

    Keep all leg and wrist-roll columns zero. A near extension may take d
    below -D, where the multiplier exceeds one. command_margin() checks
    the complete enlarged interval before the policy is selected.
    """
    if actor.near_reach is None:
        raise ValueError("Expected the bounded near extension")
    fold_endpoint(actor, weights, sign=-1)


@torch.no_grad()
def fold_endpoint(actor, weights, *, sign):
    """Apply a pulse concentrated near the short (-1) or long (+1) endpoint."""
    design = basis(actor)
    if (
        sign not in (-1, 1)
        or actor.entry_wave is not None
        or weights.shape != (design.shape[-1],)
        or not np.isfinite(weights).all()
        or np.abs(design @ weights).max() > MAX_WAVE_RAD
    ):
        raise ValueError("Expected bounded pulse coefficients for the near policy")
    polynomial = np.polynomial.Polynomial([_D_LIMIT, float(sign)]) ** DEGREE
    coeffs = (polynomial / (2 * _D_LIMIT) ** DEGREE).coef
    delta = np.zeros_like(actor.direction.detach().numpy())
    pulses = np.zeros((actor.pulses.shape[1], 17))
    pulses[:, np.array(JOINTS) - 12] = weights.reshape(-1, len(JOINTS))
    change = (pulses / actor.scale.detach().numpy()).ravel()
    # The constant feature is 0.24. The other five are d, ..., d**5.
    delta[:DEGREE] = coeffs[1:, None] * change
    delta[DEGREE] = coeffs[0] * change / 0.24
    actor.direction.add_(torch.from_numpy(delta))


def select(scores, count):
    """Include high demand, shallow arcs and the weakest two-pad support."""
    if not 0 < count <= len(scores):
        raise ValueError("Expected a nonempty subset of the training launches")
    rng = np.random.default_rng(17843)
    demand = scores["max_demand"]
    criteria = [
        -demand,
        scores["swept_mm"],
        scores["min_pair_n"],
        -scores["peak_digit_n"],
        rng.uniform(size=len(demand)),
    ]
    near = np.argsort(np.abs(scores["swept_mm"] - 0.65), kind="stable")[: count // 5]
    ordered = dict.fromkeys(
        np.r_[
            np.argsort(-demand, kind="stable")[: count // 3],
            near,
            np.argsort(criteria, axis=1, kind="stable").T.ravel(),
        ]
    )
    return [int(i) for i in list(ordered)[:count]]


def stats(loss, values, weights):
    # Generic launch statistics reserve these fields for centered clearance.
    # Here we return the smaller of the two margins at the actual crossing.
    report = values.copy()
    for label in ("min", "mean"):
        report[label + "_aperture_mm"] = report.pop(label + "_centered_clearance_mm")
    report["objective"] = (loss.loss + RIDGE * (weights @ weights)) / report["shots"]
    return report


def optimize(actor, worlds, workers, updates):
    design = basis(actor)
    params = np.zeros(design.shape[-1])
    wave = design @ params
    history = []
    snapshots = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for step in range(1, updates + 1):
            old, metrics = evaluate(pool, worlds, wave, design, linearize=True)
            if not history:
                history.append(dict(update=0, **stats(old, metrics, params)))
                snapshots.append(params.copy())
                print(history[-1], flush=True)
            diff = -np.linalg.solve(
                old.gram + np.eye(len(params)) * RIDGE, old.gradient + params * RIDGE
            )
            for alpha in (1.0, 0.6, 0.3, 0.15, 0.075, 0.035, 0.018, 0.009):
                nxt = params + alpha * diff
                trial = design @ nxt
                if abs(trial).max() > MAX_WAVE_RAD:
                    continue
                try:
                    loss, metrics = evaluate(
                        pool, worlds, trial, design, linearize=False
                    )
                except UnsupportedContact:
                    continue
                if loss.loss + RIDGE * (nxt @ nxt) < old.loss + RIDGE * (
                    params @ params
                ):
                    params, wave = nxt, trial
                    history.append(
                        dict(
                            update=step,
                            alpha=alpha,
                            peak_rad=float(abs(wave).max()),
                            **stats(loss, metrics, params),
                        )
                    )
                    print(history[-1], flush=True)
                    snapshots.append(params.copy())
                    break
            else:
                break
    if len(snapshots) == 1:
        raise ValueError("No wrist proposal improved the training objective")
    rng = np.random.default_rng(67359)
    checks = []
    for i in dict.fromkeys((0, len(worlds) // 2)):
        for j, x in ((0, np.zeros_like(wave)), (len(history) - 1, wave)):
            check = check_gradient(worlds[i], x, design @ rng.normal(size=len(params)))
            checks.append(dict(world=i, update=j, **check))
    return np.stack(snapshots), history, checks


@torch.no_grad()
def train(source, actor, rows, workers, *, count=150, updates=8, protect_guide=False):
    """Select a correction on the fixed 45 mm reference extension, before ranking."""
    if (
        actor.near_reach is None
        or float(actor.near_reach[0]) != FIT_LIMIT_M
        or actor.entry_wave is not None
        or min(count, updates, workers, len(rows)) < 1
    ):
        raise ValueError("Expected a near calibration with training lifts")
    launches, scores = replay(source, None, rows, workers, actor=actor)
    selected = select(scores, min(count, len(rows)))
    priority = []
    if protect_guide:
        priority = np.flatnonzero(scores["guide_recontacts"] > 0).tolist()
        selected = list(dict.fromkeys(priority + selected))[:count]
    fit = launches[selected]
    obs = torch.from_numpy(np.column_stack((fit["target"], fit["angles"])))
    ranges = actor.aim_coordinates(actor.corrected_aim(obs))[0][:, 0].numpy()
    gate = ((_D_LIMIT - ranges) / (2 * _D_LIMIT)) ** DEGREE

    def predict(x):
        return actor(torch.from_numpy(x)[None]).float().numpy()[0]

    programs = ContactPrograms()
    worlds = [Wrist(source, predict, fit[s], gate[s], programs) for s in groups(fit)]
    for world in worlds:
        world.protect_guide = protect_guide
    table, history, checks = optimize(actor, worlds, workers, updates)
    adjusted = deepcopy(actor)
    fold(adjusted, table[-1])
    # Verify both the pulse timing and the polynomial folding numerically.
    np.testing.assert_allclose(
        (adjusted(obs) - actor(obs)).numpy(),
        gate[:, None, None] * (basis(actor) @ table[-1]),
        atol=5e-14,
        rtol=0,
    )
    return table, dict(
        fit_limit_m=FIT_LIMIT_M,
        degree=DEGREE,
        ridge=RIDGE,
        joints=JOINTS,
        training_rows=selected,
        history=history,
        gradient_checks=checks,
        **({"guide_priority": priority} if protect_guide else {}),
        uncorrected_saturations=int(np.count_nonzero(scores["max_demand"] >= 1)),
        uncorrected_peak_demand=float(scores["max_demand"].max()),
    )


def verify_history(wrist, table, cases):
    """Reject mixed data splits, altered pulses and unverified gradients."""
    if wrist["fit_limit_m"] != FIT_LIMIT_M:
        raise ValueError("Invalid wrist training extension")
    verify_pulses(wrist, table, cases)
    if "guide_priority" in wrist:
        ids = wrist["guide_priority"]
        selected = wrist["training_rows"]
        if (
            sorted(set(ids)) != ids
            or selected[: len(ids)] != ids[: len(selected)]
            or not all(
                type(i) is int and 0 <= i < len(cases) and cases[i]["training"] is True
                for i in ids
            )
        ):
            raise ValueError("Invalid guide priority rows")


def verify_pulses(wrist, table, cases):
    """Check endpoints trained on the same arm bank with different sensors."""
    selected = wrist["training_rows"]
    history = wrist["history"]
    if (
        wrist["degree"] != DEGREE
        or wrist["ridge"] != RIDGE
        or tuple(wrist["joints"]) != JOINTS
        or not selected
        or len(set(selected)) != len(selected)
        or not all(
            type(i) is int and 0 <= i < len(cases) and cases[i]["training"] is True
            for i in selected
        )
        or table.ndim != 2
        or table.dtype != np.dtype("<f8")
        or len(table) != len(history)
        or len(history) < 2
        or not table.shape[1]
        or table.shape[1] % len(JOINTS)
        or not np.isfinite(table).all()
        or table[0].any()
    ):
        raise ValueError("Invalid wrist training data or pulse table")
    previous = np.inf
    for step, (entry, params) in enumerate(zip(history, table, strict=True)):
        # The trace reports mean loss per shot before adding the ridge term.
        objective = entry["loss"] + RIDGE * (params @ params) / len(selected)
        if (
            entry["update"] != step
            or entry["shots"] != len(selected)
            or not 0 <= objective < previous
            or not np.isclose(entry["objective"], objective, rtol=1e-12, atol=1e-12)
        ):
            raise ValueError("Invalid wrist optimization history")
        previous = objective
    verify_gradients(wrist["gradient_checks"], len(table) - 1)


def verify_gradients(checks, final_step):
    """Recompute median native derivatives and compare to the contact tangents."""
    from g1_substep_release import MAX_GRADIENT_ERROR

    if {c["update"] for c in checks} != {0, final_step}:
        raise ValueError("Missing initial or final pulse gradient")
    for check in checks:
        matched = [t for t in check["trials"] if t["same_contacts"]]
        if len(matched) != 3 or len({t["step"] for t in matched}) != 3:
            raise ValueError("Need three slopes with unchanged contacts")
        middle = sorted(matched, key=lambda row: row["native"])[1]
        native, analytic = middle["native"], check["analytic"]
        error = abs(native - analytic) / max(1, abs(native), abs(analytic))
        if (
            not 0 <= error <= MAX_GRADIENT_ERROR
            or error != check["relative_error"]
            or native != check["native"]
            or middle["step"] != check["step"]
        ):
            raise ValueError("Incorrect release derivative")


@torch.no_grad()
def verify_fit(training, info, *, model=None, teacher=None):
    """Recover the selected policy from the parent and the saved APG updates."""
    from g1_lift_storage import verify_samples

    from embodiedforge.basketball.policy import checkpoint, read_policy
    from embodiedforge.runtime.hashing import file_sha256

    wrist = info["wrist_reserve"]
    table_path = training / "wrist.npy"
    verify_samples(table_path, wrist["updates_sha256"])
    table = np.load(table_path, allow_pickle=False)
    verify_history(wrist, table, info["cases"])
    if model is None:
        return table
    if teacher is None:
        raise ValueError("Missing parent of wrist calibration")
    actor = read_policy(model, teacher).eval().requires_grad_(False)
    selected = info["selected"]
    if (
        actor.source_sha256 != info["teacher_sha256"]
        or actor.near_reach is not None
        or not 0 < selected < len(info["candidates"])
    ):
        raise ValueError("Different wrist teacher or extension")
    actor.enable_near_reach(info["candidates"][selected]["limit_m"])
    design = basis(actor)
    if table.shape[1] != design.shape[-1]:
        raise ValueError("Wrong pulse width for this wrist policy")
    for params, step in zip(table, wrist["history"], strict=True):
        peak = float(np.max(np.abs(design @ params)))
        if peak > MAX_WAVE_RAD or not np.isclose(
            peak, step.get("peak_rad", 0.0), rtol=0, atol=1e-13
        ):
            raise ValueError("Changed wrist pulse magnitude")
    fold(actor, table[-1])
    path = training / "checkpoint.json"
    if (
        file_sha256(path) != info["checkpoint_sha256"]
        or checkpoint(actor, model) != json.loads(path.read_bytes())
        or actor.command_margin(model) != info["command_bounds"]
    ):
        raise ValueError("Wrist pulses do not reproduce the saved policy")
    return table
