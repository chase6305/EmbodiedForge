"""Train wrist pulses on local MuJoCo responses, then calibrate tip feedback."""

import argparse
import json
from pathlib import Path

import audit_g1_substeps as court
import numpy as np
from audit_g1_digits import simulate
from audit_g1_palm_pad import replay
from audit_g1_stance import disturbances
from fit_g1_digits import SPOTS, STYLES, compensated, samples
from g1_wrist_feedback import (
    PROTECTION,
    PULSES,
    WristPolicy,
    WristShot,
    context,
    guard_inputs,
    load_pulses,
    load_settings,
    tactile_features,
)

from embodiedforge.basketball.shot_styles import ReleaseTable, StyledShot
from embodiedforge.runtime.hashing import file_sha256


class Experiment:
    """Only the bench knows the disturbance settings and the physics substep."""

    def __init__(self, bundle, models, queue):
        self.base = court.Deployment(bundle)
        self.tables = {"base": None}
        self.queue_hash = file_sha256(queue)
        with np.load(queue, allow_pickle=False) as z:
            self.original = z["coefficients"]
            self.delay = z["delay_coefficients"]
            for style in STYLES[1:]:
                path = models / f"{style}.npz"
                if file_sha256(path) != z[style].item():
                    raise ValueError("Release table differs from queue calibration")
                self.tables[style] = ReleaseTable.load(path, bundle)

    def run(self, case, policy, *, net=False, finger_offset=None, support=False):
        style, left, t, f = case
        table = self.tables[style]
        if policy is None:
            actor = StyledShot(self.base, table, left=left)
        else:
            actor = WristShot(
                self.base, table, left=left, policy=policy, support=support
            )
        coeff = compensated(
            self.original, self.delay, t["spot"]["distance"], t["delay"]
        )
        return simulate(actor, t, f, coeff, net=net, finger_offset=finger_offset)


def inputs(case):
    style, _, t, _ = case
    return context(style, t["spot"]["distance"], t["delay"])


def sequence(seed, n):
    """One randomized style and hand per draw, equal boundary and interior counts."""
    rng = np.random.default_rng(seed)
    for boundary in (True, False):
        for t in court.sample(n, seed + int(not boundary), boundary):
            yield (
                STYLES[int(rng.integers(4))],
                bool(rng.integers(2)),
                t,
                2 if rng.random() < 0.5 else 4,
            )


def development():
    # Include the three previously saturated wrist cases. These belong to training.
    original = list(court.sample(24, 961720, True))
    for style, left, i in (("high", False, 6), ("spin", True, 14), ("spin", False, 6)):
        yield style, left, original[i], 2


def calibration_cases():
    trials = list(court.sample(144, 451908, True))
    for i, t in enumerate(trials):
        d = [3.2, 2.6, 2.0, 3.2, 3.05, 2.3][i // 8 % 6]
        if i % 48 < 8:
            t = dict(t, delay=10)
            t["dynamics"].update(kp_scale=1.03, kv_scale=0.97)
        yield (
            STYLES[i % 4],
            bool((i // 4 + i // 8) % 2),
            dict(t, spot=dict(t["spot"], distance=d)),
            (2, 4)[(i // 4 + i // 16) % 2],
        )
    for i in range(24):
        yield (
            STYLES[i % 4],
            bool(i // 4 % 2),
            SPOTS[[11, 7, 4][i // 8]],
            (2, 4)[i // 4 % 2],
        )
    yield from development()
    group = list(sequence(384351, 256))
    for i in [8, 20, 21, 46, 50, 153]:
        yield group[i]
    for i, t in enumerate(court.sample(24, 360624, True)):
        t["dynamics"].update(
            kp_scale=1.03, armature_scale=1.025, kv_scale=1.03 if i < 12 else 0.97
        )
        t.update(delay=(0, 4, 10)[(i // 4) % 3])
        t["spot"]["distance"] = 2.0 if i < 12 else 3.2
        yield STYLES[i % 4], bool(i % 2), t, 2 if i // 4 % 2 else 4


def features(experiment, c, x, *, protection=False):
    r, tr, _ = experiment.run(c, lambda _: x)
    f = c[-1]
    lag = c[2]["delay"]
    shoulder = 15 if c[1] else 22
    joints = [shoulder, shoulder + 5, shoulder + 6] if protection else [shoulder + 5]
    ticks = 86 if protection else 96
    start = (213 + lag) * f
    demand = tr.demand[start : start + ticks * f][:, joints]
    paired = demand.reshape(ticks, f, len(joints)).max(axis=1).ravel()
    rest = np.delete(tr.demand, joints, axis=1).max()
    vals = [
        r["free_forward_mm"],
        r["free_lateral_mm"] * (-1 if c[1] else 1),
        r["free_entry_deg"],
        r["backspin_rad_s"],
        r["peak_digit_n"],
        r["slip"]["through_release_mm"],
        r["min_foot_load_n"],
        r["finger_saturated_ms"],
        max(r["finger_peak_nm"]),
        rest,
        r["release_ms"],
        r["dual_ms"],
        r["weaker_n"],
        r["foot_slip_mm"],
        r["speed_fraction"],
        r["tilt_deg"],
    ]
    return np.r_[vals, paired]


def responses(experiment, case):
    offsets = np.vstack(
        [np.zeros(len(PULSES)), 0.45 * np.eye(len(PULSES)), -0.45 * np.eye(len(PULSES))]
    )
    return np.array([features(experiment, case, x) for x in offsets])


def fit_model(cases, rows, *, protection=False):
    """Penalize excess torque at each tick, with a local response model.

    Stage one also targets the basket centre. Stage two keeps the tactile
    policy's flight and contact measurements close to their original values.
    """
    from scipy.optimize import minimize

    if protection:
        settings = np.array([guard_inputs(inputs(c)) for c in cases])
        widths = [
            4,
            3,
            0.36,
            0.35,
            2,
            0.18,
            1.6,
            0.5,
            0.12,
            0.008,
            3,
            4,
            1,
            1,
            0.025,
            0.65,
        ]
        bounds = np.repeat([16.0, 13.0, 11.0, 5.0], [9, 4, 5, 4])
        step, limit, tolerance, reg = 0.55, 0.965, 0.008, 0.004
    else:
        settings = np.array([inputs(c) for c in cases])
        widths = [
            14,
            10,
            0.55,
            0.4,
            3,
            0.45,
            2,
            1,
            0.17,
            0.012,
            4,
            6,
            1.5,
            1.2,
            0.025,
            1,
        ]
        bounds = np.repeat([16.0, 6.0], [13, 11])
        step, limit, tolerance, reg = 0.45, 0.90, 0.011, 0.006
    scale = np.r_[widths, np.full(rows.shape[2] - 16, tolerance)]
    n = len(cases)
    size = len(bounds)
    baseline = rows[:, 0]
    jacobian = (rows[:, 1 : size + 1] - rows[:, size + 1 :]) / (2 * step)
    shape = (settings.shape[1], size)

    def objective(flat):
        params = flat.reshape(shape)
        u = settings @ params
        change = np.einsum("nk,nkf->nf", u, jacobian)
        r = baseline + change
        if not protection:
            change = r - baseline
            change[:, :2] = r[:, :2]
            change[:, 4] += 0.25
            change[:, 5] += 0.12
        change[:, 6] = np.minimum(
            r[:, 6] - np.minimum(baseline[:, 6], 16 if protection else 15), 0
        )
        change[:, 9] = np.maximum(r[:, 9] - (0.985 if protection else 0.975), 0)
        change[:, 12] = np.minimum(r[:, 12] - np.minimum(baseline[:, 12], 1), 0)
        change[:, 14] = np.maximum(r[:, 14] - (0.96 if protection else 0.955), 0)
        change[:, 16:] = np.maximum(r[:, 16:] - limit, 0)
        penalty = np.sign(u) * np.maximum(abs(u) - bounds, 0)
        loss = (
            ((change / scale) ** 2).sum() / n
            + reg * (params**2).sum()
            + (penalty**2).sum() / n
        )
        grad = (
            settings.T
            @ (np.einsum("nf,nkf->nk", change / scale**2, jacobian) + penalty)
            / n
            + reg * params
        )
        return loss, 2 * grad.ravel()

    result = minimize(
        objective,
        np.zeros(shape).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 400, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(shape).round(6)


def mappings(cases, rows):
    """Damped local inverse from canonical miss in mm to pulse offsets in mrad."""
    jac = (rows[:, 1:25, :2] - rows[:, 25:, :2]) / 0.9
    maps = []
    for distance in (2.0, 2.6, 3.2):
        use = np.array(
            [abs(c[2]["spot"]["distance"] - distance) <= 0.25 for c in cases]
        )
        response = jac[use].mean(axis=0)
        # Avoid perturbing the wrist near its torque peaks.
        response[3:13] = 0
        maps.append(
            np.linalg.solve(response.T @ response + 0.25 * np.eye(2), response.T)
        )
    return np.array(maps)


def tactile_row(experiment, case, pulses):
    style, left, t, f = case
    signals = []
    settings = inputs(case)

    def record(pressure):
        signals.append(pressure)
        return settings @ pulses

    r, _, _ = experiment.run(case, record)
    return np.r_[
        settings,
        int(left),
        signals[0],
        r["free_forward_mm"],
        r["free_lateral_mm"] * (-1 if left else 1),
    ]


def regression(rows, reg):
    obs = rows[:, :34]
    mean = obs.mean(axis=0)
    std = np.maximum(obs.std(axis=0), 0.1)
    design = tactile_features(obs, mean, std)
    coef = np.linalg.solve(
        design.T @ design + reg * np.eye(design.shape[1]), design.T @ rows[:, 34:36]
    )
    return dict(coef=coef, mean=mean, std=std)


def protection_cases():
    # The 36 highest demand samples in the frozen wrist training run, plus
    # a uniform slice. Freeze the identifiers across physics library versions.
    hard = [
        1174,
        3131,
        1502,
        1839,
        1870,
        572,
        1405,
        697,
        1795,
        1190,
        941,
        487,
        1285,
        460,
        1287,
        366,
        1797,
        2015,
        1669,
        1472,
        41,
        1956,
        891,
        1783,
        1744,
        1909,
        824,
        1759,
        883,
        68,
        1208,
        163,
        810,
        1163,
        81,
        1097,
    ]
    cases = list(sequence(735849, 2048))
    for i in [*hard, *range(0, 4096, 128)]:
        yield i, cases[i]


def protection_rows(experiment, policy, samples):
    step = 0.55 * np.eye(len(PROTECTION))
    offsets = np.vstack([np.zeros(len(PROTECTION)), step, -step])
    for i, case in protection_cases():
        style, left, t, _ = case
        action = policy.bind(style, t["spot"]["distance"], t["delay"], left)
        # All arm pulses begin after the observation window.
        fixed = action(samples[i, 14:34])
        yield [
            features(experiment, case, np.r_[fixed, u], protection=True)
            for u in offsets
        ]


def recovery_matrix(samples):
    """Ridge-predict each channel from the other channels and known settings."""
    reg = np.eye(34) * 0.01
    reg[0, 0] = 0
    design = samples[:, :34]
    covariance = design.T @ design / len(design) + reg
    inverse = np.linalg.inv(covariance)
    result = -inverse[:, 14:] / np.diag(inverse)[14:]
    result[14:] += np.eye(20)
    return result


def load_cases():
    # Freeze the 32 largest long-range single-finger loads in the wrist-only
    # training stream, then sample another 64 beyond 2.65 m without replacement.
    hard = [
        585,
        857,
        1898,
        349,
        791,
        226,
        1412,
        1907,
        1660,
        1685,
        238,
        1847,
        180,
        1237,
        1956,
        582,
        516,
        1989,
        1165,
        2045,
        2042,
        1409,
        824,
        593,
        366,
        2034,
        779,
        711,
        1044,
        1378,
        1164,
        2001,
    ]
    cases = list(sequence(735849, 2048))
    other = [
        i
        for i, c in enumerate(cases)
        if c[2]["spot"]["distance"] >= 2.65 and i not in hard
    ]
    for i in [*hard, *np.random.default_rng(2458).choice(other, 64, replace=False)]:
        yield cases[i]


def distal_response(experiment, policy, c, u):
    style, left, t, f = c
    action = policy.bind(style, t["spot"]["distance"], t["delay"], left, protect=True)
    r, tr, h = experiment.run(c, action, finger_offset=load_pulses(u))
    start = (240 + t["delay"]) * f
    window = slice(start, start + 32 * f)
    forces = tr.distal_n[window, 1, :2].reshape(32, f, 2).max(1).ravel()
    torque = abs(h.torque[window]).reshape(32, f, 2).max(1).ravel()
    return np.r_[
        r["free_forward_mm"],
        r["free_lateral_mm"] * (-1 if left else 1),
        r["free_entry_deg"],
        r["backspin_rad_s"],
        r["peak_demand_fraction"],
        r["slip"]["through_release_mm"],
        r["min_foot_load_n"],
        r["peak_digit_n"],
        r["dual_ms"],
        r["weaker_n"],
        r["release_ms"],
        forces,
        torque,
    ]


def solve_distal(rows, z, reg=0.08, thresh=32):
    from scipy.optimize import minimize

    b = rows[:, 0, :]
    j = (rows[:, 1:11] - rows[:, 11:]) / 0.36
    n = len(b)
    scale = np.r_[
        [4, 3, 0.2, 0.2, 0.008, 0.16, 1.5, 1.5, 4, 1, 2],
        np.full(64, 2.0),
        np.full(64, 0.05),
    ]

    def obj(flat):
        v = flat.reshape(5, 10)
        u = z @ v
        delta = np.einsum("nk,nkf->nf", u, j)
        r = b + delta
        delta[:, 4] = np.maximum(r[:, 4] - 0.985, 0)
        delta[:, 5] += 0.1
        delta[:, 6] = np.minimum(r[:, 6] - np.minimum(b[:, 6], 16), 0)
        delta[:, 7] = np.maximum(r[:, 7] - thresh, 0)
        delta[:, 9] = np.minimum(r[:, 9] - np.minimum(b[:, 9], 1), 0)
        delta[:, 11:75] = np.maximum(r[:, 11:75] - thresh, 0)
        delta[:, 75:] = np.maximum(r[:, 75:] - 1.64, 0)
        violation = np.sign(u) * np.maximum(abs(u) - 5, 0)
        loss = (
            ((delta / scale) ** 2).sum() / n
            + reg * (v**2).sum()
            + (violation**2).sum() / n
        )
        grad = (
            z.T @ (np.einsum("nf,nkf->nk", delta / scale**2, j) + violation) / n
            + reg * v
        )
        return loss, 2 * grad.ravel()

    result = minimize(
        obj,
        np.zeros(50),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 350, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(5, 10).round(6)


def collect(experiment, output):
    cases = list(calibration_cases())
    rows = []
    for i, c in enumerate(cases):
        rows.append(responses(experiment, c))
        if i % 10 == 0:
            print(f"Sampled {i + 1}/{len(cases)} wrist responses", flush=True)
    rows = np.array(rows)
    pulses = fit_model(cases, rows)
    samples = []
    for i, c in enumerate(sequence(735849, 2048)):
        samples.append(tactile_row(experiment, c, pulses))
        if i % 128 == 0:
            print(f"Sampled {i + 1}/4096 pressure histories", flush=True)
    samples = np.array(samples)
    policy = WristPolicy(
        dict(pulses=pulses, mapping=mappings(cases, rows), **regression(samples, 60))
    )
    guard = np.array(list(protection_rows(experiment, policy, samples)))
    policy.protection = fit_model(
        [c for _, c in protection_cases()], guard, protection=True
    )
    step = 0.18 * np.eye(10)
    offsets = np.vstack([np.zeros(10), step, -step])
    distal = np.array(
        [
            [distal_response(experiment, policy, c, u) for u in offsets]
            for c in load_cases()
        ]
    )
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            guard=guard,
            distal=distal,
            responses=rows,
            samples=samples,
            pulses=pulses,
            queue=experiment.queue_hash,
        )


def read_checked(path, experiment):
    with np.load(path, allow_pickle=False) as z:
        if z["queue"].item() != experiment.queue_hash:
            raise ValueError("Queue model differs from training")
        return dict(z)


def train(experiment, path, output):
    data = read_checked(path, experiment)
    cases = list(calibration_cases())
    rows = data["responses"]
    samples = data["samples"]
    if (
        rows.shape != (len(cases), 49, 112)
        or samples.shape != (4096, 36)
        or not np.isfinite(rows).all()
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Incomplete calibration data")
    # Reuse exactly the wrist coefficients that generated the pressure labels.
    np.testing.assert_allclose(
        fit_model(cases, rows), data["pulses"], rtol=0, atol=1e-4
    )
    params = dict(
        pulses=data["pulses"], mapping=mappings(cases, rows), **regression(samples, 60)
    )
    guard = data["guard"]
    if guard.shape != (68, 45, 274) or not np.isfinite(guard).all():
        raise ValueError("Incomplete protection responses")
    params["protection"] = fit_model(
        [c for _, c in protection_cases()], guard, protection=True
    )
    params["recovery"] = recovery_matrix(samples)
    distal = data["distal"]
    if distal.shape != (96, 21, 139) or not np.isfinite(distal).all():
        raise ValueError("Incomplete fingertip responses")
    design = np.array(
        [load_settings(style, t["spot"]["distance"]) for style, _, t, _ in load_cases()]
    )
    params["load"] = solve_distal(distal, design)
    WristPolicy(params)
    with output.open("xb") as file:
        np.savez_compressed(file, queue=experiment.queue_hash, **params)


def perturbed(policy, action, case, index, condition, details):
    """Perturb 40 ms readings only, never the simulator forces or dynamics."""

    def observe(pressure):
        rng = np.random.default_rng([341092, index])
        gain = rng.uniform(0.97, 1.03, 2)
        bias = rng.uniform(-0.15, 0.15, 2)
        x = np.clip(
            pressure.reshape(10, 2) * gain + bias + rng.normal(0, 0.05, (10, 2)), 0, 40
        ).ravel()
        j = int(rng.integers(2, 20))
        if condition == "clean":
            x = pressure.copy()
        elif condition == "hold":
            x[j] = x[j - 2]
        elif condition == "recover":
            x[j] = np.nan
            x = policy.recover(inputs(case), case[1], x)
        elif condition != "noise":
            raise ValueError("Unknown sensor condition")
        details.update(channel=j, actual=pressure[j], reading=x[j])
        return action(x)

    return observe


def trials(suite):
    if suite in ("stance", "repeat"):
        _, _, right, _ = next(c for i, c in enumerate(trials("sensors")) if i == 2)
        for left, original in ((False, right), (True, next(disturbances()))):
            for i in range(16) if suite == "stance" else range(16, 80):
                trial = original if i == 0 else dict(original, noise_seed=341282 + i)
                for f in (2, 4):
                    yield "direct", left, trial, f
        if suite == "repeat":
            return
        for _, _, t, f in sequence(170125, 32):
            for left in (False, True):
                yield "direct", left, t, f
    elif suite == "far":
        for boundary in (True, False):
            for t in court.sample(16, 137851 + int(not boundary), boundary):
                t["spot"]["distance"] = 3.2
                for style in STYLES:
                    for left in (False, True):
                        for f in (2, 4):
                            yield style, left, t, f
    elif suite == "sensors":
        yield from sequence(607341, 192)
    elif suite == "unseen":
        yield from sequence(590417, 256)
    elif suite == "load":
        for i, t in enumerate(court.sample(96, 719431, True)):
            t["dynamics"].update(kp_scale=1.03, armature_scale=1.025)
            t["spot"]["distance"] = (2.0, 3.2)[i % 2]
            yield STYLES[(i // 2) % 4], bool((i // 8) % 2), t, 2 if i // 16 % 2 else 4
    else:
        for style in STYLES:
            for left in (False, True):
                for _, t, f in samples(suite):
                    yield style, left, t, f


def evaluate(experiment, policy, suite, mode, output, condition="clean", index=None):
    indexed = enumerate(trials(suite))
    if index is not None:
        indexed = [item for item in indexed if item[0] == index]
        if not indexed:
            raise ValueError("Trial index outside suite")
    with output.open("x") as file:
        for i, c in indexed:
            style, left, t, f = c
            action = None
            if mode not in ("queue", "fixed"):
                action = policy.bind(
                    style,
                    t["spot"]["distance"],
                    t["delay"],
                    left,
                    feedback=mode != "wrist",
                    protect=mode in ("protected", "balance", "support"),
                )
            extra = {}
            if suite == "sensors":
                extra["observation"] = {}
                action = perturbed(
                    policy, action, c, i, condition, extra["observation"]
                )
            offset = None
            if mode in ("balance", "support"):
                if policy.load is None:
                    raise ValueError("Missing finger load calibration")
                offset = load_pulses(
                    load_settings(style, t["spot"]["distance"]) @ policy.load
                )
            support = mode == "support" and style == "direct"
            if mode == "fixed":
                actor = StyledShot(experiment.base, experiment.tables[style], left=left)
                r, _ = replay(actor, t, f, 32, net=suite != "delay")
            else:
                r, _, _ = experiment.run(
                    c,
                    action,
                    net=suite != "delay",
                    finger_offset=offset,
                    support=support,
                )
            if support and r["release_ms"] > 2 * (284 + t["delay"]):
                raise ArithmeticError("Hip correction overlapped ball contact")
            print(
                json.dumps(
                    dict(
                        i=i,
                        style=style,
                        side="left" if left else "right",
                        trial=t,
                        f=f,
                        r=r,
                        **extra,
                    ),
                    allow_nan=False,
                ),
                file=file,
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "output"):
        parser.add_argument(name, type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--collect", action="store_true")
    stage.add_argument("--fit", type=Path, metavar="CALIBRATION")
    stage.add_argument("--evaluate", type=Path, metavar="POLICY")
    parser.add_argument(
        "--suite",
        choices=(
            "spots",
            "fresh",
            "delay",
            "unseen",
            "load",
            "sensors",
            "far",
            "stance",
            "repeat",
        ),
        default="unseen",
    )
    parser.add_argument(
        "--mode",
        choices=(
            "fixed",
            "queue",
            "wrist",
            "feedback",
            "protected",
            "balance",
            "support",
        ),
        default="feedback",
    )
    parser.add_argument(
        "--sensor", choices=("clean", "noise", "hold", "recover"), default="clean"
    )
    parser.add_argument(
        "--index", type=int, help="Replay one zero-based trial in the selected suite"
    )
    args = parser.parse_args()
    if args.index is not None and args.evaluate is None:
        parser.error("--index requires --evaluate")
    if args.suite == "sensors" and args.mode != "protected":
        parser.error("Use --mode protected for the sensor suite")
    if args.suite != "sensors" and args.sensor != "clean":
        parser.error("--sensor requires --suite sensors")
    if args.output.exists():
        parser.error("Use a new output path")
    experiment = Experiment(args.bundle, args.models, args.queue)
    if args.collect:
        collect(experiment, args.output)
    elif args.fit:
        train(experiment, args.fit, args.output)
    else:
        policy = WristPolicy(read_checked(args.evaluate, experiment))
        evaluate(
            experiment,
            policy,
            args.suite,
            args.mode,
            args.output,
            args.sensor,
            args.index,
        )


if __name__ == "__main__":
    main()
