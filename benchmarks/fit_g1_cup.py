"""Train and check a simulated G1 palm insert, fingertip loads and follow-through."""

import argparse
import json
from pathlib import Path

import fit_g1_wrist_feedback as wrist
import g1_cup_feedback as cup
import numpy as np
from audit_g1_fine_arena import measured

from embodiedforge.runtime.hashing import file_sha256


def calibration():
    yield from wrist.sequence(3038839, 2048)


def response_cases():
    # Known high-load wrist calibration cases and a separate mixed set.
    yield from list(wrist.load_cases())[:32]
    yield from wrist.sequence(704658, 32)


def run(
    exp,
    parent,
    case,
    offsets,
    *,
    correction=None,
    net=False,
    packet=None,
    steady=False,
    support_fn=cup.high_support,
    finger_type=cup.CupFingers,
):
    actor, hand = cup.prepare(
        exp,
        parent,
        case,
        offsets,
        correction,
        packet=packet,
        steady=steady,
        support_fn=support_fn,
        finger_type=finger_type,
    )
    _, _, t, f = case
    r, tr = wrist.court.shoot(
        actor, t, f, court="arena" if net else "original", record=True, fingers=hand
    )
    if actor.stance is not None and tr.release > (278 + t["delay"]) * f:
        raise ArithmeticError("Stance adjustment overlaps ball contact")
    if tr.release > (284 + t["delay"]) * f:
        raise ArithmeticError("Follow-through overlaps ball contact")
    describe(r, tr, hand, t, f)
    return r, tr, hand


def describe(r, tr, hand, t, f):
    pad = tr.pad_n[:, 1]
    r.update(
        slip=measured(tr, t["delay"], f),
        pad_ms=float((pad >= 1).sum() * 2 / f),
        pad_overlap_mm=float(1000 * tr.pad_overlap_m[:, 1].max()),
        pad_loaded_overlap_mm=float(1000 * tr.pad_overlap_m[pad >= 1, 1].mean())
        if (pad >= 1).any()
        else None,
        pad_peak_n=float(pad.max()),
        pad_impulse_ns=float(pad.sum() * 0.002 / f),
        finger_peak_nm=abs(hand.torque).max(0).tolist(),
        finger_angle_deg=np.degrees(abs(hand.angle).max(0)).tolist(),
        loaded_angle_deg=np.degrees(abs(hand.angle[: tr.release]).max(0)).tolist(),
        finger_saturated_ms=float(
            (abs(hand.torque) >= 2 - 1e-9).any(axis=1).sum() * 2 / f
        ),
        follow_margin_ms=2 * (284 + t["delay"]) - r["release_ms"],
    )


def sample(exp, parent, case, offsets, *, finger_type=cup.CupFingers):
    packet = []

    def observe(settings, left, history, pose):
        packet.append((cup.readings(history), pose))
        return np.zeros(len(cup.PULSES) + len(cup.PROTECTION))

    r, _, _ = run(
        exp, parent, case, offsets, correction=observe, finger_type=finger_type
    )
    ((sensors, poses),) = packet
    error = np.array(
        [r["free_forward_mm"], r["free_lateral_mm"] * (-1 if case[1] else 1)]
    )
    return sensors, error, poses


def response(exp, parent, case, offsets):
    _, left, t, f = case
    r, tr, h = run(exp, parent, case, offsets)
    first = 15 if left else 22

    def peaks(x, start, count):
        k = f * (t["delay"] + start)
        return x[k : k + f * count].reshape(count, f, -1).max(1).ravel()

    return np.r_[
        r["free_forward_mm"],
        r["free_lateral_mm"] * (-1 if left else 1),
        r["free_entry_deg"],
        r["backspin_rad_s"],
        r["peak_digit_n"],
        r["slip"]["through_release_mm"],
        r["min_foot_load_n"],
        r["release_ms"],
        r["dual_ms"],
        r["weaker_n"],
        max(r["finger_peak_nm"]),
        r["peak_demand_fraction"],
        r["foot_slip_mm"],
        r["speed_fraction"],
        peaks(tr.regions[:, 1, :2], 226, 48),
        peaks(abs(h.torque), 226, 48),
        peaks(tr.demand[:, [first, first + 5, first + 6]], 214, 78),
    ]


def linearize(exp, parent, case):
    steps = np.r_[np.full(len(cup.ARM), 0.38), np.full(10, 0.22)]
    center = response(exp, parent, case, np.zeros(cup.SIZE))
    derivative = []
    for axis, size in zip(np.diag(steps), steps, strict=True):
        high = response(exp, parent, case, axis)
        low = response(exp, parent, case, -axis)
        derivative.append((high - low) / (2 * size))
    return center, np.stack(derivative)


def train_kernel(sensors, errors, poses, *, extra=False):
    count = 8192 if extra else 4096
    cases = calibration()
    if extra:
        cases = (*cases, *wrist.sequence(4926701, 2048))
    if (
        sensors.shape != (count, cup.READOUT, 3)
        or sensors.dtype != np.uint16
        or (sensors > [400, 400, 50]).any()
    ):
        raise ValueError(f"Expected {count} quantized pressure traces")
    if errors.shape != (count, 2) or not np.isfinite(errors).all():
        raise ValueError("Expected paired signed release errors")
    observations = np.array(
        [
            cup.observation(wrist.inputs(c), c[1], x)
            for c, x in zip(cases, sensors, strict=True)
        ]
    )
    if (
        poses.shape != (count, 12, 15)
        or poses.dtype != np.int32
        or (np.abs(poses.astype(float)) > 1e7).any()
    ):
        raise ValueError("Expected quantized joint histories")
    trend = np.linalg.lstsq(
        cup.pose_context(observations), poses.reshape(count, 180) * 1e-6, rcond=1e-8
    )[0]
    x = cup.regressors(observations, poses, sensors, trend)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), cup.FLOOR)
    z = cup.normalize(x, mu, sd)
    lengths = (z * z).sum(1)
    matrix = z @ z.T
    matrix -= 0.5 * (lengths[:, None] + lengths[None, :])
    matrix /= cup.WIDTH
    np.exp(matrix, out=matrix)
    matrix.flat[:: len(matrix) + 1] += 0.006
    weights = np.linalg.solve(matrix, errors)
    return dict(
        mu=mu, sd=sd, trend=trend, features=z.astype(np.float32), weights=weights
    )


def trials(suite):
    if suite == "close":
        rng = np.random.default_rng(6725010)
        for i, (_, left, t, f) in enumerate(wrist.sequence(6725011, 512)):
            t["spot"]["distance"] = 2.0 if i < 512 else float(rng.uniform(2, 2.6))
            yield "high", left, t, f
    elif suite == "recheck":
        cases = list(trials("confirm"))
        for index in (99, 312, 781):
            style, _, t, _ = cases[index]
            for i in range(16):
                trial = t if i == 0 else dict(t, noise_seed=6032000 + index * 16 + i)
                for left in (False, True):
                    for f in (2, 4):
                        yield style, left, trial, f
    elif suite == "confirm":
        yield from wrist.sequence(6387739, 512)
    elif suite == "new":
        yield from wrist.sequence(5936001, 512)
    elif suite == "tuning":
        yield from wrist.sequence(3874465, 224)
    else:
        yield from wrist.trials(suite)


def baseline(exp, parent, case):
    style, left, t, f = case
    distance = t["spot"]["distance"]
    action = parent.bind(style, distance, t["delay"], left, protect=True)
    offset = cup.load_pulses(cup.load_settings(style, distance) @ parent.load)
    r, tr, hand = exp.run(
        case, action, net=True, finger_offset=offset, support=style == "direct"
    )
    describe(r, tr, hand, t, f)
    return r, tr, hand


def evaluate(exp, parent, policy, case, mode):
    if mode == "support":
        return baseline(exp, parent, case)
    offsets = wrist.inputs(case) @ policy.load
    if mode == "insert":
        offsets = np.zeros(cup.SIZE)
    correction = {
        "cup": policy.correct,
        "steady": policy.correct,
        "feedback": policy.feedback,
    }.get(mode)
    return run(
        exp,
        parent,
        case,
        offsets,
        correction=correction,
        net=True,
        steady=mode == "steady",
    )


def record(case, i, result):
    style, left, t, f = case
    return dict(index=i, style=style, left=left, trial=t, substeps=f, result=result)


def schedule(b, j):
    """Optimize a local contact model. Offsets and perturbations are in mrad."""
    from scipy.optimize import minimize

    if (
        b.shape != (96, 440)
        or j.shape != (96, cup.SIZE, 440)
        or not np.isfinite(b).all()
        or not np.isfinite(j).all()
    ):
        raise ValueError("Missing central differences")
    x = np.array([wrist.inputs(c) for c in response_cases()])
    load, smoothing, slip, force, aim = 26, 0.006, 0.6, 2, 0.35
    scale = np.r_[
        [7, 5, 0.4, 0.35, 2.5, 0.22, 1.4, 2, 3, 1, 0.08, 0.012, 0.10, 0.015],
        np.full(96, force),
        np.full(96, 0.052),
        np.full(234, 0.014),
    ]
    n, d = x.shape
    size = j.shape[1]
    limit = np.r_[np.full(32, 9.0), np.full(10, 5.0)]
    reg = smoothing * np.r_[np.full(13, 0.95), np.full(19, 1.3), np.full(10, 2)]

    def objective(flat):
        params = flat.reshape(d, size)
        u = x @ params
        delta = np.einsum("nk,nkf->nf", u, j)
        r = b + delta
        # Scalar release, contact, stance and actuator costs. Keep the release
        # direction, entry angle, spin and timing close to the nominal shot.
        delta[:, :2] += aim * b[:, :2]
        delta[:, 4] = np.maximum(r[:, 4] - load, 0)
        delta[:, 5] += slip
        delta[:, 6] = np.minimum(r[:, 6] - np.minimum(16, b[:, 6]), 0)
        delta[:, 8] = np.minimum(r[:, 8] - np.minimum(50, b[:, 8]), 0)
        delta[:, 9] = np.minimum(r[:, 9] - np.minimum(2, b[:, 9]), 0)
        delta[:, 10] = np.maximum(r[:, 10] - 1.35, 0)
        delta[:, 11] = np.maximum(r[:, 11] - 0.955, 0)
        delta[:, 12] = np.maximum(delta[:, 12], 0)
        delta[:, 13] = np.maximum(r[:, 13] - 0.92, 0)
        # Time-resolved excess force, finger torque and arm demand.
        delta[:, 14:110] = np.maximum(r[:, 14:110] - load, 0)
        delta[:, 110:206] = np.maximum(r[:, 110:206] - 1.34, 0)
        delta[:, 206:] = np.maximum(r[:, 206:] - 0.955, 0)
        penalty = np.sign(u) * np.maximum(abs(u) - limit, 0)
        loss = (
            ((delta / scale) ** 2).sum() / n
            + (reg * params**2).sum()
            + 0.2 * (penalty**2).sum() / n
        )
        grad = (
            x.T @ (np.einsum("nf,nkf->nk", delta / scale**2, j) + 0.2 * penalty) / n
            + reg * params
        )
        return loss, 2 * grad.ravel()

    result = minimize(
        objective,
        np.zeros(d * size),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 650, "ftol": 1e-10, "maxcor": 25},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(d, size).round(6)


# High demand on shooting shoulder and wrist axes, then a uniform slice.
# Indices 448 and above are in the original wrist protection set.
LIMIT_CASES = (
    # Wrist pitch, wrist yaw, shoulder and additional extreme cases.
    15,
    236,
    38,
    69,
    368,
    79,
    463,
    474,
    80,
    86,
    44,
    67,
    162,
    351,
    489,
    467,
    448,
    112,
    83,
    76,
    40,
    19,
    482,
    187,
    464,
    456,
    452,
    197,
    173,
    459,
    103,
    465,
    450,
    449,
    372,
    458,
    484,
    12,
    50,
    4,
    460,
    118,
    90,
    *range(2, 371, 23),
)
LIMIT_AXES = tuple(
    i
    for i, (motor, center, _) in enumerate(cup.PULSES + cup.PROTECTION)
    if 220 <= center <= 274 and motor in (22, 23, 25, 27, 28)
)


def guard_cases():
    cases = list(trials("tuning")) + [c for _, c in wrist.protection_cases()]
    return [cases[i] for i in LIMIT_CASES]


def guard_response(exp, policy, c, delta):
    def adjust(*args):
        return policy.feedback(*args) + delta

    _, left, t, f = c
    r, tr, _ = run(
        exp, policy.parent, c, wrist.inputs(c) @ policy.load, correction=adjust
    )
    start = (t["delay"] + 214) * f
    s = 15 if left else 22
    demand = tr.demand[start : start + 70 * f, s : s + 7].reshape(70, f, 7).max(1)
    return np.r_[
        r["free_forward_mm"],
        r["free_lateral_mm"] * (-1 if left else 1),
        r["free_entry_deg"],
        r["backspin_rad_s"],
        r["peak_digit_n"],
        r["slip"]["through_release_mm"],
        r["min_foot_load_n"],
        r["release_ms"],
        r["dual_ms"],
        r["weaker_n"],
        max(r["finger_peak_nm"]),
        r["foot_slip_mm"],
        r["speed_fraction"],
        demand[:, [0, 1, 3, 5, 6]].ravel(),
    ]


def guard_rows(exp, policy, c):
    size = len(cup.PULSES) + len(cup.PROTECTION)
    delta = np.eye(size)[list(LIMIT_AXES)] * 0.46

    def at(v):
        return guard_response(exp, policy, c, v)

    return at(np.zeros(size)), np.stack([(at(v) - at(-v)) / 0.92 for v in delta])


def guard(b, j):
    from scipy.optimize import minimize

    if (
        b.shape != (60, 363)
        or j.shape != (60, len(LIMIT_AXES), 363)
        or not np.isfinite(b).all()
        or not np.isfinite(j).all()
    ):
        raise ValueError("Expected 60 complete actuator response rows")
    x = np.array([wrist.inputs(c) for c in guard_cases()])
    level, tol, reg, flight = 0.952, 0.011, 0.035, 2.0
    n, d = x.shape
    k = j.shape[1]
    scale = np.r_[
        [
            flight,
            flight * 0.6,
            0.16,
            0.18,
            1.2,
            0.19,
            1.4,
            1.0,
            2.0,
            1.0,
            0.08,
            0.18,
            0.012,
        ],
        np.full(350, tol),
    ]

    def objective(flat):
        w = flat.reshape(d, k)
        u = x @ w
        delta = np.einsum("nk,nkf->nf", u, j)
        pred = b + delta
        delta[:, 4] = np.maximum(delta[:, 4], 0)
        delta[:, 5] = np.maximum(delta[:, 5], 0)
        delta[:, 6] = np.minimum(pred[:, 6] - np.minimum(16, b[:, 6]), 0)
        delta[:, 8:10] = np.minimum(delta[:, 8:10], 0)
        delta[:, 10] = np.maximum(pred[:, 10] - 1.49, 0)
        delta[:, 11] = np.maximum(delta[:, 11], 0)
        delta[:, 12] = np.maximum(pred[:, 12] - 0.91, 0)
        delta[:, 13:] = np.maximum(pred[:, 13:] - level, 0)
        exceed = np.maximum(abs(u) - 5, 0) * np.sign(u)
        cost = (
            ((delta / scale) ** 2).sum() / n
            + reg * (w**2).sum()
            + 0.5 * (exceed**2).sum() / n
        )
        grad = (
            x.T @ (np.einsum("nf,nkf->nk", delta / scale**2, j) + 0.5 * exceed) / n
            + reg * w
        )
        return cost, 2 * grad.ravel()

    result = minimize(
        objective,
        np.zeros(d * k),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 800, "ftol": 1e-10, "maxcor": 25},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = np.zeros((d, len(cup.PULSES) + len(cup.PROTECTION)))
    weights[:, list(LIMIT_AXES)] = result.x.reshape(d, k).round(6)
    return weights


def checked(path, wrist_path):
    with np.load(path, allow_pickle=False) as data:
        if data["wrist"].item() != file_sha256(wrist_path):
            raise ValueError("Wrist model differs from cup calibration")
        return dict(data)


def load_policy(exp, wrist_path, path):
    parent = wrist.WristPolicy(wrist.read_checked(wrist_path, exp))
    return cup.CupPolicy(parent, checked(path, wrist_path))


def collect(exp, parent, wrist_path, output):
    center, jac = map(
        np.stack,
        zip(*(linearize(exp, parent, c) for c in response_cases()), strict=True),
    )
    load = schedule(center, jac)
    data = []
    for i, c in enumerate(calibration()):
        data.append(sample(exp, parent, c, wrist.inputs(c) @ load))
        if i % 128 == 127:
            print(f"Collected {i + 1} pressure traces", flush=True)
    sensors, errors, poses = map(np.stack, zip(*data, strict=True))
    kernel = train_kernel(sensors, errors, poses)
    policy = cup.CupPolicy(
        parent,
        dict(
            **kernel,
            load=load,
            guard=np.zeros((13, len(cup.PULSES) + len(cup.PROTECTION))),
        ),
    )
    reference, gradient = map(
        np.stack, zip(*(guard_rows(exp, policy, c) for c in guard_cases()), strict=True)
    )
    with output.open("xb") as f:
        np.savez_compressed(
            f,
            reference=reference,
            gradient=gradient,
            center=center,
            jac=jac,
            sensors=sensors,
            errors=errors,
            poses=poses,
            wrist=file_sha256(wrist_path),
            load=load,
        )


def train(path, wrist_path, output):
    data = checked(path, wrist_path)
    load = schedule(data["center"], data["jac"])
    if not np.array_equal(load, data["load"]):
        raise ValueError("Refitted schedule differs from the sensor rollouts")
    model = train_kernel(data["sensors"], data["errors"], data["poses"])
    model["guard"] = guard(data["reference"], data["gradient"])
    with output.open("xb") as f:
        np.savez_compressed(f, **model, load=load, wrist=data["wrist"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "models", "queue", "wrist", "output"):
        parser.add_argument(name, type=Path)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--collect", action="store_true")
    stage.add_argument("--fit", type=Path, metavar="CALIBRATION")
    stage.add_argument("--evaluate", type=Path, metavar="POLICY")
    parser.add_argument(
        "--mode",
        choices=("support", "insert", "schedule", "feedback", "cup", "steady"),
        default="cup",
    )
    parser.add_argument(
        "--suite",
        choices=(
            "new",
            "confirm",
            "close",
            "recheck",
            "tuning",
            "spots",
            "delay",
            "unseen",
            "far",
            "load",
            "stance",
            "repeat",
        ),
        default="new",
    )
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    if args.index is not None and args.evaluate is None:
        parser.error("--index requires --evaluate")
    exp = wrist.Experiment(args.bundle, args.models, args.queue)
    parent = wrist.WristPolicy(wrist.read_checked(args.wrist, exp))
    if args.collect:
        collect(exp, parent, args.wrist, args.output)
    elif args.fit:
        train(args.fit, args.wrist, args.output)
    else:
        policy = cup.CupPolicy(parent, checked(args.evaluate, args.wrist))
        cases = list(trials(args.suite))
        selection = range(len(cases))
        if args.index is not None:
            if args.index not in selection:
                parser.error("Index outside the selected suite")
            selection = [args.index]
        with args.output.open("x") as f:
            for i in selection:
                r, _, _ = evaluate(exp, parent, policy, cases[i], args.mode)
                print(
                    json.dumps(record(cases[i], i, r), allow_nan=False),
                    file=f,
                    flush=True,
                )


if __name__ == "__main__":
    main()
