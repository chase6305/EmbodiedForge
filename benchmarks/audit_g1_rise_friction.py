"""Hold each reset and solver clock fixed when comparing friction in the lift.

Use one target per reset. The early support and lift see only encoders so
using all three targets would count identical motions three times. Recover
unprojected force demand directly from the solver rows as an independent
cross-check for the optional differentiable friction objective.
"""

import argparse
import json
from pathlib import Path

import g1_rise_cases as cases
import mujoco as mj
import numpy as np
from audit_g1_pad_friction import EPS_N, NEAR_LIMIT, resolve
from g1_lift_storage import verify_samples, write_array
from g1_prepared_support import load_prepared
from g1_support_sensors import TIPS, patch_forces

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.finger_loads import LIFT, SUPPORT, THRESHOLD_N
from embodiedforge.basketball.hand_geometry import contact_name
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

START = LIFT.stop
END = grip.START
SPLIT = 190
TYPE = np.dtype(
    [
        (k, "<f8")
        for k in (
            "normal_n",
            "shear_n",
            "stick_normal_n",
            "stick_required_n",
            "utilization",
            "speed_mm_s",
            "signed_power_w",
        )
    ]
)


def measure(model, lag, u, x, expected, factor):
    if (
        model.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC
        or model.opt.timestep != DT / factor
        or model.opt.impratio != 1.0
    ):
        raise ValueError("Expected isotropic elliptic G1 pad contacts")
    tips = {
        model.geom(contact_name(s, p)).id: (i, j)
        for i, s in enumerate(SIDES)
        for j, p in enumerate(SUPPORT)
    }
    ball = model.geom("ball").id
    data = mj.MjData(model)
    times = np.arange((START + lag) * factor, (END + lag) * factor)
    result = np.zeros((len(times), len(SIDES), len(SUPPORT)), TYPE)
    wrench = np.empty(6)
    for k, t in enumerate(times):
        data.qpos[:] = x[t - 1, 1 : 1 + model.nq]
        data.qvel[:] = x[t - 1, 1 + model.nq :]
        data.ctrl[:] = u[t // factor]
        mj.mj_forward(model, data)
        if data.warning.number.any():
            raise ArithmeticError("Unstable reconstruction of contact forces")
        accel = np.empty(data.nefc)
        mj.mj_mulJacVec(model, data, accel, data.qacc)
        trial = (data.efc_aref - accel) * data.efc_D
        for i, c in enumerate(data.contact):
            other = sum(c.geom) - ball
            row = c.efc_address
            if row < 0 or ball not in c.geom or other not in tips:
                continue
            mj.mj_contactForce(model, data, i, wrench)
            if wrench[0] <= EPS_N:
                continue
            key = (k, *tips[other])
            if result[key]["normal_n"] or c.dim != 3 or c.friction[0] != c.friction[1]:
                raise ValueError("Unexpected distal contact multiplicity or cone")
            axes = slice(row + 1, row + 3)
            shear = wrench[1:3]
            frac, speed, power = resolve(
                wrench[0], shear, c.friction[:2], data.efc_vel[axes]
            )
            need = float(np.linalg.norm(trial[axes] / c.friction[:2]))
            if abs(frac * wrench[0] - min(wrench[0], need)) > 1e-5:
                raise ArithmeticError("Different projected and native shear force")
            result[key] = (
                wrench[0],
                np.linalg.norm(shear),
                trial[row],
                need,
                frac,
                speed,
                power,
            )
    np.testing.assert_allclose(
        result["normal_n"], expected[times], atol=1e-5, rtol=1e-6
    )
    return result


def matched(source, weights, profile, factor, *, observer=None):
    trial = cases.centered(profile)
    slot = profile % 3
    outputs = []
    for model, lag, u, x, s in cases.replay_prepared(
        source, trial, [slot], weights, factor=factor
    ):
        delay = int(lag[0])
        view = patch_forces(s[0])[..., TIPS]
        a = measure(model, delay, u[0], x[0], view, factor)
        if observer:
            t = np.arange((START + delay) * factor, (END + delay) * factor)
            observer(model, x[0, t - 1], u[0, t // factor], s[0, t], a)
        outputs.append(a)
    return np.stack(outputs, axis=1)


def per_pad(block, factor):
    n = block["normal_n"]
    active = n > THRESHOLD_N
    near = active & (block["utilization"] >= NEAR_LIMIT)
    dt = DT * 1000 / factor
    return dict(
        loaded_ms=active.sum(0) * dt,
        limited_ms=near.sum(0) * dt,
        travel_mm=(block["speed_mm_s"] * active).sum(0) * DT / factor,
        limited_mm=(block["speed_mm_s"] * near).sum(0) * DT / factor,
        impulse_mns=(n * active).sum(0) * dt,
        limited_mns=(n * near).sum(0) * dt,
    )


def summary(blocks, full=False):
    values = [per_pad(a if full else a[: (SPLIT - START) * f], f) for a, f in blocks]
    result = []
    for j in range(blocks[0][0].shape[1]):

        def get(key, j=j):
            return np.stack([m[key][j] for m in values])

        force = get("impulse_mns")
        near = get("limited_mns")
        loaded = get("loaded_ms")
        limit = get("limited_ms")
        if np.any(force.sum((1, 2)) <= 0):
            raise ArithmeticError("No loaded pads in the lift")
        result.append(
            dict(
                nominal={k: v[j].tolist() for k, v in values[0].items()},
                mean={k: get(k).mean(axis=0).tolist() for k in values[0]},
                always_limited=((loaded == limit) & (loaded > 0)).sum(axis=0).tolist(),
                no_support=(loaded == 0).sum(axis=0).tolist(),
                near_load_fraction=float(near.sum() / force.sum()),
                max_travel_mm=float(get("travel_mm").max()),
                max_limited_mm=float(get("limited_mm").max()),
            )
        )
    return result


def load(initial, folders):
    source = initial / "deploy/court.xml"
    train = json.loads((initial / "train/run.json").read_bytes())
    updates = []
    hashes = []
    for path in folders:
        (_, w), params = load_prepared(path, source, train["lift_sha256"])
        if (
            params["teacher_policy_sha256"]
            != file_sha256(initial / "deploy/policy.onnx")
            or params["pairs_sha256"] != train["pairs_sha256"]
        ):
            raise ValueError("Different training observations or teacher")
        updates.append(w)
        hashes.append(file_sha256(path / "run.json"))
    return source, updates, hashes


def audit(initial, output, updates):
    source, weights, hashes = load(initial, updates)
    if len(hashes) < 2 or len(set(hashes)) != len(hashes):
        raise ValueError("Expected different fitted pickups")
    samples = []
    descriptions = []
    offset = 0
    for profile in range(21):
        for factor in (1, 2, 4):
            a = matched(source, weights, profile, factor)
            samples.append((a, factor))
            descriptions.append(
                dict(
                    profile=profile,
                    substeps=factor,
                    slot=profile % 3,
                    start=offset,
                    stop=offset + len(a),
                )
            )
            offset += len(a)
        if profile % 5 == 0:
            print("Resets", profile + 1, flush=True)
    stats = summary(samples)
    last = summary(samples, full=True)
    if hashes != load(initial, updates)[2]:
        raise ValueError("Changed inputs during grip replay")
    output.mkdir(parents=True, exist_ok=False)
    sha = write_array(output / "readings.npy", np.concatenate([a for a, _ in samples]))
    verify_samples(output / "readings.npy", sha)
    write_json(
        output / "run.json",
        dict(
            kind="g1-rise-friction",
            development=True,
            population="center",
            dt=DT,
            mujoco=mj.__version__,
            start=START,
            split=SPLIT,
            stop=END,
            threshold_n=THRESHOLD_N,
            near_limit=NEAR_LIMIT,
            tips=SUPPORT,
            hands=SIDES,
            cases=descriptions,
            update_hashes=hashes,
            readings_sha256=sha,
            teacher_policy_sha256=file_sha256(source.parent / "policy.onnx"),
            court_sha256=file_sha256(source),
            first=stats,
            full=last,
        ),
    )
    for row in stats:
        print(row["near_load_fraction"], row["always_limited"], row["max_travel_mm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("updates", type=Path, nargs="+")
    audit(**vars(parser.parse_args()))
