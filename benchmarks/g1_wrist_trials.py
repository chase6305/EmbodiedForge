"""Real G1 pickups for learning when the wrist plates approach the ball.

Keep the original training shards intact. Additional families vary the
reset, drive and queue together. Only the 45 measured encoder means may
be used for inference. Clearances are labels computed by MuJoCo.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import g1_distal_stress as stress
import g1_distal_trials as regular
import g1_support_sensors as sensors
import mujoco as mj
import numpy as np
from g1_arm_handoff import TRAIN, training_reset
from g1_ball_trials import SHOTS, delayed_lift
from g1_lift_storage import verify_samples, write_trials
from g1_rise_cases import Trial
from mujoco import rollout

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.adaptive_fit import _initial
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.hand_geometry import PATCHES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

# The first four groups fit the predictor, in this order. The final two
# contribute only to the arm trajectory and the later encoder calibration.
TRAINING = {
    "extra": ((0, 1536),),
    "normal": ((0, 2048), (2560, 8960)),
    "stress": tuple(
        (i * stress.PROFILES, (i + 1) * stress.PROFILES) for i in stress.TRAINING
    ),
    "regular": tuple(
        (i * regular.PER_SHARD, (i + 1) * regular.PER_SHARD) for i in TRAIN
    ),
    "hard": ((0, 1024),),
    "tight": ((0, 768),),
}
DEVELOPMENT = {
    "normal": ((2048, 2560),),
    "extra": ((1536, 1920),),
    "hard": ((1024, 1280),),
    "tight": ((768, 1024),),
}
FOCUSED = ("normal", "extra", "hard", "tight")
ROW = np.dtype(
    [("angles", "<i4", (grip.WRIST.width,)), ("gap", "<f8"), ("guard", "<f8")]
)
KIND = "g1-wrist-pickup"


def profiles(kind, *, development=False):
    table = DEVELOPMENT if development else TRAINING
    return tuple(i for lo, hi in table[kind] for i in range(lo, hi))


def reset(kind, index, *, development=False):
    table = DEVELOPMENT if development else TRAINING
    if type(index) is not int or not any(
        lo <= index < hi for lo, hi in table.get(kind, ())
    ):
        raise ValueError("Unexpected wrist profile or split")
    if kind not in FOCUSED:
        return training_reset(kind, index)
    origin = {"normal": 6720512, "extra": 5504000, "hard": 7334851, "tight": 8816551}
    source = stress if kind == "extra" else regular
    rows, sigma, seed = source.reset(origin[kind] + index)
    key = {
        "normal": (2026122807, 3),
        "extra": (2026122807, 2),
        "hard": (2026122811, 4),
        "tight": (2026122816, 4),
    }[kind]
    rng = np.random.default_rng([key[0], index, key[1]])
    u = rng.uniform(size=(len(rows), 3))
    dyn = rows["dynamic"][0].copy()
    if kind in ("normal", "extra"):
        pos = np.array([-3.0, 0.25, -2.0]) + u * np.array([1.85, 1.22, 1.6])
        pos[::4] = np.array([-3.0, -0.2, -2.0]) + u[::4] * np.array([2.6, 2.2, 2.45])
        pos[1::4] = np.array([-3.0, 0.4, -2.0]) + u[1::4] * np.array([1.0, 0.65, 1.1])
        delays = [7, 8, 9, 10, 10, 10]
        if kind == "normal":
            pos[2::4] = np.array([-2.6, -1.35, -2.0]) + u[2::4] * np.array(
                [2.55, 1.95, 1.5]
            )
            pos[3::4] = np.array([-3.0, -0.1, -2.0]) + u[3::4] * np.array(
                [2.2, 1.6, 1.22]
            )
            delays = [4, 5, 6, *delays]
        lag = rng.choice(delays, size=len(rows))
    else:
        lag = rng.choice([5, 6, 7, 8, 8, 9, 10, 10, 10], size=len(rows))
        dyn[0] = rng.uniform(0.624, 0.630)
        if kind == "hard":
            pos = np.array([-3.0, 0.05, -2.0]) + u * np.array([1.36, 0.94, 0.67])
            pos[::3] = np.array([-2.88, 0.28, -2.0]) + u[::3] * np.array(
                [0.85, 0.52, 0.29]
            )
            dyn[2] = rng.uniform(1.016, 1.030)
        else:
            pos = np.array([-2.87, 0.17, -1.98]) + u * np.array([2.7, 1.25, 1.33])
            pos[::3] = np.array([-2.16, 0.45, -1.9]) + u[::3] * np.array(
                [2.6, 0.91, 1.7]
            )
            dyn[2] = rng.uniform(1.009, 1.030)
            dyn[3] = rng.uniform(1.008, 1.030)
            dyn[4] = rng.uniform(0.99, 1.0)
            dyn[5] = rng.uniform(0.975, 0.995)
    return Trial(pos * 0.001, lag, rows["target"], sigma, seed, dyn, rows["shift"][0])


def parent(folder):
    actor = Deployment(folder / "deploy")
    if (
        actor.wrist_feedback is not None
        or actor.support_window != grip.PREPARED_SUPPORT
        or actor.manifest["checkpoint_sha256"]
        != file_sha256(folder / "train/checkpoint.json")
    ):
        raise ValueError("Expected the original calibrated two-stage pickup")
    return actor


def measure(source, actor, trial):
    support = grip.PREPARED_SUPPORT
    model = sensors.instrumented_profile(
        source, trial.dynamics, trial.shift[0], trial.shift[1:]
    )
    initial, base = _initial(model, trial.positions)
    lag = trial.delay
    commands = base[np.maximum(0, np.arange(support.readout)[None, :] - lag[:, None])]
    sim = mj.MjData(model)

    def read(path, window):
        return grip.measure(
            path[:, :, 8:37],
            first_step=1,
            sigma=trial.sigma,
            seed=deepcopy(trial.seed),
            windows=window.windows,
        )

    first = read(rollout.rollout(model, sim, initial, commands)[0], support)
    delta = np.stack([actor.support_action(a) for a in first])
    commands = delayed_lift(base, lag, None, support=delta[:, :, 12:])[
        :, : grip.LIFT.start + lag.max()
    ]
    path, raw = rollout.rollout(model, sim, initial, commands)
    angles = read(path, grip.WRIST)
    if not np.array_equal(angles[:, : support.width], first):
        raise ArithmeticError("Prepared support changed its measurements")
    # Sensor reports are contemporaneous with the incoming state.
    j = np.arange(len(lag))[:, None]
    t = np.arange(grip.LIFT.start)[None, :] + lag[:, None]
    state = np.concatenate([initial[:, None], path[:, :-1]], axis=1)
    row = np.empty(SHOTS, dtype=ROW)
    row["gap"] = sensors.housing_gap_mm(model, state[j, t], raw[j, t]).min((1, 2))
    row["guard"] = sensors.patch_forces(raw[j, t])[..., len(PATCHES) :].max((1, 2, 3))
    row["angles"] = np.rint(angles / grip.RESOLUTION_RAD)
    if (
        not np.array_equal(row["angles"] * grip.RESOLUTION_RAD, angles)
        or not np.isfinite(row["gap"]).all()
        or not np.isfinite(row["guard"]).all()
        or np.any((row["gap"] < -1.0e-6) & (row["guard"] <= 0))
    ):
        raise ArithmeticError("Invalid pickup reading or unreported housing contact")
    return row


def provenance(actor, kind, development):
    return dict(
        kind=KIND,
        source=kind,
        development=development,
        profiles=len(profiles(kind, development=development)),
        shots_per_profile=SHOTS,
        policy_sha256=actor.manifest["policy_sha256"],
        court_sha256=actor.manifest["court_sha256"],
        mujoco=mj.__version__,
        producer_sha256=file_sha256(Path(__file__)),
    )


def load(folder, actor, kind, *, development=False):
    meta = json.loads((folder / (kind + ".json")).read_bytes())
    digest = meta.pop("sha256")
    path = folder / (kind + ".npy")
    if meta != provenance(actor, kind, development):
        raise ValueError("Wrist data has a different teacher or split")
    verify_samples(path, digest)
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if rows.dtype != ROW or rows.shape != (meta["profiles"], SHOTS):
        raise ValueError("Incomplete wrist data")
    return rows, digest


def collect(initial, output, *, workers=1, development=False):
    actor = parent(initial)
    source = initial / "deploy/court.xml"
    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for kind in DEVELOPMENT if development else TRAINING:
            marker = output / (kind + ".json")
            if marker.is_file():
                load(output, actor, kind, development=development)
                continue
            indices = profiles(kind, development=development)

            def run(i, group=kind):
                return measure(source, actor, reset(group, i, development=development))

            def batches(order=indices, worker=run, group=kind):
                for j in range(0, len(order), 64):
                    batch = np.stack(list(pool.map(worker, order[j : j + 64])))
                    if j % 512 == 0:
                        print(group, j, len(order), flush=True)
                    yield batch

            digest = write_trials(
                output / (kind + ".npy"), ROW, (len(indices), SHOTS), batches()
            )
            write_json(
                marker, dict(**provenance(actor, kind, development), sha256=digest)
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    collect(**vars(parser.parse_args()))
