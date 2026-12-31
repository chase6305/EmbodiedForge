"""Additional training shots for the fine-clock G1 release calibration.

Use fresh offsets, jitter, delays and targets on training contact models.
Exposure to all queue delays and the interior of the range complements
the original corner samples. No development or held-out profile is used.
"""

from concurrent.futures import ThreadPoolExecutor

import g1_fine_grip_cases as cases
import g1_substep_trials as trials
import numpy as np
from g1_lift_storage import bundle_identity, verify_samples, write_array
from g1_pad_trials import OFFSET

from embodiedforge.basketball.deploy import Deployment
from embodiedforge.runtime.artifacts import write_json

SHOTS = trials.SHOTS
SEED = 2026122982


def choose(keys, v):
    if v.shape != (len(keys), SHOTS) or any(
        k[2] not in ("train", "development") for k in keys
    ):
        raise ValueError("Unexpected training grid")
    selected = []
    for clock in (2, 4):
        ok = np.array([k[2] == "train" and k[-1] == clock for k in keys])

        def add(rank, n, ok=ok):
            for i in np.argsort(np.where(ok, rank, np.inf), kind="stable"):
                if not ok[i]:
                    break
                if int(i) in selected:
                    continue
                selected.append(int(i))
                n -= 1
                if n == 0:
                    return
            raise ValueError("Not enough distinct training profiles")

        # Select four complementary groups, not individual held-out failures.
        add(v["swept_mm"].min(1), 42)
        add(-np.percentile(v["error_mm"], 90, axis=1), 26)
        add(-v["error_mm"].max(1), 24)
        add(np.random.default_rng([SEED, clock]).uniform(size=len(keys)), 36)
    return [keys[i] for i in selected]


def reset(key):
    _, _, split, _, i, f = key
    if split != "train" or f not in (2, 4):
        raise ValueError("Expected a training profile")
    trial = cases.trial(key)
    rng = np.random.default_rng([SEED, f, i])
    offset = rng.uniform(-1.0, 1.0, (SHOTS, 3)) * OFFSET
    # Mix interior displacements and large axial disturbances.
    offset[::3] = (
        np.sign(offset[::3]) * rng.uniform(0.775, 1.0, offset[::3].shape) * OFFSET
    )
    lag = rng.permutation(np.arange(SHOTS) % 11)
    target = rng.uniform([1.968, -0.0745], [3.238, 0.0745], (SHOTS, 2))
    target[1::3, 0] = rng.choice([2.0, 2.60, 3.20], len(target[1::3])) + rng.uniform(
        -0.026, 0.026, len(target[1::3])
    )
    target[2::3, 1] = np.sign(target[2::3, 1]) * rng.uniform(
        0.050, 0.0745, len(target[2::3])
    )
    return (
        trial,
        offset,
        lag,
        target,
        float(rng.uniform(0.000145, 0.000231)),
        int(rng.integers(0, 2**31 - 1)),
    )


def collect(xml, actor, key):
    f = key[-1]
    trial, pos, lag, target, sigma, seed = reset(key)
    m = trials.trial_model(xml, trials.unpack(trial.dynamics), trial.shift)
    x, u = trials._initial(m, pos)
    m.opt.timestep = trials.DT / f
    angles, state = trials.deployed_lift(
        m, x, u, lag, actor, sigma=sigma, seed=seed, substeps=f
    )
    ctrl = np.stack([actor(v) for v in np.column_stack((target, angles))])
    r = np.empty(SHOTS, dtype=trials.LAUNCH_FORMAT)
    for name, a in [
        ("dynamic", trial.dynamics),
        ("shift", trial.shift),
        ("offset", pos),
        ("lag", lag),
        ("target", target),
        ("angles", angles),
    ]:
        r[name] = a
    trials.measure(m, state, ctrl, f, r)
    if not np.isfinite(r.view(np.float64)).all():
        raise ArithmeticError("Invalid calibration shot")
    return r


def generate(path, bundle, schedule, workers):
    if type(workers) is not int or workers < 1 or not schedule:
        raise ValueError("Expected a positive worker count and training samples")
    start = bundle_identity(bundle)
    path.mkdir(exist_ok=False, parents=True)
    actor = Deployment(bundle)

    def run(key):
        return collect(bundle / "court.xml", actor, key)

    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, a in enumerate(pool.map(run, schedule), 1):
            rows.append(a)
            if not i % 32:
                print("additional", i, len(schedule), flush=True)
    r = np.stack(rows)
    if start != bundle_identity(bundle):
        raise ValueError("Source changed during calibration")
    sha = write_array(path / "launch.npy", r)
    write_json(
        path / "run.json", dict(seed=SEED, source=start, cases=schedule, sha256=sha)
    )
    return r


def load(path, bundle, keys):
    doc = cases.read(path / "run.json")
    schedule = [tuple(k) for k in doc["cases"]]
    allowed = set(map(tuple, keys))
    if (
        doc["seed"] != SEED
        or doc["source"] != bundle_identity(bundle)
        or len(set(schedule)) != len(schedule)
        or not schedule
        or any(k[2] != "train" or k not in allowed for k in schedule)
    ):
        raise ValueError("Invalid training cohort")
    verify_samples(path / "launch.npy", doc["sha256"])
    r = np.load(path / "launch.npy", allow_pickle=False, mmap_mode="r")
    if r.shape != (len(schedule), SHOTS) or r.dtype != trials.LAUNCH_FORMAT:
        raise ValueError("Incomplete calibration cohort")
    for k, x in zip(schedule, r, strict=True):
        t, p, d, u, _, _ = reset(k)
        for field, array in [
            ("shift", t.shift),
            ("dynamic", t.dynamics),
            ("lag", d),
            ("offset", p),
            ("target", u),
        ]:
            np.testing.assert_array_equal(
                x[field], np.broadcast_to(array, x[field].shape)
            )
    return r


def relabel(bundle, previous, keys, launch, workers):
    """Reuse a launch state only if all three pre-launch ONNX outputs agree.

    A new release generally has a new checkpoint digest in the other graphs.
    Compare actual windowed commands at every recorded input, then roll out
    the final window again. The prediction targets are measured simulator
    results and use the same integration factor as the original capture.
    """
    from g1_substep_release import commands

    if (
        type(workers) is not int
        or workers < 1
        or launch.shape != (len(keys), SHOTS)
        or not keys
    ):
        raise ValueError("Invalid relabeling request")
    source = bundle_identity(bundle)
    baseline = bundle_identity(previous)
    if source["court.xml"] != baseline["court.xml"]:
        raise ValueError("Different court in the release fit")
    old = Deployment(previous)
    engine = Deployment(bundle)

    def one(pair):
        key, r = pair
        f = key[-1]
        if f not in (2, 4) or key[2] not in ("train", "development"):
            raise ValueError(
                "Only fine training and development profiles are supported"
            )
        for a in r["angles"]:
            for name, width in [
                ("support_action", 30),
                ("wrist_action", 45),
                ("early_action", 120),
            ]:
                if not np.array_equal(
                    getattr(old, name)(a[:width]), getattr(engine, name)(a[:width])
                ):
                    raise ValueError("Changed action before the captured launch")
        m = trials.trial_model(
            bundle / "court.xml", trials.unpack(r["dynamic"][0]), r["shift"][0]
        )
        m.opt.timestep = trials.DT / f
        out = r.copy()
        trials.measure(m, r["state"].copy(), commands(engine, r), f, out)
        return out

    rows = np.empty_like(launch, subok=False)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, row in enumerate(pool.map(one, zip(keys, launch, strict=True))):
            rows[i] = row
            if (i + 1) % 128 == 0:
                print("relabel", i + 1, len(keys), flush=True)
    if source != bundle_identity(bundle) or baseline != bundle_identity(previous):
        raise ValueError("Controller changed while relabeling")
    return rows
