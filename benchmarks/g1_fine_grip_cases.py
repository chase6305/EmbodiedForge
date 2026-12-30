"""Matched, whole-profile wrist clearance and finger support studies for G1.

Every reset is run through the four ONNX decisions. At each native solver
step measure the fingers, guard and visible wrist shell separately. The
swept free arc is only a screening score. Use the arena to count baskets.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import evaluate_g1_hold as hold
import g1_substep_trials as trials
import numpy as np
from fit_g1_fine_contact import read
from g1_fine_balance import CLOCKS, launch_data
from g1_lift_storage import bundle_identity, verify_samples, write_array, write_trials
from g1_rise_cases import Trial

from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

EXTENSION = (
    ("recessed", 68),
    ("undersize", 36),
    ("delayed", 70),
    ("hard", 24),
    ("normal", 16),
    ("lower", 24),
    ("extra", 16),
    ("diagonal", 12),
    ("upper", 18),
    ("high", 12),
    ("elevated", 12),
    ("raised", 8),
)
VALIDATION = (
    ("recessed", 56),
    ("delayed", 42),
    ("undersize", 32),
    ("oversize", 20),
    ("upper", 18),
    ("elevated", 22),
    ("lower", 16),
    ("high", 18),
    ("diagonal", 12),
    ("raised", 10),
    ("pressure", 10),
)
TRAIN_SEED = 2026122938
TEST_SEED = 2026122949


def sample(base, *, validation=False):
    blocked = {(k[3], k[4]) for k in base}
    result = []
    if validation:
        tag, split, seed, spec = "held", "validation", TEST_SEED, VALIDATION
    else:
        tag, split, seed, spec = "bonus", "train", TRAIN_SEED, EXTENSION
    rng = np.random.default_rng(seed)
    for kind, count in spec:
        available = [
            j for j in hold.select(split, [kind])[kind] if (kind, j) not in blocked
        ]
        chosen = sorted(map(int, rng.choice(available, count, replace=False)))
        for index in chosen:
            for factor in CLOCKS:
                result.append((tag, len(result), split, kind, index, factor))
    return result


def schedule(fine, study):
    if study == "validation":
        return sample([], validation=True)
    if study != "development":
        raise ValueError("Unknown fine grip study")
    base = [k for k, _ in launch_data(fine)]
    return base + sample(base)


def trial(key):
    _, _, split, kind, idx, _ = key
    if kind != "substep":
        return hold.draw(kind, idx, split)
    r, sigma, seed = trials.draw(idx)
    return Trial(
        r["offset"],
        r["lag"].astype(int),
        r["target"],
        sigma,
        seed,
        r["dynamic"][0],
        r["shift"][0],
    )


def summary(keys, scores):
    if scores.shape != (len(keys), trials.SHOTS) or not keys:
        raise ValueError("Missing or partial grip profile")
    out = {"all": hold.summary(scores.ravel())}
    for split in ("train", "development", "validation"):
        for f in CLOCKS:
            m = np.array([k[2] == split and k[-1] == f for k in keys])
            if m.any():
                out[f"{split}-{f}"] = hold.summary(scores[m].ravel())
    return out


def _check_ticks(fixed_ticks):
    if fixed_ticks is not None and (
        type(fixed_ticks) is not int or not 0 <= fixed_ticks <= 10
    ):
        raise ValueError("Expected a fixed motor queue of zero to ten commands")


def scan(
    bundle,
    output,
    keys,
    workers,
    *,
    save_launch=True,
    save_slip=False,
    fixed_ticks=None,
):
    """Optionally measure right-finger slip in the same native rollouts."""
    if type(workers) is not int or workers < 1 or not keys:
        raise ValueError("Expected a nonempty schedule and positive worker count")
    if len({(k[3], k[4], k[5]) for k in keys}) != len(keys):
        raise ValueError("Repeated physical profile")
    _check_ticks(fixed_ticks)
    if fixed_ticks is not None:
        from compare_g1_grip_latency import constrained

    actor = hold.Deployment(bundle)
    meshes = hold.shell.visible(None)
    identity = bundle_identity(bundle)
    begin = monotonic()
    output.mkdir(exist_ok=False, parents=True)
    clock = {} if fixed_ticks is None else dict(fixed_ticks=fixed_ticks)
    write_json(output / "selection.json", dict(source=identity, cases=keys, **clock))
    values = []
    sliding = []
    if save_slip:
        from g1_fine_slip import measure

    def one(k):
        t = trial(k)
        if fixed_ticks is not None:
            t = constrained(t, fixed_ticks)
        rep = hold.hr.simulate(bundle / "court.xml", actor, t, substeps=k[-1])
        scores = hold.hr.scores(rep, meshes=meshes)
        return scores, rep.launch, measure(rep, scores) if save_slip else None

    def batches():
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # Bound the number of finished replays retained behind a slow case.
            for first in range(0, len(keys), max(32, 8 * workers)):
                work = keys[first : first + max(32, 8 * workers)]
                for v, r, motion in pool.map(one, work):
                    values.append(v)
                    if save_slip:
                        sliding.append(motion)
                    yield r[None]
                print(
                    len(values),
                    len(keys),
                    round(monotonic() - begin, 1),
                    hold.summary(np.concatenate(values))["failures"],
                    flush=True,
                )

    launch = None
    if save_launch:
        launch = write_trials(
            output / "launch.npy",
            trials.LAUNCH_FORMAT,
            (len(keys), trials.SHOTS),
            batches(),
        )
    else:
        for _ in batches():
            pass
    if identity != bundle_identity(bundle):
        raise ValueError("Controller changed during the scan")
    a = np.stack(values)
    report = dict(
        kind="g1-fine-grip",
        simulation_only=True,
        cases=keys,
        source=identity,
        scores=write_array(output / "values.npy", a),
        launch=launch,
        summary=summary(keys, a),
        **clock,
    )
    if save_slip:
        report["slip"] = write_array(output / "slip.npy", np.stack(sliding))
    write_json(output / "run.json", report)
    return report


def load(folder, keys, identity, *, with_launch=True, fixed_ticks=None):
    _check_ticks(fixed_ticks)
    doc = read(folder / "run.json")
    _check_ticks(doc.get("fixed_ticks"))
    if (
        doc["source"] != identity
        or doc.get("fixed_ticks") != fixed_ticks
        or [tuple(s) for s in doc["cases"]] != list(keys)
        or doc["kind"] != "g1-fine-grip"
        or doc["simulation_only"] is not True
    ):
        raise ValueError("Mismatched grip study")
    verify_samples(folder / "values.npy", doc["scores"])
    x = np.load(folder / "values.npy", mmap_mode="r", allow_pickle=False)
    if fixed_ticks is not None and not np.all(x["queue"] == fixed_ticks):
        raise ValueError("Recorded motor queues do not match the fixed-delay study")
    if summary(keys, x) != doc["summary"]:
        raise ValueError("Changed grip scores")
    if not with_launch:
        return x
    if not doc["launch"]:
        raise ValueError("No launch states saved")
    verify_samples(folder / "launch.npy", doc["launch"])
    r = np.load(folder / "launch.npy", allow_pickle=False, mmap_mode="r")
    if r.shape != x.shape or r.dtype != trials.LAUNCH_FORMAT:
        raise ValueError("Invalid launch state grid")
    return x, r


def run(finger, model, output, study, workers, *, scores_only=False):
    frozen = model / "frozen.json"
    digest = file_sha256(frozen)
    if read(frozen)["deploy"] != bundle_identity(model / "deploy"):
        raise ValueError("Changed grip deployment")
    keys = schedule(finger / "finer", study)
    print("study", study, digest, len(keys))
    report = scan(model / "deploy", output, keys, workers, save_launch=not scores_only)
    if digest != file_sha256(frozen):
        raise ValueError("Frozen experiment changed during the scan")
    print(report["summary"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("finger", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--study", choices=["development", "validation"], default="development"
    )
    p.add_argument("--scores-only", action="store_true")
    run(**vars(p.parse_args()))
