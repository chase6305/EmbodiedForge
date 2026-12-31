"""Recover near shots truncated by the original normalized launch range.

Choose a bounded extension using only training lifts. Score complete native
release windows including late guide contacts, the swept free arc through the
polygonal rim, motor requests and loads on both feet. The saved deployment
uses one scalar, the existing corrected aim and the same 500 Hz observations.
--wrist-reserve also refits the release pulses in the existing arm table.
These can alter launches inside the original range. Replay full shots.
A predicted free arc is not a made basket. Score the exported ONNX separately.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from g1_ball_trials import load_trials
from g1_foot_load import instrumented_profile
from g1_lift_storage import verify_samples, write_array
from g1_pad_trials import load as load_extra
from g1_substep_corners import EPS_N, METRICS, measure
from g1_substep_trials import LAUNCH_FORMAT

from embodiedforge.basketball.adaptive import MAX_NEAR_REACH_M, NEAR_BLEND_M
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.replay import swept_clearance
from embodiedforge.basketball.scene import BALL_RADIUS, DT, GRAVITY, RIM_HEIGHT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

LIMITS_M = (0.0, 0.030, 0.045, 0.060, MAX_NEAR_REACH_M)
FIELDS = np.dtype([*METRICS.descr, ("swept_mm", "<f8")])


@torch.no_grad()
def clipped(actor, data, *, nominal=False):
    """Retain all clipped proposals, including those inside the dead band."""
    prefix = "nominal_" if nominal else ""
    for first in range(0, len(data), 96):
        batch = data[first : first + 96]
        flat = batch.reshape(-1)
        x = np.column_stack((flat["target"], flat[prefix + "angles"]))
        aim = actor.corrected_aim(torch.from_numpy(x))
        applied = actor.applied_aim(aim)
        mask = (aim[:, 0] < applied[:, 0] - 1e-9).numpy().reshape(batch.shape)
        for i, j in zip(*np.nonzero(mask), strict=True):
            row = np.zeros((), dtype=LAUNCH_FORMAT)
            for key in ("angles", "state"):
                row[key] = batch[prefix + key][i, j]
            for key in ("target", "offset", "dynamic", "lag"):
                row[key] = batch[key][i, j]
            if not nominal:
                row["shift"] = batch["shift"][i, j]
            yield first + int(i), int(j), row


def free_gap(row):
    """Use a conservative swept sphere on the descending arc near the ring."""
    t = np.arange(-60, 61) * DT
    v = row["horizontal_velocity"]
    xy = row["crossing"] - row["target"] + t[:, None] * v
    fall = np.sqrt(2 * GRAVITY * (row["apex_m"] - RIM_HEIGHT))
    z = RIM_HEIGHT - t * (fall + 0.5 * GRAVITY * t)
    radius = BALL_RADIUS + 0.001 * row["shift"][0]
    return 1000 * swept_clearance(np.column_stack((xy, z)), ball_radius=radius)


def replay(source, rows, policies, workers):
    """Replay a batch of matched proposals from the same native lift state."""
    obs = torch.from_numpy(np.column_stack((rows["target"], rows["angles"])))
    with torch.no_grad():
        actions = np.stack([p(obs).float().numpy() for p in policies], axis=1)

    def job(index):
        row = rows[index]
        radius, *pad = row["shift"]
        model = instrumented_profile(source, row["dynamic"], radius, np.asarray(pad))
        launches, scores = measure(
            model, np.repeat(rows[index : index + 1], len(policies)), actions[index], 1
        )
        block = np.empty(len(policies), dtype=FIELDS)
        for key in METRICS.names:
            block[key] = scores[key]
        block["swept_mm"] = [free_gap(r) for r in launches]
        return block

    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = np.stack(list(pool.map(job, range(len(rows)))))
    if not np.isfinite(values.view(np.float64)).all():
        raise ArithmeticError("Nonfinite near-range trial")
    return values


def report(data, baseline):
    if not len(data):
        return {"count": 0}
    error = data["error_mm"]
    return dict(
        count=len(data),
        mean_error_mm=float(error.mean()),
        p95_error_mm=float(np.quantile(error, 0.95)),
        peak_error_mm=float(error.max()),
        worse_by_3mm=int((error > baseline["error_mm"] + 3).sum()),
        min_swept_mm=float(data["swept_mm"].min()),
        predicted_touches=int((data["swept_mm"] <= 0).sum()),
        new_touches=int(((data["swept_mm"] <= 0) & (baseline["swept_mm"] > 0)).sum()),
        max_demand=float(data["max_demand"].max()),
        max_speed=float(data["max_speed"].max()),
        min_pair_n=float(data["min_pair_n"].min()),
        peak_digit_n=float(data["peak_digit_n"].max()),
        min_sole_n=float(data["min_sole_n"].min()),
        max_guard_n=float(data["guard_n"].max()),
        recontacts=int((data["guide_recontacts"] > 0).sum()),
    )


def choose(values, margins):
    """Select only improvements which preserve support, release and clearance."""
    if (
        values.ndim != 2
        or values.dtype != FIELDS
        or not len(values)
        or values.shape[1] != len(margins)
        or not np.isfinite(values.view(np.float64)).all()
    ):
        raise ValueError("Expected finite training rows for each near-range limit")
    base = values[:, 0]
    options = []
    for i, minimum in enumerate(margins):
        x = values[:, i]
        if (
            minimum > 0
            and x["error_mm"].mean() < base["error_mm"].mean()
            and x["error_mm"].max() <= base["error_mm"].max()
            and not (x["error_mm"] > base["error_mm"] + 3).any()
            and not ((x["swept_mm"] <= 0) & (base["swept_mm"] > 0)).any()
            and x["max_demand"].max() < 1
            and x["max_speed"].max() < 1
            and x["min_pair_n"].min() >= THRESHOLD_N
            and x["min_sole_n"].min() > EPS_N
            and x["guard_n"].max() <= EPS_N
            and not x["guide_recontacts"].any()
        ):
            options.append((int((x["swept_mm"] <= 0).sum()), x["error_mm"].mean(), i))
    if not options:
        raise ValueError("No near adjustment preserves the training release")
    return min(options)[-1]


def examples(actor, pairs, split, extra):
    for label, batch, nominal, first, training in (
        ("varied", pairs[:split], False, 0, True),
        ("nominal", pairs[:split], True, 0, True),
        ("supplement", extra, False, 0, True),
        ("varied", pairs[split:], False, split, False),
        ("nominal", pairs[split:], True, split, False),
    ):
        for index, slot, row in clipped(actor, batch, nominal=nominal):
            yield (
                dict(group=label, profile=first + index, slot=slot, training=training),
                row,
            )


def fit(
    initial,
    trials,
    supplement,
    output,
    workers=1,
    *,
    wrist_reserve=False,
    guide_reserve=False,
):
    wrist_reserve = wrist_reserve or guide_reserve
    if workers < 1:
        raise ValueError("Use positive workers")
    torch.set_num_threads(1)
    bundle = initial / "deploy"
    source = bundle / "court.xml"
    world = Deployment(bundle)
    model = world.model()
    actor = read_policy(model, initial / "train").eval().requires_grad_(False)
    info = json.loads((initial / "train/run.json").read_bytes())
    pairs, meta = load_trials(trials, source)
    extra, aux = load_extra(source, info, supplement)
    if (
        info.get("kind") != "g1-ball-response-inverse"
        or not info.get("specialized_inverse")
        or info.get("checkpoint_sha256") != actor.source_sha256
        or world.manifest["checkpoint_sha256"] != actor.source_sha256
        or info["court_sha256"] != world.manifest["court_sha256"]
        or info["versions"]["mujoco"] != mj.__version__
        or info["pairs_sha256"] != meta["pairs_sha256"]
        or info["lift_sha256"] != meta["lift_sha256"]
        or info["supplementary"] != aux
        or actor.near_reach is not None
    ):
        raise ValueError("Expected a matching specialized teacher and pickup trials")
    policies = [actor]
    for limit in LIMITS_M[1:]:
        candidate = deepcopy(actor)
        candidate.enable_near_reach(limit)
        policies.append(candidate)
    keys, blocks = [], []
    split = meta["training_profiles"]
    for key, row in examples(actor, pairs, split, extra):
        keys.append(key)
        blocks.append(row)
    if not blocks:
        raise ValueError("No clipped near-range proposals")
    n = sum(key["training"] for key in keys)
    print("Clipped training and validation proposals", n, len(keys) - n, flush=True)
    # Limit both simultaneous model construction and the command cache.
    data = np.array(blocks)
    wrist = {}
    if wrist_reserve:
        from g1_near_wrist import FIT_LIMIT_M, fold, train

        # Leave column zero exactly as deployed. All extensions share the
        # same correction trained without reading the validation profiles.
        table, wrist["wrist_reserve"] = train(
            source,
            policies[LIMITS_M.index(FIT_LIMIT_M)],
            data[:n],
            workers,
            protect_guide=guide_reserve,
        )
        for candidate in policies[1:]:
            fold(candidate, table[-1])
    bounds = [p.command_margin(model) for p in policies]
    results = np.concatenate(
        [
            replay(source, data[i : i + 128], policies, workers)
            for i in range(0, len(data), 128)
        ]
    )
    selected = choose(results[:n], [b["min_margin_rad"] for b in bounds])
    records = []
    for index, limit in enumerate(LIMITS_M):
        records.append(
            dict(
                limit_m=limit,
                command_bounds=bounds[index],
                training=report(results[:n, index], results[:n, 0]),
                validation=report(results[n:, index], results[n:, 0]),
            )
        )
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    verify_samples(supplement / "lifts.npy", aux["lift_data_sha256"])
    output.mkdir(parents=True, exist_ok=False)
    digest = write_array(output / "releases.npy", results)
    if wrist_reserve:
        wrist["wrist_reserve"]["updates_sha256"] = write_array(
            output / "wrist.npy", table
        )
    path = output / "checkpoint.json"
    write_json(path, checkpoint(policies[selected], model))
    write_json(
        output / "run.json",
        dict(
            kind="g1-near-reach",
            mujoco=mj.__version__,
            torch=torch.__version__,
            checkpoint_sha256=file_sha256(path),
            teacher_sha256=actor.source_sha256,
            court_sha256=info["court_sha256"],
            lift_sha256=info["lift_sha256"],
            pairs_sha256=info["pairs_sha256"],
            supplement_sha256=aux["lift_data_sha256"],
            command_bounds=bounds[selected],
            releases_sha256=digest,
            blend_m=NEAR_BLEND_M,
            selected=selected,
            candidates=records,
            training_examples=(2 * split + len(extra)) * pairs.shape[1],
            validation_examples=2 * (len(pairs) - split) * pairs.shape[1],
            cases=keys,
            **wrist,
        ),
    )
    print(records[selected], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "trials", "supplement", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--wrist-reserve",
        action="store_true",
        help="Refit existing arm pulse weights with pre-limit torque and rim constraints",
    )
    parser.add_argument(
        "--guide-reserve",
        action="store_true",
        help="Include --wrist-reserve and also protect the left-hand release from a second touch",
    )
    fit(**vars(parser.parse_args()))
