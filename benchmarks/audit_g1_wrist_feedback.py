"""Replay paired pickups from rest on the focused split or on locked shards.

Reconstruct noise before selecting a slot. Both exported controllers consume
their own measured joints, including the launch window after wrist correction.
A swept clearance on free flight is a prediction only. For held-out shards
also run complete queued commands in the separate arena with rim and net.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import audit_g1_distal_policy as distal
import compare_g1_distal_policy as compare
import fit_g1_wrist as fit
import fit_g1_wrist_aim as aim
import g1_wrist_audit as paired
import g1_wrist_equivalence as equiv
import g1_wrist_trials as samples
import mujoco as mj
import numpy as np
import torch
from g1_ball_trials import SHOTS
from g1_lift_storage import verify_samples, write_array
from g1_rise_cases import Trial

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.deploy import Deployment
from embodiedforge.basketball.finger_loads import THRESHOLD_N
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

KIND = "g1-wrist-feedback-audit"


def read(path):
    return json.loads(path.read_bytes())


def verify_aim(initial, root, student):
    """Validate both training stages and all inherited model parameters."""
    parent, unadjusted, frozen, run = aim.starting_point(initial, root)
    entry = root / "entry/train"
    history = read(entry / "run.json")
    head = history.get("aim", {})
    if (
        head.get("kind") != aim.KIND
        or head["policy_sha256"] != unadjusted.manifest["policy_sha256"]
        or head["checkpoint_sha256"] != run["checkpoint_sha256"]
        or history
        != dict(run, aim=head, checkpoint_sha256=student.manifest["checkpoint_sha256"])
        or tuple(map(tuple, head["schedule"])) != aim.HEADS
        or set(head["training"]) != {"slots", "scores", "release"}
        or head["baseline"]["shots"] != run["shots"]
        or head["baseline"]["active"]
        != sum(m["active"] for m in run["screen"].values())
        or any(head["history"][k][-1]["epoch"] != epochs for k, epochs, _ in aim.HEADS)
    ):
        raise ValueError("Wrist launch fit is incompatible with the pickup")
    model = parent.model()
    final = aim.read_policy(model, entry)
    if (
        final.wrist_feedback is None
        or final.wrist_feedback.compact is None
        or final.command_margin(model) != run["command_bounds"]
    ):
        raise ValueError("Wrist launch model or command bounds are incomplete")
    aim.verify_frozen(frozen, final)


def verify(initial, root):
    old = samples.parent(initial)
    folder = root / "entry"
    new = Deployment(folder / "deploy")
    a, b = old.manifest, new.manifest
    estimate = read(root / "estimate/run.json")
    motion = read(root / "staged/run.json")
    history = read(folder / "train/run.json")
    if (
        history["kind"] != fit.KIND
        or motion["kind"] != fit.KIND
        or estimate["kind"] != fit.gate.KIND
        or new.wrist_feedback is None
        or old.support_window != new.support_window
        or set(b["pickup_graphs"]["outputs"])
        != {"support_delta", "wrist_delta", "lift_delta"}
        or b["court_sha256"] != a["court_sha256"]
        or b["court_sha256"] != history["court_sha256"]
        or any(
            row["policy_sha256"] != a["policy_sha256"]
            for row in (history, motion, estimate)
        )
        or history["checkpoint_sha256"] != b["checkpoint_sha256"]
        or history["wave_sha256"] != motion["wave_sha256"]
        or any(
            item["predictor_sha256"] != estimate["predictor_sha256"]
            for item in (history, motion)
        )
        or any(history["data"][k] != estimate["data"][k] for k in ("extra", "normal"))
        or not (a["simulation_only"] and b["simulation_only"])
    ):
        raise ValueError("Different source policies, court, trajectory or sensor model")
    for f, digest in (
        (folder / "train/checkpoint.json", b["checkpoint_sha256"]),
        (root / "estimate/predictor.npz", estimate["predictor_sha256"]),
        (root / "staged/wave.npy", history["wave_sha256"]),
    ):
        verify_samples(f, digest)
    wave = np.load(root / "staged/wave.npy", allow_pickle=False)
    np.testing.assert_array_equal(fit.verify_motion(motion), wave)
    for path, actor in ((initial, old), (folder, new)):
        for name, digest in actor.manifest["pickup_graphs"]["outputs"].items():
            verify_samples(path / "deploy" / f"{name}.onnx", digest)
    verify_aim(initial, root, new)
    return old, new


def snapshot(initial, root, actors):
    """Bind the two deployments and pickup calibration to their original files."""

    def bundle(path, policy):
        meta = policy.manifest
        return dict(
            policy_sha256=meta["policy_sha256"],
            checkpoint_sha256=meta["checkpoint_sha256"],
            court_sha256=meta["court_sha256"],
            manifest_sha256=file_sha256(path / "deploy/manifest.json"),
            outputs=meta["pickup_graphs"]["outputs"],
        )

    return dict(
        kind="g1-wrist-frozen",
        previous=bundle(initial, actors[0]),
        entry=bundle(root / "entry", actors[1]),
        pickup=bundle(root / "pickup", Deployment(root / "pickup/deploy")),
        calibration={
            stage: file_sha256(root / stage / "run.json")
            for stage in ("estimate", "staged", "pickup/train", "entry/train")
        },
    )


def check_snapshot(initial, root, actors):
    path = root / "frozen.json"
    if not path.is_file() or read(path) != snapshot(initial, root, actors):
        raise ValueError(
            "Wrist weights or calibration differ from the pre-validation snapshot"
        )
    return file_sha256(path)


def provenance(initial, root, actors):
    meta = dict(
        frozen_sha256=check_snapshot(initial, root, actors),
        controller=[
            distal.samples.provenance(folder / "deploy", a)
            for folder, a in zip((initial, root / "entry"), actors, strict=True)
        ],
        training_sha256=[
            file_sha256(root / k / "run.json")
            for k in ("estimate", "staged", "pickup/train", "entry/train")
        ],
        evaluator_sha256=[
            file_sha256(Path(f))
            for f in (
                __file__,
                paired.__file__,
                distal.__file__,
                equiv.__file__,
                samples.__file__,
                fit.__file__,
                aim.__file__,
            )
        ],
    )
    staged = read(root / "staged/run.json")
    if "origin" in staged:
        import g1_shell_loss as shell
        import g1_wrist_surface as surface

        meta.update(
            mesh_sha256=staged["mesh_sha256"],
            geometry_sha256=[
                file_sha256(Path(f))
                for f in (shell.__file__, shell.shell.__file__, surface.__file__)
            ],
        )
    return meta


def draw(shard, profile, *, stress):
    generator = distal.challenge if stress else distal.samples
    n = generator.PROFILES if stress else generator.PER_SHARD
    allowed = distal.challenge.VALIDATION if stress else distal.VALIDATION
    if (
        type(shard) is not int
        or shard not in allowed
        or type(profile) is not int
        or not 0 <= profile < n
    ):
        raise ValueError("Expected a locked validation shard and profile")
    rows, sigma, seed = generator.reset(
        distal.trial_profile(shard, profile, stress=stress)
    )
    return Trial(
        rows["offset"],
        rows["lag"].astype(int),
        rows["target"],
        sigma,
        seed,
        rows["dynamic"][0],
        rows["shift"][0],
    )


def blocks(pool, job, group, n, *, keep=False, meshes=None):
    values = np.empty(
        (n, SHOTS), dtype=paired.SUMMARY if meshes is None else paired.SURFACE
    )
    paths = []
    for j in range(0, n, 16):
        for i, (rows, launches) in enumerate(
            pool.map(job, range(j, min(n, j + 16))), j
        ):
            if rows.shape != (SHOTS,) or rows.dtype != values.dtype:
                raise ValueError("Incomplete paired samples")
            values[i] = rows
            if keep:
                paths.append(launches)
        if j % 64 == 0:
            print(group, j, n, flush=True)
    if keep:
        paths = [np.concatenate(part) for part in zip(*paths, strict=True)]
    return values.reshape(-1), paths


def development(pool, source, actors, data, *, meshes=None):
    profiles = []
    tables = []
    for kind in samples.FOCUSED:
        ids = samples.profiles(kind, development=True)
        a, digest = samples.load(data, actors[0], kind, development=True)

        def run(p, tag=kind, order=ids, reference=a):
            trial = samples.reset(tag, order[p], development=True)
            rows, paths = paired.batch(
                source,
                actors,
                trial,
                expected=reference[p]["angles"] * grip.RESOLUTION_RAD,
                meshes=meshes,
            )
            for key, value in (("pickup_mm", "gap"), ("pickup_guard_n", "guard")):
                np.testing.assert_array_equal(rows[key][:, 0], reference[p][value])
            return rows, paths

        scores, _ = blocks(pool, run, kind, len(ids), meshes=meshes)
        verify_samples(data / (kind + ".npy"), digest)
        tables.append(scores)
        profiles.append(
            dict(source=kind, labels_sha256=digest, summary=paired.summary(scores))
        )
        print(kind, profiles[-1]["summary"], flush=True)
    return np.concatenate(tables), dict(profiles=profiles)


def selection(scores, prior):
    """Retain every earlier matched case and every active wrist correction."""
    take = scores["active"].copy()
    for x in (
        scores["guard_n"] > 1.0e-6,
        scores["gap_mm"] < 0.08,
        scores["six_n"] <= THRESHOLD_N,
        scores["swept_mm"] <= 2.0,
        scores["push_n"] <= THRESHOLD_N,
        scores["pair_n"] <= THRESHOLD_N,
        scores["demand"] >= 1,
        scores["speed"] >= 1,
    ):
        take |= x.any(1)
    for name in (
        "gap_mm",
        "six_n",
        "pair_n",
        "push_n",
        "swept_mm",
        "guard_n",
        "demand",
        "peak_tip_n",
    ):
        sign = -1 if name in ("guard_n", "demand", "peak_tip_n") else 1
        take[(scores[name] * sign).argsort(axis=0, kind="stable")[:3].ravel()] = True
    if "shell_mm" in scores.dtype.names:
        take |= (scores["shell_mm"] < 0.08).any(1)
        for name in ("left_shell_mm", "right_shell_mm"):
            take[scores[name].argsort(axis=0, kind="stable")[:3].ravel()] = True
    take[list(prior)] = True
    return np.flatnonzero(take).tolist()


def rerun(source, actors, shard, index, launches, scores, *, stress, reference=None):
    row = scores[index]
    record = dict(
        shard=shard,
        index=index,
        active=bool(row["active"]),
        matched=reference is not None,
        pulse_rad=float(row["pulse_rad"]),
    )
    for j, label in enumerate(compare.LABELS):
        shot, detail = equiv.arena(
            source, actors[j], shard, index, launches[j][index], stress=stress
        )
        if (
            j == 0
            and reference is not None
            and detail["metrics"] != reference["metrics"]
        ):
            raise ArithmeticError(
                f"Earlier held-out arena trial changed at {shard}/{index}"
            )
        detail["prediction"] = {
            name: float(row[name][j]) for name in scores.dtype.names[2:]
        }
        hands = shot.metrics["hands"]
        detail["guard_peak_n"] = max(hands[side]["guard_peak_n"] for side in SIDES)
        detail["guard_side_ticks"] = sum(
            hands[side]["guard_contact_steps"] for side in SIDES
        )
        detail["unloaded_steps"] = shot.metrics["unloaded_steps"]
        if j == 0:
            first = shot
        else:
            first_change = (
                grip.WRIST.start + detail["delay_ticks"]
                if row["active"]
                else len(shot.commands)
            )
            np.testing.assert_array_equal(
                first.commands[:first_change], shot.commands[:first_change]
            )
            np.testing.assert_array_equal(
                first.states[: first_change + 1], shot.states[: first_change + 1]
            )
        record[label] = detail
    return record


def arena_summary(trials):
    result = {}
    for key in compare.LABELS:
        rows = [t[key] for t in trials]
        metrics = [r["metrics"] for r in rows]
        result[key] = dict(
            **compare.arena_stats(metrics),
            peak_demand=max(r["peak_demand_fraction"] for r in metrics),
            guard_contacts=sum(r["guard_peak_n"] > 1.0e-6 for r in rows),
            peak_guard_n=max(r["guard_peak_n"] for r in rows),
            max_unloaded_steps=max(r["unloaded_steps"] for r in rows),
            max_command_rad=max(r["max_command_rad"] for r in rows),
        )
    return result


def validation(pool, initial, source, actors, *, stress, reference, meshes=None):
    pop = "stress_validation" if stress else "validation"
    sampler = distal.challenge if stress else distal.samples
    stamp = file_sha256(Path(sampler.__file__))
    root = initial.parent
    old = distal.verified(root)
    if old[1].manifest != actors[0].manifest:
        raise ValueError("Different validation parent")
    info, _, before, _ = compare.evidence(root, pop, old, stress)
    roots = [reference, root]
    paired_meta = compare.checked_match(roots, [distal.verified(reference), old], pop)
    matched = root / "matched" / (pop + ".json")
    digest = file_sha256(matched)
    profiles = []
    tables = []
    cases = []
    for shard, block in before.items():
        size = len(block) // SHOTS

        def run(p, s=shard):
            return paired.batch(
                source, actors, draw(s, p, stress=stress), meshes=meshes
            )

        scores, launches = blocks(pool, run, shard, size, keep=True, meshes=meshes)
        for name in ("error_mm", "swept_mm"):
            np.testing.assert_array_equal(scores[name][:, 0], block["final"][name])
        prior = {
            r["index"]: r["current"]
            for r in paired_meta["trials"]
            if r["shard"] == shard
        }
        subset = selection(scores, prior)

        def check(i, s=shard, paths=launches, values=scores, records=prior):
            return rerun(
                source,
                actors,
                s,
                i,
                paths,
                values,
                stress=stress,
                reference=records.get(i),
            )

        for base in range(0, len(subset), 16):
            cases.extend(pool.map(check, subset[base : base + 16]))
            if base % 32 == 0:
                print("Arena", shard, base, len(subset), flush=True)
        profiles.append(
            dict(shard=shard, summary=paired.summary(scores), arena_cases=len(subset))
        )
        tables.append(scores)
        print(pop, profiles[-1], flush=True)
        del check, launches
    shared = [r for r in cases if r["matched"]]
    if (
        len(shared) != len(paired_meta["trials"])
        or stamp != file_sha256(Path(sampler.__file__))
        or digest != file_sha256(matched)
    ):
        raise ValueError("Different matched or validation population")
    return np.concatenate(tables), dict(
        profiles=profiles,
        sampler_sha256=stamp,
        previous_scores_sha256=info["window_scores_sha256"],
        matched_sha256=digest,
        matched=arena_summary(shared),
        arena=arena_summary(cases),
        pickup_replay=equiv.summary(cases),
        trials=cases,
    )


def audit(initial, root, output, *, workers=1, data=None, reference=None, stress=False):
    if (
        workers < 1
        or (data is None) == (reference is None)
        or (data is not None and stress)
    ):
        raise ValueError(
            "Pass either focused development data or the earlier matched policy root"
        )
    actors = verify(initial, root)
    source = initial / "deploy/court.xml"
    meta = provenance(initial, root, actors)
    meshes = None
    if "mesh_sha256" in meta:
        import g1_shell_loss as shell

        meshes = shell.visible()
        if shell.identity(meshes) != meta["mesh_sha256"]:
            raise ValueError("Rendered wrist meshes differ from APG")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if data is not None:
            label = "development"
            scores, extra = development(pool, source, actors, data, meshes=meshes)
        else:
            label = "stress_validation" if stress else "validation"
            scores, extra = validation(
                pool,
                initial,
                source,
                actors,
                stress=stress,
                reference=reference,
                meshes=meshes,
            )
    if meta != provenance(initial, root, verify(initial, root)):
        raise ValueError("Controller or evaluator changed during wrist audit")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        kind=KIND,
        population=label,
        mujoco=mj.__version__,
        **meta,
        scores_sha256=write_array(output / "scores.npy", scores),
        summary=paired.summary(scores),
        active=paired.summary(scores[scores["active"]])
        if scores["active"].any()
        else None,
        **extra,
    )
    write_json(output / "run.json", result)
    print(label, result["summary"], flush=True)
    if "arena" in result:
        print("Arena", result["arena"], flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "root", "output"):
        p.add_argument(key, type=Path)
    stage = p.add_mutually_exclusive_group(required=True)
    stage.add_argument("--data", type=Path, help="Focused development labels")
    stage.add_argument(
        "--reference",
        type=Path,
        help="Prior arm handoff root for reconstructing the matched arena trials",
    )
    p.add_argument("--stress", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    audit(**vars(p.parse_args()))
