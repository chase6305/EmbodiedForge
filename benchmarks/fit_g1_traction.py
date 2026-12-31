"""Refine both pushing fingers against slipping and unloading in MuJoCo.

Each pass uses fresh native pressure measurements for selection. Selection
and APG use only nominal twins of the training partition. Preload retains
earlier weak cases and rescans every training lift before accepting a pass.
Soft release uses remeasured capsule lifts, including the left guide
hand and the actual nearest point on the right middle finger. Refit the
inverse aim before evaluating with size changes and pad perturbations.
"""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from fit_g1_contact import Adjustment, _features, _solve, _worlds_map
from g1_ball_trials import load_trials, verify_samples
from g1_contact_loss import FOLLOW, LaunchBatch
from g1_traction import (
    extend_preload,
    improves_preload,
    improves_soft_release,
    observe,
    probe,
    sample,
    select,
    select_balanced_release,
    select_preload,
    select_soft_release,
    summarize,
)

from embodiedforge.basketball.hand_geometry import has_middle_capsule
from embodiedforge.basketball.motion import CUP_END, reference
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.basketball.scene import build_scene
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

UPDATES = (8, 8)
# The full APG step is fit to a small group of training contacts. Use a
# fixed trust step in command space before the independent launch checks.
RELEASE_FRACTION = 0.65
BALANCED_FRACTION = 0.46


def trial_lineage(info, meta):
    """Keep the measured capsule transfer distinct from a reused cradle prefix."""
    if "transfer_run_sha256" in meta:
        if (
            not info.get("capsule_sha256")
            or not info.get("transfer_run_sha256")
            or info["transfer_run_sha256"] != meta["transfer_run_sha256"]
            or "initial_pairs_sha256" in info
            or "initial_pairs_sha256" in meta
        ):
            raise ValueError("Expected matching capsule pickup measurements")
        return {k: info[k] for k in ("capsule_sha256", "transfer_run_sha256")}
    if (
        not meta.get("initial_pairs_sha256")
        or info.get("initial_pairs_sha256") != meta["initial_pairs_sha256"]
        or "capsule_sha256" in info
        or "transfer_run_sha256" in info
    ):
        raise ValueError("Expected matching cradle pickup measurements")
    return dict(initial_pairs_sha256=meta["initial_pairs_sha256"])


def load(source, initial, trials, *, tuned=False):
    model = build_scene(source, form="adaptive")
    actor = read_policy(model, initial).requires_grad_(False)
    info = json.loads((initial / "run.json").read_bytes())
    data, meta = load_trials(trials, source)
    kind = "g1-release-traction" if tuned else "g1-nominal-inverse"
    if (
        info["kind"] != kind
        or has_middle_capsule(model) != ("transfer_run_sha256" in meta)
        or (tuned and bool(info.get("soft_release")) != has_middle_capsule(model))
        or not actor.calibrated_rubber
        or not actor.smooth
        or not actor.transition
        or actor.ball_response is not None
        or actor.lift_feedback is not None
        or info["checkpoint_sha256"] != actor.source_sha256
        or "lift_sha256" not in meta
        or meta["mujoco"] != mj.__version__
        or any(
            info[k] != meta[k]
            for k in (
                "court_sha256",
                "lift_sha256",
                "pairs_sha256",
            )
        )
    ):
        raise ValueError("Launch calibration and lift trials must match")
    return model, actor, data, {**meta, **trial_lineage(info, meta)}


def release_lineage(meta):
    """Only pass on the lineage already verified against the release policy."""
    return {
        k: meta[k]
        for k in ("capsule_sha256", "transfer_run_sha256", "initial_pairs_sha256")
        if k in meta
    }


def batches(
    model,
    actor,
    data,
    selection,
    *,
    preload=False,
    refine_preload=False,
    soft_release=False,
    balanced_release=False,
):
    tail = reference(model)[1][CUP_END : CUP_END + FOLLOW]
    profiles, groups = [], []
    for i, slots in selection.items():
        rows = data[i][slots]
        obs = observe(rows)
        aim = actor.corrected_aim(obs)
        commands = actor.commands_for_aim(obs, aim).numpy()
        queue = np.broadcast_to(tail, (len(rows), *tail.shape))
        profiles.append(tuple(rows["dynamic"][0]))
        groups.append(
            LaunchBatch(
                rows["nominal_state"][:, 1:].copy(),
                np.concatenate((commands, queue), axis=1),
                rows["target"].copy(),
                _features(actor, obs, aim),
                "taper",
                pressure=10,
                traction=True,
                preload=preload,
                refine_preload=refine_preload,
                soft_release=soft_release,
                balanced_release=balanced_release,
            )
        )
    return profiles, groups


def adjustment(
    actor,
    model,
    count,
    *,
    preload=False,
    refine_preload=False,
    soft_release=False,
    balanced_release=False,
):
    change = Adjustment(actor, model, count, "taper")
    change.margin = 0.011
    change.soft_limit = 0.020
    change.band = 0.00047
    change.regularizer *= 17.0
    if preload:
        change.regularizer *= 2.55
    if refine_preload:
        change.regularizer *= 10.0
    if soft_release:
        change.regularizer *= 3.4
    if balanced_release:
        change.regularizer *= 3.9
    return change


def save_pulses(actor, path):
    np.savez(
        path,
        direction=actor.direction.numpy(),
        finger_response=actor.finger_response.numpy(),
    )
    return file_sha256(path)


def accept_fraction(change, output, progress, fraction):
    """Retain the full proposal and hash the actual deployed command weights."""
    actor = change.actor
    final = output / f"pulses-{len(progress) - 1}.npz"
    final.rename(output / "proposal.npz")
    proposal = progress[-1]
    for key, origin in (
        ("direction", change.anchor),
        ("finger_response", change.response),
    ):
        value = getattr(actor, key)
        before = torch.from_numpy(origin)
        value.copy_(before + fraction * (value - before))
    progress[-1] = save_pulses(actor, final)
    return dict(fraction=fraction, proposal_sha256=proposal)


@torch.no_grad()
def fit(
    source,
    initial,
    trials,
    output,
    workers=1,
    updates=None,
    candidates=None,
    profiles=None,
    shots=None,
    share_graphs=False,
    preload=False,
    soft_release=False,
    balanced_release=False,
):
    if sum((preload, soft_release, balanced_release)) > 1:
        raise ValueError("Select one preloading or capsule release pass")
    soft_release = soft_release or balanced_release
    fraction = BALANCED_FRACTION if balanced_release else RELEASE_FRACTION
    if soft_release:
        updates = (6,) if updates is None else updates
        if not balanced_release and candidates is None:
            candidates = 192
        if profiles is None:
            profiles = 74 if balanced_release else 24
        if shots is None:
            shots = 5 if balanced_release else 8
        if len(updates) != 1:
            raise ValueError("Soft release uses a single batch of APG updates")
    if updates is None:
        updates = (3, 2) if preload else UPDATES
    if profiles is None:
        profiles = 46 if preload else 32
    if shots is None:
        shots = 8 if preload else 9
    if not updates or min(workers, *updates) <= 0:
        raise ValueError("Expected positive worker and iteration counts")
    torch.set_num_threads(1)
    model, actor, data, meta = load(source, initial, trials)
    if soft_release != ("transfer_run_sha256" in meta):
        raise ValueError("Soft release requires a calibrated middle capsule")
    train = data[: meta["training_profiles"]]
    if preload or balanced_release:
        if candidates is not None:
            raise ValueError(
                "Preloading or release balancing scans every training profile"
            )
        ids = np.arange(len(train))
    else:
        ids = sample(train, 512 if candidates is None else candidates)
    if not 6 <= profiles <= len(ids) or not 1 <= shots <= train.shape[1]:
        raise ValueError("Invalid number of profiles or shots")
    output.mkdir(parents=True, exist_ok=False)
    stages = []
    selected, rejected = {}, []
    progress = [save_pulses(actor, output / "pulses-0.npz")]
    sampled = probe(source, [actor], train, ids, workers, release=soft_release)
    for level, steps in enumerate(updates):
        refine = preload and level > 0
        if balanced_release:
            selected = select_balanced_release(train, sampled[-1], profiles, shots)
        elif soft_release:
            selected = select_soft_release(ids, sampled[-1], profiles, shots)
        elif preload:
            fresh = select_preload(train, sampled[-1], profiles, shots)
            selected = (
                extend_preload(selected, fresh, sampled[-1], profiles)
                if refine
                else fresh
            )
        else:
            selected = select(ids, sampled, profiles, shots)
        config = dict(
            preload=preload or soft_release,
            refine_preload=refine,
            soft_release=soft_release,
            balanced_release=balanced_release,
        )
        settings, groups = batches(model, actor, train, selected, **config)
        features = np.vstack([batch.features for batch in groups])
        change = adjustment(actor, model, len(features), **config)
        history = []
        cursor = len(progress)
        with _worlds_map(
            source,
            settings,
            groups,
            actor.pulses.numpy(),
            workers,
            share_graphs=share_graphs,
        ) as evaluate:
            for row in _solve(change, features, evaluate, steps):
                history.append(row)
                print(level, json.dumps(row, allow_nan=False), flush=True)
                progress.append(
                    save_pulses(actor, output / f"pulses-{len(progress)}.npz")
                )
        if not history or history[-1]["command_margin_rad"] <= change.margin:
            raise ArithmeticError("No acceptable update of the release pulses")
        applied = (
            accept_fraction(change, output, progress, fraction) if soft_release else {}
        )
        after = probe(source, [actor], train, ids, workers, release=soft_release)
        result = dict(
            selected=[dict(profile=i, slots=v) for i, v in selected.items()],
            history=history,
            **applied,
            **({"refine_preload": True} if refine else {}),
            before=summarize(sampled[-1]),
            after=summarize(after[0]),
        )
        print(level, "after fit", result["after"], flush=True)
        if soft_release and not improves_soft_release(
            result["before"], result["after"], balanced=balanced_release
        ):
            write_json(output / "rejected.json", result)
            raise ArithmeticError(
                "Capsule release failed the training contact comparison"
            )
        if preload and not improves_preload(result["before"], result["after"]):
            # Changes in the active contact set can improve the APG batch
            # while unloading previously unseen fingertips. Save the failed
            # attempt separately from the deployed history and its gradients.
            rejected.append(
                dict(first=cursor, pulse_sha256=progress[cursor:], **result)
            )
            folder = output / "rejected"
            folder.mkdir()
            for index in range(cursor, len(progress)):
                file = output / f"pulses-{index}.npz"
                file.rename(folder / file.name)
            del progress[cursor:]
            change.apply(np.zeros(change.shape))
            if not stages:
                write_json(folder / "run.json", rejected[0])
                raise ArithmeticError(
                    "First preload pass did not improve full training support"
                )
            print(level, "restored step", cursor - 1, flush=True)
            break
        stages.append(result)
        sampled = after if preload else np.concatenate((sampled, after))
    verify_samples(trials / "pairs.npy", meta["pairs_sha256"])
    file = output / "checkpoint.json"
    write_json(file, checkpoint(actor, model))
    write_json(
        output / "run.json",
        dict(
            share_graphs=share_graphs,
            preload=preload,
            kind="g1-release-traction",
            initial_sha256=actor.source_sha256,
            court_sha256=meta["court_sha256"],
            pairs_sha256=meta["pairs_sha256"],
            **release_lineage(meta),
            **({"soft_release": True} if soft_release else {}),
            **({"balanced_release": True} if balanced_release else {}),
            lift_sha256=meta["lift_sha256"],
            checkpoint_sha256=file_sha256(file),
            pulse_sha256=progress,
            sampled=ids.tolist(),
            stages=stages,
            **({"rejected": rejected} if rejected else {}),
            versions=dict(mujoco=mj.__version__, torch=torch.__version__),
        ),
    )


if __name__ == "__main__":
    from g1_contact_workers import graph_option

    parser = argparse.ArgumentParser(description=__doc__)
    graph_option(parser)
    for key in ("source", "initial", "trials", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--updates", type=int, nargs="+")
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--profiles", type=int)
    parser.add_argument("--shots", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--soft-release",
        action="store_true",
        help="Reduce guide-finger load and compression on the capsule court",
    )
    mode.add_argument(
        "--balanced-release",
        action="store_true",
        help="Rescan every capsule training lift and reduce the two fingers' travel",
    )
    mode.add_argument(
        "--preload",
        action="store_true",
        help="Mine first-tick force deficits across all training lifts after retuning",
    )
    fit(**vars(parser.parse_args()))
