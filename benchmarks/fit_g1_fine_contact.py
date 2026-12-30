"""Replay an archived G1 training stage or rebuild its fine-step deployment.

The motor period is 2 ms for all runs. This separate simulated actor is
for two or four integration steps per motor period. The primary deployment
remains the original actor with one step per period.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import g1_fine_aim as aim
import g1_fine_lift as lift
import g1_fine_release as release
import g1_substep_release as rs
import g1_substep_trials as trials
import numpy as np
import torch
from g1_lift_storage import bundle_identity as identity
from g1_lift_storage import verify_samples

from embodiedforge.basketball.contact_tangent import ContactPrograms
from embodiedforge.basketball.deploy import Deployment, export
from embodiedforge.basketball.policy import checkpoint, read_policy
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

STAGES = ("seed", "release", "lift", "reserve", "aim", "wrist")


def read(path):
    return json.loads(path.read_bytes())


def hashes(folder):
    return {
        str(p.relative_to(folder)): file_sha256(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p != folder / "run.json"
    }


def validate_wave(stage, wave):
    if wave.dtype != np.float64 or not np.isfinite(wave).all():
        raise ValueError("Expected a finite float64 wave")
    if stage == "lift":
        if (
            wave.shape != (80, 29)
            or np.any(wave[:, :15])
            or np.any(wave[0])
            or np.any(wave[:, [19, 24, 26]])
            or np.max(abs(wave)) > 0.05
        ):
            raise ValueError("Invalid lift correction")
    else:
        rs.validate_pulse(wave)
        if np.any(wave[58:]):
            raise ValueError("Release pulse extends past handoff")


def last(history, stage):
    folder = history / stage
    pulses = np.load(folder / "pulses.npy", allow_pickle=False)
    scores = read(folder / "history.json")["history"]
    checks = read(folder / "checks.json")["checks"]
    losses = np.asarray([s["loss"] for s in scores])
    expected = {(f, k) for f in (2, 4) for k in (0, len(pulses) - 1)}
    got = {(s["factor"], s.get("update", s.get("index"))) for s in checks}
    if (
        len(pulses) < 2
        or len(pulses) != len(scores)
        or len(checks) != 4
        or expected != got
        or not np.isfinite(losses).all()
        or np.any(np.diff(losses) >= 0)
        or any(not 0 <= c["relative_error"] <= rs.MAX_GRADIENT_ERROR for c in checks)
    ):
        raise ValueError(f"Unverified optimization history for {stage}")
    for p in pulses:
        validate_wave(stage, p)
    if stage == "wrist":
        candidates = read(folder / "selection.json")["selection"]
        choice = min(
            candidates, key=lambda x: (x["saturated"], x["peak"], x["risk"], x["mean"])
        )
        step, gain = choice["step"], choice["gain"]
        if type(step) is not int or not 0 < step < len(pulses) or not 0 < gain <= 1:
            raise ValueError("Invalid wrist step or gain")
        return gain * pulses[step]
    return pulses[-1]


def load_actor(teacher, path):
    actor = read_policy(teacher.model(), path).eval().requires_grad_(False)
    if (
        actor.source_sha256 != teacher.manifest["checkpoint_sha256"]
        or teacher.recovery is None
    ):
        raise ValueError("Expected a matched teacher and arm return")
    return actor


@torch.no_grad()
def apply_head(head, weights):
    template = head.state_dict()
    if set(template) != set(weights):
        raise ValueError("Expected a full aim network")
    for key, tensor in template.items():
        a = weights[key]
        if (
            a.dtype != np.float64
            or a.shape != tuple(tensor.shape)
            or not np.isfinite(a).all()
        ):
            raise ValueError(f"Invalid aim parameters for {key}")
    head.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})


@torch.no_grad()
def install(actor, history, stages):
    for stage in stages:
        if stage == "aim":
            with np.load(history / "direct.npz", allow_pickle=False) as weights:
                apply_head(actor.palm_feedback.direct, dict(weights))
            continue
        wave = last(history, stage)
        if stage == "lift":
            actor.palm_feedback.lift.add_(torch.from_numpy(wave[:, 15:]))
        else:
            actor.install_handoff_wave(actor.handoff_wave.numpy() + wave[:58, 15:])
    actor.palm_feedback.validate()


def export_actor(output, teacher, actor, xml):
    """Bind the existing recovery table to the new simulation checkpoint."""
    model = teacher.model()
    margin = actor.command_margin(model)
    if not margin["min_margin_rad"] > 0:
        raise ValueError("Invalid command margin")
    train = output / "train"
    train.mkdir(parents=True)
    write_json(train / "checkpoint.json", checkpoint(actor, model))
    digest = file_sha256(train / "checkpoint.json")
    rec = output / "recovery.npz"
    rec.write_bytes(teacher.recovery.payload(digest))
    export(train, output / "deploy", xml, recovery=rec)
    other = Deployment(output / "deploy")
    if (
        other.manifest["checkpoint_sha256"] != digest
        or not other.manifest["simulation_only"]
    ):
        raise ValueError("Export does not match its simulation checkpoint")
    return other, margin


def publish(output, teacher, actor, xml, expected):
    other, margin = export_actor(output, teacher, actor, xml)
    if identity(output / "deploy") != expected:
        raise ValueError("Export differs from the archived deployment")
    return other, margin


def base_worlds(xml, teacher, folder, info, stage, programs):
    selected = info["selection"][stage]
    profiles = info["profiles"]
    with np.load(folder / "handoff.npz", allow_pickle=False) as data:
        launch = data["launch"]
        if stage == "lift":
            ctrl, state = data["ctrl"], data["state"]
            ids = [i for i, (_, _, f) in enumerate(profiles) if f in (2, 4)]
            return [
                lift.World(
                    xml,
                    launch[ids[i], j],
                    ctrl[n],
                    state[n],
                    profiles[ids[i]][2],
                    programs,
                )
                for n, (i, j) in enumerate(selected)
            ]
    worlds = []
    for item in selected:
        i, j, f = item["profile"], item["slots"], item["factor"]
        if profiles[i][2] != f:
            raise ValueError("Release clock changed")
        rows = launch[i, j].copy()
        if stage == "release":
            rows["crossing"] = rows["target"]
        worlds.append(
            rs.HandoffRelease(xml, teacher, rows, np.ones(len(j)), f, programs)
        )
    return worlds


def follow_up(xml, teacher, folder, info, stage, programs):
    selected = info["selection"][stage]
    groups = {}
    for label in ("profiles", "additional"):
        path = folder / label
        record = read(path / "run.json")
        if record["source"] != info["labels"]:
            raise ValueError("Unexpected launch labels")
        groups[label] = (
            record["cases"],
            np.load(path / "launch.npy", mmap_mode="r", allow_pickle=False),
        )
    worlds = []
    for case in selected:
        if stage == "reserve":
            i, j = case
            tag = "profiles"
            f = groups[tag][0][i][-1]
            cls = release.Refine
        else:
            tag, i, j, f = case
            cls = release.Wrist
        keys, data = groups[tag]
        if keys[i][0] != "train" or keys[i][-1] != f:
            raise ValueError("Expected training rows on the selected solver clock")
        rows = data[i, j]
        if stage == "wrist":
            model = rs.native_model(xml, rows, f)
            rows = trials.measure(
                model, rows["state"], rs.commands(teacher, rows), f, rows.copy()
            )
        worlds.append(cls(xml, teacher, rows, np.ones(len(j)), f, programs))
    return worlds


def run(finger, output, stage, workers):
    if workers < 1:
        raise ValueError("Use a positive worker count")
    torch.set_num_threads(1)
    fine = finger / "finer"
    samples = fine / "samples"
    history = fine / "history"
    info = read(samples / "run.json")
    frozen = read(fine / "frozen.json")
    bundle = finger / "arm_return/deploy"
    xml = bundle / "court.xml"
    if (
        info["kind"] != "g1-fine-contact-samples"
        or info["split"] != "train"
        or frozen["kind"] != "g1-fine-contact"
        or frozen["samples"] != file_sha256(samples / "run.json")
        or frozen["teacher"] != identity(bundle)
        or frozen["teacher"] != info["teacher"]
        or frozen["history"] != hashes(history)
        or info["files"] != hashes(samples)
    ):
        raise ValueError(
            "Mismatched primary controller, training inputs or fine-step weights"
        )
    for filename in info["files"]:
        verify_samples(samples / filename, info["files"][filename])
    teacher = Deployment(bundle)
    actor = load_actor(teacher, finger / "entry/train")
    output.mkdir(parents=True, exist_ok=False)
    if stage == "rebuild":
        install(actor, history, ("release", "lift", "reserve", "aim", "wrist"))
        policy, bounds = publish(output, teacher, actor, xml, frozen["deploy"])
        print("Rebuilt", policy.manifest["policy_sha256"], bounds)
        return
    if stage in ("reserve", "aim", "wrist"):
        install(actor, history, ("release", "lift"))
        labels, _ = publish(output / "labels", teacher, actor, xml, info["labels"])
        actor = load_actor(labels, output / "labels/train")
        teacher = labels
    if stage == "aim":
        weights = aim.calibrate(actor, samples, info["labels"], **info["aim"])
        np.savez(output / "direct.npz", **weights)
        with np.load(history / "direct.npz", allow_pickle=False) as old:
            if set(old.files) != set(weights):
                raise ValueError("Different aim network")
            for k in old.files:
                np.testing.assert_array_equal(old[k], weights[k])
        print("Matched aim weights")
        return
    if stage == "wrist":
        install(actor, history, ("reserve", "aim"))
        teacher, _ = publish(output / "aimed", teacher, actor, xml, info["aimed"])
        actor = load_actor(teacher, output / "aimed/train")
    programs = ContactPrograms()
    if stage in ("reserve", "wrist"):
        worlds = follow_up(xml, teacher, samples, info, stage, programs)
    else:
        worlds = base_worlds(xml, teacher, samples, info, stage, programs)
    recorded = read(history / stage / "history.json")["history"]
    updates = len(recorded) - 1
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if stage == "lift":
            result = lift.optimize(
                pool, worlds, actor.palm_feedback.lift.numpy(), updates
            )
        elif stage == "wrist":
            result = release.optimize_wrist(
                pool, worlds, updates, actor.handoff_wave.numpy()
            )
        else:
            initial = last(history, "seed") if stage == "release" else None
            result = release.optimize(
                pool, worlds, updates, actor.handoff_wave.numpy(), warm=initial
            )
    scores, pulses, checks = result
    write_json(output / "history.json", dict(history=scores))
    write_json(output / "checks.json", dict(checks=checks))
    np.save(output / "pulses.npy", pulses)
    np.testing.assert_array_equal(
        pulses, np.load(history / stage / "pulses.npy", allow_pickle=False)
    )
    if recorded != scores or read(history / stage / "checks.json")["checks"] != checks:
        raise ValueError(f"Different scores or directional derivatives for {stage}")
    print(
        "Matched", stage, updates, "updates and", len(checks), "directional derivatives"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "finger", type=Path, help="Parent of entry, arm_return and finer"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("rebuild", *STAGES), default="rebuild")
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
