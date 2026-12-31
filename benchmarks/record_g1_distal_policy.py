"""Replay distal-policy training updates in the same two physical trials.

The first is the standard R-Elbow shot. The second is the worst initial
swept clearance in the active TRAINING set. Score the latter with the
actual ring and moving net as well as the free-flight estimator. Restore
both aim heads and both APG stages. The optional joint arm stage
recomputes each changed pickup from reset. Later updates change only
the final query. The original and exported deployments use ONNX throughout.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import fit_g1_distal_policy as fit
import g1_distal_contact as contact
import g1_distal_entry as entry
import numpy as np
import torch
from audit_g1_distal_policy import arena, condition, verified
from evaluate_g1_ball_transfer import rollout
from g1_lift_storage import verify_samples, write_array
from g1_substep_trials import LAUNCH_FORMAT
from render_g1_entry import Snapshot

from embodiedforge.basketball import grip_history as grip
from embodiedforge.basketball.motion import SPOTS, STEPS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import BALL_MASS, BALL_RADIUS, DT
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

KIND = "g1-distal-policy-history"
FOCUS = next(i for i, item in enumerate(SPOTS) if item.name == "R-Elbow")
FILES = ("base/train", "apg", "aim", "refined", "entry/train")
FIELDS = ("states", "net", "hand_region_loads_n", "commands")


def challenge(active):
    """Tie break in generation order, before considering final results."""
    if not len(active) or not np.isfinite(active["initial"]["swept_mm"]).all():
        raise ValueError("Expected finite active training data")
    i = int(active["initial"]["swept_mm"].argmin())
    r = active[i]
    shard, slot = int(r["shard"]), int(r["slot"])
    stress = "stress" in active.dtype.names and bool(r["stress"])
    if shard not in (fit.challenge.TRAINING if stress else fit.TRAIN):
        raise ValueError("The film can only select a training case")
    return dict(
        shard=shard,
        index=slot,
        active_row=i,
        **({"stress": stress} if "stress" in active.dtype.names else {}),
        start_swept_mm=float(r["initial"]["swept_mm"]),
        end_swept_mm=float(r["result"]["swept_mm"]),
    )


def arm_training(root):
    return fit.read(root / "base/train/run.json")["kind"] == "g1-arm-handoff"


def arm_count(root):
    if not arm_training(root):
        return 0
    from g1_arm_snapshots import labels

    return len(list(labels(fit.read(root / "base/train/run.json"))))


def robust(root):
    return "stress_training" in fit.read(root / "entry/train/run.json")


def provenance(root, teacher, final):
    stages = (*FILES, "robust") if robust(root) else FILES
    extra = {}
    if arm_training(root):
        stages = tuple(key for key in stages if key != "apg")
        extra["source_sha256"] = fit.read(root / "base/train/run.json")["parent_sha256"]
    records = {path: file_sha256(root / path / "run.json") for path in stages}
    return dict(
        kind=KIND,
        dt=DT,
        court_sha256=final.manifest["court_sha256"],
        base_sha256=teacher.manifest["policy_sha256"],
        final_sha256=final.manifest["policy_sha256"],
        arena_sha256=file_sha256(root / "entry/arena/run.json"),
        training=records,
        **extra,
    )


def history(root):
    """Match frame captions to saved optimizer updates, including both ends."""
    if arm_training(root):
        from g1_arm_snapshots import labels

        yield from labels(fit.read(root / "base/train/run.json"))
        contact_stages = ()
    else:
        yield "base", 0
        contact_stages = ("apg",)
    optional = ("robust",) if robust(root) else ()
    for stage in (*contact_stages, "aim", "refined", *optional, "entry"):
        path = root / stage
        if stage == "entry":
            path /= "train"
        log = fit.read(path / "run.json")
        if stage == "entry":
            log = log["proposal"]
        key = "epoch" if stage in ("aim", "refined", "robust") else "update"
        values = [r[key] for r in log["history"]]
        if values[0] != 0 or sorted(set(values)) != values:
            raise ValueError("Invalid order of saved updates")
        for n in values[1:]:
            yield stage, n
    yield "export", 0


def stages(root, data, teacher, final, waves, *, stress_data=None, initial=None):
    base = root / "base"
    if arm_training(root):
        from fit_g1_arm_release import prepared
        from g1_arm_snapshots import controllers

        if initial is None:
            raise ValueError("Need the parent entry for the arm training film")
        _, model, after = prepared(base)
        yield from controllers(initial, base, teacher)
        prior = base / "train"
    else:
        _, model, start = fit.parent(base)
        yield teacher
        current = Snapshot(base / "deploy")
        prior = root / "apg"
        after = fit.read_contact(base, data, teacher, deepcopy(start), model, prior)
        for table in np.load(prior / "pulses.npy", allow_pickle=False)[1:]:
            current.policy = deepcopy(start)
            contact.fold(current.policy, table)
            yield current
    current = Snapshot(base / "deploy")
    rounds = [(prior, root / "aim"), (root / "aim", root / "refined")]
    if robust(root):
        rounds.append((root / "refined", root / "robust"))
    for previous, output in rounds:
        count = len(fit.read(output / "run.json")["history"])
        for k in range(1, count):
            current.policy = fit.restore_aim(
                base,
                data,
                teacher,
                model,
                deepcopy(after),
                previous,
                output,
                -1 if k == count - 1 else k,
                stress_data=stress_data if output.name == "robust" else None,
            )
            yield current
        after = current.policy
    for wave in waves[1:]:
        current.policy = deepcopy(after)
        entry.fold(current.policy, wave)
        yield current
    yield final


def evidence(shot):
    m = shot.metrics
    digest = sha256()
    for key in FIELDS:
        values = np.ascontiguousarray(getattr(shot, key))
        if not np.isfinite(values).all():
            raise ArithmeticError("Nonfinite native recording")
        digest.update(values.tobytes())
    scores = {
        key: m[key]
        for key in (
            "swish",
            "made",
            "motion_valid",
            "rim_contact",
            "board_contact",
            "free_radial_cm",
            "free_entry_deg",
            "clearance_lower_mm",
            "peak_demand_fraction",
            "release_s",
            "backspin_rad_s",
        )
    }
    return dict(trajectory_sha256=digest.hexdigest(), **scores)


def check_anchor(root, final, shot):
    recorded = load_recording(root / "entry/arena")
    if (
        recorded.run["policy_sha256"] != final.manifest["policy_sha256"]
        or recorded.run["court_sha256"] != final.manifest["court_sha256"]
        or not recorded.distal_capsules
    ):
        raise ValueError("A different policy produced the standard recording")
    for key in FIELDS:
        np.testing.assert_array_equal(getattr(shot, key), getattr(recorded, key)[FOCUS])


def validate_commands(commands, delay, *, arm_steps=0):
    """Aim and entry stages must always share the complete lift."""
    if (
        commands.ndim != 4
        or commands.shape[1:] != (2, STEPS, 29)
        or len(commands) < 3
        or not np.isfinite(commands).all()
    ):
        raise ValueError("Incomplete action history")
    if arm_steps:
        from g1_arm_snapshots import verify_prefix

        verify_prefix(commands, delay, arm_steps)
        commands = commands[arm_steps - 1 :]
        if len(commands) < 3:
            raise ValueError("Missing calibrated launches")
    for i, stop in enumerate((grip.START, grip.START + delay)):
        prefix = commands[:, i, :stop]
        np.testing.assert_array_equal(prefix, np.broadcast_to(prefix[0], prefix.shape))
    error = float(np.max(abs(commands[-2] - commands[-1])))
    if error >= 2.0e-5:
        raise ValueError("Exported controls differ from the final training update")
    return error


def selected(root):
    folder = root / "entry/train"
    return entry.verify(folder, fit.read(folder / "run.json"), fit.TRAIN)


@torch.no_grad()
def record(root, data, output, *, stress_data=None, initial=None):
    teacher, final = verified(root)
    header = provenance(root, teacher, final)
    active, waves = selected(root)
    case = challenge(active)
    s, i = case["shard"], case["index"]
    stress = case.get("stress", False)
    if stress:
        if stress_data is None:
            raise ValueError("Use the high-delay training collection")
        batch, sha = fit.trials.load(
            root / "base/deploy", teacher, stress_data, s, stress=True, split="train"
        )
    else:
        batch, sha = fit.selection(root / "base", data, teacher, s)
    if sha != next(
        x["releases_sha256"]
        for x in fit.read(root / "entry/train/run.json")[
            "stress_training" if stress else "training"
        ]
        if x["shard"] == s
    ):
        raise ValueError("Training releases changed")
    row = batch["launch"].reshape(-1)[i]
    entries, commands = [], []
    count = arm_count(root)
    timeline = history(root)
    for (stage, step), controller in zip(
        timeline,
        stages(
            root, data, teacher, final, waves, stress_data=stress_data, initial=initial
        ),
        strict=True,
    ):
        a, err = rollout(
            controller,
            SPOTS[FOCUS],
            mass=BALL_MASS,
            friction=0.9,
            court="arena",
            delay=0,
            offset=np.zeros(3),
        )
        current = row
        if len(entries) < count - 1:
            from g1_arm_snapshots import launch

            current = launch(root / "base/deploy/court.xml", controller, case, row)
        b, checks = arena(controller, s, i, current, stress=stress)
        if len(entries) < count:
            checks["policy_sha256"] = controller.manifest["policy_sha256"]
        if stage == "export":
            check_anchor(root, final, a)
        entries.append(
            dict(
                stage=stage,
                step=step,
                standard=evidence(a),
                training=evidence(b),
                standard_stream_error=err,
                launch_checks=checks,
            )
        )
        commands.append(np.stack([a.commands, b.commands]))
        print(
            stage,
            step,
            "error and clearance (mm)",
            *[
                round(x.metrics[k] * f, 4)
                for x in (a, b)
                for k, f in (("free_radial_cm", 10), ("clearance_lower_mm", 1))
            ],
            flush=True,
        )
    values = np.stack(commands)
    err = validate_commands(values, int(row["lag"]), arm_steps=count)
    if provenance(root, teacher, final) != header:
        raise ValueError("Training history changed")
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "run.json",
        dict(
            **header,
            case=case,
            release_sha256=write_array(output / "release.npy", np.array([row])),
            commands_sha256=write_array(output / "commands.npy", values),
            export_max_rad=err,
            updates=entries,
        ),
    )


def load(root, folder):
    """Score the saved motor commands a second time without the training corpus."""
    teacher, final = verified(root)
    info = fit.read(folder / "run.json")
    if any(info[k] != v for k, v in provenance(root, teacher, final).items()):
        raise ValueError("Different deployment or training history")
    active, _ = selected(root)
    case = challenge(active)
    if info["case"] != case or list(history(root)) != [
        (k["stage"], k["step"]) for k in info["updates"]
    ]:
        raise ValueError("Unexpected training trial or snapshot list")
    for name in ("release", "commands"):
        verify_samples(folder / f"{name}.npy", info[name + "_sha256"])
    rows = np.load(folder / "release.npy", allow_pickle=False)
    if rows.shape != (1,) or rows.dtype != LAUNCH_FORMAT:
        raise ValueError("Invalid selected release")
    spot, options = condition(
        case["shard"], case["index"], rows[0], stress=case.get("stress", False)
    )
    commands = np.load(folder / "commands.npy", allow_pickle=False)
    count = arm_count(root)
    if count:
        identities = [
            u["launch_checks"]["policy_sha256"] for u in info["updates"][:count]
        ]
        if (
            len(set(identities)) != count
            or identities[0] != info["source_sha256"]
            or identities[-1] != info["base_sha256"]
        ):
            raise ValueError("Different handoff controllers")
    if info["export_max_rad"] != validate_commands(
        commands, options["delay"], arm_steps=count
    ):
        raise ValueError("Different export accuracy")
    nominal = final.model(
        court="arena", mass=BALL_MASS, friction=0.9, radius=BALL_RADIUS
    )
    noisy = final.model(
        **{k: options[k] for k in ("court", "mass", "friction", "radius")}
    )
    options["rubber"].apply(noisy)
    options["dynamics"].apply(noisy)
    pairs = []
    for row, actions in zip(info["updates"], commands, strict=True):
        a = replay(nominal, SPOTS[FOCUS], applied_controls=actions[0], record_net=True)
        b = replay(
            noisy,
            spot,
            applied_controls=actions[1],
            offset=options["offset"],
            record_net=True,
        )
        if evidence(a) != row["standard"] or evidence(b) != row["training"]:
            raise ValueError("Different training trajectory, net or contacts")
        pairs.append((a, b))
    check_anchor(root, final, pairs[-1][0])
    return info, pairs, spot, options


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "data", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--stress-data", type=Path)
    parser.add_argument(
        "--initial", type=Path, help="Original entry for joint arm training"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    record(**vars(args))
    result, *_ = load(args.root, args.output)
    print("Verified", len(result["updates"]), "checkpoints")
