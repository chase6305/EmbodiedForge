"""Local 3-D inspection of the training checkpoints and paired drive trials."""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_g1_drive_transfer import stance_check, verified_pairs
from record_g1_training import load
from render_g1_progress import STAGES
from review_g1_3d import _hand_shapes, encode_track, publish, track

from embodiedforge.basketball.motion import SPOTS, STEPS, Spot
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.replay import replay
from embodiedforge.basketball.scene import FITTED_COURTS, build_scene
from embodiedforge.runtime.hashing import file_sha256


def training_tracks(root, history, checkpoints, source):
    """Score saved controls again and check the source used for each trace."""
    model = build_scene(source, form="adaptive", court="arena")
    record = load_recording(root / "arena")
    log = root / "progress/progress.json"
    if file_sha256(log) != file_sha256(history / "progress.json"):
        raise ValueError("Training history differs from the published scores")
    entries = json.loads(log.read_bytes())["snapshots"]
    manifest = json.loads((root / "deploy/manifest.json").read_bytes())
    if (
        entries[-1]["checkpoint_sha256"] != manifest["checkpoint_sha256"]
        or record.run["policy_sha256"] != manifest["policy_sha256"]
        or manifest["policy_sha256"] != file_sha256(root / "deploy/policy.onnx")
    ):
        raise ValueError("Training and deployment refer to different policies")
    tracks = [track(model, record, "部署策略")]
    for i in checkpoints:
        saved = load(history, i)
        entry = entries[i]
        if entry["checkpoint_sha256"] != file_sha256(
            root / f"train/snapshots/{i:04}.json"
        ):
            raise ValueError(f"Snapshot {i} differs from the published checkpoint")
        checks = []
        state_error = net_error = 0.0
        for idx, spot in enumerate(SPOTS):
            r = replay(
                model, spot, applied_controls=saved.commands[idx], record_net=True
            )
            for key in ("made", "swish", "motion_valid", "release_s"):
                if r.metrics[key] != saved.shots[idx][key]:
                    raise ValueError(f"Score mismatch at {i}, {spot.name}")
            np.testing.assert_allclose(
                r.hand_region_loads_n, saved.hand_region_loads_n[idx], atol=1e-6, rtol=0
            )
            state_error = max(
                state_error, float(np.max(np.abs(r.states - saved.states[idx])))
            )
            net_error = max(net_error, float(np.max(np.abs(r.net - saved.net[idx]))))
            checks.append(r)
        if state_error > 1e-7 or net_error > 2e-6:
            raise ValueError(f"Recording mismatch at {i}")
        label = f"{STAGES[entry['stage']]} · {entry['updates']}" if i else "训练前"
        item = encode_track(
            label,
            entry["checkpoint_sha256"],
            SPOTS,
            checks,
            state_error=state_error,
            net_error=net_error,
        )
        item["file"] = f"train/snapshots/{i:04}.json"
        tracks.append(item)
    return tracks


def challenge_tracks(root, indices):
    """Join two paired reports only at identical trials with a common actor."""
    first, left = verified_pairs(root, indices)
    second, right = verified_pairs(root / "arc", indices, previous=root / "deploy")
    if first["current"]["policy_sha256"] != second["previous"]["policy_sha256"]:
        raise ValueError("Missing intermediate deployment")
    spots = []
    for (i, a, checks), (j, b, final) in zip(left, right, strict=True):
        if i != j or a != b:
            raise ValueError("The paired world or noise stream differs")
        np.testing.assert_array_equal(checks[1].states, final[0].states)
        np.testing.assert_array_equal(checks[1].net, final[0].net)
        spots.append(Spot(**a["spot"]))
    tracks = []
    for label, info, rows, n in (
        ("高弧线", second["current"], right, 1),
        ("驱动反馈", first["current"], left, 1),
        ("原策略", first["previous"], left, 0),
    ):
        records = [r[n] for _, _, r in rows]
        item = encode_track(
            label,
            info["policy_sha256"],
            spots,
            records,
            state_error=info["max_state_error"],
            net_error=0.0,
        )
        item["file"] = "policy.onnx"
        tracks.append(item)
    return tracks


def deployment_tracks(
    root, source, *, release=False, guide=False, surface=False, free_start=None
):
    """Re-simulate the deployed actors' arena commands at all 16 spots."""
    tracks = []
    stages = [("grip", "双指投篮"), ("final", "优化前")]
    if release or guide:
        stages.insert(0, ("release", "减力与校准"))
    if guide:
        stages.insert(0, ("guide", "左手撤离"))
    if surface:
        stages = [
            ("surface", "内收后重训"),
            ("balance", "原碰撞体"),
            ("transfer", "仅换碰撞体"),
        ]
    if free_start is not None:
        stages = [
            ("settle", "接球后重训"),
            ("steady", "托球起步"),
            ("opening", "接球未重训"),
        ]
        if free_start == "power":
            stages[0:0] = [("power", "双臂训练与瞄准"), ("aimed", "右腕训练与瞄准")]
        elif free_start != "settle":
            stages.insert(0, (free_start, "接球与出手精调"))
    models = {}
    for name, label in stages:
        if name in ("transfer", "opening"):
            parent = root / ("surface" if name == "transfer" else "settle")
            arena, deploy = parent / "transfer", parent / "base"
        else:
            arena, deploy = root / name / "arena", root / name / "deploy"
        record = load_recording(arena)
        if free_start is not None and record.free_start != (name != "steady"):
            raise ValueError(f"Unexpected starting pose for {name}")
        manifest = json.loads((deploy / "manifest.json").read_bytes())
        for file, key in (
            ("policy.onnx", "policy_sha256"),
            ("court.xml", "court_sha256"),
        ):
            digest = file_sha256(deploy / file)
            if digest != record.run[key] or digest != manifest[key]:
                raise ValueError(f"Deployment and recording disagree for {name}")
        key = record.run["court_sha256"]
        if key not in models:
            models[key] = build_scene(
                deploy / "court.xml", form="adaptive", court="arena"
            )
        tracks.append(track(models[key], record, label))
    return tracks


def stance_tracks(
    root, indices, *, grip=False, balance=False, steady=False, plant=False
):
    """Both policies run with the same ball, motors and measurement noise."""
    name, prior, report_name = (
        ("grip", "push", "post") if grip else ("final", "arc", "paired")
    )
    if balance:
        name, prior, report_name = "balance", "guide", "post"
    if steady:
        name, prior, report_name = "steady", "surface", "slow"
    if plant:
        name, prior, report_name = "plant", "power", "recheck"
    folder = root / name
    if indices is None:
        with (folder / report_name / "pairs.jsonl").open(encoding="utf-8") as log:
            indices = [
                i
                for i, line in enumerate(log)
                if json.loads(line)["previous"]["foot_min_n"] == 0
            ]
    report, pairs = verified_pairs(
        folder, indices, previous=root / prior / "deploy", report_name=report_name
    )
    spots = []
    for _, trial, replays in pairs:
        stance_check(*replays, trial["delay"])
        spots.append(Spot(**trial["spot"]))
    tracks = []
    for i, key, label in ((0, "previous", "优化前"), (1, "current", "优化后")):
        info = report[key]
        item = encode_track(
            label,
            info["policy_sha256"],
            spots,
            [records[i] for _, _, records in pairs],
            state_error=info["max_state_error"],
            net_error=0.0,
        )
        item["file"] = "policy.onnx"
        if info.get("court_sha256") in FITTED_COURTS:
            directory = root / (prior if i == 0 else name) / "deploy"
            physical = build_scene(directory / "court.xml", form="adaptive")
            item["shapes"] = _hand_shapes(physical)["shapes"]
        tracks.append(item)
    tick = tracks[0]["shots"][0]["lightest"]
    return (
        tracks,
        f"take=0&compare=1&spot=0&tick={tick}&view=right&loads=feet&zoom=1.28&pitch=3&yaw=28&pan=0,0,-0.24",
    )


def export(
    root,
    output,
    *,
    g1=None,
    history=None,
    indices=None,
    stance=False,
    hands=False,
    grip=False,
    release=False,
    guide=False,
    balance=False,
    surface=False,
    steady=False,
    plant=False,
    free_start=None,
):
    if (
        sum(
            (
                release,
                guide,
                grip,
                balance,
                surface,
                steady,
                plant,
                free_start is not None,
            )
        )
        > 1
    ):
        raise ValueError("Select one comparison group")
    deployments = release or guide or surface or free_start is not None
    if deployments and (history is not None or hands or indices is not None or stance):
        raise ValueError("Use the complete arena for this comparison")
    if (balance or steady or plant) and not stance:
        raise ValueError("Use --balance, --steady or --plant with --stance")
    if grip and (history is not None or hands or (indices is not None and not stance)):
        raise ValueError(
            "--grip compares deployments, with --indices only for --stance"
        )
    if hands and (stance or history is None):
        raise ValueError("Hand training review requires a checkpoint history")
    if stance:
        if history is not None:
            raise ValueError("Choose either paired stance trials or training history")
        tracks, initial = stance_tracks(
            root, indices, grip=grip, balance=balance, steady=steady, plant=plant
        )
    elif hands or grip or deployments:
        tracks = (
            deployment_tracks(
                root,
                g1,
                release=release,
                guide=guide,
                surface=surface,
                free_start=free_start,
            )
            if grip or deployments
            else training_tracks(
                root / "push",
                history,
                indices if indices is not None else [0, 2, 4, 9],
                g1,
            )
        )
        initial = (
            "take=0&compare=1&view=ball&loads=hands&spot=5&tick=250&glass=1&tips=1"
            "&zoom=1.36&pan=0,0,-0.096&yaw=-37&pitch=-3&rate=.1"
        )
        if guide or surface:
            initial = (
                "take=0&compare=1&view=ball&loads=hands&spot=12&tick=241&glass=1&tips=1"
                "&zoom=1.42&pan=0,0,-0.063&yaw=140&pitch=4&rate=.1"
            )
        if free_start is not None:
            before = 1 if free_start in ("settle", "power") else 2
            initial = (
                f"take=0&compare={before}&view=ball&loads=hands&spot=5&tick=0&glass=1&tips=1"
                "&zoom=1.35&pan=0,0,-0.072&yaw=100&pitch=2&rate=.1"
            )
            if free_start == "power":
                initial = (
                    "take=0&compare=1&view=ball&loads=hands&spot=5&tick=247&glass=1&tips=1"
                    "&zoom=1.25&pan=0,0,-0.096&yaw=-37&pitch=-3&rate=.1"
                )
    elif history is not None:
        tracks = training_tracks(
            root / "arc", history, indices if indices is not None else [2, 0], g1
        )
        initial = "take=0&view=hands&spot=5&tick=236&yaw=190&pitch=3&zoom=1.45"
    else:
        tracks = challenge_tracks(root, indices if indices is not None else [302, 89])
        initial = "take=0&compare=1&view=net&spot=0&tick=720"
    output.mkdir(parents=True, exist_ok=False)
    return publish(
        output,
        root / "notices",
        g1,
        tracks,
        "arena",
        True,
        STEPS + 1,
        form="adaptive",
        initial_view=initial,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--g1", type=Path)
    p.add_argument(
        "--history",
        type=Path,
        help="Use the training cache instead of paired drive trials",
    )
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--stance", action="store_true", help=stance_tracks.__doc__)
    p.add_argument("--grip", action="store_true", help=deployment_tracks.__doc__)
    p.add_argument("--guide", action="store_true", help="Compare guide-hand withdrawal")
    p.add_argument("--balance", action="store_true", help="Review near-shot support")
    p.add_argument("--steady", action="store_true", help="Review slow-drive support")
    p.add_argument(
        "--plant", action="store_true", help="Review support after the two-arm fit"
    )
    p.add_argument(
        "--free-start",
        nargs="?",
        const="settle",
        metavar="STAGE",
        help="Compare the held ball, free start, retraining and optional final stage",
    )
    p.add_argument(
        "--surface",
        action="store_true",
        help="Compare fitted fingertips before and after training",
    )
    p.add_argument(
        "--release",
        action="store_true",
        help="Include the low-load release and residual fit",
    )
    p.add_argument(
        "--hands", action="store_true", help="Compare the two-finger training snapshots"
    )
    print(export(**vars(p.parse_args())))
