"""Build the offline G1 contact review from a completed evaluation directory.

Verify paired trials, sources and per-shot counts before publishing. The movie
and pressure chart use the same tick list, including repeated frames and the
wide-angle replay. The web page has no dependency on a server.
"""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from render_g1_adaptive import FPS, _timeline

from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.artifacts import write_json
from embodiedforge.runtime.hashing import file_sha256

FORMS = ("cupped", "adaptive")
FIELDS = (
    "shots",
    "made",
    "valid_swishes",
    "shots_with_guard_load",
    "shots_with_saturation",
)
CONDITIONS = (
    "name",
    "distance",
    "angle",
    "aim_error",
    "delay_ticks",
    "mass_kg",
    "friction",
    "offset_m",
)


def _read(path):
    return json.loads(path.read_bytes())


def _check(value, expected, name):
    if value != expected:
        raise ValueError(
            f"Unexpected {name}: {str(value)[:180]} vs {str(expected)[:180]}"
        )


def _counts(folder, summaries, *, paired=False):
    counts = defaultdict(lambda: dict.fromkeys(FIELDS, 0))
    previous = None
    with (folder / "shots.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if paired:
                key = row["form"]
                _check(key, FORMS[previous is not None], "order of paired trials")
                trial = [row[k] for k in CONDITIONS]
                if previous is not None:
                    _check(trial, previous, "identical initial conditions")
                    previous = None
                else:
                    previous = trial
            else:
                key = row["scenario"]
            item = counts[key]
            item["shots"] += 1
            item["made"] += int(row["made"])
            item["valid_swishes"] += int(row["swish"] and row["motion_valid"])
            item["shots_with_guard_load"] += int(
                any(row["hands"][s].get("guard_contact_steps", 0) for s in SIDES)
            )
            item["shots_with_saturation"] += int(row["saturated_joints"] > 0)
    _check(previous, None, "last pair")
    _check(set(counts), set(summaries), "scenario names")
    for key, item in counts.items():
        for k, v in item.items():
            _check(v, summaries[key][k], key + " " + k)
    return counts


def groups(root, policy):
    report = {}
    for key in ("arena", "generalization", "stress", "limits", "drives"):
        folder = root / key
        run = _read(folder / "run.json")
        _check(run["policy_sha256"], policy, key + " policy")
        summary = _read(folder / "summary.json")
        _check(run["summaries"], summary, key + " summaries")
        counts = _counts(folder, summary)
        if key in ("arena", "generalization"):
            names = ["policy" if key == "arena" else "holdout"]
        else:
            names = [k for k in counts if k not in ("policy", "holdout", "reference")]
        report[key] = {
            "seed": run["seed"],
            "scenarios": names,
            **{k: sum(counts[n][k] for n in names) for k in FIELDS},
            **{
                k: max(summary[n][k] for n in names)
                for k in (
                    "max_radial_cm",
                    "max_hand_contact_breaks",
                    "max_first_hand_load_ms",
                )
            },
        }
    return report


def movie(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,nb_frames,width,height,avg_frame_rate,duration",
            "-of",
            "json",
            str(path),
        ],
        timeout=15,
    )
    (meta,) = json.loads(raw)["streams"]
    _check(meta["avg_frame_rate"], f"{FPS}/1", "video FPS")
    return {**meta, "sha256": file_sha256(path)}


def motion(folder, frames):
    info = _read(folder / "comparison.json")
    _check(file_sha256(folder / "poses.npz"), info["poses_sha256"], "paired states")
    _check(file_sha256(folder / "contact.csv"), info["contact_sha256"], "force table")
    with np.load(folder / "poses.npz", allow_pickle=False) as data:
        playback = list(_timeline(info, data))
        ticks = [a[0] for a in playback]
        close_frames = next(i for i, item in enumerate(playback) if item[-1])
        _check(len(ticks), frames, "comparison video length")
        history = {f: {s: [] for s in SIDES} for f in FORMS}
        with (folder / "contact.csv").open() as stream:
            for row in csv.DictReader(stream):
                form, side = row["form"], row["side"]
                samples = history[form][side]
                _check(int(row["time_ms"]), 2 * len(samples), "sensor clock")
                samples.append(
                    [
                        float(row[k])
                        for k in (
                            "support_n",
                            "housing_n",
                            "housing_gap_mm",
                            *(s + "_n" for s in REGIONS),
                        )
                    ]
                )
        for form in FORMS:
            for j, side in enumerate(SIDES):
                x = np.asarray(history[form][side])
                np.testing.assert_allclose(
                    x[:, 1], data[form + "_guards"][:, j], rtol=1e-10
                )
                np.testing.assert_allclose(
                    x[:, 2], data[form + "_gaps_mm"][:, j], rtol=1e-10
                )
                np.testing.assert_allclose(
                    x[:, 3:], data[form + "_forces"][:, j], rtol=1e-10
                )
                np.testing.assert_allclose(x[:, 0], x[:, 3:].sum(1), rtol=1e-10)
                history[form][side] = x.round(5).tolist()
        peak = int(data["cupped_guards"][:, 0].argmax())
    return info, dict(
        ticks=ticks, fps=FPS, history=history, peak=peak, close_frames=close_frames
    )


def _ablation(root, transfer):
    report = _read(root / "ablation/summary.json")
    path = root / "ablation/shots.jsonl"
    _check(file_sha256(path), report["shots_sha256"], "fixed history replay")
    _check(report["transfer_sha256"], transfer["shots_sha256"], "ablation conditions")
    _check(report["measured"], transfer["adaptive"], "measured history")
    _check(
        report["policy_sha256"], transfer["adaptive"]["policy_sha256"], "ablation actor"
    )
    with (root / "transfer/shots.jsonl").open() as f, path.open() as fixed:
        measured = (r for r in map(json.loads, f) if r["form"] == "adaptive")
        total = made = valid = breaks = guard = 0
        for a, b in zip(measured, map(json.loads, fixed), strict=True):
            for k in CONDITIONS:
                _check(b[k], a[k], "fixed history " + k)
            total += 1
            made += b["made"]
            valid += b["swish"] and b["motion_valid"]
            breaks += any(b["hands"][s]["contact_breaks"] for s in SIDES)
            guard += any(b["hands"][s]["guard_contact_steps"] for s in SIDES)
    for k, v in dict(
        shots=total,
        made=made,
        valid_swishes=valid,
        shots_with_contact_breaks=breaks,
        shots_with_guard_load=guard,
    ).items():
        _check(v, report["fixed"][k], "fixed history " + k)
    return report["fixed"]


def publish(root):
    transfer = _read(root / "transfer/summary.json")
    _check(
        file_sha256(root / "transfer/shots.jsonl"),
        transfer["shots_sha256"],
        "paired draws",
    )
    _counts(root / "transfer", {f: transfer[f] for f in FORMS}, paired=True)
    videos = {
        k: movie(root / k / "replay.mp4") for k in ("comparison", "realtime", "film")
    }
    pair, signals = motion(root / "comparison", int(videos["comparison"]["nb_frames"]))
    records = _read(root / "arena/run.json")
    policy = records["policy_sha256"]
    checks = {}
    for name in (
        "audit-310",
        "audit-native310",
        "audit-mujoco",
        "audit-batch",
        "gradcheck-base",
        "gradcheck-mujoco",
        "gradcheck-mjbatch",
    ):
        payload = _read(root / (name + ".json"))
        _check(payload["passed"], True, name)
        checks[name] = {
            k: payload[k]
            for k in (
                "passed",
                "physics",
                "shots",
                "max_ball_position_delta_m",
                "max_net_coordinate_delta_m",
                "max_control_rad",
                "mujoco",
                "horizon",
            )
            if k in payload
        }
    for form, folder in zip(FORMS, (root / "baseline", root), strict=True):
        digest = file_sha256(folder / "deploy/policy.onnx")
        _check(digest, pair[form]["policy_sha256"], form + " paired throw")
        _check(digest, transfer[form]["policy_sha256"], form + " transfer")
    _check(file_sha256(root / "deploy/policy.onnx"), policy, "ONNX actor")
    manifest = _read(root / "deploy/manifest.json")
    _check(
        file_sha256(root / "train/checkpoint.json"),
        manifest["checkpoint_sha256"],
        "checkpoint",
    )
    _check(file_sha256(root / "deploy/court.xml"), manifest["court_sha256"], "court")
    recording = file_sha256(root / "arena/replays.npz")
    _check(recording, records["recordings"]["policy"]["sha256"], "arena recording")
    for key in ("inspect", "comparison/inspect"):
        _check(
            file_sha256(root / key / "index.html"),
            _read(root / key / "run.json")["sha256"],
            key,
        )
    surface = {}
    for key, source in (
        ("points", recording),
        ("comparison/mesh", pair["poses_sha256"]),
    ):
        report = _read(root / key / "summary.json")
        _check(report["adaptive"]["source"], source, key + " source")
        _check(
            report["points_sha256"],
            file_sha256(root / key / "points.csv"),
            key + " CSV",
        )
        surface[key] = report["adaptive"]
    evidence = dict(
        simulation_only=True,
        policy_sha256=policy,
        checkpoint_sha256=manifest["checkpoint_sha256"],
        motion_sha256=manifest["contract"]["motion_sha256"],
        recordings_sha256=recording,
        parity_probes=manifest["parity_probes"],
        max_delta_rad=manifest["max_delta_rad"],
        inference=records["inference"],
        checks=checks,
        groups=groups(root, policy),
        paired=transfer,
        fixed_history=_ablation(root, transfer),
        surfaces=surface,
        videos=videos,
        comparison={
            k: pair[k]
            for k in (
                "poses_sha256",
                "contact_sha256",
                "mass_kg",
                "friction",
                "distance_m",
                "dt_s",
            )
        },
    )
    signals.update(
        report=evidence,
        events={
            f: {
                s: {
                    **pair[f][s],
                    "last_ms": round(
                        1000 * pair[f]["metrics"]["hands"][s]["last_load_s"]
                    ),
                }
                for s in SIDES
            }
            for f in FORMS
        },
    )
    template = Path(__file__).with_name("g1_adaptive.html").read_text()
    data = json.dumps(
        signals, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    page = template.replace("__G1_DATA__", data)
    write_json(root / "evidence.json", evidence)
    (root / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    publish(**vars(parser.parse_args()))
