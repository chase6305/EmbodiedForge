"""Compile the local G1 contact films with per-frame fingertip measurements.

Each time reference comes from a rendered frame or an actual force sample.
The weights film replays optimizer checkpoints on a training example. The
corner film uses a development example and the arena clips use nominal shots.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from embodiedforge.basketball.finger_loads import SUPPORT, THRESHOLD_N, hold_signals
from embodiedforge.basketball.scene import DT, SIDES
from embodiedforge.runtime.hashing import file_sha256

FPS = 50


def read(path):
    return json.loads(path.read_bytes())


def verify(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Recording checksum mismatch for {path.name}")


def timeline(report):
    """Expand chapter runs using the recorded stride, repeat and held ticks."""
    rows = []
    for index, item in enumerate(report.get("timeline", report.get("plan", ()))):
        if (
            item["first"] != len(rows)
            or type(item["count"]) is not int
            or item["count"] <= 0
        ):
            raise ValueError("Movie chapters have a gap or an overlap")
        if "tick" in item:
            times = [item["tick"]] * item["count"]
        else:
            repeat = item["repeat"]
            times = [
                t
                for t in range(item["start_tick"], item["stop_tick"], item["stride"])
                for _ in range(repeat)
            ]
        if len(times) != item["count"] or any(
            type(t) is not int or t < 0 for t in times
        ):
            raise ValueError("Invalid simulation time in chapter")
        rows.extend((index, t) for t in times)
    if not rows or len(rows) != report["frames"]:
        raise ValueError("Missing video samples")
    return rows


def film(folder):
    info = read(folder / "report.json")
    path = folder / "replay.mp4"
    verify(path, info.get("video_sha256", info.get("sha256")))
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,r_frame_rate,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        timeout=25,
    )
    video = json.loads(out)["streams"][0]
    if (
        int(video["nb_frames"]) != info["frames"]
        or video["r_frame_rate"] != "50/1"
        or video["avg_frame_rate"] != "50/1"
        or info["fps"] != FPS
    ):
        raise ValueError(f"Different clock or duration in {path}")
    return info, timeline(info)


def forces(path, spots, steps):
    """Check position, clock and motor queue before reading each fingertip."""
    columns = [f"{side}_{finger}_tip_n" for side in SIDES for finger in SUPPORT]
    out = np.empty((len(spots), steps, len(SIDES), len(SUPPORT)))
    with path.open(encoding="utf-8", newline="") as f:
        records = csv.DictReader(f)
        for i, spot in enumerate(spots):
            for tick in range(steps):
                row = next(records, None)
                if (
                    row is None
                    or row["spot"] != spot
                    or int(row["tick"]) != tick
                    or int(row["command_tick"]) != tick
                    or float(row["time_ms"]) != tick * 2
                ):
                    raise ValueError("Unaligned or missing hand measurement")
                out[i, tick].flat = [float(row[k]) for k in columns]
        if next(records, None) is not None:
            raise ValueError("Extra hand measurements")
    if np.any(out < 0) or not np.isfinite(out).all():
        raise ValueError("Invalid fingertip force")
    return out


def measured(entry, digest):
    stats = read(entry / "sensors/shots.json")
    labels = stats["shots"]
    if (
        stats["policy_sha256"] != digest
        or stats["tick_ms"] != DT * 1e3
        or stats["delay_ticks"] != 0
    ):
        raise ValueError("Force log and release use different controllers or clocks")
    films = {}
    complete, frames = film(entry / "all-spots")
    n = complete["plan"][0]["stop_tick"]
    spots = [s["spot"] for s in labels]
    data = forces(entry / "sensors/hands.csv", spots, n)
    if [x["index"] for x in complete["plan"]] != list(range(len(labels))):
        raise ValueError("Missing spot from the full court replay")
    recorded = read(entry / "arena/run.json")
    values = hold_signals(data)
    for tag, (info, stamps) in [
        ("shots", film(entry / "shots")),
        ("all-spots", (complete, frames)),
    ]:
        if (
            info["policy_sha256"] != digest
            or info.get("recovery_sha256") != recorded.get("recovery_sha256")
            or stats.get("recovery_sha256") != recorded.get("recovery_sha256")
            or info["dt"] != DT
            or info["sides"] != list(SIDES)
            or info["tips"] != list(SUPPORT)
            or info["threshold_n"] != THRESHOLD_N
            or info["recordings"] != recorded["recordings"]
        ):
            raise ValueError("Shot footage and arena policy do not match")
        path = entry / tag / "forces.npz"
        verify(path, info["forces_sha256"])
        with np.load(path, allow_pickle=False) as table:
            if int(table["index"]) != info["force_index"] or not np.array_equal(
                table["tips_n"], data[info["force_index"]]
            ):
                raise ValueError("Movie and CSV tip forces do not match")
        for item in info["metrics"]:
            i = item["index"]
            if (
                item["spot"] != spots[i]
                or item["valid_swish"]
                != (labels[i]["motion_valid"] and labels[i]["swish"])
                or not np.isclose(
                    item["radial_mm"],
                    labels[i]["radial_cm"] * 10,
                    atol=1.0e-7,
                    rtol=0.0,
                )
                or any(abs(item[k] - arr[i]) > 1e-7 for k, arr in values.items())
            ):
                raise ValueError("Fingertip or shot summaries changed")
        if any(t >= n for _, t in stamps):
            raise ValueError("Movie extends beyond its force recording")
        films[tag] = info
    return films, data


def checkpoints(root):
    learn, frames = film(root / "learning")
    corner, ticks = film(root / "corner")
    training = {(s["index"], s["tick"]) for s in learn["samples"]}
    development = {(s["version"], s["tick"]) for s in corner["measurements"]}
    for j, t in frames:
        chapter = learn["timeline"][j]
        key = chapter["version"]
        if not (
            0 <= key < len(learn["history"])
            and (key, t) in training
            and (0, t) in training
        ):
            raise ValueError("Missing checkpoint measurements")
    if any((v, t) not in development for _, t in ticks for v in range(2)):
        raise ValueError("Missing development measurements")
    return dict(learning=learn, corner=corner)


def surface(entry, digest, recording, forces):
    """Preserve missing visual rays and unloaded velocities as JSON nulls."""
    from embodiedforge.basketball.hand_geometry import TIPS
    from embodiedforge.basketball.motion import CUP_END, SPOTS

    folder = entry / "surface"
    info = read(folder / "run.json")
    verify(folder / "tips.npz", info["tips_sha256"])
    verify(entry / "points/points.csv", info["points_sha256"])
    if (
        info["policy_sha256"] != digest
        or info["recording_sha256"] != recording
        or info["sides"] != list(SIDES)
        or info["tips"] != list(TIPS)
        or info["dt"] != DT
        or info["threshold_n"] != THRESHOLD_N
        or info["last_tick"] != CUP_END
        or [r["spot"] for r in info["shots"]] != [s.name for s in SPOTS]
    ):
        raise ValueError("Wrong hand surfaces or actuator clock")
    with np.load(folder / "tips.npz", allow_pickle=False) as table:
        data = table["samples"]
    if data.shape != (len(SPOTS), CUP_END + 1, 2, len(TIPS)):
        raise ValueError("Expected full tip histories")
    active = data["normal_n"] > 1.0e-6
    if not data["visible"][active].all() or np.any(data["normal_n"] < 0):
        raise ValueError("Missing tip surface at a contact")
    order = [tuple(TIPS).index(k) for k in SUPPORT]
    np.testing.assert_allclose(
        data["normal_n"][..., order], forces[:, : CUP_END + 1], atol=1e-6, rtol=0.0
    )
    samples = np.stack(
        [
            np.round(data[name], 5)
            for name in ("normal_n", "mesh_mm", "collider_mm", "speed_mm_s")
        ],
        axis=-1,
    )
    if not np.isfinite(samples).all():
        raise ValueError("Invalid contact measurement")
    values = samples.astype(object)
    values[..., 1][~data["visible"]] = None
    values[..., 3][~active] = None
    return dict(samples=values.tolist(), summary=info["all_parts"], tips=list(TIPS))


def grasp(entry, digest, recording):
    """Publish actual unclamped distances. The geometry bound is conditional."""
    from embodiedforge.basketball.motion import CUP_END, SPOTS

    folder = entry / "grasp"
    info = read(folder / "run.json")
    verify(folder / "distances.npz", info["distances_sha256"])
    certificate = info["geometry"]
    if (
        info["policy_sha256"] != digest
        or info["recording_sha256"] != recording
        or info["sides"] != list(SIDES)
        or info["shots"] != len(SPOTS)
        or info["last_tick"] != CUP_END
        or certificate["tips"] != ["index", "middle", "ring"]
        or certificate["minimum_tip_gap_mm"] != -1.1
        or certificate["maximum_tip_gap_mm"] != 0
        or certificate["radius_mm"] != 120
        or certificate["minimum_housing_gap_mm"] != 0
        or certificate["mirrored_y_min_mm"] != 0
        or certificate["proximal_lower_bound_mm"] < 2.6
    ):
        raise ValueError("Different court or fixed-hand geometry")
    with np.load(folder / "distances.npz", allow_pickle=False) as src:
        data = np.stack([src["palm_mm"], src["thumb_mm"]], axis=-1)
        actual = src["applicable"]
        lower = src["proximal_mm"]
    expected = (len(SPOTS), CUP_END + 1, len(SIDES))
    if (
        data.shape != (*expected, 2)
        or actual.shape != expected
        or actual.dtype != np.bool_
        or lower.shape != expected
        or not np.isfinite(data).all()
        or not np.isfinite(lower).all()
        or not actual.any(axis=(0, 1)).all()
        or lower[actual].min() < certificate["proximal_lower_bound_mm"]
    ):
        raise ValueError("Incomplete or inconsistent palm and thumb measurements")
    for j, name in enumerate(SIDES):
        for k, region in enumerate(("palm", "thumb")):
            record = info["nominal"][name][region]
            np.testing.assert_allclose(
                data[:, :, j, k].min(), record["minimum_mm"], atol=1e-10, rtol=0
            )
    return dict(gaps=data.round(5).tolist(), minimum=float(data.min()))


def session(root, *, split="validation"):
    if split not in ("development", "validation"):
        raise ValueError("Choose a development or validation replay")
    entry = root / "entry"
    frozen = read(root / "frozen.json")
    digest = frozen["policy_sha256"]
    for filename, sha in frozen["bundle"].items():
        verify(entry / filename, sha)
    verify(entry / "deploy/policy.onnx", digest)
    base = entry
    returning = frozen["kind"] == "g1-finger-contact-release"
    if returning:
        entry = root / "arm_return"
    films, data = measured(entry, digest)
    if returning:
        import g1_pair_review

        films.update(g1_pair_review.checkpoints(root, film, base, entry))
    elif frozen["kind"] == "g1-palm-pickup-release":
        import g1_palm_review

        films.update(g1_palm_review.checkpoints(root, film))
    else:
        films.update(checkpoints(root))
    validation = read(base / split / "run.json")
    arena = read(entry / f"{split}-arena/run.json")
    verify(base / split / "run.json", arena["evaluation_sha256"])
    extra = {}
    if returning:
        import evaluate_g1_hold as evaluation
        from audit_g1_hold_arena import return_identity

        files = return_identity(base / "deploy", entry / "deploy")
        if (
            arena["kind"] != "g1-arm-return-arena"
            or validation["files"] != evaluation.identity(base / "deploy")
            or arena["return_files"] != files
            or films["shots"]["recovery_sha256"] != files["recovery.npz"]
        ):
            raise ValueError("Return verification does not match both controllers")
        extra["recovery"] = files["recovery.npz"]
        extra["settled"] = read(entry / "sensors/shots.json")["stable_swishes"]
        if split == "validation":
            import g1_return_review as checks

            if (entry / "settling").exists():
                extra["settling"] = checks.settling(
                    entry / "settling", base / split / "selection.json", files
                )
            if (entry / "substeps").exists():
                extra["substeps"] = checks.substeps(entry / "substeps", files)
            if (entry / "paired").exists():
                extra["paired"] = checks.paired(entry / "paired", base)

    if (
        validation["policy"] != digest
        or arena["policy"] != digest
        or validation["split"] != split
        or arena["split"] != split
        or validation["substeps"] != 1
    ):
        raise ValueError("Validation does not refer to this native release")
    inspect = read(entry / "inspect/gaps.json")
    verify(entry / "inspect/index.html", inspect["viewer_sha256"])
    if (
        inspect["current"]["policy_sha256"] != digest
        or inspect["current"]["recording_sha256"]
        != films["shots"]["recordings"]["policy"]["sha256"]
    ):
        raise ValueError("Wrong tracking data in the 3-D viewer")
    return dict(
        **extra,
        films=films,
        forces=data.tolist(),
        digest=digest,
        fps=FPS,
        threshold=THRESHOLD_N,
        split=split,
        validation=validation["total"],
        arena=arena["total"],
        surface=surface(entry, digest, inspect["current"]["recording_sha256"], data),
        inspector=inspect["current"]["shots"],
        grasp=grasp(entry, digest, inspect["current"]["recording_sha256"]),
    )


def page(payload, *, standalone=False):
    src = Path(__file__).with_name("g1_hold.html").read_text(encoding="utf-8")
    data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    # The contact and arm-return films each occupy a comparison/ folder.
    # Preserve their separate roots when the viewer moves to the ZIP root.
    standalone_base = "throw/" if "recovery" in payload else ""
    src = src.replace("__TRAINING_ROOT__", standalone_base if standalone else "../")
    return src.replace("__HOLD_SESSION__", data.replace("<", "\\u003c"))


def build(root, *, split="validation"):
    html = page(session(root, split=split))
    folder = (
        "arm_return"
        if read(root / "frozen.json")["kind"] == "g1-finger-contact-release"
        else "entry"
    )
    output = root / folder / "review.html"
    temporary = output.with_suffix(".html.part")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(output)
    print(output, file_sha256(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--split", choices=("development", "validation"), default="validation"
    )
    build(**vars(parser.parse_args()))
