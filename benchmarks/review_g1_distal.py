"""Build a local G1 contact and training replay with physical time alignment.

The viewer works with file URLs. Only page data is embedded. Each video
remains in its own verified experiment directory. Training frames refer to
two actual shots. Never attach standard-shot loads to the noisy shot.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch
from audit_g1_ball_balance import HORIZON
from record_g1_distal_policy import load
from render_g1_contact_shapes import contact_sequence, contact_timeline
from render_g1_distal_policy import Film, stage_name
from render_g1_training import FOCUS, LONG
from review_g1_shot import check, inside_chart, read, verify_finger_roll

from embodiedforge.basketball.hand_geometry import REGIONS, HandFit
from embodiedforge.basketball.motion import SPOTS
from embodiedforge.basketball.recording import load_recording
from embodiedforge.basketball.scene import DISTAL_COURTS, DT, SIDES

FILMS = {
    "training": "训练过程",
    "clean": "完整投篮",
    "shapes": "碰撞体",
    "inside": "球心视角",
    "section": "接触剖面",
    "finger_roll": "指尖滚动",
    "forces": "受力平衡",
    "hand_camera": "手部近景",
    "hand_motion": "慢动作",
    "transfer": "交接对照",
    "comparison": "留出复测",
}
SEQUENCES = {
    "opening": "远投",
    "formation": "全部点位",
    "hands": "双手托球",
    "guide": "左手撤离",
    "release": "压腕出手",
    "follow": "随球动作",
    "flight": "飞行弧线",
    "net": "过圈",
    "normal": "原速投篮",
    "finale": "多点回放",
}
TIPS = ("index", "middle", "ring", "little")


def film_info(folder):
    info = read(folder / "run.json")
    path = folder / "replay.mp4"
    check(path, info["video_sha256"])
    output = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-threads",
            "1",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,r_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        timeout=20,
    )
    track = json.loads(output)["streams"][0]
    if (
        int(track["nb_frames"]) != info["frames"]
        or track["r_frame_rate"] != "50/1"
        # Earlier finger-roll manifests store dt only in the checked distal report.
        or info.get("dt", DT if info["kind"] == "g1-finger-roll" else None) != DT
        or info["fps"] != 50
    ):
        raise ValueError(f"Incorrect video clock for {folder}")
    return info


def capture_timeline(key, run, record):
    """Map every frame to the true recorded spot and tick, including holds."""
    marks = []
    ticks = []
    spots = []
    chapters = run["chapters"]

    def extend(t, count=1, spot=FOCUS):
        if count < 1 or t < 0 or not -1 <= spot < len(SPOTS):
            raise ValueError("Invalid capture frame")
        ticks.extend([t] * count)
        spots.extend([spot] * count)

    def mark(label, index):
        if not 0 <= index < run["frames"]:
            raise ValueError("Invalid chapter position")
        marks.append([label, index])

    def expect(index):
        if len(ticks) != index:
            raise ValueError(f"Misaligned frame in {key}")

    if key == "clean":
        for c in chapters:
            expect(c["start_frame"])
            mode = c["name"]
            spot = {"opening": LONG, "normal": 7, "formation": -1, "finale": -1}.get(
                mode, FOCUS
            )
            mark(SEQUENCES[mode], len(ticks))
            for t in range(c["first"], c["stop"], c["step"]):
                extend(t, spot=spot)
            if c["hold"]:
                extend(ticks[-1], c["hold"], spot)
    elif key == "shapes":
        cuts = contact_sequence(record, FOCUS, transfer=run["transfer"])
        if contact_timeline(cuts)[0] != chapters:
            raise ValueError("Changed fingertip contact timeline")
        for c in chapters:
            expect(c["start_frame"])
            for t in range(c["start"], c["end"] + 1):
                if t == c["end"]:
                    mark(c["label"], len(ticks))
                extend(t, 1 + (c["hold"] if t == c["end"] else 0))
    elif key in ("section", "finger_roll"):
        cut = key == "section"
        for c in chapters:
            expect(c["start_frame"])
            spot = FOCUS if cut else c["index"]
            focus = c["focus"] if cut else c["focus"]["tick"]
            for tick in range(c["first"], c["last"] + 1):
                if tick == focus:
                    expect(c["focus_frame"])
                    mark(c["title"], len(ticks))
                if cut and tick == c["last"]:
                    expect(c["last_frame"])
                if cut:
                    count = (
                        1
                        + 55 * (tick == 0)
                        + 77 * (tick == focus)
                        + 23 * (tick == c["last"])
                    )
                else:
                    count = run["hold"] if tick == focus else 1
                extend(tick, count, spot)
    elif key in ("inside", "forces"):
        inside = key == "inside"
        points = {c["tick" if inside else "focus_tick"]: c for c in chapters}
        for tick in range(run["stop"] if inside else HORIZON):
            if tick in points:
                c = points[tick]
                expect(c["focus_frame"])
                mark(c["title"], len(ticks))
                extend(tick, 1 + run["hold"] if inside else 64)
            else:
                extend(tick)
    elif key in ("hand_camera", "hand_motion"):
        from render_g1_hand_camera import schedule

        plan = list(schedule(detail_only=run["detail_only"], clean=run["clean"]))
        if plan != [
            {k: v for k, v in row.items() if k != "image_sha256"}
            for row in run["timeline"]
        ]:
            raise ValueError("Changed hand camera clock")
        for row in plan:
            expect(row["frame"])
            extend(row["tick"], row["count"])
        for c in chapters:
            mark(c["title"], c["frame"])
    else:
        raise ValueError("Unknown capture")
    expect(run["frames"])
    if not marks or any(
        b[1] <= a[1] for a, b in zip(marks[:-1], marks[1:], strict=True)
    ):
        raise ValueError("Missing or unordered video marks")
    return dict(ticks=ticks, spots=spots, marks=marks)


def paired_hands(spans, before, after):
    """Only compare the two occurrences of the same delayed training throw."""
    frames = [(start, tick) for start, _, mode, tick in spans if mode == "hands"]
    ticks = np.asarray([tick for _, tick in frames], dtype=int)
    if (
        not frames
        or not np.all(np.diff(ticks) == 1)
        or ticks[0] < 0
        or any(
            a.ndim != 3
            or a.shape[1:] != (len(SIDES), len(REGIONS))
            or len(a) <= ticks[-1]
            for a in (before, after)
        )
    ):
        raise ValueError("Incomplete paired hand timeline")
    order = [REGIONS.index(k) for k in (*TIPS, "thumb", "palm")]
    loads = np.stack([a[ticks][:, :, order] for a in (before, after)])
    if not np.isfinite(loads).all() or np.any(loads < 0):
        raise ValueError("Invalid contact force on training throw")
    return dict(
        first=int(ticks[0]),
        frames=[start for start, _ in frames],
        loads=loads.round(8).tolist(),
    )


def checked_tips(values, region):
    """Match each long fingertip to its region, contact and visual surface."""
    if (
        values.shape != (*region.shape, 3)
        or not np.isfinite(values).all()
        or not np.isfinite(region).all()
        or np.any(region < 0)
        or np.any(values[..., 0] < 0)
        or np.any(values[..., 0] > region + 1e-7)
        or np.any((values[..., 0] > 1e-6) & (values[..., 1:].max(-1) > 1e-5))
    ):
        raise ValueError("Inconsistent fingertip load or separated loaded patch")
    return values.round(7)


def paired_tips(paired, shots, profile, radius, *, g1=None):
    """Measure both poses from the delayed training shot at its actual radius."""
    import mujoco as mj
    from audit_g1_distal_surfaces import compare_caps, nearest_rubber
    from audit_g1_hands import Surface

    from embodiedforge.basketball.arena import visual_model
    from embodiedforge.basketball.hand_geometry import PATCHES, validate_hand

    if not (len(shots) == 2 and np.isfinite(radius) and radius > 0):
        raise ValueError("Expected two shots at a common physical radius")
    view = visual_model(
        g1,
        80,
        60,
        form="adaptive",
        inscribed=True,
        middle_capsule=True,
        distal_capsules=profile,
    )
    data = mj.MjData(view)
    begin, count = paired["first"], len(paired["frames"])
    steps = slice(begin, begin + count)
    ids = [list(PATCHES).index(part) for part in TIPS]
    loads = np.stack([shot.hand_patch_loads_n[steps][:, :, ids] for shot in shots])
    region = np.asarray(paired["loads"])[..., : len(TIPS)]
    if loads.shape != (2, count, len(SIDES), len(TIPS)) or region.shape != loads.shape:
        raise ValueError("Missing training contact records")
    bodies = [view.body(f"{side}_wrist_yaw_link").id for side in SIDES]
    centers = np.empty((2, count, len(SIDES), 3))
    for i, k in np.ndindex(2, count):
        data.qpos[:] = shots[i].states[begin + k, : view.nq]
        mj.mj_kinematics(view, data)
        for j, body in enumerate(bodies):
            centers[i, k, j] = (data.qpos[36:39] - data.xpos[body]) @ data.xmat[
                body
            ].reshape(3, 3)
    values = np.empty((*loads.shape, 3))
    values[..., 0] = loads
    for j, side in enumerate(SIDES):
        validate_hand(view, side)
        ball = centers[:, :, j]
        for part, name in enumerate(TIPS):
            mesh = Surface(view, side, distal=name)
            visual, _ = nearest_rubber(view, mesh, ball, radius=radius)
            _, capsule, _ = compare_caps(
                ball, side, name, radius=radius, distal_capsules=profile
            )
            values[:, :, j, part, 1] = visual
            values[:, :, j, part, 2] = capsule
    return checked_tips(values, region).tolist()


def training(root, run):
    """Re-simulate both trajectories at every update before indexing them."""
    folder = root / "entry/history"
    check(folder / "run.json", run["history_sha256"])
    info, pairs, spot, opts = load(root, folder)
    film = Film([], info, pairs, spot, opts)
    if (
        film.nearest.tolist() != run["nearest_steps"]
        or film.case != run["case"]
        or film.prior != run["prior_index"]
    ):
        raise ValueError("Different training case or closest times")
    starts = []
    chapters = []
    spans = []
    position = 0
    for f in film.plan:
        if f.mode == "updates":
            starts.append(position)
        if f.mark:
            chapters.append(
                dict(
                    title=f.mark,
                    start_frame=position,
                    native_step=f.tick if f.tick >= 0 else None,
                    index=f.index,
                )
            )
        spans.append([position, f.index, f.mode, f.tick])
        position += f.count
    if (
        chapters != run["chapters"]
        or position != run["frames"]
        or len(starts) != len(film.updates)
    ):
        raise ValueError("Training timeline differs from saved controllers")

    def outcome(result):
        return dict(
            error=10 * result["free_radial_cm"],
            gap=result["clearance_lower_mm"],
            rim=result["rim_contact"],
            made=result["made"],
            swish=result["swish"],
            valid=result["motion_valid"],
        )

    history = [
        dict(
            title=stage_name(v["stage"], rebalance=film.rebalance),
            step=v["step"],
            stage=v["stage"],
            frame=start,
            standard=outcome(v["standard"]),
            challenge=outcome(v["training"]),
        )
        for v, start in zip(film.updates, starts, strict=True)
    ]
    shots = (pairs[film.prior][1], pairs[-1][1])
    paired = paired_hands(spans, *(s.hand_region_loads_n for s in shots))
    paired["tips"] = paired_tips(
        paired, shots, DISTAL_COURTS[info["court_sha256"]], opts["radius"]
    )
    paired["radiusMm"] = 1000 * opts["radius"]
    return dict(
        history=history,
        spans=spans,
        paired=paired,
        prior=film.prior,
        delay=film.delay,
        distance=spot.distance,
        nearest=film.nearest.tolist(),
        case=film.case,
        marks=[[c["title"], c["start_frame"]] for c in chapters],
    )


def comparison(root, run):
    """Never use training poses for a throw from the held-out comparison."""
    from render_g1_distal_comparison import replay

    expected, items, plan, reports = replay(root, run["previous"])
    if {
        k: v for k, v in run.items() if k not in ("poster_sha256", "video_sha256")
    } != expected:
        raise ValueError("Matched shots or film clock differ from published results")
    check(root / "entry/comparison/poster.jpg", run["poster_sha256"])
    spans = []
    position = 0
    for f in plan:
        spans.append([position, f.index, f.mode, f.tick])
        position += f.count
    results = []
    for i, (case, (_, radius, shots, gaps)) in enumerate(
        zip(run["examples"], items, strict=True)
    ):
        selected = [row for row in spans if row[1] == i]
        hand = paired_hands(selected, *(s.hand_region_loads_n for s in shots))
        hand["tips"] = paired_tips(
            hand, shots, DISTAL_COURTS[run["court_sha256"]], radius
        )
        hand["radiusMm"] = 1000 * radius
        rim = [(first, tick) for first, _, mode, tick in selected if mode == "rim"]
        frames, ticks = zip(*rim, strict=True)
        if not np.all(np.diff(ticks) == 1) or not np.isfinite(gaps).all():
            raise ValueError("Invalid native rim gap timeline")
        results.append(
            dict(
                **case,
                paired=hand,
                rim=dict(
                    first=ticks[0], frames=frames, gaps=gaps[:, ticks].round(7).tolist()
                ),
            )
        )
    return dict(
        examples=results,
        spans=spans,
        marks=[[c["title"], c["start_frame"]] for c in run["chapters"]],
        populations={
            key: dict(arena=r["arena"], windows=r["windows"])
            for key, r in reports.items()
        },
    )


def transfer(root, run, record):
    """Match both camera timelines and their measurements to the standard shots."""
    import render_g1_arm_transfer as film
    from audit_g1_contact_mesh import contact_loads

    name = run["previous"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name == root.name:
        raise ValueError("Expected the source handoff experiment")
    if (
        run["kind"] != "g1-arm-handoff-comparison"
        or run["preview"]
        or run["start"] != film.FIRST
        or run["stop"] != film.STOP
        or run["threshold_n"] != film.THRESHOLD_N
    ):
        raise ValueError("Expected the final handoff movie and physical window")
    check(root / "entry/transfer/poster.jpg", run["poster_sha256"])
    source = root.parent / name / "entry"
    folders = (source, root / "entry")
    captures = [read(p / "hand_camera/run.json") for p in folders]
    if run["captures"] != [item["capture"] for item in captures] or run["renders"] != [
        item["render"] for item in captures
    ]:
        raise ValueError("Transfer movie uses different source cameras")
    film.paired(*[(v["capture"], v["render"], None) for v in captures])
    hashes = [
        {r["tick"]: r["image_sha256"] for r in v["timeline"] if r["view"] == "detail"}
        for v in captures
    ]
    timeline = film.frames_for_pair(hashes)
    if (
        timeline != run["timeline"]
        or sum(v["count"] for v in timeline) != run["frames"]
    ):
        raise ValueError("Incomplete transfer timeline")
    records = (load_recording(source / "arena"), record)
    spans = [[v["frame"], 0, "hands", v["tick"]] for v in timeline]
    # A replayed contact and the original solver sum may differ by a few
    # tenths of a micronewton. Use one force sample for the numerator and
    # the total. contact_loads also compares every region to the recording.
    loads = []
    tips = []
    for p, shot, cap, scores in zip(
        folders, records, run["captures"], run["readings"], strict=True
    ):
        manifest = read(p / "deploy/manifest.json")
        if (
            cap["spot"] != FOCUS
            or cap["name"] != SPOTS[FOCUS].name
            or any(
                cap[key] != shot.run[key] or cap[key] != manifest[key]
                for key in ("court_sha256", "policy_sha256")
            )
            or cap["recording_sha256"] != shot.run["recordings"]["policy"]["sha256"]
            or shot.run["court"] != "arena"
        ):
            raise ValueError("Expected the original arena and standard shot")
        check(p / "deploy/policy.onnx", cap["policy_sha256"])
        values = readings(p, manifest, shot, {FOCUS})[FOCUS][film.FIRST : film.STOP]
        film.check_measurements(scores, np.asarray(values)[:, SIDES.index("right"), :2])
        loads.append(contact_loads(p, shot, FOCUS)[2])
        tips.append(values)
    data = paired_hands(spans, *loads)
    data["tips"] = checked_tips(
        np.asarray(tips), np.asarray(data["loads"])[..., :4]
    ).tolist()
    data["radiusMm"] = 1000 * run["captures"][1]["radius"]
    marks = {
        film.FIRST: "开始交接",
        film.FOCUS: "切换指令",
        222: "推力变化" if run.get("rebalance") else "食指承力",
        film.STOP - 1: "转入推球",
    }
    return dict(
        spans=spans,
        paired=data,
        marks=[[marks[t], f] for f, _, _, t in spans if t in marks],
        counts=[v["loaded_pair_ticks"] for v in run["readings"]],
        rebalance=run.get("rebalance", False),
    )


def readings(folder, manifest, record, spots):
    """Use signed 3D distances to individual distal triangles and patches."""
    info = read(folder / "distal/run.json")
    distal = folder / "distal/distal.npz"
    check(distal, info["data_sha256"])
    check(folder / "points/points.csv", info["points_sha256"])
    if (
        info["policy_sha256"] != manifest["policy_sha256"]
        or info["court_sha256"] != manifest["court_sha256"]
        or info["recording_sha256"] != record.run["recordings"]["policy"]["sha256"]
        or info["hands"] != list(SIDES)
        or info["dt_s"] != DT
        or info["shots"] != [s.name for s in SPOTS]
        or set(info["digits"]) != set(TIPS)
    ):
        raise ValueError("Different distal surface measurements")
    order = [info["digits"].index(key) for key in TIPS]
    result = {}
    with np.load(distal, allow_pickle=False) as data:
        raw = np.stack(
            [data[k] for k in ("force_n", "mesh_gap_mm", "capsule_gap_mm")], axis=-1
        )
        values = raw[:, :, :, order, :]
    f = values[..., 0]
    if (
        not np.isfinite(values).all()
        or np.any(f < 0)
        or np.any((f > 1e-6) & (values[..., 1:].max(-1) > 1e-5))
    ):
        raise ValueError("Non-finite or separated loaded fingertip")
    for i in sorted(spots - {-1}):
        result[i] = values[i].round(7).tolist()
    return result


def session(root):
    folder = root / "entry"
    manifest = read(folder / "deploy/manifest.json")
    digest = manifest["court_sha256"]
    profile = DISTAL_COURTS[digest]
    for name, k in (
        ("deploy/policy.onnx", "policy_sha256"),
        ("deploy/court.xml", "court_sha256"),
        ("train/checkpoint.json", "checkpoint_sha256"),
    ):
        check(folder / name, manifest[k])
    record = load_recording(folder / "arena")
    if (
        record.run["policy_sha256"] != manifest["policy_sha256"]
        or record.run["court_sha256"] != digest
        or record.run["court"] != "arena"
    ):
        raise ValueError("Different ONNX recording")
    clips = {}
    spots = set()
    for key, title in FILMS.items():
        dest = folder / key
        if not (dest / "run.json").exists() and key in (
            "hand_camera",
            "hand_motion",
            "transfer",
            "comparison",
        ):
            continue
        run = film_info(dest)
        identity = run.get("capture", run)
        if (
            identity["policy_sha256"] != manifest["policy_sha256"]
            or identity.get("court_sha256", digest) != digest
        ):
            raise ValueError(f"Different controller or geometry in {dest}")
        for field, path in (
            ("points_sha256", "points/points.csv"),
            (
                "recording_sha256",
                "arena/run.json" if key == "forces" else "arena/replays.npz",
            ),
        ):
            if field in identity:
                check(folder / path, identity[field])
        if key == "clean":
            check(folder / "arena/run.json", run["evaluation_sha256"])
            check(folder / "train/run.json", run["progress_sha256"])
        if key == "section":
            check(dest / "samples.json", run["samples_sha256"])
        if key == "inside":
            inside_chart(folder, run, manifest)
        if key == "finger_roll":
            verify_finger_roll(folder, run, manifest)
        if key == "forces":
            check(folder / "balance/run.json", run["audit_sha256"])
        if key == "training":
            timeline = training(root, run)
        elif key == "transfer":
            timeline = transfer(root, run, record)
        elif key == "comparison":
            timeline = comparison(root, run)
        else:
            timeline = capture_timeline(key, run, record)
            spots.update(timeline["spots"])
        clips[key] = dict(title=title, frames=run["frames"], **timeline)
    summary = read(folder / "arena/summary.json")["policy"]
    stats = dict(
        throws=summary["shots"],
        swishes=summary["valid_swishes"],
        error=summary["mean_radial_cm"] * 10,
        maxError=summary["max_radial_cm"] * 10,
        gap=summary["min_clearance_lower_mm"],
    )
    name = "全手拟合" if profile == HandFit.RUBBER else "指尖拟合"
    if any(step["stage"] == "robust" for step in clips["training"]["history"]):
        name = "全手拟合 · 加压训练"
    history = clips["training"]["history"]
    if history[0]["stage"] == "source":
        name = "全手拟合 · 双臂联训"
    rebalance = any(row["stage"] == "arm_balance" for row in history)
    if rebalance:
        name = "全手拟合 · 双指调力"
    if "transfer" in clips and clips["transfer"]["rebalance"] is not rebalance:
        raise ValueError("Handoff camera labels disagree with the training sequence")
    if "comparison" in clips and any(
        case.get("rebalance", False) is not rebalance
        for case in clips["comparison"]["examples"]
    ):
        raise ValueError("Matched labels disagree with the training sequence")
    return dict(
        rebalance=rebalance,
        name=name,
        path=root.name,
        policy=manifest["policy_sha256"],
        court=digest,
        clips=clips,
        stats=stats,
        tips=readings(folder, manifest, record, spots),
    )


def wrist_link(root, runs, name):
    """Link only a rebuilt player that uses one of this gallery's policies."""
    if name is None:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Expected a local wrist experiment name")
    import review_g1_wrist_feedback as wrist

    folder = root / name
    clip = read(folder / "entry/training/run.json")
    sources = [s for s in runs if s["policy"] == clip["previous_sha256"]]
    if len(sources) != 1:
        raise ValueError("Expected one parent policy for the wrist comparison")
    initial = root / sources[0]["path"] / "entry"
    info = wrist.session(initial, folder)
    player = folder / "entry/review.html"
    if player.read_bytes() != wrist.page(info).encode("utf-8"):
        raise ValueError("Rebuild the wrist review before linking it")
    return player.relative_to(root).as_posix()


def hold_link(root, runs, name):
    """Require the local training teacher and the exact measured player."""
    if name is None:
        return None
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("Expected a local hold experiment name")
    import review_g1_hold as hold

    from embodiedforge.runtime.hashing import file_sha256

    folder = root / name
    history = read(folder / "history/history.json")
    check(folder / "history/weights.npz", history["weights_sha256"])
    # The initial lift was optimized before the final aim calibration.
    sources = [root / run["path"] / "base/deploy/policy.onnx" for run in runs]
    if (
        sum(
            p.is_file() and file_sha256(p) == history["teacher_sha256"] for p in sources
        )
        != 1
    ):
        raise ValueError("Expected one teacher policy for the hold training")
    player = folder / "entry/review.html"
    if player.read_bytes() != hold.page(hold.session(folder)).encode("utf-8"):
        raise ValueError("Rebuild the hold review before linking it")
    return player.relative_to(root).as_posix()


def page(runs, *, standalone=False, wrist=None, hold=None):
    """Render a verified session, optionally next to its own recordings."""
    if standalone and (len(runs) != 1 or wrist is not None or hold is not None):
        raise ValueError("An offline package holds exactly one policy")
    payload = dict(
        runs=runs,
        standalone=standalone,
        wrist=wrist,
        hold=hold,
        names=[spot.name for spot in SPOTS],
        fps=50,
        ms=round(1000 * DT),
        focus=FOCUS,
    )
    template = Path(__file__).with_name("g1_distal.html").read_text(encoding="utf-8")
    json_data = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return template.replace("__DISTAL_DATA__", json_data.replace("<", "\\u003c"))


def build(root, versions, wrist=None, hold=None):
    if (
        not versions
        or len(set(versions)) != len(versions)
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in versions)
    ):
        raise ValueError("Expected unique local experiment names")
    torch.set_num_threads(1)
    runs = [session(root / version) for version in versions]
    html = page(
        runs, wrist=wrist_link(root, runs, wrist), hold=hold_link(root, runs, hold)
    )
    output = root / "contact.html"
    tmp = output.with_suffix(".html.part")
    tmp.write_text(html, encoding="utf-8")
    tmp.replace(output)
    print(output, versions, len(html))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("versions", nargs="+")
    parser.add_argument("--wrist", help="Link the matching wrist feedback review")
    parser.add_argument("--hold", help="Link the matching continuous hold review")
    build(**vars(parser.parse_args()))
