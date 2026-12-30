"""Build an offline, frame-indexed G1 training and court review."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import audit_g1_fine_arena as arena
import numpy as np
from evaluate_g1_fine_traction import PLAN_SHA256
from fit_g1_fine_contact import read
from g1_lift_storage import bundle_identity

from embodiedforge.basketball.finger_loads import (
    PUSH,
    RISE,
    SUPPORT,
    THRESHOLD_N,
    hold_signals,
)
from embodiedforge.basketball.hand_geometry import REGIONS
from embodiedforge.basketball.scene import DT
from embodiedforge.runtime.hashing import file_sha256


def film(root, name, recording):
    path = root / "videos" / name
    doc = read(path / "film.json")
    if (
        doc.get("simulation_only") is not True
        or doc["fps"] != 50
        or doc["size"] != [1920, 1080]
        or doc["sha256"] != file_sha256(path / "replay.mp4")
        or doc.get("recording", doc.get("recordings")) != recording
    ):
        raise ValueError(f"Changed recording, video or format in {name}")
    count = 0
    for ch in doc["chapters"]:
        if (
            ch["first"] != count
            or not count <= ch["focus"] < ch["stop"]
            or ch["stop"] - count
            != (
                sum(a[-2] if name == "training" else a[-1] for a in ch["frames"])
                if "frames" in ch
                else len(range(*ch["samples"]))
            )
        ):
            raise ValueError("Round-trip frame count mismatch")
        count = ch["stop"]
    if count != doc["count"]:
        raise ValueError("Incomplete timeline")
    return doc


def hands_data(arrays, spot, points, shot):
    """Pair each loaded tip with the independent mesh and collision readings."""
    digits = [REGIONS.index(k) for k in SUPPORT]
    secondary = [REGIONS.index(k) for k in ("little", "thumb")]
    m = arena.FOCUS.index(spot)
    a = {k: v[m] for k, v in arrays.items()}
    forces = a["distal"][:, :, digits].reshape(len(a["distal"]), -1)
    extra = a["distal"][:, :, secondary].reshape(len(forces), 4)
    speed = np.linalg.norm(a["tangent"], axis=2)
    increments = np.where(forces[:, 3:5] > THRESHOLD_N, 0.5 * speed, 0)
    increments[: 4 * RISE.start] = 0
    # Poses and forces are recorded at the start of the solver step.
    # Count only the displacement accumulated before this sample.
    distance = np.vstack((np.zeros(2), increments[:-1].cumsum(axis=0)))
    np.testing.assert_allclose(
        distance[-1].max(), shot["slip"]["through_release_mm"], atol=1e-8, rtol=0
    )
    cols = np.column_stack(
        [
            forces,
            a["hands"],
            a["proximal"].reshape(len(forces), 4),
            a["force"][:, :2, 2],
            a["inferred"][:, 2],
            distance,
            extra,
        ]
    )
    if not np.isfinite(cols).all() or cols.shape != (arena.HAND_SAMPLES, 21):
        raise ValueError("Unrecognized hand layout")
    # An unloaded sample has no measured ray. JSON null leaves a break on
    # screen and cannot be confused with a zero gap.
    ii, jj, kk = map(
        lambda z: z.astype(np.intp), (points[:, 0] * 2, points[:, 1], points[:, 2])
    )
    np.testing.assert_array_equal(
        np.column_stack((ii, jj, kk)), np.argwhere(a["distal"] > arena.court.EPS_N)
    )
    np.testing.assert_allclose(
        a["distal"][ii, jj, kk], points[:, 3], rtol=0, atol=1e-10
    )
    patches = np.full((*a["distal"].shape, 2), np.nan)
    patches[ii, jj, kk] = points[:, 4:]
    gaps = patches[:, :, [*digits, *secondary], :].reshape(len(forces), 20)
    values = np.round(np.column_stack((cols, gaps)), 6).astype(object)
    values[:, 21:][np.isnan(gaps)] = None
    return values.tolist()


def contact_marks(distal, points, hold):
    """Locate the physical samples before rounding the displayed traces."""
    digits = [REGIONS.index(k) for k in (*SUPPORT, "little", "thumb")]
    support = distal[:, :, digits[:3]]
    checks = hold_signals(support, substeps=4)
    for key in ("six_n", "six_start_tick", "pair_n", "pair_tick"):
        np.testing.assert_allclose(checks[key], hold[key], rtol=0, atol=1e-9)
    lift = int(4 * checks["six_start_tick"])
    span = round(0.150 / (DT / 4))
    sample = support[lift : lift + span]
    tick, side, finger = np.unravel_index(sample.argmin(), sample.shape)
    push = int(4 * checks["pair_tick"])

    def point_at(i):
        ms, hand, digit = points[i, :3]
        return [int(2 * ms), int(5 * hand) + digits.index(int(digit))]

    return dict(
        support=[lift, lift + span],
        pushing=[4 * RISE.start, 4 * PUSH[1]],
        six=[lift + int(tick), int(5 * side + finger)],
        pair=[push, 5 + int(support[push, 1, :2].argmin())],
        shallow=point_at(points[:, 4].argmax()),
        deep=point_at(points[:, 4].argmin()),
    )


def controller(folder):
    path = folder / "frozen.json"
    doc = read(path)
    if doc.get("simulation_only") is not True or doc["deploy"] != bundle_identity(
        folder / "deploy"
    ):
        raise ValueError("Changed deployed graph or court")
    return file_sha256(path)


def queue_effect(variable, fixed):
    """Follow each trajectory when the same policy switches to a 6 ms queue.

    Identical noise and physical parameters imply that the unchanged subset
    must have the same contact and flight diagnostics on both runs.
    """
    from compare_g1_fine_traction import counts, flags

    a, b = variable[0], fixed[0]
    if (
        a.shape != b.shape
        or a.ndim != 2
        or a.dtype != b.dtype
        or np.any(b["queue"] != 3)
    ):
        raise ValueError("Expected the same samples with a three-tick queue")
    q = a["queue"]
    if not np.isin(q, np.arange(11)).all():
        raise ValueError("Unknown original queue")
    quiet = q == 3
    for left, right in zip(variable, fixed, strict=True):
        if left.shape != q.shape or right.shape != q.shape or left.dtype != right.dtype:
            raise ValueError("Different motion or score grids")
        for name in left.dtype.names:
            np.testing.assert_allclose(
                left[name][quiet], right[name][quiet], atol=1e-8, rtol=0, err_msg=name
            )
    old, new = flags(a), flags(b)
    for key, values in old.items():
        np.testing.assert_array_equal(values[quiet], new[key][quiet], err_msg=key)
    x, y = old["any"], new["any"]
    by_delay = []
    for ticks in range(11):
        where = q == ticks
        by_delay.append(
            dict(ms=2 * ticks, n=int(where.sum()), **counts(x[where], y[where]))
        )
    return dict(all=counts(x, y), by_delay=by_delay)


def alternate_queues(tests, grids):
    """For every flag, also expose the same reset under the other motor queue.

    The paired scans have measurements for all resets. Court outcomes are
    available only for some, so this panel includes no inferred scores.
    """
    from compare_g1_fine_traction import flags

    for view, other in zip(tests, reversed(grids), strict=True):
        rows = view["evidence"]["rows"]
        for row in rows:
            row["other"] = []
        for grid, motion in other:
            warnings = flags(grid)
            for row in rows:
                i, j = row["index"], row["slot"]
                v = grid[i, j]
                row["other"].append(
                    dict(
                        ms=int(2 * v["queue"]),
                        flags=[
                            k
                            for k, mask in warnings.items()
                            if k != "any" and mask[i, j]
                        ],
                        six=float(v["six_n"]),
                        pair=float(v["pair_n"]),
                        margin=float(v["swept_mm"]),
                        shell=float(v["shell_mm"]),
                        slip=float(motion["through_release_mm"][i, j]),
                    )
                )


def verify_paired_film(root, comparison, keys, grids):
    """Recreate the extrema from the audited arrays including any regressions."""
    from render_g1_fine_pairs import extremes

    doc = film(root, "pairs", comparison["scans"])
    if (
        doc["kind"] != "g1-paired-extremes"
        or doc["frozen"] != comparison["frozen"]
        or doc["study"] != "paired"
        or doc["plan"] != PLAN_SHA256
    ):
        raise ValueError("Mismatched paired film")
    for ch, (metric, idx, slot, sources) in zip(
        doc["chapters"], extremes(grids), strict=True
    ):
        if (
            ch["metric"] != metric
            or ch["index"] != idx
            or ch["slot"] != slot
            or tuple(ch["key"]) != keys[idx]
            or ch["sources"] != sources
            or ch["scores"] != [float(v[metric][idx, slot]) for v in grids]
            or ch["trial"]["delay"] != grids[0]["queue"][idx, slot]
            or ch["marker_ms"] != 2 * ch["marker_sample"] / keys[idx][-1]
        ):
            raise ValueError("Mismatched paired extrema")
    return doc


def hand_traces(path, record, arrays):
    arena.verify_patches(path, record)
    with np.load(path / record["patches"]["file"], allow_pickle=False) as z:
        signals, marks = [], []
        for i in arena.FOCUS:
            points = z[str(i)]
            shot = record["shots"][i]["shot"]
            signals.append(hands_data(arrays, i, points, shot))
            marks.append(contact_marks(arrays["distal"][i], points, shot["hold"]))
    return signals, marks


def check_origin(before, after, teacher, record, states, other, reference):
    """Compare only matching, unshifted resets from the exact same court."""
    if (
        before["frozen"] != teacher
        or before["source"]["court.xml"] != after["source"]["court.xml"]
        or [row["trial"] for row in record["shots"]]
        != [row["trial"] for row in other["shots"]]
        or (record["integration_us"], record["delay_ticks"]) != (500, 0)
        or (other["integration_us"], other["delay_ticks"]) != (500, 0)
        or states.shape != reference.shape
        or not np.array_equal(states[:, 0], reference[:, 0])
    ):
        raise ValueError("Cannot overlay hands from different courts or resets")


def baseline_traces(path, parent, teacher, doc, record, states):
    before = read(path / "run.json")
    if before["source"] != bundle_identity(parent / "deploy"):
        raise ValueError("Changed baseline deployment")
    other, original, _ = arena.load_movie(path)
    check_origin(before, doc, teacher, record, states, other, original)
    arrays = arena.load_hands(path, other, original)
    signals, _ = hand_traces(path, other, arrays)
    return dict(
        hand=signals,
        frozen=teacher,
        travel=[row["shot"]["slip"]["through_release_mm"] for row in other["shots"]],
    )


def attach_distances(court, audit, signals):
    """Keep radial checks in their existing slots, append full-clock distances."""
    from audit_g1_fine_detach import checked as constraints
    from audit_g1_fine_distance import checked

    values, summary = checked(court, audit)
    solver, details = constraints(court, audit, audit / "solver", values)
    speeds = 1000 * solver["speed_m_s"]
    speeds[solver["state"] == -1] = np.nan
    for spot, block, velocity in zip(signals, values, speeds, strict=True):
        mesh = block.reshape(len(block), 20)
        rounded = mesh.round(7)
        # Preserve the sign of any sub-resolution distances for the timeline.
        for sample, row, speed in zip(
            spot,
            np.where(rounded == 0, mesh, rounded),
            velocity.reshape(len(block), 10).round(5),
            strict=True,
        ):
            if len(sample) != 41:
                raise ValueError("Expected ten fingertip rays")
            sample.extend(row.tolist())
            sample.extend(None if np.isnan(v) else float(v) for v in speed)
    return dict(summary, solver=details)


def pack_shear(data, loads, mu):
    """Keep only the loaded readings, in the order of the contact rays.

    The binary array only serves the chart. The source archive keeps float64
    samples, including contacts whose normal force is zero.
    """
    import base64

    active = loads > arena.court.EPS_N
    values = data[active]
    ratio = values[:, 2] / (mu * loads[active])
    packed = np.column_stack((values, ratio)).astype("<f4")
    if not np.isfinite(packed).all() or packed.shape != (int(active.sum()), 5):
        raise ValueError("Invalid friction trace")
    return base64.b64encode(packed.tobytes()).decode("ascii")


def fingertip_forces(folder, path, signals):
    from audit_g1_fine_shear import checked

    data, loads, meta = checked(folder, path)
    rays = np.asarray([[row[21:41:2] for row in shot] for shot in signals], dtype=float)
    np.testing.assert_array_equal(
        np.isfinite(rays).reshape(loads.shape), loads > arena.court.EPS_N
    )
    return dict(
        points=pack_shear(data, loads, meta["friction"]),
        shots=meta["summary"]["shots"],
        mu=meta["friction"],
    )


def paired_radius(studies):
    """Summarize the same four clocks for both controllers, paired by reset."""
    import audit_g1_fine_radius as probe

    clocks = ((0, 4), (3, 4), (0, 2), (3, 2))
    names = ("before", "after")
    if any((name, *clock) not in studies for name in names for clock in clocks):
        return []
    for clock in clocks:
        a, b = (studies[(name, *clock)] for name in names)
        if a["spots"] != b["spots"] or len(a["spots"]) != 16:
            raise ValueError("Unpaired radius resets")
    entries = []
    for um in probe.OFFSETS:
        columns = {}
        distances = []
        for name in names:
            rows = []
            for clock in clocks:
                group = studies[(name, *clock)]
                values = group["records"][str(um)]["shots"]
                if len(values) != len(group["spots"]):
                    raise ValueError("Incomplete radius group")
                rows.extend(values)
            scores = probe.summarize(rows)
            columns[name] = dict(
                mm=scores["mean_sliding_mm"],
                overlap=-scores["visible_mm"][0],
                peak=scores["peak_digit_n"],
                gaps=scores["confirmed"],
                strong=sum(s["probe"]["above_threshold"] > 0 for s in rows),
                swishes=scores["swishes"],
            )
            distances.append([s["slip"]["through_release_mm"] for s in rows])
        a, b = np.asarray(distances)
        entries.append(
            dict(
                um=um,
                pairs=len(a),
                reduced=int(np.sum(b < a)),
                **columns,
            )
        )
    return entries


def radius_study(root, nominal, baseline, clips, signals, distance):
    """Keep synthetic tip-size errors separate from exported-hand readings."""
    video = (root / "videos/radius").exists()
    if not (root / "radius").exists() and not video:
        return [], []
    import audit_g1_fine_radius as probe

    focus = None
    rows = []
    studies = {}
    for tag, folder in (("after", nominal), ("before", baseline)):
        if folder is None:
            continue
        recording = file_sha256(folder / "run.json")
        source = read(folder / "run.json")
        for ticks, factor in ((0, 4), (3, 4), (0, 2), (3, 2)):
            path = root / "radius" / tag / f"q{ticks}_s{factor}"
            if not path.exists():
                continue
            data = probe.checked(path, recording, source, ticks, factor)
            studies[tag, ticks, factor] = data
            if (tag, ticks, factor) == ("after", 0, 4):
                focus = data, path, recording
            rows.append(
                dict(
                    tag=tag,
                    ms=2 * ticks,
                    step=2 / factor,
                    path=str((path / "run.json").relative_to(root)),
                    values=[
                        dict(um=um, **data["records"][str(um)]["summary"])
                        for um in probe.OFFSETS
                    ],
                )
            )
    if video:
        from render_g1_fine_radius import schedule

        if not focus or distance is None:
            raise ValueError("The radius film requires native hand and court readings")
        data, path, recording = focus
        clip = film(root, "radius", recording)
        chapters, count = schedule(data)
        if (
            clip["kind"] != "g1-radius-comparison"
            or clip["study"] != file_sha256(path / "run.json")
            or clip["count"] != count
            or clip["chapters"] != json.loads(json.dumps(chapters))
        ):
            raise ValueError("Unmatched radius replay or timeline")
        for ch in clip["chapters"]:
            event = ch["event"]
            digit = 5 * probe.SIDES.index(event["side"]) + (
                *SUPPORT,
                "little",
                "thumb",
            ).index(event["digit"])
            row = signals[ch["spot"]][int(2 * event["ms"])]
            ch.update(digit=digit, reference_mm=row[41 + 2 * digit])
        clips["radius"] = clip
    return rows, paired_radius(studies)


def verified_detachment(root, recording, summary, hand):
    """Only show clips whose focus and every repeat match the physical trace."""
    from render_g1_fine_detach import schedule

    clip = film(root, "detach", recording)
    folder = root / "distance/after"
    file = folder / "distance.npy"
    if (
        clip["kind"] != "g1-tip-separation"
        or clip["distances"] != file_sha256(folder / "run.json")
        or clip["solver"] != file_sha256(folder / "solver/run.json")
        or read(folder / "run.json")["values"] != file_sha256(file)
    ):
        raise ValueError("Different native distance or solver replay")
    values = np.load(file, mmap_mode="r", allow_pickle=False)
    timeline, count = schedule(summary, hand, values)
    if clip["chapters"] != json.loads(json.dumps(timeline)) or clip["count"] != count:
        raise ValueError("Unmatched native force or separation time")
    return clip


def gap_study(folder, expected, reference_sha256):
    """Reconstruct the gap schedule and scores from the optional offline study."""
    if not folder.exists():
        return None
    import audit_g1_fine_queue as queue

    script = folder / "audit_g1_fine_queue.py"
    data = folder / "trials.jsonl"
    report = read(folder / "run.json")
    names = [spot.name for spot in arena.SPOTS]
    if (
        report["kind"] != "g1-queue-loss"
        or report["simulation_only"] is not True
        or report["frozen"] != expected["frozen"]
        or report["control_period_us"] != 2000
        or report["queue_ticks"] != queue.QUEUE
        or report["starts"] != list(queue.STARTS)
        or report["spots"] != names
        or report["shots"] != file_sha256(data)
        or report["reference"] != reference_sha256
        or report["script_sha256"] != file_sha256(script)
    ):
        raise ValueError("Unmatched motor queue experiment")
    no_loss = [
        (f, row) for f in queue.FACTORS for row in expected["records"][f"q3_s{f}"]
    ]
    for (f, truth), observed in zip(no_loss, report["baseline"], strict=True):
        if (
            observed["factor"] != f
            or observed["length"] != 0
            or any(observed[k] != v for k, v in truth.items())
        ):
            raise ValueError("Changed nominal control in queue experiment")
    order = (
        (f, name, start, n, mode)
        for f in queue.FACTORS
        for name in names
        for start in queue.STARTS
        for n in (1, 2)
        for mode in queue.METHODS
    )
    samples = {1: [], 2: []}
    with data.open(encoding="utf8") as stream:
        for row, key in zip(map(json.loads, stream), order, strict=True):
            if (
                tuple(row[k] for k in ("factor", "spot", "start", "length", "method"))
                != key
            ):
                raise ValueError("Repeated, missing or reordered command loss")
            samples[row["length"]].append(row)
    summary = {str(n): queue.paired(rows) for n, rows in samples.items()}
    if summary != report["summary"]:
        raise ValueError("Changed queue loss metrics")
    return dict(
        script=script.name,
        sha256=report["script_sha256"],
        nominal=len(no_loss),
        summary=summary,
    )


def verified_queue_movie(root):
    """Bind the slow-motion examples to both extrema and every delayed exit."""
    import render_g1_fine_queue as movie

    study = root / "gaps"
    source = study / "run.json"
    recorded = read(source)
    raw = study / "trials.jsonl"
    clip = film(root, "loss", file_sha256(source))
    if (
        clip["kind"] != "g1-queue-comparison"
        or clip["frozen"] != recorded["frozen"]
        or clip["extension_ms"] != 2 * movie.TAIL
        or file_sha256(raw) != recorded["shots"]
    ):
        raise ValueError("Different queue film or study")
    with raw.open(encoding="utf8") as stream:
        rows = list(map(json.loads, stream))
    selected = movie.extremes(rows)
    cases = [
        dict(case=k, source=labels, pair=[q for q in rows if movie.key(q) == k])
        for k, labels in selected.items()
    ]
    chapters, total = movie.chapters(cases)
    if clip["chapters"] != json.loads(json.dumps(chapters)) or clip["count"] != total:
        raise ValueError("Changed queue replay timeline")
    affected = (q for q in rows if movie.key(q) in selected or not q["cleared"])
    for q, summary in zip(affected, clip["extended"], strict=True):
        when = summary["exit_s"]
        if (
            list(movie.key(q)) != summary["key"]
            or q["states"] != summary["states"]
            or q["method"] != summary["method"]
            or q["cleared"] != summary["initial_clear"]
            or (
                when is not None
                and not summary["last_net_s"]
                < when
                <= (movie.STEPS + movie.TAIL) * 0.002
            )
        ):
            raise ValueError("Unmatched extended net replay")
    return clip


def runtime_info(folder, report):
    """Link a local portable archive only when it reproduces this recording."""
    package = folder / "EmbodiedForge-G1-Shot-linux-x86_64-py312.zip"
    if not package.is_file():
        return None
    expected = arena.fingerprints(report)
    with ZipFile(package) as archive:

        def digest(member):
            return hashlib.sha256(archive.read(f"{package.stem}/{member}")).hexdigest()

        reference = json.loads(archive.read(f"{package.stem}/reference.json"))
        reference_sha256 = digest("reference.json")
        if (
            digest("frozen.json") != report["frozen"]
            or any(
                digest("deploy/" + name) != sha
                for name, sha in report["source"].items()
            )
            or reference != expected
        ):
            raise ValueError("Unmatched portable simulation or reference")
    count = 0
    replay = folder / "check" / "run.json"
    if replay.exists():
        checked = arena.fingerprints(read(replay))
        if checked != expected:
            raise ValueError("Incomplete or changed offline replay")
        count = sum(len(rows) for rows in checked["records"].values())
    clocks = []
    for f in (2, 4):
        path = folder / "timing" / f"paced{f}.json"
        if not path.exists():
            continue
        row = read(path)
        if (
            row["manifest_sha256"] != report["source"]["manifest.json"]
            or row["simulation_only"] is not True
            or row["same_commands_and_states"] is not True
            or row["court"] != "original"
            or row["delay_ticks"] != 3
            or row["period_ms"] != 2
            or row["substeps"] != f
            or row["integration_ms"] != 2 / f
            or row["shots"] != len(arena.SPOTS)
            or row["graph_count"] != 4 * row["shots"]
            or row["scheduled_to_write"]["count"]
            != row["shots"] * row["steps_per_shot"]
        ):
            raise ValueError("Mismatched scheduled control report")
        clocks.append(
            dict(
                step=2 / f,
                graphs=row["graph_count"],
                late=row["graphs_late"],
                margin=row["minimum_graph_margin_ms"],
                write=row["scheduled_to_write"],
            )
        )
    return dict(
        archive=package.name,
        sha256=file_sha256(package),
        checked=count,
        timing=clocks,
        gaps=gap_study(folder.parent / "gaps", expected, reference_sha256),
    )


def court_evidence(record, scores, motion):
    """Match a physical court replay with one measured reset in the scan."""
    hand = record["hold"]
    for name in ("six_n", "pair_n", "six_longest_ms", "pair_missing_ms"):
        if not abs(hand[name] - scores[name]) <= 2e-5:
            raise ValueError("Wrong hand sample in the court replay")
    if (
        record["guide_recontacts"] != scores["guide_recontacts"]
        or not abs(record["free_radial_cm"] * 10 - scores["error_mm"]) <= 0.001
        or set(record["slip"]) != set(motion.dtype.names)
        or any(
            not abs(record["slip"][name] - motion[name]) <= 2e-5
            for name in motion.dtype.names
        )
    ):
        raise ValueError("Unmatched flight or slip in court replay")
    swish = bool(
        record["made"]
        and not record["rim_contact"]
        and not record["board_contact"]
        and record["clearance_lower_mm"] > 0
    )
    if record["swish"] != swish:
        raise ValueError("Inconsistent court clearance")
    result = dict(
        rim=record["rim_contact"],
        board=record["board_contact"],
        clearance=record["clearance_lower_mm"],
        made=record["made"],
        swish=record["swish"],
        cleared=record["net"]["cleared_below_net"],
        six=float(scores["six_n"]),
        pair=float(scores["pair_n"]),
        shell=float(scores["shell_mm"]),
        margin=float(scores["swept_mm"]),
        slip=float(motion["through_release_mm"]),
        demand=float(scores["demand"]),
        peak=float(scores["peak_tip_n"]),
    )
    if "surface" in record:
        contact = record["surface"]
        result["gaps"] = [
            contact[name] for name in ("samples", "visible_gaps", "positive_collider")
        ]
        result["mesh"] = contact["visible_gap_mm"]
        result["collider"] = contact["collider_gap_mm"]
    return result


def paired_evidence(comparison, keys, batch):
    """Recheck the full warning union and the court totals used on the page."""
    from compare_g1_fine_traction import compare, profile_indices

    summary, flagged = compare(keys, *batch)
    if any(comparison["summary"].get(k) != v for k, v in summary.items()):
        raise ValueError("Changed pressure summary")
    profiles = profile_indices(keys)
    travel = [motion["through_release_mm"] for _, motion in batch]
    reduced = sum(
        travel[1][ids].mean() < travel[0][ids].mean() for ids in profiles.values()
    )
    versions = ("before", "after")
    rows = []
    for expected, saved in zip(flagged, comparison["affected"], strict=True):
        expected["profile"] = list(expected["profile"])
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError("Unmatched warning in court replay")
        i, j = expected["index"], expected["slot"]
        sides = {}
        for version, (grid, motion) in zip(versions, batch, strict=True):
            sides[version] = court_evidence(
                saved["arena"][version], grid[i, j], motion[i, j]
            )
        rows.append(
            dict(
                index=i,
                slot=j,
                step=2 / keys[i][-1],
                ms=2 * expected["ticks"],
                flags=[expected[name] for name in versions],
                **sides,
            )
        )
    for version in versions:
        archive = comparison["summary"]["warning_court"][version]
        group = [row[version] for row in rows]
        measured = dict(
            shots=len(group),
            made=sum(row["made"] for row in group),
            swishes=sum(row["swish"] for row in group),
            cleared_net=sum(row["cleared"] for row in group),
        )
        if "contact" in archive or any("gaps" in row for row in group):
            measured["contact"] = {
                name: sum(row["gaps"][idx] for row in group)
                for idx, name in enumerate(
                    ("samples", "visible_gaps", "positive_collider")
                )
            }
        if measured != archive:
            raise ValueError("Changed court results")
    return dict(reduced=int(reduced), rows=rows)


def stance_info(folder, reference):
    """Report the archived balance checks separately from the pressure grid."""
    from compare_g1_fine_balance import recorded

    if not (folder / "audit").exists():
        return None
    controller = read(folder / "frozen.json")
    output = []
    for series in ("nominal", "comparison", "fresh", "independent", "blind"):
        report = folder / "audit" / series / "run.json"
        digest = file_sha256(report)
        recorded(folder, controller, series, against=reference)
        results = read(report)["against"]["results"]
        if file_sha256(report) != digest:
            raise ValueError("Changed stance audit")
        for f in (2, 4):
            record = results[str(f)]
            before, after = record["before"], record["after"]

            def limits(name, a=before, b=after):
                return [a[name], b[name]]

            output.append(
                dict(
                    series=series,
                    step=2 / f,
                    shots=after["shots"],
                    made=limits("made"),
                    swish=limits("swishes"),
                    unloaded=limits("unloaded_full"),
                    settled=limits("settled"),
                    speed=limits("rest_speed_m_s"),
                    arm=limits("arm_error_rad"),
                    saturated=[
                        len(record["changes"]["limit"][cause])
                        + len(record["changes"]["limit"]["both"])
                        for cause in ["resolved", "new"]
                    ],
                )
            )
    return output


def training_effect(root, baseline, nominal):
    """Verify all three adjacent comparisons before relating them to the film."""
    from audit_g1_fine_load import CLOCKS, evaluate

    stage = root / "stages"
    if baseline is None or not stage.exists():
        return []
    versions = (
        ("D17", "clearance", baseline),
        ("D19", "traction", stage / "traction"),
        ("D20", "delay", stage / "delay"),
        ("D21", "finish", nominal),
    )
    summary = []
    previous = None
    for label, model, folder in versions:
        bundle = root.parent / model
        court = read(folder / "run.json")
        manifest = read(bundle / "frozen.json")
        if (
            controller(bundle) != court["frozen"]
            or manifest["deploy"] != court["source"]
        ):
            raise ValueError("Unmatched intermediate deployment")
        shots = [s["shot"] for k in CLOCKS for s in court["records"][k]["shots"]]
        slip = np.array([s["slip"]["through_release_mm"] for s in shots])
        row = dict(
            label=label,
            shots=len(shots),
            swishes=sum(s["swish"] for s in shots),
            travel=float(slip.mean()),
            radial=float(np.mean([s["radial_cm"] for s in shots]) * 10),
            peak=max(s["peak_digit_n"] for s in shots),
        )
        if previous is not None:
            name, path, digest, old = previous
            if manifest["parent"] != digest:
                raise ValueError("Broken training lineage")
            pair = evaluate(path, folder)
            if pair != read(stage / f"{name}_{label}" / "run.json"):
                raise ValueError("Changed intermediate load comparison")
            before, after = pair["summary"]["right_index"]["max_30ms_n"]["mean"]
            summary[-1]["index_30ms_n"] = before
            row.update(index_30ms_n=after, reduced=int((slip < old).sum()))
        summary.append(row)
        previous = label, folder, court["frozen"], slip
    return summary


def measurements(root, model, *, notices=None, baseline=None):
    folder = root.parent
    candidate = controller(folder / model)
    teacher = controller(folder / "clearance")
    nominal = root / "arena"
    recording = file_sha256(nominal / "run.json")
    doc = read(nominal / "run.json")
    if doc["frozen"] != candidate or doc["source"] != bundle_identity(
        folder / model / "deploy"
    ):
        raise ValueError("Unmatched court controller")
    rec, states, _ = arena.load_movie(nominal)
    hand = arena.load_hands(nominal, rec, states)
    training = []
    stages = [("release", "traction"), ("pickup", "delay")]
    if model == "finish":
        stages.append(("finish", "finish"))
    for stage, dirname in stages:
        p = root / "windows" / stage / "run.json"
        if read(p)["frozen"] != controller(folder / dirname):
            raise ValueError("Unmatched training history")
        training.append(file_sha256(p))
    clips = {
        key: film(root, key, training if key == "training" else recording)
        for key in ("court", "hands", "training", "spots")
    }
    focus = clips["hands"]["spot"]
    for name, entry in doc["records"].items():
        if name != "q0_s4":
            arena.verify_patches(nominal, entry)
    signals, marks = hand_traces(nominal, rec, hand)
    origin = None
    if baseline is not None:
        origin = baseline_traces(
            baseline, folder / "clearance", teacher, doc, rec, states
        )
    if len(clips["spots"]["chapters"]) != 16 or [
        ch["spot"] for ch in clips["spots"]["chapters"]
    ] != list(range(16)):
        raise ValueError("Expected the sixteen individual shots")
    scores = []
    for row in rec["shots"]:
        shot = row["shot"]
        scores.append(
            dict(
                spot=row["trial"]["spot"],
                made=shot["made"],
                swish=shot["swish"],
                cleared=shot["net"]["cleared_below_net"],
                demand=shot["peak_demand_fraction"],
                release=shot["release_ms"],
                six=shot["hold"]["six_n"],
                pair=shot["hold"]["pair_n"],
                travel=shot["slip"]["through_release_mm"],
                surface=shot["surface"],
                momentum=shot["momentum"],
            )
        )
    import evaluate_g1_fine_traction as study

    tests = []
    keys = study.schedule(root.parent, root / "plan19.json", "paired")
    grids = []
    for tag, ticks in (("variable", None), ("fixed6", 3)):
        comp = read(root / tag / "comparison" / "run.json")
        if (
            comp["frozen"] != [teacher, candidate]
            or comp["fixed_ticks"] != ticks
            or comp["plan"] != PLAN_SHA256
            or comp["study"] != "paired"
            or comp["simulation_only"] is not True
            or comp["scans"]
            != [file_sha256(root / tag / k / "run.json") for k in ("before", "after")]
        ):
            raise ValueError("Mismatched pressure comparison")
        batch = [
            study.verify(
                root / tag / which,
                keys,
                bundle_identity(folder / directory / "deploy"),
                ticks,
            )
            for which, directory in (("before", "clearance"), ("after", model))
        ]
        grids.append(batch)
        if ticks is None:
            clips["pairs"] = verify_paired_film(root, comp, keys, [x for x, _ in batch])
        a = comp["summary"]["all"]
        evidence = paired_evidence(comp, keys, batch)
        tests.append(
            dict(
                ticks=ticks,
                n=a["trajectories"],
                warnings=a["warnings"],
                evidence=evidence,
                flagged_profiles=a["profiles_with_warning"],
                profiles=a["profiles"],
                cohorts=[
                    comp["summary"][key]["warnings"]["any"] for key in ("new", "sealed")
                ],
                court=comp["summary"]["warning_court"],
                slip=a["motion"]["through_release_mm"],
                release=a["motion"]["release_mm"],
                error=a["scores"]["error_mm"],
                peak=a["scores"]["peak_tip_n"],
            )
        )
    alternate_queues(tests, grids)
    clocks = []
    for q in (0, 3):
        for f in (1, 2, 4):
            g = doc["records"][f"q{q}_s{f}"]
            clocks.append(
                dict(
                    us=g["integration_us"],
                    ms=2 * q,
                    made=g["summary"]["made"],
                    swish=g["summary"]["swishes"],
                    cleared=g["summary"]["net"]["cleared"],
                    samples=sum(r["shot"]["surface"]["samples"] for r in g["shots"]),
                    visual=sum(
                        r["shot"]["surface"]["visible_gaps"] for r in g["shots"]
                    ),
                    physical=sum(
                        r["shot"]["surface"]["positive_collider"] for r in g["shots"]
                    ),
                )
            )
    geometry = None
    if notices is not None:
        from g1_fine_hand import local_view

        geometry = local_view(folder / model / "deploy", hand["qpos"], signals, notices)
    distance = None
    if (root / "distance").exists():
        distance = dict(
            after=attach_distances(nominal, root / "distance/after", signals),
            before=attach_distances(baseline, root / "distance/before", origin["hand"])
            if origin is not None
            else None,
        )
    shear = None
    if (root / "shear").exists():
        shear = dict(
            after=fingertip_forces(nominal, root / "shear/after", signals),
            before=fingertip_forces(baseline, root / "shear/before", origin["hand"])
            if origin is not None
            else None,
        )
    if (root / "videos/detach").exists():
        if distance is None:
            raise ValueError("A separation video requires measured distances")
        clips["detach"] = verified_detachment(root, recording, distance["after"], hand)
    loads = None
    if baseline is not None and (root / "load").exists():
        from audit_g1_fine_load import evaluate

        physical = evaluate(baseline, nominal)
        if physical != read(root / "load/run.json"):
            raise ValueError("Changed fingertip loads or comparison")
        loads = physical["summary"]
    radius, paired = radius_study(root, nominal, baseline, clips, signals, distance)
    runtime = runtime_info(root / "offline", doc) if model == "finish" else None
    if (root / "videos/loss").exists():
        if runtime is None or runtime["gaps"] is None:
            raise ValueError("A queue video requires its linked offline study")
        clips["loss"] = verified_queue_movie(root)
    return dict(
        geometry=geometry,
        distance=distance,
        shear=shear,
        radius=radius,
        radius_pairs=paired,
        loads=loads,
        stages=training_effect(root, baseline, nominal) if model == "finish" else [],
        model=model,
        frozen=candidate,
        clips=clips,
        scores=scores,
        focused=focus,
        hand=signals,
        marks=marks,
        origin=origin,
        runtime=runtime,
        stance=stance_info(folder / model, folder / "clearance")
        if model == "finish"
        else None,
        tests=tests,
        queues=[queue_effect(x, y) for x, y in zip(*grids, strict=True)],
        clocks=clocks,
    )


def run(root, model, *, notices=None, baseline=None):
    info = measurements(root, model, notices=notices, baseline=baseline)
    page = Path(__file__).with_name("g1_fine_shot.html").read_text(encoding="utf-8")
    data = json.dumps(
        info, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).replace("<", "\\u003c")
    script = "()=>{}"
    if notices is not None:
        from g1_fine_hand import inspector

        script = inspector()
    if page.count("__INSPECTOR__") != 1:
        raise ValueError("Missing hand viewer slot")
    page = page.replace("__INSPECTOR__", script)
    if page.count("__TIP_TIMELINE__") != 1:
        raise ValueError("Missing fingertip timeline slot")
    timeline = (
        Path(__file__).with_name("g1_fine_timeline.js").read_text(encoding="utf-8")
    )
    page = page.replace("__TIP_TIMELINE__", timeline.rstrip())
    if page.count("__PAYLOAD__") != 1:
        raise ValueError("Missing offline review slot")
    path = root / "review.html"
    with path.open("x", encoding="utf-8") as file:
        file.write(page.replace("__PAYLOAD__", data))
    print(path, file_sha256(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--model", default="finish")
    p.add_argument(
        "--notices",
        type=Path,
        help="Include the interactive hand meshes and their license files",
    )
    p.add_argument(
        "--baseline",
        type=Path,
        help="Overlay the clearance controller's q0_s4 arena run with --surfaces --movie",
    )
    run(**vars(p.parse_args()))
