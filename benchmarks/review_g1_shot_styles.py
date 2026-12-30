"""Bundle shot films and their sampled pose and force traces for file:// viewing."""

import argparse
import json
from pathlib import Path

import numpy as np

from embodiedforge.runtime.hashing import file_sha256


def read(folder, video):
    meta = json.loads((folder / "run.json").read_text())
    film = json.loads((video / "film.json").read_text())
    path = folder / "shots.jsonl"
    key = "bank" if film["style"] == "bank" else f"{film['style']}-{meta['hand']}"
    if (
        key != video.name
        or file_sha256(path) != meta["shots"]
        or meta["shots"] != film["source"]
        or not meta["net"]
        or film["fps"] != 50
        or file_sha256(video / "replay.mp4") != film["sha256"]
    ):
        raise ValueError("Film does not match the physical replay")
    trials = [json.loads(x) for x in path.read_text().splitlines()]
    measurements = video / "gaps.json"
    gaps = json.loads(measurements.read_text()) if measurements.exists() else None
    if gaps is not None and gaps["shots"] != meta["shots"]:
        raise ValueError("Mesh measurements belong to another shot log")
    by_id = {}
    bank = film["style"] == "bank"
    for idx, _, start, end, step in film["chapters"]:
        row = trials[idx]
        if (
            row["slot"] != idx
            or row["substeps"] != 4
            or row["trial"]["delay"] != 0
            or not 0 <= start < end
            or step not in (1, 2)
        ):
            raise ValueError("Expected a standard 0.5 ms replay")
        shot = row["shot"]
        spot = row["trial"]["spot"]
        source = folder / (f"{idx:03d}.npz" if bank else f"{idx:02d}.npz")
        with np.load(source, allow_pickle=False) as z:
            xyz = z["pose"][:, 36:39]
            forces = z["distal"][:, 1, [1, 0]]
            if (
                end > len(xyz)
                or forces.shape != (1280, 2)
                or not np.isfinite(forces).all()
                or not np.isfinite(xyz).all()
                or 0.5 * z["release"] != shot["release_ms"]
            ):
                raise ValueError("Incomplete measurements")
        gap = None
        if gaps is not None:
            match = gaps["samples"][str(idx)]
            gap = np.asarray(match["gap_mm"])
            if (
                match["source"] != file_sha256(source)
                or gap.shape != (64, 3)
                or not np.isfinite(gap).all()
                or not np.array_equal(forces[::20].round(4), match["load_n"])
            ):
                raise ValueError("Mesh and load samples disagree")
            gap = gap.tolist()
        a = np.deg2rad(spot["angle"])
        x = spot["distance"] + xyz[:, :2] @ np.array([np.cos(a), np.sin(a)])
        by_id[idx] = dict(
            gap=gap,
            distance=spot["distance"],
            angle=spot["angle"],
            hand=row.get("hand", meta.get("hand")),
            release=shot["release_ms"],
            apex=shot["apex_m"],
            spin=shot["backspin_rad_s"],
            entry=shot["free_entry_deg"],
            slip=shot["slip"]["through_release_mm"],
            peak=shot["peak_digit_n"],
            label=(
                "打板命中"
                if shot.get("bank_made")
                else "空心命中"
                if shot["swish"]
                else "命中"
                if shot["made"]
                else "未中"
            ),
            board=shot.get("first_board_tick"),
            rim=shot.get("first_rim_tick"),
            xy=np.column_stack((x, xyz[:, 2])).round(5).tolist(),
            force=forces.round(3).tolist(),
        )
    return dict(chapters=film["chapters"], shots=by_id)


def build(config, output):
    sources = json.loads(config.read_text())
    clips = {}
    for name, path in sources.items():
        folder = config.parent / path
        clips[name] = read(folder, output / name)
    if "bank" not in clips or not {"base-left", "base-right"} <= clips.keys():
        raise ValueError("Missing reference shots")
    for style in ("base", "high", "direct", "spin"):
        pair = [f"{style}-{hand}" for hand in ("left", "right")]
        if not set(pair).intersection(clips):
            continue
        if not set(pair) <= clips.keys():
            raise ValueError("Incomplete shooting hand pair")
        for name in pair:
            ref = clips["base-right"]
            cur = clips[name]
            if cur["chapters"] != ref["chapters"] or any(
                (shot["distance"], shot["angle"])
                != (ref["shots"][i]["distance"], ref["shots"][i]["angle"])
                for i, shot in cur["shots"].items()
            ):
                raise ValueError("Court or chapter timing changed")
    template = Path(__file__).with_name("g1_shot_styles.html").read_text()
    doc = template.replace(
        "__DATA__",
        json.dumps(
            clips, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).replace("<", r"\u003c"),
    )
    training = output / "training"
    if (training / "film.json").exists():
        report = json.loads((training / "film.json").read_text())
        if file_sha256(training / "replay.mp4") != report["sha256"] or any(
            file_sha256(output / "models" / f"{key}.npz") != value["final"]
            for key, value in report["reports"].items()
        ):
            raise ValueError("Training film and release models disagree")
        doc = doc.replace('id="training" hidden', 'id="training"')
    summary = output / "summary.json"
    results = json.loads(summary.read_text()) if summary.exists() else None
    doc = doc.replace(
        "__REPORT__", json.dumps(results, allow_nan=False).replace("<", r"\u003c")
    )
    guard = output / "guard-summary.json"
    checks = None
    if guard.exists():
        checks = json.loads(guard.read_text())
        for name in ("direct", "high", "spin"):
            if (
                file_sha256(output / "models" / f"{name}-guard.npz")
                != checks[name]["guard"]
            ):
                raise ValueError("Fallback report disagrees with controller")
    doc = doc.replace(
        "__GUARD__", json.dumps(checks, allow_nan=False).replace("<", r"\u003c")
    )
    (output / "index.html").write_text(doc, encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.config, a.output)
