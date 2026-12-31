"""Bind the local wrist player to the frozen policy, film and physical time.

Regenerate the APG observations and both sides of each recorded throw.
The player can then show a different metric for a plate close-up, a
fingertip force frame, a rim approach and an optimization checkpoint.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import render_g1_wrist_feedback as film
import torch
from review_g1_distal import film_info, paired_hands, paired_tips

from embodiedforge.basketball.hand_geometry import REGIONS, HandFit
from embodiedforge.basketball.scene import SIDES
from embodiedforge.runtime.hashing import file_sha256

audit = film.replay.audit
GROUPS = ("development", "validation", "stress_validation")


def changes(rows):
    """Error differences use the same triggered shots in both columns."""
    pairs = rows["error_mm"][rows["active"]]
    if not len(pairs):
        return None
    delta = pairs[:, 1] - pairs[:, 0]
    return dict(
        mean_mm=pairs.mean(axis=0).tolist(),
        better=int((delta < -3.0).sum()),
        worse=int((delta > 3.0).sum()),
        max_increase_mm=float(max(0.0, delta.max())),
    )


def fingers(spans, cases, g1):
    """Bind each slow-motion run to its own tip patches and measured poses."""
    result = {}
    for index, case in enumerate(cases):
        events = [
            (s["start_frame"], s["count"], s["mode"], s["tick"])
            for s in spans
            if s["case"] == index and s["mode"] == "hands"
        ]
        if not events:
            continue
        paired = paired_hands(events, *(s.hand_region_loads_n for s in case.shots))
        paired["tips"] = paired_tips(
            paired, case.shots, HandFit.RUBBER, case.clip.radius, g1=g1
        )
        result[str(index)] = paired
    return result


def results(root, frozen):
    """Keep whole-court counts separate from the much larger prediction set."""
    reports = []
    for label in GROUPS:
        folder = root / label
        report = audit.read(folder / "run.json")
        path = folder / "scores.npy"
        if (
            report["kind"] != audit.KIND
            or report["population"] != label
            or report["frozen_sha256"] != frozen
            or report["scores_sha256"] != file_sha256(path)
        ):
            raise ValueError("Wrong wrist validation population or deployment")
        rows = np.load(path, mmap_mode="r", allow_pickle=False)
        if report["summary"] != audit.paired.summary(rows):
            raise ValueError("Stored wrist summary differs from native replays")
        item = dict(name=label, summary=report["summary"], changes=changes(rows))
        if label != "development":
            if report["arena"] != audit.arena_summary(report["trials"]):
                raise ValueError("Incomplete arena outcomes")
            item["arena"] = report["arena"]
            if "pickup_replay" in report:
                checks = audit.equiv.summary(report["trials"])
                if checks != report["pickup_replay"]:
                    raise ValueError("Cross-court replay statistics changed")
                item["pickup_replay"] = checks
        reports.append(item)
    return reports


def sample(clip, tick, mode):
    """Two aligned measurements. No interpolation through release or holds."""
    if mode in ("mesh", "guard", "section"):
        j = tick - clip.clip.start
        if not 0 <= j < clip.surfaces.shape[1]:
            raise ValueError("Wrist close-up outside the pickup")
        side = SIDES.index(clip.clip.side)
        return np.column_stack(
            (
                clip.surfaces[:, j, side],
                clip.clip.gap[:, j],
                clip.clip.normal[:, j],
                clip.clip.tips[:, j].min((1, 2)),
            )
        ).tolist()
    if mode == "hands":
        digits = [REGIONS.index(x) for x in ("index", "middle", "ring", "little")]
        return [s.hand_region_loads_n[tick, 1, digits].tolist() for s in clip.shots]
    if mode == "rim":
        return clip.gaps[:, tick].tolist()
    if mode == "close":
        return None
    raise ValueError("Unexpected video chapter")


def session(initial, root, g1=None):
    folder = root / "entry/training"
    info = film_info(folder)
    if file_sha256(folder / "poster.jpg") != info["poster_sha256"]:
        raise ValueError("Different training poster")
    _, _, _, cases, generated, _, _ = film.sequence(initial, root, g1)
    # JSON encodes tuple-valued identifiers as lists.
    rendered = {
        k: v for k, v in info.items() if k not in ("video_sha256", "poster_sha256")
    }
    if rendered != json.loads(json.dumps(generated, allow_nan=False)):
        raise ValueError("Wrist training movie and reconstructed simulation differ")
    for span in info["timeline"]:
        if span["mode"] != "learn":
            span["values"] = sample(cases[span["case"]], span["tick"], span["mode"])
    info["fingers"] = fingers(info["timeline"], cases, g1)
    info["reports"] = results(root, info["frozen_sha256"])
    return info


def page(payload, *, standalone=False):
    src = Path(__file__).with_name("g1_wrist_feedback.html").read_text(encoding="utf-8")
    data = json.dumps(
        {**payload, "standalone": standalone},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return src.replace("__WRIST_SESSION__", data.replace("<", "\\u003c"))


def build(initial, root, *, g1=None):
    data = session(initial, root, g1)
    html = page(data)
    output = root / "entry/review.html"
    temporary = output.with_suffix(".html.part")
    temporary.write_text(html, encoding="utf-8")
    temporary.replace(output)
    print(output, file_sha256(output), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("initial", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--g1", type=Path)
    build(**vars(parser.parse_args()))
